import os
import time
import json
import logging
import hashlib
import random
import asyncio
import aiohttp
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uuid

import requests
from flask import (
    Flask, render_template, request, jsonify, 
    send_from_directory, send_file
)
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration class
class Config:
    """Application configuration"""
    SECRET_KEY = os.getenv('SECRET_KEY', os.urandom(24).hex())
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 10485760))  # 10MB
    
    # Tripo API - Updated to v3
    TRIPO_API_KEY = os.getenv('TRIPO_API_KEY')
    TRIPO_BASE_URL = os.getenv('TRIPO_BASE_URL', 'https://openapi.tripo3d.ai/v3')
    
    # Directories
    UPLOAD_DIR = Path(os.getenv('UPLOAD_DIR', 'uploads'))
    MODEL_OUTPUT_DIR = Path(os.getenv('MODEL_OUTPUT_DIR', 'static/models'))
    TEMP_DIR = Path(os.getenv('TEMP_DIR', 'temp'))
    
    # Polling
    POLLING_INTERVAL = int(os.getenv('POLLING_INTERVAL', 3))
    MAX_POLLING_ATTEMPTS = int(os.getenv('MAX_POLLING_ATTEMPTS', 120))
    ALLOWED_EXTENSIONS = set(os.getenv('ALLOWED_EXTENSIONS', 'png,jpg,jpeg,webp').split(','))
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')
    
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'app.log')
    
    # Mode
    MODE = os.getenv('MODE', 'real')

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)
CORS(app, origins=Config.CORS_ORIGINS)

# Setup logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Create necessary directories
for directory in [Config.UPLOAD_DIR, Config.MODEL_OUTPUT_DIR, Config.TEMP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Store task progress in memory
task_progress = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

# ============================================
# REAL TRIPO API V3 INTEGRATION
# ============================================

class TripoAPIClient:
    """Tripo3D API v3 Client"""
    
    def __init__(self, api_key: str, base_url: str = "https://openapi.tripo3d.ai/v3"):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    async def upload_image(self, image_path: Path) -> Optional[str]:
        """Upload image to Tripo and get file token"""
        try:
            async with aiohttp.ClientSession() as session:
                # First, get upload URL
                url = f"{self.base_url}/file/upload"
                data = {
                    "file_name": image_path.name,
                    "content_type": "image/png"
                }
                
                async with session.post(url, headers=self.headers, json=data) as response:
                    if response.status != 200:
                        logger.error(f"Failed to get upload URL: {await response.text()}")
                        return None
                    
                    upload_data = await response.json()
                    if upload_data.get('code') != 0:
                        logger.error(f"API error: {upload_data}")
                        return None
                    
                    upload_url = upload_data['data']['upload_url']
                    file_token = upload_data['data']['file_token']
                    
                    # Upload the file
                    with open(image_path, 'rb') as f:
                        file_data = f.read()
                    
                    async with session.put(upload_url, data=file_data, headers={
                        'Content-Type': 'image/png'
                    }) as upload_response:
                        if upload_response.status not in [200, 201]:
                            logger.error(f"Failed to upload file: {await upload_response.text()}")
                            return None
                    
                    return file_token
                    
        except Exception as e:
            logger.error(f"Error uploading image: {e}")
            return None
    
    async def create_multiview_task(self, images: Dict[str, Path], 
                                   model_version: str = "v3.1-20260211",
                                   texture: bool = True,
                                   pbr: bool = True,
                                   texture_quality: str = "standard",
                                   geometry_quality: str = "standard",
                                   face_limit: Optional[int] = None,
                                   texture_alignment: str = "original_image",
                                   orientation: str = "default",
                                   auto_size: bool = False,
                                   quad: bool = False,
                                   smart_low_poly: bool = False,
                                   generate_parts: bool = False,
                                   model_seed: Optional[int] = None,
                                   texture_seed: Optional[int] = None,
                                   export_uv: bool = True) -> Optional[str]:
        """Create a multiview to 3D model task using Tripo API v3"""
        try:
            # Upload all images and get file tokens
            file_tokens = {}
            view_mapping = {
                'front': 'front',
                'back': 'back', 
                'left': 'left',
                'right': 'right'
            }
            
            for view_name, image_path in images.items():
                if view_name in view_mapping:
                    token = await self.upload_image(image_path)
                    if token:
                        file_tokens[view_mapping[view_name]] = token
                        logger.info(f"✅ Uploaded {view_name} view: {token[:8]}...")
                    else:
                        logger.warning(f"⚠️ Failed to upload {view_name} view")
            
            if not file_tokens:
                logger.error("No images uploaded successfully")
                return None
            
            # Build request payload using view-key format (recommended)
            inputs = []
            for view_name, token in file_tokens.items():
                inputs.append({view_name: token})
            
            payload = {
                "inputs": inputs,
                "model": model_version,
                "texture": texture,
                "pbr": pbr,
                "texture_alignment": texture_alignment,
                "orientation": orientation,
                "auto_size": auto_size,
                "quad": quad,
                "smart_low_poly": smart_low_poly,
                "generate_parts": generate_parts,
                "export_uv": export_uv
            }
            
            # Add optional parameters
            if face_limit:
                payload["face_limit"] = face_limit
            if texture_quality:
                payload["texture_quality"] = texture_quality
            if geometry_quality:
                payload["geometry_quality"] = geometry_quality
            if model_seed is not None:
                payload["model_seed"] = model_seed
            if texture_seed is not None:
                payload["texture_seed"] = texture_seed
            
            # For v3.0+ features, add compression if needed
            if model_version >= "v3.0":
                payload["compress"] = "geometry"
            
            logger.info(f"📤 Creating multiview task with {len(file_tokens)} views")
            logger.debug(f"Payload: {json.dumps(payload, indent=2)}")
            
            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url}/generation/multiview-to-model"
                
                async with session.post(url, headers=self.headers, json=payload) as response:
                    response_text = await response.text()
                    
                    if response.status != 200:
                        logger.error(f"API error {response.status}: {response_text}")
                        return None
                    
                    result = json.loads(response_text)
                    if result.get('code') != 0:
                        logger.error(f"API error: {result}")
                        return None
                    
                    task_id = result['data']['task_id']
                    logger.info(f"✅ Task created: {task_id}")
                    return task_id
                    
        except Exception as e:
            logger.error(f"Error creating task: {e}")
            return None
    
    async def get_task_status(self, task_id: str) -> Dict:
        """Get task status from Tripo API"""
        try:
            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url}/task/status/{task_id}"
                
                async with session.get(url, headers=self.headers) as response:
                    if response.status != 200:
                        logger.error(f"Status check failed: {await response.text()}")
                        return {'status': 'error', 'message': 'Failed to check status'}
                    
                    result = await response.json()
                    if result.get('code') != 0:
                        return {'status': 'error', 'message': result.get('message', 'Unknown error')}
                    
                    data = result.get('data', {})
                    status = data.get('status', 'unknown')
                    
                    # Process the response
                    response_data = {
                        'status': status,
                        'progress': data.get('progress', 0),
                        'message': data.get('message', '')
                    }
                    
                    # If successful, get the output
                    if status == 'success':
                        output = data.get('output', {})
                        model_url = output.get('model_url')
                        rendered_image_url = output.get('rendered_image_url')
                        
                        response_data['output'] = {
                            'model_url': model_url,
                            'rendered_image_url': rendered_image_url
                        }
                        
                        # Download the model if available
                        if model_url:
                            local_path = await self.download_model(model_url, task_id)
                            if local_path:
                                response_data['local_model_path'] = local_path
                    
                    return response_data
                    
        except Exception as e:
            logger.error(f"Error getting task status: {e}")
            return {'status': 'error', 'message': str(e)}
    
    async def download_model(self, model_url: str, task_id: str) -> Optional[str]:
        """Download the generated model"""
        try:
            # Create filename from task_id
            filename = f"{task_id}.glb"
            filepath = Config.MODEL_OUTPUT_DIR / filename
            
            async with aiohttp.ClientSession() as session:
                async with session.get(model_url) as response:
                    if response.status == 200:
                        content = await response.read()
                        with open(filepath, 'wb') as f:
                            f.write(content)
                        logger.info(f"✅ Model downloaded: {filepath}")
                        return str(filepath)
                    else:
                        logger.error(f"Failed to download model: {response.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"Error downloading model: {e}")
            return None

# ============================================
# FLASK ROUTES
# ============================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/generate', methods=['POST'])
def generate_3d():
    try:
        # Check API key
        if not Config.TRIPO_API_KEY:
            return jsonify({'error': 'TRIPO_API_KEY not configured in .env file'}), 500
        
        # Validate front view
        if 'front' not in request.files:
            return jsonify({'error': 'Front view image is required'}), 400
        
        front_file = request.files['front']
        if front_file.filename == '':
            return jsonify({'error': 'No file selected for front view'}), 400
        
        # Save uploaded files
        uploaded_files = {}
        for view_name in ['front', 'back', 'left', 'right']:
            file = request.files.get(view_name)
            if file and file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(f"{view_name}_{int(time.time())}_{file.filename}")
                filepath = Config.UPLOAD_DIR / filename
                file.save(str(filepath))
                uploaded_files[view_name] = filepath
                logger.info(f"📁 Saved {view_name} view: {filepath}")
        
        if not uploaded_files:
            return jsonify({'error': 'No valid images uploaded'}), 400
        
        # Check if at least front view is present
        if 'front' not in uploaded_files:
            return jsonify({'error': 'Front view is required'}), 400
        
        # Check if at least 2 images (front + at least one more)
        if len(uploaded_files) < 2:
            logger.warning("⚠️ Only one image uploaded. For best results, upload at least 2 views.")
        
        # Get model parameters from request
        model_version = request.form.get('model_version', 'v3.1-20260211')
        texture = request.form.get('texture', 'true').lower() == 'true'
        pbr = request.form.get('pbr', 'true').lower() == 'true'
        texture_quality = request.form.get('texture_quality', 'standard')
        geometry_quality = request.form.get('geometry_quality', 'standard')
        texture_alignment = request.form.get('texture_alignment', 'original_image')
        orientation = request.form.get('orientation', 'default')
        auto_size = request.form.get('auto_size', 'false').lower() == 'true'
        quad = request.form.get('quad', 'false').lower() == 'true'
        smart_low_poly = request.form.get('smart_low_poly', 'false').lower() == 'true'
        generate_parts = request.form.get('generate_parts', 'false').lower() == 'true'
        export_uv = request.form.get('export_uv', 'true').lower() == 'true'
        
        # Get face limit if specified
        face_limit = request.form.get('face_limit')
        if face_limit:
            try:
                face_limit = int(face_limit)
            except ValueError:
                face_limit = None
        
        # Create API client and task
        logger.info("🚀 Creating REAL Tripo v3 task...")
        
        client = TripoAPIClient(Config.TRIPO_API_KEY, Config.TRIPO_BASE_URL)
        
        try:
            # Run async task creation
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            task_id = loop.run_until_complete(
                client.create_multiview_task(
                    images=uploaded_files,
                    model_version=model_version,
                    texture=texture,
                    pbr=pbr,
                    texture_quality=texture_quality,
                    geometry_quality=geometry_quality,
                    face_limit=face_limit,
                    texture_alignment=texture_alignment,
                    orientation=orientation,
                    auto_size=auto_size,
                    quad=quad,
                    smart_low_poly=smart_low_poly,
                    generate_parts=generate_parts,
                    export_uv=export_uv
                )
            )
            loop.close()
            
        except Exception as e:
            logger.error(f"Async execution failed: {e}")
            return jsonify({'error': f'Failed to create task: {str(e)}'}), 500
        
        if not task_id:
            return jsonify({'error': 'Failed to create Tripo task'}), 500
        
        # Store task info
        task_progress[task_id] = {
            'progress': 10,
            'status': 'queued',
            'message': 'Task queued for processing',
            'start_time': time.time(),
            'uploaded_files': {k: str(v) for k, v in uploaded_files.items()},
            'is_real': True
        }
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': 'Real Tripo v3 task created successfully',
            'uploaded_views': list(uploaded_files.keys()),
            'mode': 'real'
        })
        
    except Exception as e:
        logger.error(f"Error in generate_3d: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/task/<task_id>', methods=['GET'])
def check_status(task_id):
    try:
        # Check if demo mode
        if task_id.startswith('demo_'):
            return simulate_demo_progress(task_id)
        
        if not Config.TRIPO_API_KEY:
            return jsonify({'error': 'TRIPO_API_KEY not configured'}), 500
        
        # Check if we already have a successful result cached
        if task_id in task_progress:
            task_data = task_progress[task_id]
            if task_data.get('status') == 'success':
                return jsonify({
                    'status': 'success',
                    'progress': 100,
                    'message': '✅ 3D model generated successfully!',
                    'result': task_data.get('result')
                })
        
        logger.info(f"📊 Polling real task: {task_id}")
        
        client = TripoAPIClient(Config.TRIPO_API_KEY, Config.TRIPO_BASE_URL)
        
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = loop.run_until_complete(client.get_task_status(task_id))
            loop.close()
        except Exception as e:
            return jsonify({'error': f'Async polling failed: {str(e)}'}), 500
        
        if result.get('status') == 'success':
            # Update task progress
            if task_id not in task_progress:
                task_progress[task_id] = {}
            
            output = result.get('output', {})
            model_url = output.get('model_url')
            local_path = result.get('local_model_path')
            
            # Build result
            result_data = {
                'model': model_url
            }
            
            # If we have a local copy, serve it
            if local_path:
                filename = os.path.basename(local_path)
                result_data['model'] = f'/static/models/{filename}'
                result_data['local_path'] = local_path
            
            task_progress[task_id]['status'] = 'success'
            task_progress[task_id]['result'] = result_data
            task_progress[task_id]['progress'] = 100
            
            return jsonify({
                'status': 'success',
                'progress': 100,
                'message': '✅ 3D model generated successfully!',
                'result': result_data
            })
            
        elif result.get('status') in ['failed', 'error']:
            return jsonify({
                'status': 'failed',
                'progress': 100,
                'message': f"❌ Generation failed: {result.get('message', 'Unknown error')}"
            })
            
        else:
            # Still processing
            progress = result.get('progress', 50)
            status_text = 'PROCESSING' if result.get('status') != 'queued' else 'QUEUED'
            
            # Update stored progress
            if task_id in task_progress:
                task_progress[task_id]['progress'] = progress
                task_progress[task_id]['status'] = status_text.lower()
                task_progress[task_id]['message'] = result.get('message', 'Processing...')
            
            return jsonify({
                'status': status_text.lower(),
                'progress': progress,
                'message': result.get('message', 'Processing images and generating 3D model...')
            })
        
    except Exception as e:
        logger.error(f"Error checking status: {e}")
        return jsonify({'error': str(e)}), 500

def simulate_demo_progress(task_id):
    """Simulate progress for demo mode"""
    try:
        if task_id not in task_progress:
            task_progress[task_id] = {
                'progress': 10,
                'status': 'queued',
                'message': 'Task queued for processing',
                'start_time': time.time()
            }
        
        progress_data = task_progress[task_id]
        elapsed = int(time.time() - progress_data['start_time'])
        
        if elapsed < 3:
            progress_data['progress'] = 30
            progress_data['status'] = 'running'
            progress_data['message'] = 'Processing images...'
        elif elapsed < 6:
            progress_data['progress'] = 60
            progress_data['status'] = 'running'
            progress_data['message'] = 'Generating geometry...'
        elif elapsed < 10:
            progress_data['progress'] = 85
            progress_data['status'] = 'running'
            progress_data['message'] = 'Applying textures...'
        else:
            progress_data['progress'] = 100
            progress_data['status'] = 'success'
            progress_data['message'] = '✅ 3D model loaded successfully! (Demo Mode)'
            progress_data['result'] = {
                'model': 'https://modelviewer.dev/shared-assets/models/Astronaut.glb'
            }
            
            return jsonify({
                'status': 'success',
                'progress': 100,
                'message': progress_data['message'],
                'result': progress_data['result']
            })
        
        return jsonify({
            'status': progress_data['status'],
            'progress': progress_data['progress'],
            'message': progress_data['message']
        })
        
    except Exception as e:
        logger.error(f"Error in simulate_demo_progress: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/static/models/<filename>')
def serve_model(filename):
    try:
        return send_from_directory(Config.MODEL_OUTPUT_DIR, filename)
    except Exception as e:
        logger.error(f"Error serving model: {e}")
        return jsonify({'error': 'Model not found'}), 404

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'mode': Config.MODE,
        'api_key_configured': bool(Config.TRIPO_API_KEY),
        'api_version': 'v3'
    })

@app.route('/api/models', methods=['GET'])
def list_models():
    """List all generated models"""
    try:
        models = []
        for file in Config.MODEL_OUTPUT_DIR.glob('*.glb'):
            models.append({
                'filename': file.name,
                'size': file.stat().st_size,
                'modified': datetime.fromtimestamp(file.stat().st_mtime).isoformat()
            })
        return jsonify({'models': models})
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Starting 3D AI Model Generator (Tripo v3)")
    print(f"🎯 Mode: {Config.MODE.upper()}")
    print("🌐 Server running at: http://localhost:5000")
    print("📡 API Endpoint: POST /api/generate")
    print("📡 Status Endpoint: GET /api/task/<task_id>")
    print("=" * 60)
    
    if not Config.TRIPO_API_KEY or Config.TRIPO_API_KEY == 'your_api_key_here':
        print("⚠️  WARNING: TRIPO_API_KEY not set in .env file")
        print("   Please add: TRIPO_API_KEY=your_api_key_here")
        print("   Get your API key from: https://platform.tripo3d.ai")
        print("   For testing, set MODE=demo in .env file")
    else:
        print(f"✅ API Key configured: {Config.TRIPO_API_KEY[:8]}...")
    
    app.run(debug=True, host='0.0.0.0', port=5000)