"""
Flask OCR Application

Main application module with Flask application factory pattern,
providing structured configuration, error handling, and routing.
"""

import os
import sys
import json
import uuid
import shutil
import threading
import time
from pathlib import Path
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Dict, Optional, Callable

from flask import (
    Flask, render_template, request, jsonify, 
    send_from_directory, send_file, g
)

from config import (
    get_config, AppConfig, init_directories,
    generate_secret_key
)
from exceptions import (
    OCRException, FileUploadError, InvalidFileError, 
    FileTooLargeError, EmptyFileError,
    TaskError, TaskNotFoundError, TaskAlreadyRunningError,
    ProviderError, ProviderInitializationError,
    ErrorCode, get_error_response
)
from logging_config import setup_app_logging, get_logger


# Thread-safe tasks storage
_tasks_lock = threading.Lock()
_tasks: Dict[str, Dict[str, Any]] = {}
_tasks_file_lock = threading.Lock()


def create_app(config: Optional[AppConfig] = None) -> Flask:
    """
    Application factory for creating Flask app instances.
    
    Args:
        config: Optional AppConfig instance. If None, loads from file.
        
    Returns:
        Configured Flask application instance
    """
    app = Flask(__name__)
    
    # Load configuration
    app_config = config or get_config()
    
    # Configure Flask app
    _configure_flask_app(app, app_config)
    
    # Initialize directories
    init_directories(app_config)
    
    # Set up logging
    setup_app_logging(
        log_file="app.log",
        level="DEBUG" if app_config.debug_mode else "INFO"
    )
    
    # Register error handlers
    _register_error_handlers(app)
    
    # Register routes
    _register_routes(app)
    
    # Register before/after request handlers
    _register_request_handlers(app)
    
    # Store config in app context
    app.config['APP_CONFIG'] = app_config
    
    return app


def _configure_flask_app(app: Flask, config: AppConfig) -> None:
    """Configure Flask application settings."""
    # Secret key
    secret_key = config.flask.secret_key or generate_secret_key()
    app.secret_key = secret_key
    
    # File upload settings
    app.config['UPLOAD_FOLDER'] = config.flask.upload_folder
    app.config['MAX_CONTENT_LENGTH'] = config.flask.max_content_length
    app.config['ALLOWED_EXTENSIONS'] = config.flask.allowed_extensions
    
    # Session settings
    app.config['SESSION_COOKIE_SECURE'] = config.flask.session_cookie_secure
    app.config['SESSION_COOKIE_HTTP_ONLY'] = config.flask.session_cookie_http_only
    app.config['SESSION_COOKIE_SAMESITE'] = config.flask.session_cookie_samesite
    
    # Performance settings
    app.config['THREADED'] = config.flask.threaded
    
    # Disable template auto-reload in production
    app.config['TEMPLATES_AUTO_RELOAD'] = config.is_development


def _register_error_handlers(app: Flask) -> None:
    """Register custom error handlers."""
    
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({
            'success': False,
            'error': {
                'code': ErrorCode.BAD_REQUEST,
                'message': str(error.description) if hasattr(error, 'description') else 'Bad request'
            }
        }), 400
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            'success': False,
            'error': {
                'code': ErrorCode.NOT_FOUND,
                'message': 'Resource not found'
            }
        }), 404
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({
            'success': False,
            'error': {
                'code': ErrorCode.FILE_TOO_LARGE,
                'message': 'File too large'
            }
        }), 413
    
    @app.errorhandler(500)
    def internal_error(error):
        logger = get_logger(__name__)
        logger.error(f"Internal server error: {error}")
        
        return jsonify({
            'success': False,
            'error': {
                'code': ErrorCode.INTERNAL_ERROR,
                'message': 'Internal server error'
            }
        }), 500
    
    @app.errorhandler(OCRException)
    def handle_ocr_exception(error):
        return jsonify(error.to_dict()), 400


def _register_request_handlers(app: Flask) -> None:
    """Register before/after request handlers."""
    
    @app.before_request
    def before_request():
        """Set up request context."""
        g.request_start_time = datetime.now()
        g.task_id = None
    
    @app.after_request
    def after_request(response):
        """Add headers and log request."""
        # Add security headers
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'SAMEORIGIN'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        
        return response


def _register_routes(app: Flask) -> None:
    """Register all application routes."""
    
    # Import providers here to avoid circular imports
    from providers import get_provider, ProviderConfig
    
    def get_app_config() -> AppConfig:
        """Get app config from Flask app."""
        return app.config.get('APP_CONFIG', get_config())
    
    def allowed_file(filename: str, allowed_extensions: set) -> bool:
        """Check if file extension is allowed."""
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in allowed_extensions
    
    def cleanup_old_tasks():
        """Remove tasks that have been completed/stopped for too long."""
        config = get_app_config()
        cutoff = datetime.now() - timedelta(
            minutes=config.ocr.task_timeout_minutes
        )

        with _tasks_lock:
            tasks_to_remove = []
            for task_id, task in _tasks.items():
                if task['status'] in ['completed', 'error', 'stopped']:
                    end_time_str = task.get('end_time')
                    if end_time_str:
                        try:
                            end_time = datetime.fromisoformat(end_time_str)
                            if end_time < cutoff:
                                tasks_to_remove.append(task_id)
                        except (ValueError, TypeError):
                            tasks_to_remove.append(task_id)
                    else:
                        # If no end_time, check start_time as fallback
                        start_time_str = task.get('start_time')
                        if start_time_str:
                            try:
                                start_time = datetime.fromisoformat(start_time_str)
                                if start_time < cutoff:
                                    tasks_to_remove.append(task_id)
                            except (ValueError, TypeError):
                                tasks_to_remove.append(task_id)

            for task_id in tasks_to_remove:
                # Also remove associated file if it exists
                task = _tasks.get(task_id)
                if task and 'file_path' in task:
                    file_path = task['file_path']
                    try:
                        if os.path.exists(file_path):
                            os.remove(file_path)
                            print(f"Removed old task file: {file_path}")
                    except Exception as e:
                        print(f"Error removing old task file {file_path}: {e}")

                del _tasks[task_id]

            return len(tasks_to_remove)
    
    def cleanup_zip_files():
        """Remove orphaned zip files."""
        import glob
        zip_files = glob.glob('ocr_results*.zip')
        config = get_app_config()
        max_age = config.ocr.zip_cleanup_hours * 3600
        
        for zip_file in zip_files:
            try:
                file_age = os.path.getmtime(zip_file)
                if (datetime.now().timestamp() - file_age) > max_age:
                    os.remove(zip_file)
                    print(f"Removed orphaned zip file: {zip_file}")
            except Exception as e:
                print(f"Error removing zip file {zip_file}: {e}")
    
    # Cleanup old tasks periodically
    def start_cleanup_scheduler():
        """Start background task for cleanup."""
        def cleanup_loop():
            while True:
                try:
                    cleanup_old_tasks()
                    cleanup_zip_files()
                except Exception as e:
                    print(f"Cleanup error: {e}")
                time.sleep(300)  # Run every 5 minutes
        
        thread = threading.Thread(target=cleanup_loop, daemon=True)
        thread.start()
    
    # Start cleanup scheduler
    with app.app_context():
        start_cleanup_scheduler()
    
    def update_task_progress(task_id: str, progress: int, total_pages: int,
                             message: str, status: str = 'running', 
                             current_page: Optional[int] = None,
                             page_states: Optional[Dict[str, str]] = None) -> None:
        """Update task progress in thread-safe manner."""
        with _tasks_lock:
            if task_id in _tasks:
                # Prevent updating status of completed/errored/stopped tasks
                current_status = _tasks[task_id].get('status', 'unknown')
                if current_status in ['completed', 'error', 'stopped'] and status not in ['completed', 'error', 'stopped']:
                    # Don't allow reverting from final state
                    pass
                else:
                    _tasks[task_id]['progress'] = progress
                    if total_pages > 0:
                        _tasks[task_id]['total_pages'] = total_pages
                    
                    if current_page is not None:
                        _tasks[task_id]['current_page'] = current_page
                    
                    if page_states is not None:
                        if 'page_states' not in _tasks[task_id]:
                            _tasks[task_id]['page_states'] = {}
                        _tasks[task_id]['page_states'].update(page_states)
                    
                    _tasks[task_id]['message'] = message
                    
                    if status:
                        _tasks[task_id]['status'] = status
                    
                    if status in ['completed', 'error', 'stopped']:
                        _tasks[task_id]['end_time'] = datetime.now().isoformat()
    
    def get_task_status(task_id: str) -> str:
        """Get task status in thread-safe manner."""
        with _tasks_lock:
            return _tasks.get(task_id, {}).get('status', 'not_found')
    
    def run_ocr_background_wrapper(pdf_path: str, task_id: str, 
                                   model_id: Optional[str] = None,
                                   selected_provider: Optional[str] = None,
                                   use_parallel: Optional[bool] = None) -> None:
        """Wrapper for running OCR in background thread."""
        from ocr_pdf import run_ocr
        
        # Load config for the thread
        config = get_app_config()
        
        # Use selected provider from config if not provided
        provider_name = selected_provider or config.selected_provider
        
        # Get provider config
        provider_config = config.get_provider_config(provider_name)
        if not provider_config:
            error_msg = f"Provider '{provider_name}' not configured"
            update_task_progress(task_id, 0, 0, error_msg, status='error')
            return
        
        try:
            # Ensure the timeout is an integer before passing it to run_ocr
            timeout_int = provider_config.timeout
            if isinstance(provider_config.timeout, str):
                timeout_int = int(provider_config.timeout)
            elif not isinstance(provider_config.timeout, int):
                timeout_int = int(provider_config.timeout)
            
            run_ocr(
                pdf_path,
                progress_callback=update_task_progress,
                task_id=task_id,
                model_id=model_id or provider_config.model,
                get_status_callback=get_task_status,
                selected_provider=provider_name,
                base_url=provider_config.base_url,
                api_key=provider_config.api_key,
                timeout=timeout_int,
                use_parallel=use_parallel
            )
        except Exception as e:
            print(f"Background thread error: {e}")
            update_task_progress(task_id, 0, 0, f"System Error: {str(e)}", status='error')
    
    # ==================== Routes ====================
    
    @app.route('/')
    def index():
        """Render main page."""
        return render_template('index.html')
    
    @app.route('/upload', methods=['POST'])
    def upload_file():
        """Upload a PDF file for OCR processing."""
        logger = get_logger(__name__)
        
        # Check for file part
        if 'file' not in request.files:
            raise FileUploadError("No file part in request")
        
        file = request.files['file']
        
        # Get allowed extensions from config
        config = get_app_config()
        allowed_extensions = config.flask.allowed_extensions
        
        if file.filename == '' or file.filename is None:
            raise FileUploadError("No file selected")
        
        if not allowed_file(file.filename, allowed_extensions):
            raise InvalidFileError(
                file.filename, 
                allowed_extensions=allowed_extensions
            )
        
        # Generate secure filename and save
        task_id = str(uuid.uuid4())
        filename = _secure_filename(file.filename)
        upload_folder = config.flask.upload_folder
        
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)
        
        # Validate file
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            os.remove(filepath)
            raise EmptyFileError(filename)
        
        if file_size > config.flask.max_content_length:
            os.remove(filepath)
            raise FileTooLargeError(
                filename, 
                file_size, 
                config.flask.max_content_length
            )
        
        # Create task record
        with _tasks_lock:
            _tasks[task_id] = {
                'id': task_id,
                'status': 'uploaded',
                'current_page': 0,
                'total_pages': 0,
                'page_states': {},
                'progress': 0,
                'message': 'File uploaded. Ready to process.',
                'start_time': datetime.now().isoformat(),
                'end_time': None,
                'file_name': filename,
                'file_path': filepath
            }
        
        logger.info(f"File uploaded: {filename}", extra={
            'task_id': task_id,
            'file_name': filename,
            'file_size': file_size
        })
        
        return jsonify({
            'message': 'File uploaded successfully',
            'file_name': filename,
            'task_id': task_id,
            'status': 'uploaded'
        })
    
    @app.route('/process/<task_id>', methods=['POST'])
    def process_file(task_id: str):
        """Start OCR processing for a task."""
        logger = get_logger(__name__)
        config = get_app_config()
        
        # Check task exists
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            if task['status'] == 'running':
                raise TaskAlreadyRunningError(task_id)
        
        # Get configuration from request or use defaults
        config_update = request.get_json(silent=True) or {}
        
        # Determine provider to use
        selected_provider = config_update.get('selected_provider', config.selected_provider)
        
        # Get provider config
        provider_config = config.get_provider_config(selected_provider)
        if not provider_config:
            raise ProviderInitializationError(
                selected_provider,
                f"{selected_provider}_base_url"
            )
        
        # Update provider config from request if provided
        base_url = config_update.get(f'{selected_provider}_base_url', provider_config.base_url)
        api_key = config_update.get(f'{selected_provider}_api_key', provider_config.api_key)
        model_id = config_update.get('qwen_vl_model', provider_config.model)
        timeout = config_update.get('timeout', provider_config.timeout)
        
        # Validate provider can be initialized
        try:
            # Ensure timeout is an integer, converting from string if necessary
            timeout_int = timeout
            if isinstance(timeout, str):
                timeout_int = int(timeout)
            elif not isinstance(timeout, int):
                timeout_int = int(timeout)
            
            pc = ProviderConfig(
                base_url=base_url,
                api_key=api_key,
                model=model_id,
                timeout=timeout_int
            )
            provider = get_provider(selected_provider, config=pc)
            
            if not provider.initialize():
                raise ProviderInitializationError(selected_provider, base_url)
            
            available_models = provider.get_available_models()
            if model_id and model_id not in available_models:
                # Try to find best vision model
                best_model = provider.get_best_vision_model(fallback=model_id)
                if best_model != model_id:
                    logger.info(f"Model '{model_id}' not available, using '{best_model}'")
                    model_id = best_model
            
            provider.cleanup()
            
        except ValueError as e:
            raise ProviderInitializationError(selected_provider, base_url, str(e))
        
        # Update task status
        with _tasks_lock:
            task = _tasks[task_id]
            task['status'] = 'running'
            task['message'] = 'Starting OCR process...'
            task['file_path'] = task['file_path']
        
        logger.info(f"Starting OCR processing", extra={
            'task_id': task_id,
            'provider': selected_provider,
            'model': model_id,
            'use_parallel': config_update.get('use_parallel', config.ocr.parallel_processing)
        })
        
        # Start background processing
        thread = threading.Thread(
            target=run_ocr_background_wrapper,
            args=(task['file_path'], task_id, model_id, selected_provider, config_update.get('use_parallel'))
        )
        thread.start()
        
        return jsonify({
            'message': 'OCR processing started',
            'task_id': task_id,
            'status': 'running'
        })
    
    @app.route('/progress/<task_id>')
    def get_progress(task_id: str):
        """Get processing progress for a task."""
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            return jsonify(task)
    
    @app.route('/pause/<task_id>', methods=['POST'])
    def pause_task(task_id: str):
        """Pause a running task."""
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            current_status = task['status']
            
            if current_status == 'running':
                task['status'] = 'paused'
                task['message'] = 'Processing paused by user.'
                return jsonify({'message': 'Task paused'})
            elif current_status == 'paused':
                return jsonify({'message': 'Task already paused'})
            elif current_status == 'completed':
                return jsonify({'error': 'Cannot pause completed task'}), 400
            elif current_status == 'stopped':
                return jsonify({'error': 'Cannot pause stopped task'}), 400
            else:
                return jsonify({'error': f'Cannot pause task in status: {current_status}'}), 400
    
    @app.route('/resume/<task_id>', methods=['POST'])
    def resume_task(task_id: str):
        """Resume a paused task."""
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            current_status = task['status']
            
            if current_status == 'paused':
                task['status'] = 'running'
                task['message'] = 'Processing resumed.'
                return jsonify({'message': 'Task resumed'})
            elif current_status == 'running':
                return jsonify({'message': 'Task already running'})
            elif current_status == 'completed':
                return jsonify({'error': 'Cannot resume completed task'}), 400
            elif current_status == 'stopped':
                return jsonify({'error': 'Cannot resume stopped task'}), 400
            else:
                return jsonify({'error': f'Cannot resume task in status: {current_status}'}), 400
    
    @app.route('/stop/<task_id>', methods=['POST'])
    def stop_task(task_id: str):
        """Stop a running task."""
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            current_status = task['status']
            
            if current_status in ['running', 'paused']:
                task['status'] = 'stopped'
                task['message'] = 'Processing stopped by user.'
                return jsonify({'message': 'Task stop request sent'})
            elif current_status == 'stopped':
                return jsonify({'message': 'Task already stopped'})
            elif current_status == 'completed':
                return jsonify({'error': 'Cannot stop completed task'}), 400
            else:
                return jsonify({'error': f'Cannot stop task in status: {current_status}'}), 400
    
    @app.route('/results')
    def get_results():
        """Get OCR results."""
        results_dir = 'ocr_output'
        
        if not os.path.exists(results_dir):
            return jsonify({'files': [], 'total_files': 0})
        
        files = []
        for filename in os.listdir(results_dir):
            if filename.endswith('.md'):
                filepath = os.path.join(results_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    files.append({
                        'name': filename,
                        'content': content,
                        'size': os.path.getsize(filepath)
                    })
                except Exception as e:
                    print(f"Error reading file {filename}: {e}")
        
        # Sort files by name
        files.sort(key=lambda x: x['name'])
        
        return jsonify({
            'files': files,
            'total_files': len(files)
        })
    
    @app.route('/results/clear', methods=['POST'])
    def clear_results():
        """Clear OCR results."""
        results_dir = 'ocr_output'
        
        try:
            if os.path.exists(results_dir):
                shutil.rmtree(results_dir)
                os.makedirs(results_dir)
            return jsonify({'message': 'Results cleared successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/results/download_all')
    def download_all():
        """Download all results as ZIP."""
        results_dir = 'ocr_output'
        
        if not os.path.exists(results_dir) or not os.listdir(results_dir):
            return jsonify({'error': 'No results to download'}), 404
        
        try:
            # Create a zip file
            zip_path = 'ocr_results'
            shutil.make_archive(zip_path, 'zip', results_dir)
            zip_file = zip_path + '.zip'
            
            # Send the file
            response = send_file(zip_file, as_attachment=True)
            
            # Cleanup after send
            def cleanup_after_send():
                try:
                    if os.path.exists(zip_file):
                        os.remove(zip_file)
                        print(f"Cleaned up zip file: {zip_file}")
                except Exception as e:
                    print(f"Error cleaning up zip file: {e}")
            
            response.call_on_close(cleanup_after_send)
            
            return response
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/download/<filename>')
    def download_file(filename: str):
        """Download a single result file."""
        results_dir = 'ocr_output'
        filepath = os.path.join(results_dir, filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        return send_from_directory(results_dir, filename, as_attachment=True)
    
    @app.route('/config', methods=['GET', 'POST'])
    def config_route():
        """Get or update configuration."""
        config = get_app_config()
        
        if request.method == 'POST':
            config_data = request.json
            
            # Update selected provider
            if 'selected_provider' in config_data:
                config.selected_provider = config_data['selected_provider']
            
            # Update parallel processing
            if 'parallel_processing' in config_data:
                config.ocr.parallel_processing = bool(config_data['parallel_processing'])
            
            # Update provider configurations
            provider_keys = ['lmstudio', 'ollama', 'gemini', 'cerebras']
            
            for provider in provider_keys:
                provider_config = config.get_provider_config(provider)
                if not provider_config:
                    continue
                
                base_url_key = f'{provider}_base_url'
                api_key_key = f'{provider}_api_key'
                model_key = f'{provider}_model'
                timeout_key = f'{provider}_timeout'
                
                if base_url_key in config_data:
                    provider_config.base_url = config_data[base_url_key]
                if api_key_key in config_data:
                    provider_config.api_key = config_data[api_key_key]
                if model_key in config_data:
                    provider_config.model = config_data[model_key]
                if timeout_key in config_data:
                    try:
                        provider_config.timeout = int(config_data[timeout_key])
                    except (ValueError, TypeError):
                        pass
                
                config.set_provider_config(provider, provider_config)
            
            # Save configuration
            config.to_file()
            
            return jsonify({'message': 'Configuration updated successfully'})
        
        # GET request - return configuration
        return jsonify(_config_to_dict(config))
    
    @app.route('/models')
    def list_models():
        """List available models for a provider."""
        config = get_app_config()
        
        # Get parameters from request
        provider_name = request.args.get('provider', config.selected_provider)
        base_url = request.args.get('base_url')
        api_key = request.args.get('api_key')
        
        print(f"[DEBUG] list_models called - provider: {provider_name}, has_api_key: {bool(api_key)}")
        
        # Use config values if not provided
        provider_config = config.get_provider_config(provider_name)
        if provider_config:
            if not base_url:
                base_url = provider_config.base_url
            if not api_key:
                api_key = provider_config.api_key
        
        print(f"[DEBUG] Using api_key: {repr(api_key)}")
        
        # Get provider and models
        try:
            pc = ProviderConfig(
                base_url=base_url or '',
                api_key=api_key or '',
                model='',
                timeout=300
            )
            provider = get_provider(provider_name, config=pc)
            
            if not provider.initialize():
                print(f"[DEBUG] Provider initialization failed")
                return jsonify([])
            
            model_ids = provider.get_available_models()
            print(f"[DEBUG] Got {len(model_ids)} models: {model_ids}")
            
            # Filter to vision models
            vision_models = []
            for model_id in model_ids:
                if provider.is_vision_model(model_id):
                    vision_models.append({
                        'id': model_id,
                        'is_vision': True
                    })
            
            provider.cleanup()
            
            return jsonify(vision_models)
            
        except ValueError as e:
            print(f"[DEBUG] Error getting models for provider '{provider_name}': {e}")
            return jsonify([])
        except Exception as e:
            print(f"[DEBUG] Exception getting models: {e}")
            return jsonify([])


def _secure_filename(filename: str) -> str:
    """Secure filename using werkzeug's secure_filename."""
    from werkzeug.utils import secure_filename
    return secure_filename(filename)


def _config_to_dict(config: AppConfig) -> Dict[str, Any]:
    """Convert AppConfig to dictionary for JSON serialization."""
    from providers import ProviderConfig

    result = {
        'env': config.env,
        'selected_provider': config.selected_provider,
        'parallel_processing': config.ocr.parallel_processing,
        'timeout': str(config.providers[config.selected_provider].timeout),
        'qwen_vl_model': config.providers.get('lmstudio', ProviderConfig()).model
    }

    for provider_name, provider_config in config.providers.items():
        result[f'{provider_name}_base_url'] = provider_config.base_url
        result[f'{provider_name}_api_key'] = provider_config.api_key
        result[f'{provider_name}_model'] = provider_config.model
        result[f'{provider_name}_timeout'] = str(provider_config.timeout)

    return result


def load_config() -> AppConfig:
    """Load configuration from file."""
    return get_config()


def save_config(config: AppConfig) -> None:
    """Save configuration to file."""
    config.to_file()


# Create app instance for development
app = create_app()


if __name__ == '__main__':
    config = get_config()
    app.run(
        debug=config.debug_mode,
        port=5000,
        threaded=config.flask.threaded
    )

