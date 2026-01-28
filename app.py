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

from constants import TaskStatus, SessionStatus, CLEANUP_INTERVAL_SECONDS, DEFAULT_TASK_TIMEOUT_MINUTES

from flask import (
    Flask, render_template, request, jsonify,
    send_from_directory, send_file, g
)

from config import (
    get_config, AppConfig, init_directories,
    generate_secret_key, normalize_timeout
)
from metal_utils import setup_metal_environment
from exceptions import (
    OCRException, FileUploadError, InvalidFileError, 
    FileTooLargeError, EmptyFileError,
    TaskError, TaskNotFoundError, TaskAlreadyRunningError,
    ProviderError, ProviderInitializationError,
    ErrorCode, get_error_response
)
from logging_config import setup_app_logging, get_logger
from session_manager import create_session, get_session, delete_session, cancel_session, get_session_file_path


# Thread-safe tasks storage
_tasks_lock = threading.Lock()
_tasks: Dict[str, Dict[str, Any]] = {}
_tasks_file_lock = threading.Lock()

# Thread-safe cancelled sessions storage for streaming cancellation
_cancelled_sessions_lock = threading.Lock()
_cancelled_sessions: set = set()

# Completion callbacks storage
_completion_callbacks: Dict[str, Callable] = {}
_completion_callbacks_lock = threading.Lock()


def is_session_cancelled(session_id: str) -> bool:
    """Check if a session has been marked for cancellation.
    
    This function checks both the global cancelled sessions set and
    the session's internal cancel_requested flag for thread-safe
    cancellation detection during streaming operations.
    
    Args:
        session_id: The session ID to check
        
    Returns:
        True if the session is marked for cancellation, False otherwise
    """
    # Check global cancelled sessions set first (fast path)
    with _cancelled_sessions_lock:
        if session_id in _cancelled_sessions:
            return True
    
    # Also check session's internal flag for comprehensive detection
    from session_manager import get_session
    session = get_session(session_id)
    if session and session.cancel_requested:
        return True
    
    return False


def mark_session_cancelled(session_id: str) -> None:
    """Mark a session as cancelled in the global tracking set.
    
    Args:
        session_id: The session ID to mark as cancelled
    """
    with _cancelled_sessions_lock:
        _cancelled_sessions.add(session_id)


def create_app(config: Optional[AppConfig] = None) -> Flask:
    """
    Application factory for creating Flask app instances.
    
    Args:
        config: Optional AppConfig instance. If None, loads from file.

    # Setup Metal GPU environment for Apple Silicon
    setup_metal_environment()
        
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
                if task['status'] in [TaskStatus.COMPLETED.value, TaskStatus.ERROR.value, TaskStatus.STOPPED.value]:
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
                            logger = get_logger(__name__)
                            logger.info(f"Removed old task file: {file_path}")
                    except Exception as e:
                        logger = get_logger(__name__)
                        logger.error(f"Error removing old task file {file_path}: {e}")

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
                    logger = get_logger(__name__)
                    logger.info(f"Removed orphaned zip file: {zip_file}")
            except Exception as e:
                logger = get_logger(__name__)
                logger.error(f"Error removing zip file {zip_file}: {e}")

    # Cleanup old tasks periodically
    def start_cleanup_scheduler():
        """Start background task for cleanup."""
        def cleanup_loop():
            while True:
                try:
                    cleanup_old_tasks()
                    cleanup_zip_files()
                except Exception as e:
                    logger = get_logger(__name__)
                    logger.error(f"Cleanup error: {e}", exc_info=True)
                time.sleep(CLEANUP_INTERVAL_SECONDS)  # Run every 5 minutes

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
                if current_status in [TaskStatus.COMPLETED.value, TaskStatus.ERROR.value, TaskStatus.STOPPED.value] and status not in [TaskStatus.COMPLETED.value, TaskStatus.ERROR.value, TaskStatus.STOPPED.value]:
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

                    if status in [TaskStatus.COMPLETED.value, TaskStatus.ERROR.value, TaskStatus.STOPPED.value]:
                        _tasks[task_id]['end_time'] = datetime.now().isoformat()

                        # Trigger completion callback if task is completed
                        if status == TaskStatus.COMPLETED.value:
                            trigger_completion_callback(task_id, _tasks[task_id])

    def register_completion_callback(task_id: str, callback: Callable) -> None:
        """Register a callback to be triggered when a task completes."""
        with _completion_callbacks_lock:
            _completion_callbacks[task_id] = callback

    def trigger_completion_callback(task_id: str, task_data: Dict[str, Any]) -> None:
        """Trigger the completion callback for a task."""
        with _completion_callbacks_lock:
            callback = _completion_callbacks.pop(task_id, None)
            if callback:
                try:
                    callback(task_data)
                except Exception as e:
                    logger = get_logger(__name__)
                    logger.error(f"Error in completion callback for task {task_id}: {e}", exc_info=True)
    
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
            update_task_progress(task_id, 0, 0, error_msg, status=TaskStatus.ERROR.value)
            return

        # Get session ID to manage reference count
        session_id = None
        with _tasks_lock:
            task = _tasks.get(task_id)
            if task:
                session_id = task.get('session_id')

        # Increment session reference count if session exists
        if session_id:
            session = get_session(session_id)
            if session:
                session.increment_reference_count()

        try:
            # Use centralized timeout normalization
            timeout_int = normalize_timeout(provider_config.timeout)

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
                use_parallel=use_parallel,
                original_filename=task.get('original_filename', None),
                session_id=task.get('session_id', None)
            )
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Background thread error: {e}", exc_info=True)
            update_task_progress(task_id, 0, 0, f"System Error: {str(e)}", status=TaskStatus.ERROR.value)
        finally:
            # Decrement session reference count when processing is done
            if session_id:
                session = get_session(session_id)
                if session:
                    session.decrement_reference_count()

                    # Check if session was marked for cancellation and can now be deleted
                    if session.status == SessionStatus.CANCELLED_PENDING.value and session.can_delete():
                        delete_session(session_id)
    
    # ==================== Routes ====================
    
    @app.route('/')
    def index() -> str:
        """Render main page."""
        return render_template('index.html')
    
    @app.route('/upload', methods=['POST'])
    def upload_file() -> Any:
        """Upload a PDF file for OCR processing.

        This endpoint accepts a PDF file upload and creates a new processing task.
        The file is saved to a session-specific directory and a task record is created.

        Request:
            multipart/form-data with 'file' field containing the PDF

        Returns:
            JSON response with task information including task_id and session_id

        Status Codes:
            200: File uploaded successfully
            400: Invalid file or upload error
            413: File too large
        """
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

        # Create a new session for this upload
        session = create_session()
        session_id = session.id
        logger.info(f"Created session {session_id} for file upload")

        # Generate secure filename and save to session directory
        task_id = str(uuid.uuid4())
        filename = _secure_filename(file.filename)

        # Use session-specific file path
        filepath = get_session_file_path(session_id, filename)
        file.save(filepath)

        # Validate file
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            os.remove(filepath)
            delete_session(session_id)  # Clean up session if file is invalid
            raise EmptyFileError(filename)

        if file_size > config.flask.max_content_length:
            os.remove(filepath)
            delete_session(session_id)  # Clean up session if file is too large
            raise FileTooLargeError(
                filename,
                file_size,
                config.flask.max_content_length
            )

        # Associate the document with the session
        session.add_document(filepath)
        session.update_metadata('task_id', task_id)
        session.update_metadata('original_filename', filename)
        session.set_status('uploaded')

        # Create task record
        with _tasks_lock:
            _tasks[task_id] = {
                'id': task_id,
                'status': TaskStatus.UPLOADED.value,
                'current_page': 0,
                'total_pages': 0,
                'page_states': {},
                'progress': 0,
                'message': 'File uploaded. Ready to process.',
                'start_time': datetime.now().isoformat(),
                'end_time': None,
                'file_name': filename,
                'file_path': filepath,
                'original_filename': filename,  # Store original filename for output naming
                'session_id': session_id  # Link task to session
            }

        logger.info(f"File uploaded: {filename}", extra={
            'task_id': task_id,
            'file_name': filename,
            'file_size': file_size,
            'session_id': session_id
        })

        return jsonify({
            'message': 'File uploaded successfully',
            'file_name': filename,
            'task_id': task_id,
            'session_id': session_id,  # Return session ID to client
            'status': TaskStatus.UPLOADED.value
        })
    
    @app.route('/process/<task_id>', methods=['POST'])
    def process_file(task_id: str) -> Any:
        """Start OCR processing for a task.

        This endpoint initiates OCR processing for a previously uploaded file.
        It validates the provider configuration and starts processing in a background thread.

        Args:
            task_id: Unique identifier of the task to process

        Request Body (optional):
            JSON object with configuration overrides (provider, model, etc.)

        Returns:
            JSON response with task processing status

        Status Codes:
            200: Processing started successfully
            400: Invalid configuration or task state
            404: Task not found
        """
        logger = get_logger(__name__)
        config = get_app_config()
        
        # Check task exists
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            if task['status'] == TaskStatus.RUNNING.value:
                raise TaskAlreadyRunningError(task_id)
        
        # Get configuration from request or use defaults
        config_update = {}
        if request.content_type and 'application/json' in request.content_type:
            try:
                config_update = request.get_json(silent=True) or {}
            except Exception:
                config_update = {}
        elif request.data:
            # If there's data but not JSON content type, try to parse as JSON anyway
            try:
                config_update = request.get_json(silent=True) or {}
            except Exception:
                config_update = {}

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
            # Use centralized timeout normalization
            timeout_int = normalize_timeout(provider_config.timeout)

            pc = ProviderConfig(
                base_url=base_url,
                api_key=api_key,
                model=model_id,
                timeout=timeout_int
            )
            provider = get_provider(selected_provider, config=pc)

            if not provider.initialize():
                raise ProviderInitializationError(selected_provider, base_url)

            model_infos = provider.get_available_models()
            available_models = [mi.id for mi in model_infos]
            if model_id and model_id not in available_models:
                # Try to find best vision model
                best_model = provider.get_best_vision_model(fallback=model_id)
                if best_model != model_id:
                    logger.info(f"Model '{model_id}' not available, using '{best_model}'")
                    model_id = best_model

            provider.cleanup()

        except ProviderInitializationError:
            # Re-raise provider-specific errors
            raise
        except ValueError as e:
            logger.error(f"ValueError during provider initialization: {e}", exc_info=True)
            raise ProviderInitializationError(selected_provider, base_url, str(e))
        except Exception as e:
            logger.error(f"Unexpected error during provider initialization: {e}", exc_info=True)
            raise ProviderInitializationError(selected_provider, base_url, f"Unexpected error: {str(e)}")
        
        # Update task status
        with _tasks_lock:
            task = _tasks[task_id]
            task['status'] = TaskStatus.RUNNING.value
            task['message'] = 'Starting OCR process...'
            task['file_path'] = task['file_path']

            # Get session ID from task
            session_id = task.get('session_id')
            if session_id:
                session = get_session(session_id)
                if session:
                    session.set_status('processing')

        logger.info(f"Starting OCR processing", extra={
            'task_id': task_id,
            'provider': selected_provider,
            'model': model_id,
            'use_parallel': config_update.get('use_parallel', config.ocr.parallel_processing),
            'session_id': session_id
        })

        # Register completion callback to handle cleanup and notifications
        def completion_callback(task_data):
            # Log completion
            logger.info(f"OCR processing completed for task {task_id}", extra={
                'task_id': task_id,
                'status': task_data.get('status'),
                'total_pages': task_data.get('total_pages'),
                'file_name': task_data.get('file_name'),
                'message': task_data.get('message', '')
            })

            # Update session status to completed if session exists
            session_id = task_data.get('session_id')
            if session_id:
                session = get_session(session_id)
                if session:
                    session.set_status('completed')

        # Register the completion callback
        register_completion_callback(task_id, completion_callback)

        # Start background processing
        thread = threading.Thread(
            target=run_ocr_background_wrapper,
            args=(task['file_path'], task_id, model_id, selected_provider, config_update.get('use_parallel'))
        )
        thread.start()

        return jsonify({
            'message': 'OCR processing started',
            'task_id': task_id,
            'session_id': session_id,
            'status': TaskStatus.RUNNING.value
        })
    
    @app.route('/progress/<task_id>')
    def get_progress(task_id: str) -> Any:
        """Get processing progress for a task.

        This endpoint returns the current progress and status of a processing task.
        It provides detailed information about the task's current state.

        Args:
            task_id: Unique identifier of the task to check

        Returns:
            JSON response with task progress information

        Status Codes:
            200: Success
            404: Task not found
        """
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)

            # Return task data with additional metadata
            response = dict(task)

            # Add error details if task is in error state
            if task.get('status') == TaskStatus.ERROR.value:
                response['error_details'] = {
                    'message': task.get('message', 'Unknown error'),
                    'failed_pages': [k for k, v in task.get('page_states', {}).items() if v == 'error']
                }

            return jsonify(response)
    
    @app.route('/task/<task_id>', methods=['GET'])
    def get_task(task_id: str) -> Any:
        """Get task status and details - allows reconnection to running tasks.

        This endpoint returns the current status and details of a task.
        It's particularly useful for reconnecting to running tasks after page refresh.

        Args:
            task_id: Unique identifier of the task to retrieve

        Returns:
            JSON response with task information

        Status Codes:
            200: Success
            404: Task not found
        """
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                return jsonify({
                    'exists': False,
                    'message': f'Task {task_id} not found or has expired'
                }), 404

            # Return simplified task info
            return jsonify({
                'exists': True,
                'task_id': task_id,
                'status': task.get('status'),
                'progress': task.get('progress', 0),
                'message': task.get('message', ''),
                'file_name': task.get('file_name'),
                'current_page': task.get('current_page', 0),
                'total_pages': task.get('total_pages', 0),
                'page_states': task.get('page_states', {}),
                'start_time': task.get('start_time'),
                'end_time': task.get('end_time')
            })
    
    @app.route('/task/<task_id>/restart', methods=['POST'])
    def restart_task(task_id: str) -> Any:
        """Restart a stopped or errored task with the same configuration.

        This endpoint allows restarting a task that is currently in 'stopped' or 'error' status.
        The task is reset to 'uploaded' status and ready to be processed again.

        Args:
            task_id: Unique identifier of the task to restart

        Returns:
            JSON response with success or error message

        Status Codes:
            200: Task restarted successfully
            400: Cannot restart task in current state
            404: Task not found
        """
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)
            
            current_status = task.get('status')
            
            # Only allow restart from stopped or error states
            if current_status not in [TaskStatus.STOPPED.value, TaskStatus.ERROR.value]:
                return jsonify({
                    'error': f'Cannot restart task in status: {current_status}',
                    'allowed_statuses': [TaskStatus.STOPPED.value, TaskStatus.ERROR.value]
                }), 400
            
            # Check if file still exists
            file_path = task.get('file_path')
            if not file_path or not os.path.exists(file_path):
                return jsonify({
                    'error': 'Original file no longer available. Please upload again.',
                    'file_path': file_path
                }), 410  # Gone
            
            # Reset task status
            task['status'] = TaskStatus.UPLOADED.value
            task['progress'] = 0
            task['message'] = 'Ready to process again.'
            task['current_page'] = 0
            task['page_states'] = {}
            task['end_time'] = None

            # Update session status if it exists
            session_id = task.get('session_id')
            if session_id:
                session = get_session(session_id)
                if session:
                    session.set_status(SessionStatus.UPLOADED.value)

            return jsonify({
                'message': 'Task ready to restart',
                'task_id': task_id,
                'status': TaskStatus.UPLOADED.value
            })
    
    def _validate_and_update_task_status(task_id: str, new_status: str,
                                       valid_from_states: list, invalid_states: list = None) -> tuple:
        """Helper to validate state transitions and update task + session.

        Args:
            task_id: ID of the task to update
            new_status: New status to set
            valid_from_states: List of statuses that can transition to new_status
            invalid_states: List of statuses that are explicitly not allowed (takes precedence)

        Returns:
            Tuple of (success: bool, response: dict or None, status_code: int)
        """
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                return False, {'error': f'Task {task_id} not found'}, 404

            current_status = task['status']

            # Check invalid states first (takes precedence)
            if invalid_states and current_status in invalid_states:
                return False, {'error': f'Cannot {new_status} task in status: {current_status}'}, 400

            # Check valid states
            if current_status not in valid_from_states:
                return False, {'error': f'Cannot {new_status} task in status: {current_status}'}, 400

            # Update task status
            task['status'] = new_status
            task['message'] = f'Processing {new_status} by user.'

            # Update session status if it exists
            session_id = task.get('session_id')
            if session_id:
                session = get_session(session_id)
                if session:
                    # Convert task status to corresponding session status
                    if new_status == TaskStatus.RUNNING.value:
                        session.set_status(SessionStatus.PROCESSING.value)
                    elif new_status == TaskStatus.STOPPED.value:
                        session.set_status(SessionStatus.CANCELLED_PENDING.value)
                    else:
                        session.set_status(new_status)

            return True, {'message': f'Task {new_status}'}, 200

    @app.route('/pause/<task_id>', methods=['POST'])
    def pause_task(task_id: str) -> Any:
        """Pause a running task.

        This endpoint allows pausing a task that is currently in 'running' status.
        The task can be resumed later using the resume endpoint.

        Args:
            task_id: Unique identifier of the task to pause

        Returns:
            JSON response with success or error message

        Status Codes:
            200: Task paused successfully
            400: Cannot pause task in current state
            404: Task not found
        """
        success, response, status_code = _validate_and_update_task_status(
            task_id, TaskStatus.PAUSED.value, [TaskStatus.RUNNING.value], [TaskStatus.COMPLETED.value, TaskStatus.STOPPED.value]
        )

        if success:
            return jsonify(response)
        else:
            return jsonify(response), status_code

    @app.route('/resume/<task_id>', methods=['POST'])
    def resume_task(task_id: str) -> Any:
        """Resume a paused task.

        This endpoint allows resuming a task that is currently in 'paused' status.

        Args:
            task_id: Unique identifier of the task to resume

        Returns:
            JSON response with success or error message

        Status Codes:
            200: Task resumed successfully
            400: Cannot resume task in current state
            404: Task not found
        """
        success, response, status_code = _validate_and_update_task_status(
            task_id, TaskStatus.RUNNING.value, [TaskStatus.PAUSED.value], [TaskStatus.COMPLETED.value, TaskStatus.STOPPED.value]
        )

        # Special message for resume
        if success:
            response = {'message': 'Task resumed'}

        if success:
            return jsonify(response)
        else:
            return jsonify(response), status_code
    
    @app.route('/stop/<task_id>', methods=['POST'])
    def stop_task(task_id: str) -> Any:
        """Stop a running task.

        This endpoint allows stopping a task that is currently in 'running' or 'paused' status.
        Stopping a task marks it as stopped and sets the session status to cancelled_pending.

        Args:
            task_id: Unique identifier of the task to stop

        Returns:
            JSON response with success or error message

        Status Codes:
            200: Task stopped successfully
            400: Cannot stop task in current state
            404: Task not found
        """
        # For stop, we need to handle the session differently
        with _tasks_lock:
            task = _tasks.get(task_id)
            if not task:
                raise TaskNotFoundError(task_id)

            current_status = task['status']

            if current_status in [TaskStatus.RUNNING.value, TaskStatus.PAUSED.value]:
                task['status'] = TaskStatus.STOPPED.value
                task['message'] = 'Processing stopped by user.'

                # Mark the associated session as cancelled_pending if it exists
                session_id = task.get('session_id')
                if session_id:
                    session = get_session(session_id)
                    if session:
                        session.set_status(SessionStatus.CANCELLED_PENDING.value)

                return jsonify({'message': 'Task stop request sent'})
            elif current_status == TaskStatus.STOPPED.value:
                return jsonify({'message': 'Task already stopped'})
            elif current_status == TaskStatus.COMPLETED.value:
                return jsonify({'error': 'Cannot stop completed task'}), 400
            else:
                return jsonify({'error': f'Cannot stop task in status: {current_status}'}), 400

    @app.route('/session/<session_id>/cancel', methods=['POST'])
    def cancel_session_endpoint(session_id: str) -> Any:
        """Cancel a session and clean up all associated resources.

        This endpoint cancels a session and cleans up all associated resources including
        uploaded files and task data. If the session has active references, it's marked
        as cancelled_pending and will be cleaned up when references are released.

        Args:
            session_id: Unique identifier of the session to cancel

        Returns:
            JSON response with cancellation status

        Status Codes:
            200: Session cancelled successfully
            404: Session not found
        """
        logger = get_logger(__name__)

        # Find the task associated with this session
        task_id_for_session = None
        with _tasks_lock:
            for task_id, task in _tasks.items():
                if task.get('session_id') == session_id:
                    task_id_for_session = task_id
                    break

        # Mark the session as cancelled in the global tracking set
        # This allows streaming operations to detect cancellation immediately
        mark_session_cancelled(session_id)

        # Get the session to check its reference count
        session = get_session(session_id)
        if session and not session.can_delete():
            # Session has active references, mark as cancelled_pending
            session.set_status(SessionStatus.CANCELLED_PENDING.value)
            # Also mark the session's internal cancellation flag
            session.mark_cancelled()
            cancelled = True
        else:
            # Cancel the session normally
            cancelled = cancel_session(session_id)

        if cancelled:
            # Update the associated task status if found
            if task_id_for_session:
                with _tasks_lock:
                    task = _tasks.get(task_id_for_session)
                    if task:
                        task['status'] = TaskStatus.CANCELLED.value
                        task['message'] = 'Session cancelled by user.'

            logger.info(f"Session cancelled: {session_id}", extra={
                'session_id': session_id,
                'task_id': task_id_for_session
            })

            return jsonify({
                'message': 'Session cancelled successfully',
                'session_id': session_id
            })
        else:
            return jsonify({
                'error': 'Session not found or already cancelled'
            }), 404
    
    @app.route('/results')
    def get_results() -> Any:
        """Get OCR results.

        This endpoint returns all OCR results from the output directory.
        It walks through all subdirectories to find result files and returns
        their content along with metadata.

        Returns:
            JSON response with list of result files and their content
        """
        results_dir = 'ocr_output'

        if not os.path.exists(results_dir):
            return jsonify({'files': [], 'total_files': 0})

        files = []

        # Walk through all subdirectories to find result files
        for root, dirs, filenames in os.walk(results_dir):
            for filename in filenames:
                if filename.endswith('.md'):
                    filepath = os.path.join(root, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            content = f.read()
                        # Include relative path to distinguish files from different documents
                        rel_path = os.path.relpath(filepath, results_dir)
                        files.append({
                            'name': rel_path,
                            'content': content,
                            'size': os.path.getsize(filepath)
                        })
                    except Exception as e:
                        logger = get_logger(__name__)
                        logger.error(f"Error reading file {filepath}: {e}")

        # Sort files by name
        files.sort(key=lambda x: x['name'])

        return jsonify({
            'files': files,
            'total_files': len(files)
        })
    
    @app.route('/results/clear', methods=['POST'])
    def clear_results() -> Any:
        """Clear OCR results.

        This endpoint removes all OCR results from the output directory.
        It deletes the entire directory and recreates it.

        Returns:
            JSON response with operation status

        Status Codes:
            200: Results cleared successfully
            500: Error clearing results
        """
        results_dir = 'ocr_output'

        try:
            if os.path.exists(results_dir):
                # Remove the entire directory and recreate it
                shutil.rmtree(results_dir)
                os.makedirs(results_dir)
            return jsonify({'message': 'Results cleared successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/results/download_all')
    def download_all() -> Any:
        """Download all results as ZIP."""
        results_dir = 'ocr_output'

        if not os.path.exists(results_dir) or not os.listdir(results_dir):
            return jsonify({'error': 'No results to download'}), 404

        try:
            # Create a zip file
            timestamp = int(datetime.now().timestamp())
            zip_path = f'ocr_results_{timestamp}'
            shutil.make_archive(zip_path, 'zip', results_dir)
            zip_file = zip_path + '.zip'

            # Send the file
            response = send_file(zip_file, as_attachment=True)

            # Cleanup after send
            def cleanup_after_send():
                try:
                    if os.path.exists(zip_file):
                        os.remove(zip_file)
                        logger = get_logger(__name__)
                        logger.info(f"Cleaned up zip file: {zip_file}")
                except Exception as e:
                    logger = get_logger(__name__)
                    logger.error(f"Error cleaning up zip file: {e}")

            response.call_on_close(cleanup_after_send)

            return response
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/download/<path:filepath>')
    def download_file(filepath: str) -> Any:
        """Download a single result file."""
        results_dir = 'ocr_output'
        full_path = os.path.join(results_dir, filepath)
        
        # Security: Prevent path traversal attacks
        # Get the real path and verify it's within the results directory
        try:
            real_base_dir = os.path.realpath(results_dir)
            real_file_path = os.path.realpath(full_path)
            
            # Check if the resolved path is within the allowed directory
            if not real_file_path.startswith(real_base_dir + os.sep):
                return jsonify({'error': 'Invalid file path'}), 403
            
            # Check if file exists and is within bounds
            if not os.path.exists(real_file_path):
                return jsonify({'error': 'File not found'}), 404
                
        except (ValueError, OSError) as e:
            logger = get_logger(__name__)
            logger.error(f"Path validation error: {e}", exc_info=True)
            return jsonify({'error': 'Invalid file path'}), 400

        # Extract directory and filename
        directory = os.path.dirname(real_file_path)
        filename = os.path.basename(real_file_path)

        return send_from_directory(directory, filename, as_attachment=True)

    @app.route('/cleanup_zip_files', methods=['POST'])
    def cleanup_zip_files() -> Any:
        """Clean up ZIP files when success page is closed."""
        try:
            cleanup_all_zip_files()
            return jsonify({'message': 'ZIP files cleaned up successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/cleanup_uploads', methods=['POST'])
    def cleanup_uploads() -> Any:
        """Clean up uploaded files when page is refreshed."""
        try:
            cleanup_uploaded_files()
            return jsonify({'message': 'Uploaded files cleaned up successfully'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/config', methods=['GET', 'POST'])
    def config_route() -> Any:
        """Get or update application configuration.

        This endpoint allows retrieving current configuration or updating it.
        For POST requests, expects JSON payload with configuration values.

        Methods:
            GET: Retrieve current configuration
            POST: Update configuration with provided values

        Returns:
            JSON response with configuration data or success message

        Status Codes:
            200: Success
            400: Invalid configuration data
        """
        config = get_app_config()
        
        if request.method == 'POST':
            config_data = request.json

            # Validate input data
            if not isinstance(config_data, dict):
                return jsonify({'error': 'Invalid configuration data format'}), 400

            # Update selected provider
            if 'selected_provider' in config_data:
                selected_provider = config_data['selected_provider']
                if not isinstance(selected_provider, str) or not selected_provider.strip():
                    return jsonify({'error': 'Selected provider must be a non-empty string'}), 400
                config.selected_provider = selected_provider

            # Update parallel processing
            if 'parallel_processing' in config_data:
                parallel_processing = config_data['parallel_processing']
                if not isinstance(parallel_processing, bool):
                    try:
                        # Accept string representations of boolean
                        if isinstance(parallel_processing, str):
                            parallel_processing = parallel_processing.lower() in ['true', '1', 'yes', 'on']
                        else:
                            parallel_processing = bool(parallel_processing)
                    except (ValueError, TypeError):
                        return jsonify({'error': 'Parallel processing must be a boolean value'}), 400
                config.ocr.parallel_processing = bool(parallel_processing)

            # Update provider configurations
            provider_keys = ['lmstudio', 'ollama', 'gemini', 'cerebras']

            for provider in provider_keys:
                provider_config = config.get_provider_config(provider)
                if not provider_config:
                    provider_config = ProviderConfig()
                    config.set_provider_config(provider, provider_config)

                base_url_key = f'{provider}_base_url'
                api_key_key = f'{provider}_api_key'
                model_key = f'{provider}_model'
                timeout_key = f'{provider}_timeout'

                if base_url_key in config_data:
                    base_url = config_data[base_url_key]
                    if base_url and not isinstance(base_url, str):
                        return jsonify({'error': f'{base_url_key} must be a string'}), 400
                    if base_url and not base_url.startswith(('http://', 'https://')):
                        return jsonify({'error': f'{base_url_key} must be a valid URL starting with http:// or https://'}), 400
                    provider_config.base_url = base_url or ""

                if api_key_key in config_data:
                    api_key = config_data[api_key_key]
                    if api_key is not None and not isinstance(api_key, str):
                        return jsonify({'error': f'{api_key_key} must be a string'}), 400
                    provider_config.api_key = api_key or ""

                if model_key in config_data:
                    model = config_data[model_key]
                    if model is not None and not isinstance(model, str):
                        return jsonify({'error': f'{model_key} must be a string'}), 400
                    provider_config.model = model or ""

                if timeout_key in config_data:
                    timeout = config_data[timeout_key]
                    try:
                        if isinstance(timeout, str):
                            timeout = int(timeout.strip())
                        elif not isinstance(timeout, int):
                            timeout = int(timeout)

                        if timeout <= 0:
                            return jsonify({'error': f'{timeout_key} must be a positive integer'}), 400

                        provider_config.timeout = timeout
                    except (ValueError, TypeError):
                        return jsonify({'error': f'{timeout_key} must be a valid integer'}), 400

                config.set_provider_config(provider, provider_config)

            # Save configuration
            config.to_file()

            return jsonify({'message': 'Configuration updated successfully'})
        
        # GET request - return configuration
        return jsonify(_config_to_dict(config))
    
    @app.route('/models')
    def list_models() -> Any:
        """List available models for a provider.

        This endpoint retrieves and returns a list of available models for the specified provider.
        It can accept provider-specific parameters like base URL, API key, and timeout.

        Query Parameters:
            provider: Provider name (default: selected provider from config)
            base_url: Provider base URL (optional)
            api_key: Provider API key (optional)
            timeout: Request timeout (optional)

        Returns:
            JSON response with list of available models and their properties
        """
        config = get_app_config()
        
        # Get parameters from request
        provider_name = request.args.get('provider', config.selected_provider)
        base_url = request.args.get('base_url')
        api_key = request.args.get('api_key')
        request_timeout = request.args.get('timeout')

        logger = get_logger(__name__)
        logger.debug(f"list_models called - provider: {provider_name}")
        logger.debug(f"Request params - base_url: {repr(base_url)}, api_key: {repr(api_key)}, timeout: {repr(request_timeout)}")

        # Get the provider's config from our configuration
        provider_config = config.get_provider_config(provider_name)
        if provider_config:
            # Use provider-specific config values as defaults
            config_base_url = provider_config.base_url
            config_api_key = provider_config.api_key
            config_timeout = provider_config.timeout
            config_model = provider_config.model
        else:
            config_base_url = ''
            config_api_key = ''
            config_timeout = 300
            config_model = ''

        # Only use request values if they are non-empty strings
        # Otherwise fall back to the provider's configured values
        effective_base_url = base_url if base_url and base_url.strip() else config_base_url
        effective_api_key = api_key if api_key and api_key.strip() else config_api_key
        effective_timeout = request_timeout if request_timeout else config_timeout
        
        # Use centralized timeout normalization
        effective_timeout = normalize_timeout(effective_timeout, 300)

        logger.debug(f"Effective values - base_url: {repr(effective_base_url)}, timeout: {effective_timeout}")
        logger.debug(f"Has api_key: {bool(effective_api_key)}")

        # Get provider and models
        try:
            pc = ProviderConfig(
                base_url=effective_base_url or '',
                api_key=effective_api_key or '',
                model=config_model,
                timeout=effective_timeout
            )
            provider = get_provider(provider_name, config=pc)

            if not provider.initialize():
                logger.debug(f"Provider initialization failed for {provider_name}")
                return jsonify({
                    'success': False,
                    'error': f'Provider {provider_name} initialization failed. Check your API endpoint and credentials.',
                    'models': []
                })

            # Get models with vision capability detection (keyword matching by default for performance)
            # Set test_vision_capabilities=True to enable actual API testing (slower but more accurate)
            model_infos = provider.get_available_models(test_vision_capabilities=False)
            logger.debug(f"Got {len(model_infos)} models from {provider_name}")

            # Convert to the expected format
            models_with_flags = []
            for model_info in model_infos:
                models_with_flags.append({
                    'id': model_info.id,
                    'is_vision': model_info.is_vision
                })

            provider.cleanup()

            return jsonify({
                'success': True,
                'models': models_with_flags,
                'provider': provider_name
            })

        except ValueError as e:
            logger.error(f"Error getting models for provider '{provider_name}': {e}")
            return jsonify({
                'success': False,
                'error': str(e),
                'models': []
            })
        except Exception as e:
            logger.error(f"Exception getting models: {e}", exc_info=True)
            return jsonify({
                'success': False,
                'error': str(e),
                'models': []
            })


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
    }

    # Get the timeout and model for the currently selected provider
    selected_provider_config = config.get_provider_config(config.selected_provider)
    if selected_provider_config:
        result['timeout'] = str(selected_provider_config.timeout)
        # Include qwen_vl_model for backward compatibility with frontend
        result['qwen_vl_model'] = selected_provider_config.model
    else:
        result['timeout'] = '300'
        result['qwen_vl_model'] = ''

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


def cleanup_uploaded_files():
    """Clean up uploaded files in the uploads directory."""
    import glob
    upload_dir = get_config().flask.upload_folder

    # Clean up session directories
    session_dirs = os.path.join(upload_dir, "sessions", "*")
    for session_dir in glob.glob(session_dirs):
        try:
            shutil.rmtree(session_dir)
            logger = get_logger(__name__)
            logger.info(f"Cleaned up session directory: {session_dir}")
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error cleaning up session directory {session_dir}: {e}")

def cleanup_all_zip_files():
    """Remove ALL zip files (for immediate cleanup)."""
    import glob
    zip_files = glob.glob('ocr_results*.zip')

    for zip_file in zip_files:
        try:
            os.remove(zip_file)
            logger = get_logger(__name__)
            logger.info(f"Removed zip file: {zip_file}")
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error removing zip file {zip_file}: {e}")


def cleanup_app_log(max_size_mb=10):
    """Clean up app log file if it exceeds maximum size."""
    import os
    log_file = "app.log"

    if os.path.exists(log_file):
        file_size = os.path.getsize(log_file)
        max_size_bytes = max_size_mb * 1024 * 1024  # Convert MB to bytes

        if file_size > max_size_bytes:
            try:
                # Truncate the log file to empty it
                with open(log_file, 'w'):
                    pass  # This opens and immediately closes, truncating the file
                logger = get_logger(__name__)
                logger.info(f"Truncated log file: {log_file} (was {file_size / (1024*1024):.2f} MB)")
            except Exception as e:
                logger = get_logger(__name__)
                logger.error(f"Error truncating log file {log_file}: {e}")

# Create app instance for development
app = create_app()

# Perform cleanup when the app starts
with app.app_context():
    cleanup_uploaded_files()
    cleanup_all_zip_files()  # Also clean up any leftover zip files
    cleanup_app_log()  # Clean up app log if it's too large


if __name__ == '__main__':
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='OCR Flask Application')
    parser.add_argument('--port', type=int, default=8080, help='Port to run the server on')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()
    
    config = get_config()
    app.run(
        debug=args.debug or config.debug_mode,
        port=args.port,
        threaded=config.flask.threaded
    )

