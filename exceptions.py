"""
Custom Exception Classes Module

This module defines custom exception classes for the Flask OCR application,
providing standardized error handling across the application.
"""

from typing import Any, Dict, Optional
from dataclasses import dataclass, field


class OCRException(Exception):
    """Base exception for OCR-related errors."""
    
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            details: Additional error details
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for JSON responses."""
        return {
            'error': self.__class__.__name__,
            'message': self.message,
            'details': self.details
        }


class FileUploadError(OCRException):
    """Exception raised for file upload errors."""
    
    def __init__(self, message: str, file_name: Optional[str] = None, 
                 file_size: Optional[int] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            file_name: Name of the file that caused the error
            file_size: Size of the file in bytes
            **kwargs: Additional details
        """
        details = {
            'file_name': file_name,
            'file_size': file_size,
            **kwargs
        }
        super().__init__(message, details)


class InvalidFileError(FileUploadError):
    """Exception raised for invalid file types."""
    
    def __init__(self, file_name: str, allowed_extensions: set):
        """
        Initialize the exception.
        
        Args:
            file_name: Name of the invalid file
            allowed_extensions: Set of allowed file extensions
        """
        details = {
            'file_name': file_name,
            'allowed_extensions': list(allowed_extensions),
            'received_extension': file_name.split('.')[-1].lower() if '.' in file_name else None
        }
        super().__init__(
            message=f"Invalid file type: {file_name}",
            file_name=file_name,
            **details
        )


class FileTooLargeError(FileUploadError):
    """Exception raised when file exceeds size limit."""
    
    def __init__(self, file_name: str, file_size: int, max_size: int):
        """
        Initialize the exception.
        
        Args:
            file_name: Name of the file
            file_size: Size of the file in bytes
            max_size: Maximum allowed size in bytes
        """
        details = {
            'file_name': file_name,
            'file_size': file_size,
            'max_size': max_size,
            'file_size_mb': round(file_size / (1024 * 1024), 2),
            'max_size_mb': round(max_size / (1024 * 1024), 2)
        }
        super().__init__(
            message=f"File too large: {file_name} ({file_size / (1024 * 1024):.2f}MB > {max_size / (1024 * 1024):.2f}MB)",
            file_name=file_name,
            file_size=file_size,
            **details
        )


class EmptyFileError(FileUploadError):
    """Exception raised when uploaded file is empty."""
    
    def __init__(self, file_name: str):
        """
        Initialize the exception.
        
        Args:
            file_name: Name of the empty file
        """
        super().__init__(
            message=f"Empty file uploaded: {file_name}",
            file_name=file_name,
            file_size=0
        )


class TaskError(OCRException):
    """Exception raised for task-related errors."""
    
    def __init__(self, message: str, task_id: Optional[str] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            task_id: ID of the task
            **kwargs: Additional details
        """
        details = {'task_id': task_id, **kwargs}
        super().__init__(message, details)


class TaskNotFoundError(TaskError):
    """Exception raised when a task is not found."""
    
    def __init__(self, task_id: str):
        """
        Initialize the exception.
        
        Args:
            task_id: ID of the task that was not found
        """
        super().__init__(
            message=f"Task not found: {task_id}",
            task_id=task_id
        )


class TaskAlreadyRunningError(TaskError):
    """Exception raised when trying to start an already running task."""
    
    def __init__(self, task_id: str):
        """
        Initialize the exception.
        
        Args:
            task_id: ID of the running task
        """
        super().__init__(
            message=f"Task already running: {task_id}",
            task_id=task_id
        )


class TaskStateError(TaskError):
    """Exception raised for invalid task state transitions."""
    
    def __init__(self, task_id: str, current_state: str, attempted_action: str):
        """
        Initialize the exception.
        
        Args:
            task_id: ID of the task
            current_state: Current state of the task
            attempted_action: Action that was attempted
        """
        super().__init__(
            message=f"Cannot perform action '{attempted_action}' on task in state '{current_state}'",
            task_id=task_id,
            current_state=current_state,
            attempted_action=attempted_action
        )


class OCRProcessingError(OCRException):
    """Exception raised for OCR processing errors."""
    
    def __init__(self, message: str, page_number: Optional[int] = None, 
                 model_id: Optional[str] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            page_number: Page number where error occurred
            model_id: ID of the model being used
            **kwargs: Additional details
        """
        details = {
            'page_number': page_number,
            'model_id': model_id,
            **kwargs
        }
        super().__init__(message, details)


class ProviderError(OCRException):
    """Exception raised for provider-related errors."""
    
    def __init__(self, message: str, provider_name: str, 
                 provider_type: str = "unknown", **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            provider_name: Name of the provider
            provider_type: Type of provider
            **kwargs: Additional details
        """
        details = {
            'provider_name': provider_name,
            'provider_type': provider_type,
            **kwargs
        }
        super().__init__(message, details)


class ProviderInitializationError(ProviderError):
    """Exception raised when provider initialization fails."""
    
    def __init__(self, provider_name: str, base_url: str, 
                 error_details: Optional[str] = None):
        """
        Initialize the exception.
        
        Args:
            provider_name: Name of the provider
            base_url: Base URL of the provider
            error_details: Details about the initialization error
        """
        super().__init__(
            message=f"Failed to initialize provider '{provider_name}' at {base_url}",
            provider_name=provider_name,
            base_url=base_url,
            error_details=error_details
        )


class ProviderConnectionError(ProviderError):
    """Exception raised when provider connection fails."""
    
    def __init__(self, provider_name: str, base_url: str, 
                 timeout: Optional[int] = None):
        """
        Initialize the exception.
        
        Args:
            provider_name: Name of the provider
            base_url: Base URL of the provider
            timeout: Connection timeout in seconds
        """
        super().__init__(
            message=f"Cannot connect to provider '{provider_name}' at {base_url}",
            provider_name=provider_name,
            base_url=base_url,
            timeout=timeout
        )


class ModelNotFoundError(ProviderError):
    """Exception raised when a model is not found."""
    
    def __init__(self, provider_name: str, model_id: str, 
                 available_models: Optional[list] = None):
        """
        Initialize the exception.
        
        Args:
            provider_name: Name of the provider
            model_id: ID of the model that was not found
            available_models: List of available models
        """
        details = {
            'model_id': model_id,
            'available_models': available_models
        }
        super().__init__(
            message=f"Model '{model_id}' not found in provider '{provider_name}'",
            provider_name=provider_name,
            model_id=model_id,
            **details
        )


class ConfigurationError(OCRException):
    """Exception raised for configuration errors."""
    
    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            config_key: Configuration key that caused the error
            **kwargs: Additional details
        """
        details = {'config_key': config_key, **kwargs}
        super().__init__(message, details)


class ValidationError(OCRException):
    """Exception raised for validation errors."""
    
    def __init__(self, message: str, field: Optional[str] = None, 
                 value: Optional[Any] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            field: Field that failed validation
            value: Invalid value
            **kwargs: Additional details
        """
        details = {
            'field': field,
            'value': value,
            **kwargs
        }
        super().__init__(message, details)


class ImageProcessingError(OCRException):
    """Exception raised for image processing errors."""
    
    def __init__(self, message: str, page_number: Optional[int] = None, **kwargs):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            page_number: Page number where error occurred
            **kwargs: Additional details
        """
        details = {'page_number': page_number, **kwargs}
        super().__init__(message, details)


class CompressionError(ImageProcessingError):
    """Exception raised when image compression fails."""
    
    def __init__(self, page_number: int, original_size: int, 
                 error_details: Optional[str] = None):
        """
        Initialize the exception.
        
        Args:
            page_number: Page number
            original_size: Original image size in bytes
            error_details: Details about the compression error
        """
        super().__init__(
            message=f"Failed to compress image on page {page_number}",
            page_number=page_number,
            original_size=original_size,
            error_details=error_details
        )


# Error code constants for API responses
class ErrorCode:
    """Standard error codes for API responses."""
    
    # Success codes (2xx)
    SUCCESS = "success"
    
    # Client error codes (4xx)
    BAD_REQUEST = "bad_request"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    VALIDATION_ERROR = "validation_error"
    RATE_LIMITED = "rate_limited"
    FILE_TOO_LARGE = "file_too_large"
    INVALID_FILE_TYPE = "invalid_file_type"
    
    # Server error codes (5xx)
    INTERNAL_ERROR = "internal_error"
    SERVICE_UNAVAILABLE = "service_unavailable"
    TIMEOUT = "timeout"
    
    # OCR-specific codes
    OCR_FAILED = "ocr_failed"
    PROVIDER_ERROR = "provider_error"
    MODEL_NOT_FOUND = "model_not_found"
    TASK_NOT_FOUND = "task_not_found"
    TASK_CANCELLED = "task_cancelled"


def get_error_response(exception: OCRException, include_details: bool = True) -> Dict[str, Any]:
    """
    Convert an exception to a standardized error response.
    
    Args:
        exception: The exception to convert
        include_details: Whether to include error details
        
    Returns:
        Dictionary with error information
    """
    response = {
        'success': False,
        'error': {
            'code': getattr(exception, 'error_code', ErrorCode.INTERNAL_ERROR),
            'message': exception.message
        }
    }
    
    if include_details and exception.details:
        response['error']['details'] = exception.details
    
    return response

