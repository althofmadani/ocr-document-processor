"""
Logging Configuration Module

This module provides structured logging configuration for the Flask OCR application.
Supports multiple log levels, formatters, and handlers.
"""

import os
import sys
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from pythonjsonlogger import jsonlogger


@dataclass
class LogHandlerConfig:
    """Configuration for a log handler."""
    type: str = "console"  # console, file, rotating_file
    level: str = "INFO"
    format: str = "json"  # json, simple, detailed
    file_path: Optional[str] = None
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    encoding: str = "utf-8"


@dataclass
class LoggingConfig:
    """Main logging configuration."""
    level: str = "INFO"
    handlers: list = field(default_factory=list)
    log_format: str = "json"
    log_file: Optional[str] = None
    include_timestamp: bool = True
    include_logger_name: bool = True
    include_thread_info: bool = True
    
    def __post_init__(self):
        """Initialize default handlers if none provided."""
        if not self.handlers:
            # Default: console logging
            self.handlers = [
                LogHandlerConfig(
                    type="console",
                    level=self.level,
                    format="json"
                )
            ]


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional fields."""
    
    def __init__(self, *args, include_timestamp: bool = True, 
                 include_logger_name: bool = True,
                 include_thread_info: bool = True,
                 **kwargs):
        """Initialize the formatter."""
        super().__init__(*args, **kwargs)
        self.include_timestamp = include_timestamp
        self.include_logger_name = include_logger_name
        self.include_thread_info = include_thread_info
    
    def add_fields(self, log_record: Dict[str, Any], record: logging.LogRecord, 
                   message_dict: Dict[str, Any]) -> None:
        """Add custom fields to the log record."""
        super().add_fields(log_record, record, message_dict)
        
        # Add timestamp
        if self.include_timestamp:
            log_record['timestamp'] = datetime.utcnow().isoformat() + 'Z'
        
        # Add logger name
        if self.include_logger_name:
            log_record['logger'] = record.name
        
        # Add thread info
        if self.include_thread_info:
            log_record['thread'] = record.threadName
            log_record['process'] = record.processName
        
        # Add level
        log_record['level'] = record.levelname
        
        # Add module and function
        log_record['module'] = record.module
        log_record['function'] = record.funcName
        log_record['line'] = record.lineno


class TaskContextFilter(logging.Filter):
    """Filter that adds task context to log records."""
    
    def __init__(self, task_id: Optional[str] = None):
        """Initialize the filter."""
        super().__init__()
        self.task_id = task_id
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add task context to the record."""
        if not hasattr(record, 'task_id'):
            record.task_id = self.task_id or ''
        return True


# Logger instances
_task_loggers: Dict[str, logging.Logger] = {}


def setup_logging(config: Optional[LoggingConfig] = None) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        config: Logging configuration. If None, uses defaults.
        
    Returns:
        Root logger instance
    """
    log_config = config or LoggingConfig()
    
    # Clear existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    
    # Set level
    log_level = getattr(logging, log_config.level.upper(), logging.INFO)
    root_logger.setLevel(log_level)
    
    # Create handler instances
    for handler_config in log_config.handlers:
        handler = _create_handler(handler_config, log_config)
        if handler:
            root_logger.addHandler(handler)
    
    # Configure specific loggers
    _configure_ocr_logger()
    
    return root_logger


def _create_handler(config: LogHandlerConfig, 
                    log_config: LoggingConfig) -> Optional[logging.Handler]:
    """
    Create a log handler based on configuration.
    
    Args:
        config: Handler configuration
        log_config: Main logging configuration
        
    Returns:
        Log handler instance or None if creation failed
    """
    handler_type = config.type.lower()
    
    if handler_type == "console":
        return _create_console_handler(config, log_config)
    elif handler_type == "file":
        return _create_file_handler(config, log_config)
    elif handler_type == "rotating_file":
        return _create_rotating_file_handler(config, log_config)
    else:
        logger = get_logger(__name__)
        logger.error(f"Unknown handler type: {handler_type}")
        return None


def _create_console_handler(config: LogHandlerConfig, 
                            log_config: LoggingConfig) -> logging.StreamHandler:
    """Create a console handler."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, config.level.upper(), logging.INFO))
    
    # Set formatter
    formatter = _create_formatter(config, log_config)
    handler.setFormatter(formatter)
    
    return handler


def _create_file_handler(config: LogHandlerConfig, 
                         log_config: LoggingConfig) -> logging.FileHandler:
    """Create a file handler."""
    if not config.file_path:
        config.file_path = "app.log"
    
    # Ensure directory exists
    file_path = Path(config.file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    handler = logging.FileHandler(
        config.file_path,
        encoding=config.encoding
    )
    handler.setLevel(getattr(logging, config.level.upper(), logging.INFO))
    
    # Set formatter
    formatter = _create_formatter(config, log_config)
    handler.setFormatter(formatter)
    
    return handler


def _create_rotating_file_handler(config: LogHandlerConfig, 
                                   log_config: LoggingConfig) -> logging.handlers.RotatingFileHandler:
    """Create a rotating file handler."""
    try:
        from logging.handlers import RotatingFileHandler
    except ImportError:
        # Fallback to regular file handler
        return _create_file_handler(config, log_config)
    
    if not config.file_path:
        config.file_path = "app.log"
    
    # Ensure directory exists
    file_path = Path(config.file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    handler = RotatingFileHandler(
        config.file_path,
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding=config.encoding
    )
    handler.setLevel(getattr(logging, config.level.upper(), logging.INFO))
    
    # Set formatter
    formatter = _create_formatter(config, log_config)
    handler.setFormatter(formatter)
    
    return handler


def _create_formatter(config: LogHandlerConfig, 
                      log_config: LoggingConfig) -> logging.Formatter:
    """Create a log formatter."""
    if config.format == "json":
        return CustomJsonFormatter(
            include_timestamp=log_config.include_timestamp,
            include_logger_name=log_config.include_logger_name,
            include_thread_info=log_config.include_thread_info
        )
    elif config.format == "simple":
        return logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    elif config.format == "detailed":
        return logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - '
            '[%(filename)s:%(lineno)d - %(funcName)s()] - %(message)s'
        )
    else:
        return logging.Formatter('%(message)s')


def _configure_ocr_logger() -> None:
    """Configure the OCR-specific logger."""
    ocr_logger = logging.getLogger('ocr')
    ocr_logger.setLevel(logging.DEBUG)
    
    # Add a handler if none exists
    if not ocr_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        
        formatter = logging.Formatter(
            '%(asctime)s - OCR - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        
        ocr_logger.addHandler(handler)


def get_ocr_logger(task_id: Optional[str] = None) -> logging.Logger:
    """
    Get the OCR logger with optional task context.
    
    Args:
        task_id: Optional task ID to add to log records
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger('ocr')
    
    # Add task context filter
    if task_id:
        filter_obj = TaskContextFilter(task_id)
        logger.addFilter(filter_obj)
    
    return logger


def log_operation(logger: logging.Logger, operation: str, **kwargs) -> None:
    """
    Log an operation with structured parameters.
    
    Args:
        logger: Logger instance
        operation: Name of the operation
        **kwargs: Additional parameters to log
    """
    logger.info(
        f"Operation: {operation}",
        extra={'operation': operation, **kwargs}
    )


class LoggerMixin:
    """Mixin class that provides logger access."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get the logger for this class."""
        return logging.getLogger(self.__class__.__name__)


def setup_app_logging(log_file: Optional[str] = None, 
                      level: str = "INFO") -> logging.Logger:
    """
    Set up application logging with sensible defaults.
    
    Args:
        log_file: Optional path to log file
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        
    Returns:
        Root logger instance
    """
    handlers = []
    
    # Console handler
    console_config = LogHandlerConfig(
        type="console",
        level=level,
        format="json"
    )
    handlers.append(console_config)
    
    # File handler if log file specified
    if log_file:
        file_config = LogHandlerConfig(
            type="file",
            level=level,
            format="json",
            file_path=log_file
        )
        handlers.append(file_config)
    
    config = LoggingConfig(
        level=level,
        handlers=handlers,
        log_file=log_file
    )
    
    return setup_logging(config)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger by name.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)

