"""
Application Constants

This module defines shared constants used across the OCR application,
including task statuses, session statuses, and configuration defaults.
"""

from enum import Enum


class TaskStatus(Enum):
    """Status values for OCR tasks."""
    UPLOADED = "uploaded"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"
    STOPPED = "stopped"
    CANCELLED = "cancelled"


class SessionStatus(Enum):
    """Status values for OCR sessions."""
    CREATED = "created"
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    CANCELLED_PENDING = "cancelled_pending"
    ERROR = "error"


# Configuration defaults
CLEANUP_INTERVAL_SECONDS = 300  # 5 minutes
DEFAULT_TASK_TIMEOUT_MINUTES = 60
DEFAULT_MAX_IMAGE_SIZE = 1024  # Max dimension for image processing
MAX_WORKERS_DEFAULT = 4  # Default number of parallel workers
TASK_TIMEOUT_MINUTES = 60  # Default task timeout in minutes
ZIP_CLEANUP_HOURS = 24  # Hours to keep zip files before cleanup