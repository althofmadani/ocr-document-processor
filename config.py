"""
Configuration Management Module

This module provides structured configuration management for the Flask OCR application.
Supports multiple environments (development, staging, production) with proper
environment variable handling and validation.
"""

import os
import json
import secrets
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field, asdict
from enum import Enum

from constants import (
    CLEANUP_INTERVAL_SECONDS,
    DEFAULT_TASK_TIMEOUT_MINUTES
)


class Environment(Enum):
    """Application environment types."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


# Centralized timeout utility function
def normalize_timeout(timeout: Any, default: int = 300) -> int:
    """
    Normalize timeout value to an integer.
    
    This is a centralized utility for converting various timeout formats to integers.
    Used consistently across all modules to eliminate redundant conversion logic.
    
    Args:
        timeout: Timeout value in various formats (int, str, float)
        default: Default timeout if conversion fails
        
    Returns:
        Normalized timeout as integer
    """
    if timeout is None:
        return default
    
    try:
        if isinstance(timeout, str):
            return int(timeout.strip())
        elif isinstance(timeout, (int, float)):
            return int(timeout)
        else:
            return int(timeout)
    except (TypeError, ValueError):
        return default


@dataclass
class ProviderConfig:
    """Provider-specific configuration."""
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: int = 300
    # OCR-specific settings for better text extraction
    temperature: float = 0.1  # Low temperature for deterministic OCR output
    max_tokens: int = 8192  # Maximum tokens for response
    system_prompt: str = ""  # Optional system prompt override
    
    def __post_init__(self):
        """Ensure timeout is always an integer."""
        if self.timeout is not None:
            try:
                if isinstance(self.timeout, str):
                    self.timeout = int(self.timeout)
                elif not isinstance(self.timeout, int):
                    self.timeout = int(self.timeout)
            except (TypeError, ValueError):
                self.timeout = 300  # Default to 300 seconds
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary."""
        return {
            'base_url': self.base_url,
            'api_key': self.api_key,
            'model': self.model,
            'timeout': str(self.timeout),
            'temperature': str(self.temperature),
            'max_tokens': str(self.max_tokens),
            'system_prompt': self.system_prompt
        }


@dataclass
class FlaskConfig:
    """Flask application configuration."""
    secret_key: str = ""
    debug: bool = False
    testing: bool = False
    
    # File upload settings
    upload_folder: str = "uploads"
    max_content_length: int = 100 * 1024 * 1024  # 100MB
    allowed_extensions: set = field(default_factory=lambda: {'pdf'})
    
    # Security settings
    session_cookie_secure: bool = True
    session_cookie_http_only: bool = True
    session_cookie_samesite: str = "Lax"
    
    # Performance settings
    threaded: bool = True
    max_workers: int = 4
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'secret_key': self.secret_key,
            'debug': self.debug,
            'testing': self.testing,
            'upload_folder': self.upload_folder,
            'max_content_length': self.max_content_length,
            'allowed_extensions': list(self.allowed_extensions),
            'session_cookie_secure': self.session_cookie_secure,
            'session_cookie_http_only': self.session_cookie_http_only,
            'session_cookie_samesite': self.session_cookie_samesite,
            'threaded': self.threaded,
            'max_workers': self.max_workers
        }


from constants import (
    DEFAULT_MAX_IMAGE_SIZE as CONST_DEFAULT_MAX_IMAGE_SIZE,
    MAX_WORKERS_DEFAULT as CONST_MAX_WORKERS_DEFAULT,
    TASK_TIMEOUT_MINUTES as CONST_TASK_TIMEOUT_MINUTES,
    ZIP_CLEANUP_HOURS as CONST_ZIP_CLEANUP_HOURS
)

from logging_config import get_logger

# Use the constants with aliases to avoid conflicts
DEFAULT_MAX_IMAGE_SIZE = CONST_DEFAULT_MAX_IMAGE_SIZE
MAX_WORKERS_DEFAULT = CONST_MAX_WORKERS_DEFAULT
TASK_TIMEOUT_MINUTES = CONST_TASK_TIMEOUT_MINUTES
ZIP_CLEANUP_HOURS = CONST_ZIP_CLEANUP_HOURS

@dataclass
class OCRConfig:
    """OCR processing configuration."""
    # Image processing - OPTIMIZED FOR SPEED
    image_scale: float = 1.0  # Rendering scale (1.0 = 72 DPI, 2.0 = 144 DPI)
    image_max_size: int = 768  # Max dimension (reduced from 1024 for speed)
    image_quality: int = 65  # Compression quality (reduced from 75 for speed)
    compression_threshold_bytes: int = 150000  # 150KB threshold for compression

    # Parallel processing settings
    max_workers: int = MAX_WORKERS_DEFAULT  # Number of parallel workers for page processing
    parallel_processing: bool = False  # Enable/disable parallel processing (sequential is default)

    # Retry settings
    max_retries: int = 3
    retry_min_wait: float = 2.0
    retry_max_wait: float = 10.0

    # Task management
    task_timeout_minutes: int = TASK_TIMEOUT_MINUTES
    zip_cleanup_hours: int = ZIP_CLEANUP_HOURS

    # Output settings
    output_directory: str = "ocr_output"
    
    # Memory optimization settings
    enable_aggressive_gc: bool = True  # Force garbage collection for memory management
    gc_interval: int = 2  # Collect garbage after every N pages during rendering
    max_memory_mb: int = 2048  # Max memory usage in MB before reducing workers
    use_disk_cache: bool = False  # Cache pages to disk instead of RAM (experimental)
    use_streaming_mode: bool = True  # Use streaming batch processing for large PDFs
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'image_scale': self.image_scale,
            'image_max_size': self.image_max_size,
            'image_quality': self.image_quality,
            'compression_threshold_bytes': self.compression_threshold_bytes,
            'max_workers': self.max_workers,
            'parallel_processing': self.parallel_processing,
            'max_retries': self.max_retries,
            'retry_min_wait': self.retry_min_wait,
            'retry_max_wait': self.retry_max_wait,
            'task_timeout_minutes': self.task_timeout_minutes,
            'zip_cleanup_hours': self.zip_cleanup_hours,
            'output_directory': self.output_directory,
            'enable_aggressive_gc': self.enable_aggressive_gc,
            'gc_interval': self.gc_interval,
            'max_memory_mb': self.max_memory_mb,
            'use_disk_cache': self.use_disk_cache
        }


@dataclass
class AppConfig:
    """Main application configuration combining all config sections."""
    env: str = Environment.DEVELOPMENT.value
    flask: FlaskConfig = field(default_factory=FlaskConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    
    # Provider configurations
    selected_provider: str = "lmstudio"
    providers: Dict[str, ProviderConfig] = field(default_factory=dict)
    
    # Config file path
    config_file: str = ".config.json"
    
    def __post_init__(self):
        """Initialize default provider configurations."""
        if not self.providers:
            self._init_default_providers()
    
    def _init_default_providers(self):
        """Initialize default provider configurations."""
        self.providers = {
            'lmstudio': ProviderConfig(
                base_url='http://localhost:1234/v1',
                api_key='lm-studio',
                model='qwen/qwen3-vl-8b',
                timeout=300,
                temperature=0.1,
                max_tokens=8192
            ),
            'ollama': ProviderConfig(
                base_url='http://localhost:11434',
                api_key='',
                model='qwen3-vl:235b-cloud',
                timeout=600,
                temperature=0.1,
                max_tokens=8192
            ),
            'gemini': ProviderConfig(
                base_url='https://generativelanguage.googleapis.com/v1beta',
                api_key='',
                model='gemini-1.5-pro',
                timeout=300,
                temperature=0.1,
                max_tokens=8192
            ),
            'cerebras': ProviderConfig(
                base_url='https://api.cerebras.ai/v1',
                api_key='',
                model='llama3.2-11b-vision-preview',
                timeout=300,
                temperature=0.1,
                max_tokens=8192
            )
        }
    
    @classmethod
    def from_file(cls, config_path: str) -> 'AppConfig':
        """Load configuration from JSON file."""
        config = cls()
        
        if not os.path.exists(config_path):
            return config
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                file_config = json.load(f)
            
            # Update environment
            if 'env' in file_config:
                config.env = file_config['env']
            
            # Update Flask config
            if 'flask' in file_config:
                for key, value in file_config['flask'].items():
                    if hasattr(config.flask, key):
                        setattr(config.flask, key, value)
            
            # Update OCR config
            if 'ocr' in file_config:
                for key, value in file_config['ocr'].items():
                    if hasattr(config.ocr, key):
                        setattr(config.ocr, key, value)
            
            # Update selected provider
            if 'selected_provider' in file_config:
                config.selected_provider = file_config['selected_provider']
            
            # Update parallel processing
            if 'parallel_processing' in file_config:
                config.ocr.parallel_processing = bool(file_config['parallel_processing'])
            
            # Update provider configurations
            provider_keys = ['lmstudio', 'ollama', 'gemini', 'cerebras']
            for provider in provider_keys:
                if provider in file_config:
                    provider_config = config.providers.get(provider, ProviderConfig())
                    
                    # Update base URL
                    base_url_key = f'{provider}_base_url'
                    if base_url_key in file_config:
                        provider_config.base_url = file_config[base_url_key]
                    
                    # Update API key
                    api_key_key = f'{provider}_api_key'
                    if api_key_key in file_config:
                        provider_config.api_key = file_config[api_key_key]
                    
                    # Update model
                    model_key = f'{provider}_model'
                    if model_key in file_config:
                        provider_config.model = file_config[model_key]
                    
                    # Update timeout
                    timeout_key = f'{provider}_timeout'
                    if timeout_key in file_config:
                        try:
                            # Ensure the value is converted to int, handling both string and numeric values
                            timeout_val = file_config[timeout_key]
                            if isinstance(timeout_val, str):
                                provider_config.timeout = int(timeout_val)
                            else:
                                provider_config.timeout = int(timeout_val)
                        except (ValueError, TypeError):
                            # Set a default timeout value if conversion fails
                            provider_config.timeout = 300
                    
                    config.providers[provider] = provider_config
            
            # Handle legacy model keys
            if 'qwen_vl_model' in file_config:
                if 'lmstudio' in config.providers:
                    config.providers['lmstudio'].model = file_config['qwen_vl_model']
            
            if 'timeout' in file_config:
                try:
                    config.providers[config.selected_provider].timeout = int(file_config['timeout'])
                except (ValueError, TypeError):
                    pass
            
            return config
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error loading config from {config_path}: {e}")
            return config
    
    def to_file(self, config_path: Optional[str] = None) -> None:
        """Save configuration to JSON file."""
        path = config_path or self.config_file
        
        config_dict = {
            'env': self.env,
            'selected_provider': self.selected_provider,
            'timeout': str(self.providers[self.selected_provider].timeout),
            'parallel_processing': self.ocr.parallel_processing,
            'qwen_vl_model': self.providers.get('lmstudio', ProviderConfig()).model,
            'ollama_model': self.providers.get('ollama', ProviderConfig()).model
        }
        
        # Add provider configurations
        for provider_name, provider_config in self.providers.items():
            config_dict[f'{provider_name}_base_url'] = provider_config.base_url
            config_dict[f'{provider_name}_api_key'] = provider_config.api_key
            config_dict[f'{provider_name}_model'] = provider_config.model
            config_dict[f'{provider_name}_timeout'] = str(provider_config.timeout)
        
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=4)
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error saving config to {path}: {e}")
    
    def get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get configuration for a specific provider."""
        return self.providers.get(provider_name.lower())
    
    def set_provider_config(self, provider_name: str, config: ProviderConfig) -> None:
        """Set configuration for a specific provider."""
        self.providers[provider_name.lower()] = config
    
    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.env == Environment.DEVELOPMENT.value
    
    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.env == Environment.PRODUCTION.value
    
    @property
    def debug_mode(self) -> bool:
        """Check if debug mode is enabled."""
        return self.flask.debug or self.env == Environment.DEVELOPMENT.value


def generate_secret_key(length: int = 32) -> str:
    """Generate a secure secret key."""
    return secrets.token_hex(length)


def load_config_from_env() -> Dict[str, str]:
    """Load configuration from environment variables."""
    config = {}
    
    # Map environment variables to config keys
    env_mappings = {
        'FLASK_SECRET_KEY': 'flask.secret_key',
        'FLASK_ENV': 'env',
        'SELECTED_PROVIDER': 'selected_provider',
        'LMSTUDIO_BASE_URL': 'lmstudio_base_url',
        'LMSTUDIO_API_KEY': 'lmstudio_api_key',
        'LMSTUDIO_MODEL': 'lmstudio_model',
        'OPENAI_BASE_URL': 'openai_base_url',
        'OPENAI_API_KEY': 'openai_api_key',
        'OPENAI_MODEL': 'openai_model',
        'ANTHROPIC_BASE_URL': 'anthropic_base_url',
        'ANTHROPIC_API_KEY': 'anthropic_api_key',
        'ANTHROPIC_MODEL': 'anthropic_model',
        'GEMINI_BASE_URL': 'gemini_base_url',
        'GEMINI_API_KEY': 'gemini_api_key',
        'GEMINI_MODEL': 'gemini_model',
        'GROQ_BASE_URL': 'groq_base_url',
        'GROQ_API_KEY': 'groq_api_key',
        'GROQ_MODEL': 'groq_model',
        'OLLAMA_BASE_URL': 'ollama_base_url',
        'OLLAMA_API_KEY': 'ollama_api_key',
        'OLLAMA_MODEL': 'ollama_model',
        'CEREBRAS_BASE_URL': 'cerebras_base_url',
        'CEREBRAS_API_KEY': 'cerebras_api_key',
        'CEREBRAS_MODEL': 'cerebras_model',
        'OCR_TIMEOUT': 'timeout',
        'QWEN_VL_MODEL': 'qwen_vl_model'
    }
    
    for env_var, config_key in env_mappings.items():
        value = os.environ.get(env_var)
        if value:
            config[config_key] = value
    
    return config


# Global configuration instance
_config: Optional[AppConfig] = None


def get_config(config_path: Optional[str] = None) -> AppConfig:
    """Get the global configuration instance."""
    global _config
    
    if _config is None:
        path = config_path or os.environ.get('OCR_CONFIG_PATH', '.config.json')
        _config = AppConfig.from_file(path)
        
        # Apply environment variable overrides
        env_config = load_config_from_env()
        if env_config:
            _config = _apply_env_overrides(_config, env_config)
    
    return _config


def _apply_env_overrides(config: AppConfig, overrides: Dict[str, str]) -> AppConfig:
    """Apply environment variable overrides to configuration."""
    # This is a simplified implementation
    # A full implementation would handle all configuration sections
    if 'env' in overrides:
        config.env = overrides['env']
    
    if 'selected_provider' in overrides:
        config.selected_provider = overrides['selected_provider']
    
    if 'timeout' in overrides:
        try:
            timeout = int(overrides['timeout'])
            if config.selected_provider in config.providers:
                config.providers[config.selected_provider].timeout = timeout
        except (ValueError, TypeError):
            pass
    
    return config


def reload_config(config_path: Optional[str] = None) -> AppConfig:
    """Reload configuration from file."""
    global _config
    _config = None
    return get_config(config_path)


def init_directories(config: Optional[AppConfig] = None) -> None:
    """Initialize required directories."""
    app_config = config or get_config()
    
    # Create upload directory
    upload_path = Path(app_config.flask.upload_folder)
    upload_path.mkdir(parents=True, exist_ok=True)
    
    # Create output directory
    output_path = Path(app_config.ocr.output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

