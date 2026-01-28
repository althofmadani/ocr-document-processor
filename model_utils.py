"""
Model Utilities Module

This module provides utilities for working with AI models,
including caching, vision model detection, and image encoding.
"""

import os
import time
import base64
from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

from logging_config import get_logger

# Import OpenAI client
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger = get_logger(__name__)
    logger.warning("OpenAI client not installed. Model utilities limited.")

# Load constants at module level (deferred)
try:
    from providers.constants import VISION_KEYWORDS, normalize_timeout
except ImportError:
    # This will be loaded on first use
    VISION_KEYWORDS = None
    normalize_timeout = None

def _ensure_constants():
    """Ensure constants are loaded."""
    global VISION_KEYWORDS, normalize_timeout
    if VISION_KEYWORDS is None:
        from providers.constants import VISION_KEYWORDS as vk, normalize_timeout as nt
        VISION_KEYWORDS = vk
        normalize_timeout = nt

# =============================================================================
# Image Encoding Utilities
# =============================================================================

def encode_image(image_data: Any) -> str:
    """
    Encode image bytes to base64 data URL.
    
    This is a centralized function for image encoding used across all providers.
    
    Args:
        image_data: Raw image bytes (bytes, bytearray) or base64 string
        
    Returns:
        Base64 data URL string (data:image/png;base64,...)
        
    Raises:
        TypeError: If image_data is not bytes, bytearray, or str
    """
    if isinstance(image_data, (bytes, bytearray)):
        return "data:image/png;base64," + base64.b64encode(image_data).decode()
    if isinstance(image_data, str):
        # If already a base64 string, wrap it properly
        if image_data.startswith("data:image"):
            return image_data
        return "data:image/png;base64," + image_data
    raise TypeError(f"Unsupported image type: {type(image_data)}. Expected bytes, bytearray, or str.")


def encode_image_bytes(image_data: bytes) -> str:
    """
    Encode image bytes to base64 string (without data URL prefix).
    
    Args:
        image_data: Raw image bytes
        
    Returns:
        Base64 encoded string
    """
    return base64.b64encode(image_data).decode('utf-8')


def decode_base64_image(base64_string: str) -> bytes:
    """
    Decode base64 string to image bytes.
    
    Args:
        base64_string: Base64 encoded string (with or without data URL prefix)
        
    Returns:
        Decoded image bytes
    """
    # Remove data URL prefix if present
    if base64_string.startswith("data:image"):
        base64_string = base64_string.split(",", 1)[1]
    
    return base64.b64decode(base64_string)


@dataclass
class ModelInfo:
    """Information about a model."""
    id: str
    is_vision: bool = False


# Cache duration for model lists
MODEL_CACHE_DURATION = 60  # 60 seconds

# In-memory cache for model lists
_models_cache: Dict[str, Dict[str, Any]] = {}
_cache_timestamps: Dict[str, float] = {}


def get_available_models(base_url: str, api_key: str,
                         force_refresh: bool = False,
                         test_vision_capabilities: bool = True) -> List[ModelInfo]:
    """
    Fetch available models from the LMStudio/OpenAI-compatible endpoint.
    Uses caching to prevent frequent API calls.
    Provides fallback behavior when OpenAI client is not available.

    Args:
        base_url: API endpoint URL
        api_key: API key
        force_refresh: If True, bypass cache and fetch fresh list
        test_vision_capabilities: If True, test actual vision capabilities

    Returns:
        List of ModelInfo objects
    """
    current_time = time.time()
    cache_key = f"{base_url}:{api_key}"

    # Check cache
    cache_expired = (
        cache_key not in _models_cache or
        cache_key not in _cache_timestamps or
        (current_time - _cache_timestamps.get(cache_key, 0)) > MODEL_CACHE_DURATION
    )

    if not force_refresh and not cache_expired and cache_key in _models_cache:
        logger = get_logger(__name__)
        logger.info(f"Using cached models (cached {int(current_time - _cache_timestamps[cache_key])}s ago)")
        return _models_cache[cache_key]

    if not OPENAI_AVAILABLE:
        logger = get_logger(__name__)
        logger.warning("OpenAI client not available. Providing common default models as fallback.")
        fallback_models = _get_fallback_models()
        _models_cache[cache_key] = fallback_models
        _cache_timestamps[cache_key] = current_time
        return fallback_models

    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.models.list()
    except Exception as conn_error:
        logger = get_logger(__name__)
        logger.error(f"Connection error when fetching models: {conn_error}")
        fallback_models = _get_fallback_models()
        _models_cache[cache_key] = fallback_models
        _cache_timestamps[cache_key] = current_time
        return fallback_models

    models = []
    for model in response.data:
        # Use shared vision detection from constants
        is_vision = is_vision_model_by_id(model.id)

        model_info = ModelInfo(
            id=model.id,
            is_vision=is_vision
        )
        models.append(model_info)

    _models_cache[cache_key] = models
    _cache_timestamps[cache_key] = current_time
    logger = get_logger(__name__)
    logger.info(f"Fetched {len(models)} models from API")
    return models


def is_vision_model(model_data) -> bool:
    """
    Determine if a model is vision-capable based on its ID and metadata.
    Supports both ModelInfo objects and raw model objects.
    """
    if isinstance(model_data, ModelInfo):
        return model_data.is_vision
    if isinstance(model_data, str):
        return is_vision_model_by_id(model_data)
    model_id = getattr(model_data, 'id', '') or ''
    return is_vision_model_by_id(model_id)


def is_vision_model_by_id(model_id: str, client=None) -> bool:
    """
    Determine if a model is vision-capable based on its ID and actual capability testing.
    Falls back to keyword matching if client is not provided.

    Args:
        model_id: Model identifier string
        client: Optional API client for actual capability testing

    Returns:
        True if model is vision-capable
    """
    if not model_id:
        return False

    # If client is provided, test actual capability
    if client is not None:
        return test_model_vision_capability(client, model_id)

    # Use shared vision detection from constants
    from providers.constants import is_vision_model as check_vision_model
    return check_vision_model(model_id)


def test_model_vision_capability(client, model_id: str, timeout: int = 10) -> bool:
    """
    Test if a model actually supports vision capabilities by making a real API call.
    """
    def test_call():
        test_image_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        response = client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{test_image_b64}"}}
                ]
            }],
            max_tokens=5,
            timeout=timeout
        )
        return True

    try:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(test_call)
            result = future.result(timeout=min(timeout + 2, 15))
            return result
    except concurrent.futures.TimeoutError:
        logger = get_logger(__name__)
        logger.warning(f"Warning: Vision capability test timed out for {model_id}")
        return False
    except Exception as e:
        error_str = str(e).lower()
        unsupported_indicators = [
            'image', 'vision', 'multimodal', 'not supported',
            'not implemented', 'invalid content type', 'does not support',
            'unsupported', 'not_accepting', 'not_accepting_images'
        ]
        if any(indicator in error_str for indicator in unsupported_indicators):
            return False
        else:
            logger = get_logger(__name__)
            logger.warning(f"Warning: Could not determine vision capability for {model_id}: {e}")
            return False


def _get_fallback_models() -> List[ModelInfo]:
    """Get fallback models when API is unavailable."""
    return [
        ModelInfo(id="qwen2.5-vl-7b-instruct", is_vision=True),
        ModelInfo(id="gemma-2b-it", is_vision=True),
        ModelInfo(id="gemma-7b-it", is_vision=True),
        ModelInfo(id="llava-v1.6-mistral", is_vision=True),
        ModelInfo(id="gpt-4o", is_vision=True),
        ModelInfo(id="gpt-4o-mini", is_vision=True),
        ModelInfo(id="gemini-1.5-pro", is_vision=True),
        ModelInfo(id="claude-3-5-sonnet-20241022", is_vision=True),
        ModelInfo(id="llama3.2-11b-vision-preview", is_vision=True),
        ModelInfo(id="mistral-small", is_vision=False),
        ModelInfo(id="gpt-3.5-turbo", is_vision=False),
        ModelInfo(id="llama2-7b", is_vision=False),
    ]


def get_best_vision_model(base_url: str, api_key: str, fallback: str) -> str:
    """Find the best available vision model."""
    models = get_available_models(base_url, api_key)
    vision_models = [m.id for m in models if m.is_vision]
    
    if vision_models:
        logger = get_logger(__name__)
        logger.info(f"Found vision models: {vision_models}")
        preferred_order = ['qwen', 'llava', 'gpt', 'claude', 'gemini']
        for pref in preferred_order:
            for vm in vision_models:
                if pref in vm.lower():
                    return vm
        return vision_models[0]
    
    logger = get_logger(__name__)
    logger.info("No auto-detected vision models found. Using fallback.")
    return fallback

