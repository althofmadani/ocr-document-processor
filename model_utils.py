"""
Model Utilities Module

This module provides utilities for working with AI models,
including caching, vision model detection, and image encoding.
"""

import os
import time
import re
import base64
import concurrent.futures
from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

# Import OpenAI client
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger = get_logger(__name__)
    logger.warning("OpenAI client not installed. Model utilities limited.")

# Import shared constants to eliminate redundancy
# Use deferred import to avoid circular dependency with providers package
def _get_constants():
    """Lazy load constants to avoid circular import."""
    from providers.constants import VISION_KEYWORDS, normalize_timeout
    return VISION_KEYWORDS, normalize_timeout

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
    owned_by: Optional[str] = None
    created: Optional[int] = None
    object: Optional[str] = None
    permissions: Optional[list] = None
    root: Optional[str] = None
    parent: Optional[str] = None
    metadata: Optional[dict] = None
    max_tokens: Optional[int] = None
    capabilities: Optional[dict] = None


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
        model_metadata = {}
        for attr in ['created', 'object', 'owned_by', 'root', 'parent']:
            if hasattr(model, attr):
                model_metadata[attr] = getattr(model, attr)
        if hasattr(model, 'permission'):
            model_metadata['permissions'] = getattr(model, 'permission')

        # Use shared vision detection from constants
        is_vision = is_vision_model_by_id(model.id)

        model_info = ModelInfo(
            id=model.id,
            is_vision=is_vision,
            owned_by=getattr(model, 'owned_by', None),
            created=getattr(model, 'created', None),
            object=getattr(model, 'object', None),
            permissions=getattr(model, 'permission', None),
            root=getattr(model, 'root', None),
            parent=getattr(model, 'parent', None),
            metadata=model_metadata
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


def _is_vision_model_by_id_keyword(model_id: str) -> bool:
    """
    Check if a model is vision-capable based on its ID using keyword matching.
    Uses shared VISION_KEYWORDS from constants.

    Args:
        model_id: Model identifier string

    Returns:
        True if model is likely vision-capable
    """
    _ensure_constants()  # Ensure constants are loaded
    if not model_id:
        return False

    model_id_lower = model_id.lower().strip()

    # Check for known non-vision patterns first
    if _is_known_non_vision_model(model_id_lower):
        return False

    # Check if this is a known vision model using shared keywords
    if _is_known_vision_model(model_id_lower):
        return True

    # Check for generic vision indicators
    if _has_vision_indicators(model_id_lower):
        return True

    return False


def _is_known_non_vision_model(model_id_lower: str) -> bool:
    """Check if the model is known to NOT be a vision model."""
    non_vision_patterns = [
        r'\btext-embedding\b', r'\bembedding\b', r'\bclassifier\b',
        r'\brerank\b', r'\btts\b', r'\btext-to-speech\b', r'\bspeech\b',
        r'\baudio\b', r'\btranslation\b', r'\bcode\b', r'\bcoder\b',
        r'\bmath\b', r'\btheorem\b',
    ]

    for pattern in non_vision_patterns:
        if re.search(pattern, model_id_lower):
            return True

    non_vision_suffixes = ['-text', '-instruct', '-chat', '-base', '-dpo', '-sft']
    for suffix in non_vision_suffixes:
        if model_id_lower.endswith(suffix):
            return True

    has_non_vision_indicators = any(indicator in model_id_lower for indicator in ['text', 'instruct', 'chat'])
    has_vision_indicators = any(indicator in model_id_lower for indicator in ['vision', 'vl', 'image', 'visual', 'multimodal'])

    if has_non_vision_indicators and not has_vision_indicators:
        return True

    return False


def _is_known_vision_model(model_id_lower: str) -> bool:
    """Check if the model is known to be a vision model using shared keywords."""
    _ensure_constants()  # Ensure VISION_KEYWORDS is loaded
    for keyword in VISION_KEYWORDS:
        if keyword in model_id_lower:
            return True

    # Enhanced check for model families with vision variants
    vision_families = [
        ('gemma', ['vl', 'vision', 'image', '-it']),
        ('qwen', ['vl', 'vision', 'image', 'vl-']),
        ('llava', ['vl', 'vision', 'image']),
        ('llama', ['vision', 'vl', 'image']),
        ('internvl', ['chat', 'vision']),
        ('minicpm', ['v', 'vision', 'image']),
        ('moondream', ['2', 'v2', 'v']),
    ]

    for family, indicators in vision_families:
        family_pattern = r'\b' + re.escape(family) + r'\b'
        if re.search(family_pattern, model_id_lower):
            for indicator in indicators:
                if indicator in model_id_lower:
                    return True
            if family in ['qwen', 'llava', 'gemma'] and not any(word in model_id_lower for word in ['text', 'embedding']):
                return True

    # Check for specific patterns that indicate vision capability
    vision_patterns = [
        r'.*\b(vision|vl|multimodal|visual)\b.*',
        r'.*-vision\b', r'.*\bvision-.*', r'.*[.-]vl\b',
        r'.*\bvl-.*', r'.*[.-]multimodal\b', r'.*\bmultimodal-.*',
        r'.*[.-]visual\b', r'.*\bvisual-.*',
    ]

    for pattern in vision_patterns:
        if re.search(pattern, model_id_lower):
            return True

    return False


def _has_vision_indicators(model_id_lower: str) -> bool:
    """Check if the model has generic vision indicators."""
    generic_indicators = ['vision', 'vl', 'image', 'multimodal', 'visual']

    for indicator in generic_indicators:
        pattern = r'\b' + re.escape(indicator) + r'\b'
        if re.search(pattern, model_id_lower):
            return True

    compound_indicators = ['img', 'vision', 'vl-', 'image-']
    for indicator in compound_indicators:
        if indicator in model_id_lower:
            if indicator == 'img' and 'embedding' not in model_id_lower:
                return True
            elif indicator in ['vision', 'vl-', 'image-']:
                return True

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


def filter_vision_models(models: List[ModelInfo]) -> List[ModelInfo]:
    """Filter a list of models to only vision-capable models."""
    return [m for m in models if m.is_vision]


def sort_models_by_preference(models: List[ModelInfo], 
                               preferences: Optional[List[str]] = None) -> List[ModelInfo]:
    """Sort models by preference order."""
    if preferences is None:
        preferences = ['qwen', 'llava', 'gpt', 'claude', 'gemini', 'moondream']
    
    def sort_key(model: ModelInfo) -> int:
        model_lower = model.id.lower()
        for i, pref in enumerate(preferences):
            if pref in model_lower:
                return i
        return len(preferences)
    
    return sorted(models, key=sort_key)


def clear_model_cache() -> None:
    """Clear the in-memory model cache."""
    global _models_cache, _cache_timestamps
    _models_cache.clear()
    _cache_timestamps.clear()
    logger = get_logger(__name__)
    logger.info("Model cache cleared")


def refresh_models_from_api(base_url: str, api_key: str, test_vision_capabilities: bool = True) -> List[ModelInfo]:
    """Force refresh models from the API by bypassing cache."""
    try:
        if not OPENAI_AVAILABLE:
            logger = get_logger(__name__)
            logger.warning("OpenAI client not available for model fetching.")
            return []

        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.models.list()

        models = []
        for model in response.data:
            model_metadata = {}
            for attr in ['created', 'object', 'owned_by', 'root', 'parent']:
                if hasattr(model, attr):
                    model_metadata[attr] = getattr(model, attr)
            if hasattr(model, 'permission'):
                model_metadata['permissions'] = getattr(model, 'permission')

            is_vision = is_vision_model_by_id(model.id, client=client) if test_vision_capabilities else is_vision_model_by_id(model.id)

            model_info = ModelInfo(
                id=model.id,
                is_vision=is_vision,
                owned_by=getattr(model, 'owned_by', None),
                created=getattr(model, 'created', None),
                object=getattr(model, 'object', None),
                permissions=getattr(model, 'permission', None),
                root=getattr(model, 'root', None),
                parent=getattr(model, 'parent', None),
                metadata=model_metadata
            )
            models.append(model_info)

        cache_key = f"{base_url}:{api_key}"
        _models_cache[cache_key] = models
        _cache_timestamps[cache_key] = time.time()

        logger = get_logger(__name__)
        logger.info(f"Refreshed {len(models)} models from API")
        return models

    except Exception as e:
        logger = get_logger(__name__)
        logger.error(f"Error refreshing models from API: {e}")
        return []


def get_model_cache_info() -> Dict[str, Any]:
    """Get information about the current model cache state."""
    current_time = time.time()
    
    cache_info = {
        'cached_endpoints': len(_models_cache),
        'entries': []
    }
    
    for cache_key, models in _models_cache.items():
        timestamp = _cache_timestamps.get(cache_key, 0)
        age = current_time - timestamp
        is_expired = age > MODEL_CACHE_DURATION
        
        cache_info['entries'].append({
            'endpoint_hash': hash(cache_key),
            'model_count': len(models),
            'age_seconds': age,
            'is_expired': is_expired
        })
    
    return cache_info

