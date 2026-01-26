"""
Model Utilities Module

This module provides utilities for working with AI models,
including caching and vision model detection.
"""

import os
import time
from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

# Import cache utilities
from cache import get_model_cache, cached_model_list, FileCache

# Import OpenAI client
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️ OpenAI client not installed. Model utilities limited.")


@dataclass
class ModelInfo:
    """Information about a model."""
    id: str
    is_vision: bool = False
    owned_by: Optional[str] = None


# Cache duration for model lists
MODEL_CACHE_DURATION = 60  # 60 seconds


# In-memory cache for model lists
_models_cache: Dict[str, Dict[str, Any]] = {}
_cache_timestamps: Dict[str, float] = {}


def get_available_models(base_url: str, api_key: str, 
                         force_refresh: bool = False) -> List[ModelInfo]:
    """
    Fetch available models from the LMStudio/OpenAI-compatible endpoint.
    Uses caching to prevent frequent API calls.
    
    Args:
        base_url: API endpoint URL
        api_key: API key
        force_refresh: If True, bypass cache and fetch fresh list
        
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
        print(f"Using cached models (cached {int(current_time - _cache_timestamps[cache_key])}s ago)")
        return _models_cache[cache_key]
    
    if not OPENAI_AVAILABLE:
        print("OpenAI client not available for model fetching")
        return []
    
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.models.list()
        
        models = []
        for model in response.data:
            model_info = ModelInfo(
                id=model.id,
                is_vision=is_vision_model_by_id(model.id),
                owned_by=getattr(model, 'owned_by', None)
            )
            models.append(model_info)
        
        # Update cache
        _models_cache[cache_key] = models
        _cache_timestamps[cache_key] = current_time
        
        print(f"Fetched {len(models)} models from API")
        return models
        
    except Exception as e:
        print(f"Error fetching models: {e}")
        # Return cached data if available, even if expired
        if cache_key in _models_cache:
            print("Using expired cache as fallback")
            return _models_cache[cache_key]
        return []


def is_vision_model(model_data) -> bool:
    """
    Determine if a model is vision-capable based on its ID and metadata.
    Supports both ModelInfo objects and raw model objects.
    
    Args:
        model_data: Model data (ModelInfo or raw model object)
        
    Returns:
        True if model is vision-capable
    """
    # Handle ModelInfo objects
    if isinstance(model_data, ModelInfo):
        return model_data.is_vision
    
    # Handle string model IDs
    if isinstance(model_data, str):
        return is_vision_model_by_id(model_data)
    
    # Handle raw model objects
    model_id = getattr(model_data, 'id', '') or ''
    return is_vision_model_by_id(model_id)


def is_vision_model_by_id(model_id: str) -> bool:
    """
    Determine if a model is vision-capable based on its ID.
    
    Args:
        model_id: Model identifier string
        
    Returns:
        True if model is likely vision-capable
    """
    if not model_id:
        return False
    
    model_id_lower = model_id.lower()
    
    # Known vision keywords - Updated with latest models
    vision_keywords = [
        # OpenAI models
        'gpt-4o', 'gpt-4o-mini', 'gpt-4-vision', 'gpt-4-turbo', 
        'gpt-4.1', 'gpt-4.5', 'vision',
        
        # Anthropic models
        'claude-3', 'claude-3.5', 'claude-3.7', 'claude-4', 
        'opus', 'sonnet', 'haiku',
        
        # Google Gemini models
        'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash', 
        'gemini-2.0-flash', 'gemini-2.5-pro', 'gemini-2.5-flash',
        
        # Common vision model keywords
        'vision', 'vl', 'llava', 'mm-proj', 'multimodal', 
        'moondream', 'bakllava', 'minicpm', 'pixtral', 'internvl',
        'mplug', 'cogvlm', 'deepseek-vl', 'gemma', 'llama-3.2', 'qwen'
    ]
    
    # Check ID for keywords
    if any(keyword in model_id_lower for keyword in vision_keywords):
        return True
        
    return False


def get_best_vision_model(base_url: str, api_key: str, fallback: str) -> str:
    """
    Find the best available vision model.
    
    Args:
        base_url: API endpoint URL
        api_key: API key
        fallback: Fallback model if none found
        
    Returns:
        Best vision model ID or fallback
    """
    models = get_available_models(base_url, api_key)
    
    vision_models = [m.id for m in models if m.is_vision]
    
    if vision_models:
        print(f"Found vision models: {vision_models}")
        
        # Prioritize common known vision models
        preferred_order = ['qwen', 'llava', 'gpt', 'claude', 'gemini']
        for pref in preferred_order:
            for vm in vision_models:
                if pref in vm.lower():
                    return vm
        
        # If no preferred model found, return the first one
        return vision_models[0]
    
    print("No auto-detected vision models found. Using fallback.")
    return fallback


def filter_vision_models(models: List[ModelInfo]) -> List[ModelInfo]:
    """
    Filter a list of models to only vision-capable models.
    
    Args:
        models: List of ModelInfo objects
        
    Returns:
        List of vision-capable models
    """
    return [m for m in models if m.is_vision]


def sort_models_by_preference(models: List[ModelInfo], 
                               preferences: Optional[List[str]] = None) -> List[ModelInfo]:
    """
    Sort models by preference order.
    
    Args:
        models: List of ModelInfo objects
        preferences: List of model name prefixes in priority order
        
    Returns:
        Sorted list of models
    """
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
    print("Model cache cleared")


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

