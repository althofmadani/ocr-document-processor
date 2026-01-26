"""
OCR Providers Package

This package contains provider implementations for various LLM services.
Each provider implements the OCRProvider abstract base class.
"""

from .base import OCRProvider, ProviderConfig
from .lmstudio import LMStudioProvider
from .ollama import OllamaProvider
from .gemini import GeminiProvider
from .cerebras import CerebrasProvider

# Provider registry for dynamic provider selection
PROVIDERS = {
    'lmstudio': LMStudioProvider,
    'ollama': OllamaProvider,
    'gemini': GeminiProvider,
    'cerebras': CerebrasProvider,
}

def get_provider(provider_name: str, **kwargs) -> OCRProvider:
    """
    Factory function to get a provider instance by name.
    
    Args:
        provider_name: Name of the provider (e.g., 'lmstudio', 'ollama')
        **kwargs: Configuration arguments for the provider
        
    Returns:
        An instance of the requested provider
        
    Raises:
        ValueError: If provider is not found
    """
    provider_name = provider_name.lower()
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider_name}. Available providers: {list(PROVIDERS.keys())}")
    
    return PROVIDERS[provider_name](**kwargs)

def list_providers() -> list:
    """Return list of available provider names."""
    return list(PROVIDERS.keys())

def is_vision_model_supported(provider_name: str, model_id: str) -> bool:
    """
    Check if a model is supported by the specified provider.
    
    Args:
        provider_name: Name of the provider
        model_id: Model identifier to check
        
    Returns:
        True if the model is likely supported
    """
    provider = get_provider(provider_name)
    return provider.is_vision_model(model_id)

