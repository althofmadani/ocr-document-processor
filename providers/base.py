"""
Base OCR Provider Abstract Class

This module defines the abstract base class that all OCR providers must implement.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import sys

# Import ProviderConfig from the new config module for backward compatibility
# This imports the full ProviderConfig with temperature, max_tokens, system_prompt fields
from config import ProviderConfig as BaseProviderConfig

# Import ModelInfo and encode_image from model_utils
from model_utils import ModelInfo, encode_image

# Import get_logger for logging
from logging_config import get_logger

# Import shared constants to eliminate redundancy
# Direct import from constants module to avoid circular dependency with __init__.py
from providers.constants import (
    OCR_SYSTEM_PROMPT as SHARED_OCR_SYSTEM_PROMPT,
    DEFAULT_BASE_URLS,
    DEFAULT_API_KEYS,
    normalize_timeout,
)

# Keep local ProviderConfig for backward compatibility
# This ensures all providers use the same full ProviderConfig from config.py
ProviderConfig = BaseProviderConfig


@dataclass
class OCRResult:
    """Result from OCR processing of a single page."""
    page_number: int
    text: str
    confidence: Optional[float] = None
    model_used: Optional[str] = None
    processing_time: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OCRResponse:
    """Response from OCR processing of a document."""
    results: List[OCRResult]
    total_pages: int
    combined_text: str = ""
    success: bool = True
    error_message: Optional[str] = None
    total_processing_time: Optional[float] = None


class OCRProvider(ABC):
    """
    Abstract base class for OCR providers.
    
    All providers must implement the following methods:
    - initialize(): Set up the provider connection
    - process_page(): Process a single page image
    - process_document(): Process multiple pages
    - get_available_models(): List available models
    - is_vision_model(): Check if model supports vision
    - health_check(): Verify provider connectivity
    """
    
    # Note: Gemini SDK handles base URLs automatically
    # No base_url needed for gemini - uses official SDK
    # DEFAULT_BASE_URLS imported from providers/constants.py
    
    # Default OCR system prompt for consistent text extraction
    # Uses shared constant from providers/constants.py
    OCR_SYSTEM_PROMPT = SHARED_OCR_SYSTEM_PROMPT
    
    def __init__(self, config: Optional[ProviderConfig] = None):
        """
        Initialize the provider.
        
        Args:
            config: Provider configuration. If None, uses default config.
        """
        if config:
            self.config = config
            # Apply default base URL if none was provided in config
            if not self.config.base_url:
                provider_name = self.__class__.__name__.lower().replace('provider', '')
                default_base_url = DEFAULT_BASE_URLS.get(provider_name, "")
                self.config.base_url = default_base_url
            
            # Apply default API key if none was provided in config
            if not self.config.api_key:
                provider_name = self.__class__.__name__.lower().replace('provider', '')
                default_api_key = self._get_default_api_key(provider_name)
                self.config.api_key = default_api_key
        else:
            # Determine provider name from the class name
            provider_name = self.__class__.__name__.lower().replace('provider', '')
            default_base_url = DEFAULT_BASE_URLS.get(provider_name, "")
            
            # Set default API key based on provider
            default_api_key = self._get_default_api_key(provider_name)
            
            self.config = ProviderConfig(base_url=default_base_url, api_key=default_api_key)
        
        self._client = None
    
    def _get_default_api_key(self, provider_name: str) -> str:
        """
        Get the default API key for a specific provider.
        
        Args:
            provider_name: Name of the provider
            
        Returns:
            Default API key for the provider
        """
        return DEFAULT_API_KEYS.get(provider_name, "")
    
    def get_system_prompt(self, provider_type: str = 'local') -> str:
        """
        Get appropriate system prompt based on provider.
        
        Args:
            provider_type: 'local' for local models, 'cloud' for cloud APIs
            
        Returns:
            System prompt string optimized for provider
        """
        from providers.constants import OCR_SYSTEM_PROMPT_LIGHT, OCR_SYSTEM_PROMPT_VERBOSE
        
        if provider_type == 'local':
            return OCR_SYSTEM_PROMPT_LIGHT
        else:
            return OCR_SYSTEM_PROMPT_VERBOSE
    
    def _with_retry(self, func, *args, **kwargs):
        """
        Execute a function with exponential backoff retry for transient errors.
        """
        import time
        import random
        from exceptions import ProviderConnectionError, ProviderError
        
        max_retries = kwargs.pop('max_retries', 3)
        base_delay = 2
        
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # If it's the last attempt, raise the error
                if attempt == max_retries - 1:
                    raise
                
                # Identify transient errors that are worth retrying
                error_msg = str(e).lower()
                transient_indicators = [
                    'rate limit', '429', 'timeout', 'connection', '500', '502', '503', '504',
                    'overloaded', 'service unavailable', 'deadline exceeded'
                ]
                
                is_transient = any(indicator in error_msg for indicator in transient_indicators)
                
                if not is_transient:
                    raise
                
                # Calculate delay with jitter: base * 2^attempt + random
                delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                
                # Log the retry
                logger = get_logger(__name__)
                logger.warning(f"Transient error: {e}. Retrying in {delay:.2f}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(delay)
    
    @property
    def client(self):
        """Get the provider's client object."""
        return self._client
    
    @abstractmethod
    def initialize(self) -> bool:
        """
        Initialize the provider connection.
        
        Returns:
            True if initialization successful, False otherwise
        """
        pass
    
    @abstractmethod
    def process_page(self, image_data: bytes, prompt: Optional[str] = None, system_prompt: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """
        Process a single page image and extract text.
        
        Args:
            image_data: Raw image bytes (PNG, JPEG, etc.)
            prompt: Optional custom prompt for OCR
            system_prompt: Optional system prompt override
            session_id: Optional session ID for cancellation support
            
        Returns:
            Extracted text content
        """
        pass
    
    def process_document(
        self,
        page_images: List[bytes],
        progress_callback=None,
        prompt: Optional[str] = None
    ) -> OCRResponse:
        """
        Process multiple page images.
        
        Args:
            page_images: List of image bytes for each page
            progress_callback: Optional callback for progress updates
            prompt: Optional custom prompt for OCR
            
        Returns:
            OCRResponse with results for all pages
        """
        import time
        start_time = time.time()
        results = []
        
        total_pages = len(page_images)
        
        for idx, image_data in enumerate(page_images):
            if progress_callback:
                progress = int((idx / total_pages) * 100)
                progress_callback(
                    progress=progress,
                    current_page=idx + 1,
                    total_pages=total_pages,
                    message=f"Processing page {idx + 1} of {total_pages}..."
                )
            
            try:
                page_start = time.time()
                text = self.process_page(image_data, prompt)
                page_time = time.time() - page_start
                
                results.append(OCRResult(
                    page_number=idx + 1,
                    text=text,
                    model_used=self.config.model,
                    processing_time=page_time
                ))
            except Exception as e:
                results.append(OCRResult(
                    page_number=idx + 1,
                    text=f"[Error processing page {idx + 1}: {str(e)}]",
                    model_used=self.config.model
                ))
        
        total_time = time.time() - start_time
        combined = "\n\n".join(r.text for r in results)
        
        return OCRResponse(
            results=results,
            total_pages=total_pages,
            combined_text=combined,
            success=any(r.text and not r.text.startswith("[Error") for r in results),
            total_processing_time=total_time
        )
    
    @abstractmethod
    def get_available_models(self, test_vision_capabilities: bool = True) -> List[ModelInfo]:
        """
        Get list of available models from the provider with vision capability detection.

        Args:
            test_vision_capabilities: If True, test actual vision capabilities

        Returns:
            List of ModelInfo objects
        """
        pass
    
    @abstractmethod
    def is_vision_model(self, model_id: str) -> bool:
        """
        Check if a model supports vision/image input.
        
        Args:
            model_id: Model identifier to check
            
        Returns:
            True if model supports vision, False otherwise
        """
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """
        Check if the provider is accessible and working.

        Returns:
            True if provider is healthy, False otherwise
        """
        pass

    def get_best_vision_model(self, fallback: Optional[str] = None) -> str:
        """
        Find the best available vision model.
        
        Args:
            fallback: Fallback model if none found
            
        Returns:
            Best vision model ID or fallback
        """
        model_infos = self.get_available_models()
        vision_models = [mi.id for mi in model_infos if mi.is_vision]
        
        if vision_models:
            return vision_models[0]
        
        return fallback or (self.config.model if self.config else "")

    def is_session_cancelled(self, session_id: Optional[str]) -> bool:
        """
        Check if a session has been marked for cancellation.
        
        This method allows streaming operations to check if cancellation
        was requested and abort early without waiting for the full response.
        
        Args:
            session_id: The session ID to check (None if no session)
            
        Returns:
            True if the session is cancelled, False otherwise
        """
        if not session_id:
            return False
        
        try:
            # Import here to avoid circular imports
            from app import is_session_cancelled
            return is_session_cancelled(session_id)
        except ImportError:
            # Fallback: try direct import
            try:
                from session_manager import get_session
                session = get_session(session_id)
                return session.cancel_requested if session else False
            except Exception:
                return False

    def warmup(self) -> bool:
        """
        Warm up the provider by sending a test request.
        Override in subclasses if needed.

        Returns:
            True if warmup successful, False otherwise
        """
        # Default implementation returns True
        return True

    def cleanup(self):
        """Clean up provider resources. Override in subclasses if needed."""
        if self._client:
            self._client = None
    
    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()
        return False

