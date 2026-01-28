"""
LM Studio Provider Implementation

This provider implements the OCRProvider interface for LM Studio,
which provides OpenAI-compatible API endpoints for local models.
"""

import sys
from typing import List, Optional
from pathlib import Path

from openai import OpenAI

from .base import OCRProvider, ProviderConfig
from .constants import (
    VISION_KEYWORDS,
    DEFAULT_BASE_URLS,
    DEFAULT_API_KEYS,
    DEFAULT_MODELS,
    FALLBACK_MODELS,
    normalize_timeout,
    is_vision_model as check_vision_model,
)
from model_utils import ModelInfo, encode_image
from logging_config import get_logger


# Default vision model for LM Studio
DEFAULT_LMSTUDIO_MODEL = DEFAULT_MODELS.get('lmstudio', 'qwen/qwen3-vl-8b')


class LMStudioProvider(OCRProvider):
    """
    Provider implementation for LM Studio with OpenAI-compatible API.
    
    LM Studio runs local LLMs with an OpenAI-compatible API interface.
    This provider supports vision models like Qwen-VL for OCR tasks.
    """
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        config: Optional[ProviderConfig] = None
    ):
        """
        Initialize LM Studio provider.
        
        Args:
            base_url: LM Studio server URL (default: http://localhost:1234/v1)
            api_key: API key (default: lm-studio)
            model: Vision model ID (default: qwen/qwen3-vl-8b)
            timeout: Request timeout in seconds (default: 300)
            config: ProviderConfig object (alternative to individual args)
        """
        if config:
            super().__init__(config)
        else:
            final_timeout = normalize_timeout(timeout)
            
            if base_url or api_key:
                config_obj = ProviderConfig(
                    base_url=base_url or DEFAULT_BASE_URLS.get('lmstudio', ''),
                    api_key=api_key or DEFAULT_API_KEYS.get('lmstudio', 'lm-studio'),
                    model=model or DEFAULT_LMSTUDIO_MODEL,
                    timeout=final_timeout
                )
            else:
                # Let the base class assign the default base URL and API key
                config_obj = ProviderConfig(
                    model=model or DEFAULT_LMSTUDIO_MODEL,
                    timeout=final_timeout
                )
            
            super().__init__(config_obj)
    
    @property
    def model(self) -> str:
        """Get the configured model ID."""
        return self.config.model or DEFAULT_LMSTUDIO_MODEL
    
    def initialize(self) -> bool:
        """
        Initialize the OpenAI client for LM Studio.

        Returns:
            True if client created successfully
        """
        try:
            # Detect Apple Silicon for Metal GPU optimization
            import platform
            
            processor = platform.processor()
            is_apple_silicon = processor in ['arm', 'arm64'] or 'Apple' in platform.platform()
            
            logger = get_logger(__name__)
            if is_apple_silicon:
                logger.info("✓ Apple Silicon detected - Metal GPU will be used by LM Studio")
            
            # Ensure timeout is an integer
            timeout_value = normalize_timeout(self.config.timeout)

            # Use the latest OpenAI client best practices for timeout
            import httpx

            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=httpx.Timeout(timeout_value, connect=10.0)
            )
            return self.health_check()
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Failed to initialize LM Studio client: {e}")
            return False
    
    def _get_ocr_prompt(self, page_number: int) -> str:
        """
        Get the OCR prompt for a specific page.

        Args:
            page_number: 1-based page number

        Returns:
            OCR prompt string
        """
        return (
            "Perform precise optical character recognition on this document image. "
            "Extract ALL text content with exact formatting, spacing, and structure preservation. "
            "Include all symbols, numbers, and punctuation as they appear. "
            "Do not summarize, analyze, or add commentary. "
            "Return only the raw text content.\n"
            f"Document Page {page_number}:"
        )
    
    def process_page(self, image_data: bytes, prompt: Optional[str] = None, system_prompt: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """
        Process a single page image and extract text with retry logic.
        Supports cancellation during streaming operations.
        """
        if not self._client:
            raise RuntimeError("Provider not initialized. Call initialize() first.")
        
        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number = int(prompt.split("Page ")[1].split(":")[0])
            except (ValueError, IndexError):
                pass
        
        ocr_prompt = prompt or self._get_ocr_prompt(page_number)
        # Use lightweight prompt for local models
        effective_system_prompt = system_prompt or self.config.system_prompt or self.get_system_prompt('local')

        messages = []
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})
            
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": ocr_prompt},
                {"type": "image_url", "image_url": {"url": encode_image(image_data)}},
            ],
        })
        
        def _do_completion():
            return self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True
            )

        try:
            response = self._with_retry(_do_completion)
            
            # Collect streaming response with cancellation support
            text = ""
            for chunk in response:
                # Check for cancellation before processing each chunk
                if session_id and self.is_session_cancelled(session_id):
                    # Close the response stream to abort
                    try:
                        response.close()
                    except Exception:
                        pass
                    raise Exception("Processing cancelled by user")
                
                if chunk.choices[0].delta.content:
                    text += chunk.choices[0].delta.content
            
            return text
        except Exception as e:
            if "cancelled" in str(e).lower():
                raise RuntimeError(f"OCR processing cancelled: {e}")
            raise RuntimeError(f"LM Studio OCR processing failed after retries: {e}")

    def get_available_models(self, test_vision_capabilities: bool = True) -> List[ModelInfo]:
        """
        Get list of available models from LM Studio with vision capability detection.

        Args:
            test_vision_capabilities: If True, test actual vision capabilities

        Returns:
            List of ModelInfo objects
        """
        if not self._client:
            if not self.initialize():
                return []

        try:
            response = self._client.models.list()

            models = []
            for model in response.data:
                # Use shared vision detection from constants
                is_vision = check_vision_model(model.id)

                model_info = ModelInfo(
                    id=model.id,
                    is_vision=is_vision
                )
                models.append(model_info)

            return models
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error fetching models from LM Studio: {e}")
            return []
    
    def is_vision_model(self, model_id: str) -> bool:
        """
        Check if a model supports vision/image input.

        Args:
            model_id: Model identifier to check

        Returns:
            True if model supports vision
        """
        # Use shared vision detection from constants
        return check_vision_model(model_id)
    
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
            logger = get_logger(__name__)
            logger.info(f"Found vision models: {vision_models}")
            return vision_models[0]
        
        logger = get_logger(__name__)
        logger.info("No auto-detected vision models found. Using fallback.")
        return fallback or self.model
    
    def health_check(self) -> bool:
        """
        Check if LM Studio is accessible.
        
        Returns:
            True if provider is healthy
        """
        if not self._client:
            return False
        
        try:
            # Try a simple request to check connectivity
            self._client.models.list()
            return True
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"LM Studio health check failed: {e}")
            return False
    
    def warmup(self) -> bool:
        """
        Send a warmup request to prepare the model.
        Attempts to load/verify the model is available.
        
        Returns:
            True if warmup successful
        """
        if not self._client:
            return False
        
        try:
            # First, check if model is available by listing models
            models = self._client.models.list()
            model_ids = [m.id for m in models.data]
            
            # Check if our model is in the list
            if self.model not in model_ids:
                logger = get_logger(__name__)
                logger.warning(f"Model '{self.model}' not found in available models: {model_ids}")
                # Try to find a similar vision model
                for model_id in model_ids:
                    if self.is_vision_model(model_id):
                        logger = get_logger(__name__)
                        logger.info(f"Using alternative vision model: {model_id}")
                        return True
                return False
            
            # Send a simple warmup request
            self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [{"type": "text", "text": "test"}]}],
                max_tokens=5
            )
            return True
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"LM Studio warmup failed: {e}")
            return False
    
    def cleanup(self):
        """Clean up provider resources."""
        self._client = None


# Convenience function for quick provider creation
def create_lmstudio_provider(
    base_url: str = DEFAULT_BASE_URLS.get('lmstudio', 'http://localhost:1234/v1'),
    api_key: str = DEFAULT_API_KEYS.get('lmstudio', 'lm-studio'),
    model: str = DEFAULT_LMSTUDIO_MODEL,
    timeout: int = 300
) -> LMStudioProvider:
    """
    Create and initialize an LM Studio provider.
    
    Args:
        base_url: LM Studio server URL
        api_key: API key
        model: Vision model ID
        timeout: Request timeout
        
    Returns:
        Initialized LMStudioProvider instance
    """
    provider = LMStudioProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout
    )
    provider.initialize()
    return provider


if __name__ == "__main__":
    # Quick test of the provider
    if len(sys.argv) < 2:
        logger = get_logger(__name__)
        logger.info("Usage: python lmstudio.py <IMAGE_PATH>")
        sys.exit(1)
    
    from pathlib import Path
    image_path = Path(sys.argv[1])
    
    if not image_path.exists():
        logger = get_logger(__name__)
        logger.error(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    provider = create_lmstudio_provider()
    
    if provider.health_check():
        logger = get_logger(__name__)
        logger.info(f"LM Studio connected successfully")
        logger = get_logger(__name__)
        logger.info(f"Available models: {provider.get_available_models()}")
        
        # Process a test image
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        logger = get_logger(__name__)
        logger.info(f"Processing image: {image_path}")
        text = provider.process_page(image_data)
        logger = get_logger(__name__)
        logger.info(f"Extracted text:\n{text}")
    else:
        logger = get_logger(__name__)
        logger.error("LM Studio not accessible. Make sure the server is running.")

