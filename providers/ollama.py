"""
Ollama Provider Implementation

This provider implements the OCRProvider interface for Ollama,
which provides local LLM inference with vision support.
"""

from typing import List, Optional

import requests

from .base import OCRProvider, ProviderConfig
from .constants import (
    VISION_KEYWORDS,
    DEFAULT_BASE_URLS,
    FALLBACK_MODELS,
    DEFAULT_MODELS,
    normalize_timeout,
    is_vision_model as check_vision_model,
)
from model_utils import ModelInfo, encode_image_bytes
from logging_config import get_logger


# Default vision model for Ollama (cloud model for remote access)
DEFAULT_OLLAMA_MODEL = DEFAULT_MODELS.get('ollama', 'qwen2.5-vl:7b-instruct-1of1')

# Cloud Ollama endpoints (use OpenAI-compatible API)
CLOUD_ENDPOINTS = [
    'https://cloud.ollama.ai',
    'https://api.ollama.cloud',
]

# OpenAI-compatible Ollama endpoints
OPENAI_COMPATIBLE_SUFFIXES = ['/v1', '/v1/chat', '/v1/chat/completions']


class OllamaProvider(OCRProvider):
    """
    Provider implementation for Ollama inference.
    
    This provider supports both local and cloud Ollama instances:
    - Local: http://localhost:11434 (uses native /api/chat endpoint)
    - Cloud: https://cloud.ollama.ai (uses OpenAI-compatible /v1/chat/completions)
    
    The provider automatically detects the endpoint type and uses the appropriate API format.
    """
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        config: Optional[ProviderConfig] = None
    ):
        """
        Initialize Ollama provider.
        
        Args:
            base_url: Ollama server URL (default: http://localhost:11434)
            model: Vision model ID (default: qwen2.5-vl:7b-instruct-1of1)
            timeout: Request timeout in seconds (default: 600 for cloud models)
            config: ProviderConfig object (alternative to individual args)
        """
        # Detect if this is a cloud/OpenAI-compatible endpoint
        is_openai_compatible = False
        if base_url:
            is_openai_compatible = any(suffix in base_url for suffix in OPENAI_COMPATIBLE_SUFFIXES)
        elif config and config.base_url:
            is_openai_compatible = any(suffix in config.base_url for suffix in OPENAI_COMPATIBLE_SUFFIXES)
        
        if config:
            super().__init__(config)
        else:
            # Determine if this is a cloud endpoint
            is_cloud = False
            if base_url:
                is_cloud = any(endpoint in base_url for endpoint in CLOUD_ENDPOINTS)
            
            effective_base_url = base_url or ""
            effective_timeout = normalize_timeout(timeout)
            
            # Use longer timeout for cloud endpoints
            if is_cloud or is_openai_compatible:
                effective_timeout = max(effective_timeout, 600)
            
            if base_url:
                config_obj = ProviderConfig(
                    base_url=effective_base_url,
                    api_key="",  # Ollama doesn't use API keys
                    model=model or DEFAULT_OLLAMA_MODEL,
                    timeout=effective_timeout
                )
            else:
                config_obj = ProviderConfig(
                    api_key="",  # Ollama doesn't use API keys
                    model=model or DEFAULT_OLLAMA_MODEL,
                    timeout=effective_timeout
                )
            
            super().__init__(config_obj)
        
        # Track initialization state and API type
        self._initialized = False
        self._is_openai_compatible = is_openai_compatible
    
    @property
    def model(self) -> str:
        """Get the configured model ID."""
        return self.config.model or DEFAULT_OLLAMA_MODEL
    
    def initialize(self) -> bool:
        """
        Initialize the Ollama client connection.
        Supports both local and cloud Ollama instances.
        
        Returns:
            True if connection successful
        """
        # Detect if this is an OpenAI-compatible endpoint
        self._is_openai_compatible = any(
            suffix in self.config.base_url for suffix in OPENAI_COMPATIBLE_SUFFIXES
        )
        
        # Check if this is a cloud endpoint
        is_cloud = any(endpoint in self.config.base_url for endpoint in CLOUD_ENDPOINTS)
        
        # Ensure timeout is an integer
        self.config.timeout = normalize_timeout(self.config.timeout)
        
        # For cloud endpoints, use a longer timeout
        if is_cloud or self._is_openai_compatible:
            self.config.timeout = max(self.config.timeout, 600)
        
        self._initialized = self.health_check()
        return self._initialized
    
    def _is_openai_endpoint(self) -> bool:
        """Check if the configured base URL is an OpenAI-compatible endpoint."""
        return getattr(self, '_is_openai_compatible', False) or any(
            suffix in self.config.base_url for suffix in OPENAI_COMPATIBLE_SUFFIXES
        )
    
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
        if not self._initialized:
            if not self.initialize():
                raise RuntimeError("Ollama provider not initialized properly.")

        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number_str = prompt.split("Page ")[1].split(":")[0]
                page_number = int(page_number_str)
            except (ValueError, IndexError):
                pass

        ocr_prompt = self._get_ocr_prompt(page_number)
        if prompt and prompt != f"Page {page_number}:":
            ocr_prompt += f"\n\nContext: {prompt}"
        
        # Use lightweight prompt for local models
        effective_system_prompt = system_prompt or self.config.system_prompt or self.get_system_prompt('local')
        img64 = encode_image_bytes(image_data)
        temperature = getattr(self.config, 'temperature', 0.1)
        max_tokens = getattr(self.config, 'max_tokens', 8192)

        def _do_request():
            if self._is_openai_endpoint():
                headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
                messages = []
                if effective_system_prompt:
                    messages.append({"role": "system", "content": effective_system_prompt})
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ocr_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img64}"}},
                    ],
                })
                payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
                url = f"{self.config.base_url}/chat/completions"
                
                # Streaming response for OpenAI-compatible endpoints
                response = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout, stream=True)
                if response.status_code != 200:
                    raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
                
                # Collect streaming response with cancellation support
                text = ""
                for line in response.iter_lines():
                    # Check for cancellation before processing each chunk
                    if session_id and self.is_session_cancelled(session_id):
                        # Close the response stream to abort
                        try:
                            response.close()
                        except Exception:
                            pass
                        raise Exception("Processing cancelled by user")
                    
                    if line:
                        import json as json_lib
                        chunk = json_lib.loads(line)
                        if 'choices' in chunk and len(chunk['choices']) > 0:
                            delta = chunk['choices'][0].get('delta', {})
                            if 'content' in delta and delta['content']:
                                text += delta['content']
                return text
            else:
                headers = {"Content-Type": "application/json"}
                messages = []
                if effective_system_prompt:
                    messages.append({"role": "system", "content": effective_system_prompt})
                messages.append({"role": "user", "content": ocr_prompt, "images": [img64]})
                payload = {"model": self.model, "messages": messages, "stream": True, "options": {"temperature": temperature, "num_predict": max_tokens}}
                url = f"{self.config.base_url}/api/chat"
                
                # Streaming response for native Ollama endpoints
                response = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout, stream=True)
                if response.status_code != 200:
                    raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
                
                # Collect streaming response with cancellation support
                text = ""
                for line in response.iter_lines():
                    # Check for cancellation before processing each chunk
                    if session_id and self.is_session_cancelled(session_id):
                        # Close the response stream to abort
                        try:
                            response.close()
                        except Exception:
                            pass
                        raise Exception("Processing cancelled by user")
                    
                    if line:
                        import json as json_lib
                        chunk = json_lib.loads(line)
                        if 'message' in chunk and 'content' in chunk['message']:
                            text += chunk['message']['content']
                return text

        try:
            return self._with_retry(_do_request)
        except Exception as e:
            if "cancelled" in str(e).lower():
                raise RuntimeError(f"OCR processing cancelled: {e}")
            raise RuntimeError(f"Ollama OCR processing failed after retries: {e}")

    def get_available_models(self, test_vision_capabilities: bool = True) -> List[ModelInfo]:
        """
        Get list of available models from Ollama with vision capability detection.

        Args:
            test_vision_capabilities: If True, test actual vision capabilities

        Returns:
            List of ModelInfo objects
        """
        try:
            if self._is_openai_endpoint():
                # For OpenAI-compatible endpoints, we can't list models
                model_names = [self.model] if self.model else []
            else:
                # Use native Ollama API to list models
                url = f"{self.config.base_url}/api/tags"
                response = requests.get(url, headers={"Content-Type": "application/json"}, timeout=self.config.timeout)

                if response.status_code != 200:
                    logger = get_logger(__name__)
                    logger.error(f"Error fetching models from Ollama: {response.status_code} - {response.text}")
                    return []

                response_data = response.json()
                model_names = [model['name'] for model in response_data.get('models', [])]

            # Convert to ModelInfo objects with vision detection
            model_infos = []
            for model_name in model_names:
                # Use shared vision detection from constants
                is_vision = check_vision_model(model_name)

                model_info = ModelInfo(id=model_name, is_vision=is_vision)
                model_infos.append(model_info)

            return model_infos
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Error fetching models from Ollama: {e}")
            return []

    def is_vision_model(self, model_id: str) -> bool:
        """
        Check if a model supports vision/image input.

        Args:
            model_id: Model identifier to check

        Returns:
            True if model supports vision, False otherwise
        """
        # Use shared vision detection from constants
        return check_vision_model(model_id)

    def health_check(self) -> bool:
        """
        Check if the Ollama service is accessible.

        Returns:
            True if provider is healthy, False otherwise
        """
        try:
            if self._is_openai_endpoint():
                headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
                response = requests.get(f"{self.config.base_url}/models", headers=headers, timeout=min(self.config.timeout, 30))
                return response.status_code in [200, 401]
            else:
                response = requests.get(f"{self.config.base_url}/api/tags", timeout=min(self.config.timeout, 30))
                return response.status_code in [200, 401]
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Ollama health check failed: {e}")
            return False

    def warmup(self) -> bool:
        """
        Warm up the provider by sending a test request.

        Returns:
            True if warmup successful, False otherwise
        """
        try:
            if self._is_openai_endpoint():
                headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"}
                payload = {"model": self.model, "messages": [{"role": "user", "content": "Hello, are you there?"}], "max_tokens": 10}
                url = f"{self.config.base_url}/chat/completions"
                response = requests.post(url, headers=headers, json=payload, timeout=min(self.config.timeout, 30))
                return response.status_code == 200
            else:
                headers = {"Content-Type": "application/json"}
                payload = {"model": self.model, "messages": [{"role": "user", "content": "Hello, are you there?"}], "stream": False}
                url = f"{self.config.base_url}/api/chat"
                response = requests.post(url, headers=headers, json=payload, timeout=min(self.config.timeout, 30))
                return response.status_code == 200
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Ollama warmup failed: {e}")
            return False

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
            logger.info(f"Found vision models: {vision_models[:5]}")
            return vision_models[0]

        logger = get_logger(__name__)
        logger.info("No auto-detected vision models found. Using fallback.")
        return fallback or self.model

