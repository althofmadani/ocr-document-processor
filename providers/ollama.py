"""
Ollama Provider Implementation

This provider implements the OCRProvider interface for Ollama,
which provides local LLM inference with vision support.
"""

import base64
from typing import List, Optional

import requests

from .base import OCRProvider, ProviderConfig


# Default vision model for Ollama (cloud model for remote access)
DEFAULT_OLLAMA_MODEL = "qwen2.5-vl:7b-instruct-1of1"

# OCR-specific prompts for better text extraction
OCR_SYSTEM_PROMPT = (
    "You are an OCR (Optical Character Recognition) engine. "
    "Your ONLY task is to extract text from images. "
    "Never summarize, analyze, interpret, or explain the content. "
    "Return ONLY the raw text content exactly as it appears in the image, "
    "preserving the original formatting, line breaks, and structure."
)

OCR_USER_PROMPT_TEMPLATE = (
    "Please output only the text content from this image. "
    "Do not add any explanations, descriptions, summaries, or formatting. "
    "Extract every word, number, symbol, and punctuation mark exactly as written. "
    "Preserve the original line breaks, paragraphs, and layout structure.\n"
    "{page_info}"
)


class OllamaProvider(OCRProvider):
    """
    Provider implementation for Ollama inference.
    
    This provider supports both local and cloud Ollama instances:
    - Local: http://localhost:11434 (uses native /api/chat endpoint)
    - Cloud: https://cloud.ollama.ai (uses OpenAI-compatible /v1/chat/completions)
    
    The provider automatically detects the endpoint type and uses the appropriate API format.
    """
    
    # Vision model keywords for detection
    VISION_KEYWORDS = [
        'vision', 'vl', 'llava', 'moondream', 'bakllava', 'minicpm',
        'llava-phi', 'llava-llama3', 'bakllava', 'sharegpt4v',
        'qwen2.5-vl', 'qwen3-vl', 'internvl', 'pixtral'
    ]
    
    # Cloud Ollama endpoints (use OpenAI-compatible API)
    CLOUD_ENDPOINTS = [
        'https://cloud.ollama.ai',
        'https://api.ollama.cloud',
    ]
    
    # OpenAI-compatible Ollama endpoints
    OPENAI_COMPATIBLE_SUFFIXES = ['/v1', '/v1/chat', '/v1/chat/completions']
    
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
            is_openai_compatible = any(suffix in base_url for suffix in self.OPENAI_COMPATIBLE_SUFFIXES)
        elif config and config.base_url:
            is_openai_compatible = any(suffix in config.base_url for suffix in self.OPENAI_COMPATIBLE_SUFFIXES)
        
        if config:
            super().__init__(config)
        else:
            # Determine if this is a cloud endpoint
            is_cloud = False
            if base_url:
                is_cloud = any(endpoint in base_url for endpoint in self.CLOUD_ENDPOINTS)
            
            # Use appropriate defaults based on endpoint type
            effective_base_url = base_url or ""
            effective_timeout = timeout or (600 if is_cloud or is_openai_compatible else 300)
            
            if base_url:
                config_obj = ProviderConfig(
                    base_url=effective_base_url,
                    api_key="",  # Ollama doesn't use API keys
                    model=model or DEFAULT_OLLAMA_MODEL,
                    timeout=effective_timeout
                )
            else:
                # Let the base class assign the default base URL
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
            suffix in self.config.base_url for suffix in self.OPENAI_COMPATIBLE_SUFFIXES
        )
        
        # Check if this is a cloud endpoint
        is_cloud = any(endpoint in self.config.base_url for endpoint in self.CLOUD_ENDPOINTS)
        
        # Ensure timeout is an integer - CRITICAL FIX
        timeout_value = self.config.timeout
        if isinstance(timeout_value, str):
            timeout_value = int(timeout_value)
        elif not isinstance(timeout_value, int):
            timeout_value = int(timeout_value)
        self.config.timeout = timeout_value
        
        # For cloud endpoints, use a longer timeout
        if is_cloud or self._is_openai_compatible:
            self.config.timeout = max(self.config.timeout, 600)
        
        self._initialized = self.health_check()
        return self._initialized
    
    def _is_openai_endpoint(self) -> bool:
        """Check if the configured base URL is an OpenAI-compatible endpoint."""
        return getattr(self, '_is_openai_compatible', False) or any(
            suffix in self.config.base_url for suffix in self.OPENAI_COMPATIBLE_SUFFIXES
        )
    
    def _encode_image(self, image_data: bytes) -> str:
        """
        Encode image bytes to base64 string.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Base64 encoded string
        """
        return base64.b64encode(image_data).decode('utf-8')
    
    def _get_ocr_prompt(self, page_number: int) -> str:
        """
        Get the OCR prompt for a specific page.

        Args:
            page_number: 1-based page number

        Returns:
            OCR prompt string
        """
        page_info = f"Page {page_number}"
        return OCR_USER_PROMPT_TEMPLATE.format(page_info=page_info)

    def process_page(self, image_data: bytes, prompt: str | None = None, system_prompt: str | None = None) -> str:
        """
        Process a single page image and extract text.

        Args:
            image_data: Raw image bytes (PNG, JPEG, etc.)
            prompt: Optional custom prompt for OCR
            system_prompt: Optional system prompt override for OCR behavior

        Returns:
            Extracted text content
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

        # ALWAYS use the detailed OCR prompt template to ensure high quality extraction
        # If a prompt was provided (like "Page X:"), we append it to the detailed instructions
        ocr_prompt = self._get_ocr_prompt(page_number)
        if prompt and prompt != f"Page {page_number}:":
            ocr_prompt += f"\n\nContext: {prompt}"
        
        # Get system prompt - use override, config, or default
        effective_system_prompt = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT

        # Encode image to base64
        img64 = self._encode_image(image_data)

        # Get temperature from config (default 0.1 for deterministic OCR)
        temperature = getattr(self.config, 'temperature', 0.1)
        
        # Get max_tokens from config (default 8192 for longer documents)
        max_tokens = getattr(self.config, 'max_tokens', 8192)

        # Check if this is an OpenAI-compatible endpoint
        if self._is_openai_endpoint():
            # Use OpenAI-compatible API for cloud endpoints
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            }

            # Build messages with system prompt if provided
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

            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature
            }

            url = f"{self.config.base_url}/chat/completions"

            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.config.timeout
            )

            if response.status_code != 200:
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

            response_data = response.json()
            return response_data["choices"][0]["message"]["content"]

        else:
            # Use native Ollama API for local endpoints
            headers = {
                "Content-Type": "application/json"
            }

            # Build messages with system prompt if provided
            messages = []
            if effective_system_prompt:
                messages.append({"role": "system", "content": effective_system_prompt})
            
            messages.append({
                "role": "user",
                "content": ocr_prompt,
                "images": [img64]
            })

            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }

            url = f"{self.config.base_url}/api/chat"

            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.config.timeout
            )

            if response.status_code != 200:
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

            response_data = response.json()
            return response_data["message"]["content"]

    def get_available_models(self) -> List[str]:
        """
        Get list of available models from Ollama.

        Returns:
            List of model identifiers
        """
        try:
            # Check if this is an OpenAI-compatible endpoint
            if self._is_openai_endpoint():
                # For OpenAI-compatible endpoints, we can't list models
                # Return a default list or empty list
                return [self.model] if self.model else []
            else:
                # Use native Ollama API to list models
                url = f"{self.config.base_url}/api/tags"

                headers = {
                    "Content-Type": "application/json"
                }

                response = requests.get(
                    url,
                    headers=headers,
                    timeout=self.config.timeout
                )

                if response.status_code != 200:
                    print(f"Error fetching models from Ollama: {response.status_code} - {response.text}")
                    return []

                response_data = response.json()
                models = [model['name'] for model in response_data.get('models', [])]
                return models
        except Exception as e:
            print(f"Error fetching models from Ollama: {e}")
            return []

    def is_vision_model(self, model_id: str) -> bool:
        """
        Check if a model supports vision/image input.

        Args:
            model_id: Model identifier to check

        Returns:
            True if model supports vision, False otherwise
        """
        model_id_lower = model_id.lower()

        # Check for vision keywords in model ID
        if any(keyword in model_id_lower for keyword in self.VISION_KEYWORDS):
            return True

        return False

    def health_check(self) -> bool:
        """
        Check if the Ollama service is accessible.

        Returns:
            True if provider is healthy, False otherwise
        """
        try:
            # Check if this is an OpenAI-compatible endpoint
            if self._is_openai_endpoint():
                # For OpenAI-compatible endpoints, try to list models or ping
                headers = {
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json"
                }

                # Try to list models as a health check
                response = requests.get(
                    f"{self.config.base_url}/models",
                    headers=headers,
                    timeout=min(self.config.timeout, 30)  # Shorter timeout for health check
                )

                return response.status_code in [200, 401]  # 401 means API is reachable but key invalid
            else:
                # For native Ollama API, ping the /api/tags endpoint
                response = requests.get(
                    f"{self.config.base_url}/api/tags",
                    timeout=min(self.config.timeout, 30)  # Shorter timeout for health check
                )

                # If successful, also check if the configured model is available
                if response.status_code == 200:
                    try:
                        response_data = response.json()
                        available_models = [model['name'] for model in response_data.get('models', [])]

                        # Check if the configured model is in the available models
                        if self.model and self.model not in available_models:
                            # Model not available locally, but service is running
                            print(f"Warning: Model '{self.model}' not found in local Ollama. Available models: {available_models[:5]}...")
                            # Still return True as the service is accessible, but warn about model mismatch
                            return True
                    except Exception:
                        # If parsing fails, just return based on status code
                        pass

                return response.status_code in [200, 401]  # 401 means API is reachable but key invalid
        except Exception as e:
            print(f"Ollama health check failed: {e}")
            return False

    def warmup(self) -> bool:
        """
        Warm up the provider by sending a test request.
        This ensures the connection is established and working.

        Returns:
            True if warmup successful, False otherwise
        """
        try:
            # Send a simple test request to check if the provider is responsive
            if self._is_openai_endpoint():
                # For OpenAI-compatible endpoints
                headers = {
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json"
                }

                payload = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Hello, are you there?"
                        }
                    ],
                    "max_tokens": 10
                }

                url = f"{self.config.base_url}/chat/completions"

                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=min(self.config.timeout, 30)  # Use shorter timeout for warmup
                )

                return response.status_code == 200
            else:
                # For native Ollama API
                headers = {
                    "Content-Type": "application/json"
                }

                payload = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Hello, are you there?"
                        }
                    ],
                    "stream": False
                }

                url = f"{self.config.base_url}/api/chat"

                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=min(self.config.timeout, 30)  # Use shorter timeout for warmup
                )

                return response.status_code == 200
        except Exception as e:
            print(f"Ollama warmup failed: {e}")
            return False

    def get_best_vision_model(self, fallback: Optional[str] = None) -> str:
        """
        Find the best available vision model.

        Args:
            fallback: Fallback model if none found

        Returns:
            Best vision model ID or fallback
        """
        models = self.get_available_models()

        # Filter for vision models
        vision_models = [m for m in models if self.is_vision_model(m)]

        if vision_models:
            print(f"Found vision models: {vision_models[:5]}")  # Limit output
            return vision_models[0]

        print("No auto-detected vision models found. Using fallback.")
        return fallback or self.model

