"""
Cerebras Provider Implementation

This provider implements the OCRProvider interface for Cerebras's API,
supporting fast inference with vision-capable models.
"""

import base64
from typing import List, Optional

from openai import OpenAI as CerebrasClient

from .base import OCRProvider, ProviderConfig


# Default vision model for Cerebras
DEFAULT_CEREBRAS_MODEL = "llama3.2-11b-vision-preview"


class CerebrasProvider(OCRProvider):
    """
    Provider implementation for Cerebras API.
    
    Cerebras provides cloud-based fast LLM inference.
    """
    
    # Vision model keywords for detection
    VISION_KEYWORDS = [
        'vision', 'vl', 'llama-4', 'multimodal', 'llama3.2'
    ]
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        config: Optional[ProviderConfig] = None
    ):
        """
        Initialize Cerebras provider.
        
        Args:
            base_url: Cerebras API URL (default: https://api.cerebras.ai/v1)
            api_key: Cerebras API key (required)
            model: Model ID (default: llama-3.3-70b)
            timeout: Request timeout in seconds (default: 300)
            config: ProviderConfig object
        """
        if config:
            super().__init__(config)
        else:
            # Use the base class automatic base URL assignment if base_url is not provided
            if base_url:
                config_obj = ProviderConfig(
                    base_url=base_url,
                    api_key=api_key or "",
                    model=model or DEFAULT_CEREBRAS_MODEL,
                    timeout=timeout or 300
                )
            else:
                # Let the base class assign the default base URL
                config_obj = ProviderConfig(
                    api_key=api_key or "",
                    model=model or DEFAULT_CEREBRAS_MODEL,
                    timeout=timeout or 300
                )
            
            super().__init__(config_obj)
    
    @property
    def model(self) -> str:
        """Get the configured model ID."""
        return self.config.model or DEFAULT_CEREBRAS_MODEL
    
    def initialize(self) -> bool:
        """Initialize the Cerebras client."""
        # We allow initialization without a key, but health check will fail
        # This allows get_available_models to provide fallbacks
        if not self.config.api_key:
            return False

        try:
            self._client = CerebrasClient(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout
            )
            return self.health_check()
        except Exception as e:
            print(f"Failed to initialize Cerebras client: {e}")
            return False
    
    def _encode_image(self, image_data: bytes) -> str:
        """Encode image bytes to base64 data URL."""
        return "data:image/png;base64," + base64.b64encode(image_data).decode()
    
    def _get_ocr_prompt(self, page_number: int) -> str:
        """
        Get the OCR prompt for a specific page.

        Args:
            page_number: 1-based page number

        Returns:
            OCR prompt string
        """
        return (
            "Extract text from this image exactly as it appears. "
            "Do not summarize. Do not analyze. Just return the raw text.\n"
            f"Page {page_number}:"
        )

    def process_page(self, image_data: bytes, prompt: str | None = None, system_prompt: str | None = None) -> str:
        """
        Process a single page image and extract text.

        Args:
            image_data: Raw image bytes (PNG, JPEG, etc.)
            prompt: Optional custom prompt for OCR
            system_prompt: Optional system prompt override

        Returns:
            Extracted text content
        """
        if not self._client:
            if not self.initialize():
                raise RuntimeError("Cerebras provider not initialized properly. Check your API key.")

        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number = int(prompt.split("Page ")[1].split(":")[0])
            except (ValueError, IndexError):
                pass

        ocr_prompt = prompt or self._get_ocr_prompt(page_number)
        
        # System instructions
        effective_system_prompt = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT

        img64 = self._encode_image(image_data)

        messages = []
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})
            
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": ocr_prompt},
                {"type": "image_url", "image_url": {"url": img64}},
            ],
        })

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=4096
        )

        text = response.choices[0].message.content or ""
        return text

    def _get_fallback_models(self) -> List[str]:
        """Get a list of known Cerebras models as fallback."""
        return [
            "llama3.2-11b-vision-preview",
            "llama3.2-90b-vision-preview",
            "llama3.3-70b",
            "llama3.1-8b",
            "llama3.1-70b",
            "llama3.1-405b",
        ]

    def get_available_models(self) -> List[str]:
        """
        Get list of available models from Cerebras.

        Returns:
            List of model identifiers
        """
        if not self.config.api_key:
            return self._get_fallback_models()

        if not self._client:
            if not self.initialize():
                return self._get_fallback_models()

        try:
            response = self._client.models.list()
            return [model.id for model in response.data]
        except Exception as e:
            print(f"Error fetching models from Cerebras: {e}")
            return self._get_fallback_models()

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
        Check if Cerebras is accessible.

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
            print(f"Cerebras health check failed: {e}")
            return False