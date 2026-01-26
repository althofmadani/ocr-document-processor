"""
Google Gemini Provider Implementation

This provider implements the OCRProvider interface for Google's Gemini API,
supporting Gemini 1.5 Pro with vision capabilities.
"""

import base64
import json
from typing import List, Optional

import httpx

from .base import OCRProvider, ProviderConfig


# Default vision model for Gemini
DEFAULT_GEMINI_MODEL = "gemini-1.5-pro"


class GeminiProvider(OCRProvider):
    """
    Provider implementation for Google Gemini API.
    
    Google provides cloud-based LLM inference with Gemini 1.5 Pro
    and other vision-capable models for OCR tasks.
    """
    
    # Vision model keywords for detection - Updated with latest models
    VISION_KEYWORDS = [
        # Google Gemini models
        'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash', 'gemini-2.0-flash', 'gemini-2.5-pro', 'gemini-2.5-flash',
        
        # Legacy models
        'gemini-1.0-pro-vision', 'gemini-ultra',
        
        # Common vision model keywords
        'vision'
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
        Initialize Gemini provider.
        
        Args:
            base_url: Gemini API URL (default: https://generativelanguage.googleapis.com/v1beta)
            api_key: Google API key (required)
            model: Vision model ID (default: gemini-1.5-pro)
            timeout: Request timeout in seconds (default: 300)
            config: ProviderConfig object (alternative to individual args)
        """
        if config:
            # Validate API key if provided in config
            if config.api_key or api_key:
                super().__init__(config)
            else:
                raise ValueError("Google API key is required")
        else:
            if not api_key:
                raise ValueError("Google API key is required")
            
            # Use the base class automatic base URL assignment if base_url is not provided
            if base_url:
                config_obj = ProviderConfig(
                    base_url=base_url,
                    api_key=api_key,
                    model=model or DEFAULT_GEMINI_MODEL,
                    timeout=timeout or 300
                )
            else:
                # Let the base class assign the default base URL
                config_obj = ProviderConfig(
                    api_key=api_key,
                    model=model or DEFAULT_GEMINI_MODEL,
                    timeout=timeout or 300
                )
            
            super().__init__(config_obj)
    
    @property
    def model(self) -> str:
        """Get the configured model ID."""
        return self.config.model or DEFAULT_GEMINI_MODEL
    
    def initialize(self) -> bool:
        """
        Initialize the Gemini client.
        
        Returns:
            True if initialization successful
        """
        return self.health_check()
    
    def _encode_image(self, image_data: bytes) -> str:
        """
        Encode image bytes to base64.
        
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
        return (
            "Extract text from this image exactly as it appears. "
            "Do not summarize. Do not analyze. Just return the raw text.\n"
            f"Page {page_number}:"
        )

    def process_page(self, image_data: bytes, prompt: str = None) -> str:
        """
        Process a single page image and extract text.

        Args:
            image_data: Raw image bytes (PNG, JPEG, etc.)
            prompt: Optional custom prompt for OCR

        Returns:
            Extracted text content
        """
        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number = int(prompt.split("Page ")[1].split(":")[0])
            except (ValueError, IndexError):
                pass

        ocr_prompt = prompt or self._get_ocr_prompt(page_number)

        # Encode image to base64
        img64 = self._encode_image(image_data)

        # Prepare the request to Gemini API
        # Format for Gemini API (using Google's Generative Language API)
        url = f"{self.config.base_url}/models/{self.model}:generateContent?key={self.config.api_key}"

        headers = {
            "Content-Type": "application/json"
        }

        payload = {
            "contents": [{
                "parts": [
                    {"text": ocr_prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",  # Using jpeg as Gemini prefers
                            "data": img64
                        }
                    }
                ]
            }],
            "generationConfig": {
                "maxOutputTokens": 8192,
                "temperature": 0.1
            }
        }

        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.config.timeout
        )

        if response.status_code != 200:
            raise Exception(f"Gemini API error: {response.status_code} - {response.text}")

        response_data = response.json()

        # Extract text from response
        try:
            text = response_data["candidates"][0]["content"]["parts"][0]["text"]
            return text
        except KeyError:
            # Handle cases where response format differs
            if "errors" in response_data:
                raise Exception(f"Gemini API error: {response_data['errors']}")
            else:
                raise Exception(f"Unexpected response format: {response_data}")

    def get_available_models(self) -> List[str]:
        """
        Get list of available models from Gemini.

        Returns:
            List of model identifiers
        """
        try:
            url = f"{self.config.base_url}/models?key={self.config.api_key}"

            headers = {
                "Content-Type": "application/json"
            }

            response = httpx.get(
                url,
                headers=headers,
                timeout=min(self.config.timeout, 30)  # Shorter timeout for this call
            )

            if response.status_code != 200:
                print(f"Error fetching models from Gemini: {response.status_code} - {response.text}")
                return []

            response_data = response.json()
            models = [model['name'].split('/')[-1] for model in response_data.get('models', [])]  # Extract just model name
            return models
        except Exception as e:
            print(f"Error fetching models from Gemini: {e}")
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
        Check if the Gemini service is accessible.

        Returns:
            True if provider is healthy, False otherwise
        """
        try:
            # Try to list models as a health check
            url = f"{self.config.base_url}/models?key={self.config.api_key}"

            headers = {
                "Content-Type": "application/json"
            }

            response = httpx.get(
                url,
                headers=headers,
                timeout=min(self.config.timeout, 30)  # Shorter timeout for health check
            )

            # 200 means OK, 400/401/403 means API key issue but service reachable
            return response.status_code in [200, 400, 401, 403]
        except Exception as e:
            print(f"Gemini health check failed: {e}")
            return False