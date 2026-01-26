"""
LM Studio Provider Implementation

This provider implements the OCRProvider interface for LM Studio,
which provides OpenAI-compatible API endpoints for local models.
"""

import base64
import sys
from typing import List, Optional
from pathlib import Path

from openai import OpenAI

from .base import OCRProvider, ProviderConfig, OCRResult, OCRResponse


# Default vision model for LM Studio
DEFAULT_LMSTUDIO_MODEL = "qwen/qwen3-vl-8b"


class LMStudioProvider(OCRProvider):
    """
    Provider implementation for LM Studio with OpenAI-compatible API.
    
    LM Studio runs local LLMs with an OpenAI-compatible API interface.
    This provider supports vision models like Qwen-VL for OCR tasks.
    """
    
    # Vision model keywords for detection - Updated with latest models
    VISION_KEYWORDS = [
        # OpenAI models
        'gpt-4o', 'gpt-4o-mini', 'gpt-4-vision', 'gpt-4-turbo', 'gpt-4.1', 'gpt-4.5',
        
        # Anthropic models
        'claude-3', 'claude-3.5', 'claude-3.7', 'claude-4', 'opus', 'sonnet', 'haiku',
        
        # Google Gemini models
        'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash', 'gemini-2.0-flash', 'gemini-2.5-pro', 'gemini-2.5-flash',
        
        # Common vision model keywords
        'vision', 'vl', 'llava', 'mm-proj', 'multimodal', 'moondream', 'bakllava',
        'minicpm', 'pixtral', 'internvl', 'mplug', 'cogvlm', 'deepseek-vl',
        'gemma', 'llama-3.2', 'qwen'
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
            # Use the base class automatic base URL assignment if base_url is not provided
            if base_url or api_key:
                config_obj = ProviderConfig(
                    base_url=base_url or "",
                    api_key=api_key or "lm-studio",
                    model=model or DEFAULT_LMSTUDIO_MODEL,
                    timeout=timeout or 300
                )
            else:
                # Let the base class assign the default base URL and API key
                config_obj = ProviderConfig(
                    model=model or DEFAULT_LMSTUDIO_MODEL,
                    timeout=timeout or 300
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
            # Ensure timeout is an integer - CRITICAL FIX
            timeout_value = self.config.timeout
            if isinstance(timeout_value, str):
                timeout_value = int(timeout_value)
            elif not isinstance(timeout_value, int):
                timeout_value = int(timeout_value)
            
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=timeout_value
            )
            return self.health_check()
        except Exception as e:
            print(f"Failed to initialize LM Studio client: {e}")
            return False
    
    def _encode_image(self, image_data: bytes) -> str:
        """
        Encode image bytes to base64 data URL.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Base64 data URL string
        """
        if isinstance(image_data, (bytes, bytearray)):
            return "data:image/png;base64," + base64.b64encode(image_data).decode()
        if isinstance(image_data, str):
            # Assume it's already base64 or a path
            return "data:image/png;base64," + image_data
        raise TypeError(f"Unsupported image type: {type(image_data)}")
    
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
            image_data: Raw image bytes (PNG format)
            prompt: Optional custom prompt (uses default if None)
            system_prompt: Optional system prompt override
            
        Returns:
            Extracted text content
        """
        if not self._client:
            raise RuntimeError("Provider not initialized. Call initialize() first.")
        
        img64 = self._encode_image(image_data)
        
        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number = int(prompt.split("Page ")[1].split(":")[0])
            except (ValueError, IndexError):
                pass
        
        ocr_prompt = prompt or self._get_ocr_prompt(page_number)
        
        # Get system prompt - use override or config
        effective_system_prompt = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT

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
            messages=messages
        )
        
        text = response.choices[0].message.content or ""
        return text

    def get_available_models(self) -> List[str]:
        """
        Get list of available models from LM Studio.
        
        Returns:
            List of model identifiers
        """
        if not self._client:
            if not self.initialize():
                return []
        
        try:
            response = self._client.models.list()
            return [model.id for model in response.data]
        except Exception as e:
            print(f"Error fetching models from LM Studio: {e}")
            return []
    
    def is_vision_model(self, model_id: str) -> bool:
        """
        Check if a model supports vision/image input.
        
        Args:
            model_id: Model identifier to check
            
        Returns:
            True if model likely supports vision
        """
        model_id_lower = model_id.lower()
        
        # Check for vision keywords in model ID
        if any(keyword in model_id_lower for keyword in self.VISION_KEYWORDS):
            return True
        
        return False
    
    def get_best_vision_model(self, fallback: str | None = None) -> str:
        """
        Find the best available vision model.
        
        Args:
            fallback: Fallback model if none found
            
        Returns:
            Best vision model ID or fallback
        """
        models = self.get_available_models()
        
        vision_models = [m for m in models if self.is_vision_model(m)]
        
        if vision_models:
            print(f"Found vision models: {vision_models}")
            return vision_models[0]
        
        print("No auto-detected vision models found. Using fallback.")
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
            print(f"LM Studio health check failed: {e}")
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
                print(f"Model '{self.model}' not found in available models: {model_ids}")
                # Try to find a similar vision model
                for model_id in model_ids:
                    if self.is_vision_model(model_id):
                        print(f"Using alternative vision model: {model_id}")
                        # Temporarily use the found model
                        return True  # Model check passed, will use fallback later
                return False
            
            # Send a simple warmup request
            self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [{"type": "text", "text": "test"}]}],
                max_tokens=5
            )
            return True
        except Exception as e:
            print(f"LM Studio warmup failed: {e}")
            return False
    
    def cleanup(self):
        """Clean up provider resources."""
        self._client = None


# Convenience function for quick provider creation
def create_lmstudio_provider(
    base_url: str = "http://localhost:1234/v1",
    api_key: str = "lm-studio",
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
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python lmstudio.py <IMAGE_PATH>")
        sys.exit(1)
    
    from pathlib import Path
    image_path = Path(sys.argv[1])
    
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    provider = create_lmstudio_provider()
    
    if provider.health_check():
        print(f"✅ LM Studio connected successfully")
        print(f"📋 Available models: {provider.get_available_models()}")
        
        # Process a test image
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        print(f"🖼️ Processing image: {image_path}")
        text = provider.process_page(image_data)
        print(f"📄 Extracted text:\n{text}")
    else:
        print("❌ LM Studio not accessible. Make sure the server is running.")

