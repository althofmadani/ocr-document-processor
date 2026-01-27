"""
Cerebras Provider Implementation

This provider implements the OCRProvider interface for Cerebras's API,
supporting fast inference with vision-capable models.
"""

from typing import List, Optional

from openai import OpenAI as CerebrasClient

from .base import OCRProvider, ProviderConfig
from .constants import (
    VISION_KEYWORDS,
    DEFAULT_BASE_URLS,
    FALLBACK_MODELS,
    normalize_timeout,
    is_vision_model as check_vision_model,
)
from model_utils import ModelInfo, encode_image


# Default vision model for Cerebras
DEFAULT_CEREBRAS_MODEL = "llama3.2-11b-vision-preview"


class CerebrasProvider(OCRProvider):
    """
    Provider implementation for Cerebras API.
    
    Cerebras provides cloud-based fast LLM inference.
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
            final_timeout = normalize_timeout(timeout)
            
            if base_url:
                config_obj = ProviderConfig(
                    base_url=base_url,
                    api_key=api_key or "",
                    model=model or DEFAULT_CEREBRAS_MODEL,
                    timeout=final_timeout
                )
            else:
                # Let the base class assign the default base URL
                config_obj = ProviderConfig(
                    api_key=api_key or "",
                    model=model or DEFAULT_CEREBRAS_MODEL,
                    timeout=final_timeout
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
            logger = get_logger(__name__)
            logger.error(f"Failed to initialize Cerebras client: {e}")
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
            "Extract text from this image exactly as it appears. "
            "Do not summarize. Do not analyze. Just return the raw text.\n"
            f"Page {page_number}:"
        )

    def process_page(self, image_data: bytes, prompt: Optional[str] = None, system_prompt: Optional[str] = None) -> str:
        """
        Process a single page image and extract text with retry logic.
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
        effective_system_prompt = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT
        img64 = encode_image(image_data)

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

        def _do_completion():
            return self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=4096
            )

        try:
            response = self._with_retry(_do_completion)
            text = response.choices[0].message.content or ""
            return text
        except Exception as e:
            raise RuntimeError(f"Cerebras OCR processing failed after retries: {e}")

    def get_available_models(self, test_vision_capabilities: bool = True) -> List[ModelInfo]:
        """
        Get list of available models from Cerebras with vision capability detection.

        Args:
            test_vision_capabilities: If True, test actual vision capabilities

        Returns:
            List of ModelInfo objects
        """
        if not self.config.api_key:
            model_names = FALLBACK_MODELS.get('cerebras', [])
        else:
            if not self._client:
                if not self.initialize():
                    model_names = FALLBACK_MODELS.get('cerebras', [])
                else:
                    try:
                        response = self._client.models.list()
                        model_names = [model.id for model in response.data]
                    except Exception as e:
                        logger = get_logger(__name__)
                        logger.error(f"Error fetching models from Cerebras: {e}")
                        model_names = FALLBACK_MODELS.get('cerebras', [])

        # Convert to ModelInfo objects with vision detection
        model_infos = []
        for model_name in model_names:
            # Use shared vision detection from constants
            is_vision = check_vision_model(model_name)

            model_info = ModelInfo(
                id=model_name,
                is_vision=is_vision
            )
            model_infos.append(model_info)

        return model_infos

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
            # Prefer known good vision models
            preferred_order = ['llama3.2-11b-vision', 'qwen-vl', 'llava']
            for pref in preferred_order:
                for vm in vision_models:
                    if pref in vm.lower():
                        return vm
            return vision_models[0]

        logger = get_logger(__name__)
        logger.info("No auto-detected vision models found. Using fallback.")
        return fallback or self.model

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
            logger = get_logger(__name__)
            logger.error(f"Cerebras health check failed: {e}")
            return False

