"""
Google Gemini Provider Implementation

This provider implements the OCRProvider interface for Google's Gemini API,
using the official Google Gen AI Python SDK (google-genai).
Supports Gemini 1.5 Pro with vision capabilities for OCR tasks.
"""

import os
from typing import List, Optional

from .base import OCRProvider, ProviderConfig
from .constants import (
    DEFAULT_BASE_URLS,
    FALLBACK_MODELS,
    normalize_timeout,
    is_vision_model as check_vision_model,
)
from model_utils import ModelInfo
from logging_config import get_logger


# Default vision model for Gemini
DEFAULT_GEMINI_MODEL = "gemini-3-flash"


class GeminiProvider(OCRProvider):
    """
    Provider implementation for Google Gemini API.
    
    Google provides cloud-based LLM inference with Gemini 1.5 Pro
    and other vision-capable models for OCR tasks.
    
    Uses the official google-genai SDK for API access.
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
        Initialize Gemini provider.
        
        Args:
            base_url: Not used - SDK handles endpoint automatically
            api_key: Google API key (required, or set GEMINI_API_KEY env var)
            model: Vision model ID (default: gemini-1.5-pro)
            timeout: Request timeout in seconds (default: 300)
            config: ProviderConfig object (alternative to individual args)
        """
        # Determine API key priority: config > explicit param > environment variable
        final_api_key = None
        
        if config and config.api_key:
            final_api_key = config.api_key
        elif api_key:
            final_api_key = api_key
        else:
            # Check environment variables
            final_api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY', '')
        
        # Determine model
        final_model = None
        if config and config.model:
            final_model = config.model
        elif model:
            final_model = model
        else:
            final_model = DEFAULT_GEMINI_MODEL
        
        # Determine timeout
        final_timeout = normalize_timeout(timeout)
        
        # Create config with only relevant fields (SDK handles base_url internally)
        config_obj = ProviderConfig(
            base_url='',  # SDK handles this
            api_key=final_api_key,
            model=final_model,
            timeout=final_timeout
        )
        
        super().__init__(config_obj)
        
        # Initialize SDK client as None (created on first use or initialize())
        self._client = None
        self._client_initialized = False
    
    @property
    def model(self) -> str:
        """Get the configured model ID."""
        return self.config.model or DEFAULT_GEMINI_MODEL
    
    def _get_client(self):
        """
        Get or create the Google Generative AI client.
        Supports both deprecated google-generativeai and new google-genai packages.

        Returns:
            Configured genai client instance
        """
        if self._client is None:
            # Validate API key first - this is the most common failure point
            api_key = self.config.api_key or ''
            if not api_key or api_key.strip() == '':
                raise ValueError(
                    "Gemini API key is not configured. Please set it using one of the following methods:\n\n"
                    "1. Environment variable (recommended):\n"
                    "   - Set GEMINI_API_KEY=your_api_key\n"
                    "   - Or set GOOGLE_API_KEY=your_api_key\n\n"
                    "2. In .config.json file:\n"
                    "   - Set 'gemini_api_key': 'your_api_key'\n\n"
                    "3. Get your API key from: https://aistudio.google.com/app/apikey\n\n"
                    "Note: The API key must be a valid Google AI Studio API key, not a placeholder."
                )
            
            # Check for placeholder values
            if api_key.strip() in ['lm-studio', 'placeholder', 'your-api-key-here']:
                raise ValueError(
                    f"Invalid Gemini API key detected: '{api_key.strip()}'\n\n"
                    "Please set a valid API key:\n"
                    "1. Get your API key from: https://aistudio.google.com/app/apikey\n"
                    "2. Set it via environment variable: GEMINI_API_KEY=your_actual_key\n"
                    "3. Or update the 'gemini_api_key' value in .config.json"
                )

            try:
                # Try the new google-genai package first (recommended)
                try:
                    import google.genai as genai
                    self._use_new_sdk = True
                except ImportError:
                    # Fall back to deprecated google-generativeai
                    import google.generativeai as genai
                    self._use_new_sdk = False

                # Configure the API key
                genai.configure(api_key=api_key)

                # For Gemini, we don't create a client object but configure the module
                # The models are accessed directly through genai.GenerativeModel
                self._client = genai
                self._client_initialized = True
            except ImportError:
                raise ImportError(
                    "The 'google-generativeai' package is required for Gemini provider. "
                    "Install it with: pip install google-generativeai"
                )
            except Exception as e:
                # Check if this is an authentication error and provide a helpful message
                error_str = str(e).lower()
                if 'api_key' in error_str or 'authentication' in error_str or 'credential' in error_str:
                    raise ValueError(
                        f"Gemini API authentication failed: {e}\n\n"
                        "Please ensure your API key is valid and has access to the Gemini API.\n"
                        "Get a new key from: https://aistudio.google.com/app/apikey"
                    ) from e
                raise RuntimeError(f"Failed to initialize Gemini client: {e}")

        return self._client
    
    def initialize(self) -> bool:
        """
        Initialize the Gemini client.

        Returns:
            True if initialization successful
        """
        try:
            # Try to get the client - this will validate the connection
            client = self._get_client()

            # Verify the client can list models (quick connectivity check)
            try:
                model_list = client.list_models()
                for _ in model_list:
                    break  # Just need to start iteration to test connectivity
                logger = get_logger(__name__)
                logger.info("[Gemini] Client initialized and verified connectivity")
            except Exception as list_error:
                logger = get_logger(__name__)
                logger.info(f"[Gemini] Client initialized (API verify: {list_error})")

            return True
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"[Gemini] Initialization failed: {e}")
            return False
    
    def process_page(self, image_data: bytes, prompt: Optional[str] = None, system_prompt: Optional[str] = None) -> str:
        """
        Process a single page image and extract text with retry logic.
        """
        from PIL import Image
        from io import BytesIO

        # Determine page number from prompt if available
        page_number = 1
        if prompt and "Page " in prompt:
            try:
                page_number = int(prompt.split("Page ")[1].split(":")[0])
            except (ValueError, IndexError):
                pass

        ocr_prompt = prompt or self._get_ocr_prompt(page_number)
        client = self._get_client()

        # Create the generative model instance
        model = client.GenerativeModel(self.model)

        img = Image.open(BytesIO(image_data))

        def _do_generate():
            # For Gemini, we need to use the model.generate_content method
            if system_prompt or self.config.system_prompt:
                # Use system instruction if provided
                system_instr = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT
                model_with_sys_instr = client.GenerativeModel(
                    self.model,
                    system_instruction=system_instr
                )
                response = model_with_sys_instr.generate_content([ocr_prompt, img])
            else:
                response = model.generate_content([ocr_prompt, img])

            return response

        try:
            # Use the retry helper from base class
            response = self._with_retry(_do_generate)

            # Extract text from response
            if hasattr(response, 'text') and response.text:
                return response.text
            elif hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'text') and candidate.text:
                    return candidate.text
                content = candidate.content if hasattr(candidate, 'content') else candidate
                if hasattr(content, 'parts') and content.parts:
                    if len(content.parts) > 0 and hasattr(content.parts[0], 'text'):
                        return content.parts[0].text

            return str(response)

        except Exception as e:
            # Handle specific error cases (authentication, etc. should not be retried)
            error_str = str(e).lower()
            if 'api_key' in error_str or 'authentication' in error_str:
                raise ValueError(f"Gemini API authentication failed: {e}")

            raise RuntimeError(f"Gemini OCR processing failed after retries: {e}")
    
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
    
    def get_available_models(self, test_vision_capabilities: bool = True) -> List[ModelInfo]:
        """
        Get list of available models from Gemini with vision capability detection.

        Args:
            test_vision_capabilities: If True, test actual vision capabilities

        Returns:
            List of ModelInfo objects
        """
        # Check if we have a valid API key
        api_key = self.config.api_key or ''
        has_api_key = (
            bool(api_key) and
            api_key.strip() != '' and
            api_key.strip() != 'lm-studio'  # Not a real Gemini key
        )

        if not has_api_key:
            # No valid API key - return known vision models as fallback (no network call)
            logger = get_logger(__name__)
            logger.warning("[Gemini] No valid API key configured - using fallback model list")
            model_names = FALLBACK_MODELS.get('gemini', [])
        else:
            try:
                client = self._get_client()

                # Use the correct SDK method based on which package is loaded
                if hasattr(client, 'list_models'):
                    model_list = client.list_models()
                else:
                    model_names = FALLBACK_MODELS.get('gemini', [])
                    return [ModelInfo(id=name, is_vision=self.is_vision_model(name)) for name in model_names]

                # Extract model names - filter for models that support generateContent
                model_names = []
                for model in model_list:
                    if hasattr(model, 'supported_generation_methods') and 'generateContent' in model.supported_generation_methods:
                        name = getattr(model, 'name', str(model))
                        if name.startswith('models/'):
                            model_names.append(name.replace('models/', ''))
                        else:
                            model_names.append(name)

                logger = get_logger(__name__)
                logger.info(f"[Gemini] Retrieved {len(model_names)} models from API")

            except Exception as e:
                logger = get_logger(__name__)
                logger.error(f"[Gemini] Error fetching models from Gemini API: {e}")
                model_names = FALLBACK_MODELS.get('gemini', [])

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
    
    def health_check(self) -> bool:
        """
        Check if the Gemini service is accessible.
        
        Note: This checks if the SDK is properly installed and configured.
        Full API access requires a valid API key which will be validated during process_page.

        Returns:
            True if provider is healthy (SDK installed), False if SDK missing
        """
        try:
            # Check if SDK can be imported
            from google import genai
            return True
            
        except ImportError:
            logger = get_logger(__name__)
            logger.error("Google Gen AI SDK not installed")
            return False
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Gemini health check failed: {e}")
            return False
    
    def cleanup(self):
        """Clean up provider resources."""
        self._client = None
        self._client_initialized = False
    
    def warmup(self) -> bool:
        """
        Warm up the provider by initializing the client.
        
        Returns:
            True if warmup successful, False otherwise
        """
        try:
            self._get_client()
            return True
        except Exception as e:
            logger = get_logger(__name__)
            logger.error(f"Gemini warmup failed: {e}")
            return False

