"""
Google Gemini Provider Implementation

This provider implements the OCRProvider interface for Google's Gemini API,
using the official Google Gen AI Python SDK (google-genai).
Supports Gemini 1.5 Pro with vision capabilities for OCR tasks.
"""

import os
from typing import List, Optional

from .base import OCRProvider, ProviderConfig


# Default vision model for Gemini
DEFAULT_GEMINI_MODEL = "gemini-1.5-pro"


class GeminiProvider(OCRProvider):
    """
    Provider implementation for Google Gemini API.
    
    Google provides cloud-based LLM inference with Gemini 1.5 Pro
    and other vision-capable models for OCR tasks.
    
    Uses the official google-genai SDK for API access.
    """
    
    # Vision model keywords for detection
    VISION_KEYWORDS = [
        # Google Gemini models
        'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash', 
        'gemini-2.0-flash', 'gemini-2.5-pro', 'gemini-2.5-flash',
        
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
        final_timeout = 300
        if config and config.timeout:
            final_timeout = config.timeout
        elif timeout:
            final_timeout = timeout
        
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
        Get or create the Google Gen AI client.
        
        Returns:
            Configured genai.Client instance
        """
        if self._client is None:
            try:
                from google import genai
                
                # Create client with API key if available
                if self.config.api_key:
                    self._client = genai.Client(api_key=self.config.api_key)
                else:
                    # Let SDK pick up from environment variable
                    self._client = genai.Client()
                
                self._client_initialized = True
            except ImportError:
                raise ImportError(
                    "The 'google-genai' package is required for Gemini provider. "
                    "Install it with: pip install google-genai"
                )
            except Exception as e:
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
            # Just try to get one page of models
            try:
                model_list = client.models.list()
                # Iterate through to actually trigger the API call
                for _ in model_list:
                    break  # Just need to start iteration to test connectivity
                print("[Gemini] Client initialized and verified connectivity")
            except Exception as list_error:
                # Client works but API call failed - still consider it initialized
                print(f"[Gemini] Client initialized (API verify: {list_error})")
            
            return True
        except Exception as e:
            print(f"[Gemini] Initialization failed: {e}")
            return False
    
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
        
        # Get the client
        client = self._get_client()
        
        # Load image using PIL
        img = Image.open(BytesIO(image_data))
        
        # Prepare content for the API
        # Create content with text and image
        contents = [ocr_prompt, img]
        
        # System instructions if provided
        config = {}
        if system_prompt or self.config.system_prompt:
             config['system_instruction'] = system_prompt or self.config.system_prompt or self.OCR_SYSTEM_PROMPT
        
        try:
            # Use the official SDK's generate_content method
            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config if config else None
            )
            
            # Extract text from response
            if hasattr(response, 'text') and response.text:
                return response.text
            elif hasattr(response, 'candidates') and response.candidates:
                # Fallback for different response format
                candidate = response.candidates[0]
                if hasattr(candidate, 'text') and candidate.text:
                    return candidate.text
                # Try to get from content
                content = candidate.content if hasattr(candidate, 'content') else candidate
                if hasattr(content, 'parts') and content.parts:
                    return content.parts[0].text
            
            # If we get here, try to convert response to string
            return str(response)
            
        except Exception as e:
            # Handle specific error cases
            error_str = str(e).lower()
            
            if 'api_key' in error_str or 'authentication' in error_str:
                raise ValueError(
                    "Gemini API authentication failed. Please check your API key. "
                    "Set it via config, GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
                )
            elif 'model' in error_str and ('not found' in error_str or 'does not exist' in error_str):
                raise ValueError(
                    f"Model '{self.model}' not found or not accessible. "
                    "Please check the model name and your API access."
                )
            elif 'rate' in error_str or 'quota' in error_str:
                raise RuntimeError(
                    "Gemini API rate limit exceeded. Please wait before retrying."
                )
            
            raise RuntimeError(f"Gemini OCR processing failed: {e}")
    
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
    
    def _get_fallback_vision_models(self) -> List[str]:
        """
        Get a fallback list of known Gemini vision models.
        
        Returns:
            List of known vision model identifiers
        """
        return [
            'gemini-2.5-flash-preview-04-17',
            'gemini-2.0-flash-exp',
            'gemini-1.5-pro',
            'gemini-1.5-flash',
        ]
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available models from Gemini.
        
        Returns:
            List of model identifiers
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
            print("[Gemini] No valid API key configured - using fallback model list")
            return self._get_fallback_vision_models()
        
        try:
            client = self._get_client()
            
            # Use the correct SDK method: client.models.list()
            # Per Context7 docs: for model in client.models.list()
            model_list = client.models.list()
            
            # Extract model names
            models_list = []
            for model in model_list:
                # Model objects have a 'name' attribute like 'models/gemini-1.5-pro'
                name = getattr(model, 'name', str(model))
                if name.startswith('models/'):
                    models_list.append(name.replace('models/', ''))
                else:
                    models_list.append(name)
            
            print(f"[Gemini] Retrieved {len(models_list)} models from API")
            return models_list
            
        except Exception as e:
            print(f"[Gemini] Error fetching models from Gemini API: {e}")
            # Return known vision models as fallback for fast UI response
            print("[Gemini] Using fallback model list due to API error")
            return self._get_fallback_vision_models()
    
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
            print("Google Gen AI SDK not installed")
            return False
        except Exception as e:
            print(f"Gemini health check failed: {e}")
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
            print(f"Gemini warmup failed: {e}")
            return False

