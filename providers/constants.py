"""
OCR Providers Constants

This module defines shared constants used across all OCR providers,
including vision model keywords, default models, OCR prompts, and more.
This eliminates code duplication and ensures consistency.
"""

# =============================================================================
# Vision Model Keywords
# =============================================================================
# Updated with latest models from Context7 documentation
VISION_KEYWORDS = [
    # OpenAI models - Latest GPT Image family and vision models
    'gpt-4o', 'gpt-4o-mini', 'gpt-4-vision', 'gpt-4-turbo',
    'gpt-4.1', 'gpt-4.5', 'vision',

    # OpenAI GPT Image family (latest vision/generation models)
    'gpt-image-1.5', 'gpt-image-1', 'gpt-image-1-mini',

    # Anthropic models - Latest Claude vision models
    'claude-3', 'claude-3.5', 'claude-3.7', 'claude-4',
    'claude-sonnet-4', 'claude-opus', 'claude-sonnet', 'claude-haiku',
    'opus', 'sonnet', 'haiku',

    # Google Gemini models - Latest vision models from Context7
    'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash',
    'gemini-2.0-flash', 'gemini-2.0-flash-exp', 'gemini-2.0-flash-preview-image-generation',
    'gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-flash-latest',
    'gemini-2.5-pro-preview-tts', 'gemini-pro',  # gemini-pro now supports vision

    # Mistral models - Vision capable models
    'mistral-large', 'mistral-large-2', 'pixtral', 'pixtral-12b',
    'ministral', 'ministral-3',

    # Other vision models
    'llava', 'llava-next', 'llava-v1.6', 'bakllava', 'llava-phi', 'llava-llama3',
    'moondream', 'moondream2', 'moondream1',
    'minicpm', 'minicpm-v', 'minicpm-v2', 'minicpm-v2_5', 'minicpm-v2_6',
    'internvl', 'internvl-chat', 'internvl2', 'internvl2.5',
    'mplug', 'mplug-owl', 'mplug-owl3',
    'cogvlm', 'cogvlm2', 'cogagent',
    'deepseek-vl', 'deepseek-vl2',
    'sharegpt4v', 'spika', 'nanollava',
    'fuyu', 'kosmos', 'chameleon', 'flamingo', 'blip', 'clip', 'siglip',
    'glm-4v', 'glm-edge',  # GLM vision models
    'idefics', 'idefics2', 'idefics3',
    'paligemma', 'gemma2', 'gemma-2',
    'qwen', 'qwen-vl', 'qwen2-vl', 'qwen2.5-vl', 'qwen3-vl',
    'llama', 'llama-vision', 'llama3.2', 'llama3.2-vision', 'llama3.3-vision',
    'llama3.2-11b-vision', 'llama3.2-90b-vision',

    # Common vision model keywords
    'vision', 'vl', 'mm-proj', 'multimodal', 'image', 'visual',
    'pixtral', 'internvl', 'mplug', 'cogvlm', 'deepseek-vl', 'gemma',
    'llama-3.2', 'qwen', 'llama-4', 'fuyu', 'kosmos',
    'chameleon', 'flamingo', 'blip', 'clip', 'siglip',
]


# =============================================================================
# Default Models
# =============================================================================

DEFAULT_MODELS = {
    'lmstudio': 'qwen/qwen3-vl-8b',
    'ollama': 'qwen2.5-vl:7b-instruct-1of1',
    'gemini': 'gemini-1.5-pro',
    'cerebras': 'llama3.2-11b-vision-preview',
}


# =============================================================================
# Default Base URLs
# =============================================================================

DEFAULT_BASE_URLS = {
    'lmstudio': 'http://localhost:1234/v1',
    'ollama': 'http://localhost:11434',
    'cerebras': 'https://api.cerebras.ai/v1',
}


# =============================================================================
# Default API Keys
# =============================================================================

DEFAULT_API_KEYS = {
    'lmstudio': 'lm-studio',
}


# =============================================================================
# OCR System Prompts
# =============================================================================

OCR_SYSTEM_PROMPT = (
    "You are an expert Optical Character Recognition (OCR) system. "
    "Your task is to accurately extract ALL text content from the provided image. "
    "Follow these rules strictly:\n"
    "- Return ONLY the extracted text with no additional commentary\n"
    "- Preserve exact formatting, spacing, line breaks, and paragraph structure\n"
    "- Include all symbols, numbers, letters, and punctuation marks exactly as they appear\n"
    "- Do not summarize, analyze, interpret, or add explanations\n"
    "- Do not omit any text, even if it appears to be a footnote, caption, or small text\n"
    "- Maintain the logical reading order of the document\n"
    "- If text is unclear, make your best interpretation and note uncertainty in square brackets\n"
    "- Do not add your own headings, titles, or structural elements\n"
    "- For tables, preserve the tabular structure using appropriate spacing or markdown\n"
    "- For mathematical formulas, preserve the notation as closely as possible"
)


OCR_USER_PROMPT_TEMPLATE = (
    "Perform precise optical character recognition on this document image. "
    "Extract ALL text content with exact formatting, spacing, and structure preservation. "
    "Include all symbols, numbers, and punctuation as they appear. "
    "Do not summarize, analyze, or add commentary. "
    "Return only the raw text content.\n"
    "{page_info}"
)


# =============================================================================
# Fallback Models (for when API is unavailable)
# =============================================================================

FALLBACK_MODELS = {
    'lmstudio': [
        'qwen/qwen3-vl-8b',
        'qwen2.5-vl-7b-instruct',
        'llava-v1.6-mistral',
        'gemma-2b-it',
        'gemma-7b-it',
    ],
    'ollama': [
        'qwen2.5-vl:7b-instruct-1of1',
        'llama3.2-vision:latest',
        'llava:latest',
        'moondream:latest',
        'minicpm-v:latest',
    ],
    'gemini': [
        'gemini-2.5-flash-preview-04-17',
        'gemini-2.0-flash-exp',
        'gemini-1.5-pro',
        'gemini-1.5-flash',
    ],
    'cerebras': [
        'llama3.2-11b-vision-preview',
        'llama3.2-90b-vision-preview',
        'llama3.3-70b',
        'llama3.1-8b',
        'llama3.1-70b',
        'llama3.1-405b',
    ],
}


# =============================================================================
# Helper Functions
# =============================================================================

def get_ocr_prompt(page_number: int, custom_prompt: str = None) -> str:
    """
    Get the OCR prompt for a specific page.

    Args:
        page_number: 1-based page number
        custom_prompt: Optional custom prompt override

    Returns:
        OCR prompt string
    """
    if custom_prompt:
        return custom_prompt
    
    return (
        "Extract text from this image exactly as it appears. "
        "Do not summarize. Do not analyze. Just return the raw text.\n"
        f"Page {page_number}:"
    )


def get_default_model(provider_name: str) -> str:
    """
    Get the default model for a provider.

    Args:
        provider_name: Name of the provider

    Returns:
        Default model ID
    """
    return DEFAULT_MODELS.get(provider_name.lower(), '')


def get_default_base_url(provider_name: str) -> str:
    """
    Get the default base URL for a provider.

    Args:
        provider_name: Name of the provider

    Returns:
        Default base URL
    """
    return DEFAULT_BASE_URLS.get(provider_name.lower(), '')


def get_fallback_models(provider_name: str) -> list:
    """
    Get fallback models for a provider.

    Args:
        provider_name: Name of the provider

    Returns:
        List of fallback model IDs
    """
    return FALLBACK_MODELS.get(provider_name.lower(), [])


def normalize_timeout(timeout) -> int:
    """
    Normalize timeout value to integer.

    Args:
        timeout: Timeout value (int, str, or None)

    Returns:
        Integer timeout value
    """
    if timeout is None:
        return 300
    
    if isinstance(timeout, int):
        return timeout
    
    if isinstance(timeout, str):
        try:
            return int(timeout)
        except (ValueError, TypeError):
            return 300
    
    try:
        return int(timeout)
    except (ValueError, TypeError):
        return 300


def is_vision_model(model_id: str) -> bool:
    """
    Check if a model is vision-capable based on its ID.

    This is a shared implementation used by all providers.
    For more accurate detection, use the enhanced detection
    in model_utils.is_vision_model_by_id().

    Args:
        model_id: Model identifier to check

    Returns:
        True if model is likely vision-capable
    """
    if not model_id:
        return False

    model_id_lower = model_id.lower().strip()

    # Check for known vision keywords
    for keyword in VISION_KEYWORDS:
        if keyword in model_id_lower:
            return True

    # Check for specific patterns
    import re
    vision_patterns = [
        r'\b(vision|vl|multimodal|visual)\b',
        r'.*-vision\b',
        r'.*\bvision-.*',
        r'.*[.-]vl\b',
        r'.*\bvl-.*',
        r'.*[.-]multimodal\b',
        r'.*\bmultimodal-.*',
        r'.*[.-]visual\b',
        r'.*\bvisual-.*',
    ]

    for pattern in vision_patterns:
        if re.search(pattern, model_id_lower):
            return True

    return False

