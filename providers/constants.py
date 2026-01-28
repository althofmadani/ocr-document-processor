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
    'gpt-4o', 'gpt-4o-2024-08-06', 'gpt-4o-mini', 'gpt-4o-mini-2024-07-18', 'gpt-4-vision', 'gpt-4-turbo',
    'gpt-4.1', 'gpt-4.5', 'gpt-4-all', 'gpt-4-all-tools', 'gpt-4o-all', 'gpt-4o-mini-all', 'vision',

    # OpenAI GPT Image family (latest vision/generation models)
    'gpt-image-1.5', 'gpt-image-1', 'gpt-image-1-mini',

    # Anthropic models - Latest Claude vision models
    'claude-3', 'claude-3.5', 'claude-3.5-sonnet', 'claude-3.5-sonnet-2024-10-22', 'claude-3.7', 'claude-4',
    'claude-sonnet-4', 'claude-opus', 'claude-sonnet', 'claude-haiku',
    'opus', 'sonnet', 'haiku',

    # Google Gemini models - Latest vision models from Context7
    'gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash',
    'gemini-2.0-flash', 'gemini-2.0-flash-exp', 'gemini-2.0-flash-preview-image-generation',
    'gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-2.5-pro-exp', 'gemini-2.5-flash-exp', 'gemini-flash-latest',
    'gemini-2.5-pro-preview-tts', 'gemini-3-flash',  # Latest Gemini 3 Flash with vision
    'gemini-pro',  # gemini-pro now supports vision

    # Mistral models - Vision capable models
    'mistral-large', 'mistral-large-2', 'mistral-large-2407', 'pixtral', 'pixtral-12b',
    'pixtral-large', 'pixtral-large-2411', 'ministral', 'ministral-3',

    # Cohere models - Vision capable
    'command-r', 'command-r-plus', 'command-a-vision', 'command-a-vision-07-2025',

    # IBM Granite Vision models
    'granite-vision', 'granite-vision-3.1', 'granite-vision-3.1-2b', 'granite-vision-3.1-2b-preview',

    # Microsoft Kosmos models
    'kosmos', 'kosmos-2', 'kosmos-2.5', 'kosmos-2.5-2024-07',

    # Other vision models
    'llava', 'llava-next', 'llava-v1.6', 'llava-v1.7', 'bakllava', 'llava-phi', 'llava-llama3',
    'llava-onevision', 'llava-onevision-qwen2', 'llava-onevision-yolo',
    'moondream', 'moondream2', 'moondream1', 'moondream-20240327',
    'minicpm', 'minicpm-v', 'minicpm-v2', 'minicpm-v2_5', 'minicpm-v2_6', 'minicpm-v3',
    'minicpm-v3-2.6', 'minicpm-v3-2.5', 'minicpm-v3-2.0',
    'internvl', 'internvl-chat', 'internvl2', 'internvl2.5', 'internvl2.5-4b', 'internvl2.5-8b', 'internvl2.5-26b', 'internvl2.5-38b',
    'mplug', 'mplug-owl', 'mplug-owl3', 'mplug-owl3-7b',
    'cogvlm', 'cogvlm2', 'cogagent', 'cogvlm-chat', 'cogvlm-grounding',
    'deepseek-vl', 'deepseek-vl2', 'deepseek-vl2-chat',
    'sharegpt4v', 'spika', 'nanollava', 'nanollava-1.5',
    'fuyu', 'fuyu-7b', 'fuyu-8b', 'kosmos', 'chameleon', 'flamingo', 'blip', 'clip', 'siglip',

    # GLM vision models - Latest additions from Context7
    'glm-4v', 'glm-4v-9b', 'glm-4.5v', 'glm-4.1v', 'glm-4.1v-9b-thinking',

    # Idefics models - Latest versions
    'idefics', 'idefics2', 'idefics3', 'idefics3-8b', 'idefics3-8b-instruct',

    # Paligemma and Gemma models
    'paligemma', 'paligemma-3b', 'paligemma2', 'gemma2', 'gemma-2', 'gemma-2-27b', 'gemma-2-9b',
    'gemma3', 'gemma3-27b', 'gemma3-9b', 'gemma3-7b', 'gemma3-2b',

    # Qwen models - Latest from Context7
    'qwen', 'qwen-vl', 'qwen2-vl', 'qwen2.5-vl', 'qwen3-vl', 'qwen3-vl-72b', 'qwen3-vl-448b', 'qwen3-vl-max',
    'qwen2.5-omni', 'qwen2.5-audio', 'qwen2.5-audio-instruct',

    # Llama models - Latest vision variants
    'llama', 'llama-vision', 'llama3.2', 'llama3.2-vision', 'llama3.3-vision',
    'llama3.2-11b-vision', 'llama3.2-90b-vision', 'llama3.3-70b-vision',
    'llama4', 'llama4-vision', 'llama4-34b-vision', 'llama4-405b-vision',

    # Common vision model keywords
    'vision', 'vl', 'mm-proj', 'multimodal', 'image', 'visual',
    'pixtral', 'internvl', 'mplug', 'cogvlm', 'deepseek-vl', 'gemma',
    'llama-3.2', 'qwen', 'llama-4', 'fuyu', 'kosmos',
    'chameleon', 'flamingo', 'blip', 'clip', 'siglip',
    'olmocr',  # allenai/olmOCR-2-7B-1025 vision model for document OCR

    # Moonshot/Kimi models
    'kimi', 'kimi-vision', 'moonshot', 'moonshot-v1', 'moonshot-vision',
    'moonshot-v1-8k-vision', 'moonshot-v1-8k-vision-preview',
]


# =============================================================================
# Default Models
# =============================================================================

DEFAULT_MODELS = {
    'lmstudio': 'qwen/qwen3-vl-72b',  # Updated to latest Qwen3-VL model
    'ollama': 'gemma3:27b-cloud',  # Updated to latest Gemma3 model based on application usage
    'gemini': 'gemini-3-flash',  # Updated to latest Gemini 3 Flash with vision support
    'cerebras': 'llama4-34b-vision',  # Updated to latest Llama model
    'openai': 'gpt-4o-2024-08-06',  # Latest OpenAI vision model
    'anthropic': 'claude-3.5-sonnet-2024-10-22',  # Latest Anthropic model
    'mistral': 'pixtral-large-2411',  # Latest Mistral vision model
    'cohere': 'command-a-vision-07-2025',  # Latest Cohere vision model
    'moonshot': 'moonshot-v1-8k-vision-preview',  # Kimi vision model
}


# =============================================================================
# Default Base URLs
# =============================================================================

DEFAULT_BASE_URLS = {
    'lmstudio': 'http://localhost:1234/v1',
    'ollama': 'http://localhost:11434',
    'cerebras': 'https://api.cerebras.ai/v1',
    'openai': 'https://api.openai.com/v1',
    'anthropic': 'https://api.anthropic.com/v1',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta',
    'mistral': 'https://api.mistral.ai/v1',
    'cohere': 'https://api.cohere.ai/v1',
    'moonshot': 'https://api.moonshot.cn/v1',
}


# =============================================================================
# Default API Keys
# =============================================================================

DEFAULT_API_KEYS = {
    'lmstudio': 'lm-studio',
    'openai': '',  # User needs to provide their own API key
    'anthropic': '',  # User needs to provide their own API key
    'gemini': '',  # User needs to provide their own API key
    'mistral': '',  # User needs to provide their own API key
    'cohere': '',  # User needs to provide their own API key
    'moonshot': '',  # User needs to provide their own API key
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

# Lightweight system prompt for local models (~50 tokens)
OCR_SYSTEM_PROMPT_LIGHT = """Extract all text from image accurately.
Preserve formatting, spacing, line breaks, and structure.
Output extracted text only. No commentary or analysis."""

# Alias for cloud providers
OCR_SYSTEM_PROMPT_VERBOSE = OCR_SYSTEM_PROMPT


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
        'qwen/qwen3-vl-72b',
        'qwen/qwen3-vl-448b',
        'qwen2.5-vl-7b-instruct',
        'llava-onevision-qwen2:latest',
        'glm-4.5v',
        'gemma2-27b-it',
        'gemma2-9b-it',
    ],
    'ollama': [
        'qwen3-vl:7b-instruct',
        'qwen3-vl:72b-instruct',
        'qwen3-vl:235b-cloud',
        'gemma3:27b-cloud',
        'gemma3:9b-cloud',
        'llama4-34b-vision:latest',
        'llama4-405b-vision:latest',
        'llava:latest',
        'moondream2:latest',
        'minicpm-v:latest',
        'internvl2:latest',
        'glm-4v:latest',
    ],
    'gemini': [
        'gemini-3-flash',
        'gemini-2.0-flash',
        'gemini-2.5-pro',
        'gemini-2.5-flash',
        'gemini-1.5-pro',
        'gemini-1.5-flash',
    ],
    'cerebras': [
        'llama4-34b-vision',
        'llama4-405b-vision',
        'llama3.3-70b-vision',
        'llama3.2-90b-vision',
        'llama3.2-11b-vision',
    ],
    'openai': [
        'gpt-4o-2024-08-06',
        'gpt-4o-mini-2024-07-18',
        'gpt-4-turbo',
    ],
    'anthropic': [
        'claude-3.5-sonnet-2024-10-22',
        'claude-3.5-sonnet',
        'claude-3-opus',
    ],
    'mistral': [
        'pixtral-large-2411',
        'pixtral-12b',
        'mistral-large-2407',
    ],
    'cohere': [
        'command-a-vision-07-2025',
        'command-r-plus',
    ],
    'moonshot': [
        'moonshot-v1-8k-vision-preview',
        'moonshot-v1-32k-vision',
        'moonshot-v1-128k-vision',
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

    # Specific exclusions - these are not vision models despite containing keywords
    exclusions = [
        'qwen3 coder',
        'qwen-coder',
        'coder'
    ]

    # Check if the full model ID matches any exclusion
    for exclusion in exclusions:
        if exclusion in model_id_lower:
            return False

    # Special handling for kimi models - by default they are NOT vision models
    if 'kimi' in model_id_lower:
        # Only kimi-k2.5 is a vision model
        if 'kimi-k2.5' in model_id_lower:
            return True
        # All other kimi models are not vision models
        else:
            return False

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

