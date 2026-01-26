"""
OCR Processing Module

This module handles PDF OCR processing with support for multiple providers,
image compression, retry logic, and progress tracking.
"""

import sys
import os
import base64
import time
from pathlib import Path
from typing import Callable, Optional, Dict, Any

import fitz
from tqdm import tqdm
from PIL import Image
from io import BytesIO

# Import the provider system
from providers import get_provider, ProviderConfig

# Import configuration
from config import get_config, OCRConfig
from exceptions import (
    OCRException, OCRProcessingError, ProviderError,
    ProviderInitializationError, ProviderConnectionError,
    ModelNotFoundError, ImageProcessingError, CompressionError,
    FileUploadError, EmptyFileError
)

# Import logging
from logging_config import get_ocr_logger

# Configure retry decorator if tenacity is available
try:
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log
    TENACITY_AVAILABLE = True
except ImportError:
    TENACITY_AVAILABLE = False

    def retry_decorator(func):
        """Dummy decorator when tenacity is not available."""
        return func

    print("⚠️ tenacity not installed. Retry logic disabled. Install with: pip install tenacity")


def compress_image(image_data: bytes, max_size: int = 2048, 
                   quality: int = 85) -> bytes:
    """
    Compress image to reduce size while maintaining readability.
    
    Args:
        image_data: Raw image bytes
        max_size: Maximum dimension (width or height)
        quality: JPEG quality (1-100)
        
    Returns:
        Compressed image bytes
    """
    try:
        img = Image.open(BytesIO(image_data))
        
        # Convert to RGB if necessary (PIL doesn't support CMYK, RGBA, etc. for JPEG)
        if img.mode in ('RGBA', 'P', 'CMYK', 'LAB', 'HSV', 'YCbCr', 'I', 'F'):
            img = img.convert('RGB')
        
        # Resize if too large
        width, height = img.size
        if width > max_size or height > max_size:
            # Maintain aspect ratio
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Compress and save to bytes
        output = BytesIO()
        img.save(output, format='JPEG', quality=quality, optimize=True)
        compressed = output.getvalue()
        
        # Only use compressed if it's smaller
        if len(compressed) < len(image_data):
            return compressed
        return image_data
        
    except Exception as e:
        print(f"⚠️ Image compression failed: {e}")
        raise CompressionError(
            page_number=None,
            original_size=len(image_data),
            error_details=str(e)
        )


def encode_image(b):
    """Encode image bytes to base64 data URL."""
    if isinstance(b, (bytes, bytearray)):
        return "data:image/png;base64," + base64.b64encode(b).decode()
    if isinstance(b, str):
        return "data:image/png;base64," + b
    raise TypeError(f"Unsupported image type: {type(b)}")


def validate_pdf(pdf_path: Path, max_size_mb: int = 100) -> None:
    """
    Validate PDF file before processing.
    
    Args:
        pdf_path: Path to PDF file
        max_size_mb: Maximum allowed file size in MB
        
    Raises:
        FileUploadError: If validation fails
    """
    if not pdf_path.exists():
        raise FileUploadError(f"PDF file not found: {pdf_path}")
    
    if not pdf_path.suffix.lower() == '.pdf':
        raise FileUploadError(f"File is not a PDF: {pdf_path}")
    
    file_size = pdf_path.stat().st_size
    max_size_bytes = max_size_mb * 1024 * 1024
    
    if file_size == 0:
        raise FileUploadError(f"PDF file is empty: {pdf_path}")
    
    if file_size > max_size_bytes:
        raise FileUploadError(
            f"PDF file is too large (max {max_size_mb}MB): {file_size / (1024 * 1024):.2f}MB"
        )


def run_ocr(
    pdf_path: str,
    progress_callback: Optional[Callable] = None,
    task_id: Optional[str] = None,
    model_id: Optional[str] = None,
    get_status_callback: Optional[Callable] = None,
    selected_provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: Optional[int] = None
) -> None:
    """
    Run OCR processing on a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        progress_callback: Callback for progress updates
        task_id: Task ID for progress tracking
        model_id: Model ID to use
        get_status_callback: Callback to check task status
        selected_provider: Provider to use (defaults to config)
        base_url: Provider base URL (optional)
        api_key: Provider API key (optional)
        timeout: Request timeout in seconds (optional)
        
    Raises:
        OCRException: If processing fails
    """
    logger = get_ocr_logger(task_id)
    logger.info("Starting OCR processing", extra={'pdf_path': str(pdf_path)})
    
    # Load configuration
    config = get_config()
    ocr_config = config.ocr
    
    # Validate PDF
    pdf_path = Path(pdf_path)
    validate_pdf(pdf_path)
    
    # Open PDF
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        raise OCRProcessingError(f"Failed to open PDF: {e}")
    
    total_pages = doc.page_count
    logger.info(f"PDF has {total_pages} pages", extra={'total_pages': total_pages})
    
    if total_pages == 0:
        raise OCRProcessingError("No pages detected in PDF")
    
    # Determine provider settings
    provider_name = selected_provider or config.selected_provider
    provider_config = config.get_provider_config(provider_name)
    
    if not provider_config:
        raise ProviderInitializationError(
            provider_name,
            f"{provider_name}_base_url"
        )
    
    # Override with provided values if given
    final_base_url = base_url or provider_config.base_url
    final_api_key = api_key or provider_config.api_key
    final_timeout = timeout or provider_config.timeout
    final_model = model_id or provider_config.model
    
    logger.info(f"Using provider: {provider_name}", extra={
        'provider': provider_name,
        'model': final_model,
        'base_url': final_base_url
    })
    
    # Create provider with OCR-specific settings from config
    try:
        pc = ProviderConfig(
            base_url=final_base_url,
            api_key=final_api_key,
            model=final_model,
            timeout=final_timeout,
            temperature=provider_config.temperature if hasattr(provider_config, 'temperature') else 0.1,
            max_tokens=provider_config.max_tokens if hasattr(provider_config, 'max_tokens') else 8192,
            system_prompt=provider_config.system_prompt if hasattr(provider_config, 'system_prompt') else ""
        )
        provider = get_provider(provider_name, config=pc)
    except ValueError as e:
        raise ProviderInitializationError(provider_name, final_base_url, str(e))
    
    # Initialize provider
    if not provider.initialize():
        raise ProviderInitializationError(provider_name, final_base_url)
    
    # Validate model exists
    try:
        available_models = provider.get_available_models()
        if final_model not in available_models:
            logger.info(f"Model '{final_model}' not in available models, searching for alternative")
            best_model = provider.get_best_vision_model(fallback=final_model)
            if best_model != final_model:
                logger.info(f"Switching to model: {best_model}")
                final_model = best_model
            else:
                raise ModelNotFoundError(
                    provider_name,
                    final_model,
                    available_models[:5]
                )
    except Exception as e:
        if not isinstance(e, ModelNotFoundError):
            logger.warning(f"Could not verify model availability: {e}")
        # Continue with provided model
    
    # Create output directory
    out_dir = Path(ocr_config.output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize progress
    if progress_callback:
        progress_callback(
            task_id, 
            0, 
            total_pages, 
            f"Starting OCR with {provider_name}/{final_model}...",
            status="running"
        )
    
    # Warmup
    try:
        logger.info("Warming up provider...")
        provider.warmup()
    except Exception as e:
        logger.warning(f"Warmup failed: {e}")
    
    combined = []
    
    # Process each page
    for page_idx in tqdm(range(total_pages), desc="OCR Pages"):
        # Check status before processing
        if get_status_callback:
            while True:
                status = get_status_callback(task_id)
                if status == 'stopped':
                    logger.info("Task stopped by user")
                    if progress_callback:
                        progress_callback(
                            task_id,
                            int((page_idx / total_pages) * 100),
                            total_pages,
                            "Processing stopped by user.",
                            status='stopped'
                        )
                    return
                if status == 'paused':
                    if progress_callback:
                        progress_callback(
                            task_id,
                            int((page_idx / total_pages) * 100),
                            total_pages,
                            "Processing paused...",
                            status='paused'
                        )
                    time.sleep(1)
                    continue
                break
        
        # Process page with OCR - check status again before making API call
        # Load and render page
        try:
            page = doc.load_page(page_idx)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")
        except Exception as e:
            error_msg = f"Error rendering page {page_idx + 1}: {e}"
            logger.error(error_msg)
            if progress_callback:
                progress_callback(
                    task_id, 
                    int((page_idx / total_pages) * 100), 
                    total_pages, 
                    error_msg,
                    status="error"
                )
            raise OCRProcessingError(error_msg, page_number=page_idx + 1)
        
        # Compress image if needed
        try:
            if len(img_bytes) > ocr_config.compression_threshold_bytes:
                logger.debug(f"Compressing page {page_idx + 1}")
                img_bytes = compress_image(
                    img_bytes,
                    max_size=ocr_config.image_max_size,
                    quality=ocr_config.image_quality
                )
        except Exception as e:
            logger.warning(f"Image compression failed: {e}")
        
        # Update progress before processing
        if progress_callback:
            current_progress = int((page_idx / total_pages) * 100)
            progress_callback(
                task_id, 
                current_progress, 
                total_pages, 
                f"Processing page {page_idx + 1} of {total_pages}...",
                status="running"
            )
        
        # Process page with OCR
        try:
            text = provider.process_page(img_bytes, f"Page {page_idx + 1}:")
        except Exception as e:
            error_msg = f"Error processing page {page_idx + 1}: {e}"
            logger.error(error_msg, exc_info=True)
            
            # Check for specific errors
            error_str = str(e).lower()
            if "model_not_found" in error_str or "does not exist" in error_str:
                raise ModelNotFoundError(
                    provider_name,
                    final_model
                )
            
            text = f"[Error processing page {page_idx + 1}: {str(e)}]"
        
        # Write page result
        page_file = out_dir / f"page_{page_idx + 1}.md"
        try:
            page_file.write_text(text, encoding="utf-8")
        except Exception as e:
            error_msg = f"Error writing page file: {e}"
            logger.error(error_msg)
            if progress_callback:
                progress_callback(
                    task_id, 
                    int((page_idx / total_pages) * 100), 
                    total_pages, 
                    f"Write error for page {page_idx + 1}: {str(e)}",
                    status="error"
                )
            raise OCRProcessingError(error_msg, page_number=page_idx + 1)
        
        combined.append(text)
        
        # Update progress after processing
        if progress_callback:
            current_progress = int(((page_idx + 1) / total_pages) * 100)
            progress_callback(
                task_id, 
                current_progress, 
                total_pages, 
                f"Completed page {page_idx + 1}",
                status="running"
            )
    
    # Write combined output
    try:
        (out_dir / "combined.md").write_text("\n\n".join(combined), encoding="utf-8")
    except Exception as e:
        logger.error(f"Error writing combined output: {e}")
    
    # Cleanup
    provider.cleanup()
    doc.close()
    
    logger.info("OCR processing complete", extra={
        'total_pages': total_pages,
        'output_directory': str(out_dir)
    })
    
    if progress_callback:
        progress_callback(
            task_id, 
            100, 
            total_pages, 
            "OCR Completed Successfully!",
            status="completed"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ocr_pdf.py <PDF_PATH>")
        sys.exit(1)
    
    run_ocr(sys.argv[1])

