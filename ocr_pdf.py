"""
OCR Processing Module

This module handles PDF OCR processing with support for multiple providers,
image compression, retry logic, and progress tracking.
Optimized for speed with parallel processing and efficient image handling.
"""

import sys
import os
import base64
import time
import threading
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from constants import DEFAULT_MAX_IMAGE_SIZE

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

    logger = get_logger(__name__)
    logger.warning("tenacity not installed. Retry logic disabled. Install with: pip install tenacity")


def compress_image(image_data: bytes, max_size: int = DEFAULT_MAX_IMAGE_SIZE,
                   quality: int = 75, provider_type: str = 'local') -> bytes:
    """
    Compress image to reduce size while maintaining readability.
    Adaptive quality based on provider type.
    """
    try:
        # Increase quality for cloud providers which often handle larger payloads better
        # and benefit from higher detail for complex OCR
        if provider_type == 'cloud' and quality < 85:
            quality = 85

        # Validate that the input is actually an image
        if not image_data or len(image_data) == 0:
            logger = get_logger(__name__)
            logger.warning("Image data is empty")
            return image_data

        img = Image.open(BytesIO(image_data))

        # Validate image dimensions
        width, height = img.size
        if width <= 0 or height <= 0:
            logger = get_logger(__name__)
            logger.warning(f"Invalid image dimensions: {width}x{height}")
            return image_data

        # Validate image format
        if img.format not in ['JPEG', 'PNG', 'TIFF', 'BMP', 'WEBP']:
            logger = get_logger(__name__)
            logger.warning(f"Unsupported image format: {img.format}")
            return image_data

        if img.mode in ('RGBA', 'P', 'CMYK', 'LAB', 'HSV', 'YCbCr', 'I', 'F'):
            img = img.convert('RGB')

        if width > max_size or height > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        output = BytesIO()
        img.save(output, format='JPEG', quality=quality, optimize=True, progressive=True)
        compressed = output.getvalue()

        return compressed if len(compressed) < len(image_data) else image_data

    except Exception as e:
        logger = get_logger(__name__)
        logger.warning(f"Image compression failed: {e}")
        return image_data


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

    # Additional validation: Check if the file is actually a PDF by reading the header
    try:
        with open(pdf_path, 'rb') as f:
            header = f.read(8)
            if not header.startswith(b'%PDF-'):
                raise FileUploadError(f"File is not a valid PDF: {pdf_path}")
    except IOError as e:
        raise FileUploadError(f"Cannot read PDF file: {e}")


def _check_task_status(task_id: Optional[str], get_status_callback: Optional[Callable]) -> str:
    """Check current task status."""
    if task_id and get_status_callback:
        return get_status_callback(task_id)
    return 'running'


def _write_error_outputs(out_dir: Path, total_pages: int, error_message: str, logger, original_filename: Optional[str] = None) -> None:
    """
    Write error output files when OCR processing fails.

    Args:
        out_dir: Output directory
        total_pages: Total number of pages
        error_message: Error message to include
        logger: Logger instance
        original_filename: Original filename to use for naming convention
    """
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    logger.warning(f"Writing error outputs: {error_message}")

    # Write individual page files with error messages
    for page_idx in range(total_pages):
        if original_filename:
            original_stem = Path(original_filename).stem
            page_file = out_dir / f"{original_stem}_page_{page_idx + 1}.md"
        else:
            page_file = out_dir / f"page_{page_idx + 1}.md"
        try:
            error_text = f"[OCR Processing Error - Page {page_idx + 1}]\n\n{error_message}"
            page_file.write_text(error_text, encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to write error file {page_file}: {e}")

    # Write combined output
    try:
        combined_errors = "\n\n".join(
            f"[Page {page_idx + 1} Error]\n{error_message}"
            for page_idx in range(total_pages)
        )
        if original_filename:
            original_stem = Path(original_filename).stem
            combined_file = out_dir / f"{original_stem}_combined.md"
        else:
            combined_file = out_dir / "combined.md"
        combined_file.write_text(combined_errors, encoding="utf-8")
    except Exception as e:
        logger.error(f"Failed to write combined error file: {e}")


def _pre_render_pages(doc: fitz.Document, ocr_config: OCRConfig, 
                      logger, progress_callback: Optional[Callable], 
                      task_id: Optional[str],
                      get_status_callback: Optional[Callable] = None,
                      provider_type: str = 'local') -> List[bytes]:
    """
    Pre-render and cache all pages from PDF into memory.
    """
    total_pages = doc.page_count
    page_images: List[bytes] = []
    
    # Simple in-memory cache for the current session
    # In a production app, this could be a disk-based cache keyed by file hash
    render_cache = {}
    
    for page_idx in tqdm(range(total_pages), desc="Rendering pages"):
        status = _check_task_status(task_id, get_status_callback)
        if status == 'stopped':
            break
        
        # Check cache (though for a single run this is mostly for modularity)
        cache_key = f"{task_id}_{page_idx}"
        if cache_key in render_cache:
            page_images.append(render_cache[cache_key])
            continue

        # Load and render page
        page = doc.load_page(page_idx)
        scale = ocr_config.image_scale
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
        img_bytes = pix.tobytes("png")
        
        # Adaptive compression based on provider
        try:
            img_bytes = compress_image(
                img_bytes,
                max_size=ocr_config.image_max_size,
                quality=ocr_config.image_quality,
                provider_type=provider_type
            )
        except Exception as e:
            logger.warning(f"Compression failed for page {page_idx + 1}: {e}")
        
        page_images.append(img_bytes)
        render_cache[cache_key] = img_bytes
        
        if progress_callback:
            progress_pct = int(((page_idx + 1) / total_pages) * 50)
            progress_callback(
                task_id,
                progress_pct,
                total_pages,
                f"Rendering page {page_idx + 1} of {total_pages}...",
                status="rendering",
                current_page=page_idx + 1,
                page_states={str(page_idx + 1): "pending"}
            )
    
    return page_images


def _process_single_page(args: tuple) -> Tuple[int, str, bool, Optional[str]]:
    """
    Process a single page - used for parallel execution.
    """
    page_idx, image_bytes, provider, progress_callback, task_id, get_status_callback = args
    
    try:
        # Check if task was stopped
        status = _check_task_status(task_id, get_status_callback)
        if status == 'stopped':
            return (page_idx, "[Processing stopped by user]", False, "Task stopped")

        # Check if task was paused
        status = _check_task_status(task_id, get_status_callback)
        while status == 'paused':
            if progress_callback:
                progress_callback(
                    task_id,
                    -1, # Don't update overall percentage here to avoid race conditions
                    -1,
                    f"Processing page {page_idx + 1} paused...",
                    status="paused",
                    current_page=None,
                    page_states={str(page_idx + 1): "paused"}
                )
            time.sleep(1)  # Wait before checking again
            status = _check_task_status(task_id, get_status_callback)

        if progress_callback:
            progress_callback(
                task_id,
                -1, # Don't update overall percentage here to avoid race conditions
                -1,
                f"Processing page {page_idx + 1}...",
                status="running",
                current_page=None,
                page_states={str(page_idx + 1): "running"}
            )

        # Process with OCR
        text = provider.process_page(image_bytes, f"Page {page_idx + 1}:")

        return (page_idx, text, True, None)
        
    except Exception as e:
        return (page_idx, f"[Error processing page {page_idx + 1}: {str(e)}]", False, str(e))


def run_ocr(
    pdf_path_str: str,
    progress_callback: Optional[Callable] = None,
    task_id: Optional[str] = None,
    model_id: Optional[str] = None,
    get_status_callback: Optional[Callable] = None,
    selected_provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: Optional[int] = None,
    use_parallel: Optional[bool] = None,
    original_filename: Optional[str] = None,
    session_id: Optional[str] = None
) -> None:
    """
    Run OCR processing on a PDF file with parallel processing for speed.
    
    Args:
        pdf_path_str: Path to the PDF file
        progress_callback: Callback for progress updates
        task_id: Task ID for progress tracking
        model_id: Model ID to use
        get_status_callback: Callback to check task status
        selected_provider: Provider to use (defaults to config)
        base_url: Provider base URL (optional)
        api_key: Provider API key (optional)
        timeout: Request timeout in seconds (optional) - MUST be an integer!
        
    Raises:
        OCRException: If processing fails
    """
    logger = get_ocr_logger(task_id)
    logger.info("Starting OCR processing", extra={'pdf_path': pdf_path_str})
    
    # Load configuration
    config = get_config()
    ocr_config = config.ocr
    
    # Create output directory EARLY
    out_dir = Path(ocr_config.output_directory)

    # If original filename is provided, create a subdirectory with a unique name
    if original_filename:
        # Remove file extension and create a unique identifier
        original_name = Path(original_filename).stem
        # Use session_id if available, otherwise use task_id, fallback to timestamp
        if session_id:
            unique_suffix = f"_{session_id}"
        elif task_id:
            unique_suffix = f"_{task_id}"
        else:
            unique_suffix = f"_{int(time.time())}"
        out_dir = out_dir / f"{original_name}{unique_suffix}"

    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Validate PDF
    pdf_path = Path(pdf_path_str)
    validate_pdf(pdf_path)
    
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
    
    # Ensure timeout is an integer - CRITICAL FIX
    try:
        final_timeout = int(final_timeout)
    except (TypeError, ValueError):
        final_timeout = 300  # Default to 300 seconds if conversion fails
    
    logger.info(f"Using provider: {provider_name}", extra={
        'provider': provider_name,
        'model': final_model,
        'base_url': final_base_url,
        'timeout': final_timeout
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
    
    # Provider cleanup function
    def cleanup_provider():
        try:
            provider.cleanup()
        except Exception:
            pass
    
    # Wrap all processing in try/finally to ensure cleanup
    try:
        # Validate model exists
        try:
            model_infos = provider.get_available_models()
            available_models = [mi.id for mi in model_infos]
            if final_model not in available_models:
                logger.info(f"Model '{final_model}' not in available models, searching for alternative")
                if hasattr(provider, 'get_best_vision_model'):
                    best_model = provider.get_best_vision_model(fallback=final_model)
                    if best_model != final_model:
                        logger.info(f"Switching to model: {best_model}")
                        final_model = best_model
                else:
                    vision_models = [m for m in available_models if 'vision' in m.lower() or 'vl' in m.lower()]
                    if vision_models:
                        final_model = vision_models[0]
                        logger.info(f"Found alternative vision model: {final_model}")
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
        
        # Initialize progress
        if progress_callback:
            progress_callback(
                task_id, 
                0, 
                0,  # total_pages unknown at this point
                f"Initializing {provider_name}/{final_model}...",
                status="warmup"
            )
        
        # Warmup
        try:
            logger.info("Warming up provider...")
            if progress_callback:
                progress_callback(
                    task_id,
                    0,
                    0,
                    f"Warming up {provider_name} (this may take a moment)...",
                    status="warmup"
                )
            provider.warmup()
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
        
        # Determine provider type for adaptive compression
        provider_type = 'cloud' if provider_name in ['gemini', 'cerebras'] else 'local'
        
        # Open PDF with context manager to prevent resource leak
        try:
            with fitz.open(str(pdf_path)) as doc:
                total_pages = doc.page_count
                logger.info(f"PDF has {total_pages} pages", extra={'total_pages': total_pages})
                
                if total_pages == 0:
                    raise OCRProcessingError("No pages detected in PDF")
                
                # Pre-render all pages (thread-safe, serialized)
                logger.info(f"Pre-rendering all pages (Provider type: {provider_type})...")
                page_images = _pre_render_pages(
                    doc, ocr_config, logger, progress_callback, task_id, get_status_callback,
                    provider_type=provider_type
                )
                
                # Check if stopped during rendering
                status = _check_task_status(task_id, get_status_callback)
                if status == 'stopped':
                    logger.info("Task stopped during rendering")
                    if progress_callback:
                        progress_callback(
                            task_id,
                            0,
                            total_pages,
                            "Processing stopped by user.",
                            status='stopped'
                        )
                    _write_error_outputs(out_dir, total_pages, "Processing stopped by user", logger, original_filename)
                    return
                
                # Determine if parallel processing should be used
                should_use_parallel = use_parallel if use_parallel is not None else ocr_config.parallel_processing
                
                # Parallel only if requested, more than 1 page, and workers > 1
                is_parallel = should_use_parallel and total_pages > 1 and ocr_config.max_workers > 1
                max_workers = min(ocr_config.max_workers, total_pages)
                
                if is_parallel:
                    # PARALLEL PROCESSING MODE
                    logger.info(f"Processing {total_pages} pages with {max_workers} parallel workers")
                    
                    # Prepare arguments for parallel execution
                    page_args = [
                        (page_idx, page_images[page_idx], provider, progress_callback, task_id, get_status_callback)
                        for page_idx in range(total_pages)
                    ]
                    
                    results: Dict[int, str] = {}
                    completed_count = 0
                    
                    # Use ThreadPoolExecutor for parallel OCR processing
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        # Submit all pages for processing
                        future_to_page = {
                            executor.submit(_process_single_page, args): args[0]
                            for args in page_args
                        }
                        
                        # Process results as they complete
                        for future in as_completed(future_to_page):
                            # Check if task was stopped during parallel processing
                            status = _check_task_status(task_id, get_status_callback)
                            if status == 'stopped':
                                # Cancel remaining futures
                                for f in future_to_page:
                                    f.cancel()
                                break

                            # Check if task was paused during parallel processing
                            status = _check_task_status(task_id, get_status_callback)
                            while status == 'paused':
                                if progress_callback:
                                    progress_callback(
                                        task_id,
                                        50 + int((completed_count / total_pages) * 50),
                                        total_pages,
                                        f"Processing paused at page {completed_count} of {total_pages}...",
                                        status='paused'
                                    )
                                time.sleep(1)  # Wait before checking again
                                status = _check_task_status(task_id, get_status_callback)

                            page_idx, text, success, error_msg = future.result()
                            results[page_idx] = text
                            completed_count += 1

                            # WRITE PAGE RESULT IMMEDIATELY
                            if original_filename:
                                original_stem = Path(original_filename).stem
                                page_file = out_dir / f"{original_stem}_page_{page_idx + 1}.md"
                            else:
                                page_file = out_dir / f"page_{page_idx + 1}.md"
                            try:
                                page_file.write_text(text, encoding="utf-8")
                            except Exception as e:
                                logger.error(f"Error writing page file {page_file}: {e}")

                            # Update progress (50-100% range)
                            if progress_callback:
                                progress_pct = 50 + int((completed_count / total_pages) * 50)
                                progress_callback(
                                    task_id,
                                    progress_pct,
                                    total_pages,
                                    f"OCR processing page {completed_count} of {total_pages}...",
                                    status="running",
                                    current_page=completed_count,
                                    page_states={str(page_idx + 1): "completed" if success else "error"}
                                )
                    
                    # Combine all results at the end
                    combined: List[str] = []
                    for page_idx in range(total_pages):
                        if page_idx in results:
                            combined.append(results[page_idx])
                        else:
                            combined.append(f"[Error: Page {page_idx + 1} not processed]")
                
                else:
                    # SEQUENTIAL PROCESSING MODE
                    logger.info("Using sequential processing")
                    
                    combined = []
                    page_idx = 0
                    while page_idx < total_pages:
                        # Check status before processing
                        status = _check_task_status(task_id, get_status_callback)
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
                            _write_error_outputs(out_dir, total_pages, "Processing stopped by user", logger, original_filename)
                            return
                        
                        if status == 'paused':
                            # IMPROVED: Better pause handling with timeout
                            if progress_callback:
                                progress_callback(
                                    task_id,
                                    50 + int((page_idx / total_pages) * 50),
                                    total_pages,
                                    f"Processing paused at page {page_idx + 1}...",
                                    status='paused'
                                )
                            # Wait with periodic status checks (max 30 seconds per pause)
                            pause_start = time.time()
                            while True:
                                time.sleep(1)
                                current_status = _check_task_status(task_id, get_status_callback)
                                if current_status != 'paused':
                                    break
                                if time.time() - pause_start > 30:
                                    # Auto-resume after 30 seconds
                                    logger.info("Auto-resuming after 30 second pause")
                                    break
                            continue
                        
                        # Update page state to running
                        if progress_callback:
                            progress_callback(
                                task_id,
                                50 + int((page_idx / total_pages) * 50),
                                total_pages,
                                f"Processing page {page_idx + 1} of {total_pages}...",
                                status="running",
                                current_page=page_idx + 1,
                                page_states={str(page_idx + 1): "running"}
                            )

                        # Process page
                        success = True
                        try:
                            text = provider.process_page(page_images[page_idx], f"Page {page_idx + 1}:")
                            if original_filename:
                                original_stem = Path(original_filename).stem
                                page_file = out_dir / f"{original_stem}_page_{page_idx + 1}.md"
                            else:
                                page_file = out_dir / f"page_{page_idx + 1}.md"
                            page_file.write_text(text, encoding="utf-8")
                        except Exception as e:
                            success = False
                            error_msg = f"Error processing page {page_idx + 1}: {e}"
                            logger.error(error_msg, exc_info=True)
                            text = f"[Error processing page {page_idx + 1}: {str(e)}]"
                            if original_filename:
                                original_stem = Path(original_filename).stem
                                page_file = out_dir / f"{original_stem}_page_{page_idx + 1}.md"
                            else:
                                page_file = out_dir / f"page_{page_idx + 1}.md"
                            page_file.write_text(text, encoding="utf-8")
                        
                        combined.append(text)
                        
                        # Update page state to completed/error
                        if progress_callback:
                            current_progress = 50 + int(((page_idx + 1) / total_pages) * 50)
                            progress_callback(
                                task_id, 
                                current_progress, 
                                total_pages, 
                                f"Processed page {page_idx + 1} of {total_pages}",
                                status="running",
                                current_page=page_idx + 1,
                                page_states={str(page_idx + 1): "completed" if success else "error"}
                            )
                        
                        page_idx += 1
                
                # Write combined output
                try:
                    if original_filename:
                        original_stem = Path(original_filename).stem
                        combined_file = out_dir / f"{original_stem}_combined.md"
                    else:
                        combined_file = out_dir / "combined.md"
                    combined_file.write_text("\n\n".join(combined), encoding="utf-8")
                except Exception as e:
                    logger.error(f"Error writing combined output: {e}")
                
                # Success!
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
        
        except OCRProcessingError:
            raise
        except Exception as e:
            # Get total_pages if available, otherwise use 0
            total_pages = 0
            try:
                with fitz.open(str(pdf_path)) as doc:
                    total_pages = doc.page_count
            except Exception:
                pass
            
            logger.error(f"OCR processing failed: {e}", exc_info=True)
            _write_error_outputs(out_dir, total_pages, str(e), logger, original_filename)

            # Re-raise the original exception
            if isinstance(e, (OCRException, ProviderInitializationError, ModelNotFoundError)):
                raise
            else:
                raise OCRProcessingError(str(e)) from e
    
    finally:
        # Cleanup provider
        cleanup_provider()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        logger = get_logger(__name__)
        logger.info("Usage: python ocr_pdf.py <PDF_PATH>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    original_filename = os.path.basename(pdf_path)  # Extract original filename
    run_ocr(pdf_path, original_filename=original_filename, session_id=None)

