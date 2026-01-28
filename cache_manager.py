"""
OCR Result Cache Manager

Caches OCR results by document hash to avoid reprocessing
identical PDFs.
"""

import hashlib
import json
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from logging_config import get_logger

logger = get_logger(__name__)


class OCRCache:
    """Manages caching of OCR results."""
    
    def __init__(self, cache_dir: str = "cache/ocr_results"):
        """Initialize cache manager."""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"OCR cache initialized at {self.cache_dir}")
    
    def get_document_hash(self, pdf_path: Path) -> str:
        """Generate hash of PDF document."""
        try:
            pdf_bytes = Path(pdf_path).read_bytes()
            return hashlib.md5(pdf_bytes).hexdigest()
        except Exception as e:
            logger.warning(f"Failed to hash document: {e}")
            return ""
    
    def get_cached_result(self, pdf_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached OCR result."""
        if not pdf_hash:
            return None
        
        cache_file = self.cache_dir / f"{pdf_hash}.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text())
                logger.debug(f"Retrieved cached result for {pdf_hash}")
                return data
            except Exception as e:
                logger.warning(f"Failed to read cache file: {e}")
                return None
        
        return None
    
    def cache_result(self, pdf_hash: str, result_text: str) -> bool:
        """Cache OCR result."""
        if not pdf_hash:
            return False
        
        try:
            cache_file = self.cache_dir / f"{pdf_hash}.json"
            cache_data = {
                'text': result_text,
                'timestamp': datetime.now().isoformat(),
                'hash': pdf_hash
            }
            cache_file.write_text(json.dumps(cache_data, indent=2))
            logger.debug(f"Cached result for {pdf_hash}")
            return True
        except Exception as e:
            logger.warning(f"Failed to cache result: {e}")
            return False
    
    def clear_cache(self, max_age_days: int = 30) -> int:
        """Clear old cache entries."""
        import time
        current_time = time.time()
        max_age_seconds = max_age_days * 24 * 60 * 60
        removed_count = 0
        
        try:
            for cache_file in self.cache_dir.glob("*.json"):
                file_age = current_time - cache_file.stat().st_mtime
                if file_age > max_age_seconds:
                    cache_file.unlink()
                    removed_count += 1
                    logger.debug(f"Removed old cache file: {cache_file.name}")
        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")
        
        return removed_count


_cache_instance: Optional[OCRCache] = None


def get_cache() -> OCRCache:
    """Get or create global cache instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = OCRCache()
    return _cache_instance

