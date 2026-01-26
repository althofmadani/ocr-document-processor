"""
Caching Module

This module provides caching utilities for the OCR application,
including model list caching with TTL support.
"""

import threading
import time
from typing import Any, Dict, Optional, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class CacheEntry:
    """A cache entry with value and expiry."""
    value: Any
    created_at: float
    expires_at: float
    
    @property
    def is_expired(self) -> bool:
        """Check if the entry has expired."""
        return time.time() > self.expires_at
    
    @property
    def time_to_live(self) -> float:
        """Get time until expiration in seconds."""
        return max(0, self.expires_at - time.time())


class Cache:
    """
    Simple thread-safe cache with TTL support.
    
    Example:
        cache = Cache(ttl_seconds=60)
        cache.set('key', 'value')
        value = cache.get('key')  # Returns 'value' if not expired
        cache.delete('key')
        cache.clear()
    """
    
    def __init__(self, ttl_seconds: float = 60.0, max_size: int = 1000):
        """
        Initialize the cache.
        
        Args:
            ttl_seconds: Time-to-live for cache entries in seconds
            max_size: Maximum number of entries in cache
        """
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._data: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
    
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """
        Set a value in the cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Optional TTL override for this entry
        """
        with self._lock:
            # Evict expired entries if at capacity
            if len(self._data) >= self._max_size:
                self._evict_expired()
            
            # If still at capacity, evict oldest entry
            if len(self._data) >= self._max_size:
                oldest_key = min(
                    self._data.keys(),
                    key=lambda k: self._data[k].created_at
                )
                del self._data[oldest_key]
            
            now = time.time()
            expires = now + (ttl if ttl is not None else self._ttl)
            
            self._data[key] = CacheEntry(
                value=value,
                created_at=now,
                expires_at=expires
            )
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a value from the cache.
        
        Args:
            key: Cache key
            default: Default value if key not found or expired
            
        Returns:
            Cached value or default
        """
        with self._lock:
            entry = self._data.get(key)
            
            if entry is None:
                return default
            
            if entry.is_expired:
                del self._data[key]
                return default
            
            return entry.value
    
    def delete(self, key: str) -> bool:
        """
        Delete a key from the cache.
        
        Args:
            key: Cache key to delete
            
        Returns:
            True if key was deleted, False if not found
        """
        with self._lock:
            if key in self._data:
                del self._data[key]
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._data.clear()
    
    def contains(self, key: str) -> bool:
        """
        Check if a key exists and is not expired.
        
        Args:
            key: Cache key
            
        Returns:
            True if key exists and is valid
        """
        with self._lock:
            entry = self._data.get(key)
            return entry is not None and not entry.is_expired
    
    def get_or_set(self, key: str, factory: Callable[[], Any],
                   ttl: Optional[float] = None) -> Any:
        """
        Get a value or set it if not present.
        
        Args:
            key: Cache key
            factory: Function to create value if not cached
            ttl: Optional TTL override
            
        Returns:
            Cached or newly created value
        """
        value = self.get(key)
        if value is None:
            value = factory()
            self.set(key, value, ttl)
        return value
    
    def _evict_expired(self) -> int:
        """
        Remove all expired entries.
        
        Returns:
            Number of entries removed
        """
        expired_keys = [
            key for key, entry in self._data.items()
            if entry.is_expired
        ]
        
        for key in expired_keys:
            del self._data[key]
        
        return len(expired_keys)
    
    def cleanup(self) -> int:
        """
        Remove all expired entries.
        
        Returns:
            Number of entries removed
        """
        with self._lock:
            return self._evict_expired()
    
    @property
    def size(self) -> int:
        """Get number of entries in cache."""
        with self._lock:
            return len(self._data)
    
    @property
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            expired_count = sum(
                1 for entry in self._data.values()
                if entry.is_expired
            )
            return {
                'total_entries': len(self._data),
                'expired_entries': expired_count,
                'valid_entries': len(self._data) - expired_count,
                'max_size': self._max_size,
                'ttl_seconds': self._ttl
            }


# Global model cache instance
_model_cache: Optional[Cache] = None


def get_model_cache(ttl_seconds: float = 60.0) -> Cache:
    """
    Get the global model cache instance.
    
    Args:
        ttl_seconds: TTL for cache entries
        
    Returns:
        Cache instance
    """
    global _model_cache
    
    if _model_cache is None:
        _model_cache = Cache(ttl_seconds=ttl_seconds)
    
    return _model_cache


def clear_model_cache() -> None:
    """Clear the global model cache."""
    global _model_cache
    
    if _model_cache is not None:
        _model_cache.clear()
        _model_cache = None


class FileCache:
    """
    Simple file-based cache for persisting data.
    """
    
    def __init__(self, cache_dir: str = ".cache", default_ttl: int = 3600):
        """
        Initialize file cache.
        
        Args:
            cache_dir: Directory for cache files
            default_ttl: Default TTL in seconds
        """
        self.cache_dir = Path(cache_dir)
        self.default_ttl = default_ttl
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_path(self, key: str) -> Path:
        """Get cache file path for a key."""
        # Create a safe filename from the key
        safe_key = "".join(
            c if c.isalnum() or c in ('-', '_', '.') else '_'
            for c in key
        )
        return self.cache_dir / f"{safe_key}.json"
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        Set a value in the file cache.
        
        Args:
            key: Cache key
            value: Value to cache (must be JSON serializable)
            ttl: TTL in seconds
        """
        path = self._get_path(key)
        ttl = ttl or self.default_ttl
        
        data = {
            'value': value,
            'expires_at': time.time() + ttl,
            'created_at': time.time()
        }
        
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f)
        except Exception as e:
            print(f"Error writing cache file: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a value from the file cache.
        
        Args:
            key: Cache key
            default: Default value if not found or expired
            
        Returns:
            Cached value or default
        """
        path = self._get_path(key)
        
        if not path.exists():
            return default
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if time.time() > data.get('expires_at', 0):
                path.unlink()
                return default
            
            return data.get('value', default)
            
        except Exception as e:
            print(f"Error reading cache file: {e}")
            return default
    
    def delete(self, key: str) -> bool:
        """
        Delete a cache entry.
        
        Args:
            key: Cache key
            
        Returns:
            True if deleted, False otherwise
        """
        path = self._get_path(key)
        
        if path.exists():
            path.unlink()
            return True
        return False
    
    def clear(self) -> None:
        """Clear all cache files."""
        if self.cache_dir.exists():
            for path in self.cache_dir.glob("*.json"):
                try:
                    path.unlink()
                except Exception:
                    pass
    
    def cleanup(self) -> int:
        """
        Remove all expired cache files.
        
        Returns:
            Number of files removed
        """
        count = 0
        
        if self.cache_dir.exists():
            for path in self.cache_dir.glob("*.json"):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    if time.time() > data.get('expires_at', 0):
                        path.unlink()
                        count += 1
                except Exception:
                    # If we can't read it, assume it's valid
                    pass
        
        return count


# Global file cache instance
_file_cache: Optional[FileCache] = None


def get_file_cache() -> FileCache:
    """Get the global file cache instance."""
    global _file_cache
    
    if _file_cache is None:
        _file_cache = FileCache()
    
    return _file_cache


def cached_model_list(ttl_seconds: float = 60.0):
    """
    Decorator for caching model list results.
    
    Example:
        @cached_model_list(ttl=120)
        def get_models(provider_name, base_url, api_key):
            # Fetch models from provider
            return models
    """
    cache = get_model_cache(ttl_seconds)
    
    def decorator(func: Callable) -> Callable:
        def wrapper(provider_name: str, base_url: str, api_key: str, 
                    force_refresh: bool = False):
            # Create cache key from parameters
            key = f"models:{provider_name}:{base_url}:{api_key}"
            
            if not force_refresh:
                cached = cache.get(key)
                if cached is not None:
                    return cached
            
            # Fetch fresh data
            result = func(provider_name, base_url, api_key)
            
            # Cache the result
            cache.set(key, result, ttl_seconds)
            
            return result
        
        return wrapper
    return decorator

