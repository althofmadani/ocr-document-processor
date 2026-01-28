"""
Apple Silicon Metal GPU Utilities

Detection and optimization for Apple Silicon (M1/M2/M3).
Metal GPU acceleration is automatically handled by LM Studio and Ollama.
"""

import platform
import os
import sys
from typing import Dict, Optional
from logging_config import get_logger

logger = get_logger(__name__)


class MetalGPUConfig:
    """Detection and configuration for Apple Silicon Metal GPU."""
    
    @staticmethod
    def detect_apple_silicon() -> Dict[str, any]:
        """Detect Apple Silicon architecture and GPU."""
        result = {
            'is_apple_silicon': False,
            'processor': platform.processor(),
            'architecture': platform.machine(),
            'python_build': platform.python_implementation(),
            'platform': platform.platform(),
        }
        
        processor = platform.processor()
        machine = platform.machine()
        
        is_arm = processor in ['arm', 'arm64'] or machine in ['arm64']
        is_apple = 'Apple' in platform.platform() or sys.platform == 'darwin'
        
        result['is_apple_silicon'] = is_arm and is_apple
        
        return result
    
    @staticmethod
    def get_memory_info() -> Dict[str, any]:
        """Get memory information."""
        try:
            import psutil
            mem = psutil.virtual_memory()
            return {
                'total_gb': mem.total / (1024**3),
                'available_gb': mem.available / (1024**3),
                'used_gb': mem.used / (1024**3),
                'percent_used': mem.percent,
            }
        except ImportError:
            logger.warning("psutil not installed. Memory info unavailable.")
            return {}
    
    @staticmethod
    def get_recommended_settings(total_memory_gb: int) -> Dict[str, any]:
        """Get recommended settings based on available memory."""
        if total_memory_gb < 8:
            return {
                'ollama_gpu_layers': 10,
                'max_workers': 1,
                'image_quality': 65,
                'recommended_model': 'qwen2.5-vl:7b-q4_K_M',
                'note': 'Limited memory - use quantized models'
            }
        elif total_memory_gb < 16:
            return {
                'ollama_gpu_layers': 30,
                'max_workers': 1,
                'image_quality': 70,
                'recommended_model': 'qwen2.5-vl:7b-q4_K_M',
                'note': 'Standard M1 - quantized models recommended'
            }
        elif total_memory_gb < 32:
            return {
                'ollama_gpu_layers': 50,
                'max_workers': 2,
                'image_quality': 75,
                'recommended_model': 'qwen2.5-vl:7b-q5_K_M',
                'note': 'M1 Pro or high-end M1 - can use higher quality'
            }
        else:
            return {
                'ollama_gpu_layers': 80,
                'max_workers': 4,
                'image_quality': 80,
                'recommended_model': 'qwen2.5-vl:7b-q5_K_S',
                'note': 'M1 Max or M2/M3 - full capabilities available'
            }
    
    @staticmethod
    def print_diagnostics() -> None:
        """Print diagnostic information."""
        print("\n" + "="*60)
        print("APPLE SILICON / METAL GPU DIAGNOSTICS")
        print("="*60)
        
        detection = MetalGPUConfig.detect_apple_silicon()
        print(f"\n[Architecture Detection]")
        print(f"  Is Apple Silicon:  {detection['is_apple_silicon']}")
        print(f"  Processor:         {detection['processor']}")
        print(f"  Architecture:      {detection['architecture']}")
        print(f"  Platform:          {detection['platform']}")
        
        mem_info = MetalGPUConfig.get_memory_info()
        if mem_info:
            print(f"\n[Memory]")
            print(f"  Total:             {mem_info['total_gb']:.1f} GB")
            print(f"  Available:         {mem_info['available_gb']:.1f} GB")
            print(f"  Used:              {mem_info['used_gb']:.1f} GB ({mem_info['percent_used']:.0f}%)")
            
            recommendations = MetalGPUConfig.get_recommended_settings(mem_info['total_gb'])
            print(f"\n[Recommended Settings]")
            print(f"  Ollama GPU Layers: {recommendations['ollama_gpu_layers']}")
            print(f"  Max Workers:       {recommendations['max_workers']}")
            print(f"  Image Quality:     {recommendations['image_quality']}")
            print(f"  Model:             {recommendations['recommended_model']}")
            print(f"  Note:              {recommendations['note']}")
        
        print(f"\n[Environment Variables]")
        print(f"  OMP_NUM_THREADS:   {os.environ.get('OMP_NUM_THREADS', 'not set')}")
        print(f"  MALLOC_TRIM_THRESHOLD_: {os.environ.get('MALLOC_TRIM_THRESHOLD_', 'not set')}")
        
        print("\n" + "="*60 + "\n")


def setup_metal_environment() -> None:
    """Configure environment variables for Metal GPU usage."""
    if 'OMP_NUM_THREADS' not in os.environ:
        os.environ['OMP_NUM_THREADS'] = '4'
        logger.info("Set OMP_NUM_THREADS=4 (configure in .env for your Mac)")
    
    if 'MALLOC_TRIM_THRESHOLD_' not in os.environ:
        os.environ['MALLOC_TRIM_THRESHOLD_'] = '-1'
        logger.info("Unified memory optimization enabled")


if __name__ == '__main__':
    MetalGPUConfig.print_diagnostics()

