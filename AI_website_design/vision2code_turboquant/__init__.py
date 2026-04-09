"""
Vision-to-Code Transformer with TurboQuant Optimization
"""

__version__ = "0.1.0"
__author__ = "ML Architect"

from .turboquant import TurboLinear, TurboAttention
from .model import VisionEncoder, CodeDecoder, ImageToCodeTransformer

__all__ = ["TurboLinear", "TurboAttention", "VisionEncoder", "CodeDecoder", "ImageToCodeTransformer"]