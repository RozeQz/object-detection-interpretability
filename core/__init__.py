"""Ядро системы: общие типы, исключения и сервисные модули."""

from core.exceptions import (
    DetectorError,
    ExplainerError,
    GenerationError,
    GenerationTimeoutError,
    InferenceError,
    InvalidImageError,
    InvalidParameterError,
    InvalidWeightsError,
    ModelLoadError,
    TargetLayerError,
    UnsupportedArchitectureError,
    UnsupportedMethodError,
    ValidationError,
    XAISystemError,
)
from core.monitor import (
    PerformanceMetrics,
    PerformanceMonitor,
    timeout_context,
)
from core.validators import (
    validate_alpha,
    validate_class_id,
    validate_confidence_threshold,
    validate_image,
    validate_weights_file,
)

__all__ = [
    # exceptions
    "DetectorError",
    "ExplainerError",
    "GenerationError",
    "GenerationTimeoutError",
    "InferenceError",
    "InvalidImageError",
    "InvalidParameterError",
    "InvalidWeightsError",
    "ModelLoadError",
    "TargetLayerError",
    "UnsupportedArchitectureError",
    "UnsupportedMethodError",
    "ValidationError",
    "XAISystemError",
    # monitor
    "PerformanceMetrics",
    "PerformanceMonitor",
    "timeout_context",
    # validators
    "validate_alpha",
    "validate_class_id",
    "validate_confidence_threshold",
    "validate_image",
    "validate_weights_file",
]
