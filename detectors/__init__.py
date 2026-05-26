"""Слой детекторов: абстрактный интерфейс и реализации для семейств YOLO."""

from detectors.base import ArchitectureFamily, BaseDetector, Detection
from detectors.yolo_anchor_based import YOLOAnchorBasedDetector
from detectors.yolo_anchor_free import YOLOAnchorFreeDetector

__all__ = [
    "ArchitectureFamily",
    "BaseDetector",
    "Detection",
    "YOLOAnchorBasedDetector",
    "YOLOAnchorFreeDetector",
]
