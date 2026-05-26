"""Слой интерпретации (XAI): целевые функции, методы CAM, маршрутизация FPN."""

from explainers.base import (
    BaseExplainer,
    BaseTarget,
    detection_to_target_bbox,
    select_best_anchor_indices_iou,
)
from explainers.cam_methods import (
    EigenCAMExplainer,
    GradCAMExplainer,
    GradCAMPlusPlusExplainer,
)
from explainers.fpn_router import (
    FPNRoutingStrategy,
    select_fpn_level,
    select_target_layer,
)
from explainers.targets import (
    AnchorBasedYOLOTarget,
    AnchorFreeYOLOTarget,
    make_target,
)

__all__ = [
    # base
    "BaseExplainer",
    "BaseTarget",
    "detection_to_target_bbox",
    "select_best_anchor_indices_iou",
    # cam methods
    "EigenCAMExplainer",
    "GradCAMExplainer",
    "GradCAMPlusPlusExplainer",
    # fpn router
    "FPNRoutingStrategy",
    "select_fpn_level",
    "select_target_layer",
    # targets
    "AnchorBasedYOLOTarget",
    "AnchorFreeYOLOTarget",
    "make_target",
]
