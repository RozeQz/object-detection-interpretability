"""
Реализация детектора для anchor-based семейства YOLO (на текущий момент - v5).

Архитектурные особенности семейства, существенные для XAI:
    * якорные рамки фиксированных размеров на каждом уровне FPN;
    * наличие отдельного канала уверенности в наличии объекта (objectness);
    * формат выхода головы детектора: ``[B, num_anchors, 5 + nc]``,
      где ``5 = (cx, cy, w, h, P_obj)``.

Из этих особенностей следует, что целевая функция XAI-методов для данного
семейства имеет вид S = P_obj * P_class.
"""

from __future__ import annotations

from typing import Optional

import torch
from ultralytics import YOLO

from core.exceptions import (
    InferenceError,
    ModelLoadError,
    UnsupportedArchitectureError,
)
from detectors.base import ArchitectureFamily, BaseDetector, Detection, normalize_version


class YOLOAnchorBasedDetector(BaseDetector):
    """Детектор для YOLO-семейств с якорными рамками и явным objectness."""

    SUPPORTED_VERSIONS = ("v5",)
    """Кортеж поддерживаемых версий. При появлении совместимых версий
    (теоретически v3, v4) - расширяется без изменения логики класса."""

    def __init__(
        self,
        version: str = "v5",
        weights_path: Optional[str] = None,
        target_size: int = 640,
        device: Optional[str] = None,
    ):
        """Инициализирует детектор YOLO семейства anchor-based.

        Args:
            version: версия архитектуры. Должна входить в
                :attr:`SUPPORTED_VERSIONS`.
            weights_path: путь к пользовательским весам или None для
                загрузки стандартных весов nano-варианта.
            target_size: размер входа сети.
            device: вычислительное устройство.

        Raises:
            UnsupportedArchitectureError: если ``version`` не поддерживается.
        """
        try:
            version = normalize_version(version)
        except ValueError as exc:
            raise UnsupportedArchitectureError(str(exc)) from exc

        if version not in self.SUPPORTED_VERSIONS:
            raise UnsupportedArchitectureError(
                f"Версия '{version}' не поддерживается классом "
                f"YOLOAnchorBasedDetector. Поддерживаются: "
                f"{self.SUPPORTED_VERSIONS}."
            )
        self.version = version
        super().__init__(weights_path=weights_path, target_size=target_size, device=device)

    def _load_model(self) -> None:
        """Загружает веса YOLOv5 через библиотеку ultralytics.

        Применяется тот же приём с прогоном фиктивного входа, что и в
        anchor-free варианте: внутренние тензоры сети (якоря, страйды)
        материализуются как обычные тензоры и становятся доступны для
        обратного распространения градиента в XAI-методах.

        Raises:
            ModelLoadError: при невозможности загрузить веса.
        """
        path = self.weights_path or f"yolo{self.version}su.pt"
        try:
            self.model = YOLO(path).to(self.device)
        except Exception as exc:
            raise ModelLoadError(
                f"Не удалось загрузить веса '{path}': {exc}"
            ) from exc

        self.cam_model = self.model.model.to(self.device)
        self.class_names = dict(self.model.names)

        self.cam_model.eval()
        dummy = torch.zeros(1, 3, self.target_size, self.target_size, device=self.device)
        with torch.enable_grad():
            _ = self.cam_model(dummy)

    def get_architecture_family(self) -> ArchitectureFamily:
        return ArchitectureFamily.ANCHOR_BASED

    def get_cam_layers(self) -> dict[str, torch.nn.Module]:
        """Возвращает свёрточные блоки YOLOv5, пригодные для извлечения карт
        активаций.

        В архитектуре v5 ключевыми являются блоки Conv, C3 и SPPF.
        Блок C3 - аналог C2f из новых версий, основной строительный
        блок backbone.
        """
        target_block_names = ("Conv", "C3", "SPPF")
        layers: dict[str, torch.nn.Module] = {}
        for idx, layer in enumerate(self.cam_model.model):
            cls_name = layer.__class__.__name__
            if any(name in cls_name for name in target_block_names):
                layers[f"{idx}: {cls_name}"] = layer
        return layers

    def get_fpn_levels(self) -> dict[str, torch.nn.Module]:
        """Возвращает уровни пирамиды признаков FPN для YOLOv5.

        В стандартной архитектуре v5 уровни P3/P4/P5 формируются на
        выходах слоёв с индексами 17, 20, 23 соответственно (после
        нисходящего пути PANet). Эти индексы стабильны для архитектур
        YOLOv5 nano/small/medium/large.

        Если пользователь загрузил кастомную модель с изменённой структурой,
        возвращаемые индексы могут не соответствовать реальным уровням FPN.
        Это ограничение документировано в разделе тестирования РПЗ.
        """
        # Для YOLOv5: индексы выходов P3, P4, P5 в self.cam_model.model.
        # Источник: yolov5/models/yolov5s.yaml (head section).
        fpn_indices = {"P3": 17, "P4": 20, "P5": 23}
        seq = self.cam_model.model
        return {
            level: seq[idx]
            for level, idx in fpn_indices.items()
            if idx < len(seq)
        }

    def detect(self, image, conf_threshold: float = 0.25) -> list[Detection]:
        """Выполняет инференс и возвращает список обнаруженных объектов."""
        try:
            with torch.no_grad():
                results = self.model.predict(
                    source=image, conf=conf_threshold, verbose=False
                )
        except Exception as exc:
            raise InferenceError(f"Ошибка инференса: {exc}") from exc

        detections: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                detections.append(
                    Detection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        class_id=cls_id,
                        class_name=self.class_names.get(cls_id, str(cls_id)),
                        confidence=float(box.conf[0]),
                    )
                )
        return detections
