"""
Реализация детектора для anchor-free семейства YOLO (на текущий момент - v8 и v11).

Архитектурные особенности семейства, существенные для XAI:
    * отсутствие якорных рамок: координаты предсказываются непосредственно
      для каждой ячейки сетки;
    * отсутствие отдельного канала уверенности objectness:
      classification score объединяет уверенность в наличии объекта
      и его принадлежности к классу;
    * формат выхода головы детектора: ``[B, 4 + nc, num_anchors]``,
      где ``4 = (cx, cy, w, h)``.

Из этих особенностей следует, что целевая функция XAI-методов для данного
семейства имеет вид S = P_class - формула упрощается, так как канал
P_obj отсутствует.

Один и тот же класс используется для версий v8 и v11, поскольку формат
выхода и принципы декодирования у них идентичны; различия лежат в
устройстве внутренних блоков (C2f vs C3k2), что не затрагивает интерфейс.
"""

from __future__ import annotations

from typing import Optional

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from core.exceptions import (
    InferenceError,
    ModelLoadError,
    UnsupportedArchitectureError,
)
from detectors.base import ArchitectureFamily, BaseDetector, Detection, normalize_version


class YOLOAnchorFreeDetector(BaseDetector):
    """Детектор для YOLO-семейств без якорных рамок и без явного objectness."""

    SUPPORTED_VERSIONS = ("v8", "v11")
    """Кортеж поддерживаемых версий. При появлении совместимых версий
    (v9, v10, будущий v12) - расширяется без изменения логики класса."""

    def __init__(
        self,
        version: str = "v8",
        weights_path: Optional[str] = None,
        target_size: int = 640,
        device: Optional[str] = None,
    ):
        """Инициализирует детектор YOLO семейства anchor-free.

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
                f"YOLOAnchorFreeDetector. Поддерживаются: "
                f"{self.SUPPORTED_VERSIONS}."
            )
        self.version = version
        super().__init__(weights_path=weights_path, target_size=target_size, device=device)

    def _load_model(self) -> None:
        """Загружает веса YOLOv8/v11 через библиотеку ultralytics.

        Применяется приём с прогоном фиктивного входа: при первом forward-проходе
        с включёнными градиентами сеть материализует свои внутренние тензоры
        (страйды, сетки координат) как обычные тензоры. Без этого
        pytorch-grad-cam не сможет построить корректный вычислительный граф.

        Raises:
            ModelLoadError: при невозможности загрузить веса.
        """
        torch.serialization.add_safe_globals([DetectionModel])

        path = self.weights_path or f"yolo{self.version}n.pt"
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
        return ArchitectureFamily.ANCHOR_FREE

    def get_cam_layers(self) -> dict[str, torch.nn.Module]:
        """Возвращает свёрточные блоки, пригодные для извлечения карт
        активаций.

        Поддерживаемые типы блоков:
            * Conv - элементарный свёрточный блок;
            * C2f - основной строительный блок backbone в YOLOv8;
            * C3k2 - модернизированный аналог C2f в YOLOv11;
            * SPPF - блок пространственного пирамидного пулинга.

        Список блоков расширяется при добавлении новых версий.
        """
        target_block_names = ("Conv", "C2f", "C3k2", "SPPF")
        layers: dict[str, torch.nn.Module] = {}
        for idx, layer in enumerate(self.cam_model.model):
            cls_name = layer.__class__.__name__
            if any(name in cls_name for name in target_block_names):
                layers[f"{idx}: {cls_name}"] = layer
        return layers

    def get_fpn_levels(self) -> dict[str, torch.nn.Module]:
        """Возвращает уровни пирамиды признаков FPN.

        В стандартных архитектурах YOLOv8 и YOLOv11 уровни P3/P4/P5
        соответствуют выходам слоёв перед детектирующей головой Detect.
        Индексы стабильны для всех вариантов размера (n/s/m/l/x).

        Note:
            Для кастомных моделей с изменённой структурой возвращаемые
            индексы могут не соответствовать реальным уровням FPN.
            Это ограничение документировано в разделе тестирования РПЗ.
        """
        # Для YOLOv8/v11 в стандартной head-секции:
        # P3 - выход слоя 15,
        # P4 - выход слоя 18,
        # P5 - выход слоя 21.
        fpn_indices = {"P3": 15, "P4": 18, "P5": 21}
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
