"""
Базовые типы и абстрактный интерфейс детектора объектов.

Модуль определяет:
    * Detection - типизированную структуру результата детекции;
    * ArchitectureFamily - перечисление архитектурных семейств YOLO,
      определяющее способ построения целевой функции для XAI;
    * BaseDetector - абстрактный класс, задающий контракт для всех
      конкретных реализаций детекторов.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import torch


_VERSION_PATTERN = re.compile(r"^(?:yolo)?v?(\d+)$", re.IGNORECASE)


def normalize_version(raw: str) -> str:
    """Приводит произвольное обозначение версии к канонической форме 'v<N>'.

    Поддерживает входы: 'v8', 'V8', '8', 'yolov8', 'YOLOv8', 'YOLO8'.

    Raises:
        ValueError: если строка не распознана как обозначение версии YOLO.
    """
    match = _VERSION_PATTERN.match(raw.strip())
    if not match:
        raise ValueError(f"Не удаётся распознать версию YOLO в строке '{raw}'.")
    return f"v{match.group(1)}"


class ArchitectureFamily(str, Enum):
    """
    Архитектурное семейство детектора.

    Семейство определяет:
        * формат выходного тензора головы детектора;
        * наличие или отсутствие отдельного канала уверенности (objectness);
        * формулу целевой функции для методов градиентной интерпретации.

    Граница между семействами проведена по архитектурному признаку, а не по
    номеру версии: см. п. <будет указан раздел РПЗ> расчётно-пояснительной
    записки.
    """

    ANCHOR_BASED = "anchor_based"
    """YOLO-детекторы с якорными рамками и явным objectness-каналом
    (YOLOv3 / v4 / v5). Формат выхода: ``[B, num_anchors, 5 + nc]``,
    где ``5 = (cx, cy, w, h, P_obj)``."""

    ANCHOR_FREE = "anchor_free"
    """YOLO-детекторы без якорных рамок и без явного objectness-канала
    (YOLOv8 / v9 / v10 / v11). Формат выхода: ``[B, 4 + nc, num_anchors]``,
    где ``4 = (cx, cy, w, h)``."""


@dataclass(frozen=True)
class Detection:
    """Один объект, обнаруженный детектором на изображении.

    Используется как унифицированный формат обмена данными между слоем
    детектора, слоем XAI и слоем визуализации.

    Атрибуты:
        bbox: координаты ограничивающей рамки в формате (x1, y1, x2, y2)
            в пикселях входного тензора сети (обычно 640x640).
        class_id: целочисленный идентификатор класса.
        class_name: человекочитаемое имя класса.
        confidence: уверенность модели в предсказании, [0.0, 1.0].
    """

    bbox: tuple[int, int, int, int]
    class_id: int
    class_name: str
    confidence: float


class BaseDetector(ABC):
    """Абстрактный базовый класс для всех поддерживаемых детекторов.

    Подклассы обязаны реализовать загрузку модели, инференс и интроспекцию
    структуры (для нужд XAI-слоя). Конкретные подклассы:
        * :class:`detectors.yolo_anchor_based.YOLOAnchorBasedDetector` - YOLOv5;
        * :class:`detectors.yolo_anchor_free.YOLOAnchorFreeDetector` - YOLOv8 и YOLOv11.

    Архитектурный контракт:
        Детектор предоставляет два уровня доступа к модели:

        * ``self.model`` - высокоуровневая обёртка для удобного инференса;
        * ``self.cam_model`` - низкоуровневый ``torch.nn.Module`` для построения
          вычислительного графа методами интерпретации.

        Такое разделение необходимо потому, что pytorch-grad-cam требует
        прямого доступа к графу вычислений, а большинство production-обёрток
        (Ultralytics, torchvision detection) такой доступ скрывают.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        target_size: int = 640,
        device: Optional[str] = None,
    ):
        """Инициализирует детектор и загружает веса модели.

        Args:
            weights_path: путь к файлу весов (.pt). Если None - загружаются
                стандартные предобученные веса для выбранной версии.
            target_size: размер квадратного входа сети, в пикселях.
                Стандартное значение для семейства YOLO - 640.
            device: вычислительное устройство ("cuda", "cpu" или None).
                При None выбирается автоматически: cuda при наличии,
                иначе cpu.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = weights_path
        self.target_size = target_size
        self.model = None
        self.cam_model: Optional[torch.nn.Module] = None
        self.class_names: dict[int, str] = {}
        self._load_model()

    # ----- Контракт, обязательный для подклассов -----

    @abstractmethod
    def _load_model(self) -> None:
        """Загружает веса и инициализирует ``self.model``, ``self.cam_model``
        и ``self.class_names``. Вызывается из конструктора."""

    @abstractmethod
    def get_architecture_family(self) -> ArchitectureFamily:
        """Возвращает архитектурное семейство (anchor-based / anchor-free).

        XAI-слой использует это значение для выбора подходящей целевой
        функции - конкретно, для решения, нужно ли учитывать канал
        objectness в формуле уверенности.
        """

    @abstractmethod
    def get_cam_layers(self) -> dict[str, torch.nn.Module]:
        """Возвращает словарь слоёв сети, пригодных для извлечения активаций.

        Ключ - человекочитаемое имя для отображения в UI; значение -
        ссылка на сам слой (``torch.nn.Module``).

        Возвращаемые слои - обычно последние свёрточные блоки тела
        (backbone) и шеи (neck) сети, где признаки сохраняют пространственную
        информацию, но уже обладают высокой семантической плотностью.
        """

    @abstractmethod
    def get_fpn_levels(self) -> dict[str, torch.nn.Module]:
        """Возвращает слои, соответствующие уровням пирамиды признаков (FPN).

        Используется модулем динамической маршрутизации XAI-слоя для выбора
        уровня пирамиды, соответствующего размеру конкретного предсказания
        (см. п. 1.4 научно-исследовательской работы).

        Ключи - канонические обозначения уровней (например, "P3", "P4", "P5").
        Значения - ссылки на соответствующие слои сети.
        """

    @abstractmethod
    def detect(self, image, conf_threshold: float = 0.25) -> list[Detection]:
        """Выполняет инференс и возвращает список обнаруженных объектов.

        Args:
            image: входное изображение (PIL.Image, numpy-массив или
                torch.Tensor - поддерживается всё, что принимает ``self.model``).
            conf_threshold: порог уверенности для отсечения предсказаний.

        Returns:
            Список объектов :class:`Detection`. Может быть пустым,
            если на изображении не обнаружено ни одного объекта,
            прошедшего порог уверенности.
        """

    # ----- Готовые служебные методы -----

    def get_class_id(self, class_name: str) -> int:
        """Возвращает идентификатор класса по его имени.

        Raises:
            KeyError: если имя класса не найдено в словаре модели.
        """
        for cls_id, name in self.class_names.items():
            if name == class_name:
                return cls_id
        raise KeyError(f"Класс '{class_name}' не найден в модели.")
