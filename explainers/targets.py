"""
Конкретные целевые функции для двух архитектурных семейств YOLO.

Иерархия:

    BaseTarget (abstract, в base.py)
    │
    ├── AnchorBasedYOLOTarget (для v5)
    │   ├── режим "global"  - сумма (P_obj * P_class) по всем якорям
    │   └── режим "local"   - агрегация по top-K якорям с учётом IoU
    │
    └── AnchorFreeYOLOTarget (для v8, v11)
        ├── режим "global"  - сумма P_class по всем якорям
        └── режим "local"   - агрегация по top-K якорям с учётом IoU

Различие между семействами проходит по формуле уверенности:
    * anchor-based: S = P_obj * P_class;
    * anchor-free: S = P_class (objectness отсутствует в выходе сети).

Различие между режимами проходит по тому, какие якоря учитываются:
    * global - все, ответ показывает где модель в принципе видит класс;
    * local - только якоря, ответственные за конкретное предсказание.
"""

from __future__ import annotations

from typing import Optional

import torch

from explainers.base import BaseTarget, select_best_anchor_indices_iou


# ---------------------------------------------------------------------------
# Anchor-based семейство (YOLOv5)
# ---------------------------------------------------------------------------

class AnchorBasedYOLOTarget(BaseTarget):
    """Целевая функция для YOLOv5 (anchor-based, с явным objectness).

    Формат выхода сети: ``[B, num_anchors, 5 + nc]``, где
        * индекс 4 - значение objectness (P_obj);
        * индексы 5..5+nc-1 - вероятности классов (P_class).

    Формула целевой функции:
        S = P_obj * P_class[c]

    Эта формула напрямую соответствует определению уверенности модели в
    наличии объекта класса c в данной точке сетки (см. НИР, п. 1.1).
    """

    def __init__(
        self,
        class_id: int,
        target_bbox: Optional[tuple[int, int, int, int]] = None,
        top_k: int = 5,
    ):
        """Инициализирует целевую функцию.

        Args:
            class_id: целочисленный идентификатор целевого класса.
            target_bbox: координаты целевой рамки (x1, y1, x2, y2).
                Если задана - функция работает в локальном режиме
                (агрегация по якорям, лучше всего совпадающим с рамкой).
                Если None - в глобальном режиме (агрегация по всем якорям).
            top_k: число лучших якорей для агрегации в локальном режиме.
                В глобальном режиме параметр игнорируется.
        """
        self.class_id = class_id
        self.target_bbox = target_bbox
        self.top_k = top_k

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        """Вычисляет скаляр уверенности для обратного распространения.

        Args:
            model_output: выход головы YOLOv5 формы [B, num_anchors, 5+nc]
                либо tuple/list, первый элемент которого имеет такую форму.
        """
        if isinstance(model_output, (list, tuple)):
            model_output = model_output[0]

        # output[batch=0, anchor=:, channel=:]
        # objectness   = output[0, :, 4]
        # class scores = output[0, :, 5:]
        obj_scores = model_output[0, :, 4]
        class_scores = model_output[0, :, 5 + self.class_id]
        confidence = obj_scores * class_scores

        if self.target_bbox is None:
            # Глобальный режим: где в принципе модель видит этот класс
            return confidence.sum()

        # Локальный режим: топ-K якорей по IoU с целевой рамкой
        # Координаты в YOLOv5 при инференсе - (cx, cy, w, h) в пикселях
        cx = model_output[0, :, 0]
        cy = model_output[0, :, 1]
        w = model_output[0, :, 2]
        h = model_output[0, :, 3]
        pred_boxes_xyxy = torch.stack([
            cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        ], dim=0)

        indices = select_best_anchor_indices_iou(
            pred_boxes_xyxy, self.target_bbox, top_k=self.top_k
        )
        # Сумма confidence по топ-K якорям. Здесь градиент течёт через
        # confidence[indices] - тензор, элементы которого получены
        # дифференцируемой индексацией исходного выхода сети.
        return confidence[indices].sum()


# ---------------------------------------------------------------------------
# Anchor-free семейство (YOLOv8, YOLOv11)
# ---------------------------------------------------------------------------

class AnchorFreeYOLOTarget(BaseTarget):
    """Целевая функция для YOLOv8 / v11 (anchor-free, без objectness).

    Формат выхода сети: ``[B, 4 + nc, num_anchors]``, где
        * индексы 0..3 - координаты (cx, cy, w, h);
        * индексы 4..4+nc-1 - оценки классов.

    В anchor-free архитектурах objectness как отдельный канал отсутствует.
    Уверенность сети в классе уже включает в себя уверенность в наличии
    объекта, поэтому формула целевой функции упрощается:
        S = P_class[c]

    Это математически согласовано с пояснением в НИР, п. 1.1: формула
    `S = P_obj * P_class` записана для общего случая, но для anchor-free
    она вырождается за счёт отсутствия P_obj.
    """

    def __init__(
        self,
        class_id: int,
        target_bbox: Optional[tuple[int, int, int, int]] = None,
        top_k: int = 5,
    ):
        """См. документацию :class:`AnchorBasedYOLOTarget`."""
        self.class_id = class_id
        self.target_bbox = target_bbox
        self.top_k = top_k

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        if isinstance(model_output, (list, tuple)):
            model_output = model_output[0]

        # В anchor-free выходе оси переставлены относительно anchor-based:
        # output[batch=0, channel=:, anchor=:]
        # class scores = output[0, 4 + class_id, :]
        class_scores = model_output[0, 4 + self.class_id, :]

        if self.target_bbox is None:
            return class_scores.sum()

        # Координаты декодированы и расположены в каналах 0..3
        cx = model_output[0, 0, :]
        cy = model_output[0, 1, :]
        w = model_output[0, 2, :]
        h = model_output[0, 3, :]
        pred_boxes_xyxy = torch.stack([
            cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        ], dim=0)

        indices = select_best_anchor_indices_iou(
            pred_boxes_xyxy, self.target_bbox, top_k=self.top_k
        )
        return class_scores[indices].sum()


# ---------------------------------------------------------------------------
# Фабрика - выбор целевой функции по архитектурному семейству
# ---------------------------------------------------------------------------

def make_target(
    family: "ArchitectureFamily",  # forward-ref на enum из detectors.base
    class_id: int,
    target_bbox: Optional[tuple[int, int, int, int]] = None,
    top_k: int = 5,
) -> BaseTarget:
    """Создаёт подходящую целевую функцию для указанного семейства.

    Это фабричная функция: XAI-фасад использует её, чтобы выбрать
    реализацию целевой функции исходя из того, какой детектор передан
    пользователем. Так UI-слой не должен ничего знать про различие
    между anchor-based и anchor-free.

    Args:
        family: значение перечисления ArchitectureFamily,
            обычно полученное вызовом ``detector.get_architecture_family()``.
        class_id: целочисленный идентификатор класса.
        target_bbox: координаты рамки для локального режима или None
            для глобального.
        top_k: число лучших якорей в локальном режиме.

    Raises:
        ValueError: если значение family не соответствует ни одному
            из поддерживаемых семейств.
    """
    # Импорт внутри функции, чтобы избежать циклической зависимости
    # модулей detectors.base <-> explainers.targets на уровне модуля.
    from detectors.base import ArchitectureFamily

    if family is ArchitectureFamily.ANCHOR_BASED:
        return AnchorBasedYOLOTarget(class_id, target_bbox, top_k)
    if family is ArchitectureFamily.ANCHOR_FREE:
        return AnchorFreeYOLOTarget(class_id, target_bbox, top_k)
    raise ValueError(f"Неизвестное архитектурное семейство: {family!r}")
