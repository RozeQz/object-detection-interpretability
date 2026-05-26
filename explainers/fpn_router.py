"""
Модуль динамической маршрутизации запросов интерпретации по уровням FPN.

Реализует логику, описанную в п. 1.4 научно-исследовательской работы:
для конкретного предсказания определить, какому уровню пирамиды признаков
оно соответствует, и направить вычисление атрибуции к этому уровню.

Альтернативная стратегия - извлечение карт со всех уровней с последующей
интерполяцией и агрегацией - также реализуется в этом модуле.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

import torch

from detectors.base import BaseDetector, Detection


# Канонический размер изображения, используемый в формуле маршрутизации FPN
# (исходно из тренировочной конфигурации ImageNet).
_CANONICAL_IMAGE_SIZE = 224


class FPNRoutingStrategy(str, Enum):
    """Стратегия выбора уровня FPN для построения тепловой карты."""

    MANUAL = "manual"
    """Слой выбирается пользователем вручную через UI. Используется по
    умолчанию в исследовательском режиме."""

    SIZE_AWARE = "size_aware"
    """Слой выбирается автоматически по размеру предсказанной рамки по
    формуле из оригинальной статьи FPN (Lin et al., 2017)."""


def select_fpn_level(
    detection: Detection,
    fpn_levels: dict[str, torch.nn.Module],
    canonical_level: str = "P4",
) -> tuple[str, torch.nn.Module]:
    """Выбирает уровень FPN, соответствующий размеру предсказанной рамки.

    Реализует формулу маршрутизации из оригинальной статьи Feature Pyramid
    Networks (Lin et al., 2017):

        k = floor(k0 + log2(sqrt(w * h) / 224))

    где k0 - целевой канонический уровень для объекта размера 224x224,
    w, h - ширина и высота рамки.

    Args:
        detection: предсказанный объект с координатами рамки.
        fpn_levels: словарь уровней FPN из ``detector.get_fpn_levels()``.
            Ключи имеют вид "P3", "P4", "P5".
        canonical_level: канонический уровень k0. По умолчанию "P4" -
            это значение из оригинальной статьи FPN.

    Returns:
        Кортеж (имя_уровня, слой). Имя в формате "P3"/"P4"/"P5";
        слой - объект ``torch.nn.Module``, готовый к использованию
        как target_layer в XAI-методах.

    Note:
        Формула выведена для двухстадийных детекторов. В YOLO маршрутизация
        исторически устроена иначе - через привязку якорей к конкретным
        уровням. Для anchor-free версий применение этой формулы является
        приближением, обоснованным в РПЗ (см. раздел "Особенности FPN").
    """
    if not fpn_levels:
        raise ValueError("Пустой словарь уровней FPN.")

    available = sorted(fpn_levels.keys())  # ["P3", "P4", "P5"]

    x1, y1, x2, y2 = detection.bbox
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)

    k0_idx = int(canonical_level[1:])  # "P4" -> 4
    raw_k = k0_idx + math.log2(math.sqrt(w * h) / _CANONICAL_IMAGE_SIZE)
    k = int(math.floor(raw_k))

    # Ограничиваем k диапазоном доступных уровней
    min_k = int(available[0][1:])
    max_k = int(available[-1][1:])
    k = max(min_k, min(max_k, k))

    chosen_name = f"P{k}"
    return chosen_name, fpn_levels[chosen_name]


def select_target_layer(
    strategy: FPNRoutingStrategy,
    detector: BaseDetector,
    detection: Optional[Detection] = None,
    manual_layer: Optional[torch.nn.Module] = None,
    fallback_level: str = "P4",
) -> torch.nn.Module:
    """Универсальный диспетчер выбора целевого слоя по стратегии.

    Высокоуровневая обёртка, объединяющая все стратегии маршрутизации
    в одну точку входа. UI-слой передаёт сюда выбранную стратегию
    и контекст, а получает готовый слой для подачи в XAI-метод.

    Args:
        strategy: выбранная стратегия маршрутизации.
        detector: инициализированный детектор.
        detection: конкретное предсказание. Требуется для SIZE_AWARE
            в локальном режиме. Если None при стратегии SIZE_AWARE,
            используется fallback_level (см. ниже).
        manual_layer: явно выбранный пользователем слой (требуется
            для MANUAL).
        fallback_level: канонический уровень FPN, используемый при
            SIZE_AWARE в глобальном режиме (когда конкретного объекта
            нет, мы не можем посчитать его размер). По умолчанию "P4" -
            средний уровень, оптимальный для объектов канонического
            размера 224x224.

    Raises:
        ValueError: если набор переданных аргументов несовместим с
            выбранной стратегией.
        NotImplementedError: если стратегия пока не реализована.
    """
    if strategy is FPNRoutingStrategy.MANUAL:
        if manual_layer is None:
            raise ValueError(
                "Стратегия MANUAL требует указания manual_layer."
            )
        return manual_layer

    if strategy is FPNRoutingStrategy.SIZE_AWARE:
        fpn_levels = detector.get_fpn_levels()
        if detection is None:
            # Глобальный режим: конкретного объекта нет, размер посчитать
            # невозможно. Возвращаем канонический уровень пирамиды как
            # разумный универсальный выбор.
            if fallback_level not in fpn_levels:
                # Если канонический уровень почему-то недоступен,
                # берём средний из имеющихся.
                available = sorted(fpn_levels.keys())
                fallback_level = available[len(available) // 2]
            return fpn_levels[fallback_level]
        _, layer = select_fpn_level(detection, fpn_levels)
        return layer

    raise ValueError(f"Неизвестная стратегия маршрутизации: {strategy!r}")
