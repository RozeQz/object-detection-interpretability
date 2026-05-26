"""
Общие фикстуры для тестов.

Pytest автоматически подхватывает фикстуры из conftest.py всеми тестами в
текущей и вложенных директориях. Это позволяет избежать дублирования
типовых тестовых данных (изображения, рамки, словари классов).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Добавляем корень проекта в sys.path, чтобы тесты могли импортировать
# пакеты приложения как абсолютные модули (detectors, explainers и т. д.)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ----- Тестовые данные -----

@pytest.fixture
def sample_image_uint8() -> np.ndarray:
    """Случайное RGB-изображение 640x640 в формате uint8."""
    rng = np.random.default_rng(seed=42)
    return rng.integers(0, 255, size=(640, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_float32() -> np.ndarray:
    """Случайное RGB-изображение 640x640 в формате float32, [0, 1]."""
    rng = np.random.default_rng(seed=42)
    return rng.random(size=(640, 640, 3), dtype=np.float32)


@pytest.fixture
def sample_heatmap() -> np.ndarray:
    """Случайная тепловая карта 640x640 в формате float32, [0, 1]."""
    rng = np.random.default_rng(seed=43)
    return rng.random(size=(640, 640), dtype=np.float32)


@pytest.fixture
def coco_class_names() -> dict[int, str]:
    """Сокращённый словарь классов COCO для тестов валидации."""
    return {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        16: "dog",
    }


@pytest.fixture
def sample_bbox() -> tuple[int, int, int, int]:
    """Тестовая рамка в формате (x1, y1, x2, y2)."""
    return (100, 100, 300, 280)


@pytest.fixture
def sample_detection(sample_bbox):
    """Объект Detection с осмысленными значениями для тестов."""
    from detectors.base import Detection
    return Detection(
        bbox=sample_bbox,
        class_id=0,
        class_name="person",
        confidence=0.87,
    )
