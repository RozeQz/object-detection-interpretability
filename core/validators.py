"""
Валидация входных данных пользователя.

Реализует требования к надёжности из ТЗ, п. 5.2:
    * 5.2.1 - контроль вводимой информации;
    * 5.2.2 - защита от некорректных действий пользователя;
    * 5.2.3 - корректная обработка ошибок выполнения.

Каждая функция модуля при обнаружении проблемы возбуждает специализированное
исключение из иерархии :mod:`core.exceptions`. UI-слой ловит эти исключения
и показывает пользователю человекочитаемое сообщение.

Принцип "fail fast": валидация выполняется как можно раньше в цепочке
обработки, до того как тяжёлые операции (загрузка модели, инференс)
будут запущены впустую.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from core.exceptions import (
    InvalidImageError,
    InvalidParameterError,
    InvalidWeightsError,
)


# Ограничения, согласованные с ТЗ и характеристиками YOLO-семейства
MAX_IMAGE_SIDE = 4096
"""Максимальная сторона изображения в пикселях. Картинки больше будут
существенно замедлять и инференс, и генерацию XAI."""

MIN_IMAGE_SIDE = 32
"""Минимальная сторона. Меньшие изображения не дадут осмысленной FPN-карты."""

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
ALLOWED_WEIGHTS_EXTENSIONS = frozenset({".pt", ".pth"})

MAX_WEIGHTS_SIZE_BYTES = 500 * 1024 * 1024  # 500 МБ
"""Верхняя граница размера файла весов. YOLOv11x — около 110 МБ;
запас взят с учётом возможных кастомных моделей с большим числом классов."""


def validate_image(image_path: str | Path) -> Image.Image:
    """Проверяет корректность файла изображения и возвращает открытый объект.

    Args:
        image_path: путь к файлу изображения.

    Returns:
        Открытый объект :class:`PIL.Image.Image` в режиме RGB.

    Raises:
        InvalidImageError: если файл не существует, имеет неподдерживаемое
            расширение, повреждён, либо его размеры выходят за допустимые
            границы.
    """
    path = Path(image_path)

    if not path.exists():
        raise InvalidImageError(f"Файл изображения не найден: {path}")

    if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise InvalidImageError(
            f"Расширение '{path.suffix}' не поддерживается. "
            f"Допустимые форматы: {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
        )

    try:
        img = Image.open(path).convert("RGB")
    except UnidentifiedImageError as exc:
        raise InvalidImageError(
            f"Файл '{path.name}' не распознан как изображение."
        ) from exc
    except OSError as exc:
        raise InvalidImageError(
            f"Ошибка чтения файла '{path.name}': {exc}"
        ) from exc

    width, height = img.size
    if min(width, height) < MIN_IMAGE_SIDE:
        raise InvalidImageError(
            f"Изображение слишком маленькое ({width}x{height}). "
            f"Минимальная сторона: {MIN_IMAGE_SIDE} пикселей."
        )
    if max(width, height) > MAX_IMAGE_SIDE:
        raise InvalidImageError(
            f"Изображение слишком большое ({width}x{height}). "
            f"Максимальная сторона: {MAX_IMAGE_SIDE} пикселей."
        )

    return img


def validate_weights_file(weights_path: str | Path) -> Path:
    """Проверяет файл весов модели.

    Проверяется существование, расширение и размер файла. Содержимое
    (соответствие архитектуре, корректность state_dict) проверяется уже
    при попытке загрузки в детекторе - там возбуждается
    :class:`ModelLoadError`.

    Args:
        weights_path: путь к файлу весов.

    Returns:
        Объект :class:`pathlib.Path` к проверенному файлу.

    Raises:
        InvalidWeightsError: если файл не подходит под требования.
    """
    path = Path(weights_path)

    if not path.exists():
        raise InvalidWeightsError(f"Файл весов не найден: {path}")

    if path.suffix.lower() not in ALLOWED_WEIGHTS_EXTENSIONS:
        raise InvalidWeightsError(
            f"Расширение '{path.suffix}' не подходит для файла весов. "
            f"Допустимые расширения: {sorted(ALLOWED_WEIGHTS_EXTENSIONS)}."
        )

    size = path.stat().st_size
    if size == 0:
        raise InvalidWeightsError(f"Файл весов пустой: {path.name}")
    if size > MAX_WEIGHTS_SIZE_BYTES:
        size_mb = size / (1024 * 1024)
        max_mb = MAX_WEIGHTS_SIZE_BYTES / (1024 * 1024)
        raise InvalidWeightsError(
            f"Файл весов слишком большой ({size_mb:.1f} МБ). "
            f"Максимально допустимый размер: {max_mb:.0f} МБ."
        )

    return path


def validate_confidence_threshold(value: float) -> float:
    """Проверяет, что порог уверенности находится в диапазоне (0, 1].

    Граница 0 строгая, потому что conf=0 не имеет физического смысла
    (пропустит абсолютно все шумовые предсказания и засорит вывод).
    """
    if not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"Порог уверенности должен быть числом, получено: {type(value).__name__}."
        )
    if not (0 < value <= 1):
        raise InvalidParameterError(
            f"Порог уверенности должен быть в диапазоне (0, 1], получено: {value}."
        )
    return float(value)


def validate_alpha(value: float) -> float:
    """Проверяет коэффициент прозрачности тепловой карты [0, 1]."""
    if not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"Прозрачность должна быть числом, получено: {type(value).__name__}."
        )
    if not (0 <= value <= 1):
        raise InvalidParameterError(
            f"Прозрачность должна быть в диапазоне [0, 1], получено: {value}."
        )
    return float(value)


def validate_class_id(class_id: int, class_names: dict[int, str]) -> int:
    """Проверяет, что идентификатор класса присутствует в словаре модели.

    Args:
        class_id: проверяемый идентификатор.
        class_names: словарь модели вида {id: name}.

    Raises:
        InvalidParameterError: если класс отсутствует в модели.
    """
    if class_id not in class_names:
        raise InvalidParameterError(
            f"Класс с идентификатором {class_id} не найден в модели. "
            f"Доступные классы: {sorted(class_names.keys())}."
        )
    return class_id
