"""
Наложение тепловой карты на исходное изображение.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.exceptions import InvalidParameterError


# Палитра по умолчанию - JET. Альтернативой является INFERNO для лучшей
# различимости в чёрно-белой печати; вынесено в параметр для гибкости.
DEFAULT_COLORMAP = cv2.COLORMAP_JET


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = DEFAULT_COLORMAP,
) -> np.ndarray:
    """Накладывает тепловую карту на изображение с регулируемой прозрачностью.

    Реализует линейную композицию::

        result = (1 - alpha) * image + alpha * colored_heatmap

    Args:
        image: исходное изображение в формате RGB,
            форма (H, W, 3), тип uint8 или float32 в [0, 1].
        heatmap: тепловая карта в градациях серого,
            форма (H, W), тип float32 в [0, 1].
        alpha: коэффициент прозрачности тепловой карты:
            0.0 - тепловая карта полностью прозрачна (виден только оригинал),
            1.0 - виден только тепловой паттерн.
        colormap: код цветовой палитры OpenCV (cv2.COLORMAP_*).

    Returns:
        RGB-изображение в формате uint8, форма (H, W, 3).

    Raises:
        InvalidParameterError: если ``alpha`` вне допустимого диапазона
            или формы массивов несовместимы.
    """
    if not (0 <= alpha <= 1):
        raise InvalidParameterError(
            f"Прозрачность должна быть в [0, 1], получено: {alpha}."
        )

    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidParameterError(
            f"Изображение должно иметь форму (H, W, 3), получено: {image.shape}."
        )

    if heatmap.ndim != 2:
        raise InvalidParameterError(
            f"Тепловая карта должна иметь форму (H, W), получено: {heatmap.shape}."
        )

    # Приводим оригинал к uint8 [0, 255], чтобы избежать неоднозначностей
    # при смешивании. Делаем через np.copy, иначе uint8-каст может мутировать
    # оригинальный массив, переданный пользователем.
    if image.dtype != np.uint8:
        img_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_uint8 = image.copy()

    # Подгоняем размер тепловой карты к изображению, если они различаются
    h, w = img_uint8.shape[:2]
    if heatmap.shape != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Конвертируем карту в цветовое представление через палитру
    heatmap_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Линейная композиция через cv2.addWeighted - быстрее и численно
    # стабильнее, чем ручное смешивание numpy-массивов
    blended = cv2.addWeighted(img_uint8, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blended
