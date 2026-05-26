"""Тесты модуля :mod:`visualization.overlay`."""

from __future__ import annotations

import numpy as np
import pytest

from core.exceptions import InvalidParameterError
from visualization.overlay import overlay_heatmap


class TestOverlayHeatmap:
    """Тесты функции наложения тепловой карты на изображение."""

    def test_basic_overlay_shape_and_dtype(self, sample_image_uint8, sample_heatmap):
        result = overlay_heatmap(sample_image_uint8, sample_heatmap, alpha=0.5)
        assert result.shape == (640, 640, 3)
        assert result.dtype == np.uint8

    def test_alpha_zero_returns_original(self, sample_image_uint8, sample_heatmap):
        """alpha=0 → должен вернуть исходное изображение с допуском на округление."""
        result = overlay_heatmap(sample_image_uint8, sample_heatmap, alpha=0.0)
        diff = np.abs(result.astype(int) - sample_image_uint8.astype(int))
        # cv2.addWeighted даёт точность до 1 единицы из-за округления
        assert diff.max() <= 1

    def test_alpha_one_returns_only_heatmap(self, sample_image_uint8, sample_heatmap):
        """alpha=1 → результат должен быть очень близок к чистой палитре карты."""
        result_full = overlay_heatmap(sample_image_uint8, sample_heatmap, alpha=1.0)
        # При alpha=1 исходное изображение полностью подавлено - значения
        # пикселей зависят только от тепловой карты
        # Проверяем, что результат не равен оригиналу
        diff = np.abs(result_full.astype(int) - sample_image_uint8.astype(int))
        assert diff.max() > 0

    def test_float_image_accepted(self, sample_image_float32, sample_heatmap):
        """Изображение в формате float32 [0,1] принимается и возвращается uint8."""
        result = overlay_heatmap(sample_image_float32, sample_heatmap, alpha=0.5)
        assert result.dtype == np.uint8
        assert result.shape == (640, 640, 3)

    def test_size_mismatch_resized_automatically(self, sample_image_uint8):
        """Тепловая карта меньшего размера должна автоматически масштабироваться."""
        small_heatmap = np.random.rand(160, 160).astype(np.float32)
        result = overlay_heatmap(sample_image_uint8, small_heatmap, alpha=0.5)
        # Результат имеет размер изображения, а не карты
        assert result.shape == (640, 640, 3)

    @pytest.mark.parametrize("alpha", [-0.1, 1.5, 100, -100])
    def test_invalid_alpha_raises(self, sample_image_uint8, sample_heatmap, alpha):
        with pytest.raises(InvalidParameterError, match="Прозрачность"):
            overlay_heatmap(sample_image_uint8, sample_heatmap, alpha=alpha)

    def test_grayscale_image_rejected(self, sample_heatmap):
        # 1-канальное изображение должно быть отклонено
        gray = np.random.randint(0, 255, (640, 640), dtype=np.uint8)
        with pytest.raises(InvalidParameterError, match="форму"):
            overlay_heatmap(gray, sample_heatmap, alpha=0.5)

    def test_3d_heatmap_rejected(self, sample_image_uint8):
        # 3-канальная "тепловая карта" должна быть отклонена
        bad = np.random.rand(640, 640, 3).astype(np.float32)
        with pytest.raises(InvalidParameterError, match="форму"):
            overlay_heatmap(sample_image_uint8, bad, alpha=0.5)

    def test_does_not_mutate_input(self, sample_image_uint8, sample_heatmap):
        """Проверяем, что функция не меняет переданные ей массивы."""
        img_before = sample_image_uint8.copy()
        hm_before = sample_heatmap.copy()
        _ = overlay_heatmap(sample_image_uint8, sample_heatmap, alpha=0.5)
        np.testing.assert_array_equal(sample_image_uint8, img_before)
        np.testing.assert_array_equal(sample_heatmap, hm_before)
