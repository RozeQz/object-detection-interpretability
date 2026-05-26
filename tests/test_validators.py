"""Тесты модуля :mod:`core.validators`."""

from __future__ import annotations

import pytest

from core.exceptions import (
    InvalidImageError,
    InvalidParameterError,
    InvalidWeightsError,
)
from core.validators import (
    validate_alpha,
    validate_class_id,
    validate_confidence_threshold,
    validate_image,
    validate_weights_file,
)


# ----- validate_alpha -----

class TestValidateAlpha:
    """Тесты на проверку коэффициента прозрачности тепловой карты."""

    @pytest.mark.parametrize("value", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_values_pass(self, value):
        assert validate_alpha(value) == pytest.approx(value)

    @pytest.mark.parametrize("value", [-0.01, 1.01, -10, 100])
    def test_out_of_range_raises(self, value):
        with pytest.raises(InvalidParameterError):
            validate_alpha(value)

    @pytest.mark.parametrize("value", ["abc", None, [0.5]])
    def test_non_numeric_raises(self, value):
        with pytest.raises(InvalidParameterError):
            validate_alpha(value)


# ----- validate_confidence_threshold -----

class TestValidateConfidenceThreshold:
    """Тесты на порог уверенности."""

    @pytest.mark.parametrize("value", [0.05, 0.5, 0.99, 1.0])
    def test_valid_values_pass(self, value):
        assert validate_confidence_threshold(value) == pytest.approx(value)

    def test_zero_rejected(self):
        # Нижняя граница строгая - см. docstring валидатора
        with pytest.raises(InvalidParameterError):
            validate_confidence_threshold(0.0)

    @pytest.mark.parametrize("value", [-0.1, 1.5, 100])
    def test_out_of_range_raises(self, value):
        with pytest.raises(InvalidParameterError):
            validate_confidence_threshold(value)


# ----- validate_class_id -----

class TestValidateClassId:
    """Тесты на проверку идентификатора класса."""

    def test_existing_id_passes(self, coco_class_names):
        assert validate_class_id(0, coco_class_names) == 0
        assert validate_class_id(16, coco_class_names) == 16

    def test_missing_id_raises(self, coco_class_names):
        with pytest.raises(InvalidParameterError):
            validate_class_id(99, coco_class_names)

    def test_error_message_lists_available(self, coco_class_names):
        with pytest.raises(InvalidParameterError) as exc_info:
            validate_class_id(99, coco_class_names)
        # В сообщении должны перечисляться доступные ID для удобства
        # отладки пользователем
        assert "0" in str(exc_info.value)
        assert "16" in str(exc_info.value)


# ----- validate_image -----

class TestValidateImage:
    """Тесты на валидацию изображений (с использованием temp-файлов)."""

    def test_nonexistent_path_raises(self):
        with pytest.raises(InvalidImageError, match="не найден"):
            validate_image("/nonexistent/path/image.jpg")

    def test_unsupported_extension_raises(self, tmp_path):
        bad_file = tmp_path / "image.exe"
        bad_file.write_bytes(b"fake")
        with pytest.raises(InvalidImageError, match="не поддерживается"):
            validate_image(bad_file)

    def test_corrupted_file_raises(self, tmp_path):
        bad_file = tmp_path / "image.jpg"
        bad_file.write_bytes(b"not really a jpeg")
        with pytest.raises(InvalidImageError):
            validate_image(bad_file)

    def test_valid_image_returns_pil(self, tmp_path):
        from PIL import Image

        img_path = tmp_path / "valid.png"
        Image.new("RGB", (200, 200), color="red").save(img_path)

        result = validate_image(img_path)
        assert result.size == (200, 200)
        assert result.mode == "RGB"

    def test_too_small_image_raises(self, tmp_path):
        from PIL import Image

        img_path = tmp_path / "tiny.png"
        Image.new("RGB", (16, 16)).save(img_path)
        with pytest.raises(InvalidImageError, match="маленькое"):
            validate_image(img_path)


# ----- validate_weights_file -----

class TestValidateWeightsFile:
    """Тесты на проверку файла весов."""

    def test_nonexistent_raises(self):
        with pytest.raises(InvalidWeightsError, match="не найден"):
            validate_weights_file("/nonexistent/weights.pt")

    def test_wrong_extension_raises(self, tmp_path):
        bad = tmp_path / "weights.bin"
        bad.write_bytes(b"data")
        with pytest.raises(InvalidWeightsError, match="не подходит"):
            validate_weights_file(bad)

    def test_empty_file_raises(self, tmp_path):
        empty = tmp_path / "empty.pt"
        empty.write_bytes(b"")
        with pytest.raises(InvalidWeightsError, match="пустой"):
            validate_weights_file(empty)

    def test_valid_file_returns_path(self, tmp_path):
        good = tmp_path / "weights.pt"
        good.write_bytes(b"x" * 1024)  # имитация ненулевого содержимого
        result = validate_weights_file(good)
        assert result == good
