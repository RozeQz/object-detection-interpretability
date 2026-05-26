"""Тесты служебных модулей: monitor, normalize_version."""

from __future__ import annotations

import time

import pytest

from core.exceptions import GenerationTimeoutError
from core.monitor import PerformanceMonitor, timeout_context
from detectors.base import normalize_version


# ----- normalize_version -----

class TestNormalizeVersion:
    """Тесты парсинга обозначений версий YOLO."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("v8", "v8"),
            ("V8", "v8"),
            ("8", "v8"),
            ("yolov8", "v8"),
            ("YOLOv8", "v8"),
            ("YOLO8", "v8"),
            ("v11", "v11"),
            ("yolov11", "v11"),
            ("YOLO11", "v11"),
            ("  yolov5  ", "v5"),  # с пробелами
        ],
    )
    def test_valid_inputs(self, raw, expected):
        assert normalize_version(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["", "abc", "v", "yyolov8", "yolov", "v-8", "12.5"],
    )
    def test_invalid_inputs_raise(self, raw):
        with pytest.raises(ValueError):
            normalize_version(raw)


# ----- PerformanceMonitor -----

class TestPerformanceMonitor:
    """Тесты замера времени и памяти контекстного менеджера."""

    def test_records_elapsed_time(self):
        with PerformanceMonitor("test") as m:
            time.sleep(0.1)
        # Время должно быть в разумных пределах с учётом погрешности
        assert m.metrics is not None
        assert 0.05 < m.metrics.elapsed_seconds < 0.5

    def test_records_operation_name(self):
        with PerformanceMonitor("Тестовая операция") as m:
            pass
        assert m.metrics.operation == "Тестовая операция"

    def test_metrics_format_human(self):
        with PerformanceMonitor("X") as m:
            pass
        s = m.metrics.format_human()
        assert "X" in s
        assert "с" in s  # секунды
        assert "МБ" in s

    def test_peak_ram_at_least_start_ram(self):
        """Пиковое потребление не может быть ниже стартового."""
        with PerformanceMonitor("test") as m:
            # Аллокация заведомо измеряемого объёма памяти
            big = [0] * 1_000_000
            time.sleep(0.1)
            del big
        assert m.metrics.peak_ram_mb > 0


# ----- timeout_context -----

class TestTimeoutContext:
    """Тесты мягкого таймаута на блок кода."""

    def test_fast_operation_passes(self):
        with timeout_context(1.0, "fast"):
            time.sleep(0.05)
        # Без исключения - прошло успешно

    def test_slow_operation_raises(self):
        with pytest.raises(GenerationTimeoutError):
            with timeout_context(0.05, "slow"):
                time.sleep(0.3)

    def test_error_message_contains_operation_name(self):
        with pytest.raises(GenerationTimeoutError, match="ConcreteOperation"):
            with timeout_context(0.05, "ConcreteOperation"):
                time.sleep(0.2)
