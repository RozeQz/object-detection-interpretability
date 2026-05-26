"""Тесты модуля :mod:`explainers.fpn_router`."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from detectors.base import Detection
from explainers.fpn_router import (
    FPNRoutingStrategy,
    select_fpn_level,
    select_target_layer,
)


def _make_fpn_levels() -> dict:
    """Создаёт словарь моков уровней FPN, имитирующий структуру детектора."""
    return {
        "P3": MagicMock(name="layer_P3"),
        "P4": MagicMock(name="layer_P4"),
        "P5": MagicMock(name="layer_P5"),
    }


def _make_detection(bbox: tuple[int, int, int, int]) -> Detection:
    return Detection(bbox=bbox, class_id=0, class_name="x", confidence=0.9)


# ----- select_fpn_level -----

class TestSelectFpnLevel:
    """Проверка формулы маршрутизации из НИР, п. 1.4.

    Формула:  k = ⌊k0 + log2(√(wh) / 224)⌋

    Ожидаемое поведение:
        мелкий объект → P3 (высокое разрешение, точная локализация);
        канонический → P4 (224×224 - база формулы);
        крупный → P5 (глубокая семантика).
    """

    def test_small_object_routes_to_p3(self):
        # Объект 32×32 пикселя
        det = _make_detection((100, 100, 132, 132))
        name, _ = select_fpn_level(det, _make_fpn_levels())
        assert name == "P3"

    def test_canonical_object_routes_to_p4(self):
        # Объект 224×224 - канонический размер ImageNet
        det = _make_detection((100, 100, 324, 324))
        name, _ = select_fpn_level(det, _make_fpn_levels())
        assert name == "P4"

    def test_large_object_routes_to_p5(self):
        # Объект 512×512 - заведомо крупный
        det = _make_detection((50, 50, 562, 562))
        name, _ = select_fpn_level(det, _make_fpn_levels())
        assert name == "P5"

    def test_clamping_to_min_level(self):
        # Микроскопический объект - не уходит ниже P3 (минимальный доступный)
        det = _make_detection((100, 100, 102, 102))  # 2×2
        name, _ = select_fpn_level(det, _make_fpn_levels())
        assert name == "P3"

    def test_clamping_to_max_level(self):
        # Гигантский объект - не уходит выше P5 (максимальный доступный)
        det = _make_detection((0, 0, 4096, 4096))
        name, _ = select_fpn_level(det, _make_fpn_levels())
        assert name == "P5"

    def test_empty_levels_raises(self):
        det = _make_detection((100, 100, 200, 200))
        with pytest.raises(ValueError, match="Пустой"):
            select_fpn_level(det, {})


# ----- select_target_layer -----

class TestSelectTargetLayer:
    """Тесты диспетчера выбора слоя по стратегии маршрутизации."""

    @pytest.fixture
    def detector_mock(self):
        d = MagicMock()
        d.get_fpn_levels.return_value = _make_fpn_levels()
        return d

    # --- MANUAL ---

    def test_manual_returns_provided_layer(self, detector_mock):
        manual = MagicMock(name="manual_layer")
        result = select_target_layer(
            FPNRoutingStrategy.MANUAL, detector_mock, manual_layer=manual
        )
        assert result is manual

    def test_manual_without_layer_raises(self, detector_mock):
        with pytest.raises(ValueError, match="MANUAL"):
            select_target_layer(FPNRoutingStrategy.MANUAL, detector_mock)

    # --- SIZE_AWARE ---

    def test_size_aware_with_detection(self, detector_mock):
        det = _make_detection((100, 100, 132, 132))  # мелкий → P3
        result = select_target_layer(
            FPNRoutingStrategy.SIZE_AWARE, detector_mock, detection=det
        )
        assert result is detector_mock.get_fpn_levels.return_value["P3"]

    def test_size_aware_global_uses_fallback(self, detector_mock):
        # Глобальный режим: detection=None → должен взять fallback (P4)
        result = select_target_layer(
            FPNRoutingStrategy.SIZE_AWARE,
            detector_mock,
            detection=None,
        )
        assert result is detector_mock.get_fpn_levels.return_value["P4"]

    def test_size_aware_global_custom_fallback(self, detector_mock):
        result = select_target_layer(
            FPNRoutingStrategy.SIZE_AWARE,
            detector_mock,
            detection=None,
            fallback_level="P5",
        )
        assert result is detector_mock.get_fpn_levels.return_value["P5"]

    def test_size_aware_invalid_fallback_uses_middle(self, detector_mock):
        # Если запрошенный fallback недоступен - берётся средний из имеющихся
        result = select_target_layer(
            FPNRoutingStrategy.SIZE_AWARE,
            detector_mock,
            detection=None,
            fallback_level="P99",  # такого уровня нет
        )
        # Из {P3, P4, P5} средний - P4
        assert result is detector_mock.get_fpn_levels.return_value["P4"]

    # --- AGGREGATE ---

    def test_aggregate_not_implemented(self, detector_mock):
        with pytest.raises(NotImplementedError):
            select_target_layer(FPNRoutingStrategy.AGGREGATE, detector_mock)
