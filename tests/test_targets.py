"""Тесты модуля :mod:`explainers.targets` и связанной IoU-логики из base."""

from __future__ import annotations

import pytest
import torch

from detectors.base import ArchitectureFamily
from explainers.base import select_best_anchor_indices_iou
from explainers.targets import (
    AnchorBasedYOLOTarget,
    AnchorFreeYOLOTarget,
    make_target,
)


# ----- select_best_anchor_indices_iou -----

class TestSelectBestAnchorIndicesIoU:
    """Тесты механизма "обратного сопоставления" из НИР, п. 1.1."""

    def test_perfect_match_selected_first(self):
        # Три якоря; средний - точная копия целевой рамки
        target = (100, 100, 200, 200)
        boxes = torch.tensor([
            [50, 100, 150],   # x1
            [50, 100, 150],   # y1
            [80, 200, 250],   # x2
            [80, 200, 250],   # y2
        ], dtype=torch.float32)

        idx = select_best_anchor_indices_iou(boxes, target, top_k=1)
        assert idx.item() == 1, "Должен быть выбран якорь с точным совпадением"

    def test_top_k_returns_k_indices(self):
        target = (100, 100, 200, 200)
        boxes = torch.tensor([
            [50, 100, 150, 0],
            [50, 100, 150, 0],
            [80, 200, 250, 50],
            [80, 200, 250, 50],
        ], dtype=torch.float32)

        idx = select_best_anchor_indices_iou(boxes, target, top_k=3)
        assert idx.numel() == 3
        # Все индексы должны быть уникальны
        assert len(set(idx.tolist())) == 3

    def test_top_k_clamped_to_available(self):
        # k больше числа якорей - должно вернуться столько, сколько есть
        target = (100, 100, 200, 200)
        boxes = torch.tensor([
            [50.0], [50.0], [200.0], [200.0]
        ])
        idx = select_best_anchor_indices_iou(boxes, target, top_k=10)
        assert idx.numel() == 1


# ----- AnchorBasedYOLOTarget (для YOLOv5) -----

class TestAnchorBasedYOLOTarget:
    """Тесты целевой функции для YOLOv5.

    Формат выхода: ``[B, num_anchors, 5 + nc]``.
    Формула: S = P_obj * P_class[c]
    """

    def test_global_mode_sums_over_all_anchors(self):
        # 1 батч, 4 якоря, 3 класса → 5+3=8 каналов
        # Канал 4 - objectness, каналы 5,6,7 - классы
        out = torch.zeros(1, 4, 8)
        out[0, :, 4] = 1.0          # P_obj = 1 для всех якорей
        out[0, :, 5 + 1] = 0.5      # P_class[1] = 0.5 для всех якорей

        target = AnchorBasedYOLOTarget(class_id=1)
        score = target(out)

        # 4 якоря × 1.0 × 0.5 = 2.0
        assert score.item() == pytest.approx(2.0)

    def test_local_mode_aggregates_top_k(self):
        out = torch.zeros(1, 5, 8)
        # Координаты cx, cy, w, h - каналы 0..3
        # Сделаем якоря с разной близостью к target_bbox=(0,0,100,100)
        out[0, 0, :4] = torch.tensor([50.0, 50.0, 100.0, 100.0])  # точное совпадение
        out[0, 1, :4] = torch.tensor([50.0, 50.0, 90.0, 90.0])    # близкое
        out[0, 2, :4] = torch.tensor([500.0, 500.0, 50.0, 50.0])  # далёкое
        out[0, 3, :4] = torch.tensor([500.0, 500.0, 50.0, 50.0])  # далёкое
        out[0, 4, :4] = torch.tensor([500.0, 500.0, 50.0, 50.0])  # далёкое

        # Все якоря имеют одинаковые obj и class
        out[0, :, 4] = 1.0
        out[0, :, 5] = 0.7

        target = AnchorBasedYOLOTarget(
            class_id=0, target_bbox=(0, 0, 100, 100), top_k=2
        )
        score = target(out)
        # Топ-2 совпадающих по IoU = 2 якоря с conf 0.7 каждый
        assert score.item() == pytest.approx(1.4)

    def test_gradient_flows_through_target(self):
        """
        Проверка, что градиент действительно течёт.
        """
        out = torch.zeros(1, 3, 8, requires_grad=True)
        out_data = out.clone().detach()
        out_data[0, :, :4] = torch.tensor([
            [50.0, 50.0, 100.0, 100.0],
            [55.0, 55.0, 100.0, 100.0],
            [500.0, 500.0, 50.0, 50.0],
        ])
        out_data[0, :, 4] = 1.0
        out_data[0, :, 5] = 0.5
        out = out_data.clone().requires_grad_(True)

        target = AnchorBasedYOLOTarget(
            class_id=0, target_bbox=(0, 0, 100, 100), top_k=2
        )
        score = target(out)
        score.backward()

        # Градиент должен быть не None и иметь ненулевые значения
        assert out.grad is not None
        assert out.grad.abs().sum() > 0


# ----- AnchorFreeYOLOTarget (для YOLOv8/v11) -----

class TestAnchorFreeYOLOTarget:
    """Тесты целевой функции для YOLOv8/v11.

    Формат выхода: ``[B, 4 + nc, num_anchors]``.
    Формула: S = P_class[c]
    """

    def test_global_mode_sums_class_scores(self):
        # 1 батч, 8 каналов (4 коорд + 4 класса), 3 якоря
        out = torch.zeros(1, 8, 3)
        out[0, 4 + 2, :] = 0.5  # P_class[2] = 0.5 для всех 3 якорей

        target = AnchorFreeYOLOTarget(class_id=2)
        score = target(out)

        assert score.item() == pytest.approx(1.5)

    def test_local_mode_uses_iou_routing(self):
        out = torch.zeros(1, 7, 4)  # 4 коорд + 3 класса, 4 якоря
        # Координаты якорей
        out[0, 0, :] = torch.tensor([50.0, 55.0, 500.0, 500.0])  # cx
        out[0, 1, :] = torch.tensor([50.0, 55.0, 500.0, 500.0])  # cy
        out[0, 2, :] = torch.tensor([100.0, 100.0, 50.0, 50.0])  # w
        out[0, 3, :] = torch.tensor([100.0, 100.0, 50.0, 50.0])  # h
        # Классы для всех якорей одинаковые
        out[0, 4 + 0, :] = 0.6

        target = AnchorFreeYOLOTarget(
            class_id=0, target_bbox=(0, 0, 100, 100), top_k=2
        )
        score = target(out)
        # Топ-2 близких якоря с class_score=0.6
        assert score.item() == pytest.approx(1.2)


# ----- make_target factory -----

class TestMakeTarget:
    """Тесты фабричной функции выбора целевой функции по семейству."""

    def test_anchor_based_returns_correct_class(self):
        target = make_target(ArchitectureFamily.ANCHOR_BASED, class_id=0)
        assert isinstance(target, AnchorBasedYOLOTarget)

    def test_anchor_free_returns_correct_class(self):
        target = make_target(ArchitectureFamily.ANCHOR_FREE, class_id=0)
        assert isinstance(target, AnchorFreeYOLOTarget)

    def test_propagates_arguments(self):
        target = make_target(
            ArchitectureFamily.ANCHOR_FREE,
            class_id=5,
            target_bbox=(10, 20, 30, 40),
            top_k=7,
        )
        assert target.class_id == 5
        assert target.target_bbox == (10, 20, 30, 40)
        assert target.top_k == 7
