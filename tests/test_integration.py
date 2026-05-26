"""End-to-end интеграционные тесты с реальной моделью YOLO.

Эти тесты выполняют полный цикл: загрузка детектора → инференс → генерация
тепловой карты. Они требуют:
    * установленной библиотеки ultralytics;
    * доступа к интернету (для загрузки предобученных весов);
    * нескольких сотен мегабайт свободной памяти.

Для пропуска интеграционных тестов:

    pytest -m "not integration"

Для запуска только интеграционных:

    pytest -m integration
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.integration
class TestEndToEndYOLOv8:
    """Полный цикл работы системы на YOLOv8."""

    @pytest.fixture(scope="class")
    def detector(self):
        try:
            from detectors import YOLOAnchorFreeDetector
        except ImportError:
            pytest.skip("ultralytics не установлен")

        return YOLOAnchorFreeDetector(version="v8")

    @pytest.fixture(scope="class")
    def test_image(self):
        # Простое тестовое изображение - картинка автобуса из COCO
        # (стандартное изображение, поставляемое с ultralytics)
        from PIL import Image
        rng = np.random.default_rng(seed=42)
        # Используем синтетическое изображение для воспроизводимости
        return Image.fromarray(
            rng.integers(0, 255, (640, 640, 3), dtype=np.uint8)
        )

    def test_detection_runs(self, detector, test_image):
        detections = detector.detect(test_image, conf_threshold=0.1)
        assert isinstance(detections, list)

    def test_detector_exposes_classes(self, detector):
        assert len(detector.class_names) > 0
        assert all(isinstance(k, int) for k in detector.class_names.keys())

    def test_detector_exposes_cam_layers(self, detector):
        layers = detector.get_cam_layers()
        assert len(layers) > 0

    def test_detector_exposes_fpn_levels(self, detector):
        levels = detector.get_fpn_levels()
        # Минимум один уровень должен быть доступен
        assert len(levels) > 0
        # Все ключи должны иметь форму "P<N>"
        for name in levels:
            assert name.startswith("P")
            assert name[1:].isdigit()

    def test_grad_cam_generates_heatmap(self, detector, test_image):
        from explainers import GradCAMExplainer, make_target

        explainer = GradCAMExplainer(detector)
        target_layer = list(detector.get_cam_layers().values())[-1]
        target = make_target(
            family=detector.get_architecture_family(),
            class_id=0,
        )

        image_np = np.array(test_image).astype(np.float32) / 255.0
        heatmap = explainer.generate(
            image=image_np, target_layer=target_layer, target=target
        )

        assert heatmap.shape == (640, 640)
        assert heatmap.dtype == np.float32
        assert 0 <= heatmap.min() <= heatmap.max() <= 1
