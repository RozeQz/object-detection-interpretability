"""
Обёртки над методами интерпретации из библиотеки pytorch-grad-cam.

Каждая обёртка соответствует паттерну Strategy: реализует общий интерфейс
:class:`BaseExplainer`, инкапсулируя специфику конкретного метода.
Это позволяет XAI-фасаду переключаться между методами единообразно.

Реализованные методы:
    * GradCAMExplainer       - градиентно-взвешенная карта активаций;
    * GradCAMPlusPlusExplainer - модификация для нескольких объектов одного
      класса с использованием градиентов высших порядков;
    * EigenCAMExplainer      - безградиентный метод на основе SVD-разложения
      тензора активаций.

Метод D-RISE намеренно не включён: он реализуется как опциональный медленный
режим в отдельном модуле.
"""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import EigenCAM, GradCAM, GradCAMPlusPlus

from core.exceptions import GenerationError
from detectors.base import BaseDetector
from explainers.base import BaseExplainer, BaseTarget


class _GradCAMFamilyExplainer(BaseExplainer):
    """Общая базовая логика для всех методов семейства pytorch-grad-cam.

    Подклассы переопределяют только тип используемого алгоритма и его
    идентификационные свойства. Сам процесс генерации (подготовка тензора,
    вызов алгоритма, постобработка) одинаков для всех методов.

    Это пример паттерна Template Method: общий каркас фиксирован в
    базовом классе, специфика выносится в абстрактные свойства подклассов.
    """

    # Конкретный алгоритм из pytorch-grad-cam, переопределяется подклассами
    _CAM_CLASS: type | None = None

    def __init__(self, detector: BaseDetector):
        super().__init__(detector)
        if self._CAM_CLASS is None:
            raise NotImplementedError(
                "Подкласс _GradCAMFamilyExplainer должен задать _CAM_CLASS."
            )

    def generate(
        self,
        image: np.ndarray,
        target_layer: torch.nn.Module,
        target: BaseTarget,
    ) -> np.ndarray:
        """Строит тепловую карту указанным методом.

        Реализация-обёртка вокруг pytorch-grad-cam: подготавливает входной
        тензор, инициализирует алгоритм, вызывает его и возвращает первую
        карту из батча.
        """
        if image.dtype != np.float32 or image.max() > 1.0 + 1e-6:
            raise GenerationError(
                "Изображение должно быть float32 в диапазоне [0, 1]. "
                "Нормализуйте его перед вызовом generate()."
            )

        input_tensor = (
            torch.from_numpy(image)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.detector.device)
            .clone()
            .requires_grad_(True)
        )

        cam_algorithm = self._CAM_CLASS(
            model=self.detector.cam_model,
            target_layers=[target_layer],
        )

        try:
            grayscale_cam = cam_algorithm(
                input_tensor=input_tensor,
                targets=[target],
            )
        except Exception as exc:
            raise GenerationError(
                f"Сбой при генерации тепловой карты методом {self.name}: {exc}"
            ) from exc

        # pytorch-grad-cam возвращает batch размера 1; берём первое
        # изображение и гарантируем диапазон [0, 1].
        result = grayscale_cam[0]
        result = np.clip(result, 0.0, 1.0).astype(np.float32)
        return result


class GradCAMExplainer(_GradCAMFamilyExplainer):
    """Метод Grad-CAM (Selvaraju et al., 2017).

    Использует градиенты целевой функции по картам активации последнего
    свёрточного слоя для построения локализации значимых областей.
    """

    _CAM_CLASS = GradCAM

    @property
    def name(self) -> str:
        return "Grad-CAM"

    @property
    def supports_class_specific_targets(self) -> bool:
        return True


class GradCAMPlusPlusExplainer(_GradCAMFamilyExplainer):
    """Метод Grad-CAM++ (Chattopadhay et al., 2018).

    Модификация Grad-CAM, использующая градиенты высших порядков для
    более точного выделения нескольких объектов одного класса в кадре.
    """

    _CAM_CLASS = GradCAMPlusPlus

    @property
    def name(self) -> str:
        return "Grad-CAM++"

    @property
    def supports_class_specific_targets(self) -> bool:
        return True


class EigenCAMExplainer(_GradCAMFamilyExplainer):
    """Метод Eigen-CAM (Muhammad & Yeasin, 2020).

    Безградиентный метод: использует SVD-разложение тензора активаций для
    выделения наиболее статистически значимого паттерна слоя. Не зависит
    от целевой функции и не различает классы, см. свойство
    :attr:`supports_class_specific_targets`.

    Передаваемый в :meth:`generate` параметр target формально учитывается
    pytorch-grad-cam, но фактически на результат не влияет. Метод
    включён в семейство ради единообразия интерфейса.
    """

    _CAM_CLASS = EigenCAM

    @property
    def name(self) -> str:
        return "Eigen-CAM"

    @property
    def supports_class_specific_targets(self) -> bool:
        return False
