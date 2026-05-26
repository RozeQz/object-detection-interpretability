"""
Базовые абстракции слоя интерпретации (XAI).

Модуль определяет:
    * BaseTarget - абстрактный базовый класс для целевых функций. Целевая
      функция - это скаляр, относительно которого вычисляются градиенты
      (для Grad-CAM-семейства) или значение которого максимизируется
      масками (для D-RISE-подобных методов). От правильности целевой
      функции напрямую зависит корректность интерпретации.

    * BaseExplainer - абстрактный базовый класс для методов интерпретации.
      Конкретные реализации (Grad-CAM, Grad-CAM++, Eigen-CAM) являются
      обёртками над библиотекой pytorch-grad-cam, дополненными логикой,
      специфичной для задач детектирования.

Разделение на Target и Explainer соответствует паттерну Strategy: целевая
функция и метод интерпретации варьируются независимо. Это позволяет
комбинировать любой метод (Grad-CAM, Grad-CAM++, ...) с любой целевой
функцией (anchor-based глобальная, anchor-free локальная, ...).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch

from detectors.base import BaseDetector, Detection


class BaseTarget(ABC):
    """Абстрактный базовый класс для целевых функций.

    Целевая функция вычисляет скалярное значение по выходу детектора.
    Это значение служит источником сигнала для XAI-методов:

    * для градиентных методов (Grad-CAM, Grad-CAM++) от него считается
      градиент по картам активации;
    * для безградиентных методов (Eigen-CAM) целевая функция формально
      не требуется, но интерфейс сохраняется единым;
    * для перспективных модель-агностических методов (D-RISE) значение
      целевой функции используется как мера сходства между предсказаниями
      на исходном и замаскированном входе.

    Подклассы должны быть совместимы с интерфейсом pytorch-grad-cam: их
    экземпляры вызываются как ``target(model_output)`` и возвращают скаляр.
    """

    @abstractmethod
    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        """Вычисляет целевое скалярное значение по выходу детектора.

        Args:
            model_output: сырой выход детектора. Структура зависит от
                архитектурного семейства, см. подклассы в модуле targets.

        Returns:
            torch.Tensor скалярной формы (0-мерный). Должен сохранять
            связь с вычислительным графом для возможности обратного
            распространения градиента.
        """


class BaseExplainer(ABC):
    """Абстрактный базовый класс для методов интерпретации.

    Подклассы инкапсулируют конкретный алгоритм построения тепловой карты
    (Grad-CAM, Grad-CAM++, Eigen-CAM и т. д.). Все подклассы работают
    с унифицированным форматом входов и выходов, что позволяет XAI-фасаду
    переключаться между ними без изменения вызывающего кода.
    """

    def __init__(self, detector: BaseDetector):
        """Инициализирует метод для работы с заданным детектором.

        Args:
            detector: уже инициализированный детектор. Метод использует
                ``detector.cam_model`` как объект для построения
                вычислительного графа и ``detector.device`` для размещения
                промежуточных тензоров.
        """
        self.detector = detector

    @abstractmethod
    def generate(
        self,
        image: np.ndarray,
        target_layer: torch.nn.Module,
        target: BaseTarget,
    ) -> np.ndarray:
        """Строит тепловую карту для указанного слоя и целевой функции.

        Args:
            image: входное изображение в формате numpy-массива RGB,
                нормализованное к диапазону [0.0, 1.0], форма (H, W, 3).
            target_layer: слой нейросети, активации которого используются
                для построения карты. Полный список доступных слоёв
                возвращает ``detector.get_cam_layers()``.
            target: целевая функция, экземпляр подкласса
                :class:`BaseTarget`.

        Returns:
            Двумерный numpy-массив формы (H, W) со значениями в
            диапазоне [0.0, 1.0] - нормализованная тепловая карта,
            готовая к наложению на исходное изображение.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Человекочитаемое имя метода для отображения в UI."""

    @property
    @abstractmethod
    def supports_class_specific_targets(self) -> bool:
        """Поддерживает ли метод классово-зависимые целевые функции.

        Метод Eigen-CAM работает на основе SVD-разложения тензора активаций
        и не зависит от целевой функции - возвращает наиболее
        статистически значимые признаки слоя без привязки к классу.
        Для таких методов значение свойства - False.

        Для всех градиентных методов значение свойства - True.

        UI-слой использует это свойство, чтобы скрыть выбор целевого класса
        при выборе класс-агностического метода.
        """


def select_best_anchor_indices_iou(
    pred_boxes_xyxy: torch.Tensor,
    target_bbox: tuple[int, int, int, int],
    top_k: int = 1,
) -> torch.Tensor:
    """Выбирает индексы k якорей, лучше всего совпадающих с целевой рамкой по IoU.

    Эта операция реализует механизм "обратного сопоставления":
    после недифференцируемого NMS система должна найти, какому
    именно элементу выходного тензора сети соответствует
    отфильтрованное предсказание, чтобы инициировать расчёт градиентов
    именно от этого элемента.

    Args:
        pred_boxes_xyxy: тензор формы (4, N), где N - число якорей.
            Координаты рамок в формате (x1, y1, x2, y2).
        target_bbox: координаты целевой рамки (x1, y1, x2, y2)
            в той же системе координат, что и pred_boxes_xyxy.
        top_k: количество якорей с наибольшим IoU для возврата.

    Returns:
        Одномерный LongTensor с k индексами якорей, упорядоченных
        по убыванию IoU.

    Note:
        Эта функция использует argmax/topk и поэтому НЕ дифференцируема.
        Однако она применяется только к ВЫБОРУ ИНДЕКСОВ, а не к
        вычислению значения целевой функции. Сама целевая функция
        в подклассах BaseTarget использует найденные индексы для
        извлечения значений из дифференцируемого тензора, благодаря
        чему сохраняется корректное обратное распространение.
    """
    x1, y1, x2, y2 = pred_boxes_xyxy[0], pred_boxes_xyxy[1], pred_boxes_xyxy[2], pred_boxes_xyxy[3]
    tx1, ty1, tx2, ty2 = target_bbox

    device = pred_boxes_xyxy.device
    tx1_t = torch.tensor(tx1, device=device, dtype=x1.dtype)
    ty1_t = torch.tensor(ty1, device=device, dtype=y1.dtype)
    tx2_t = torch.tensor(tx2, device=device, dtype=x2.dtype)
    ty2_t = torch.tensor(ty2, device=device, dtype=y2.dtype)

    inter_x1 = torch.max(x1, tx1_t)
    inter_y1 = torch.max(y1, ty1_t)
    inter_x2 = torch.min(x2, tx2_t)
    inter_y2 = torch.min(y2, ty2_t)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_w * inter_h

    pred_area = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    target_area = max((tx2 - tx1) * (ty2 - ty1), 1)

    iou = inter_area / (pred_area + target_area - inter_area + 1e-6)

    k = min(top_k, iou.numel())
    return torch.topk(iou, k=k).indices


def detection_to_target_bbox(detection: Detection) -> tuple[int, int, int, int]:
    """Извлекает кортеж координат рамки из объекта Detection.

    Утилита для подключения объектов Detection к целевым функциям,
    ожидающим простой кортеж координат.
    """
    return detection.bbox
