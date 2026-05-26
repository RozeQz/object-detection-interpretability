"""
Мониторинг производительности и контроль ресурсов.

Реализует функциональные требования из ТЗ, п. 5.1:
    * время генерации интерпретации - не более 20 секунд;
    * потребление оперативной памяти - не более 4 ГБ.

Модуль предоставляет:
    * PerformanceMetrics - типизированную структуру с замерами;
    * PerformanceMonitor - контекстный менеджер для замера времени и памяти
      произвольного блока кода;
    * timeout_context - контекстный менеджер для прерывания операции
      по истечении лимита времени.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import psutil

from core.exceptions import GenerationTimeoutError


@dataclass(frozen=True)
class PerformanceMetrics:
    """Снимок метрик одной операции (детекции, генерации XAI и т. п.).

    Атрибуты:
        operation: человекочитаемое имя операции.
        elapsed_seconds: длительность операции в секундах.
        peak_ram_mb: пиковое потребление RAM процессом за время операции, МБ.
        delta_ram_mb: изменение RAM от начала к концу операции, МБ. Может
            быть отрицательным, если сборщик мусора освободил память.
    """

    operation: str
    elapsed_seconds: float
    peak_ram_mb: float
    delta_ram_mb: float

    def format_human(self) -> str:
        """Формирует строку для отображения пользователю в UI."""
        return (
            f"{self.operation}: {self.elapsed_seconds:.3f} с, "
            f"память: {self.peak_ram_mb:.0f} МБ "
            f"(Δ {self.delta_ram_mb:+.0f} МБ)"
        )


class PerformanceMonitor:
    """Контекстный менеджер для замера времени и памяти.

    Пример использования::

        with PerformanceMonitor("Генерация Grad-CAM") as monitor:
            heatmap = explainer.generate(...)
        print(monitor.metrics.format_human())

    Внутри контекста запускается фоновый поток, который опрашивает
    потребление памяти процессом каждые ``poll_interval_seconds``
    секунд и обновляет максимум.
    """

    def __init__(
        self,
        operation: str,
        poll_interval_seconds: float = 0.05,
    ):
        self.operation = operation
        self.poll_interval = poll_interval_seconds
        self._process = psutil.Process(os.getpid())

        self._start_time: float = 0.0
        self._start_ram_mb: float = 0.0
        self._peak_ram_mb: float = 0.0

        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None

        self.metrics: Optional[PerformanceMetrics] = None

    def __enter__(self) -> "PerformanceMonitor":
        self._start_time = time.perf_counter()
        self._start_ram_mb = self._current_ram_mb()
        self._peak_ram_mb = self._start_ram_mb

        self._stop_event.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed = time.perf_counter() - self._start_time

        # Останавливаем фоновый опрос. Используем разумный таймаут, чтобы
        # на медленных машинах основной поток не висел при сбое poll-потока.
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)

        end_ram_mb = self._current_ram_mb()
        # На случай, если poll-поток ни разу не успел отработать
        self._peak_ram_mb = max(self._peak_ram_mb, end_ram_mb)

        self.metrics = PerformanceMetrics(
            operation=self.operation,
            elapsed_seconds=elapsed,
            peak_ram_mb=self._peak_ram_mb,
            delta_ram_mb=end_ram_mb - self._start_ram_mb,
        )

    def _current_ram_mb(self) -> float:
        """Возвращает текущее потребление RSS процесса в мегабайтах."""
        return self._process.memory_info().rss / (1024 * 1024)

    def _poll_loop(self) -> None:
        """Фоновый цикл опроса памяти. Завершается по событию."""
        while not self._stop_event.wait(self.poll_interval):
            current = self._current_ram_mb()
            if current > self._peak_ram_mb:
                self._peak_ram_mb = current


@contextmanager
def timeout_context(
    seconds: float,
    operation_name: str = "Операция",
) -> Iterator[None]:
    """Контекстный менеджер, ограничивающий время выполнения блока.

    Реализован через ``threading.Timer``, поскольку альтернатива
    ``signal.alarm`` работает только в главном потоке Unix-систем,
    а Streamlit запускает обработчики в дочерних потоках.

    Args:
        seconds: лимит времени в секундах.
        operation_name: имя операции для сообщения об ошибке.

    Raises:
        GenerationTimeoutError: возбуждается **после выхода из блока**,
            если в момент выхода обнаружено, что таймер сработал.

    Note:
        Этот таймаут является **мягким**: он не прерывает выполнение
        принудительно (Python не поддерживает безопасное прерывание
        потока извне). Лимит проверяется по факту выхода из блока.
    """
    timed_out = threading.Event()

    def on_timeout():
        timed_out.set()

    timer = threading.Timer(seconds, on_timeout)
    timer.daemon = True
    timer.start()

    try:
        yield
    finally:
        timer.cancel()

    if timed_out.is_set():
        raise GenerationTimeoutError(
            f"{operation_name} превысила лимит времени ({seconds:.0f} с). "
        )
