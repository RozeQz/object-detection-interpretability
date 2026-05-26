"""
Главный модуль пользовательского интерфейса.

Архитектурно UI-слой максимально тонкий: вся доменная логика вынесена в
пакеты detectors, explainers, visualization. Этот файл отвечает только за:
    * обработку пользовательского ввода;
    * связывание слоёв (детектор -> XAI -> визуализация);
    * отображение результатов;
    * корректную обработку ошибок.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from loguru import logger
from PIL import Image

from core import (
    GenerationTimeoutError,
    PerformanceMonitor,
    XAISystemError,
    timeout_context,
    validate_alpha,
    validate_confidence_threshold,
    validate_image,
    validate_weights_file,
)
from detectors import (
    BaseDetector,
    Detection,
    YOLOAnchorBasedDetector,
    YOLOAnchorFreeDetector,
)
from explainers import (
    BaseExplainer,
    EigenCAMExplainer,
    FPNRoutingStrategy,
    GradCAMExplainer,
    GradCAMPlusPlusExplainer,
    make_target,
    select_target_layer,
)
from visualization import (
    create_detections_plot,
    create_heatmap_plot,
    create_image_plot,
    overlay_heatmap,
)


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

# Лимит времени генерации XAI согласно ТЗ, п. 5.1
GENERATION_TIMEOUT_SECONDS = 20.0

# Размер входа сети
TARGET_IMAGE_SIZE = 640

# Сопоставление выбора пользователя в UI с конкретным классом детектора.
# Граница между классами проходит по архитектурному семейству, см. РПЗ.
_DETECTOR_REGISTRY = {
    "YOLOv5": ("anchor_based", "v5"),
    "YOLOv8": ("anchor_free", "v8"),
    "YOLOv11": ("anchor_free", "v11"),
}

# Сопоставление имени метода в UI с классом обёртки
_EXPLAINER_REGISTRY = {
    "Grad-CAM": GradCAMExplainer,
    "Grad-CAM++": GradCAMPlusPlusExplainer,
    "Eigen-CAM": EigenCAMExplainer,
}


# ---------------------------------------------------------------------------
# Кэшируемые вспомогательные функции
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_detector(
    arch: str,
    version: str,
    weights_path: Optional[str],
) -> BaseDetector:
    """Загружает детектор и кэширует его на всё время сессии.

    Используется ``st.cache_resource``, а не ``st.cache_data``, потому что
    объект детектора несериализуем (содержит torch-модель на GPU).
    Streamlit держит один экземпляр на пользователя и не дублирует.
    """
    if arch == "anchor_based":
        return YOLOAnchorBasedDetector(
            version=version, weights_path=weights_path, target_size=TARGET_IMAGE_SIZE
        )
    return YOLOAnchorFreeDetector(
        version=version, weights_path=weights_path, target_size=TARGET_IMAGE_SIZE
    )


@st.cache_data(show_spinner=False)
def run_detection(
    _detector: BaseDetector,
    image: Image.Image,
    conf_threshold: float,
) -> list[Detection]:
    """Кэширует результат инференса для повторного использования при
    смене настроек XAI без перерасчёта детекции.

    Префикс `_` у параметра ``_detector`` сигнализирует Streamlit,
    что объект не следует включать в ключ кэша (он несериализуем).
    Ключом служат image и conf_threshold.
    """
    return _detector.detect(image, conf_threshold=conf_threshold)


# ---------------------------------------------------------------------------
# Секции пользовательского интерфейса
# ---------------------------------------------------------------------------

def render_sidebar() -> dict:
    """Отрисовывает боковую панель и возвращает выбранные пользователем параметры."""
    st.sidebar.header("1. Входные данные")

    model_label = st.sidebar.selectbox(
        "Архитектура детектора",
        options=list(_DETECTOR_REGISTRY.keys()),
        index=1,  # YOLOv8 по умолчанию
        help="YOLOv5 - семейство anchor-based; YOLOv8 и YOLOv11 - anchor-free.",
    )

    weights_file = st.sidebar.file_uploader(
        "Загрузите веса — опционально",
        type=["pt", "pth"],
        help="Если не указано, будут загружены стандартные предобученные веса nano-варианта.",
    )

    image_file = st.sidebar.file_uploader(
        "Загрузите изображение",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    st.sidebar.header("2. Параметры детекции")

    conf_threshold = st.sidebar.slider(
        "Порог уверенности",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    return {
        "model_label": model_label,
        "weights_file": weights_file,
        "image_file": image_file,
        "conf_threshold": conf_threshold,
    }


def render_xai_controls(
    detector: BaseDetector,
    detections: list[Detection],
    selected_class_id: int,
) -> Optional[dict]:
    """Отрисовывает панель настроек XAI и возвращает выбранные параметры.

    Returns:
        Словарь с параметрами генерации, либо None, если генерация
        невозможна при текущем выборе пользователя.
    """
    st.subheader("Настройки генерации тепловой карты")

    col1, col2, col3 = st.columns(3)

    with col1:
        method_name = st.selectbox(
            "Метод интерпретации",
            options=list(_EXPLAINER_REGISTRY.keys()),
        )
        # Подсказка про класс-агностичные методы (например, Eigen-CAM):
        # сообщаем пользователю, что выбор класса не повлияет на результат.
        method_cls_preview = _EXPLAINER_REGISTRY[method_name]
        # Создаём временный экземпляр, чтобы прочитать свойство.
        # Это дёшево: конструктор только сохраняет ссылку на детектор.
        if not method_cls_preview(detector).supports_class_specific_targets:
            st.caption(
                "ℹ️ Метод не зависит от выбора целевого класса: "
                "результат отражает наиболее значимые признаки слоя "
                "независимо от класса."
            )

    with col2:
        routing_options = {
            "По размеру объекта": FPNRoutingStrategy.SIZE_AWARE,
            "Вручную": FPNRoutingStrategy.MANUAL,
        }
        routing_label = st.selectbox(
            "Стратегия выбора целевого слоя",
            options=list(routing_options.keys()),
            index=0,
            help=(
                "По размеру: автоматический выбор уровня пирамиды по формуле "
                "из НИР. Вручную: пользователь выбирает слой из списка."
            ),
        )
        routing_strategy = routing_options[routing_label]

    with col3:
        cam_mode = st.radio(
            "Режим",
            options=["Глобальный (весь класс)", "Локальный (объект)"],
            index=1,
        )

    # Параметры, зависящие от выбора пользователя
    manual_layer = None
    if routing_strategy is FPNRoutingStrategy.MANUAL:
        cam_layers = detector.get_cam_layers()
        layer_name = st.selectbox(
            "Слой для извлечения активаций",
            options=list(cam_layers.keys()),
            index=len(cam_layers) - 1,
        )
        manual_layer = cam_layers[layer_name]

    target_detection: Optional[Detection] = None
    if cam_mode.startswith("Локальный"):
        # Фильтруем детекции по выбранному классу
        same_class = [d for d in detections if d.class_id == selected_class_id]
        if not same_class:
            st.warning(
                "Объекты выбранного класса не найдены. "
                "Локальный режим недоступен. Выберите глобальный режим "
                "или другой класс."
            )
            return None

        options = [
            f"Объект {i + 1}: уверенность {d.confidence:.2f}"
            for i, d in enumerate(same_class)
        ]
        idx = st.selectbox(
            "Выберите конкретный объект",
            range(len(options)),
            format_func=lambda x: options[x],
        )
        target_detection = same_class[idx]

        # Дополнительная подсказка для класс-агностичных методов в локальном
        # режиме: алгоритм сам по себе не различает объекты, но в SIZE_AWARE-
        # маршрутизации размер объекта косвенно влияет на выбор уровня FPN
        # и тем самым на результирующую карту. В MANUAL-режиме слой
        # фиксирован пользователем, поэтому смена объекта вообще ни на что
        # не повлияет.
        method_cls_preview = _EXPLAINER_REGISTRY[method_name]
        if not method_cls_preview(detector).supports_class_specific_targets:
            if routing_strategy is FPNRoutingStrategy.SIZE_AWARE:
                st.caption(
                    "ℹ️ Выбор конкретного объекта влияет на результат "
                    "только косвенно — через автоматический подбор уровня "
                    "FPN по размеру объекта. Для объектов близкого размера "
                    "карта будет идентичной."
                )
            else:
                st.caption(
                    "ℹ️ В ручном режиме выбора слоя смена объекта не "
                    "влияет на тепловую карту: метод не различает "
                    "отдельные экземпляры объектов."
                )

    alpha = st.slider(
        "Прозрачность тепловой карты",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="0.0 - видно только исходное изображение; 1.0 - видна только тепловая карта.",
    )

    return {
        "method_name": method_name,
        "routing_strategy": routing_strategy,
        "manual_layer": manual_layer,
        "target_detection": target_detection,
        "alpha": validate_alpha(alpha),
    }


def render_results(
    image: Image.Image,
    detections: list[Detection],
    selected_class_id: int,
    detection_metrics,
) -> None:
    """Отрисовывает результаты детекции в две колонки."""
    same_class = [d for d in detections if d.class_id == selected_class_id]

    col1, col2 = st.columns(2)
    with col1:
        st.caption("Исходное изображение")
        st.plotly_chart(
            create_image_plot(image),
            width="stretch",
            config={"displayModeBar": False},
        )
    with col2:
        st.caption(
            f"Результат детекции — найдено объектов: {len(same_class)} "
            f"(время: {detection_metrics.elapsed_seconds:.3f} с)"
        )
        st.plotly_chart(
            create_detections_plot(image, same_class),
            width="stretch",
            config={"displayModeBar": False},
        )


def generate_and_render_heatmap(
    detector: BaseDetector,
    image: Image.Image,
    selected_class_id: int,
    xai_params: dict,
) -> None:
    """Генерирует тепловую карту и отображает её под результатами детекции."""
    method_cls = _EXPLAINER_REGISTRY[xai_params["method_name"]]
    explainer: BaseExplainer = method_cls(detector)

    target_layer = select_target_layer(
        strategy=xai_params["routing_strategy"],
        detector=detector,
        detection=xai_params["target_detection"],
        manual_layer=xai_params["manual_layer"],
    )

    target_bbox = (
        xai_params["target_detection"].bbox
        if xai_params["target_detection"] is not None
        else None
    )
    target = make_target(
        family=detector.get_architecture_family(),
        class_id=selected_class_id,
        target_bbox=target_bbox,
    )

    image_np = np.array(image).astype(np.float32) / 255.0

    operation_label = f"Генерация {xai_params['method_name']}"
    with st.spinner(operation_label + "..."):
        with PerformanceMonitor(operation_label) as monitor:
            with timeout_context(GENERATION_TIMEOUT_SECONDS, operation_label):
                heatmap = explainer.generate(
                    image=image_np,
                    target_layer=target_layer,
                    target=target,
                )

    overlay = overlay_heatmap(image_np, heatmap, alpha=xai_params["alpha"])
    overlay_pil = Image.fromarray(overlay)

    st.subheader("Тепловая карта")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.plotly_chart(
            create_heatmap_plot(overlay_pil),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.info(
        f"⏱ {monitor.metrics.format_human()}. "
        f"Лимит: {GENERATION_TIMEOUT_SECONDS:.0f} с."
    )

    if monitor.metrics.peak_ram_mb > 4096:
        st.warning(
            f"Превышен лимит ОЗУ из ТЗ (4 ГБ): "
            f"пиковое потребление {monitor.metrics.peak_ram_mb:.0f} МБ."
        )


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        layout="wide",
        page_title="Программная система визуализации решений нейросетей",
    )
    
    st.markdown("""
        <style>
            .stAppDeployButton {
                visibility: hidden;
            }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("Программная система визуализации решений нейросетей")

    params = render_sidebar()

    # Нет изображения - показываем подсказку
    if params["image_file"] is None:
        st.info("Загрузите изображение в боковой панели для начала анализа.")
        return

    try:
        # Сохранение и валидация загруженного изображения
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(params["image_file"].name).suffix
        ) as tmp:
            tmp.write(params["image_file"].getvalue())
            image_tmp_path = tmp.name

        image = validate_image(image_tmp_path)
        # Приводим к каноническому размеру модели
        image = image.resize((TARGET_IMAGE_SIZE, TARGET_IMAGE_SIZE))

        # Валидация и сохранение весов, если они переданы
        weights_path: Optional[str] = None
        if params["weights_file"] is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
                tmp.write(params["weights_file"].getvalue())
                weights_path = validate_weights_file(tmp.name).as_posix()

        # Загрузка детектора
        arch, version = _DETECTOR_REGISTRY[params["model_label"]]
        with st.spinner(f"Загрузка модели {params['model_label']}..."):
            detector = load_detector(arch=arch, version=version, weights_path=weights_path)

        # Выбор класса. Помещаем в сайдбар, потому что зависит от модели.
        st.sidebar.header("3. Целевой класс")
        class_names = list(detector.class_names.values())
        selected_class_name = st.sidebar.selectbox("Класс для интерпретации", class_names)
        selected_class_id = detector.get_class_id(selected_class_name)

        # Детекция
        conf = validate_confidence_threshold(params["conf_threshold"])
        with PerformanceMonitor("Детекция") as det_monitor:
            detections = run_detection(detector, image, conf)
        logger.info(det_monitor.metrics.format_human())

        # Отображение результата детекции
        render_results(image, detections, selected_class_id, det_monitor.metrics)

        st.divider()

        # XAI - в фрагменте, чтобы изменения настроек не заставляли заново
        # выполнять детекцию выше
        _render_xai_section(detector, image, detections, selected_class_id)

    except GenerationTimeoutError as exc:
        st.error(f"⏱ {exc}")
        logger.warning(f"Таймаут генерации: {exc}")
    except XAISystemError as exc:
        # Все ожидаемые ошибки системы - показываем пользователю человекочитаемо
        st.error(f"Ошибка: {exc}")
        logger.error(f"Системная ошибка: {exc}")
    except Exception as exc:
        # Неожиданные ошибки - логируем подробно, пользователю показываем
        # обобщённое сообщение
        logger.exception("Непредвиденная ошибка")
        st.error(
            "Произошла непредвиденная ошибка. Подробности записаны в лог. "
            "Если ошибка повторяется, проверьте корректность входных файлов."
        )


@st.fragment
def _render_xai_section(
    detector: BaseDetector,
    image: Image.Image,
    detections: list[Detection],
    selected_class_id: int,
) -> None:
    """Изолированная секция XAI: пересчитывается отдельно от остального
    интерфейса при изменении настроек методов."""
    enable_xai = st.toggle("Включить XAI-интерпретацию", value=True)
    if not enable_xai:
        return

    xai_params = render_xai_controls(detector, detections, selected_class_id)
    if xai_params is None:
        return

    try:
        generate_and_render_heatmap(detector, image, selected_class_id, xai_params)
    except GenerationTimeoutError as exc:
        st.error(f"⏱ {exc}")
    except XAISystemError as exc:
        st.error(f"Ошибка генерации: {exc}")


if __name__ == "__main__":
    main()
