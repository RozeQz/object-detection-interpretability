"""
Интерактивные графики на Plotly для отображения результатов работы системы.

Все функции возвращают объекты ``plotly.graph_objects.Figure``, готовые
к рендерингу через ``streamlit.plotly_chart``.
"""

from __future__ import annotations

from typing import Sequence

import plotly.graph_objects as go
from PIL import Image

from detectors.base import Detection


# Цвета по умолчанию подобраны для контраста на типовых изображениях
_BBOX_LINE_COLOR = "rgba(0, 255, 0, 1)"
_BBOX_FILL_COLOR = "rgba(0, 255, 0, 0.1)"


def _build_base_figure(image: Image.Image) -> go.Figure:
    """Вспомогательная функция: базовая фигура с фоновым изображением.

    Создаёт фигуру Plotly с указанным изображением в качестве фона
    и корректно настроенными осями (без сетки, без подписей,
    с правильной ориентацией Y - сверху вниз, как в пикселях изображения).
    """
    fig = go.Figure()
    img_width, img_height = image.size

    fig.add_layout_image(
        dict(
            source=image,
            x=0,
            y=0,
            sizex=img_width,
            sizey=img_height,
            xref="x",
            yref="y",
            sizing="stretch",
            layer="below",
        )
    )

    fig.update_xaxes(
        showgrid=False, range=[0, img_width], visible=False
    )
    fig.update_yaxes(
        showgrid=False, range=[img_height, 0], visible=False, scaleanchor="x"
    )

    fig.update_layout(
        width=img_width,
        height=img_height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
    )
    return fig


def create_image_plot(image: Image.Image) -> go.Figure:
    """Создаёт фигуру только с изображением, без аннотаций.

    Используется для левой колонки интерфейса, где отображается
    исходное изображение для сравнения с результатом детекции.
    """
    fig = _build_base_figure(image)
    fig.update_layout(hovermode=False)
    return fig


def create_detections_plot(
    image: Image.Image,
    detections: Sequence[Detection],
) -> go.Figure:
    """Создаёт фигуру с изображением и наложенными ограничивающими рамками.

    Каждая рамка - отдельный trace с интерактивной hover-подсказкой,
    в которой отображается номер объекта, имя класса и уверенность.

    Args:
        image: исходное изображение.
        detections: последовательность объектов :class:`Detection`,
            которые нужно отобразить.
    """
    fig = _build_base_figure(image)

    for i, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det.bbox
        hover_text = (
            f"Объект {i}<br>"
            f"Класс: {det.class_name}<br>"
            f"Уверенность: {det.confidence:.2f}"
        )

        fig.add_trace(
            go.Scatter(
                x=[x1, x2, x2, x1, x1],
                y=[y1, y1, y2, y2, y1],
                fill="toself",
                fillcolor=_BBOX_FILL_COLOR,
                line=dict(color=_BBOX_LINE_COLOR, width=2),
                name=f"Объект {i}",
                text=hover_text,
                hoverinfo="text",
                showlegend=False,
            )
        )

    return fig


def create_heatmap_plot(image_with_overlay: Image.Image) -> go.Figure:
    """Создаёт фигуру с готовым изображением, на которое уже наложена
    тепловая карта.

    Слой наложения готовится отдельно через :func:`visualization.overlay.overlay_heatmap`,
    эта функция отвечает только за интерактивную обёртку на Plotly.
    """
    fig = _build_base_figure(image_with_overlay)
    fig.update_layout(hovermode=False)
    return fig
