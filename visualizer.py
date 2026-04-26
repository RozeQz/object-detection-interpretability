import cv2
import numpy as np
import plotly.graph_objects as go


class Visualizer:
    """
    Класс для визуализации результатов инференса и обработки данных.
    Все методы статические, так как они не требуют сохранения состояния.
    """

    @staticmethod
    def draw_boxes(image, detections):
        """Рисует bounding boxes на изображении."""
        img = np.array(image).copy()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f'{det["class_name"]}: {det["confidence"]:.2f}'

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return img

    @staticmethod
    def filter_bboxes_by_class(detections, class_id, conf_threshold=0.3):
        """Фильтрует список найденных объектов по целевому классу и уверенности."""
        return [
            det for det in detections
            if det['class_id'] == class_id and det['confidence'] >= conf_threshold
        ]
    
    @staticmethod
    def create_original_image_plot(image):
        """Создает статический график Plotly только с исходным изображением для симметрии интерфейса."""
        fig = go.Figure()
        img_width, img_height = image.size

        fig.add_layout_image(
            dict(
                source=image,
                x=0, y=0,
                sizex=img_width, sizey=img_height,
                xref="x", yref="y",
                sizing="stretch",
                layer="below"
            )
        )

        fig.update_xaxes(showgrid=False, range=[0, img_width], visible=False)
        fig.update_yaxes(showgrid=False, range=[img_height, 0], visible=False, scaleanchor="x")

        fig.update_layout(
            width=img_width,
            height=img_height,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode=False
        )

        return fig

    @staticmethod
    def create_interactive_plot(image, detections):
        """Создает интерактивный график Plotly с постоянными номерами и подсветкой."""
        fig = go.Figure()
        img_width, img_height = image.size

        # Фоновое изображение
        fig.add_layout_image(
            dict(
                source=image,
                x=0, y=0,
                sizex=img_width, sizey=img_height,
                xref="x", yref="y",
                sizing="stretch",
                layer="below"
            )
        )

        fig.update_xaxes(showgrid=False, range=[0, img_width], visible=False)
        fig.update_yaxes(showgrid=False, range=[img_height, 0], visible=False, scaleanchor="x")

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            obj_label = str(i + 1)

            fig.add_trace(go.Scatter(
                x=[x1, x2, x2, x1, x1],
                y=[y1, y1, y2, y2, y1],
                fill="toself",
                fillcolor="rgba(0, 255, 0, 0.1)", # Легкая заливка при наведении
                line=dict(color="rgba(0, 255, 0, 1)", width=2),
                name=f"Объект {obj_label}",
                text=f"Объект {obj_label}<br>Класс: {det['class_name']}<br>Уверенность: {det['confidence']:.2f}",
                hoverinfo="text",
                showlegend=False
            ))

        fig.update_layout(
            width=img_width,
            height=img_height,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode='closest'
        )

        return fig
