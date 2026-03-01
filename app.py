import streamlit as st
import torch
from PIL import Image
import tempfile
from loguru import logger

from detector import run_detection
from model import load_yolov8, load_yolov11
from model import get_yolo_cam_layers
from utils import draw_boxes, filter_bboxes_by_class
from cam import compute_global_cam, CAM_METHODS
from model import DEVICE


st.set_page_config(layout="wide")
st.title("Система визуализации решений нейросетей (CAM)")

# ====== Sidebar ======
st.sidebar.header("Входные данные")

model_type = st.sidebar.selectbox(
	"Тип модели",
	[
		"YOLOv11",
		"YOLOv8",
		"Кастомная модель"
	]
)

if model_type == "YOLOv8":
	weights_file = st.sidebar.file_uploader(
		"Загрузите веса YOLOv8 (.pt) — опционально",
		type=["pt"]
	)

elif model_type == "YOLOv11":
	weights_file = st.sidebar.file_uploader(
		"Загрузите веса YOLOv11 (.pt) — опционально",
		type=["pt"]
	)

elif model_type == "Кастомная модель":
	st.sidebar.info("Загрузка кастомных моделей находится в разработке 🚧")
	st.stop()

image_file = st.sidebar.file_uploader(
	"Загрузите изображение",
	type=["jpg", "png", "jpeg"]
)

# ===== Load model =====
weights_path = None

if weights_file:
	with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
		tmp.write(weights_file.read())
		weights_path = tmp.name

if model_type == "YOLOv8":
	model = load_yolov8(weights_file).to(DEVICE)
	cam_model = load_yolov8(weights_file).model.to(DEVICE)
	cam_model.train()

elif model_type == "YOLOv11":
	model = load_yolov11(weights_file).to(DEVICE)
	cam_model = load_yolov11(weights_file).model.to(DEVICE)
	cam_model.train()

st.sidebar.header("Интерпретация")

class_names = list(model.names.values())
selected_class = st.sidebar.selectbox(
	"Целевой класс (для CAM)",
	class_names
)
class_id = class_names.index(selected_class)
cam_layers = get_yolo_cam_layers(
	type("Tmp", (), {"model": cam_model})()
)
logger.info(cam_layers)

st.sidebar.header("CAM")

selected_method = st.sidebar.selectbox(
	"Метод CAM",
	list(CAM_METHODS.keys())
)
cam_method_cls = CAM_METHODS[selected_method]

st.sidebar.caption(
	"💡 Обычно хорошие CAM получаются на последних Conv/C2f слоях backbone или neck"
)
selected_layer_name = st.sidebar.selectbox(
	"Слой для CAM",
	list(cam_layers.keys()),
	index=len(cam_layers) - 1  # по умолчанию — последний
)
target_layer = cam_layers[selected_layer_name]

show_cam = st.sidebar.checkbox("Показать Global Grad-CAM")


# ===== Main =====
if image_file:
	image = Image.open(image_file).convert("RGB").resize((640, 640))

	detections = run_detection(model, image)
	filtered_dets = filter_bboxes_by_class(detections, class_id)
	vis_image = draw_boxes(image, filtered_dets)

	col1, col2 = st.columns(2)

	with col1:
		st.subheader("Исходное изображение")
		st.image(image, width="stretch")

	with col2:
		st.subheader("Результат детекции")
		st.image(vis_image, width="stretch")

	st.subheader("Найденные объекты")
	st.json(detections)

	if show_cam:
		cam_image = compute_global_cam(
			cam_method=cam_method_cls,
			model=cam_model,
			image=image,
			target_layer=target_layer,
			class_id=class_id
		)

		st.subheader(f"Global Grad-CAM — класс: {selected_class}")
		st.image(cam_image)
