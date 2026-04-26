import time
import streamlit as st
from PIL import Image
import tempfile
from loguru import logger

from detector import YOLODetector, SSDDetector, ResNetDetector
from visualizer import Visualizer
from explainer import XAIExplainer


@st.cache_data(show_spinner=False)
def run_cached_detection(_det_obj, img):
	start = time.time()
	dets = _det_obj.detect(img)
	calc_time = time.time() - start
	return dets, calc_time


# Отрисовывается заново только при взаимодействии с элементами внутри него
@st.fragment
def render_xai_section(image, detector, explainer, filtered_dets, class_id, det_time):
    show_cam = st.toggle("Включить XAI интерпретацию", value=True)
    
    if show_cam:
        st.header("Настройки генерации CAM")
        
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
        
        with ctrl_col1:
            selected_method = st.selectbox("Метод CAM", explainer.get_method_names())
        with ctrl_col2:
            cam_layers = detector.get_cam_layers()
            selected_layer_name = st.selectbox(
                "Анализируемый слой", 
                list(cam_layers.keys()), 
                index=len(cam_layers) - 1
            )
            target_layer = cam_layers[selected_layer_name]
        with ctrl_col3:
            cam_mode = st.radio(
                "Режим локализации", 
                ["Глобальный (весь класс)", "Локальный (конкретный объект)"]
            )

        target_bbox = None
        can_generate = True
        
        with ctrl_col4:
            if cam_mode == "Локальный (конкретный объект)":
                if not filtered_dets:
                    st.warning("Объекты выбранного класса не найдены. Локальный CAM невозможен.")
                    can_generate = False
                else:
                    options = [
                        f"Объект {i+1}: Уверенность {d['confidence']:.2f}" 
                        for i, d in enumerate(filtered_dets)
                    ]
                    selected_obj_idx = st.selectbox(
                        "Выберите объект", 
                        range(len(options)), 
                        format_func=lambda x: options[x]
                    )
                    target_bbox = filtered_dets[selected_obj_idx]['bbox']
            else:
                st.empty()

        if can_generate:
            with st.spinner(f"Генерация {selected_method}..."):
                start_cam_time = time.time()
                cam_image = explainer.generate(
                    image=image,
                    method_name=selected_method,
                    target_layer=target_layer,
                    class_id=class_id,
                    target_bbox=target_bbox
                )
                cam_time = time.time() - start_cam_time

            st.subheader("Тепловая карта")
            
            _, center_col, _ = st.columns([1, 2, 1])
            with center_col:
                st.image(cam_image)
            
            st.info(f"⏱ Время детекции: **{det_time:.3f} с** | Время генерации XAI: **{cam_time:.3f} с**.")
            
            if cam_time > 20.0:
                st.warning("Внимание: Превышен лимит времени генерации (20 секунд).")


st.set_page_config(layout="wide", page_title="XAI Object Detection")
st.title("Система визуализации решений нейросетей (CAM)")

# ====== SIDEBAR ======
st.sidebar.header("1. Входные данные")

model_type = st.sidebar.selectbox(
	"Тип архитектуры",
	["YOLOv11", "YOLOv8", "SSD (в планах)", "ResNet (в планах)"]
)

weights_file = st.sidebar.file_uploader(
	"Загрузите веса (.pt) — опционально",
	type=["pt", "pth", "weights"]
)

image_file = st.sidebar.file_uploader(
	"Загрузите изображение",
	type=["jpg", "png", "jpeg"]
)

weights_path = None
if weights_file:
	with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
		tmp.write(weights_file.read())
		weights_path = tmp.name

detector = None
if model_type in ["YOLOv8", "YOLOv11"]:
	version = "v8" if model_type == "YOLOv8" else "v11"
	detector = YOLODetector(version=version, weights_path=weights_path)
	explainer = XAIExplainer(detector)
elif model_type == "SSD (в планах)":
	st.sidebar.info("Интеграция SSD находится в разработке 🚧")
	st.stop()
elif model_type == "ResNet (в планах)":
	st.sidebar.info("Интеграция двухстадийных сетей находится в разработке 🚧")
	st.stop()

st.sidebar.header("2. Фильтрация объектов")
class_names = list(detector.class_names.values())
selected_class = st.sidebar.selectbox("Целевой класс", class_names)
class_id = class_names.index(selected_class)

# ====== ОСНОВНОЙ ЭКРАН ======
if image_file:
    try:
        image = Image.open(image_file).convert("RGB").resize((640, 640))
        
        with st.spinner("Анализ изображения..."):
            detections, det_time = run_cached_detection(detector, image)
            filtered_dets = Visualizer.filter_bboxes_by_class(detections, class_id)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.caption("Исходное изображение", text_alignment="center")
            fig_original = Visualizer.create_original_image_plot(image)
            st.plotly_chart(fig_original, width='stretch', config={'displayModeBar': False})
        with col_img2:
            st.caption(f"Результат детекции ({det_time:.3f} сек)", text_alignment="center")
            fig_det = Visualizer.create_interactive_plot(image, filtered_dets)
            st.plotly_chart(fig_det, width='stretch', config={'displayModeBar': False})

        st.divider()
        
        # Вызываем изолированный фрагмент генерации XAI
        render_xai_section(image, detector, explainer, filtered_dets, class_id, det_time)

    except Exception as e:
        logger.error(f"Ошибка выполнения: {e}")
        st.error(f"Ошибка: {str(e)}")
