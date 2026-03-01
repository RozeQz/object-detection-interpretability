import torch
import torchvision.models as models
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_yolov8(weights_path: str | None = None):
    """
    Загружает YOLOv8:
    - если weights_path=None → предобученная модель
    - если weights_path задан → пользовательские веса
    """
    if weights_path:
        model = YOLO(weights_path)
    else:
        torch.serialization.add_safe_globals([DetectionModel])
        model = YOLO("data/weights/yolov8n.pt")  # автоматически скачивается

    return model


def load_yolov11(weights_path: str | None = None):
    """
    Загружает YOLOv11:
    - если weights_path=None → предобученная модель
    - если weights_path задан → пользовательские веса
    """
    if weights_path:
        model = YOLO(weights_path)
    else:
        torch.serialization.add_safe_globals([DetectionModel])
        model = YOLO("data/weights/yolo11n.pt")  # автоматически скачивается

    return model


def get_yolo_cam_layers(model):
    """
    Возвращает словарь:
    { "index | LayerClass": layer }
    """
    cam_layers = {}

    for idx, layer in enumerate(model.model.model):
        name = layer.__class__.__name__

        if any(k in name for k in ["Conv", "C2f", "SPPF"]):
            key = f"{idx}: {name}"
            cam_layers[key] = layer

    return cam_layers


def get_conv_layers(model):
    """
    Универсальный поиск Conv2d слоёв
    """
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Conv2d)
    }
