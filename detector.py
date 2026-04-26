from abc import ABC, abstractmethod
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


class BaseDetector(ABC):
    """
    Абстрактный базовый класс для всех архитектур детектирования.
    Задает единый интерфейс для работы с любой моделью.
    """
    
    def __init__(self, weights_path: str = None, device: str = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = weights_path
        self.model = None
        self.cam_model = None
        self.class_names = {}
        self.load_model()

    @abstractmethod
    def load_model(self):
        """Логика инициализации весов и вычислительного графа."""
        pass

    @abstractmethod
    def get_cam_layers(self) -> dict:
        """Возвращает словарь слоев, пригодных для интерпретации методами CAM."""
        pass

    @abstractmethod
    def detect(self, image, conf_threshold: float = 0.25) -> list:
        """Выполняет инференс и возвращает список найденных объектов."""
        pass


class YOLODetector(BaseDetector):
    """
    Реализация детектора для одностадийного семейства YOLO (поддерживает v8 и v11).
    """
    
    def __init__(self, version: str = "v8", weights_path: str = None, device: str = None):
        self.version = version.lower()
        super().__init__(weights_path, device)

    def load_model(self):
        torch.serialization.add_safe_globals([DetectionModel])
        
        if self.weights_path:
            path = self.weights_path
        else:
            path = f"data/weights/yolo{self.version}n.pt"
            
        self.model = YOLO(path).to(self.device)
        self.cam_model = self.model.model.to(self.device)
        self.class_names = self.model.names
        
        # Прогоняем фиктивный тензор с включенными градиентами, чтобы 
        # YOLO сгенерировала внутренние слои (anchors, strides) как обычные тензоры.
        self.cam_model.eval()
        dummy_input = torch.zeros(1, 3, 640, 640, device=self.device)
        with torch.enable_grad():
            _ = self.cam_model(dummy_input)

    def get_cam_layers(self) -> dict:
        cam_layers = {}
        for idx, layer in enumerate(self.cam_model.model): 
            name = layer.__class__.__name__
            if any(k in name for k in ["Conv", "C2f", "SPPF", "C3k2"]):
                cam_layers[f"{idx}: {name}"] = layer
        return cam_layers

    def detect(self, image, conf_threshold: float = 0.25) -> list:
        with torch.no_grad():
            results = self.model.predict(source=image, conf=conf_threshold, verbose=False)
        
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "class_id": cls_id,
                    "confidence": float(box.conf[0]),
                    "class_name": self.class_names[cls_id]
                })
        return detections


class SSDDetector(BaseDetector):
    """Заглушка для интеграции архитектуры Single Shot Multibox Detector."""
    
    def load_model(self):
        raise NotImplementedError("Интеграция SSD находится в планах разработки.")

    def get_cam_layers(self) -> dict:
        raise NotImplementedError("Интеграция SSD находится в планах разработки.")

    def detect(self, image, conf_threshold: float = 0.25) -> list:
        raise NotImplementedError("Интеграция SSD находится в планах разработки.")


class ResNetDetector(BaseDetector):
    """Заглушка для интеграции архитектур на базе ResNet."""
    
    def load_model(self):
        raise NotImplementedError("Интеграция архитектур ResNet находится в планах разработки.")
        
    def get_cam_layers(self) -> dict:
        raise NotImplementedError("Интеграция архитектур ResNet находится в планах разработки.")

    def detect(self, image, conf_threshold: float = 0.25) -> list:
        raise NotImplementedError("Интеграция архитектур ResNet находится в планах разработки.")
