import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class YOLOTarget:
    """Целевая функция для глобального CAM (выделение всех признаков класса)."""
    
    def __init__(self, class_id: int):
        self.class_id = class_id

    def __call__(self, model_output):
        if isinstance(model_output, (list, tuple)):
            model_output = model_output[0]
            
        class_scores = model_output[:, 4 + self.class_id, :]
        return class_scores.sum()


class YOLOLocalTarget:
    """
    Целевая функция для локального CAM.
    Фокусируется строго на лучшем якоре (anchor), сгенерировавшем предсказание.
    """
    def __init__(self, class_id: int, target_bbox: list):
        self.class_id = class_id
        self.target_bbox = target_bbox  # [x1, y1, x2, y2]

    def __call__(self, model_output):
        if isinstance(model_output, (list, tuple)):
            model_output = model_output[0]

        # Извлекаем координаты и преобразуем из (cx, cy, w, h) в (x1, y1, x2, y2)
        pred_boxes = model_output[0, :4, :]
        cx, cy, w, h = pred_boxes[0], pred_boxes[1], pred_boxes[2], pred_boxes[3]
        
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        tx1, ty1, tx2, ty2 = self.target_bbox

        # Вычисляем IoU
        inter_x1 = torch.max(x1, torch.tensor(tx1, device=x1.device))
        inter_y1 = torch.max(y1, torch.tensor(ty1, device=y1.device))
        inter_x2 = torch.min(x2, torch.tensor(tx2, device=x2.device))
        inter_y2 = torch.min(y2, torch.tensor(ty2, device=y2.device))

        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
        pred_area = w * h
        target_area = (tx2 - tx1) * (ty2 - ty1)
        iou = inter_area / (pred_area + target_area - inter_area + 1e-6)

        class_scores = model_output[0, 4 + self.class_id, :]

        # Находим индекс одного якоря с максимальным пересечением и высокой уверенностью
        best_anchor_idx = torch.argmax(class_scores * iou)
        
        # Возвращаем оценку ТОЛЬКО этого конкретного якоря.
        # Это отсекает фоновый шум от других предсказаний.
        return class_scores[best_anchor_idx]


class XAIExplainer:
    """ООП-обертка для генерации визуальных объяснений."""
    
    def __init__(self, detector):
        self.detector = detector
        self.available_methods = {
            "Grad-CAM": GradCAM,
            "Grad-CAM++": GradCAMPlusPlus,
            "Eigen-CAM": EigenCAM,
        }

    def get_method_names(self) -> list:
        return list(self.available_methods.keys())

    def generate(self, image, method_name: str, target_layer, class_id: int, target_bbox: list = None):
        """Генерирует тепловую карту для заданного метода и слоя."""
        if method_name not in self.available_methods:
            raise ValueError(f"Метод {method_name} не поддерживается.")
            
        cam_cls = self.available_methods[method_name]
        cam = cam_cls(model=self.detector.cam_model, target_layers=[target_layer])
        
        img_normalized = np.array(image).astype(np.float32) / 255.0
        input_tensor = (
            torch.from_numpy(img_normalized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.detector.device)
            .clone()
            .requires_grad_(True)
        )

        # Если передана конкретная рамка — используем локальный таргет (кроме Eigen-CAM)
        if method_name != "Eigen-CAM" and target_bbox is not None:
            targets = [YOLOLocalTarget(class_id, target_bbox)]
        else:
            targets = [YOLOTarget(class_id)]

        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
        visualization = show_cam_on_image(img_normalized, grayscale_cam, use_rgb=True)
        
        return visualization
