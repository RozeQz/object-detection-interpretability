import numpy as np
import torch


def run_detection(model, image, conf_threshold=0.25):
    """
    Запускает детекцию YOLOv8
    Возвращает список bbox'ов
    """
    with torch.no_grad():
        results = model.predict(
            source=image,
            conf=conf_threshold,
            verbose=False
        )

    detections = []

    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "class_id": cls_id,
                "confidence": conf,
                "class_name": model.names[cls_id]
            })

    return detections
