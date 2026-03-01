import cv2
import json
import numpy as np
from torchvision import transforms
import torch
from model import DEVICE


def draw_boxes(image, detections):
	"""
	Рисует bbox'ы на изображении
	"""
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


def preprocess(image):
	transform = transforms.Compose([
		transforms.Resize((224, 224)),
		transforms.ToTensor(),
		transforms.Normalize(
			mean=[0.485, 0.456, 0.406],
			std=[0.229, 0.224, 0.225]
		)
	])
	return transform(image)


def to_rgb_numpy(image):
	return np.array(image).astype(np.float32) / 255.0


def load_classes(json_file):
	data = json.load(json_file)

	if isinstance(data, dict) and "classes" in data:
		return data["classes"]

	raise ValueError("classes.json должен содержать поле 'classes'")


def filter_bboxes_by_class(detections, class_id, conf_threshold=0.3):
	"""
	detections: list of dicts [{'bbox': [x1,y1,x2,y2], 'class_id': int, 'confidence': float}, ...]
	Возвращает только bbox выбранного класса с confidence выше порога
	"""
	filtered = [
		det for det in detections
		if det['class_id'] == class_id and det['confidence'] >= conf_threshold
	]
	return filtered
