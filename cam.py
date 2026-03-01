import cv2
import torch
import numpy as np

from pytorch_grad_cam import (
	GradCAM,
	GradCAMPlusPlus,
	XGradCAM,
	EigenCAM,
)
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


CAM_METHODS = {
	"Grad-CAM": GradCAM,
	"Grad-CAM++": GradCAMPlusPlus,
	"XGradCAM": XGradCAM,
	"Eigen-CAM": EigenCAM,
}


class YOLOClassTarget:
	def __init__(self, class_id):
		self.class_id = class_id

	def __call__(self, model_output):
		if isinstance(model_output, (list, tuple)):
			model_output = model_output[0]

		objectness = model_output[..., 4]
		class_scores = model_output[..., 5 + self.class_id]

		return (objectness * class_scores).sum()


def compute_global_cam(
	cam_method,
	model,
	image,                  
	target_layer,
	class_id: int
):
	img = np.array(image).astype(np.float32) / 255.0
	input_tensor = (
		torch.from_numpy(img)
		.permute(2, 0, 1)
		.unsqueeze(0)
		.to(next(model.parameters()).device)
		.clone()
		.requires_grad_(True)
	)

	cam = cam_method(
		model=model,
		target_layers=[target_layer]
	)

	targets = [YOLOClassTarget(class_id)]

	grayscale_cam = cam(
		input_tensor=input_tensor,
		targets=targets
	)[0]

	visualization = show_cam_on_image(
		img,
		grayscale_cam,
		use_rgb=True
	)

	return visualization
