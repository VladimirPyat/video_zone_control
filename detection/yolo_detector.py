import numpy as np
import supervision as sv
from torch.xpu import device

from ultralytics import YOLO


class YoloDetector:
    """Класс для детекции объектов с помощью YOLOv8. По умолчанию обнаруживаем людей"""
    def __init__(self, model_path, conf_threshold=0.5, detected_classes=(0,), device='cpu'):
        self.model = YOLO(model_path)
        self.conf = conf_threshold
        self.classes = detected_classes
        self.device = device

    def predict(self, image : np.ndarray):
        result = self.model.predict(image, verbose=False, conf=self.conf, classes=self.classes, device=self.device)[0]
        return sv.Detections.from_ultralytics(result)


