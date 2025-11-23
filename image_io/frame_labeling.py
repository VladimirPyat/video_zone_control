import cv2
import numpy as np

from typing import List, Tuple


class FrameLabeling:
    """ Класс для разметки кадров видео:
    - Отрисовка прямоугольника
    - Нанесение текста
    """

    @staticmethod
    def draw_box(image, xyxy : Tuple[int, int, int, int], color=(0, 255, 0), thickness=2):
        x1, y1, x2, y2 = xyxy
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    @staticmethod
    def draw_alarm_text(image, text="ALARM!", color=(0, 0, 255), pos=None):
        if pos is None:
            # Выводим текст по центру внизу по умолчанию
            height, width = image.shape[:2]
            pos = (width // 2, height - height // 10)
        cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

