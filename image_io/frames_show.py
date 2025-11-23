import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

class FramesViewer:
    """ Класс для отображения кадров видео при помощи библиотеки OpenCV"""
    def __init__(self):
        self.image = None


    def cv_show_image(self, image : np.ndarray, title = '', delay = 1, ):
        self.image = image
        if self.image is not None:
            cv2.imshow(title, self.image)
            cv2.waitKey(delay)

    def cv_put_text(self, text : str, image : np.ndarray=None, pos = None, color = (0, 0, 0), font_scale = 1, thickness = 2):
        if image is not None:
            self.image = image
        if self.image is not None:
            if pos is None:
                # Выводим текст по центру внизу по умолчанию
                height, width = image.shape[:2]
                pos = (width // 2, height - height // 10)
            cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

            return self.image


    def cv_show_image_w_text(self, image : np.ndarray, title = '', delay = 1, text : str = None, pos = None, text_color = (0, 0, 0)):
        self.image = image
        if self.image is not None:
            if text is not None:
                # Выводим текст
                self.cv_put_text(text, pos, text_color)

            # Отображаем кадр
            cv2.imshow(title, self.image)
            cv2.waitKey(delay)


    def cv_save_image(self, path : str, image : np.ndarray = None):
        try:
            if image is not None:
                cv2.imwrite(path, image)
            else:
                cv2.imwrite(path, self.image)
        except Exception as e:
            logger.error(f"Ошибка сохранения изображения: {e}")