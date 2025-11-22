import cv2
import numpy as np

class FramesViewer:
    def __init__(self):
        self.image = None


    def cv_show_image(self, image : np.ndarray, title = '', delay = 1):
        self.image = image
        if self.image is not None:
            cv2.imshow(title, self.image)
            cv2.waitKey(delay)
