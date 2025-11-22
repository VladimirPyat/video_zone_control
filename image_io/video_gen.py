import cv2
import logging

import numpy as np

from image_io.frame_labeling import FrameLabeling
from image_io.frames_show import FramesViewer

logger = logging.getLogger(__name__)


class VideoFrameGenerator:
    """
    Создает объект генератор кадров видео. Использует библиотеку OpenCV.
    используем контекстный менеджер для корректного закрытия видеопотока:
    with VideoFrameGenerator(video_path) as gen:
        for frame in gen:
        <обработка кадра>
    """
    def __init__(self, video_path: str, skip_frames: int = 0):
        self.video_path = video_path
        self.skip_frames = skip_frames
        self.frame_index = 1
        self._capture = None


    def __enter__(self):
        self._capture = cv2.VideoCapture(self.video_path)
        if not self._capture.isOpened():
            logger.error(f"Не удалось открыть видео: {self.video_path}")
            raise IOError(f"Не удалось открыть видео: {self.video_path}")

        logger.debug(f"Открыто видео {self.video_path}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._capture is not None:
            self._capture.release()

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        while True:
            ret, frame = self._capture.read()
            if not ret:
                logger.debug("Видео закончилось")
                raise StopIteration

            self.frame_index += 1
            # Возвращаем кадр, если его индекс делится на (skip_frames)
            if self.frame_index % self.skip_frames == 0:
                logger.debug(f"Возвращаем кадр #{self.frame_index}")
                return frame


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG)
    video_path = "/work/control_area_task/_video_files/test.mp4"
    video_gen = VideoFrameGenerator(video_path)
    image_labeling = FrameLabeling()
    frames_show = FramesViewer()

    with VideoFrameGenerator(video_path, skip_frames=3) as gen:
        for frame in gen:
            if frame is not None:
                image_labeling.draw_box(frame, (500, 500, 200, 200))
                image_labeling.draw_alarm_text(frame, "TEST ALARM")
                frames_show.cv_show_image(frame)

    cv2.waitKey(0)
    cv2.destroyAllWindows()