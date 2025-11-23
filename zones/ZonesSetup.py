import cv2
import json
import logging
import numpy as np

from typing import List

from image_io.frames_show import FramesViewer

logger = logging.getLogger(__name__)


class ZoneSetup:
    """
    Скрипт для разметки отслеживаемых зон на кадре видео.
    Позволяет задать зону в виде полигона с помощью кликов мыши поверх кадра видео.
    Минимальное количество точек - 3.
    Результат сохраняется в JSON-файл.

    Атрибуты:
        background (np.ndarray): фоновое изображение для разметки
        output_filename (str): базовое имя файла для сохранения (без расширения)
        current_polygon (List[List[int]]): временно накапливаемые точки текущего полигона
        zones (List[List[List[int]]]): список завершённых зон
        window_name (str): имя окна OpenCV (только ASCII-символы!)
        _is_finished (bool): флаг завершения разметки

    Методы:
        run() — запускает интерактивную разметку
        _mouse_callback() — обработка кликов мыши
        _render_and_show() — отрисовка текущего состояния
        _save() — сохранение зон в JSON и скриншота
    """
    def __init__(self, frame_viewer : FramesViewer, background_image: np.ndarray, output_filename: str = "restricted_zones"):
        self.background = background_image
        self.output_filename = output_filename
        self.current_polygon: List[List[int]] = []
        self.zones: List[List[List[int]]] = []
        self.viewer = frame_viewer
        self.window_name = "ZoneSetup"
        self._is_finished = False

    def _mouse_callback(self, event, x, y, flags, param):
        """Обработчик событий мыши."""
        if self._is_finished:
            return

        # Левая кнопка - добавляем точку
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_polygon.append([x, y])
            self._render_and_show()

        # Правая кнопка - завершаем
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self.current_polygon) < 3:
                logger.warning("Недостаточно точек для завершения зоны. Нужно минимум 3.")
                self._is_finished = True
                return

            self.zones.append(self.current_polygon.copy())
            self.current_polygon.clear()
            final_frame = self._render_and_show()
            self._save(final_frame)
            self._is_finished = True


    def _render_and_show(self):
        """Рендерит кадр с разметкой и показывает через viewer."""
        display = self.background.copy()

        # Завершённые зоны — красные полигоны
        if len(self.zones) > 0:
            for zone in self.zones:
                pts = np.array(zone, np.int32)
                cv2.polylines(display, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

        # Текущие точки — синие кружки с номерами
        if len(self.current_polygon) > 0:
            for i, (x, y) in enumerate(self.current_polygon):
                cv2.circle(display, (x, y), 5, (255, 0, 0), -1)
                cv2.putText(display, str(i), (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        self.viewer.cv_show_image(display, title=self.window_name, delay=1)
        return display

    def _save(self, screenshot : np.ndarray):
        """Сохраняет зоны и скриншот, закрывает окно."""
        try:
            # Сохраняем JSON
            json_name = f"{self.output_filename}.json"
            with open(json_name, "w") as f:
                json.dump({"zones": self.zones}, f, indent=2)

            # Сохраняем скриншот
            screenshot_name = f"{self.output_filename}.jpg"
            self.viewer.cv_save_image(screenshot_name, screenshot)

            logger.info(f"Зоны успешно сохранены в {json_name} и {screenshot_name}")
        except Exception as e:
            raise IOError(f"Ошибка при сохранении зон: {e}")


    def run(self):
        cv2.namedWindow(self.window_name, cv2.WND_PROP_AUTOSIZE)
        self._render_and_show()
        logger.debug("Разметка зон запущена")
        print("  Левый клик — добавить точку")
        print("  Правый клик — сохранить (минимум 3 точки)")

        try:
            self._render_and_show()
            cv2.setMouseCallback(self.window_name, self._mouse_callback)
            # Ждём кликов
            while not self._is_finished:
                cv2.waitKey(50)

        except Exception as e:
            logger.error(f"Ошибка при калибровке зон: {e}")
            raise RuntimeError(f"Ошибка при калибровке зон: {e}")
        finally:
            logger.debug("Калибровка завершена.")
            cv2.destroyWindow(self.window_name)

        if not self.zones:
            raise RuntimeError("Зоны не заданы. Нужно минимум 3 точки.")