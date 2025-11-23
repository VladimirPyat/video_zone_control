import numpy as np
import supervision as sv


class FrameMultiLabeling:
    """
    Класс для визуализации:
    - запрещённой зоны,
    - всех детекций,
    - нарушителей,
    - тревоги.
    """

    def __init__(self, config):
        self.annotated = None
        self.violation_color = sv.Color.RED
        self.detection_color = sv.Color.GREEN
        self.zone_color = sv.Color.RED
        self._alarm_text = config.get("processing", {}).get("alarm_text", "ALARM!")

    def annotate(
            self,
            image: np.ndarray,
            alarm_zone: sv.PolygonZone,
            detections: sv.Detections,
            violations: sv.Detections,
            is_alarm: bool
    ) -> np.ndarray:
        """
        Наносит всю разметку на копию изображения.
        Возвращает аннотированный кадр.
        """
        self.annotated = image.copy()

        self._draw_zone(alarm_zone)
        if not detections.is_empty():
            self._draw_boxes(detections, color=self.detection_color)
        if not violations.is_empty():
            self._draw_boxes(violations, color=self.violation_color, thickness=3)
        if is_alarm:
            self._draw_alarm_text()

        result = self.annotated
        self.annotated = None  # очищаем состояние после использования
        return result

    def _draw_zone(self, zone: sv.PolygonZone) -> None:
        """Рисует полигон зоны на self.annotated."""
        self.annotated = sv.draw_polygon(
            scene=self.annotated,
            polygon=zone.polygon,
            color=self.zone_color,
            thickness=2
        )

    def _draw_boxes(self, detections: sv.Detections, color: sv.Color, thickness: int = 2) -> None:
        """Рисует bounding boxes на self.annotated."""
        annotator = sv.BoxAnnotator(color=color, thickness=thickness)
        self.annotated = annotator.annotate(scene=self.annotated, detections=detections)

    def _draw_alarm_text(self) -> None:
        """Рисует текст тревоги на self.annotated."""
        # Выводим текст по центру внизу по умолчанию
        height, width = self.annotated.shape[:2]
        x, y = width // 2, height - height // 10
        self.annotated = sv.draw_text(
            scene=self.annotated,
            text=self._alarm_text,
            text_anchor=sv.Point(x , y),
            background_color=sv.Color.RED,
            text_color=sv.Color.WHITE,
            text_thickness=2,
            text_scale=1.0
        )