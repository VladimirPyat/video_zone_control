import supervision as sv

class ZoneCrossingChecker:
    """
    Проверяет, какие объекты из detections находятся внутри заданной зоны.
    """
    def __init__(self):
        self.cross_detections = None

    def check(self, detections: sv.Detections, alarm_zone: sv.PolygonZone) -> sv.Detections:
        """
        Возвращает подмножество detections, чьи анкерные точки (например, BOTTOM_CENTER)
        находятся внутри alarm_zone.
        """
        if detections.is_empty():
            return detections  

        triggers = alarm_zone.trigger(detections)
        self.cross_detections = detections[triggers]
        return self.cross_detections