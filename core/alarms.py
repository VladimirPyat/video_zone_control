import logging
import time
import supervision as sv

logger = logging.getLogger(__name__)


class AlarmMonitor:
    """Класс для мониторинга тревоги
    Включается при обнаружении объекта в запретной зоне
    Отключается через установленный промежуток времени после того как объект покинул запретную зону
    """
    def __init__(self, duration_sec: int = 3):
        self.duration_sec = duration_sec
        self.is_alarm = False
        self._last_violation_time = None

    def update(self, violations: sv.Detections) -> bool:
        """
        Обновляет состояние тревоги.
        """
        current_time = time.time()

        # если есть нарушения - включаем тревогу и обновляем время
        if not violations.is_empty():
            self.is_alarm = True
            self._last_violation_time = current_time
            logger.info("Режим тревоги включен")
            return self.is_alarm

        # если нарушений нет, но тревога была включена - проверяем таймер
        if self.is_alarm and self._last_violation_time is not None:
            if current_time - self._last_violation_time >= self.duration_sec:
                self.is_alarm = False
                self._last_violation_time = None
                logger.info("Режим тревоги выключен")

        return self.is_alarm