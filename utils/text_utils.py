import json
import logging
from pathlib import Path
from typing import List
import numpy as np

logger = logging.getLogger(__name__)


def load_zones_from_json(json_path: str | Path) -> List[np.ndarray]:
    """
    Загружает зоны из JSON-файла.
    Возвращает список массивов формы (N, 2) типа int.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (IOError, OSError) as e:
        logger.error(f"Не удалось прочитать файл зон: {json_path} — {e}")
        raise RuntimeError(f"Файл зон не найден или недоступен: {json_path}") from e
    except json.JSONDecodeError as e:
        logger.error(f"Некорректный JSON в файле зон: {json_path} — {e}")
        raise ValueError(f"Файл зон содержит невалидный JSON: {json_path}") from e


    zones = []
    for i, zone in enumerate(data["zones"]):
        try:
            poly = np.array(zone, dtype=np.int32)
            if poly.ndim != 2 or poly.shape[1] != 2:
                raise ValueError(f"Зона {i} имеет неверную форму: ожидалось (N, 2), получено {poly.shape}")
            zones.append(poly)
        except Exception as e:
            logger.error(f"Ошибка в зоне {i} файла {json_path}: {e}")
            raise ValueError(f"Некорректная зона в файле: {json_path}") from e

    return zones
