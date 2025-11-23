import cv2
import logging

import numpy as np
import yaml

from pathlib import Path
import supervision as sv

from image_io.frame_labeling import FrameLabeling
from image_io.frames_show import FramesViewer
from image_io.video_gen import VideoFrameGenerator
from utils.path_utils import get_file_path
from utils.text_utils import load_zones_from_json
from zones.ZonesSetup import ZoneSetup


def load_config(config_path: str = "config.yaml") -> dict:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Ошибка в формате YAML: {e}")
    except Exception as e:
        raise RuntimeError(f"Не удалось загрузить конфиг: {e}")


def zones_setup(viewer, backgr_frame : np.ndarray, fullpath):
    output_path_str = str(fullpath)
    output_base = output_path_str.removesuffix(".json") if output_path_str.endswith(".json") else output_path_str
    markup_app = ZoneSetup(viewer, backgr_frame, output_base)
    markup_app.run()


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    config = load_config()

    # получаем пути
    video_fullpath = "./_video_files/test.mp4"
    zones_fullpath = get_file_path(config, "zones", ".json")
    alarms_fullpath = get_file_path(config, "alarms", ".csv")

    # инициализация модулей
    video_gen = VideoFrameGenerator(video_fullpath)
    skip_frames =  config.get("processing", {}).get("skip_frames", 3)

    detection_model = config.get("detector", {}).get("model", 'yolov8n.pt')
    detection_conf = config.get("detector", {}).get("conf_threshold", 0.5)
    detector = YoloDetector(model_path=config["model"]["weights"], conf_threshold=detection_conf)

    zone_crossing = ZoneCrossingChecker()

    alarm_duration_sec = config.get("processing", {}).get("alarm_duration_sec", 3)
    alarm_monitor = AlarmMonitor(duration_sec=config["processing"]["alarm_duration_sec"])

    image_labeling = FrameLabeling()
    image_multilabeling = FrameMultiLabeling()
    frames_viewer= FramesViewer()

    # основной процесс
    with VideoFrameGenerator(video_fullpath, skip_frames=skip_frames) as gen:
        # установка зон
        if not Path(zones_fullpath).exists():
            # запускаем разметку если нет файла
            first_frame = next(gen)
            zones_setup(frames_viewer, first_frame, zones_fullpath)

        zones = load_zones_from_json(zones_fullpath)
        polygon_points = zones[0]           # берем первую зону - она по заданию одна
        alarm_zone = sv.PolygonZone(polygon_points)

        #запускаем видео
        for frame in gen:
            if frame is not None:
                # image_labeling.draw_box(frame, (500, 500, 200, 200))
                # image_labeling.draw_alarm_text(frame, "TEST ALARM")
                # frame = sv.draw_polygon(
                #     scene=frame,
                #     polygon=polygon_points,
                #     color=sv.Color.RED,
                #     thickness=2
                # )

                # 1. Детекция
                detections = detector.predict(frame)        # → sv.Detections

                # 2. Проверка нарушений
                violations = zone_crossing.check(detections, alarm_zone)  # → sv.Detections (фильтр)

                # 3. Управление тревогой
                is_alarm_active = alarm_monitor.update(violations)

                # 4. Визуализация боксов, тревоги и зоны
                display_frame = image_multilabeling.annotate(
                    frame=frame,
                    alarm_zone=alarm_zone,
                    detections=detections,
                    violations=violations,
                    is_alarm_active=is_alarm_active
                )

                # 5. Отображение
                frames_viewer.cv_show_image(display_frame)

    cv2.waitKey(0)
    cv2.destroyAllWindows()