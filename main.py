import cv2
import logging

import numpy as np
import yaml

from pathlib import Path
import supervision as sv

from core.alarms import AlarmMonitor
from core.zone_check import ZoneCrossingChecker
from detection.yolo_detector import YoloDetector
from image_io.frame_labeling import FrameLabeling
from image_io.frame_multilabeling import FrameMultiLabeling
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


def zone_monitor_process(zones_fullpath : Path,
                         video_fullpath : Path | str,
                         detector, skip_frames : int,
                         zone_crossing,
                         alarm_monitor,
                         image_multilabeling,
                         frames_viewer
                         ):
    with VideoFrameGenerator(video_fullpath, skip_frames=skip_frames) as gen:
        # установка зон
        if not Path(zones_fullpath).exists():
            # запускаем разметку если нет файла
            first_frame = next(gen)
            zones_setup(frames_viewer, first_frame, zones_fullpath)

        zones = load_zones_from_json(zones_fullpath)
        polygon_points = zones[0]           # берем первую зону - она по заданию одна
        alarm_zone = sv.PolygonZone(
            polygon=polygon_points,
            triggering_anchors=[sv.Position.BOTTOM_CENTER, sv.Position.CENTER_RIGHT]  # анкерные точки для триггера
        )

        #запускаем видео
        for frame in gen:
            if frame is not None:

                # детекция
                detections = detector.predict(frame)        # → sv.Detections

                # проверка нарушений
                violations = zone_crossing.check(detections, alarm_zone)  # → sv.Detections (фильтр)

                # управление тревогой
                is_alarm_active = alarm_monitor.update(violations)

                # визуализация боксов, тревоги и зоны
                display_frame = image_multilabeling.annotate(
                    image=frame,
                    alarm_zone=alarm_zone,
                    detections=detections,
                    violations=violations,
                    is_alarm=is_alarm_active
                )

                # отображение
                frames_viewer.cv_show_image(display_frame)

                # сохранение тревог


    cv2.waitKey(0)
    cv2.destroyAllWindows()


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
    detector = YoloDetector(model_path=detection_model, conf_threshold=detection_conf, device="cuda:0")
    #detector = YoloDetector(model_path=detection_model, conf_threshold=detection_conf)

    zone_crossing = ZoneCrossingChecker()

    alarm_duration_sec = config.get("processing", {}).get("alarm_duration_sec", 3)
    alarm_monitor = AlarmMonitor(duration_sec=config["processing"]["alarm_duration_sec"])

    image_labeling = FrameLabeling()
    image_multilabeling = FrameMultiLabeling(config)
    frames_viewer= FramesViewer()

    # основной процесс
    zone_monitor_process(zones_fullpath, video_fullpath, detector, skip_frames,
                         zone_crossing, alarm_monitor, image_multilabeling, frames_viewer)