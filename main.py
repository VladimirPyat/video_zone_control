import cv2
import logging
import yaml

from pathlib import Path
import supervision as sv

from image_io.frame_labeling import FrameLabeling
from image_io.frames_show import FramesViewer
from image_io.video_gen import VideoFrameGenerator
from utils.path_utils import get_file_path
from utils.text_utils import load_zones_from_json
from zones.ZonesSetup import ZoneSetup


def load_config(config_path: str = "config.yaml"):
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Ошибка в формате YAML: {e}")
    except Exception as e:
        raise RuntimeError(f"Не удалось загрузить конфиг: {e}")




if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    config = load_config()

    # получаем пути
    video_fullpath = "./_video_files/test.mp4"
    zones_fullpath = get_file_path(config, "zones", ".json")
    print(zones_fullpath)

    video_gen = VideoFrameGenerator(video_fullpath)
    image_labeling = FrameLabeling()
    frames_viewer= FramesViewer()

    with VideoFrameGenerator(video_fullpath, skip_frames=3) as gen:
        # калибровка
        if not Path(zones_fullpath).exists():
            # запускаем разметку
            first_frame = next(gen)
            output_path_str = str(zones_fullpath)
            if output_path_str.endswith(".json"):
                output_base = output_path_str.removesuffix(".json")

            markup_app = ZoneSetup(frames_viewer, first_frame, output_base)
            markup_app.run()


        #запускаем видео с тестовым отображением зон
        for frame in gen:
            if frame is not None:
                image_labeling.draw_box(frame, (500, 500, 200, 200))
                image_labeling.draw_alarm_text(frame, "TEST ALARM")

                zones = load_zones_from_json("zones/restricted_zones.json")
                polygon_points = zones[0]

                frame = sv.draw_polygon(
                    scene=frame,
                    polygon=polygon_points,
                    color=sv.Color.RED,
                    thickness=2
                )

                frames_viewer.cv_show_image(frame)

    cv2.waitKey(0)
    cv2.destroyAllWindows()