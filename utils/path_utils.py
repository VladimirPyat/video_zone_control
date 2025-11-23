from pathlib import Path


def get_file_path(config_dict: dict, key: str, suffix: str = None) -> Path:
    """
    Формирует полный путь к файлу на основе конфига.
    """
    directory = Path(config_dict["paths"][key])
    filename_base = config_dict["filenames"][key]
    return (directory / filename_base).with_suffix(suffix) if suffix is not None else directory / filename_base