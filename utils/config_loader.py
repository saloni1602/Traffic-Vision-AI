"""
utils/config_loader.py
Loads and validates the YAML configuration file.
"""

import yaml
from pathlib import Path
from loguru import logger


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Configuration loaded from {config_path}")
    return config


def get_vehicle_class_ids(config: dict) -> list[int]:
    """Return list of COCO class IDs for vehicles."""
    return list(config["vehicle_classes"].values())