"""Load project settings from config.yaml at the project root."""

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

REQUIRED_KEYS = ["seed", "data", "training", "quick", "evaluation", "visualization", "output"]


@lru_cache(maxsize=None)
def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Read config.yaml and return it as a dictionary.

    The result is cached, so the file is only read once per run no matter
    how many modules call this.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If a required top-level section is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"config.yaml is missing required sections: {missing}")

    return config


if __name__ == "__main__":
    import pprint

    pprint.pprint(load_config(), sort_dicts=False)
