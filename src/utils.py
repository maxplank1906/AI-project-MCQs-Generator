"""Small helpers for preprocessing CLI."""

from __future__ import annotations

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)


def setup_logger(name: str = "preprocessing") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)
    return logger


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
