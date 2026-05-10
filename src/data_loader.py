"""Load train/val/test CSV splits for preprocessing."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from .config import ProjectConfig


def load_all_splits(
    config: ProjectConfig,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, object]]]:
    splits: Dict[str, pd.DataFrame] = {}
    load_report: Dict[str, Dict[str, object]] = {}
    for name in ("train", "val", "test"):
        path = config.raw_data_dir / f"{name}.csv"
        if path.is_file():
            df = pd.read_csv(path)
            splits[name] = df
            load_report[name] = {"rows": len(df), "source": str(path.resolve())}
    if not splits:
        raise FileNotFoundError(
            f"No CSV splits found under {config.raw_data_dir}. "
            "Expected train.csv, val.csv, and/or test.csv."
        )
    return splits, load_report
