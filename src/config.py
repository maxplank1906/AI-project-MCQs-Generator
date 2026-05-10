"""Project paths and defaults for preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ProjectConfig:
    random_seed: int = 42
    processed_data_dir: Path = field(default_factory=lambda: Path("data/processed"))
    reports_dir: Path = field(default_factory=lambda: Path("reports"))
    raw_data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    required_columns: list[str] = field(
        default_factory=lambda: ["article", "question", "A", "B", "C", "D"]
    )
    answer_labels: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])


DEFAULT_CONFIG = ProjectConfig()
