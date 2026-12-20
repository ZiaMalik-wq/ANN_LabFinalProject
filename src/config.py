"""Shared configuration constants and path helpers for Colab and local runs."""

import os
from dataclasses import dataclass
from pathlib import Path

# Image & training defaults (locked on Day 1)
MALEVIS_SLUG: str = "nimit5/malevis-dataset"  # external dataset, 224x224 RGB
IMG_SIZE: int = 128
IN_CHANNELS: int = 1
SEEDS: tuple[int, ...] = (42, 123, 456)
NUM_CLASSES: int = 25
HEADER_BYTES: int = 1024  # Top rows covering first 1,024 bytes = PE header approximation

MODEL_NAMES: tuple[str, ...] = ("resnet18", "mobilenetv2", "smallcnn")  # large -> small
MODEL_LABELS: dict[str, str] = {
    "resnet18": "ResNet-18 (large)",
    "mobilenetv2": "MobileNetV2 (medium)",
    "smallcnn": "Small CNN (small)",
}

# Deduplication & split defaults
# 16x16 = 256-bit pHash. The default 64-bit hash is too coarse for byteplots: at distance <= 4 it
# merges all 142 distinct Obfuscator.AD images into one group.
PHASH_SIZE: int = 16
DEFAULT_PHASH_THRESHOLD: int = 4  # Hamming distance <= 4 of 256 bits treated as near-duplicate
MIN_EVAL_IMAGES: int = 5  # families that cannot give val and test this many each stay in train only
SPLIT_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Default Google Drive root inside Colab
DEFAULT_DRIVE_ROOT: str = "/content/drive/MyDrive/malimg_shortcuts"


def default_root() -> Path:
    """Shared Drive folder inside Colab, the repository folder everywhere else."""
    drive = Path(DEFAULT_DRIVE_ROOT)
    return drive if drive.exists() else Path(__file__).resolve().parents[1]


KAGGLE_DATASET_SLUG: str = "ikrambenabd/malimg-original"


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved directory layout inside Drive or a local workspace."""

    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_images_dir(self) -> Path:
        # Colab points this at local disk: reading thousands of small files from Drive is slow.
        return Path(os.environ.get("MALIMG_RAW_DIR", self.data_dir / "malimg"))

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.csv"

    @property
    def dedup_report_path(self) -> Path:
        return self.results_dir / "dedup_report.json"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_images_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
