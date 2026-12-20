"""Image variants, region masks and the cached arrays used by every experiment.

Variants (all uint8, IMG_SIZE x IMG_SIZE):
    standard  stretched resize (what the models are trained on)
    aspect    padded to a square with zeros, then resized            RQ4 (a)
    noise     zero-valued bytes replaced by uniform noise, stretched RQ4 (b)
    both      padded to a square, all zeros replaced by noise        RQ4 (c)
    control   same NUMBER of non-zero bytes replaced by noise, stretched
              (separates "needs the padding" from "breaks under any noise")

Edits are applied at the original resolution, before resizing.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.config import HEADER_BYTES, IMG_SIZE, ProjectPaths, default_root

VARIANTS = ("standard", "aspect", "noise", "both", "control")
# Never used in training: they test whether robustness carries over to new modifications.
HELDOUT = ("fill", "overlay", "zeropad")
REGIONS = ("content", "header", "artifact")


def resize(arr: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))


def pad_to_square(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top : top + h, left : left + w] = arr
    return canvas


def zeros_to_noise(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    mask = out == 0
    out[mask] = rng.integers(0, 256, int(mask.sum()), dtype=np.uint8)
    return out


def content_to_noise(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace one contiguous run of non-zero bytes, as long as the zero bytes are many."""
    out = arr.copy().ravel()
    nonzero = np.flatnonzero(out)
    n = min(out.size - nonzero.size, nonzero.size)
    if n:
        start = int(rng.integers(nonzero.size))
        picked = nonzero[(start + np.arange(n)) % nonzero.size]
        out[picked] = rng.integers(0, 256, n, dtype=np.uint8)
    return out.reshape(arr.shape)


def make_variant(arr: np.ndarray, variant: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if variant == "standard":
        return resize(arr)
    if variant == "aspect":
        return resize(pad_to_square(arr))
    if variant == "noise":
        return resize(zeros_to_noise(arr, rng))
    if variant == "both":
        return resize(zeros_to_noise(pad_to_square(arr), rng))
    if variant == "control":
        return resize(content_to_noise(arr, rng))
    if variant == "fill":  # zero bytes become one constant byte
        return resize(np.where(arr == 0, rng.integers(1, 256), arr).astype(np.uint8))
    if variant in ("overlay", "zeropad"):  # append 30% more rows: random bytes or zeros
        extra = np.zeros((int(np.ceil(0.3 * arr.shape[0])), arr.shape[1]), dtype=np.uint8)
        if variant == "overlay":
            extra = rng.integers(0, 256, extra.shape, dtype=np.uint8)
        return resize(np.vstack([arr, extra]))
    raise ValueError(f"Unknown variant: {variant}")


def area_weights(n: int) -> np.ndarray:
    """IMG_SIZE x n matrix of exact source-pixel overlaps (Pillow's BOX filter rounds to whole pixels)."""
    edges = np.linspace(0, n, IMG_SIZE + 1)
    px = np.arange(n)
    overlap = np.minimum(edges[1:, None], px + 1) - np.maximum(edges[:-1, None], px)
    return (np.clip(overlap, 0, None) * IMG_SIZE / n).astype(np.float32)


def region_masks(arr: np.ndarray) -> np.ndarray:
    """Soft masks (content, header, artifact) for the stretched resize; they sum to 1 per pixel.

    The header is often under one output row tall, so each output pixel stores the fraction
    of its source area in each region instead of a hard nearest-neighbour label. Zero bytes
    inside the header rows count as header.
    """
    h, w = arr.shape
    header = np.zeros((h, w), dtype=np.float32)
    header[: int(np.ceil(HEADER_BYTES / w))] = 1.0
    artifact = ((arr == 0) & (header == 0)).astype(np.float32)

    wh, ww = area_weights(h), area_weights(w)
    hd, at = (wh @ m @ ww.T for m in (header, artifact))
    return np.stack([np.clip(1.0 - hd - at, 0, 1), hd, at])


def load_gray(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def build_cache(paths: ProjectPaths) -> None:
    from src.prepare_data import download_malimg

    df = pd.read_csv(paths.manifest_path)
    root = download_malimg(paths.raw_images_dir)  # no-op if already present
    out = {v: np.empty((len(df), IMG_SIZE, IMG_SIZE), dtype=np.uint8) for v in VARIANTS}
    test_idx = np.flatnonzero(df["split"] == "test")
    masks = np.empty((len(test_idx), 3, IMG_SIZE, IMG_SIZE), dtype=np.float16)
    test_pos = {int(i): k for k, i in enumerate(test_idx)}
    for i, fp in enumerate(tqdm(df["filepath"], desc="Caching variants")):
        arr = load_gray(root / fp)
        for v in VARIANTS:
            out[v][i] = make_variant(arr, v, seed=i)
        if i in test_pos:
            masks[test_pos[i]] = region_masks(arr)
    for v in VARIANTS:
        np.save(paths.cache_dir / f"{v}_{IMG_SIZE}.npy", out[v])
    np.save(paths.cache_dir / f"test_masks_{IMG_SIZE}.npy", masks)


def build_heldout_cache(paths: ProjectPaths) -> None:
    """Held-out modifications for every image (cross-validation tests on all of them)."""
    from src.prepare_data import download_malimg

    df = pd.read_csv(paths.manifest_path)
    root = download_malimg(paths.raw_images_dir)
    out = {v: np.empty((len(df), IMG_SIZE, IMG_SIZE), dtype=np.uint8) for v in HELDOUT}
    for i, fp in enumerate(tqdm(df["filepath"], desc="Caching held-out modifications", mininterval=10)):
        arr = load_gray(root / fp)
        for v in HELDOUT:
            out[v][i] = make_variant(arr, v, seed=i)
    for v in HELDOUT:
        np.save(paths.cache_dir / f"{v}_{IMG_SIZE}.npy", out[v])


def load_split(paths: ProjectPaths, split: str, variant: str = "standard"):
    """Return (float images N x 1 x H x W in [-1, 1], labels, manifest rows)."""
    df = pd.read_csv(paths.manifest_path)
    idx = np.flatnonzero(df["split"] == split)
    images = np.load(paths.cache_dir / f"{variant}_{IMG_SIZE}.npy", mmap_mode="r")[idx]
    rows = df.iloc[idx].reset_index(drop=True)
    return to_tensor(images), torch.tensor(rows["label_id"].to_numpy()), rows


def to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(images, dtype=np.float32))[:, None] / 127.5 - 1.0


def load_test_masks(paths: ProjectPaths) -> torch.Tensor:
    return torch.from_numpy(np.load(paths.cache_dir / f"test_masks_{IMG_SIZE}.npy").astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cache resized variants and region masks.")
    ap.add_argument("--drive-root", type=type(default_root()), default=default_root())
    p = ProjectPaths(ap.parse_args().drive_root)
    p.ensure_dirs()
    build_cache(p)
