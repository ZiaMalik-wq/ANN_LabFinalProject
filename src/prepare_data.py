"""Day 1 pipeline: download Malimg, extract metadata, pHash-deduplicate, and freeze splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import (
    DEFAULT_PHASH_THRESHOLD,
    KAGGLE_DATASET_SLUG,
    MIN_EVAL_IMAGES,
    PHASH_SIZE,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ProjectPaths,
    default_root,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    """Disjoint-set structure for clustering near-duplicate pHashes."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _has_family_subdirs(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    subdirs = [d for d in directory.iterdir() if d.is_dir()]
    if len(subdirs) < 20:
        return False
    non_empty = sum(1 for d in subdirs if any(p.suffix.lower() in IMAGE_EXTS for p in d.iterdir() if p.is_file()))
    return non_empty >= 20


def find_family_root(search_dir: Path) -> Path:
    """Locate the directory whose immediate subdirectories are the 25 malware families."""
    if _has_family_subdirs(search_dir):
        return search_dir
    for candidate in sorted(search_dir.rglob("*")):
        if candidate.is_dir() and _has_family_subdirs(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find Malimg family subdirectories under {search_dir}")


def download_malimg(dest_dir: Path) -> Path:
    """Download Malimg via kagglehub if not already present under dest_dir."""
    if _has_family_subdirs(dest_dir):
        print(f"Found existing Malimg dataset at {dest_dir}")
        return dest_dir

    import kagglehub

    print(f"Downloading {KAGGLE_DATASET_SLUG} via kagglehub...")
    cached_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    family_root = find_family_root(cached_path)

    print(f"Copying family folders from {family_root} to {dest_dir}...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fam_dir in sorted(p for p in family_root.iterdir() if p.is_dir()):
        target_fam = dest_dir / fam_dir.name
        if not target_fam.exists():
            shutil.copytree(fam_dir, target_fam)

    return find_family_root(dest_dir)


def collect_records(family_root: Path) -> pd.DataFrame:
    """Read every grayscale image once to capture original metadata and pHash."""
    # Sort by name, not by path: Windows compares paths case-insensitively, which would swap the labels of
    # C2LOP.P and C2LOP.gen!g relative to Linux and silently mislabel models trained on Colab.
    family_dirs = sorted((d for d in family_root.iterdir() if d.is_dir()), key=lambda d: d.name)
    records: list[dict] = []

    for label_id, fam_dir in enumerate(family_dirs):
        img_files = sorted((p for p in fam_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                           key=lambda p: p.name)
        for img_path in tqdm(img_files, desc=f"[{label_id + 1}/{len(family_dirs)}] {fam_dir.name}", leave=False):
            with Image.open(img_path) as im:
                gray = im.convert("L")
                arr = np.asarray(gray, dtype=np.uint8)
                orig_h, orig_w = arr.shape
                pixel_md5 = hashlib.md5(f"{arr.shape}".encode() + arr.tobytes()).hexdigest()
                zero_frac = float(np.mean(arr == 0))
                phash_hex = str(imagehash.phash(gray, hash_size=PHASH_SIZE))

            records.append(
                {
                    "image_id": f"{fam_dir.name}/{img_path.stem}",
                    "filepath": f"{fam_dir.name}/{img_path.name}",
                    "family": fam_dir.name,
                    "label_id": label_id,
                    "orig_h": int(orig_h),
                    "orig_w": int(orig_w),
                    "zero_frac": round(zero_frac, 6),
                    "phash": phash_hex,
                    "pixel_md5": pixel_md5,
                }
            )

    return pd.DataFrame(records)


def cluster_phashes(phash_list: list[str], threshold: int) -> tuple[np.ndarray, dict]:
    """Group images whose pHash Hamming distance is <= threshold."""
    n = len(phash_list)
    hash_bytes = np.vstack([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in phash_list])
    uf = UnionFind(n)

    for i in range(n - 1):
        xor_bytes = np.bitwise_xor(hash_bytes[i + 1 :], hash_bytes[i])
        dists = POPCOUNT_LUT[xor_bytes].sum(axis=1)
        matches = np.where(dists <= threshold)[0]
        for offset in matches:
            uf.union(i, i + 1 + int(offset))

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    group_ids = np.array([unique_roots[r] for r in roots], dtype=np.int64)

    exact_counts = Counter(phash_list)
    exact_dup_images = sum(c - 1 for c in exact_counts.values() if c > 1)
    group_sizes = Counter(group_ids.tolist())
    near_dup_groups = sum(1 for c in group_sizes.values() if c > 1)
    near_dup_images = sum(c - 1 for c in group_sizes.values() if c > 1)

    stats = {
        "total_images": n,
        "phash_hamming_threshold": threshold,
        "same_phash_extra_images": int(exact_dup_images),
        "unique_groups": len(unique_roots),
        "multi_image_groups": int(near_dup_groups),
        "near_duplicate_extra_images": int(near_dup_images),
    }
    return group_ids, stats


def assign_splits(df: pd.DataFrame, seed: int) -> pd.Series:
    """Per-family 70/15/15 split that keeps every duplicate group in one split.

    Some families have too few duplicate groups to fill all three splits without leaking (all 800
    Yuner.A images are identical). If val or test would get fewer than MIN_EVAL_IMAGES images, the
    family is used for training only.
    """
    rng = np.random.default_rng(seed)
    ratios = {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO}
    groups = df.groupby("group_id").agg(size=("label_id", "size"), label=("label_id", lambda x: x.mode()[0]))
    assigned: dict[int, str] = {}

    for _, fam in groups.groupby("label"):
        # Largest groups first (ties shuffled), each to the split furthest below its target.
        fam = fam.iloc[rng.permutation(len(fam))].sort_values("size", ascending=False, kind="stable")
        need = {k: r * fam["size"].sum() for k, r in ratios.items()}
        got = dict.fromkeys(ratios, 0)
        chosen = {}
        for gid, size in fam["size"].items():
            split = max(need, key=need.get)
            chosen[gid] = split
            need[split] -= size
            got[split] += size
        if min(got["val"], got["test"]) < MIN_EVAL_IMAGES:
            chosen = dict.fromkeys(fam.index, "train")
        assigned.update(chosen)

    return df["group_id"].map(assigned)


def run(drive_root: Path, phash_threshold: int, seed: int, skip_download: bool) -> None:
    paths = ProjectPaths(drive_root)
    paths.ensure_dirs()

    family_root = find_family_root(paths.raw_images_dir) if skip_download else download_malimg(paths.raw_images_dir)
    df = collect_records(family_root)
    group_ids, dedup_stats = cluster_phashes(df["phash"].tolist(), threshold=phash_threshold)
    df["group_id"] = group_ids

    cross_family_groups = int((df.groupby("group_id")["family"].nunique() > 1).sum())
    dedup_stats["cross_family_duplicate_groups"] = cross_family_groups

    dedup_stats["pixel_identical_extra_images"] = int(len(df) - df["pixel_md5"].nunique())

    df["split"] = assign_splits(df, seed=seed)
    tested = set(df.loc[df["split"] == "test", "family"])
    dedup_stats["train_only_families"] = sorted(set(df["family"]) - tested)
    dedup_stats["split_counts"] = df["split"].value_counts().to_dict()

    df.to_csv(paths.manifest_path, index=False)
    paths.dedup_report_path.write_text(json.dumps(dedup_stats, indent=2), encoding="utf-8")

    print(f"\nSaved manifest to {paths.manifest_path} ({len(df)} rows)")
    print(f"Saved deduplication report to {paths.dedup_report_path}")
    print(json.dumps(dedup_stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated Malimg manifest.")
    parser.add_argument("--drive-root", type=Path, default=default_root())
    parser.add_argument("--phash-threshold", type=int, default=DEFAULT_PHASH_THRESHOLD)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--skip-download", action="store_true", help="Use existing images in <drive-root>/data/malimg")
    args = parser.parse_args()
    run(args.drive_root, args.phash_threshold, args.seed, args.skip_download)


if __name__ == "__main__":
    main()
