"""RQ1: how far do height, width and zero fraction get without seeing the image?"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

from src.config import IMG_SIZE, NUM_CLASSES, SEEDS, ProjectPaths, default_root
from src.train import scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = {
    "height + width + zero fraction": ["orig_h", "orig_w", "zero_frac"],
    "height + width": ["orig_h", "orig_w"],
    "height only": ["orig_h"],
    "width only": ["orig_w"],
    "zero fraction only": ["zero_frac"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    paths = ProjectPaths(ap.parse_args().drive_root)
    paths.ensure_dirs()
    df = pd.read_csv(paths.manifest_path)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    y = te.label_id.to_numpy()

    rows, recalls = [], []
    for label, cols in FEATURES.items():
        for seed in SEEDS:
            rf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1)
            pred = rf.fit(tr[cols], tr.label_id).predict(te[cols])
            rows.append({"features": label, "seed": seed, **scores(y, pred)})
            if len(cols) == 3:
                recalls.append(recall_score(y, pred, average=None, labels=np.unique(y)))
    majority = np.full(len(y), tr.label_id.mode()[0])
    rows.append({"features": "majority class", "seed": 0, **scores(y, majority)})
    rows.append({"features": "uniform chance", "seed": 0, "accuracy": 1 / NUM_CLASSES, "macro_f1": np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(paths.results_dir / "rq1_runs.csv", index=False)
    summary = res.groupby("features", sort=False)[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(paths.results_dir / "rq1_shortcut_baseline.csv")
    print(summary.round(4))

    names = df.drop_duplicates("label_id").sort_values("label_id").family.tolist()
    pd.DataFrame({"family": [names[i] for i in np.unique(y)], "recall": np.mean(recalls, axis=0)}).to_csv(
        paths.results_dir / "rq1_per_family_recall.csv", index=False)

    images = np.load(paths.cache_dir / f"standard_{IMG_SIZE}.npy", mmap_mode="r")
    fig, axes = plt.subplots(5, 5, figsize=(10, 11))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[np.flatnonzero(df.label_id == i)].mean(0), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{names[i]} ({(df.label_id == i).sum()})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Average image per family")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "rq1_family_averages.png", dpi=160)


if __name__ == "__main__":
    main()
