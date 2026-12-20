"""Report figures, built only from the saved result CSVs and checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MODEL_LABELS, MODEL_NAMES, SEEDS, ProjectPaths, default_root
from src.data import REGIONS, load_split
from src.gradcam import grad_cam
from src.models import cam_layer, load_checkpoint
from src.train import run_name

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = dict(zip(MODEL_NAMES, (BLUE, ORANGE, AQUA)))
REGION_COLORS = dict(zip(REGIONS, (BLUE, ORANGE, AQUA)))
VARIANT_LABELS = {
    "aspect": "(a) Padded\nto square",
    "noise": "(b) Zeros\nto noise",
    "both": "(c) Both",
    "control": "Control: same amount\nof content to noise",
}
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, paths: ProjectPaths, name: str) -> None:
    fig.savefig(paths.figures_dir / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_rq1(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "rq1_shortcut_baseline.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(d.features, 100 * d.accuracy_mean, height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK)
    ax.set(xlim=(0, 108), xlabel="Test accuracy (%)", title="Accuracy without looking at image content")
    ax.grid(axis="x")
    save(fig, paths, "rq1_shortcut_baseline")


def fig_rq2(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "rq2_performance_efficiency.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for _, r in d.iterrows():
        x, y = r.params / 1e6, 100 * r.macro_f1_mean
        ax.errorbar(x, y, yerr=100 * r.macro_f1_std, fmt="o", ms=9, capsize=3, color=MODEL_COLORS[r.model])
        ax.annotate(f"{MODEL_LABELS[r.model]}\n{y:.1f}%", (x, y), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 60)
    ax.set(xlabel="Parameters (millions, log scale)", ylabel="Test macro-F1 (%)",
           title="Performance against model size (mean ± SD, 3 seeds)")
    ax.grid()
    save(fig, paths, "rq2_f1_vs_params")


def fig_rq3(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "rq3_region_attribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for ax, layer, title in zip(axes, ("last", "mid"), ("Last layer (4×4 heatmap)", "Middle layer (16×16 heatmap)")):
        part = d[d.layer == layer].set_index("model").loc[list(MODEL_NAMES)]
        labels = ["Uniform heatmap\n(region area)"] + [MODEL_LABELS[m] for m in MODEL_NAMES][::-1]
        left = np.zeros(4)
        for r in REGIONS:
            vals = 100 * np.r_[part[f"area_{r}_mean"].iloc[0], part[f"{r}_mean"].to_numpy()[::-1]]
            ax.barh(labels, vals, left=left, height=0.55, color=REGION_COLORS[r], edgecolor="white", lw=2,
                    label=r.capitalize())
            for i, v in enumerate(vals):
                if v > 5:
                    ax.text(left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center", color=INK, fontsize=9)
            left += vals
        ax.set(title=title, xlabel="Share of Grad-CAM heat (%)", xlim=(0, 100))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, paths, "rq3_region_attribution")


def fig_rq4(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "rq4_shortcut_removal.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(VARIANT_LABELS))
    for k, m in enumerate(MODEL_NAMES):
        part = d[d.model == m].set_index("variant").loc[list(VARIANT_LABELS)]
        pos = x + (k - 1) * 0.27
        vals, err = 100 * part.accuracy_drop_mean, 100 * part.accuracy_drop_std
        ax.bar(pos, vals, 0.25, yerr=err, color=MODEL_COLORS[m], label=MODEL_LABELS[m],
               error_kw={"ecolor": MUTED, "capsize": 3, "lw": 1})
        for p, v, e in zip(pos, vals, err):
            ax.text(p, max(v, 0) + e + 1, f"{v:.1f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, VARIANT_LABELS.values())
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(ylabel="Accuracy drop (points)")
    ax.set_title("Accuracy lost on modified test images (mean ± SD, 3 seeds)", pad=28)
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, paths, "rq4_accuracy_drop")


def fig_cams(paths: ProjectPaths, families=("Allaple.A", "Fakerean", "Lolyda.AA1", "Skintrim.N")) -> None:
    x, _, rows = load_split(paths, "test")
    pick = [rows.index[rows.family == f][0] for f in families if (rows.family == f).any()]
    fig, axes = plt.subplots(len(pick), 4, figsize=(8, 2.1 * len(pick)), squeeze=False)
    for a, i in zip(axes, pick):
        a[0].imshow(x[i, 0], cmap="gray")
        a[0].set_ylabel(rows.family[i], color=INK)
    for k, name in enumerate(MODEL_NAMES, 1):
        model = load_checkpoint(paths.checkpoints_dir / f"{run_name(name, SEEDS[0])}.pt", name)
        cams, _ = grad_cam(model, cam_layer(model, name), x[pick])
        for a, i, c in zip(axes, pick, cams):
            a[k].imshow(x[i, 0], cmap="gray")
            a[k].imshow(c, cmap="inferno", alpha=0.55)
        axes[0][k].set_title(MODEL_LABELS[name], fontsize=9)
    axes[0][0].set_title("Input", fontsize=9)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    save(fig, paths, "rq3_gradcam_examples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    p = ProjectPaths(ap.parse_args().drive_root)
    for f in (fig_rq1, fig_rq2, fig_rq3, fig_rq4, fig_cams):
        f(p)
