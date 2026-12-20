"""Tables and figures for the guideline experiments, built from results/experiments/*.json.

Run:  python -m src.summarize
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.config import MODEL_LABELS, MODEL_NAMES, ProjectPaths, default_root
from src.figures import AQUA, BLUE, INK, MUTED, ORANGE, save

TEST_LABELS = {
    "standard": "Normal images", "aspect": "Padded to square", "noise": "Zeros to noise", "both": "Both",
    "control": "Control", "fill": "Zeros to one constant byte*", "overlay": "30% random bytes added*",
    "zeropad": "30% zero bytes added*",
}


def load(paths: ProjectPaths, name: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((paths.results_dir / "experiments" / name).glob("*.json"))]


def long_table(runs: list[dict], keys: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame([{**{k: r.get(k, False) for k in keys}, "test": v, **s}
                         for r in runs for v, s in r["test"].items()])


def mean_sd(d: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    g = d.groupby(by, sort=False)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def best_run(paths: ProjectPaths, name: str = "smallcnn") -> dict:
    """The robust run with the highest validation score (the test set plays no part)."""
    return max((r for r in load(paths, "robust") if r["model"] == name and r["robust"]),
               key=lambda r: r["best_val_macro_f1"])


def tables(paths: ProjectPaths) -> None:
    out = paths.results_dir
    df = pd.read_csv(paths.manifest_path)
    test = df[df.split == "test"]
    y, names = test.label_id.to_numpy(), df.drop_duplicates("label_id").set_index("label_id").family
    metrics = ["accuracy", "macro_f1"]

    robust = load(paths, "robust")
    mean_sd(long_table(robust, ("model", "robust", "seed")), ["model", "robust", "test"], metrics).to_csv(
        out / "robust_summary.csv", index=False)
    keep = ~test.family.str.startswith("Allaple").to_numpy()
    rows = [{"model": r["model"], "robust": r["robust"], "test": v, "accuracy": (np.array(p) == y)[keep].mean()}
            for r in robust for v, p in r["preds"].items()]
    mean_sd(pd.DataFrame(rows), ["model", "robust", "test"], ["accuracy"]).to_csv(
        out / "robust_without_allaple.csv", index=False)

    cv = long_table(load(paths, "cv"), ("model", "robust", "fold"))
    cv.to_csv(out / "cv_folds.csv", index=False)
    mean_sd(cv, ["model", "robust", "test"], metrics).to_csv(out / "cv_summary.csv", index=False)

    hp = pd.DataFrame([{"model": r["model"], "setting": r["setting"], "params": r["params"],
                        "best_epoch": r["best_epoch"], "val_macro_f1": r["best_val_macro_f1"]}
                       for r in load(paths, "hparams")])
    mean_sd(hp, ["model", "setting", "params"], ["val_macro_f1", "best_epoch"]).to_csv(
        out / "hparams_summary.csv", index=False)

    ext = load(paths, "external")
    mean_sd(long_table([r for r in ext if "test" in r], ("model", "robust", "seed")), ["model", "robust", "test"],
            metrics).to_csv(out / "external_retrained.csv", index=False)
    rows = [{"model": r["model"], "robust": r["robust"], "family": f, **{k: v[k] for k in ("n", "same_name", "below_threshold")}}
            for r in ext if "families" in r for f, v in r["families"].items()]
    mean_sd(pd.DataFrame(rows), ["model", "robust", "family", "n"], ["same_name", "below_threshold"]).to_csv(
        out / "external_direct.csv", index=False)

    final = best_run(paths)
    labels = sorted(set(y))
    rep = classification_report(y, final["preds"]["standard"], labels=labels, target_names=[names[i] for i in labels],
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "final_classification_report.csv", index_label="family")


def fig_confusion(paths: ProjectPaths) -> None:
    df = pd.read_csv(paths.manifest_path)
    y, names = df[df.split == "test"].label_id.to_numpy(), df.drop_duplicates("label_id").set_index("label_id").family
    pred = np.array(best_run(paths)["preds"]["standard"])
    labels = sorted(set(y) | set(pred))
    rows = [i for i, k in enumerate(labels) if k in set(y)]
    cm = confusion_matrix(y, pred, labels=labels)[rows]
    frac = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.6))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(cm):
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7.5, color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), [names[k] for k in labels], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), [names[labels[i]] for i in rows], fontsize=8)
    ax.set(xlabel="Predicted family", ylabel="True family")
    ax.tick_params(length=0)
    save(fig, paths, "final_confusion_matrix")


def fig_curves(paths: ProjectPaths) -> None:
    runs = {MODEL_LABELS[r["model"]]: r for r in load(paths, "hparams") if r["setting"] == "reference" and r["seed"] == 42}
    runs = {MODEL_LABELS[m]: runs[MODEL_LABELS[m]] for m in MODEL_NAMES}
    runs["Small CNN, robust training"] = next(r for r in load(paths, "robust")
                                              if r["model"] == "smallcnn" and r["robust"] and r["seed"] == 42)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharey="row")
    for k, (label, r) in enumerate(runs.items()):
        h = pd.DataFrame(r["history"])
        for ax, m, scale in zip(axes[:, k], ("loss", "accuracy"), (1, 100)):
            ax.plot(h.epoch, scale * h[f"train_{m}"], color=BLUE, lw=2, label="Training")
            ax.plot(h.epoch, scale * h[f"val_{m}"], color=ORANGE, lw=2, label="Validation")
            ax.axvline(r["best_epoch"], color=MUTED, lw=1, ls=":", label="Saved model")
            ax.grid(axis="y")
            ax.xaxis.get_major_locator().set_params(integer=True)
        axes[0, k].set_title(label, fontsize=10)
        axes[1, k].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_yscale("log")
    axes[1, 0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, paths, "learning_curves")


def fig_robust(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "robust_summary.csv").set_index(["model", "robust", "test"])
    tests = list(TEST_LABELS)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, m in zip(axes, MODEL_NAMES):
        old = 100 * d.loc[(m, False)].loc[tests]
        new = 100 * d.loc[(m, True)].loc[tests]
        ax.hlines(range(len(tests)), old.accuracy_mean, new.accuracy_mean, color="#cccccc", lw=2, zorder=1)
        for part, color, label in ((old, ORANGE, "Normal training"), (new, AQUA, "Shortcut-robust training")):
            ax.errorbar(part.accuracy_mean, range(len(tests)), xerr=part.accuracy_std, fmt="o", ms=8, color=color,
                        elinewidth=1, label=label)
        ax.set(title=MODEL_LABELS[m], xlabel="Test accuracy (%)", xlim=(0, 103))
        ax.set_yticks(range(len(tests)), [TEST_LABELS[t] for t in tests])
        ax.grid(axis="x")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, paths, "robust_training")


def fig_hparams(paths: ProjectPaths) -> None:
    d = pd.read_csv(paths.results_dir / "hparams_summary.csv")
    d = d[d.model == "smallcnn"].sort_values("val_macro_f1_mean")
    ref = 100 * d.loc[d.setting == "reference", "val_macro_f1_mean"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 5.4))
    for i, r in enumerate(d.itertuples()):
        ax.errorbar(100 * r.val_macro_f1_mean, i, xerr=100 * r.val_macro_f1_std, fmt="o", ms=7, capsize=3,
                    color=BLUE if r.setting == "reference" else MUTED)
    ax.axvline(ref, color=BLUE, lw=1, ls=":")
    ax.set_yticks(range(len(d)), d.setting.str.replace("_", " "))
    ax.set(xlabel="Validation macro-F1 (%), mean ± SD, 3 seeds")
    ax.grid(axis="x")
    save(fig, paths, "hparams")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    p = ProjectPaths(ap.parse_args().drive_root)
    for f in (tables, fig_confusion, fig_curves, fig_robust, fig_hparams):
        f(p)
