"""RQ2 (accuracy and efficiency), RQ4 (shortcut removal) and the demo's confidence threshold."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import recall_score

from src.config import IMG_SIZE, MODEL_NAMES, SEEDS, ProjectPaths, default_root
from src.data import VARIANTS, load_split
from src.models import build_model, load_checkpoint
from src.train import device_name, predict_logits, run_name, scores


def mean_std(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    out = df.groupby(by, sort=False)[cols].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    return out.reset_index()


def efficiency(paths: ProjectPaths, n_images: int = 1000) -> pd.DataFrame:
    from thop import profile

    x, _, _ = load_split(paths, "test")
    rows = []
    for name in MODEL_NAMES:
        model = build_model(name).eval()
        params = sum(p.numel() for p in model.parameters())
        macs, _ = profile(model, inputs=(x[:1],), verbose=False)
        ckpt = paths.checkpoints_dir / f"{run_name(name, SEEDS[0])}.pt"
        model = load_checkpoint(ckpt, name)
        with torch.inference_mode():
            for i in range(50):
                model(x[i : i + 1])
            times = []
            for i in range(n_images):
                t = time.perf_counter()
                model(x[i % len(x)][None])
                times.append(time.perf_counter() - t)
        rows.append({"model": name, "params": params, "mmacs": macs / 1e6, "mflops": 2 * macs / 1e6,
                     "size_mb": ckpt.stat().st_size / 1e6, "cpu_ms_mean": 1e3 * np.mean(times),
                     "cpu_ms_median": 1e3 * np.median(times), "cpu_threads": torch.get_num_threads()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    paths = ProjectPaths(ap.parse_args().drive_root)
    device, res = device_name(), paths.results_dir
    data = {v: load_split(paths, "test", v) for v in VARIANTS}
    xv, yv, _ = load_split(paths, "val")
    _, y, rows_df = data["standard"]
    y = y.numpy()
    tested = np.unique(y)
    names = rows_df.drop_duplicates("label_id").sort_values("label_id").family.tolist()  # same order as tested

    runs, recalls, preds, thresholds = [], [], [], {}
    for name in MODEL_NAMES:
        for seed in SEEDS:
            model = load_checkpoint(paths.checkpoints_dir / f"{run_name(name, seed)}.pt", name, device)
            for v in VARIANTS:
                prob = predict_logits(model, data[v][0], device).softmax(1)
                conf, pred = (t.numpy() for t in prob.max(1))
                runs.append({"model": name, "seed": seed, "variant": v, **scores(y, pred)})
                preds.append(pd.DataFrame({"image_id": rows_df.image_id, "model": name, "seed": seed,
                                           "variant": v, "label": y, "pred": pred, "confidence": conf}))
                if v == "standard":
                    recalls += [{"model": name, "seed": seed, "family": f, "recall": r} for f, r in
                                zip(names, recall_score(y, pred, average=None, labels=tested))]
            # Warn below the 5th percentile of confidence on correct validation predictions.
            vconf, vpred = predict_logits(model, xv, device).softmax(1).max(1)
            thresholds[run_name(name, seed)] = float(np.quantile(vconf[vpred == yv].numpy(), 0.05))

    runs = pd.DataFrame(runs)
    base = runs[runs.variant == "standard"].set_index(["model", "seed"])
    for m in ("accuracy", "macro_f1"):
        runs[f"{m}_drop"] = [base.loc[(r.model, r.seed), m] - r[m] for _, r in runs.iterrows()]
    runs.to_csv(res / "rq4_runs.csv", index=False)
    rq4 = mean_std(runs, ["model", "variant"], ["accuracy", "macro_f1", "accuracy_drop", "macro_f1_drop"])
    rq4.to_csv(res / "rq4_shortcut_removal.csv", index=False)
    pd.concat(preds).to_csv(res / "test_predictions.csv", index=False)
    mean_std(pd.DataFrame(recalls), ["model", "family"], ["recall"]).to_csv(
        res / "rq2_per_family_recall.csv", index=False)
    perf = mean_std(runs[runs.variant == "standard"], ["model"], ["accuracy", "macro_f1"])
    rq2 = perf.merge(efficiency(paths), on="model")
    rq2.to_csv(res / "rq2_performance_efficiency.csv", index=False)
    (res / "confidence_thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(rq2.round(4).to_string(), "\n", rq4.round(4).to_string())


if __name__ == "__main__":
    main()
