"""RQ4 follow-ups: results without the Allaple families, and the small CNN retrained without shortcuts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import SEEDS, ProjectPaths, default_root
from src.data import load_split
from src.evaluate import mean_std
from src.models import load_checkpoint
from src.train import device_name, predict_logits, run_name, scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    paths = ProjectPaths(ap.parse_args().drive_root)
    res = paths.results_dir

    # Allaple.A and Allaple.L are 55% of the test set and look like noise already.
    p = pd.read_csv(res / "test_predictions.csv")
    p = p[~p.image_id.str.startswith("Allaple")]
    rows = [{"model": m, "seed": s, "variant": v, **scores(g.label.to_numpy(), g.pred.to_numpy())}
            for (m, s, v), g in p.groupby(["model", "seed", "variant"], sort=False)]
    out = mean_std(pd.DataFrame(rows), ["model", "variant"], ["accuracy", "macro_f1"])
    out.to_csv(res / "rq4_without_allaple.csv", index=False)
    print(out.round(4).to_string())

    rows = []
    for seed in SEEDS:
        ckpt = paths.checkpoints_dir / f"{run_name('smallcnn', seed, 'both')}.pt"
        if not ckpt.exists():
            print(f"Missing {ckpt.name}; run: python -m src.train --models smallcnn --variant both")
            return
        model = load_checkpoint(ckpt, "smallcnn", device_name())
        for v in ("both", "standard"):
            x, y, _ = load_split(paths, "test", v)
            pred = predict_logits(model, x, device_name()).argmax(1).numpy()
            rows.append({"seed": seed, "test_variant": v, **scores(y.numpy(), pred)})
    pd.DataFrame(rows).to_csv(res / "rq4_retrained_runs.csv", index=False)
    out = mean_std(pd.DataFrame(rows), ["test_variant"], ["accuracy", "macro_f1"])
    out.to_csv(res / "rq4_retrained.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
