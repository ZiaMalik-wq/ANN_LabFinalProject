"""RQ3: region attribution for every test image, paired tests and the weight-randomization check."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon

from src.config import MODEL_NAMES, SEEDS, ProjectPaths, default_root
from src.data import REGIONS, load_split, load_test_masks
from src.gradcam import grad_cam, region_shares
from src.models import build_model, cam_layer, load_checkpoint
from src.train import device_name, run_name

BATCH = 64


def all_cams(model, name, depth, x, device, target=None):
    layer, cams, logits = cam_layer(model, name, depth), [], []
    for i in range(0, len(x), BATCH):
        t = None if target is None else target[i : i + BATCH].to(device)
        c, l = grad_cam(model, layer, x[i : i + BATCH].to(device), t)
        cams.append(c.cpu())
        logits.append(l.cpu())
    return torch.cat(cams), torch.cat(logits)


def sanity_rows(name, seed, depth, cams, pred, x, device):
    """Compare trained heatmaps with those of a re-initialised model for the same target class."""
    torch.manual_seed(10_000 + seed)
    rand = build_model(name).to(device).eval()
    rcams, _ = all_cams(rand, name, depth, x, device, target=pred)
    # Compare on the layer's own grid: upsampled pixels are not independent.
    grid = 4 if depth == "last" else 16
    a, b = (torch.nn.functional.adaptive_avg_pool2d(c, grid).flatten(1).numpy() for c in (cams, rcams))
    ok = (a.std(1) > 0) & (b.std(1) > 0)
    rho = [spearmanr(p, q).statistic for p, q in zip(a[ok], b[ok])]
    return {"model": name, "seed": seed, "layer": depth, "n": int(ok.sum()),
            "spearman_mean": float(np.mean(rho)), "spearman_median": float(np.median(rho))}


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank on per-image shares (averaged over seeds), Holm-corrected."""
    out = []
    for depth, part in df.groupby("layer"):
        per_image = part.groupby(["model", "image_id"])[list(REGIONS)].mean()
        for big, small in combinations(MODEL_NAMES, 2):
            for r in REGIONS:
                pair = pd.concat([per_image.loc[big][r], per_image.loc[small][r]], axis=1, keys=["b", "s"]).dropna()
                d = pair.s - pair.b
                seed_means = part.groupby(["model", "seed"])[r].mean()
                s, b = seed_means.loc[small], seed_means.loc[big]
                out.append({"layer": depth, "larger": big, "smaller": small, "region": r, "n": len(d),
                            "mean_diff_small_minus_large": d.mean(), "median_diff": d.median(),
                            "p": wilcoxon(d).pvalue,
                            "seed_ranges_overlap": bool(s.min() <= b.max() and b.min() <= s.max())})
    res = pd.DataFrame(out)
    order = res.p.sort_values().index
    adj = (res.p[order] * np.arange(len(res), 0, -1)).cummax().clip(upper=1)
    res["p_holm"] = adj
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    paths = ProjectPaths(ap.parse_args().drive_root)
    device, res = device_name(), paths.results_dir
    x, y, rows = load_split(paths, "test")
    masks = load_test_masks(paths)
    area = masks.mean(dim=(2, 3)).numpy()  # what a perfectly uniform heatmap would score

    frames, sanity = [], []
    for name in MODEL_NAMES:
        for seed in SEEDS:
            model = load_checkpoint(paths.checkpoints_dir / f"{run_name(name, seed)}.pt", name, device)
            for depth in ("last", "mid"):
                cams, logits = all_cams(model, name, depth, x, device)
                pred = logits.argmax(1)
                part = pd.DataFrame(region_shares(cams, masks).numpy(), columns=list(REGIONS))
                part.insert(0, "image_id", rows.image_id)
                part = part.assign(family=rows.family, model=name, seed=seed, layer=depth,
                                   correct=(pred == y).numpy())
                for k, r in enumerate(REGIONS):
                    part[f"area_{r}"] = area[:, k]
                frames.append(part)
                sanity.append(sanity_rows(name, seed, depth, cams, pred, x, device))
            print("done", run_name(name, seed), flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(res / "rq3_per_image.csv", index=False)

    cols = list(REGIONS) + [f"area_{r}" for r in REGIONS]
    seeds = df.groupby(["layer", "model", "seed"], sort=False)[cols].mean()
    summary = seeds.groupby(["layer", "model"], sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["empty_heatmaps"] = df.content.isna().groupby([df.layer, df.model]).mean()
    summary.drop(columns=[c for c in summary if c.startswith("area") and c.endswith("std")]).to_csv(
        res / "rq3_region_attribution.csv")
    df.groupby(["layer", "model", "family"], sort=False)[cols].mean().to_csv(res / "rq3_per_family.csv")
    tests = paired_tests(df)
    tests.to_csv(res / "rq3_paired_tests.csv", index=False)
    sanity = pd.DataFrame(sanity)
    sanity.to_csv(res / "rq3_sanity_check.csv", index=False)
    print(summary.round(4).T.to_string(), "\n", tests.round(4).to_string(), "\n", sanity.round(3).to_string())


if __name__ == "__main__":
    main()
