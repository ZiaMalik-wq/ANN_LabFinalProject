"""Train one or more models with identical settings (Adam, class-weighted CE, early stopping)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.config import MODEL_NAMES, NUM_CLASSES, SEEDS, ProjectPaths, default_root
from src.data import VARIANTS, load_split
from src.models import build_model


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, device: str, batch: int = 256) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch].to(device)).cpu() for i in range(0, len(x), batch)])


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    """Macro-F1 covers the families present in y; train-only families have no samples to score."""
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0),
    }


def run_name(model: str, seed: int, variant: str = "standard") -> str:
    return f"{model}_seed{seed}" + ("" if variant == "standard" else f"_{variant}")


def train_one(paths: ProjectPaths, name: str, seed: int, variant: str, args) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device_name()
    x, y, _ = load_split(paths, "train", variant)
    xv, yv, _ = load_split(paths, "val", variant)
    counts = torch.bincount(y, minlength=NUM_CLASSES).float()
    loss_fn = nn.CrossEntropyLoss(weight=(len(y) / (NUM_CLASSES * counts)).to(device))
    model = build_model(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt = paths.checkpoints_dir / f"{run_name(name, seed, variant)}.pt"
    best, best_epoch, history, start = -1.0, 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        order = torch.randperm(len(y))
        for i in range(0, len(y) - 1, args.batch):
            b = order[i : i + args.batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[b].to(device)), y[b].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val = scores(yv.numpy(), predict_logits(model, xv, device).argmax(1).numpy())
        history.append({"epoch": epoch, "train_loss": total / len(y), **val})
        print(f"{run_name(name, seed, variant)} epoch {epoch:2d} loss {total / len(y):.4f} "
              f"val acc {val['accuracy']:.4f} F1 {val['macro_f1']:.4f} [{time.time() - start:.0f}s]", flush=True)
        if val["macro_f1"] > best:
            best, best_epoch = val["macro_f1"], epoch
            torch.save(model.state_dict(), ckpt)
        elif epoch - best_epoch >= args.patience:
            break
    return {"model": name, "seed": seed, "variant": variant, "best_epoch": best_epoch,
            "best_val_macro_f1": best, "train_seconds": round(time.time() - start, 1), "device": device,
            "epochs": args.epochs, "patience": args.patience, "batch": args.batch, "lr": args.lr,
            "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--variant", default="standard", choices=VARIANTS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--force", action="store_true", help="Retrain runs that already finished")
    args = ap.parse_args()
    paths = ProjectPaths(args.drive_root)
    paths.ensure_dirs()
    log_dir = paths.results_dir / "training"
    log_dir.mkdir(exist_ok=True)
    # Seed by seed, so an interrupted session still leaves a full model comparison.
    for seed in args.seeds:
        for name in args.models:
            log = log_dir / f"{run_name(name, seed, args.variant)}.json"
            if log.exists() and not args.force:
                print(f"Skipping finished run {log.stem}")
                continue
            log.write_text(json.dumps(train_one(paths, name, seed, args.variant, args), indent=2))


if __name__ == "__main__":
    main()
