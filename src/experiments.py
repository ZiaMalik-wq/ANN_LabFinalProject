"""Experiments required by the course guideline. Each finished run is saved, so reruns resume.

    python -m src.experiments robust    proposed shortcut-robust training, 3 models x 3 seeds
    python -m src.experiments cv        5-fold duplicate-aware cross-validation
    python -m src.experiments hparams   one-factor-at-a-time hyperparameter study (validation scores only)
    python -m src.experiments external  MaleVis: direct test and retraining
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from src.config import IMG_SIZE, MALEVIS_SLUG, MODEL_NAMES, SEEDS, SPLIT_SEED, ProjectPaths, default_root
from src.data import HELDOUT, build_heldout_cache, load_gray, resize, zeros_to_noise
from src.models import build_model, load_checkpoint
from src.train import device_name, run_name, scores

TRAINED_MODS = ("aspect", "noise", "both")  # what robust training mixes in
TESTS = ("standard", *TRAINED_MODS, "control", *HELDOUT)
OPTIMIZERS = {
    "adam": lambda p, lr, wd: torch.optim.Adam(p, lr=lr, weight_decay=wd),
    "adamw": lambda p, lr, wd: torch.optim.AdamW(p, lr=lr, weight_decay=wd),
    "sgd": lambda p, lr, wd: torch.optim.SGD(p, lr=lr, weight_decay=wd, momentum=0.9),
}


def norm(x: torch.Tensor) -> torch.Tensor:
    return x.float()[:, None] / 127.5 - 1.0


@torch.no_grad()
def logits_of(model: nn.Module, x: torch.Tensor, batch: int = 256) -> torch.Tensor:
    model.eval()
    dev = next(model.parameters()).device
    return torch.cat([model(norm(x[i : i + batch].to(dev))).cpu() for i in range(0, len(x), batch)])


def fit(name: str, train: list[torch.Tensor], y: torch.Tensor, val: list[torch.Tensor], yv: torch.Tensor, seed: int,
        num_classes: int = 25, lr: float = 1e-3, batch: int = 64, epochs: int = 20, patience: int = 5,
        optimizer: str = "adam", weight_decay: float = 0.0, **model_args):
    """Train one model. All image tensors are uint8 N x H x W.

    train[0] holds the normal images; any further tensors hold modified copies of the same images.
    With modified copies, every sample is normal with probability 0.5, otherwise one copy at random,
    redrawn each epoch. Early stopping uses macro-F1 averaged over the tensors in val.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = device_name()
    stack = torch.stack(train).to(dev)
    y_dev, n = y.to(dev), len(y)
    counts = torch.bincount(y, minlength=num_classes).float()
    weight = torch.where(counts > 0, n / (num_classes * counts.clamp(min=1)), 0.0).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    model = build_model(name, num_classes, **model_args).to(dev)
    opt = OPTIMIZERS[optimizer](model.parameters(), lr, weight_decay)
    best, best_epoch, state, history, start = -1.0, 0, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        source = torch.zeros(n, dtype=torch.long)
        if len(train) > 1:
            source = torch.where(torch.rand(n) < 0.5, 0, torch.randint(1, len(train), (n,)))
        order = torch.randperm(n)
        loss_sum = correct = seen = 0
        for i in range(0, n - 1, batch):
            b = order[i : i + batch]
            if len(b) < 2:
                continue
            out = model(norm(stack[source[b].to(dev), b.to(dev)]))
            loss = loss_fn(out, y_dev[b.to(dev)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(b)
            correct += (out.argmax(1) == y_dev[b.to(dev)]).sum().item()
            seen += len(b)
        outs = [logits_of(model, v) for v in val]
        f1 = float(np.mean([scores(yv.numpy(), o.argmax(1).numpy())["macro_f1"] for o in outs]))
        acc = float(np.mean([(o.argmax(1) == yv).float().mean().item() for o in outs]))
        vloss = float(np.mean([nn.functional.cross_entropy(o, yv, weight=weight.cpu()).item() for o in outs]))
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                        "val_loss": vloss, "val_accuracy": acc, "val_macro_f1": f1})
        if f1 > best:
            best, best_epoch, state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    return model, {"model": name, "seed": seed, "best_epoch": best_epoch, "best_val_macro_f1": best,
                   "params": sum(p.numel() for p in model.parameters()),
                   "train_seconds": round(time.time() - start, 1), "history": history}


class Malimg:
    def __init__(self, paths: ProjectPaths) -> None:
        if not all((paths.cache_dir / f"{v}_{IMG_SIZE}.npy").exists() for v in HELDOUT):
            build_heldout_cache(paths)
        self.df = pd.read_csv(paths.manifest_path)
        self.y = torch.tensor(self.df.label_id.to_numpy())
        self.x = {v: torch.from_numpy(np.load(paths.cache_dir / f"{v}_{IMG_SIZE}.npy")) for v in TESTS}

    def fit(self, name: str, tr, va, seed: int, robust: bool, **kw):
        variants = ("standard", *TRAINED_MODS) if robust else ("standard",)
        return fit(name, [self.x[v][tr] for v in variants], self.y[tr], [self.x[v][va] for v in variants],
                   self.y[va], seed, **kw)

    def test(self, model: nn.Module, te) -> tuple[dict, dict]:
        preds = {v: logits_of(model, self.x[v][te]).argmax(1).numpy() for v in TESTS}
        return {v: scores(self.y[te].numpy(), p) for v, p in preds.items()}, {v: p.tolist() for v, p in preds.items()}


def once(folder: Path, name: str, job) -> None:
    """Run job() and save its result, unless an earlier session already did."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.json"
    if out.exists():
        print(f"skip {folder.name}/{name}", flush=True)
        return
    result = job()
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(out)
    t = result.get("test", {}).get("standard", {}).get("macro_f1")
    print(f"done {folder.name}/{name}: val F1 {result.get('best_val_macro_f1', float('nan')):.4f}"
          + (f", test F1 {t:.4f}" if t else "") + f" [{result.get('train_seconds', 0):.0f}s]", flush=True)


def run_robust(paths: ProjectPaths, out: Path) -> None:
    d = Malimg(paths)
    tr, va, te = (np.flatnonzero(d.df.split == s) for s in ("train", "val", "test"))

    # The baselines are the models already trained; they only need the held-out tests.
    def baseline(name, seed):
        model = load_checkpoint(paths.checkpoints_dir / f"{run_name(name, seed)}.pt", name, device_name())
        test, preds = d.test(model, te)
        return {"model": name, "seed": seed, "robust": False, "test": test, "preds": preds}

    def robust(name, seed):
        model, log = d.fit(name, tr, va, seed, robust=True)
        torch.save(model.state_dict(), paths.checkpoints_dir / f"{run_name(name, seed, 'robust')}.pt")
        conf, pred = logits_of(model, d.x["standard"][va]).softmax(1).max(1)
        threshold = float(np.quantile(conf[pred == d.y[va]].numpy(), 0.05))
        test, preds = d.test(model, te)
        return {**log, "robust": True, "threshold": threshold, "test": test, "preds": preds}

    for seed in SEEDS:
        for name in MODEL_NAMES:
            once(out, f"{name}_seed{seed}_baseline", lambda: baseline(name, seed))
            once(out, f"{name}_seed{seed}_robust", lambda: robust(name, seed))


def make_folds(df: pd.DataFrame, k: int = 5, seed: int = SPLIT_SEED) -> np.ndarray:
    """Fold per image, keeping duplicate groups together. -1 = family used for training only."""
    rng = np.random.default_rng(seed)
    fold = np.full(len(df), -1)
    for fam in sorted(set(df.loc[df.split == "test", "family"])):
        sizes = df[df.family == fam].groupby("group_id").size()
        sizes = sizes.iloc[rng.permutation(len(sizes))].sort_values(ascending=False, kind="stable")
        load = np.zeros(k)
        for gid, size in sizes.items():
            f = int(rng.choice(np.flatnonzero(load == load.min())))
            fold[(df.group_id == gid).to_numpy()] = f
            load[f] += size
    return fold


def run_cv(paths: ProjectPaths, out: Path, k: int = 5) -> None:
    d = Malimg(paths)
    folds = make_folds(d.df, k)
    cols = ["orig_h", "orig_w", "zero_frac"]
    for f in range(k):
        te, va = np.flatnonzero(folds == f), np.flatnonzero(folds == (f + 1) % k)
        tr = np.flatnonzero((folds != f) & (folds != (f + 1) % k))

        def forest():
            rf = RandomForestClassifier(300, class_weight="balanced", random_state=SPLIT_SEED, n_jobs=-1)
            rf.fit(d.df.loc[tr, cols], d.y[tr].numpy())
            return {"model": "shortcut_forest", "fold": f,
                    "test": {"standard": scores(d.y[te].numpy(), rf.predict(d.df.loc[te, cols]))}}

        def net(name, robust):
            model, log = d.fit(name, tr, va, SEEDS[0], robust)
            test, _ = d.test(model, te)
            return {**log, "fold": f, "robust": robust, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                    "test": test}

        once(out, f"fold{f}_shortcut_forest", forest)
        for name, robust in ((MODEL_NAMES[0], False), (MODEL_NAMES[1], False), (MODEL_NAMES[2], False),
                             (MODEL_NAMES[2], True)):
            once(out, f"fold{f}_{name}_{'robust' if robust else 'baseline'}", lambda: net(name, robust))


HPARAMS = {
    "reference": {},
    "lr=0.0001": {"lr": 1e-4}, "lr=0.0003": {"lr": 3e-4}, "lr=0.003": {"lr": 3e-3},
    "batch=32": {"batch": 32}, "batch=128": {"batch": 128},
    "epochs=10": {"epochs": 10}, "epochs=40": {"epochs": 40},
    "blocks=3": {"blocks": 3}, "blocks=5": {"blocks": 5},
    "width=0.5": {"width": 0.5}, "width=2": {"width": 2.0},
    "activation=gelu": {"activation": "gelu"}, "activation=tanh": {"activation": "tanh"},
    "optimizer=adamw": {"optimizer": "adamw", "weight_decay": 0.01},
    "optimizer=sgd": {"optimizer": "sgd", "lr": 1e-2},
    "dropout=0": {"dropout": 0.0}, "dropout=0.5": {"dropout": 0.5},
    "weight_decay=0.0001": {"weight_decay": 1e-4},
}


def run_hparams(paths: ProjectPaths, out: Path) -> None:
    d = Malimg(paths)
    tr, va = (np.flatnonzero(d.df.split == s) for s in ("train", "val"))

    def job(name, seed, label, cfg):
        _, log = d.fit(name, tr, va, seed, robust=False, **cfg)
        return {**log, "setting": label, "config": cfg}

    for label, cfg in HPARAMS.items():
        for seed in SEEDS:
            once(out, f"smallcnn_{label}_seed{seed}", lambda: job("smallcnn", seed, label, cfg))
    for name in MODEL_NAMES[:2]:
        for label in ("reference", "lr=0.0001", "lr=0.0003"):
            once(out, f"{name}_{label}_seed{SEEDS[0]}", lambda: job(name, SEEDS[0], label, HPARAMS[label]))


def load_malevis(paths: ProjectPaths) -> dict:
    """MaleVis as 128 x 128 grayscale: official train folder for training, official val folder for testing."""
    cache = paths.cache_dir / f"malevis_{IMG_SIZE}.npz"
    if not cache.exists():
        import hashlib

        import kagglehub

        root = Path(kagglehub.dataset_download(MALEVIS_SLUG))
        train_dir = next(p for p in sorted(root.rglob("train")) if p.is_dir())
        fams = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        std, noise, label, split, md5 = [], [], [], [], []
        for part, folder in (("train", train_dir), ("test", train_dir.parent / "val")):
            for k, fam in enumerate(fams):
                for p in sorted((folder / fam).glob("*.png")):
                    arr = load_gray(p)
                    std.append(resize(arr))
                    noise.append(resize(zeros_to_noise(arr, np.random.default_rng(len(std)))))
                    label.append(k)
                    split.append(part)
                    md5.append(hashlib.md5(arr.tobytes()).hexdigest())
        np.savez(cache, standard=np.stack(std), noise=np.stack(noise), label=label, split=split, md5=md5, families=fams)
    with np.load(cache) as z:
        return {k: z[k] for k in z.files}


def run_external(paths: ProjectPaths, out: Path) -> None:
    m = load_malevis(paths)
    x = {v: torch.from_numpy(m[v]) for v in ("standard", "noise")}
    y, fams = torch.tensor(m["label"]), m["families"].tolist()
    names = pd.read_csv(paths.manifest_path).drop_duplicates("label_id").sort_values("label_id").family.tolist()

    # 1. Malimg-trained models used directly, on the families both datasets contain.
    def direct(name, seed, robust):
        ckpt = paths.checkpoints_dir / f"{run_name(name, seed, 'robust' if robust else 'standard')}.pt"
        conf, pred = logits_of(load_checkpoint(ckpt, name, device_name()), x["standard"]).softmax(1).max(1)
        if robust:
            source = paths.results_dir / "experiments" / "robust" / f"{name}_seed{seed}_robust.json"
            threshold = json.loads(source.read_text())["threshold"]
        else:
            threshold = json.loads((paths.results_dir / "confidence_thresholds.json").read_text())[run_name(name, seed)]
        res = {"model": name, "seed": seed, "robust": robust, "families": {}}
        for fam in fams:
            sel = (y == fams.index(fam)).numpy()
            guess = pd.Series([names[p] for p in pred.numpy()[sel]])
            res["families"][fam] = {
                "n": int(sel.sum()),
                "same_name": float(guess.str.split(".").str[0].str.lower().eq(fam.lower()).mean()),
                "below_threshold": float((conf.numpy()[sel] < threshold).mean()),
                "top_guesses": guess.value_counts().head(3).to_dict()}
        return res

    # 2. The same architectures trained on MaleVis. Exact copies of test images leave the training set.
    is_test = m["split"] == "test"
    leaked = ~is_test & np.isin(m["md5"], m["md5"][is_test])
    pool = np.flatnonzero(~is_test & ~leaked)
    pool = np.random.default_rng(SPLIT_SEED).permutation(pool)
    cut = int(0.15 * len(pool))
    va, tr, te = np.sort(pool[:cut]), np.sort(pool[cut:]), np.flatnonzero(is_test)

    def retrain(name, seed, robust):
        variants = ("standard", "noise") if robust else ("standard",)
        model, log = fit(name, [x[v][tr] for v in variants], y[tr], [x[v][va] for v in variants], y[va], seed,
                         num_classes=len(fams))
        test = {v: scores(y[te].numpy(), logits_of(model, x[v][te]).argmax(1).numpy()) for v in x}
        return {**log, "robust": robust, "test": test, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                "classes": len(fams), "leaked_removed": int(leaked.sum())}

    for seed in SEEDS:
        for name, robust in ((MODEL_NAMES[0], False), (MODEL_NAMES[1], False), (MODEL_NAMES[2], False),
                             (MODEL_NAMES[2], True)):
            tag = f"{name}_seed{seed}_{'robust' if robust else 'baseline'}"
            once(out, f"direct_{tag}", lambda: direct(name, seed, robust))
            once(out, f"retrained_{tag}", lambda: retrain(name, seed, robust))


RUNNERS = {"robust": run_robust, "cv": run_cv, "hparams": run_hparams, "external": run_external}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=RUNNERS)
    ap.add_argument("--drive-root", type=Path, default=default_root())
    args = ap.parse_args()
    paths = ProjectPaths(args.drive_root)
    paths.ensure_dirs()
    RUNNERS[args.experiment](paths, paths.results_dir / "experiments" / args.experiment)


if __name__ == "__main__":
    main()
