"""Demo: upload a Malimg-style byteplot and see the prediction, Grad-CAM and region breakdown.

Run:  python app.py            (add --share in Colab)
Accepts images only, never executables.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import MODEL_LABELS, MODEL_NAMES, SEEDS, ProjectPaths, default_root
from src.data import pad_to_square, region_masks, resize, to_tensor, zeros_to_noise
from src.gradcam import grad_cam, region_shares
from src.models import cam_layer, load_checkpoint
from src.train import run_name

PATHS = ProjectPaths(default_root())
ROBUST = "smallcnn_robust"  # the proposed model: small CNN with shortcut-robust training
CHOICES = [("Small CNN + robust training (proposed)", ROBUST)] + [(MODEL_LABELS[m], m) for m in MODEL_NAMES]
EDITS = {
    "None": lambda a: a,
    "Pad to a square": pad_to_square,
    "Zero bytes to noise": lambda a: zeros_to_noise(a, np.random.default_rng(0)),
    "Both": lambda a: zeros_to_noise(pad_to_square(a), np.random.default_rng(0)),
}


@lru_cache
def families() -> list[str]:
    df = pd.read_csv(PATHS.manifest_path, usecols=["family", "label_id"]).drop_duplicates()
    return df.sort_values("label_id").family.tolist()


@lru_cache
def get_model(name: str):
    """Best seed by validation macro-F1, with its own confidence threshold."""
    if name == ROBUST:
        logs = [json.loads((PATHS.results_dir / "experiments" / "robust" / f"smallcnn_seed{s}_robust.json").read_text())
                for s in SEEDS]
        best = max(logs, key=lambda r: r["best_val_macro_f1"])
        ckpt = PATHS.checkpoints_dir / f"{run_name('smallcnn', best['seed'], 'robust')}.pt"
        return load_checkpoint(ckpt, "smallcnn"), best["threshold"]

    def val_f1(seed: int) -> float:
        log = PATHS.results_dir / "training" / f"{run_name(name, seed)}.json"
        return json.loads(log.read_text())["best_val_macro_f1"]

    run = run_name(name, max(SEEDS, key=val_f1))
    threshold = json.loads((PATHS.results_dir / "confidence_thresholds.json").read_text())[run]
    return load_checkpoint(PATHS.checkpoints_dir / f"{run}.pt", name), threshold


def analyse(arr: np.ndarray, name: str) -> dict:
    model, threshold = get_model(name)
    small = resize(arr)
    cam, logits = grad_cam(model, cam_layer(model, name.removesuffix("_robust")), to_tensor(small[None]))
    prob = logits.softmax(1)[0]
    shares = region_shares(cam, torch.from_numpy(region_masks(arr))[None])[0].numpy()
    heat = cam[0].numpy()
    heat = heat / heat.max() if heat.max() > 0 else heat
    color = matplotlib.colormaps["inferno"](heat)[..., :3]
    overlay = 0.5 * np.repeat(small[..., None] / 255, 3, axis=2) + 0.5 * color
    overlay = Image.fromarray((overlay * 255).astype(np.uint8)).resize((384, 384), Image.BICUBIC)
    return {"prob": prob.numpy(), "shares": shares, "overlay": overlay, "threshold": threshold}


def run(image: Image.Image | None, name: str, edit: str = "None"):
    if image is None:
        raise gr.Error("Upload a grayscale malware image first.")
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    if min(arr.shape) < 16:
        raise gr.Error("This image is too small to be a byteplot (each side must be at least 16 pixels).")
    arr = EDITS[edit](arr)
    fam = families()
    out = analyse(arr, name)
    top = int(out["prob"].argmax())
    conf = float(out["prob"][top])
    text = f"## {fam[top]} · {conf:.1%} confidence\n"
    if conf < out["threshold"]:
        text += (f"\n**⚠ Low confidence.** The score is below this model's threshold of {out['threshold']:.1%}, "
                 "set on validation images. The sample may not belong to any known family.\n")
    if np.isnan(out["shares"]).any():
        text += "\nThe heatmap is empty for this image, so there is no region breakdown.\n"
    else:
        c, h, a = out["shares"]
        text += f"\n**Content {c:.0%} · Header {h:.0%} · Artifacts {a:.0%}**\n"
    text += f"\nImage size: {arr.shape[1]} × {arr.shape[0]} px · zero bytes: {(arr == 0).mean():.1%}"
    table = []
    for label, m in CHOICES:
        r = analyse(arr, m)
        i = int(r["prob"].argmax())
        table.append([label, fam[i], f"{r['prob'][i]:.1%}",
                      *("–" if np.isnan(s) else f"{s:.1%}" for s in r["shares"])])
    return text, out["overlay"], {fam[i]: float(p) for i, p in enumerate(out["prob"])}, table


def build() -> gr.Blocks:
    with gr.Blocks(title="Malware image classifier") as demo:
        gr.Markdown("# What did the classifier look at?\n"
                    "Upload a grayscale malware byteplot at its original size, because resizing it first changes the "
                    "header and padding measurements. Images only, never executables.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", image_mode="L", label="Byteplot", height=384)
                name = gr.Radio(CHOICES, value=ROBUST, label="Model")
                edit = gr.Radio(list(EDITS), value="None", label="Change the shortcuts first",
                                info="Try the same image with its shape or padding cue changed.")
                button = gr.Button("Classify", variant="primary")
            with gr.Column():
                text = gr.Markdown()
                overlay = gr.Image(label="Grad-CAM (bright = more influence)", height=384)
        probs = gr.Label(num_top_classes=5, label="Top families")
        table = gr.Dataframe(headers=["Model", "Family", "Confidence", "Content", "Header", "Artifacts"],
                             label="All models on this image", interactive=False)
        gr.Markdown("Region shares are approximate: the header is taken as the first 1,024 bytes, and zero "
                    "bytes outside it count as artifacts.")
        button.click(run, [image, name, edit], [text, overlay, probs, table])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().launch(share=a.share, server_port=a.port)
