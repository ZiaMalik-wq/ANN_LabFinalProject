# Implementation Plan: Do Lightweight Malware Image Classifiers Learn Shortcuts?

**Project:** Efficiency–Explainability Analysis on the Malimg Dataset  
**Proposal:** `FA23-BCS-174&31_ANNProposal.pdf`  
**Team Members:** Aneeq Ur Rehman (`FA23-BCS-031`) & Zia Mustafa (`FA23-BCS-174`)  
**Timeline:** 7 Days  
**Training Environment:** Google Colab (T4 GPU) + GitHub + Shared Google Drive  

---

## 1. Colab & Repository Architecture

To avoid Colab session timeouts and data mismatches between both members:

- **Code in GitHub:** Keep modular Python scripts/notebooks (`src/` + `notebooks/`) in this repository so both members run the exact same dataset loader, model definitions, and evaluation code inside Colab (`!git pull`).
- **Data & Artifacts in Shared Google Drive:** Mount a shared folder at `/content/drive/MyDrive/malimg_shortcuts/` containing:
  - `data/malimg/` — raw dataset (downloaded once)
  - `data/manifest.csv` — frozen split & metadata file (`filepath, family, label_id, orig_h, orig_w, zero_frac, phash, group_id, split`)
  - `checkpoints/{model_name}_seed{0,1,2}.pt` — saved best weights (early-stopped on validation macro-F1)
  - `results/` — CSVs for RQ1–RQ4 metrics, Grad-CAM attribution tables, and plots
- **Shared Technical Decisions (Lock on Day 1):**
  - **Input size & channels:** Use `128×128` if T4 speed allows (gives sharper Grad-CAM resolution for header vs. code masks than `64×64`), with `1` grayscale channel (modify `conv1` of `ResNet-18` and `MobileNetV2` to `in_channels=1`, or standardize on 3-channel replication across all 3 models, Grad-CAM, and the demo).
  - **Two Colab accounts = 2× GPU quota:** Split the 9 training runs (3 models × 3 seeds) across both members' Google accounts on Days 2–3, saving every checkpoint directly to the shared Drive folder.

---

## 2. Task Division Between the 2 Members

Aligned with Section 8 of the proposal, split the 4 workstreams so neither member is blocked while models train:

| Area | **Member A: Models, Pipeline & Efficiency** | **Member B: Shortcuts, Explainability & Demo** |
| :--- | :--- | :--- |
| **Core Ownership** | Track 1 (Data pipeline, training, RQ2) | Track 2 (Grad-CAM, RQ3) + Track 3 (RQ1, RQ4) |
| **Data Prep** | Download Malimg, pHash deduplication, stratified group split, `manifest.csv` | Metadata extraction (`orig_h`, `orig_w`, `zero_frac`) + per-family average images |
| **Training** | `ResNet-18` (3 seeds) + `Custom Small CNN` design & training (3 seeds) | `MobileNetV2` (3 seeds) + Random Forest shortcut baseline (**RQ1**) |
| **Evaluation** | **RQ2** table: accuracy, macro-F1, per-family recall, params, FLOPs (`thop`/`fvcore`), MB, CPU latency | **RQ3** (Grad-CAM + region masks + paired test + sanity check) & **RQ4** (shortcut removal tests) |
| **Demo & Report** | Validation confidence threshold + Methodology, RQ2, Literature table in report | Gradio/Streamlit web app + Abstract, RQ1/RQ3/RQ4 results & figures in report |

*(Aneeq and Zia can assign themselves to Member A or Member B based on preference.)*

---

## 3. Day-by-Day 7-Day Implementation Plan

### Day 1 — Data Pipeline, Deduplication & RQ1 Baseline
- **Member A:**
  - [ ] Set up the shared Google Drive folder and Git repository structure (update `Readme.md`).
  - [ ] Download Malimg (9,339 images, 25 families) into shared Drive.
  - [ ] Compute `imagehash.phash` for every image, cluster exact/near-duplicates (record Hamming threshold and exact duplicate count), and run a **group-aware stratified 70/15/15 split** so no duplicate group leaks across splits.
  - [ ] Freeze `manifest.csv` on Drive.
- **Member B:**
  - [ ] Write the metadata extractor (`orig_height`, `orig_width`, `zero_pixel_fraction`) before any resizing and merge into `manifest.csv`.
  - [ ] Train and evaluate the **RQ1 Random Forest** (`scikit-learn`) on those 3 numbers only; log accuracy and macro-F1 vs. the 4% random baseline.
  - [ ] Generate **per-family average images** across all 25 families to visually verify header/padding patterns.
- **End-of-Day Handoff:** Frozen `manifest.csv`, duplicate count reported, **RQ1 result complete**.

---

### Day 2 — Baseline Training (`ResNet-18` & `MobileNetV2`) + Mask Prototyping
- **Member A (Colab Account 1):**
  - [ ] Implement the PyTorch `Dataset` (supporting both stretched resize and aspect-ratio-preserving pad+resize) and class-weighted `CrossEntropyLoss`.
  - [ ] Write the shared training loop (Adam, early stopping on validation macro-F1, checkpointing to Drive, seed logging).
  - [ ] Train **ResNet-18** from scratch for **3 seeds**; save checkpoints + training curves.
- **Member B (Colab Account 2):**
  - [ ] Using the same shared training script, train **MobileNetV2** from scratch for **3 seeds**; save checkpoints.
  - [ ] Build and unit-test the **region mask generator**:
    - `header` = top `ceil(1024 / orig_width)` rows in original coordinates, resized with nearest-neighbor.
    - `artifact` = zero-valued pixels (`pixel == 0`) + resize-induced padding edges.
    - `content` = remaining pixels.
- **End-of-Day Handoff:** 6 trained checkpoints (`ResNet-18` ×3, `MobileNetV2` ×3) + verified region mask function.

---

### Day 3 — Custom Small CNN & Efficiency Benchmarking (RQ2)
- **Member A (Colab GPU + CPU runtime):**
  - [ ] Design the **Custom Small CNN** (3–4 conv blocks + Global Average Pooling, targeting ~100–300K parameters).
  - [ ] Train it for **3 seeds** with the exact same optimizer, loss, and early stopping rules.
  - [ ] Run **RQ2 efficiency measurements** across all 3 architectures: parameter count, FLOPs (`fvcore` or `thop`), `.pt` file size (MB), and **CPU inference time** (ms/image averaged over 1,000 images on a single standard Colab CPU instance).
- **Member B:**
  - [ ] Compute aggregate **RQ2 performance metrics** (mean ± std across 3 seeds for accuracy, macro-F1, and per-family recall) for all 3 models.
  - [ ] Build the **Grad-CAM pipeline** (`pytorch-grad-cam`) targeting the final conv layer of each architecture (`ResNet-18`, `MobileNetV2`, `Custom Small CNN`) and test on 10 sample images.
- **End-of-Day Handoff:** All 9 trained checkpoints complete, **RQ2 table finished**, Grad-CAM working on all 3 architectures.

---

### Day 4 — Region Attribution & Sanity Check (RQ3)
- **Member B (Colab GPU):**
  - [ ] Generate Grad-CAM heatmaps on the entire **test split** for all 3 models.
  - [ ] Compute normalized **attribution mass** (`sum(heatmap * mask) / sum(heatmap)`) per region (`Content`, `Header`, `Artifacts`), aggregated per family and per model.
  - [ ] Run a **paired statistical test** (e.g., Wilcoxon signed-rank or paired t-test across test images) comparing small vs. medium vs. large models.
- **Member A:**
  - [ ] Run the **weight-randomization sanity check** (Adebayo et al.): randomize model weights, regenerate Grad-CAM maps on test samples, and measure similarity against trained heatmaps to confirm faithfulness.
  - [ ] Calibrate the **low-confidence warning threshold** on the validation set for the demo app.
- **End-of-Day Handoff:** **RQ3 results + statistical test + sanity check** complete.

---

### Day 5 — Shortcut Removal Tests (RQ4)
- **Member B (Colab GPU):**
  - [ ] Construct the 3 modified test sets on the exact same test images:
    - **(a)** Aspect-ratio-preserving resize (removes file-size shape cue)
    - **(b)** Zero/padding regions replaced with random noise (removes padding cue)
    - **(c)** Both (a) and (b) combined
  - [ ] Evaluate all 9 trained checkpoints across (a), (b), and (c); compute accuracy & macro-F1 drops vs. standard test performance.
- **Member A:**
  - [ ] Generate clean publication-ready plots:
    - Accuracy/Macro-F1 vs. Params/FLOPs (**RQ2**)
    - Stacked bar chart of Content/Header/Artifact attribution per model (**RQ3**)
    - Accuracy drop comparison under shortcut removal (**RQ4**)
    - Per-family recall & average-image + Grad-CAM visual panels
  - [ ] *(Optional stretch only if ahead of schedule)*: Retrain Small CNN & ResNet-18 on modified images to test if shortcut removal forces content learning.
- **End-of-Day Handoff:** **RQ4 results** and all core experimental figures complete.

---

### Day 6 — Interactive Demo App
- **Member B:**
  - [ ] Build the **Gradio** (recommended for direct Colab `share=True` hosting) or **Streamlit** app accepting grayscale image uploads only (never executables).
  - [ ] Wire up: model selector (Large / Medium / Small), predicted family + confidence score, Grad-CAM overlay, region attribution breakdown (`Content X% · Header Y% · Artifacts Z%`), and low-confidence warning.
- **Member A:**
  - [ ] Load all 3 best checkpoints into the app, verify inference & region percentages match Day 4 outputs, and test edge cases (extreme aspect ratios, high zero-padding families like `Allaple.A` / small families like `Skintrim.N`).
  - [ ] Draft the **Methodology**, **RQ2**, and **Limitations** sections of the final report while testing.
- **End-of-Day Handoff:** Working, tested demo app + screenshots for the report.

---

### Day 7 — Final Report Assembly, Literature Table & Buffer
- **Both Members:**
  - [ ] **Member B:** Draft **RQ1, RQ3, RQ4** analysis, insert Grad-CAM visual examples and per-family findings, finalize citations.
  - [ ] **Member A:** Finalize **RQ2 table**, **Literature comparison table**, abstract/conclusion answering the main research question, and proofread all numbers against saved CSVs.
  - [ ] Buffer for re-running any flagged experiment or polishing demo walkthrough.

---

## 4. Key Colab Pitfalls & Contingency Order

- **Colab Disconnects:** Save checkpoints and `results/*.csv` to Google Drive immediately after each seed finishes; never store results only in `/content/`.
- **Header Mask Alignment:** `header = first 1,024 bytes` corresponds to `ceil(1024 / orig_width)` rows in the *original* unresized image—compute masks before resizing to `128×128` (or `64×64`), otherwise narrow/wide images will misalign the header boundary.
- **Contingency Drop Order (from Proposal Section 8):** If training or Colab quota runs short, drop in this exact order:
  1. Retraining models on modified images (Day 5 stretch goal)
  2. Medium model (`MobileNetV2`)
  3. Weight-randomization sanity check
  - **Never drop:** RQ1 shortcut baseline, Large (`ResNet-18`) vs. Small (`Custom CNN`) comparison, Grad-CAM region attribution (RQ3), and shortcut removal test (RQ4).
