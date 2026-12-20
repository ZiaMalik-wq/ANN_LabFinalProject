# Do Lightweight Malware Image Classifiers Learn Shortcuts?

**An Efficiency–Explainability Analysis on the Malimg Dataset**  
Course: ANN and Deep Learning — COMSATS University Islamabad, Lahore Campus  
Team: Aneeq Ur Rehman (`FA23-BCS-031`) & Zia Mustafa (`FA23-BCS-174`)

---

## Repository Structure

- `FA23-BCS-174&31_ANNProposal.pdf` — Approved project proposal and literature review
- `IMPLEMENTATION_PLAN.md` — 7-day execution plan and 2-member task split
- `src/` — Core Python modules (data preparation, models, training, evaluation, Grad-CAM)
- `notebooks/` — Thin Google Colab runner notebooks calling `src/`

*(Datasets, `.pt` checkpoints, and result CSVs are stored in a shared Google Drive folder `MyDrive/malimg_shortcuts/` and ignored by Git.)*

---

## Google Drive & Colab Setup

1. **Shared Drive folder:** `MyDrive/malimg_shortcuts/` with subfolders `data/`, `checkpoints/`, and `results/`.
   - If the folder is shared with you, open **Shared with me** in Google Drive → **Organize → Add shortcut to Drive** into **My Drive** so `/content/drive/MyDrive/malimg_shortcuts` resolves identically for both members.
2. **Run in Colab:** Open `notebooks/02_full_pipeline.ipynb`, choose a **T4 GPU** runtime, then **Run all**. Finished training runs are skipped, so re-running after a disconnect is safe.

| Step | Command |
|---|---|
| Download, deduplicate, split | `python -m src.prepare_data` |
| Cache image variants and region masks | `python -m src.data` |
| RQ1: shortcut-only baseline | `python -m src.shortcut_baseline` |
| Train 3 models x 3 seeds | `python -m src.train` |
| RQ2 and RQ4: performance, efficiency, shortcut removal | `python -m src.evaluate` |
| RQ3: Grad-CAM region attribution | `python -m src.attribution` |
| Figures | `python -m src.figures` |
| RQ4 follow-ups | `python -m src.followup` |
| Shortcut-robust training, cross-validation, hyperparameters, MaleVis | `python -m src.experiments robust`, `cv`, `hparams`, `external` (or `notebooks/03_guideline_experiments.ipynb`) |
| Tables and figures for these experiments | `python -m src.summarize` |
| Demo | `python app.py` |
| Report and slides | `report/Final_Report.docx`, `report/Presentation.pptx` |
| Tests | `python -m pytest tests` |

Outside Colab, the commands use this folder's own `data/`, `checkpoints/` and `results/`.
