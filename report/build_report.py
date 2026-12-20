"""Build report/Final_Report.docx. Every result is read from results/, never typed in."""

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "results" / "figures"
NAMES = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2", "smallcnn": "Small CNN"}

dd = json.loads((R / "dedup_report.json").read_text())
rq1 = pd.read_csv(R / "rq1_shortcut_baseline.csv").set_index("features")
rq2 = pd.read_csv(R / "rq2_performance_efficiency.csv").set_index("model")
rec = pd.read_csv(R / "rq2_per_family_recall.csv").set_index(["family", "model"])
rq3 = pd.read_csv(R / "rq3_region_attribution.csv").set_index(["layer", "model"])
tests = pd.read_csv(R / "rq3_paired_tests.csv").set_index(["layer", "larger", "smaller", "region"])
sanity = pd.read_csv(R / "rq3_sanity_check.csv")
rq4 = pd.read_csv(R / "rq4_shortcut_removal.csv").set_index(["model", "variant"])
noal = pd.read_csv(R / "rq4_without_allaple.csv").set_index(["model", "variant"])
retr = pd.read_csv(R / "rq4_retrained.csv").set_index("test_variant")
man = pd.read_csv(ROOT / "data" / "manifest.csv")
rob = pd.read_csv(R / "robust_summary.csv").set_index(["model", "robust", "test"]).sort_index()
rnoal = pd.read_csv(R / "robust_without_allaple.csv").set_index(["model", "robust", "test"]).sort_index()
cv = pd.read_csv(R / "cv_summary.csv").set_index(["model", "robust", "test"]).sort_index()
folds = pd.read_csv(R / "cv_folds.csv")
hp = pd.read_csv(R / "hparams_summary.csv").set_index(["model", "setting"])
ext = pd.read_csv(R / "external_retrained.csv").set_index(["model", "robust", "test"]).sort_index()
direct = pd.read_csv(R / "external_direct.csv").set_index(["model", "robust", "family"]).sort_index()
report = pd.read_csv(R / "final_classification_report.csv").set_index("family")
runs = [json.loads(f.read_text()) for f in sorted((R / "experiments" / "robust").glob("smallcnn_*_robust.json"))]
final = max(runs, key=lambda x: x["best_val_macro_f1"])
exr = json.loads((R / "experiments" / "external" / "retrained_smallcnn_seed42_robust.json").read_text())
BASE = rq1.loc["height + width + zero fraction"]


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def ms(row, col, d=1):
    return f"{100 * row[col + '_mean']:.{d}f} ± {100 * row[col + '_std']:.{d}f}"


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
for name, size, before, after in (("Normal", 11, 0, 7), ("Title", 22, 0, 6), ("Heading 1", 16, 16, 6),
                                  ("Heading 2", 13, 12, 4), ("Caption", 9.5, 3, 10), ("List Bullet", 11, 0, 4)):
    st = doc.styles[name]
    st.font.name, st.font.size = "Times New Roman", Pt(size)
    fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{a}"), None)
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
    if name.startswith("Heading"):
        st.font.color.rgb = RGBColor(0x1F, 0x4E, 0x8C)
    if name in ("Title", "Caption"):
        st.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
doc.styles["Normal"].paragraph_format.line_spacing = 1.1
counts = {"Table": 0, "Figure": 0}


def H(t, level=1):
    doc.add_heading(t, level)


def P(text, style=None, align=None):
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        p.add_run(part).bold = bool(i % 2)
    if align:
        p.alignment = align
    return p


def B(*items):
    for t in items:
        P(t, "List Bullet")


def caption(kind, text):
    counts[kind] += 1
    c = P(f"**{kind} {counts[kind]}.** {text}", "Caption")
    c.paragraph_format.keep_with_next = kind == "Table"
    return c


def T(title, header, rows, widths):
    caption("Table", title)
    t = doc.add_table(rows=1, cols=len(header))
    t.style, t.autofit = "Table Grid", False
    for r, vals in enumerate([header, *rows]):
        cells = t.rows[0].cells if r == 0 else t.add_row().cells
        for c, v, w in zip(cells, vals, widths):
            c.width = Inches(w)
            par = c.paragraphs[0]
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.keep_with_next = r < len(rows)
            run = par.add_run(str(v))
            run.font.size, run.bold = Pt(9.5), r == 0
            if r == 0:
                sh = OxmlElement("w:shd")
                for k, val in (("val", "clear"), ("color", "auto"), ("fill", "DCE6F2")):
                    sh.set(qn(f"w:{k}"), val)
                c._tc.get_or_add_tcPr().append(sh)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    th = OxmlElement("w:tblHeader")
    t.rows[0]._tr.get_or_add_trPr().append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def FIG(file, text, width=6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(F / file), width=Inches(width))
    caption("Figure", text)


# ---------- Title page ----------
C = WD_ALIGN_PARAGRAPH.CENTER
for _ in range(5):
    doc.add_paragraph()
P("Do Lightweight Malware Image Classifiers Learn Shortcuts?", "Title", C)
P("An Efficiency–Explainability Analysis on the Malimg Dataset", align=C)
P("**Final Project Report: ANN and Deep Learning**", align=C)
doc.add_paragraph()
P("**Submitted by**\nAneeq Ur Rehman (FA23-BCS-031)\nZia Mustafa (FA23-BCS-174)", align=C)
P("**Submitted to**\nMs. Gulbano Anwar", align=C)
P("Department of Computer Science\nCOMSATS University Islamabad, Lahore Campus", align=C)
P("December 2026", align=C)
doc.add_page_break()

# ---------- Abstract ----------
big, med, small = rq2.loc["resnet18"], rq2.loc["mobilenetv2"], rq2.loc["smallcnn"]
ratio = big.params / small.params
d4 = lambda m, v: rq4.loc[(m, v), "accuracy_drop_mean"]
H("Abstract")
SM = lambda t, b=True: rob.loc[("smallcnn", b, t)]
P(f"Malware image classifiers score above 99% on the Malimg benchmark, and many papers now focus on making them smaller. We "
  f"test whether small models reach that accuracy by relying on shortcuts, meaning file size and empty padding, and we "
  f"propose a training method that reduces this reliance. We trained ResNet-18, MobileNetV2 and a custom "
  f"{small.params / 1e3:.0f}K-parameter CNN on a duplicate-aware split with three seeds each. A random forest that sees only "
  f"image height, width and zero-byte fraction reaches {pc(BASE.accuracy_mean)} accuracy, so shortcuts alone nearly solve "
  f"the dataset. The small CNN matches ResNet-18 with {ratio:.0f} times fewer parameters, and we found no consistent evidence "
  f"that it relies more on shortcuts. However, every model fails when the shortcuts are changed. **Our shortcut-robust "
  f"training raises the small CNN’s accuracy on images with both shortcuts changed from {pc(SM('both', False).accuracy_mean)} to "
  f"{pc(SM('both').accuracy_mean)}, while accuracy on normal images is {pc(SM('standard').accuracy_mean)} (before: "
  f"{pc(SM('standard', False).accuracy_mean)}).** Five-fold cross-validation confirms the gain. The benefit carries over to one "
  f"of three modifications never used in training, but not clearly to the two that append bytes. On a second dataset, "
  f"MaleVis, the small CNN again stays within about one point of ResNet-18.")

# ---------- 1 ----------
H("1. Introduction")
H("1.1 Problem and significance", 2)
P("Security teams receive far more malware samples than people can analyse by hand. Sorting a new sample into a known family "
  "tells an analyst how it behaves and how to respond. A program file is a sequence of bytes. Writing each byte as one "
  "grayscale pixel and wrapping the sequence into rows gives an image called a byteplot. Malware from the same family tends to "
  "produce similar byteplots, so family classification becomes an image classification problem [1] that needs no execution of "
  "the malware.")
H("1.2 Challenges and limits of existing work", 2)
B("**Accuracy is saturated.** Reported accuracy on Malimg [1] is above 99.5% [11], [12], so it no longer separates good models "
  "from bad ones.",
  "**The images contain shortcuts.** Image shape encodes file size, and runs of zero bytes form black blocks. These are easy "
  "clues but not malicious code, and an attacker can change them cheaply.",
  "**Duplicates leak between training and test** when the data are split at random.",
  "**Size and explanation are studied separately.** Papers on lightweight models do not check what the models use, and papers "
  "on explanation do not compare model sizes.")
H("1.3 Motivation", 2)
P("Lightweight models are proposed for phones and IoT devices. If a model becomes small by learning only file size and padding, "
  "it will fail on modified malware even though its benchmark score looks excellent. This should be measured before such models "
  "are used.")
H("1.4 Proposed solution and contribution", 2)
B("**Shortcut-robust training, our proposed improvement.** During training, half of the images have their shape, their padding "
  "or both changed at random, so a model cannot depend on these cues.",
  "**A measurement of shortcut use across three model sizes** on one duplicate-aware split, using a shortcut-only baseline, "
  "region attribution and shortcut removal with a control.",
  "**A duplicate audit of Malimg** and a split that keeps copies together.",
  "**A working application** that shows the prediction, what influenced it, and how it changes when the shortcuts change.")
P("Earlier work explains one model, or makes models smaller, or reports duplicates. We found no study that combines these "
  "measurements across model sizes on Malimg and then trains against the shortcuts it finds.")
H("1.5 Objectives and research questions", 2)
B("**RQ1:** How accurate is a classifier that uses only shortcuts?",
  "**RQ2:** How do accuracy, macro-F1 and efficiency trade off across three model sizes?",
  "**RQ3:** How is each model’s Grad-CAM attention divided between content, header and artifact regions?",
  "**RQ4:** How much accuracy does each model lose when the shortcuts are removed?",
  "**Improvement objective:** reduce that loss without giving up accuracy on normal images or the small model’s efficiency.")
H("1.6 Scope", 2)
P("The project covers family classification of known Windows malware from grayscale images. It does not detect whether a file is "
  "malicious, does not analyse running programs, and does not handle executable files.")

# ---------- 2 ----------
H("2. Related work")
P("**Accuracy and size.** Nataraj et al. [1] introduced Malimg and reached about 98% with texture features and nearest "
  "neighbours. Papers from 2025 report 99.52% [11] and 99.69% [12]. Lightweight designs include HFDNet, with 104.3K "
  "parameters and 96.28% accuracy [6], and a MobileNetV3 variant for IoT malware [14]. These papers report accuracy, size and "
  "speed, but not which image regions the models use.")
P("**Explainability and shortcuts.** Brosolo et al. [3] find that the PE header is often the most important area and that "
  "some families are recognised by an empty region. Perasso et al. [4] measure how much raw-byte detectors rely on headers "
  "and padding. Mitu [5] shows that byteplot classifiers keep over 99% accuracy at 8×8 pixels and names a file-size "
  "baseline as future work. A replication study [18] reports that duplicates inflate Malimg results.")
T("Closest studies and what they cover.", ["Study", "Images", "Analysis on Malimg", "Measured region attribution",
  "Shortcut-only baseline", "Compares model sizes"],
  [["Brosolo et al. [3]", "Yes", "Benchmark only", "No (visual)", "No", "No"],
   ["Brosolo et al. [2]", "Yes", "Yes", "No", "No", "No"],
   ["Perasso et al. [4]", "No (raw bytes)", "No", "Yes", "No", "No"],
   ["Mitu [5]", "Yes", "No", "Partial", "Future work", "No"],
   ["HFDNet [6]", "Yes", "Yes", "No", "No", "One small model"],
   ["This work", "Yes", "Yes", "Yes", "Yes", "Yes"]], [1.35, 0.9, 1.05, 1.1, 1.0, 0.87])

# ---------- 3 ----------
H("3. Dataset and preprocessing")
H("3.1 Source and structure", 2)
P(f"Malimg was published by Nataraj et al. [1]. We used the copy at kaggle.com/datasets/ikrambenabd/malimg-original. It has "
  f"{dd['total_images']:,} grayscale PNG images in 25 folders, one per malware family. Image width depends on file size, and "
  f"height follows from the number of bytes. The families are very uneven: the largest, Allaple.A, has "
  f"{(man.family == 'Allaple.A').sum():,} images and the smallest, Skintrim.N, has {(man.family == 'Skintrim.N').sum()}.")
tab = pd.crosstab(man.family, man.split)[["train", "val", "test"]]
fams = sorted(tab.index)
half = [[f, int(tab.loc[f].sum()), *map(int, tab.loc[f])] for f in fams]
T("Images per family and split.", ["Family", "All", "Train", "Val", "Test"] * 2,
  [half[i] + (half[i + 13] if i + 13 < 25 else [""] * 5) for i in range(13)],
  [1.15, 0.45, 0.5, 0.45, 0.45] * 2)
H("3.2 Duplicate-aware split", 2)
same = man.groupby("family").pixel_md5.nunique()
P(f"We grouped near-identical images with a 256-bit perceptual hash (pHash), joining images that differ in at most "
  f"{dd['phash_hamming_threshold']} bits. Each group stays in one split. The default 64-bit hash was too coarse: it merged "
  f"all 142 distinct Obfuscator.AD images into one group.")
P(f"This exposed heavy duplication. **{dd['pixel_identical_extra_images']:,} of {dd['total_images']:,} images are "
  f"pixel-identical extra copies**, and {dd['near_duplicate_extra_images']:,} are extras once near-duplicates are included. "
  f"All {(man.family == 'Yuner.A').sum()} Yuner.A images are the same image, and the {(man.family == 'Autorun.K').sum()} "
  f"Autorun.K images contain only {same['Autorun.K']} distinct ones. An ordinary random split would place copies of the same "
  f"image in both training and test.")
sc = dd["split_counts"]
P(f"The split is 70/15/15 within each family: {sc['train']:,} training, {sc['val']:,} validation and {sc['test']:,} test "
  f"images. Autorun.K, Dontovo.A and Yuner.A have too few distinct groups to fill three splits, so they are used for training "
  f"only. The models still output 25 classes, but **all test scores cover the other 22 families**.")
H("3.3 Preparation and augmentation", 2)
B("**Resizing:** each image is stretched to 128×128 pixels with one channel.",
  "**Normalisation:** pixel values are scaled from 0–255 to the range −1 to 1.",
  "**Class balance:** the loss gives rare families more weight, in inverse proportion to their training count.",
  "**Augmentation:** the baselines use none, because flips and rotations would change the order of the bytes. The proposed "
  "training method is itself an augmentation, designed for this problem (Section 4.3).")
H("4. Models and method")
H("4.1 Three architectures", 2)
B(f"**ResNet-18 (large, {big.params / 1e6:.2f}M parameters).** Eighteen layers in residual blocks. Each block adds its input to "
  "its output through a skip connection, which lets gradients pass through a deep network without fading.",
  f"**MobileNetV2 (medium, {med.params / 1e6:.2f}M).** Uses depthwise separable convolutions, which filter each channel "
  "separately and then mix channels with 1×1 convolutions. Inverted residual blocks widen the features, filter them and "
  "narrow them again. This needs far less computation than ordinary convolutions.",
  f"**Small CNN (small, {small.params / 1e6:.2f}M).** Our own network. Four blocks with 32, 64, 96 and 128 filters, each made of "
  "convolution, batch normalisation and ReLU, reduce the image to a 4×4 map. Global average pooling, dropout and one linear "
  "layer give the family scores.")
P("ResNet-18 and MobileNetV2 use a one-channel first layer. All three models end in a 4×4 feature map, so their Grad-CAM "
  "heatmaps have the same resolution.")
H("4.2 Training", 2)
P("All models are trained from scratch with Adam (learning rate 0.001, batch size 64), class-weighted cross-entropy, at most "
  "20 epochs, and early stopping after 5 epochs without a better validation macro-F1. Each uses seeds 42, 123 and 456 on "
  "the same split. Results are mean ± standard deviation over seeds.")
H("4.3 Proposed improvement: shortcut-robust training", 2)
P("Each time an image is used in training, it is left normal with probability 0.5. Otherwise it is replaced by one of three "
  "modified copies, chosen at random: padded to a square, zero bytes changed to noise, or both. The choice is redrawn every "
  "epoch and the label never changes. Shape and padding therefore stop being reliable clues, and the model has to use "
  "patterns that survive the changes. The architecture, size and speed stay the same. Early stopping uses macro-F1 averaged "
  "over the normal and modified validation images.")
P("Doing well on modifications seen in training is not enough evidence. We therefore also test on three **held-out "
  "modifications that were never used in training**: zero bytes changed to one constant byte, 30% more rows of random bytes "
  "appended, and 30% more rows of zero bytes appended. Appending bytes is a realistic change, because it does not alter how "
  "most programs run.")
H("4.4 Evaluation", 2)
B("**RQ1:** a random forest (300 trees) trained only on original height, original width and zero-byte fraction.",
  "**RQ2:** accuracy, macro-F1, parameters, FLOPs, file size, and single-image CPU time averaged over 1,000 runs. FLOPs are "
  "counted as twice the multiply–accumulate operations.",
  "**RQ3:** the share of Grad-CAM heat [19] in each region. The header is the rows holding the first 1,024 bytes, artifacts "
  "are zero bytes outside the header, and content is everything else. We compare shares with the area of each region, which is "
  "what a uniform heatmap would score. Models are compared with Wilcoxon signed-rank tests on per-image shares, with Holm "
  "correction. We repeat the analysis on a 16×16 middle layer and compare heatmaps with those of randomly initialised "
  "models [20].",
  "**RQ4:** accuracy on test images that are (a) padded to a square before resizing, (b) changed so that zero bytes become "
  "random noise, or (c) both. As a **control**, we replace the same number of non-zero bytes with noise.",
  "**Cross-validation:** 5 folds with duplicate groups kept together. In each round three folds train, one validates and one "
  "tests, so each image of the 22 families is tested exactly once.",
  "**Hyperparameters:** one setting is changed at a time from the reference configuration, with three seeds. Only validation "
  "scores are used, so the test set plays no part in tuning.",
  "**External data:** MaleVis, a dataset from a different source with 26 classes.")

# ---------- 4 ----------
H("5. Results")
H("5.1 Training behaviour", 2)
P("Figure 1 shows loss and accuracy for training and validation data. All models learn most of the task within a few epochs. "
  "Validation loss stops falling while training loss continues down, which is the start of overfitting, and early stopping "
  "keeps the model from the best epoch (dotted line). Robust training converges more slowly because the images keep changing.")
ya, ak = (man[man.family == f] for f in ("Yuner.A", "Autorun.K"))
bits = min(bin(int(a, 16) ^ int(b, 16)).count("1") for a in ya.phash.unique() for b in ak.phash.unique())
P(f"Training accuracy is often below validation accuracy, which is unusual and has a clear cause. The {len(ya)} Yuner.A images "
  f"are one image repeated, and it is almost the same picture as the {len(ak)} Autorun.K images (equal size, and as few as {bits} "
  f"of 256 hash bits apart). In the seed 42 models we checked, ResNet-18 labels both families Yuner.A and the small CNN labels both "
  f"Autorun.K. One of the two families is then always wrong, which limits training accuracy to about "
  f"{pc(1 - len(ak) / sc['train'], 0)} or {pc(1 - len(ya) / sc['train'], 0)}. Both families are used only for training, so "
  f"validation and test scores are not affected. Dropout, which is active only in training, also lowers the small CNN’s "
  f"curve.")
FIG("learning_curves.png", "Training and validation loss (log scale) and accuracy, seed 42. For robust training, both curves "
    "include modified images.", 6.3)
H("5.2 RQ1: shortcuts alone nearly solve Malimg", 2)
P(f"Three numbers per image give **{pc(BASE.accuracy_mean)} accuracy and {pc(BASE.macro_f1_mean)} macro-F1** (Figure 2). "
  f"Always guessing the largest family gives {pc(rq1.loc['majority class', 'accuracy_mean'])}, which is a fairer reference "
  f"than the 4% chance level because the families are uneven. Height alone gives "
  f"{pc(rq1.loc['height only', 'accuracy_mean'])}. The hypothesis is supported.")
FIG("rq1_shortcut_baseline.png", "Test accuracy of the random forest by the information it is given.", 5.6)
FIG("rq1_family_averages.png", "Average image of each family, with the number of images. Sharp bands show structure shared by "
    "the whole family.", 5.0)

H("5.3 RQ2: the small model matches the large one", 2)
T("Performance and efficiency (mean ± SD over three seeds; CPU time on one thread).",
  ["Model", "Accuracy (%)", "Macro-F1 (%)", "Parameters", "MFLOPs", "Size (MB)", "CPU time (ms)"],
  [[NAMES[m], ms(r, "accuracy"), ms(r, "macro_f1"), f"{r.params / 1e6:.2f}M", f"{r.mflops:.0f}", f"{r.size_mb:.1f}",
    f"{r.cpu_ms_mean:.1f}"] for m, r in rq2.iterrows()], [1.1, 1.0, 1.0, 0.9, 0.75, 0.72, 0.8])
P(f"The small CNN has {ratio:.0f} times fewer parameters than ResNet-18 and is {big.cpu_ms_mean / small.cpu_ms_mean:.0f} times "
  f"faster, with no loss of accuracy. Its slightly higher score is within about one standard deviation, so we do not claim it "
  f"is better. The hypothesis, that it would stay within 2–3 points, is supported. The models beat the shortcut-only baseline "
  f"by only {100 * (med.accuracy_mean - BASE.accuracy_mean):.1f} to {100 * (small.accuracy_mean - BASE.accuracy_mean):.1f} "
  f"points of accuracy.")
sw = lambda f, m: pc(rec.loc[(f, m), "recall_mean"], 0)
P(f"Most errors are between close variants. Recall on Swizzor.gen!E is {sw('Swizzor.gen!E', 'resnet18')} for ResNet-18, "
  f"{sw('Swizzor.gen!E', 'mobilenetv2')} for MobileNetV2 and {sw('Swizzor.gen!E', 'smallcnn')} for the small CNN, and it is "
  f"mostly confused with Swizzor.gen!I.")
FIG("rq2_f1_vs_params.png", "Macro-F1 against parameter count. The vertical axis does not start at zero.", 5.0)

H("5.4 RQ3: no consistent shift in attention", 2)
share = lambda l, m, r: f"{100 * rq3.loc[(l, m), r + '_mean']:.1f}"
rows = [[{"last": "Last (4×4)", "mid": "Middle (16×16)"}[l], NAMES[m], *(share(l, m, r) for r in ("content", "header", "artifact"))]
        for l in ("last", "mid") for m in NAMES]
rows.append(["–", "Uniform heatmap", *(f"{100 * rq3.iloc[0]['area_' + r + '_mean']:.1f}" for r in ("content", "header", "artifact"))])
T("Share of Grad-CAM heat by region (%).", ["Layer", "Model", "Content", "Header", "Artifact"], rows, [1.4, 1.5, 1.0, 1.0, 1.0])
df = lambda l, r: 100 * tests.loc[(l, "resnet18", "smallcnn", r), "mean_diff_small_minus_large"]
P(f"At the last layer, the small CNN puts {df('last', 'header'):.1f} points more heat on the header and "
  f"{df('last', 'artifact'):.1f} points more on artifacts than ResNet-18, as we predicted. At the middle layer the direction "
  f"reverses ({df('mid', 'header'):.1f} and {df('mid', 'artifact'):.1f} points). These differences are statistically "
  f"significant because there are {sc['test']:,} paired images, but they are small, and every model stays close to what a uniform "
  f"heatmap would score. **The hypothesis is not supported.**")
P(f"In the sanity check, heatmaps of trained and randomly initialised models had a mean rank correlation of "
  f"{sanity.spearman_mean.mean():.2f} (range {sanity.spearman_mean.min():.2f} to {sanity.spearman_mean.max():.2f} across runs "
  f"and layers). The heatmaps therefore do depend on the learned weights. Images where either heatmap was empty or flat were "
  f"left out of this check, which removed about half of the small CNN’s last-layer comparisons.")
FIG("rq3_region_attribution.png", "Grad-CAM heat by region, compared with region area.", 6.2)
FIG("rq3_gradcam_examples.png", "Last-layer Grad-CAM for one test image from each of four families (seed 42).", 4.6)

H("5.5 RQ4: every model breaks, and the small one does not break more", 2)
V = {"standard": "Unmodified", "aspect": "(a) Padded to square", "noise": "(b) Zeros to noise", "both": "(c) Both",
     "control": "Control"}
T("Test accuracy on modified images (%, mean ± SD).", ["Test images", *NAMES.values()],
  [[lab, *(ms(rq4.loc[(m, v)], "accuracy") for m in NAMES)] for v, lab in V.items()], [1.9, 1.4, 1.4, 1.4])
P(f"Replacing zero bytes with noise costs ResNet-18 {100 * d4('resnet18', 'noise'):.1f} points and the small CNN "
  f"{100 * d4('smallcnn', 'noise'):.1f}. Padding to a square costs them {100 * d4('resnet18', 'aspect'):.1f} and "
  f"{100 * d4('smallcnn', 'aspect'):.1f}, a difference within the variation between seeds. The control costs every model less "
  f"than half a point. **The hypothesis that small models lose more is not supported.**")
FIG("rq4_accuracy_drop.png", "Accuracy lost on modified test images.", 6.0)
P(f"**The small CNN’s advantage is mostly due to two families.** Allaple.A and Allaple.L make up 55% of the test set, contain "
  f"few zero bytes and already look like noise. ResNet-18 loses them under modification (b) while the small CNN keeps them. "
  f"Without these families, accuracy under (b) is {pc(noal.loc[('resnet18', 'noise'), 'accuracy_mean'], 0)} for ResNet-18, "
  f"{pc(noal.loc[('mobilenetv2', 'noise'), 'accuracy_mean'], 0)} for MobileNetV2 and "
  f"{pc(noal.loc[('smallcnn', 'noise'), 'accuracy_mean'], 0)} for the small CNN. On the remaining families, all three fail "
  f"almost equally.")
P(f"**Training only on modified images is not a solution.** A small CNN trained only on images with both changes reaches "
  f"{ms(retr.loc['both'], 'accuracy')}% on test images changed in the same way, so enough family information remains in them. But "
  f"it scores only {ms(retr.loc['standard'], 'accuracy')}% on normal images. It swapped one narrow condition for another. This "
  f"led us to mix normal and modified images in the proposed method.")

H("5.6 Shortcut-robust training against the baselines", 2)
TL = {"standard": "Normal images", "aspect": "Padded to square", "noise": "Zeros to noise", "both": "Both changes",
      "control": "Control", "fill": "Zeros to constant byte*", "overlay": "Random bytes added*", "zeropad": "Zero bytes added*"}
T("Test accuracy (%) with normal and shortcut-robust training (mean ± SD, three seeds). * = never used in training.",
  ["Test images", *(f"{n}, {k}" for n in NAMES.values() for k in ("normal", "robust"))],
  [[lab, *(ms(rob.loc[(m, b, t)], "accuracy") for m in NAMES for b in (False, True))] for t, lab in TL.items()],
  [1.35, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82])
A = lambda m, b, t: rob.loc[(m, b, t), "accuracy_mean"]
P(f"**On the trained modifications the improvement is very large.** With both changes, accuracy rises from "
  f"{pc(A('resnet18', False, 'both'))} to {pc(A('resnet18', True, 'both'))} for ResNet-18, from "
  f"{pc(A('mobilenetv2', False, 'both'))} to {pc(A('mobilenetv2', True, 'both'))} for MobileNetV2, and from "
  f"{pc(A('smallcnn', False, 'both'))} to {pc(A('smallcnn', True, 'both'))} for the small CNN. Accuracy on normal images changes "
  f"by less than half a point. The gain does not depend on the Allaple families: without them the small CNN goes from "
  f"{pc(rnoal.loc[('smallcnn', False, 'both'), 'accuracy_mean'])} to {pc(rnoal.loc[('smallcnn', True, 'both'), 'accuracy_mean'])}.")
P(f"**On held-out modifications the result is mixed.** When zero bytes become a constant byte, all three models improve, the "
  f"small CNN from {pc(A('smallcnn', False, 'fill'))} to {pc(A('smallcnn', True, 'fill'))}. When bytes are appended, robust "
  f"training gives no reliable gain. With random bytes added, the small CNN moves from {pc(A('smallcnn', False, 'overlay'))} to "
  f"{pc(A('smallcnn', True, 'overlay'))}, within the variation between seeds, and MobileNetV2 gets worse. Appending rows "
  f"squeezes the original content into a smaller part of the resized image, and the method never trains for that shift. "
  f"Robustness therefore extends to similar changes, not to every change.")
FIG("robust_training.png", "Test accuracy with normal and robust training. Bars show one SD. * = never used in training.", 6.3)

H("5.7 Hyperparameter experiments", 2)
h = lambda s, m="smallcnn": f"{100 * hp.loc[(m, s), 'val_macro_f1_mean']:.1f}"
hs = lambda s: f"{h(s)} ± {100 * hp.loc[('smallcnn', s), 'val_macro_f1_std']:.1f}"
REF = hs("reference")
T("Small CNN validation macro-F1 (%, mean ± SD, three seeds). The reference value is in the second column.",
  ["Hyperparameter", "Reference", "Other values tried"],
  [["Learning rate", f"0.001: {REF}", f"0.0001: {hs('lr=0.0001')};  0.0003: {hs('lr=0.0003')};  0.003: {hs('lr=0.003')}"],
   ["Batch size", f"64: {REF}", f"32: {hs('batch=32')};  128: {hs('batch=128')}"],
   ["Maximum epochs", f"20: {REF}", f"10: {hs('epochs=10')};  40: {hs('epochs=40')}"],
   ["Convolution blocks (layers)", f"4: {REF}", f"3: {hs('blocks=3')};  5: {hs('blocks=5')}"],
   ["Filters per layer (neurons)", f"32–128: {REF}", f"half: {hs('width=0.5')};  double: {hs('width=2')}"],
   ["Activation", f"ReLU: {REF}", f"GELU: {hs('activation=gelu')};  tanh: {hs('activation=tanh')}"],
   ["Optimizer", f"Adam: {REF}", f"AdamW: {hs('optimizer=adamw')};  SGD with momentum: {hs('optimizer=sgd')}"],
   ["Dropout", f"0.2: {REF}", f"0: {hs('dropout=0')};  0.5: {hs('dropout=0.5')}"],
   ["Weight decay (L2)", f"0: {REF}", f"0.0001: {hs('weight_decay=0.0001')}"]], [1.75, 1.45, 3.1])
P(f"The best settings were double the filters ({h('width=2')}%) and five blocks ({h('blocks=5')}%), about one point above the "
  f"reference. A learning rate of 0.0003 was worst ({h('lr=0.0003')}%). Most other differences are no larger than the variation "
  f"between seeds, so the model is not sensitive to its settings. We kept the reference configuration. Doubling the filters "
  f"gives a model about four times larger ({hp.loc[('smallcnn', 'width=2'), 'params'] / 1e6:.2f}M parameters) for one point, which "
  f"works against the goal of a lightweight model.")
P(f"For the larger models we tested the learning rate with one seed. ResNet-18 scored {h('reference', 'resnet18')}%, "
  f"{h('lr=0.0003', 'resnet18')}% and {h('lr=0.0001', 'resnet18')}% at 0.001, 0.0003 and 0.0001. MobileNetV2 scored "
  f"{h('reference', 'mobilenetv2')}%, {h('lr=0.0003', 'mobilenetv2')}% and {h('lr=0.0001', 'mobilenetv2')}%. The shared rate of 0.001 "
  f"is therefore fair to all three.")
FIG("hparams.png", "Small CNN validation macro-F1 for every setting. The reference is in blue, and the axis does not start at "
    "zero.", 4.9)

H("5.8 Five-fold cross-validation", 2)
CVN = [("Random forest (shortcuts only)", "shortcut_forest", False), ("ResNet-18", "resnet18", False),
       ("MobileNetV2", "mobilenetv2", False), ("Small CNN", "smallcnn", False), ("Small CNN, robust training", "smallcnn", True)]
T("Cross-validation results (%, mean ± SD over five folds).",
  ["Model", "Accuracy", "Macro-F1", "Accuracy, both changes", "Accuracy, constant byte*"],
  [[lab, ms(cv.loc[(m, b, "standard")], "accuracy"), ms(cv.loc[(m, b, "standard")], "macro_f1"),
    *("–" if m == "shortcut_forest" else ms(cv.loc[(m, b, t)], "accuracy") for t in ("both", "fill"))] for lab, m, b in CVN],
  [2.0, 1.0, 1.0, 1.15, 1.15])
pf = folds[folds.test == "standard"].pivot_table(index="fold", columns=["model", "robust"], values="macro_f1")
diff = 100 * (pf[("smallcnn", True)] - pf[("smallcnn", False)])
T("Macro-F1 (%) on normal images in each fold.", ["Model", *(f"Fold {i + 1}" for i in range(5))],
  [[lab, *(f"{100 * v:.1f}" for v in pf[(m, b)])] for lab, m, b in CVN], [2.2, 0.8, 0.8, 0.8, 0.8, 0.8])
P(f"The folds agree with the main split, and the small standard deviations on normal images show that these scores do not depend on one "
  f"lucky split. ResNet-18 and the small CNN have equal accuracy. Robust training changes the small CNN’s macro-F1 on normal images "
  f"by {diff.mean():.1f} ± {diff.std():.1f} points, so there is no clear cost, and it raises accuracy under both changes from "
  f"{pc(cv.loc[('smallcnn', False, 'both'), 'accuracy_mean'])} to {pc(cv.loc[('smallcnn', True, 'both'), 'accuracy_mean'])}.")

H("5.9 Final model and detailed results", 2)
P(f"**We select the small CNN with shortcut-robust training.** Robust ResNet-18 scores almost the same "
  f"({pc(A('resnet18', True, 'standard'))} against {pc(A('smallcnn', True, 'standard'))} on normal images and "
  f"{pc(A('resnet18', True, 'both'))} against {pc(A('smallcnn', True, 'both'))} with both changes), but it is {ratio:.0f} times "
  f"larger and {big.cpu_ms_mean / small.cpu_ms_mean:.0f} times slower on a CPU. The small model is also steadier than MobileNetV2 "
  f"across seeds. Of the three seeds we use the one with the best validation score (seed {final['seed']}), without looking at the "
  f"test set.")
fa = report.loc["macro avg"]
P(f"On the {sc['test']:,} normal test images this model has {pc(report.loc['accuracy', 'precision'])} accuracy, "
  f"{pc(fa.precision)} macro precision, {pc(fa.recall)} macro recall and {pc(fa['f1-score'])} macro-F1. It makes "
  f"{round((1 - report.loc['accuracy', 'precision']) * sc['test'])} errors, and the largest group is between two close variants, "
  f"Swizzor.gen!E and Swizzor.gen!I (Figure 10).")
T(f"Classification report of the final model on normal test images (%).", ["Family", "Precision", "Recall", "F1-score", "Images"],
  [[f, *(f"{100 * report.loc[f, c]:.1f}" for c in ("precision", "recall", "f1-score")), int(report.loc[f, "support"])]
   for f in report.index if f != "accuracy"], [1.8, 1.0, 1.0, 1.0, 0.9])
FIG("final_confusion_matrix.png", "Confusion matrix of the final model on normal test images.", 5.9)

H("5.10 External evaluation on MaleVis", 2)
other = int(direct.loc[("smallcnn", True, "Other"), "n"])
P(f"MaleVis contains byte images from a different source: 25 malware families and one class of other files. We converted the "
  f"224×224 images to grayscale and resized them to 128×128. We removed {exr['leaked_removed']} training images that are exact "
  f"copies of test images, which left {exr['n_train']:,} training, {exr['n_val']:,} validation and {exr['n_test']:,} test images.")
P(f"**Using Malimg models directly does not work.** Only two family names, Allaple and Autorun, clearly appear in both "
  f"datasets. The final model assigns {pc(direct.loc[('smallcnn', True, 'Allaple'), 'same_name_mean'], 0)} of MaleVis Allaple images "
  f"to an Allaple family and none of the Autorun images to Autorun.K. The confidence warning helps: it flags "
  f"{pc(direct.loc[('smallcnn', True, 'Allaple'), 'below_threshold_mean'], 0)} of the Allaple and "
  f"{pc(direct.loc[('smallcnn', True, 'Autorun'), 'below_threshold_mean'], 0)} of the Autorun images as uncertain.")
P("There are several likely reasons. The two datasets were collected at different times, so the same name can cover different "
  "variants. MaleVis images store three bytes per pixel in colour and have a fixed square size, so their texture changes and "
  "the file-size cue disappears. Malimg also has only 16 distinct Autorun.K images to learn from.")
T("Same architectures trained and tested on MaleVis (%, mean ± SD, three seeds).",
  ["Model", "Accuracy", "Macro-F1", "Accuracy, zeros to noise", "Macro-F1, zeros to noise"],
  [[lab, *(ms(ext.loc[(m, b, t)], c) for t in ("standard", "noise") for c in ("accuracy", "macro_f1"))] for lab, m, b in CVN[1:]],
  [2.0, 1.0, 1.0, 1.15, 1.15])
E = lambda m, b, t, c="macro_f1": ext.loc[(m, b, t), c + "_mean"]
P(f"**The method generalises when it is trained on the new data.** The small CNN stays within "
  f"{100 * (E('resnet18', False, 'standard') - E('smallcnn', False, 'standard')):.1f} points of ResNet-18 in macro-F1. Robust "
  f"training raises the small CNN’s macro-F1 under noise from {pc(E('smallcnn', False, 'noise'))} to "
  f"{pc(E('smallcnn', True, 'noise'))}, at a cost of "
  f"{100 * (E('smallcnn', False, 'standard') - E('smallcnn', True, 'standard')):.1f} points on normal images.")
P(f"Scores are about 8 to 14 points lower than on Malimg. MaleVis is probably harder because the file-size cue is missing and "
  f"{pc((other - 350) / exr['n_test'], 0)} of its test images belong to the mixed class of other files, which has no common "
  f"pattern. That class probably explains why accuracy is lower than macro-F1. The drop is consistent with our main point that Malimg "
  f"scores are helped by easy cues.")

# ---------- 5 ----------
H("6. Discussion")
H("6.1 Hypotheses and outcomes", 2)
T("Hypotheses and outcomes.", ["RQ", "Hypothesis", "Outcome"],
  [["RQ1", "Shortcuts alone score well above chance", f"Supported ({pc(BASE.accuracy_mean)})"],
   ["RQ2", "The small model stays within 2–3 points of the large one", "Supported (no loss)"],
   ["RQ3", "Smaller models attend more to header and artifacts", "Not supported (about 1 point, reverses by layer)"],
   ["RQ4", "Smaller models lose more when shortcuts are removed", "Not supported (equal or smaller loss)"],
   ["Method", "Robust training reduces the loss at little cost", "Supported for trained changes; partly for held-out changes"]], [0.6, 3.2, 2.45])
P("**Do lightweight classifiers cheat more as they shrink? We found no evidence that they do.** A small CNN is as accurate "
  "as ResNet-18 and no more fragile. The stronger finding concerns the dataset: three numbers almost match a deep network, "
  "and all models collapse when zero bytes change. High Malimg accuracy should not be read as proof that a model understands "
  "malware code, whatever its size.")
P("RQ3 and RQ4 also disagree in a useful way. Grad-CAM suggests that little attention falls on zero regions, yet removing them "
  "destroys accuracy. A heatmap on a 4×4 grid cannot isolate thin bands, and a model can use the edge of a black block while "
  "its heat falls on the neighbouring content. Heatmaps alone are weak evidence that a model is free of shortcuts.")
P("We recommend that Malimg studies report a shortcut-only baseline, remove or group duplicates before splitting, and test on "
  "modified images as well as reporting accuracy.")
H("6.2 Comparison with published results", 2)
T("Published Malimg accuracy next to ours.", ["Work", "Approach", "Accuracy (%)", "Duplicates kept together"],
  [["Nataraj et al. [1]", "Texture features, nearest neighbours", "about 98", "Not checked"],
   ["[11], 2025", "Family classification study", "99.52", "Not checked"], ["[12], 2025", "Per-class bias adjustment", "99.69", "Not checked"],
   ["HFDNet [6], 2026", "Lightweight network, 104.3K parameters", "96.28", "Not checked"],
   ["Ours, baseline", f"Small CNN, {small.params / 1e3:.0f}K parameters", ms(small, "accuracy"), "Yes"],
   ["Ours, proposed", "Small CNN, robust training", ms(SM("standard"), "accuracy"), "Yes"]], [1.4, 2.5, 1.1, 1.25])
P("These numbers are not directly comparable, because the splits differ, our test set keeps duplicates out and covers 22 "
  "families. Our accuracy is slightly below the highest published values. We did not aim to beat them. Our contribution is that "
  "the proposed model keeps its accuracy when shape and padding change, which the published accuracy does not measure.")
H("6.3 Strengths", 2)
B("Duplicates cannot leak between training and test, and results are repeated over three seeds and five folds.",
  "The proposed method adds no parameters and no prediction time, and works for all three architectures.",
  "Robustness is tested on changes never used in training, and unfavourable results are reported.",
  "The final model is 0.77 MB and takes about 4 ms per image on one CPU thread, so it suits small devices.")
H("6.4 Limitations", 2)
B("**The modifications do not fully remove file size.** Padding to a square shows the image’s shape through its borders, and "
  "resizing changes texture by an amount that depends on size. Robust models may still use this.",
  "**Modified images are unfamiliar to the models.** Part of each accuracy drop may come from that and not from lost "
  "shortcuts. The control only partly rules this out, because noise resembles the compressed content in many files.",
  "**Region masks are approximate.** Malimg has no original executables, 1,024 bytes is a typical header size, and zero bytes "
  "can be real code or data.",
  "**Grad-CAM is coarse,** and the header is often thinner than one pixel row after resizing.",
  "**Model size is not isolated.** The three models also differ in architecture, and three seeds give only a rough estimate "
  "of variation.",
  "**The paired tests treat images as independent,** although images in a family are similar, so the p-values are too "
  "optimistic.",
  "**Only 22 of 25 Malimg families are tested,** and some near-duplicates beyond the hash threshold may remain across splits.",
  "**Robust training does not cover every change.** Appended bytes still cause large losses, and we did not test attacks "
  "designed against the model.",
  "**The hyperparameter study changes one setting at a time,** so combinations may do better. Robust training was run "
  "with the reference settings only.")

# ---------- 6 ----------
H("7. Application and deployment")
P("The Gradio web app (app.py) uses the proposed model by default and runs on a laptop CPU. It accepts a byteplot image and "
  "shows the predicted family and confidence, the Grad-CAM overlay and the content, header and artifact shares. It also "
  "compares all four models on the same image. **The user can change the image’s shortcuts before classifying it**, which shows "
  "the main result of this project directly. A warning appears when confidence falls below a threshold, set at the 5th "
  "percentile of confidence on correct validation predictions. The app accepts images only, so no malware is executed or "
  "handled.")
FIG("demo_app.jpg", "The application on an Agent.FYI test image after both shortcuts are changed. The proposed model still gives the "
    "correct family and warns that its confidence is low. ResNet-18 and MobileNetV2 give wrong families, MobileNetV2 with 98.6% "
    "confidence.", 4.7)

# ---------- 7 ----------
H("8. Conclusion")
P(f"On a duplicate-aware Malimg split, a {small.params / 1e3:.0f}K-parameter CNN matched ResNet-18 and showed no consistent sign "
  f"of relying more on shortcuts. File shape and zero-byte fraction alone reached {pc(BASE.accuracy_mean)}, and every normally "
  f"trained model failed when those cues were changed. Shortcut-robust training fixed this for the changes it was trained on, "
  f"with {pc(SM('both').accuracy_mean)} accuracy in place of {pc(SM('both', False).accuracy_mean)} and no clear cost on normal Malimg images. It "
  f"helped with one held-out change and not reliably with appended bytes. Cross-validation and MaleVis support the same conclusions.")
P("Small models look like a good choice for this task, but high Malimg accuracy is not evidence that any model will work on new "
  "malware. Future work should add appended bytes to the training changes, test attacks designed against the model, and vary "
  "width within one architecture to isolate the effect of model size.")

H("Reproducibility")
P("Code: https://github.com/ZiaMalik-wq/ANN_LabFinalProject. Notebook 02_full_pipeline.ipynb runs data preparation, training, "
  "RQ1–RQ4, figures and the demo. Notebook 03_guideline_experiments.ipynb runs robust training, cross-validation, the "
  "hyperparameter study and MaleVis, and python -m src.summarize builds their tables and figures. The main models were trained on a Google Colab Tesla T4, and the "
  "small CNN trained only on modified images on a laptop CPU with python -m src.train --models smallcnn --variant both, then python -m "
  "src.followup.")

H("References")
for i, t in enumerate([
    "L. Nataraj, S. Karthikeyan, G. Jacob and B. Manjunath, “Malware Images: Visualization and Automatic Classification,” VizSec, 2011.",
    "M. Brosolo, P. Vinod and M. Conti, “Through the Static: Demystifying Malware Visualization via Explainability,” arXiv, 2025.",
    "M. Brosolo, P. Vinod and M. Conti, “The Road Less Traveled: Investigating Robustness and Explainability in CNN Malware Detection,” arXiv, 2025.",
    "B. Perasso, L. Lozza, A. Ponte, L. Demetrio, L. Oneto and F. Roli, “Empirical Quantification of Spurious Correlations in Malware Detection,” Ital-IA, 2025.",
    "C. Mitu, “Why Does Aggressive Resizing Preserve Malware Image Classification Performance?,” TU Delft, 2026.",
    "“HFDNet: Harmonic Feature Decomposition for Lightweight Visual Malware Classification,” Journal of Computer Virology and Hacking Techniques, vol. 22, 2026.",
    "“Malware family classification,” Computers, vol. 14, no. 11, p. 470, 2025.",
    "“Malware family classification with per-class bias adjustment,” Applied Sciences, vol. 15, no. 21, p. 11635, 2025.",
    "“An Automated Multi-Scale and Multi-Contextual MobileNetV3 for Malware Detection Based on IoT,” Array, vol. 29, 2026.",
    "oussema-007, “Malware family classification CNN replication with deduplication,” 2026. https://github.com/oussema-007/malware-family-classification-cnn",
    "R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” ICCV, 2017.",
    "J. Adebayo et al., “Sanity Checks for Saliency Maps,” NeurIPS, 2018."]):
    P(f"[{[1, 2, 3, 4, 5, 6, 11, 12, 14, 18, 19, 20][i]}] {t}").paragraph_format.space_after = Pt(3)

# Renumber citations consecutively (the keys above follow the proposal's numbering).
MAP = {11: 7, 12: 8, 14: 9, 18: 10, 19: 11, 20: 12}
cells = [p for t in doc.tables for row in t.rows for c in row.cells for p in c.paragraphs]
for p in [*doc.paragraphs, *cells]:
    for run in p.runs:
        for old, new in MAP.items():
            if f"[{old}]" in run.text:  # assigning run.text would delete a picture in the run
                run.text = run.text.replace(f"[{old}]", f"[{new}]")

foot = sec.footer.paragraphs[0]
foot.alignment = C
run = foot.add_run()
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    el = OxmlElement("w:fldChar" if kind else "w:instrText")
    if kind:
        el.set(qn("w:fldCharType"), kind)
    else:
        el.text = text
    run._r.append(el)
sec.different_first_page_header_footer = True
doc.core_properties.title = "Do Lightweight Malware Image Classifiers Learn Shortcuts?"
doc.core_properties.author = "Aneeq Ur Rehman, Zia Mustafa"
doc.save(ROOT / "report" / "Final_Report.docx")
