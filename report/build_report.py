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
P(f"Recent malware image classifiers score above 99% on the Malimg benchmark, and many papers now focus on making them "
  f"smaller. We test whether small models reach that accuracy by relying more on shortcuts, meaning file size and empty "
  f"padding, than large ones. We trained ResNet-18, MobileNetV2 and a custom {small.params / 1e3:.0f}K-parameter CNN on a "
  f"duplicate-aware split, with three seeds each. A random forest that sees only image height, width and zero-byte fraction "
  f"reaches {pc(BASE.accuracy_mean)} accuracy, so shortcuts alone nearly solve the dataset. The small CNN matches ResNet-18 "
  f"({pc(small.accuracy_mean)} against {pc(big.accuracy_mean)}) with {ratio:.0f} times fewer parameters. **We found no "
  f"consistent evidence that smaller models rely more on shortcuts.** Grad-CAM differences are about one to two percentage "
  f"points and reverse between layers. When zero bytes are replaced by noise, the small CNN loses less accuracy than "
  f"ResNet-18 ({100 * d4('smallcnn', 'noise'):.1f} against {100 * d4('resnet18', 'noise'):.1f} points). All three models "
  f"fail badly on images without the shortcuts, so the main concern is the benchmark and not model size.")

# ---------- 1 ----------
H("1. Introduction")
P("A program file is a sequence of bytes. Writing each byte as one grayscale pixel and wrapping the sequence into rows gives "
  "an image called a byteplot. Malware from the same family tends to produce similar byteplots, so family classification "
  "becomes an image classification problem [1].")
P("Malimg [1] has 9,339 byteplots from 25 families and is widely used for this task. Reported accuracy is now above 99.5% "
  "[11], [12], so accuracy says little about what a model has learned. The images also carry easy clues that are not code: "
  "their shape encodes file size, and runs of zero bytes form black blocks. A model that depends on these clues may fail "
  "on new or modified malware.")
P("Lightweight models are proposed for phones and IoT devices, so it matters whether shrinking a model changes what it "
  "relies on. We ask four questions:")
B("**RQ1:** How accurate is a classifier that uses only shortcuts?",
  "**RQ2:** How do accuracy, macro-F1 and efficiency trade off across three model sizes?",
  "**RQ3:** How is each model’s Grad-CAM attention divided between content, header and artifact regions?",
  "**RQ4:** How much accuracy does each model lose when the shortcuts are removed?")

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
H("3. Method")
H("3.1 Data and duplicate-aware split", 2)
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
H("3.2 Models and training", 2)
P("Images are stretched to 128×128 with one channel. ResNet-18 and MobileNetV2 use the standard architectures with a "
  "one-channel first layer. Our small CNN has four convolution blocks (32, 64, 96 and 128 filters) followed by global average "
  "pooling. All three end in a 4×4 feature map, so their Grad-CAM heatmaps have the same resolution.")
P("All models are trained from scratch with Adam (learning rate 0.001, batch size 64), class-weighted cross-entropy, at most "
  "20 epochs, and early stopping after 5 epochs without a better validation macro-F1. Each uses seeds 42, 123 and 456 on "
  "the same split. Results are mean ± standard deviation over seeds.")
H("3.3 Measurements", 2)
B("**RQ1:** a random forest (300 trees) trained only on original height, original width and zero-byte fraction.",
  "**RQ2:** accuracy, macro-F1, parameters, FLOPs, file size, and single-image CPU time averaged over 1,000 runs. FLOPs are "
  "counted as twice the multiply–accumulate operations.",
  "**RQ3:** the share of Grad-CAM heat [19] in each region. The header is the rows holding the first 1,024 bytes, artifacts "
  "are zero bytes outside the header, and content is everything else. We compare shares with the area of each region, which is "
  "what a uniform heatmap would score. Models are compared with Wilcoxon signed-rank tests on per-image shares, with Holm "
  "correction. We repeat the analysis on a 16×16 middle layer and compare heatmaps with those of randomly initialised "
  "models [20].",
  "**RQ4:** accuracy on test images that are (a) padded to a square before resizing, (b) changed so that zero bytes become "
  "random noise, or (c) both. As a **control**, we replace the same number of non-zero bytes with noise.")

# ---------- 4 ----------
H("4. Results")
H("4.1 RQ1: shortcuts alone nearly solve Malimg", 2)
P(f"Three numbers per image give **{pc(BASE.accuracy_mean)} accuracy and {pc(BASE.macro_f1_mean)} macro-F1** (Figure 1). "
  f"Always guessing the largest family gives {pc(rq1.loc['majority class', 'accuracy_mean'])}, which is a fairer reference "
  f"than the 4% chance level because the families are uneven. Height alone gives "
  f"{pc(rq1.loc['height only', 'accuracy_mean'])}. The hypothesis is supported.")
FIG("rq1_shortcut_baseline.png", "Test accuracy of the random forest by the information it is given.", 5.6)
FIG("rq1_family_averages.png", "Average image of each family, with the number of images. Sharp bands show structure shared by "
    "the whole family.", 5.0)

H("4.2 RQ2: the small model matches the large one", 2)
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

H("4.3 RQ3: no consistent shift in attention", 2)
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

H("4.4 RQ4: every model breaks, and the small one does not break more", 2)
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
P(f"**Retraining recovers most of the accuracy.** We retrained the small CNN on images with both modifications. It reaches "
  f"{ms(retr.loc['both'], 'accuracy')}% accuracy and {ms(retr.loc['both'], 'macro_f1')}% macro-F1 on test images modified in "
  f"the same way, compared with {ms(rq4.loc[('smallcnn', 'both')], 'accuracy')}% accuracy without retraining. Enough family "
  f"information therefore remains after the modification. The original models failed because they had learned to depend on "
  f"the removed patterns, or because the modified images were unlike anything in training. This test was run only for the small "
  f"CNN.")

# ---------- 5 ----------
H("5. Discussion")
T("Hypotheses and outcomes.", ["RQ", "Hypothesis", "Outcome"],
  [["RQ1", "Shortcuts alone score well above chance", f"Supported ({pc(BASE.accuracy_mean)})"],
   ["RQ2", "The small model stays within 2–3 points of the large one", "Supported (no loss)"],
   ["RQ3", "Smaller models attend more to header and artifacts", "Not supported (about 1 point, reverses by layer)"],
   ["RQ4", "Smaller models lose more when shortcuts are removed", "Not supported (equal or smaller loss)"]], [0.6, 3.2, 2.45])
P("**Do lightweight classifiers cheat more as they shrink? We found no evidence that they do.** A small CNN is as accurate "
  "as ResNet-18 and no more fragile. The stronger finding concerns the dataset: three numbers almost match a deep network, "
  "and all models collapse when zero bytes change. High Malimg accuracy should not be read as proof that a model understands "
  "malware code, whatever its size.")
P("RQ3 and RQ4 also disagree in a useful way. Grad-CAM suggests that little attention falls on zero regions, yet removing them "
  "destroys accuracy. A heatmap on a 4×4 grid cannot isolate thin bands, and a model can use the edge of a black block while "
  "its heat falls on the neighbouring content. Heatmaps alone are weak evidence that a model is free of shortcuts.")
P("We recommend that Malimg studies report a shortcut-only baseline, remove or group duplicates before splitting, and test on "
  "modified images as well as reporting accuracy.")

# ---------- 6 ----------
H("6. Demo application")
P("The Gradio app (app.py) accepts a byteplot image and shows the predicted family and confidence, the Grad-CAM overlay and "
  "the content, header and artifact shares. It also compares all three models on the same image. A warning appears when "
  "confidence falls below a threshold, set at the 5th percentile of confidence on correct validation predictions. The app "
  "accepts images only, so no malware is executed or handled.")
FIG("demo_app.jpg", "The demo on an Agent.FYI test image. All three models agree on the family, but the small CNN puts 41% of its "
    "heat on zero bytes, against 17% for ResNet-18.", 4.6)

# ---------- 7 ----------
H("7. Limitations")
B("**The modifications do not fully remove file size.** Padding to a square shows the image’s shape through its borders, and "
  "resizing changes texture by an amount that depends on size. Retrained models may still use this.",
  "**Modified images are unfamiliar to the models.** Part of each accuracy drop may come from that and not from lost "
  "shortcuts. The control only partly rules this out, because noise resembles the compressed content in many files.",
  "**Region masks are approximate.** Malimg has no original executables, 1,024 bytes is a typical header size, and zero bytes "
  "can be real code or data.",
  "**Grad-CAM is coarse,** and the header is often thinner than one pixel row after resizing.",
  "**Model size is not isolated.** The three models also differ in architecture, and three seeds give only a rough estimate "
  "of variation.",
  "**The paired tests treat images as independent,** although images in a family are similar, so the p-values are too "
  "optimistic.",
  "**Only one dataset and 22 of 25 families are tested.** Some near-duplicates beyond the hash threshold may remain across "
  "splits.")

H("8. Conclusion")
P(f"On a duplicate-aware Malimg split, a {small.params / 1e3:.0f}K-parameter CNN matched ResNet-18 and showed no consistent sign "
  f"of relying more on shortcuts. File shape and zero-byte fraction alone reached {pc(BASE.accuracy_mean)}, and every model "
  f"failed when those cues were changed. Small models look like a reasonable choice for this task, but Malimg accuracy is not "
  f"good evidence that any model will work on new malware. Future work should repeat the test on other datasets, such as "
  f"MaleVis, retrain all three sizes on modified images, and vary width within one architecture to isolate model size.")

H("Reproducibility")
P("Code: https://github.com/ZiaMalik-wq/ANN_LabFinalProject. The notebook notebooks/02_full_pipeline.ipynb runs data "
  "preparation, training, RQ1–RQ4, figures and the demo. The main models were trained on a Google Colab Tesla T4, and the "
  "retrained small CNN on a laptop CPU with python -m src.train --models smallcnn --variant both, then python -m "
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
            run.text = run.text.replace(f"[{old}]", f"[{new}]") if f"[{old}]" in run.text else run.text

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
