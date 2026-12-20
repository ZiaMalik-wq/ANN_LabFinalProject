// Builds report/Presentation.pptx. Result numbers are read from results/.
// Run: node report/build_slides.js <folder with pptxgenjs, apply_theme.js and sample images>
const fs = require("fs"), path = require("path");
const W = path.resolve(process.argv[2]);
const req = (m) => require(require.resolve(m, { paths: [W] }));
const pptxgen = req("pptxgenjs");
const { applyTheme } = require(path.join(W, "apply_theme.js"));
const ROOT = path.resolve(__dirname, ".."), RES = path.join(ROOT, "results");
const csv = (f) => {
  const [h, ...rows] = fs.readFileSync(path.join(RES, f), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
  return rows.map((r) => Object.fromEntries(h.map((k, i) => [k, isNaN(r[i]) || r[i] === "" ? r[i] : +r[i]])));
};
const rq1 = csv("rq1_shortcut_baseline.csv"), rq2 = csv("rq2_performance_efficiency.csv"),
  rq3 = csv("rq3_region_attribution.csv"), rq4 = csv("rq4_shortcut_removal.csv"), noal = csv("rq4_without_allaple.csv");
const rob = csv("robust_summary.csv"), cv = csv("cv_summary.csv"), hp = csv("hparams_summary.csv"), ext = csv("external_retrained.csv"),
  direct = csv("external_direct.csv"), rep = csv("final_classification_report.csv");
const pick = (t, m, b, v) => t.find((r) => r.model === m && r.robust === (b ? "True" : "False") && r.test === v);
const pm = (r, k) => `${p1(r[k + "_mean"])} ± ${p1(r[k + "_std"])}`;
const p1 = (x) => (100 * x).toFixed(1), pc = (x) => p1(x) + "%";
const M = ["resnet18", "mobilenetv2", "smallcnn"], LABEL = ["ResNet-18", "MobileNetV2", "Small CNN"];
const get = (t, m, v) => t.find((r) => r.model === m && r.variant === v);

const THEME = {
  name: "Byteplot", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B1F24", lt1: "FFFFFF", dk2: "14342B", lt2: "EAF1EE", accent1: "1F7A5C", accent2: "D9481C",
    accent3: "4A5A6B", accent4: "9DB0BF", accent5: "C9A227", accent6: "7A8B84", hlink: "1F7A5C", folHlink: "4A5A6B" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Do Lightweight Malware Image Classifiers Learn Shortcuts?";
pres.author = "Aneeq Ur Rehman, Zia Mustafa";
const C = pres.SchemeColor;
const num = { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: C.accent3, align: "right" };
pres.defineSlideMaster({ title: "DARK", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.6, w: 7.2, h: 2.4, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.3, w: 7.2, h: 2.2, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, slideNumber: num, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 1.0, fontSize: 32, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } }] });

let section;
const sec = (t) => { section = t; pres.addSection({ title: t }); };
const slide = (title, notes, master = "CONTENT") => {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top", ...o });
const card = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: "Card" });
const stat = (s, x, y, w, big, small, color = C.accent1) => {
  card(s, x, y, w, 1.75);
  text(s, big, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.85, fontSize: 40, bold: true, color, fontFace: "Cambria", valign: "middle" });
  text(s, small, { x: x + 0.2, y: y + 1.0, w: w - 0.4, h: 0.65, fontSize: 14 });
};
const axis = () => ({ catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 13, legendFontSize: 14, catAxisLabelColor: C.text1,
  valAxisLabelColor: C.accent3, dataLabelColor: C.text1, legendColor: C.text1, valGridLine: { color: "DDE4E1", size: 0.75 },
  catGridLine: { style: "none" }, valAxisLineShow: false });
const table = (s, rows, o) => s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: String(c), options: {
  bold: i === 0 || j === 0, color: i === 0 ? C.background1 : C.text1, fill: { color: i === 0 ? C.text2 : i % 2 ? C.background1 : C.background2 },
  align: j === 0 ? "left" : "center", valign: "middle" } }))), { fontSize: 15, border: { type: "none" }, ...o });
const fitBox = (f, x, y, w, h) => { // keep the picture's proportions inside the box
  const b = fs.readFileSync(path.join(RES, "figures", f)), r = b.readUInt32BE(16) / b.readUInt32BE(20);
  const fw = Math.min(w, h * r), fh = fw / r;
  return { x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh };
};
const img = (f) => path.join(W, f);

// ---------------------------------------------------------------- opening
sec("Problem");
let s = slide("Do Lightweight Malware Image Classifiers Learn Shortcuts?",
  "Introduce the project in one sentence: we test whether small malware classifiers are accurate because they learn malware patterns or because they use easy clues such as file size and empty padding.", "DARK");
s.addText([{ text: "Aneeq Ur Rehman (FA23-BCS-031)", options: { breakLine: true } }, { text: "Zia Mustafa (FA23-BCS-174)", options: { breakLine: true } },
  { text: "ANN & Deep Learning (AIC-380), Ms. Gulbano Anwar", options: { breakLine: true } }, { text: "COMSATS University Islamabad, Lahore Campus" }], { placeholder: "body" });
[["Allaple.A", 0, 0], ["Fakerean", 1, 0], ["Agent.FYI", 0, 1], ["Lolyda.AA1", 1, 1]].forEach(([f, i, j]) =>
  s.addImage({ path: img(f + ".png"), x: 8.5 + i * 2.15, y: 1.6 + j * 2.15, w: 2.0, h: 2.0, altText: `Byteplot of a ${f} sample` }));

s = slide("99% accuracy does not tell us what a model learned",
  "A program is a sequence of bytes. Each byte becomes one grey pixel, so a file becomes a picture. Families look alike, so a CNN can classify them. But the picture also leaks file size through its shape, and padding through black areas.");
s.addImage({ path: img("Lolyda.AA1.png"), x: 0.6, y: 1.75, w: 4.2, h: 4.2, altText: "Byteplot of a Lolyda.AA1 sample with a large black block of zero bytes" });
text(s, "Lolyda.AA1 sample. Black areas are zero bytes.", { x: 0.6, y: 6.05, w: 4.2, h: 0.35, fontSize: 12, color: C.accent3 });
[["Files become images", "Each byte is one grey pixel. Malware from one family looks alike, so a CNN can classify it."],
 ["Papers report over 99.5%", "On Malimg, the usual benchmark, new models differ by about 0.1%."],
 ["The images leak easy clues", "Image shape reveals file size, and black blocks reveal padding. Neither is malware code."]].forEach(([h, b], i) => {
  card(s, 5.3, 1.75 + i * 1.5, 7.4, 1.3);
  text(s, h, { x: 5.55, y: 1.87 + i * 1.5, w: 6.9, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
  text(s, b, { x: 5.55, y: 2.3 + i * 1.5, w: 6.9, h: 0.65 });
});

s = slide("Earlier studies measure size or attention, not both",
  "Research gap. Lightweight papers report accuracy and speed only. Explainability papers use one model. We found no study that compares model sizes and measures shortcut use on Malimg.");
table(s, [["Study", "Analysis on Malimg", "Measured attention", "Shortcut-only baseline", "Compares model sizes"],
  ["Brosolo et al. 2025 (Road Less Traveled)", "Benchmark only", "Visual only", "No", "No"], ["Perasso et al. 2025", "No (raw bytes)", "Yes", "No", "No"],
  ["Mitu 2026", "No", "Partial", "Future work", "No"], ["HFDNet 2026", "Yes", "No", "No", "One small model"], ["Our project", "Yes", "Yes", "Yes", "Yes"]],
  { x: 0.6, y: 1.65, w: 12.1, colW: [4.1, 2.1, 2.0, 2.1, 1.8], rowH: 0.5 });
text(s, [{ text: "Our question: ", options: { bold: true, color: C.accent1 } }, { text: "do malware classifiers rely more on shortcuts as they get smaller?" }], { x: 0.6, y: 5.35, w: 12.1, h: 0.5, fontSize: 22 });

// ---------------------------------------------------------------- method
sec("Method");
const dd = JSON.parse(fs.readFileSync(path.join(RES, "dedup_report.json"), "utf8"));
s = slide("One in seven Malimg images is an exact copy",
  "Malimg: Nataraj et al. 2011, downloaded from Kaggle, 9,339 images, 25 families, very uneven. We found that all 800 Yuner.A images are identical. A random split would put copies in training and test. We group near-duplicates with a 256-bit perceptual hash and keep each group in one split. Three families have too few distinct images, so they are only used for training.");
stat(s, 0.6, 1.65, 3.8, dd.total_images.toLocaleString("en-US"), "images in 25 families");
stat(s, 4.75, 1.65, 3.8, dd.pixel_identical_extra_images.toLocaleString("en-US"), "pixel-identical extra copies", C.accent2);
stat(s, 8.9, 1.65, 3.8, "800 of 800", "Yuner.A images are the same image", C.accent2);
[["Group", "Near-identical images are grouped with a 256-bit perceptual hash"], ["Split", `Each group stays in one split: ${dd.split_counts.train.toLocaleString("en-US")} train, ${dd.split_counts.val.toLocaleString("en-US")} validation, ${dd.split_counts.test.toLocaleString("en-US")} test`],
 ["Prepare", "Resize to 128×128, scale pixels to −1…1, weight the loss for small families"], ["Score", "22 families tested; 3 have too few distinct images and stay in training"]].forEach(([h, b], i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.ShapeType.ellipse, { x, y: 3.95, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Step" });
  text(s, String(i + 1), { x, y: 3.95, w: 0.5, h: 0.5, align: "center", valign: "middle", color: C.background1, bold: true });
  text(s, h, { x: x + 0.65, y: 3.95, w: 2.1, h: 0.5, fontSize: 20, bold: true, color: C.text2, valign: "middle" });
  text(s, b, { x, y: 4.65, w: 2.75, h: 1.7 });
});

s = slide("We compare models from 11M to 0.19M parameters",
  "ResNet-18 uses skip connections so deep networks train well. MobileNetV2 uses depthwise separable convolutions and inverted residuals to cut compute. Our small CNN is a plain four-block network that we designed. All end in a 4x4 feature map, so their Grad-CAM heatmaps are comparable. Same optimiser, loss and early stopping; three seeds each.");
[["ResNet-18", "Large", "18 layers with skip connections, which let gradients pass directly through deep networks", C.accent3],
 ["MobileNetV2", "Medium", "Filters each channel separately, then mixes channels, which needs far less computation", C.accent6],
 ["Small CNN (ours)", "Small", "Four convolution blocks with 32, 64, 96 and 128 filters, then global average pooling", C.accent1]].forEach(([n, z, b, col], i) => {
  const x = 0.6 + i * 4.15, r = rq2[i];
  card(s, x, 1.65, 3.8, 3.7);
  text(s, z, { x: x + 0.25, y: 1.8, w: 3.3, h: 0.35, fontSize: 14, color: C.accent3 });
  text(s, n, { x: x + 0.25, y: 2.12, w: 3.3, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
  text(s, (r.params / 1e6).toFixed(2) + "M", { x: x + 0.25, y: 2.65, w: 3.3, h: 0.8, fontSize: 40, bold: true, fontFace: "Cambria", color: col, valign: "middle" });
  text(s, b, { x: x + 0.25, y: 3.65, w: 3.3, h: 1.5 });
});
text(s, "Same training for all: Adam, class-weighted cross-entropy, early stopping on validation macro-F1, 3 random seeds.", { x: 0.6, y: 5.75, w: 12.1, h: 0.5, fontSize: 18 });

// ---------------------------------------------------------------- results
sec("Results");
const rf = rq1.find((r) => r.features === "height + width + zero fraction");
s = slide(`Three numbers per image already reach ${pc(rf.accuracy_mean)}`,
  "RQ1. A random forest that never sees the image content, only height, width and the share of zero bytes. Compare with 35.8% for always guessing the largest family. Shortcuts alone nearly solve the dataset.");
const order = ["height + width + zero fraction", "height + width", "height only", "zero fraction only", "width only", "majority class"].reverse();
const nice = { "height + width + zero fraction": "Height, width and zero share", "height + width": "Height and width", "height only": "Height only", "zero fraction only": "Zero share only", "width only": "Width only", "majority class": "Always guess largest family" };
s.addChart(pres.charts.BAR, [{ name: "Test accuracy", labels: order.map((k) => nice[k]), values: order.map((k) => +p1(rq1.find((r) => r.features === k).accuracy_mean)) }],
  { x: 0.5, y: 1.5, w: 8.3, h: 5.2, barDir: "bar", barGapWidthPct: 45, chartColors: [THEME.colors.accent1], showValue: true, dataLabelFormatCode: '0.0"%"', dataLabelPosition: "outEnd",
    valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, ...axis(), valGridLine: { style: "none" }, altText: "Bar chart of random forest accuracy by the information used" });
card(s, 9.1, 1.9, 3.6, 4.1);
text(s, "The random forest never sees the picture", { x: 9.35, y: 2.1, w: 3.1, h: 0.8, fontSize: 20, bold: true, color: C.accent1 });
text(s, "Our neural networks reach 98.1% to 99.2%. Most of their accuracy could, in principle, come from file size and padding.", { x: 9.35, y: 3.1, w: 3.1, h: 2.6 });

s = slide("The small CNN matches ResNet-18 at 1/59 the size",
  "RQ2. Mean and standard deviation over three seeds on the same test set. The small model is slightly ahead but within about one standard deviation, so we say it matches, not that it is better. CPU time is per image on one thread.");
table(s, [["Model", "Accuracy (%)", "Macro-F1 (%)", "Parameters", "Size", "CPU time per image"],
  ...rq2.map((r, i) => [LABEL[i], `${p1(r.accuracy_mean)} ± ${p1(r.accuracy_std)}`, `${p1(r.macro_f1_mean)} ± ${p1(r.macro_f1_std)}`, (r.params / 1e6).toFixed(2) + "M", r.size_mb.toFixed(1) + " MB", r.cpu_ms_mean.toFixed(1) + " ms"])],
  { x: 0.6, y: 1.65, w: 12.1, colW: [2.6, 2.0, 2.0, 1.7, 1.6, 2.2], rowH: 0.6, fontSize: 17 });
stat(s, 0.6, 4.5, 3.8, `${Math.round(rq2[0].params / rq2[2].params)}×`, "fewer parameters than ResNet-18");
stat(s, 4.75, 4.5, 3.8, `${Math.round(rq2[0].cpu_ms_mean / rq2[2].cpu_ms_mean)}×`, "faster on a CPU than ResNet-18");
stat(s, 8.9, 4.5, 3.8, "No loss", "in accuracy or macro-F1");

s = slide("Attention does not shift toward shortcuts as models shrink",
  "RQ3. Grad-CAM shows which areas influenced the decision. At the last layer the small CNN puts about one point more heat on zero bytes than ResNet-18, but at the middle layer it is the other way round. All models stay close to the area of each region. So the hypothesis is not supported.");
s.addImage({ path: path.join(RES, "figures", "rq3_gradcam_examples.png"), x: 0.6, y: 1.5, w: 5.04, h: 5.2, altText: "Grad-CAM heatmaps of the three models for four families" });
const art = (l, m) => p1(rq3.find((r) => r.layer === l && r.model === m).artifact_mean) + "%";
text(s, "Share of attention on zero bytes", { x: 6.2, y: 1.6, w: 6.5, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
table(s, [["Model", "Last layer", "Middle layer"], ...M.map((m, i) => [LABEL[i], art("last", m), art("mid", m)]), ["If spread evenly", p1(rq3[0].area_artifact_mean) + "%", p1(rq3[0].area_artifact_mean) + "%"]],
  { x: 6.2, y: 2.15, w: 6.5, colW: [2.9, 1.8, 1.8], rowH: 0.5, fontSize: 16 });
text(s, [{ text: "The small CNN is highest at one layer and lowest at the other.", options: { breakLine: true, bullet: true } }, { text: "Differences are only one to two points.", options: { breakLine: true, bullet: true } },
  { text: "Heatmaps of untrained models look different, so the maps do reflect training.", options: { bullet: true } }], { x: 6.2, y: 4.95, w: 6.5, h: 1.6, paraSpaceAfter: 6 });

s = slide("All three models break when the shortcuts are changed",
  "RQ4. We edit test images only. Padding to a square changes the shape cue. Replacing zeros with noise changes the padding cue. The control replaces the same amount of real content and costs under half a point. Caution: most of the small CNN's advantage is from two Allaple families, 55% of the test set. Without them all three models are at 17 to 21% on the noise test.");
const VAR = ["aspect", "noise", "both", "control"], VL = ["Padded to square", "Zeros to noise", "Both", "Control: content to noise"];
s.addChart(pres.charts.BAR, M.map((m, i) => ({ name: LABEL[i], labels: VL, values: VAR.map((v) => +p1(get(rq4, m, v).accuracy_drop_mean)) })),
  { x: 0.5, y: 1.45, w: 8.6, h: 5.3, barDir: "col", barGapWidthPct: 60, chartColors: [C.accent3, C.accent4, C.accent1], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd",
    showLegend: true, legendPos: "t", valAxisMinVal: 0, valAxisMaxVal: 100, showValAxisTitle: true, valAxisTitle: "Accuracy lost (points)", valAxisTitleFontFace: "+mn-lt", valAxisTitleFontSize: 12, valAxisTitleColor: C.accent3,
    ...axis(), altText: "Accuracy lost by each model on four kinds of modified test images" });
card(s, 9.4, 1.65, 3.3, 2.3);
text(s, "Smaller is not more fragile", { x: 9.6, y: 1.8, w: 2.9, h: 0.75, fontSize: 18, bold: true, color: C.accent1 });
text(s, "ResNet-18 loses the most when padding becomes noise.", { x: 9.6, y: 2.65, w: 2.9, h: 1.1 });
card(s, 9.4, 4.2, 3.3, 2.3);
text(s, "But none is robust", { x: 9.6, y: 4.35, w: 2.9, h: 0.4, fontSize: 18, bold: true, color: C.accent2 });
text(s, `Without the two Allaple families, accuracy under noise is only ${Math.round(100 * Math.min(...M.map((m) => get(noal, m, "noise").accuracy_mean)))}–${Math.round(100 * Math.max(...M.map((m) => get(noal, m, "noise").accuracy_mean)))}%.`, { x: 9.6, y: 4.85, w: 2.9, h: 1.5 });

// ---------------------------------------------------------------- innovation
sec("Our improvement");
s = slide("Our improvement: disturb the shortcuts during training",
  "This is our proposed training method. Half the time the model sees the normal image, otherwise one of three modified copies, redrawn every epoch. Labels stay the same, so the only way to be right every time is to use cues that survive the changes. We test on modifications that were never used in training.");
[["Normal image", "50% of the time"], ["Padded to a square", "Changes the shape cue"], ["Zeros to noise", "Changes the padding cue"], ["Both changes", "Changes both cues"]].forEach(([h, b], i) => {
  card(s, 0.6, 1.65 + i * 1.2, 3.7, 1.0, C.background2);
  text(s, h, { x: 0.85, y: 1.74 + i * 1.2, w: 3.2, h: 0.4, fontSize: 18, bold: true, color: i ? C.accent2 : C.accent1 });
  text(s, b, { x: 0.85, y: 2.15 + i * 1.2, w: 3.2, h: 0.35, fontSize: 14 });
});
s.addShape(pres.ShapeType.rightArrow, { x: 4.55, y: 3.6, w: 0.8, h: 0.6, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "Arrow" });
card(s, 5.6, 2.9, 2.6, 2.0, C.text2);
text(s, "Same model, same label", { x: 5.8, y: 3.1, w: 2.2, h: 1.6, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle" });
text(s, "How we test it fairly", { x: 8.7, y: 1.65, w: 4.0, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
text(s, [{ text: "All 3 models, 3 seeds, against normal training", options: { bullet: true, breakLine: true } }, { text: "5-fold cross-validation with duplicates kept together", options: { bullet: true, breakLine: true } },
  { text: "3 modifications never seen in training: zeros to a constant byte, random bytes added, zero bytes added", options: { bullet: true, breakLine: true } }, { text: "A second dataset, MaleVis, from a different source", options: { bullet: true } }],
  { x: 8.7, y: 2.2, w: 4.0, h: 4.2, paraSpaceAfter: 10 });

const rows = [["both", "Both changed"], ["noise", "Zeros to noise"], ["aspect", "Padded to square"], ["standard", "Normal images"]].reverse();
const held = [["fill", "Zeros to one byte"], ["overlay", "Random bytes added"], ["zeropad", "Zero bytes added"]];
const compare = (s, list, o, alt) => s.addChart(pres.charts.BAR, [false, true].map((b) => ({ name: b ? "Robust training" : "Normal training", labels: list.map((r) => r[1]), values: list.map(([v]) => +p1(pick(rob, "smallcnn", b, v).accuracy_mean)) })),
  { barDir: "col", barGapWidthPct: 60, chartColors: [C.accent4, C.accent1], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "t",
    valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, ...axis(), valGridLine: { style: "none" }, altText: alt, ...o });
s = slide(`With both shortcuts changed: ${Math.round(100 * pick(rob, "smallcnn", false, "both").accuracy_mean)}% to ${Math.round(100 * pick(rob, "smallcnn", true, "both").accuracy_mean)}%`,
  "Main result of our improvement, small CNN, mean of three seeds. Normal accuracy moves only from 99.2 to 98.8, within the variation in cross-validation. The same happens for the other two models: ResNet-18 goes from 11.8 to 97.5 and MobileNetV2 from 35.8 to 93.8 when both shortcuts are changed.");
compare(s, rows, { x: 0.5, y: 1.45, w: 8.3, h: 5.3 }, "Small CNN accuracy with normal and robust training on normal and modified images");
text(s, "Same gain for all models", { x: 9.2, y: 1.7, w: 3.5, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
table(s, [["Both changed", "Normal", "Robust"], ...M.map((m, i) => [LABEL[i], pc(pick(rob, m, false, "both").accuracy_mean), pc(pick(rob, m, true, "both").accuracy_mean)])],
  { x: 9.2, y: 2.25, w: 3.5, colW: [1.5, 1.0, 1.0], rowH: 0.5, fontSize: 14 });
text(s, "The method adds no parameters and no prediction time.", { x: 9.2, y: 4.7, w: 3.5, h: 1.0 });

s = slide("It helps with one of three unseen changes",
  "Be honest here. These three changes were never used in training. Replacing zeros by one constant byte improves clearly. Appending bytes does not improve reliably; the differences are within the variation between seeds. Appending squeezes the original content when the image is resized, and we never trained for that. Adding it to training is future work.");
compare(s, held, { x: 0.5, y: 1.45, w: 7.6, h: 5.3 }, "Small CNN accuracy on three modifications never used in training");
card(s, 8.5, 1.65, 4.2, 2.3);
text(s, "Similar change: clear gain", { x: 8.75, y: 1.82, w: 3.7, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
text(s, "Padding bytes are replaced by one constant byte. All three models improve.", { x: 8.75, y: 2.4, w: 3.7, h: 1.3 });
card(s, 8.5, 4.2, 4.2, 2.3);
text(s, "Added bytes: no reliable gain", { x: 8.75, y: 4.37, w: 3.7, h: 0.4, fontSize: 20, bold: true, color: C.accent2 });
text(s, "Extra rows squeeze the original content after resizing. Training never covered that.", { x: 8.75, y: 4.95, w: 3.7, h: 1.3 });

sec("Validation");
s = slide("Five-fold cross-validation confirms the results",
  "Mandatory K-fold part. Five folds, duplicates kept together, every image of the 22 families tested once. Robust training changes the small CNN's macro-F1 on normal images by only about 0.2 points, less than the spread between folds.");
const CVM = [["Random forest, shortcuts only", "shortcut_forest", false], ["ResNet-18", "resnet18", false], ["MobileNetV2", "mobilenetv2", false], ["Small CNN", "smallcnn", false], ["Small CNN, robust (proposed)", "smallcnn", true]];
table(s, [["Model", "Accuracy (%)", "Macro-F1 (%)", "Accuracy, both changed (%)"], ...CVM.map(([l, m, b]) => [l, pm(pick(cv, m, b, "standard"), "accuracy"), pm(pick(cv, m, b, "standard"), "macro_f1"), m === "shortcut_forest" ? "–" : pm(pick(cv, m, b, "both"), "accuracy")])],
  { x: 0.6, y: 1.65, w: 12.1, colW: [4.3, 2.4, 2.4, 3.0], rowH: 0.58, fontSize: 17 });
text(s, "Mean ± standard deviation over 5 folds. Near-identical images always stay in the same fold.", { x: 0.6, y: 5.55, w: 12.1, h: 0.5, fontSize: 18 });

s = slide("The small CNN is not sensitive to its settings",
  "We changed one setting at a time, three seeds each, and used validation scores only. The best changes gain about one point, but doubling the filters makes the model four times larger, so we kept the reference settings.");
const HL = { "width=2": "Double filters", "blocks=5": "5 blocks", "lr=0.003": "Learning rate 0.003", "optimizer=sgd": "SGD optimizer", "dropout=0.5": "Dropout 0.5", "batch=32": "Batch size 32", reference: "Reference (ours)", "activation=gelu": "GELU activation", "epochs=40": "40 epochs", "batch=128": "Batch size 128", "activation=tanh": "Tanh activation", "lr=0.0003": "Learning rate 0.0003" };
const hr = hp.filter((r) => r.model === "smallcnn" && HL[r.setting]).sort((a, b) => a.val_macro_f1_mean - b.val_macro_f1_mean);
table(s, [["Setting changed", "Validation macro-F1 (%)"], ...hr.reverse().map((r) => [HL[r.setting], pm(r, "val_macro_f1")])], { x: 0.6, y: 1.5, w: 6.6, colW: [3.8, 2.8], rowH: 0.4, fontSize: 14 });
card(s, 7.7, 1.5, 5.0, 2.45);
text(s, "Reference settings", { x: 7.95, y: 1.65, w: 4.5, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
text(s, "Adam, learning rate 0.001, batch size 64, up to 20 epochs, 4 blocks, ReLU, dropout 0.2", { x: 7.95, y: 2.2, w: 4.5, h: 1.5 });
card(s, 7.7, 4.25, 5.0, 2.45);
text(s, "Why we kept them", { x: 7.95, y: 4.4, w: 4.5, h: 0.4, fontSize: 20, bold: true, color: C.accent1 });
text(s, "The best change adds about 1 point, but doubling the filters makes the model 4 times larger.", { x: 7.95, y: 4.95, w: 4.5, h: 1.5 });

s = slide("Training and validation curves",
  "Dotted line: the saved epoch. Training accuracy is below validation accuracy for a known reason: the 800 Yuner.A images and the Autorun.K images look almost the same, so one family is always wrong. Both are used only in training, so test scores are not affected.");
s.addImage({ path: path.join(RES, "figures", "learning_curves.png"), ...fitBox("learning_curves.png", 0.6, 1.5, 12.1, 5.2), altText: "Loss and accuracy curves for training and validation data of four models" });

const acc = rep.find((r) => r.family === "accuracy"), mac = rep.find((r) => r.family === "macro avg");
s = slide("Final model: small CNN with robust training",
  "Why this one: it matches robust ResNet-18 to within half a point with 59 times fewer parameters. We picked the seed by validation score, not by test score. The most common error is Swizzor.gen!E predicted as Swizzor.gen!I, two close variants.");
s.addImage({ path: path.join(RES, "figures", "final_confusion_matrix.png"), ...fitBox("final_confusion_matrix.png", 0.5, 1.45, 6.0, 5.3), altText: "Confusion matrix of the final model over 22 families" });
[["Accuracy", acc.precision], ["Macro precision", mac.precision], ["Macro recall", mac.recall], ["Macro-F1", mac["f1-score"]]].forEach(([l, v], i) => stat(s, 6.9 + (i % 2) * 3.0, 1.65 + Math.floor(i / 2) * 2.0, 2.8, pc(v), l));
text(s, [{ text: "Within half a point of robust ResNet-18 at 1/59 the size", options: { bullet: true, breakLine: true } }, { text: "Most common mistake: two Swizzor variants", options: { bullet: true } }], { x: 6.9, y: 5.75, w: 5.8, h: 0.9, paraSpaceAfter: 6 });

const al = direct.find((r) => r.model === "smallcnn" && r.robust === "True" && r.family === "Allaple");
s = slide("The small CNN also keeps up on a second dataset",
  "MaleVis comes from a different source, with 26 classes. Models trained on Malimg do not transfer directly: only about 20% of Allaple images are recognised, though the app's low-confidence warning flags 83% of them. Likely reasons: different variants under the same name, colour images, and fixed size. After retraining, the small CNN is within one point of ResNet-18 again and robust training keeps its score under noise.");
table(s, [["Trained on MaleVis", "Macro-F1 (%)", "Macro-F1, zeros to noise (%)"], ...CVM.slice(1).map(([l, m, b]) => [l, pm(pick(ext, m, b, "standard"), "macro_f1"), pm(pick(ext, m, b, "noise"), "macro_f1")])],
  { x: 0.6, y: 1.65, w: 7.6, colW: [3.4, 1.8, 2.4], rowH: 0.62, fontSize: 16 });
text(s, "26 classes, 5,126 test images. 462 training images that were copies of test images were removed.", { x: 0.6, y: 5.1, w: 7.6, h: 0.8 });
stat(s, 8.7, 1.65, 4.0, Math.round(100 * al.same_name_mean) + "%", "of MaleVis Allaple images recognised without retraining", C.accent2);
card(s, 8.7, 3.7, 4.0, 2.8);
text(s, "Likely reasons", { x: 8.95, y: 3.85, w: 3.5, h: 0.4, fontSize: 20, bold: true, color: C.text2 });
text(s, [{ text: "Same name, different variants", options: { bullet: true, breakLine: true } }, { text: "Colour images converted to gray", options: { bullet: true, breakLine: true } }, { text: "Fixed size, so no file-size cue", options: { bullet: true } }], { x: 8.95, y: 4.4, w: 3.5, h: 1.9, paraSpaceAfter: 6 });

// ---------------------------------------------------------------- application
sec("Application and conclusion");
s = slide("The demo shows the prediction and what it was based on",
  "Live demo: run python app.py, upload an Agent.FYI image and classify it: all models are right. Then choose Both under Change the shortcuts first and classify again: our model is still right, MobileNetV2 is 98.6% sure of a wrong family.");
s.addImage({ path: path.join(RES, "figures", "demo_app.jpg"), x: 0.6, y: 1.5, w: 3.87, h: 5.2, altText: "Screenshot of the demo app classifying an Agent.FYI image with both shortcuts changed" });
[["Upload an image", "Grayscale byteplots only, so no malware is ever run"], ["Change its shortcuts", "Our model keeps the right family; MobileNetV2 is 98.6% sure of a wrong one"],
 ["See the reason", "Heatmap plus the share of attention on content, header and zero bytes"], ["Get a warning", "Low-confidence predictions are flagged using a validation-set threshold"]].forEach(([h, b], i) => {
  s.addShape(pres.ShapeType.ellipse, { x: 6.2, y: 1.65 + i * 1.25, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Step" });
  text(s, String(i + 1), { x: 6.2, y: 1.65 + i * 1.25, w: 0.55, h: 0.55, align: "center", valign: "middle", color: C.background1, bold: true });
  text(s, h, { x: 7.0, y: 1.62 + i * 1.25, w: 5.7, h: 0.4, fontSize: 20, bold: true, color: C.text2 });
  text(s, b, { x: 7.0, y: 2.04 + i * 1.25, w: 5.7, h: 0.6 });
});

s = slide("What our results cannot show",
  "Be open about these. Resizing still leaves some trace of file size. Models also differ in architecture, not only size. Three families could not be tested.");
[["File size is not fully removed", "Padding and resizing still leave traces of the original size."], ["Modified images are unfamiliar", "Part of the accuracy loss may come from that, not from lost shortcuts."],
 ["Size is not the only difference", "The three models also have different architectures, so size alone is not isolated."], ["Added bytes still cause errors", "Robust training does not cover every change, and we tested no targeted attacks."]].forEach(([h, b], i) => {
  const x = 0.6 + (i % 2) * 6.2, y = 1.7 + Math.floor(i / 2) * 2.4;
  card(s, x, y, 5.9, 2.1);
  text(s, h, { x: x + 0.3, y: y + 0.25, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
  text(s, b, { x: x + 0.3, y: y + 0.85, w: 5.3, h: 1.0 });
});

s = slide("Small models are not the problem. Malimg's shortcuts are",
  "Answer the title question: we found no consistent evidence that small models rely more on shortcuts. Every normally trained model fails when they change, and robust training fixes the changes it covers. Then invite questions and offer the live demo.", "DARK");
s.addText([{ text: `File shape and zero bytes alone give ${pc(rf.accuracy_mean)}`, options: { bullet: true, breakLine: true } }, { text: "A 0.19M-parameter CNN matches ResNet-18", options: { bullet: true, breakLine: true } },
  { text: "No consistent sign that small models use shortcuts more", options: { bullet: true, breakLine: true } }, { text: "Next step: include added bytes in training", options: { bullet: true } }], { placeholder: "body" });
text(s, `${Math.round(100 * pick(rob, "smallcnn", false, "both").accuracy_mean)}% to ${Math.round(100 * pick(rob, "smallcnn", true, "both").accuracy_mean)}%`, { x: 8.3, y: 2.2, w: 4.4, h: 1.3, fontSize: 48, bold: true, fontFace: "Cambria", color: C.background1, align: "center" });
text(s, "accuracy with both shortcuts changed, after robust training", { x: 8.5, y: 3.6, w: 4.0, h: 0.8, fontSize: 18, color: C.background2, align: "center" });

(async () => {
  const out = path.join(ROOT, "report", "Presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
