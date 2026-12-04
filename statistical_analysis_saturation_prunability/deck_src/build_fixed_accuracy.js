// Fixed-accuracy experiments: OLS questions per RF level (Q1-Q4) and mediation with two exposures (learning rate and
// kernel size) through dense saturation. Data: fixed_accuracy_analysis.py -> fixed_accuracy/fixed_accuracy_mediation_results.json
const { applyTheme } = require("/home/luisaam/.claude/skills/synced/a9ab16dd-62d1-4f36-af5e-e635e56ef8ca_1b2c1b0d-f612-4689-9f2a-b570a1695cf7/pptx/scripts/apply_theme.js");
const fs = require("fs");
const sizeOf = require("image-size");
const { f, fs_, pct, makeDeck, ROOT } = require(__dirname + "/lib.js");
const DIR = ROOT + "/fixed_accuracy";
const RES = JSON.parse(fs.readFileSync(DIR + "/fixed_accuracy_mediation_results.json"));
const TX = require(__dirname + "/fixed_accuracy_text.json"); // verdicts, written against the numbers
const IMG = DIR + "/images/";
const OUT = DIR + "/fixed_accuracy_saturation_lr_kernel_mediation.pptx";

const THEME = {
  name: "Fixed Accuracy", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1E2430", lt1: "FFFFFF", dk2: "17324D", lt2: "EEF3F6", accent1: "3E5C9A", accent2: "B5487A",
    accent3: "5B6C8F", accent4: "B8C7D3", accent5: "1B7F79", accent6: "D9693A", hlink: "3E5C9A", folHlink: "5B6C8F" },
};
const HX = THEME.colors;
const { pres, C, T, card, hdr, cell, TABLE, caption } = makeDeck("Fixed-accuracy experiments: learning rate, kernel size and dense saturation", THEME);
const NETS = ["resnet50", "resnet18", "vgg19", "diracnet50"];
const LAB = { resnet50: "ResNet-50", resnet18: "ResNet-18", vgg19: "VGG-19", diracnet50: "DiracNet-50", pooled: "All models (pooled)" };
const COL = { resnet50: C.accent1, resnet18: C.accent6, vgg19: C.accent2, diracnet50: C.accent5, pooled: C.text2 };
const COLHX = { resnet50: HX.accent1, resnet18: HX.accent6, vgg19: HX.accent2, diracnet50: HX.accent5 };
const HEAD = { resnet50: "0.9", resnet18: "0.9", vgg19: "0.9", diracnet50: "0.99" };
const PRS = { resnet50: ["0.7", "0.8", "0.9"], resnet18: ["0.7", "0.8", "0.9"], vgg19: ["0.7", "0.8", "0.9"],
  diracnet50: ["0.7", "0.8", "0.9", "0.95", "0.97", "0.99"] };
const V = RES.variants;
const OLS = (variant) => V[variant].ols;
const MED = (variant, n, pr) => V[variant].mediation[n][pr];
const stars = (p) => (p < 0.001 ? "***" : p < 0.01 ? "**" : p < 0.05 ? "*" : "");
const ncell = (n) => cell(LAB[n], { align: "left", bold: true, color: COL[n] });
const ci = (x, d = 2) => `${fs_(x.est, d)} [${f(x.lo, d)}, ${f(x.hi, d)}]`;
const sig = (x) => x.lo > 0 || x.hi < 0;
const chartBase = (title, name, x, y, w, h, extra) => Object.assign({
  objectName: name, x, y, w, h, showTitle: true, title, titleFontSize: 14, titleColor: HX.dk2, titleFontFace: "+mj-lt",
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HX.dk1,
  catAxisLabelColor: HX.dk1, valAxisLabelColor: HX.accent3, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "DDE4EA", size: 0.75 }, catGridLine: { style: "none" },
}, extra || {});
const placeImg = (sl, p, x, y, W, maxH, name, alt) => {
  const dm = sizeOf(fs.readFileSync(p)); let w = W, h = W * dm.height / dm.width;
  if (h > maxH) { h = maxH; w = h * dm.width / dm.height; }
  sl.addImage({ path: p, x: x + (W - w) / 2, y, w, h, objectName: name, altText: alt });
  return h;
};
const fmtSlope = (v) => (Math.abs(v) >= 0.1 ? f(v, 2) : f(v, 3));
const olsRow = (variant, q, model, rf, pr) => OLS(variant).find((r) => r.question === q && r.model === model && r.rf_level === rf &&
  (pr === undefined ? r.pruning_rate === null : Math.abs(r.pruning_rate - Number(pr)) < 1e-9));

// table: rows = models (+ pooled), columns RF 1..4, cell = slope + stars / R²
function olsTable(sl, variant, q, prOf, name, y, opts = {}) {
  const rows = [[hdr(opts.head || "Model"), hdr("RF 1 (k = 2)"), hdr("RF 2 (k = 3)"), hdr("RF 3 (k = 4)"), hdr("RF 4 (k = 5)")]];
  (opts.models || [...NETS, "pooled"]).forEach((n) => {
    const pr = prOf ? prOf(n) : undefined;
    const lab = prOf && n !== "pooled" ? `${LAB[n]} · ${pr}` : LAB[n];
    rows.push([cell(lab, { align: "left", bold: true, color: COL[n] })].concat([1, 2, 3, 4].map((rf) => {
      const r = olsRow(variant, q, n, rf, pr);
      if (!r) return cell("–");
      const s2 = opts.second ? olsRow(variant, opts.second, n, rf, pr) : null;
      const line2 = s2 ? `with lr: ${fmtSlope(s2.slope)}${stars(s2.p)}` : `R² ${r.R2.toFixed(2)}${opts.beta && r.beta_std != null ? ` · β ${f(r.beta_std)}` : ""}`;
      return cell([{ text: fmtSlope(r.slope) + " " + stars(r.p), options: { breakLine: true, bold: r.p < 0.05 } },
        { text: line2, options: { fontSize: 10, color: s2 && s2.p < 0.05 ? C.text1 : C.accent3, bold: !!(s2 && s2.p < 0.05) } }]);
    })));
  });
  sl.addTable(rows, Object.assign({ objectName: name, x: 0.6, y, w: 12.1, colW: [2.5, 2.4, 2.4, 2.4, 2.4], rowH: opts.rowH || 0.5,
    fontSize: 12 }, TABLE));
}

// =============================== MAIN ===============================
pres.addSection({ title: "Questions" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Questions" });
s.addText(TX.title, { placeholder: "title" });
s.addText("Fixed-accuracy experiments · CIFAR-10 · lr 0.005–0.2, each run trained until it reaches the lr = 0.003 dense accuracy of its model and RF level · ResNet-50, ResNet-18, VGG-19, DiracNet-50 · RF levels 1–4",
  { placeholder: "body" });
s.addNotes("Data: fixe_accuracy_sat_acc_pruned_all_models.csv. Analysis: fixed_accuracy_analysis.py (OLS tables in fixed_accuracy_ols_questions_*.csv, mediation in fixed_accuracy_mediation_results.json).");

// setup
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText("Dense accuracy is held fixed; only the learning rate moves", { placeholder: "title" });
[["Design", TX.setup_design], ["Runs", TX.setup_runs], ["Variables", TX.setup_vars], ["Tests", TX.setup_tests]].forEach(([h, b], i) => {
  const x = 0.6 + i * 3.08;
  card(s, `setup card ${i + 1}`, x, 1.5, 2.83, 4.4);
  s.addShape(pres.shapes.OVAL, { objectName: `setup number ${i + 1}`, x: x + 0.3, y: 1.75, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 } });
  T(s, String(i + 1), { objectName: `setup number text ${i + 1}`, x: x + 0.3, y: 1.75, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
  T(s, h, { objectName: `setup heading ${i + 1}`, x: x + 0.3, y: 2.45, w: 2.3, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
  T(s, b, { objectName: `setup body ${i + 1}`, x: x + 0.3, y: 2.95, w: 2.3, h: 2.9, fontSize: 13 });
});
T(s, TX.setup_foot, { objectName: "setup footnote", x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 11, color: C.accent3, italic: true });

// answers at a glance
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText("Four questions, four answers", { placeholder: "title" });
TX.answers.forEach(([q, verdict, body], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.7;
  card(s, `answer card ${i + 1}`, x, y, 5.95, 2.5);
  T(s, q, { objectName: `answer question ${i + 1}`, x: x + 0.3, y: y + 0.2, w: 5.4, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  T(s, verdict, { objectName: `answer verdict ${i + 1}`, x: x + 0.3, y: y + 0.65, w: 5.4, h: 0.5, fontSize: 22, bold: true,
    color: i === 1 ? C.accent6 : C.accent5, fontFace: THEME.headFontFace });
  T(s, body, { objectName: `answer body ${i + 1}`, x: x + 0.3, y: y + 1.2, w: 5.4, h: 1.2, fontSize: 13 });
});

// Q1
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText(TX.q1_title, { placeholder: "title" });
let h = placeImg(s, IMG + "q1_saturation_vs_lr.png", 0.6, 1.25, 12.1, 2.65, "q1 plot", "Dense saturation against learning rate (log scale) per RF level, one colour per model, with OLS lines");
olsTable(s, "reached", "Q1", null, "q1 table", 1.35 + h, { rowH: 0.41 });
caption(s, "Slope = change in dense saturation per 10× learning rate (OLS on log10 lr, HC3 errors; * p < .05, ** < .01, *** < .001). Pooled: common slope with model fixed effects. One row per run.", 0.6, 6.95, 11.6, "q1 caption");
s.addNotes(TX.q1_notes);

// Q2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText(TX.q2_title, { placeholder: "title" });
h = placeImg(s, IMG + "q2_saturation_vs_dense_acc.png", 0.6, 1.25, 12.1, 2.65, "q2 plot", "Dense saturation against dense accuracy per RF level, one colour per model, with OLS lines");
olsTable(s, "reached", "Q2", null, "q2 table", 1.35 + h, { rowH: 0.41, second: "Q2_ctrl_lr" });
caption(s, "Top: change in dense saturation per accuracy point, alone. Below: the same slope with log10(lr) in the model. HC3 errors.", 0.6, 6.95, 11.6, "q2 caption");
s.addNotes(TX.q2_notes);

// lr effect: dense accuracy vs saturation
const LRC = JSON.parse(fs.readFileSync(DIR + "/fixed_accuracy_lr_effect_accuracy_vs_saturation.json")).model_mean;
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText(TX.lrcmp_title, { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "dense accuracy", labels: NETS.map((n) => LAB[n]), values: NETS.map((n) => LRC[n].acc_R2) },
  { name: "dense saturation", labels: NETS.map((n) => LAB[n]), values: NETS.map((n) => LRC[n].sat_R2) },
], chartBase("R² of each variable ~ log10(lr), mean over RF levels", "lr effect chart", 0.6, 1.35, 5.2, 3.9, {
  barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [HX.accent4, HX.accent6], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: HX.dk1,
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0" }));
const span2 = (t) => { const h = hdr(t); h.options.colspan = 2; return h; };
const lrows = [[hdr("Model"), span2("Standardized slope"), span2("Change over lr range"), span2("vs RF 1 → 4 gap")],
  [hdr(""), hdr("acc."), hdr("sat."), hdr("acc."), hdr("sat."), hdr("acc."), hdr("sat.")]];
NETS.forEach((n) => { const r = LRC[n];
  lrows.push([ncell(n), cell(fs_(r.acc_beta)), cell(fs_(r.sat_beta), { bold: true }),
    cell(fs_(r.acc_pct_mean, 1) + "%"), cell(fs_(r.sat_pct_mean, 0) + "%", { bold: true }),
    cell(pct(r.acc_vs_rf_gap)), cell(pct(r.sat_vs_rf_gap), { bold: true })]); });
s.addTable(lrows, Object.assign({ objectName: "lr effect table", x: 6.05, y: 1.45, w: 6.65,
  colW: [1.43, 0.87, 0.87, 0.87, 0.87, 0.87, 0.87], rowH: 0.45, fontSize: 11 }, TABLE));
caption(s, "Mean over RF levels of per-cell OLS on log10(lr). Change: fitted lr 0.005 → 0.2, % of the cell mean. Gap: model's mean RF 1 vs RF 4 difference.", 6.05, 4.55, 6.65, "lr effect caption");
T(s, TX.lrcmp_text, { objectName: "lr effect takeaway", x: 0.6, y: 5.45, w: 12.1, h: 1.4, fontSize: 14 });
s.addNotes(TX.lrcmp_notes);

// Q3
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText(TX.q3_title, { placeholder: "title" });
h = placeImg(s, IMG + "q3_delta_vs_saturation_pr_0.9_reached.png", 0.6, 1.25, 12.1, 2.65, "q3 plot", "Scaled delta against dense saturation per RF level at pruning rate 0.9, one colour per model");
olsTable(s, "reached", "Q3", (n) => (n === "pooled" ? "0.9" : HEAD[n]), "q3 table", 1.35 + h, { rowH: 0.41, beta: true });
caption(s, "Plot: pruning rate 0.9 for all four. Table: ResNet-50 / ResNet-18 / VGG-19 at 0.9, DiracNet-50 at 0.99, pooled at 0.9. β = standardized slope. Other rates: appendix.", 0.6, 6.95, 11.6, "q3 caption");
s.addNotes(TX.q3_notes);

// Q4
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Questions" });
s.addText(TX.q4_title, { placeholder: "title" });
h = placeImg(s, IMG + "q4_delta_vs_lr_pr_0.9_reached.png", 0.6, 1.25, 12.1, 2.65, "q4 plot", "Scaled delta against learning rate per RF level at pruning rate 0.9, one colour per model");
olsTable(s, "reached", "Q4", (n) => (n === "pooled" ? "0.9" : HEAD[n]), "q4 table", 1.35 + h, { rowH: 0.41, beta: true });
caption(s, "Slope = change in scaled Δ per 10× learning rate. Same rates as Q3; other rates: appendix.", 0.6, 6.95, 11.6, "q4 caption");
s.addNotes(TX.q4_notes);

// =============================== MEDIATION ===============================
pres.addSection({ title: "Mediation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText("Two exposures, one mediator", { placeholder: "title" });
const box = (x, y, w, label, sub, fill, name) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h: 0.95, rectRadius: 0.1, fill: { color: fill }, line: { color: fill } });
  T(s, [{ text: label, options: { bold: true, fontSize: 16, breakLine: true } }, { text: sub, options: { fontSize: 11 } }],
    { objectName: name + " text", x, y, w, h: 0.95, color: C.background1, align: "center", valign: "middle" });
};
const arrow = (x, y, w, hh, col, name, flipV) => s.addShape(pres.shapes.LINE, { objectName: name, x, y, w, h: hh, flipV: !!flipV,
  line: { color: col, width: 2.5, endArrowType: "triangle" } });
const lbl = (x, y, t, col, name) => T(s, t, { objectName: name, x, y, w: 1.3, h: 0.35, fontSize: 14, bold: true, color: col, align: "center", valign: "middle" });
box(0.6, 1.6, 2.4, "Learning rate", "L = log10(lr)", C.accent1, "lr box");
box(0.6, 4.4, 2.4, "Kernel size", "K = RF level + 1", C.accent2, "kernel box");
box(4.4, 3.0, 2.4, "Dense saturation", "S (mediator)", C.accent6, "saturation box");
box(8.4, 3.0, 2.4, "Scaled Δ", "(dense − pruned) / dense", C.text2, "delta box");
arrow(3.0, 2.3, 1.4, 0.9, HX.accent6, "lr to sat");
arrow(3.0, 3.75, 1.4, 0.9, HX.accent6, "kernel to sat", true);
arrow(6.8, 3.47, 1.6, 0, HX.accent6, "sat to delta");
arrow(3.0, 1.95, 5.9, 1.05, HX.accent3, "lr to delta");
arrow(3.0, 3.95, 5.9, 1.0, HX.accent3, "kernel to delta", true);
lbl(3.05, 2.55, "aL", C.accent6, "aL label"); lbl(3.05, 4.05, "aK", C.accent6, "aK label"); lbl(6.95, 3.05, "bS", C.accent6, "bS label");
lbl(5.3, 1.95, "cL", C.accent3, "cL label"); lbl(5.3, 4.65, "cK", C.accent3, "cK label");
T(s, TX.med_eq, { objectName: "mediation equations", x: 0.6, y: 5.6, w: 12.1, h: 1.4, fontSize: 13 });
s.addNotes(TX.med_notes);

// mediator model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText(TX.medmod_title, { placeholder: "title" });
const r0 = (n) => MED("reached", n, HEAD[n]);
s.addChart(pres.charts.BAR, [
  { name: "learning rate", labels: NETS.map((n) => LAB[n]), values: NETS.map((n) => r0(n).mediator_dominance.general.lr) },
  { name: "kernel size", labels: NETS.map((n) => LAB[n]), values: NETS.map((n) => r0(n).mediator_dominance.general.kernel) },
], chartBase("R² of dense saturation ~ lr + kernel size, split by general dominance", "mediator chart", 0.6, 1.4, 7.0, 4.9, {
  barDir: "col", barGrouping: "stacked", chartColors: [HX.accent1, HX.accent2], showValue: true, dataLabelPosition: "ctr",
  dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: "FFFFFF", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0" }));
const mrows = [[hdr("Model"), hdr("aL per 10× lr"), hdr("aK per kernel step")]];
NETS.forEach((n) => { const m = r0(n).mediator; mrows.push([ncell(n), cell(f(m.aL.est, 3)), cell(f(m.aK.est, 3))]); });
s.addTable(mrows, Object.assign({ objectName: "mediator table", x: 7.85, y: 1.5, w: 4.85, colW: [1.65, 1.6, 1.6], rowH: 0.45, fontSize: 12 }, TABLE));
caption(s, "Headline-rate fit; 95% bootstrap intervals are narrower than ±0.003.", 7.85, 3.85, 4.85, "mediator caption");
T(s, TX.medmod_text, { objectName: "mediator takeaway", x: 7.85, y: 4.4, w: 4.85, h: 2.4, fontSize: 13 });
s.addNotes("One row per run (saturation does not depend on the pruning rate). Coefficients with 95% bootstrap intervals from the headline-rate fit.");

// effects table at headline rate
function effectsTable(sl, variant, prOf, y, name) {
  const rows = [[hdr("Model · PR"), hdr("n"), hdr("lr: TE"), hdr("lr: NDE"), hdr("lr: NIE"), hdr("K: TE"), hdr("K: NDE"), hdr("K: NIE")]];
  NETS.forEach((n) => {
    const pr = prOf(n), r = MED(variant, n, pr), a = r.additive;
    const c2 = (x) => cell(ci(x), { fontSize: 10, bold: sig(x) });
    rows.push([cell(`${LAB[n]} · ${pr}`, { align: "left", bold: true, color: COL[n] }), cell(String(r.n)),
      c2(a.L.TE), c2(a.L.NDE), c2(a.L.NIE), c2(a.K.TE), c2(a.K.NDE), c2(a.K.NIE)]);
  });
  sl.addTable(rows, Object.assign({ objectName: name, x: 0.6, y, w: 12.1, colW: [1.9, 0.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], rowH: 0.5, fontSize: 11 }, TABLE));
}
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText(TX.eff_title, { placeholder: "title" });
effectsTable(s, "reached", (n) => HEAD[n], 1.4, "effects table");
caption(s, "Additive model. Effects on scaled Δ for lr 0.005 → 0.2 and for kernel size 2 → 5, other exposure at its mean; 95% bootstrap intervals (2000 reps, stratified by RF × lr). Bold: interval excludes 0.", 0.6, 4.05, 12.1, "effects caption");
T(s, TX.eff_text, { objectName: "effects takeaway", x: 0.6, y: 4.55, w: 12.1, h: 2.3, fontSize: 14 });
s.addNotes(TX.eff_notes);

// dominance across pruning rates
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText(TX.dom_title, { placeholder: "title" });
const domLabels = [], dl = { lr: [], kernel: [], saturation: [] };
NETS.forEach((n) => PRS[n].filter((pr) => n !== "diracnet50" || ["0.9", "0.95", "0.97", "0.99"].includes(pr)).forEach((pr) => {
  const d = MED("reached", n, pr).dominance;
  domLabels.push(`${LAB[n]} ${pr}`);
  ["lr", "kernel", "saturation"].forEach((k) => dl[k].push(d.pct[k] / 100));
}));
s.addChart(pres.charts.BAR, [["lr", "learning rate", HX.accent1], ["kernel", "kernel size", HX.accent2], ["saturation", "dense saturation", HX.accent6]]
  .map(([k, nm]) => ({ name: nm, labels: domLabels, values: dl[k] })),
  chartBase("Share of explained variance in scaled Δ (general dominance)", "dominance chart", 0.6, 1.35, 8.3, 5.5, {
    barDir: "bar", barGrouping: "percentStacked", chartColors: [HX.accent1, HX.accent2, HX.accent6], showValue: true, dataLabelPosition: "ctr",
    dataLabelFormatCode: "0%", dataLabelFontSize: 9, dataLabelColor: "FFFFFF", valAxisLabelFormatCode: "0%", catAxisOrientation: "maxMin", catAxisLabelFontSize: 10 }));
const r2rows = [[hdr("Model · PR"), hdr("R²")]];
NETS.forEach((n) => r2rows.push([cell(`${LAB[n]} · ${HEAD[n]}`, { align: "left", bold: true, color: COL[n] }), cell(r0(n).dominance.R2.toFixed(2))]));
s.addTable(r2rows, Object.assign({ objectName: "r2 table", x: 9.15, y: 1.45, w: 3.55, colW: [2.6, 0.95], rowH: 0.4, fontSize: 11 }, TABLE));
T(s, TX.dom_text, { objectName: "dominance takeaway", x: 9.15, y: 3.65, w: 3.55, h: 3.2, fontSize: 13 });
s.addNotes("DiracNet-50 at 0.7 and 0.8 is left out: its Δ is below 0.03 there. All rates for every model are in the appendix tables.");

// effects figures
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText("NDE, NIE and TE for both exposures, both outcome models", { placeholder: "title" });
NETS.forEach((n, i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.3 + Math.floor(i / 2) * 2.85;
  placeImg(s, IMG + `mediation_${n}_pr_${HEAD[n]}_reached.png`, x, y, 5.95, 2.75, `${n} effects plot`,
    `${LAB[n]} at pruning rate ${HEAD[n]}: NDE, NIE and TE for learning rate and kernel size, additive and interaction outcome models`);
});
caption(s, "Circles: additive outcome model. Squares: interaction model (adds L × S and K × S). Bars: 95% bootstrap intervals.", 0.6, 7.0, 11.6, "effects figures caption");

// collapse sensitivity
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Mediation" });
s.addText(TX.coll_title, { placeholder: "title" });
effectsTable(s, "reached_no_collapse", (n) => HEAD[n], 1.4, "no-collapse effects table");
caption(s, "Same as before, with runs pruned to chance (pruned accuracy ≤ 11%) removed.", 0.6, 4.05, 12.1, "collapse caption");
T(s, TX.coll_text, { objectName: "collapse takeaway", x: 0.6, y: 4.55, w: 12.1, h: 2.3, fontSize: 14 });

// conclusion
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Mediation" });
s.addText(TX.concl_title, { placeholder: "title" });
s.addText(TX.concl_bullets.map((b, i, a) => ({ text: b, options: { bullet: true, breakLine: i < a.length - 1 } })), { placeholder: "body" });

// =============================== APPENDIX ===============================
pres.addSection({ title: "Appendix" });
const allPrRows = (q) => NETS.flatMap((n) => PRS[n].map((pr) => [n, pr]));
function olsAllTable(q, title, unit, variant = "reached") {
  const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Appendix" });
  sl.addText(title, { placeholder: "title" });
  const rows = [[hdr("Model · PR"), hdr("RF 1"), hdr("RF 2"), hdr("RF 3"), hdr("RF 4")]];
  allPrRows(q).forEach(([n, pr]) => rows.push([cell(`${LAB[n]} · ${pr}`, { align: "left", bold: true, color: COL[n] })].concat([1, 2, 3, 4].map((rf) => {
    const r = olsRow(variant, q, n, rf, pr);
    return cell(`${fmtSlope(r.slope)} ${stars(r.p)}   R² ${r.R2.toFixed(2)}`, { bold: r.p < 0.05, fontSize: 10 });
  }))));
  sl.addTable(rows, Object.assign({ objectName: q + " all rates table", x: 0.6, y: 1.3, w: 12.1, colW: [2.5, 2.4, 2.4, 2.4, 2.4], rowH: 0.33, fontSize: 9 }, TABLE));
  caption(sl, unit, 0.6, 7.0, 11.6, q + " all caption");
}
olsAllTable("Q3", "A1 · Q3 at every pruning rate: scaled Δ ~ dense saturation", "Slope per unit of dense saturation, HC3 errors, runs that reached the target.");
olsAllTable("Q4", "A2 · Q4 at every pruning rate: scaled Δ ~ log10(lr)", "Slope per 10× learning rate, HC3 errors, runs that reached the target.");

function medAllTable(variant, title, kind) {
  const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Appendix" });
  sl.addText(title, { placeholder: "title" });
  const rows = [[hdr("Model · PR"), hdr("n"), hdr("lr: TE"), hdr("lr: NIE"), hdr("K: TE"), hdr("K: NIE"), hdr("dom. lr · K · S"), hdr("R²")]];
  NETS.forEach((n) => PRS[n].forEach((pr) => {
    const r = MED(variant, n, pr), a = r[kind], d = r.dominance.pct;
    const c2 = (x) => cell(ci(x), { fontSize: 9, bold: sig(x) });
    rows.push([cell(`${LAB[n]} · ${pr}`, { align: "left", bold: true, color: COL[n], fontSize: 10 }), cell(String(r.n), { fontSize: 10 }),
      c2(a.L.TE), c2(a.L.NIE), c2(a.K.TE), c2(a.K.NIE), cell(`${pct(d.lr)} · ${pct(d.kernel)} · ${pct(d.saturation)}`, { fontSize: 10 }),
      cell(r.dominance.R2.toFixed(2), { fontSize: 10 })]);
  }));
  sl.addTable(rows, Object.assign({ objectName: `${variant} ${kind} all table`, x: 0.6, y: 1.3, w: 12.1,
    colW: [2.0, 0.55, 1.85, 1.85, 1.85, 1.85, 1.5, 0.65], rowH: 0.33, fontSize: 9 }, TABLE));
  caption(sl, `${kind === "additive" ? "Additive" : "Interaction"} outcome model, 95% bootstrap intervals; bold: excludes 0.`, 0.6, 7.0, 11.6, `${variant} ${kind} caption`);
}
medAllTable("reached", "A3 · Mediation at every pruning rate (additive)", "additive");
medAllTable("reached", "A4 · Mediation at every pruning rate (interaction)", "interaction");
medAllTable("reached_no_collapse", "A5 · Without collapsed runs, every pruning rate (additive)", "additive");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
