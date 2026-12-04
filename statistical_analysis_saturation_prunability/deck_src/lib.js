// Shared layouts, helpers and number formatting for the LR-sweep mediation decks (RF levels 1-4)
const pptxgen = require("pptxgenjs");
const sizeOf = require("image-size");
const fs = require("fs");

const ROOT = "/home/luisaam/PycharmProjects/sparse_ensemble/statistical_analysis_saturation_prunability";
// SAT_MODE=dense: mediator = saturation of the DENSE model at the checkpoint epoch (training-time recording);
// default: saturation of the pruned, BN-recalibrated model.
const DENSE = process.env.SAT_MODE === "dense";
const DENSE_DIR = ROOT + "/dense_saturation_mediation";
const SUFFIX = DENSE ? "_dense_saturation" : "";
const RES = JSON.parse(fs.readFileSync(DENSE ? DENSE_DIR + "/mediation_lr_sweep_all_models_dense_saturation_results.json"
                                             : ROOT + "/mediation_lr_sweep_all_models_results.json"));
const IMG = __dirname + (DENSE ? "/img_dense/" : "/img/");
const SATDEF = DENSE
  ? { short: "dense saturation", model: "saturation of the dense model",
      long: "Mean depth-scaled train saturation of the dense (unpruned) model at the checkpoint epoch, from the training recording. The same for every pruning rate." }
  : { short: "saturation", model: "saturation of the pruned model",
      long: "Mean depth-scaled train saturation of the pruned model after one BN-recalibration pass." };

const NET = {
  resnet50: { label: "ResNet-50", kind: "residual · deep", prefix: "lr_sweep" },
  vgg19: { label: "VGG-19", kind: "no skips · plain", prefix: "lr_sweep" },
  diracnet50: { label: "DiracNet-50", kind: "no skips · deep", prefix: "dirac_resnet18_lr_sweep" },
  resnet18: { label: "ResNet-18", kind: "residual · shallow", prefix: "dirac_resnet18_lr_sweep" },
};
const OM = ["additive", "interaction", "interaction + x^2"];
const OM_LABEL = { "additive": "additive", "interaction": "interaction", "interaction + x^2": "interaction + x²" };

// number formatting with a real minus sign
const f = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const fs_ = (v, d = 2) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const pct = (v) => Math.round(v) + "%";
const pstr = (p) => (p < 0.001 ? "p < 0.001" : "p = " + p.toFixed(p < 0.01 ? 3 : 2));
const stars = (p) => (p < 0.001 ? " ***" : p < 0.01 ? " **" : p < 0.05 ? " *" : "");
const ci = (x, d = 2) => `${fs_(x.est, d)}  [${f(x.lo, d)}, ${f(x.hi, d)}]`;
const get = (net, pr, key = "all") => RES[net][pr][key];
const imgPath = (net, pr, kind) => `${IMG}${NET[net].prefix}_${net}_pr_${pr}${SUFFIX}_${kind}.png`;
const imgRatio = (p) => { const s = sizeOf(fs.readFileSync(p)); return s.height / s.width; };

function makeDeck(title, THEME) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = title;
  const C = pres.SchemeColor;
  const HEX = THEME.colors;
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 2.1, fontSize: 34, bold: true,
          color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 2.2, fontSize: 18,
          color: C.accent4, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 26, bold: true,
          color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
  });

  const T = (slide, text, opts) => slide.addText(text, Object.assign({ isTextBox: true, fontSize: 14, color: C.text1,
    valign: "top", margin: 0 }, opts));
  const card = (slide, name, x, y, w, h) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h,
    rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  const badge = (slide, x, y, label, fill, w = 1.55) => {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: label + " badge", x, y, w, h: 0.36, rectRadius: 0.18,
      fill: { color: fill }, line: { color: fill } });
    T(slide, label, { objectName: label + " badge text", x, y, w, h: 0.36, fontSize: 12, bold: true,
      color: C.background1, align: "center", valign: "middle" });
  };
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center",
    valign: "middle" } });
  const cell = (t, o) => ({ text: t, options: Object.assign({ align: "center", valign: "middle" }, o || {}) });
  const TABLE = { fontSize: 13, color: C.text1, border: { type: "solid", pt: 0.75, color: "C9D3DC" },
    fill: { color: C.background1 } };
  const caption = (slide, text, x, y, w, name = "caption") => T(slide, text, { objectName: name, x, y, w, h: 0.3,
    fontSize: 11, color: C.accent3, italic: true });

  const setupCards = (slide, items, footnote) => {
    items.forEach(([h, b], i) => {
      const x = 0.6 + i * 3.08;
      card(slide, `setup card ${i + 1}`, x, 1.6, 2.83, 4.0);
      slide.addShape(pres.shapes.OVAL, { objectName: `setup number ${i + 1}`, x: x + 0.3, y: 1.9, w: 0.6, h: 0.6,
        fill: { color: C.accent1 }, line: { color: C.accent1 } });
      T(slide, String(i + 1), { objectName: `setup number text ${i + 1}`, x: x + 0.3, y: 1.9, w: 0.6, h: 0.6,
        fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle" });
      T(slide, h, { objectName: `setup heading ${i + 1}`, x: x + 0.3, y: 2.75, w: 2.3, h: 0.45, fontSize: 20, bold: true,
        color: C.text2 });
      T(slide, b, { objectName: `setup body ${i + 1}`, x: x + 0.3, y: 3.3, w: 2.3, h: 2.2, fontSize: 14 });
    });
    T(slide, footnote, { objectName: "setup footnote", x: 0.6, y: 5.9, w: 12.1, h: 0.6, fontSize: 11, color: C.accent3,
      italic: true });
  };

  const statGrid = (slide, stats) => stats.forEach(([big, label, col, net], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 2.55;
    card(slide, `stat card ${i + 1}`, x, y, 5.95, 2.3);
    T(slide, big, { objectName: `stat value ${i + 1}`, x: x + 0.35, y: y + 0.35, w: 2.4, h: 1.2, fontSize: 48, bold: true,
      color: col, fontFace: THEME.headFontFace, valign: "middle" });
    T(slide, net, { objectName: `stat network ${i + 1}`, x: x + 2.9, y: y + 0.35, w: 2.8, h: 0.35, fontSize: 12, bold: true,
      color: col });
    T(slide, label, { objectName: `stat label ${i + 1}`, x: x + 2.9, y: y + 0.75, w: 2.8, h: 1.4, fontSize: 14 });
  });

  const compCards = (slide, comp, takeaway) => {
    comp.forEach(([net, kind, big, label, col], i) => {
      const x = 0.6 + i * 3.08;
      card(slide, `comparison card ${i + 1}`, x, 1.5, 2.83, 3.9);
      T(slide, net, { objectName: `comparison network ${i + 1}`, x: x + 0.3, y: 1.75, w: 2.3, h: 0.45, fontSize: 20,
        bold: true, color: col });
      T(slide, kind, { objectName: `comparison kind ${i + 1}`, x: x + 0.3, y: 2.25, w: 2.3, h: 0.35, fontSize: 12,
        color: C.accent3, italic: true });
      T(slide, big, { objectName: `comparison value ${i + 1}`, x: x + 0.3, y: 2.75, w: 2.3, h: 1.0, fontSize: 44, bold: true,
        color: col, fontFace: THEME.headFontFace, valign: "middle" });
      T(slide, label, { objectName: `comparison label ${i + 1}`, x: x + 0.3, y: 3.85, w: 2.3, h: 1.4, fontSize: 14 });
    });
    T(slide, takeaway, { objectName: "comparison takeaway", x: 0.6, y: 5.75, w: 12.1, h: 0.8, fontSize: 14 });
  };

  const lineOpts = (title, name, x, y, w, h, maxV, fmt, colors, extra) => Object.assign({
    objectName: name, x, y, w, h,
    showTitle: true, title, titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mj-lt",
    chartColors: colors, lineSize: 2.25, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    catAxisLabelColor: HEX.accent3, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 10, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "DDE4EA", size: 0.75 }, catGridLine: { style: "none" },
    valAxisMinVal: 0, valAxisMaxVal: maxV, valAxisLabelFormatCode: fmt,
  }, extra || {});
  const LR_AXIS = { catAxisLabelRotate: 270, catAxisTitle: "learning rate", showCatAxisTitle: true,
    catAxisTitleFontSize: 11, catAxisTitleColor: HEX.accent3, catAxisTitleFontFace: "+mn-lt" };

  // Δ-vs-saturation and effects plots side by side
  const plotPair = (slide, net, pr, label) => {
    const left = imgPath(net, pr, "delta_vs_saturation_by_kernel_size"), right = imgPath(net, pr, "NDE_NIE_TE_bootstrap");
    const W = 5.75, maxH = 4.25;
    [[left, 0.6, "delta vs saturation plot", `${label}: scaled delta against standardized saturation for RF levels 1-4, with interaction-model lines`,
      "Δ vs saturation per RF level, interaction-model fit"],
     [right, 6.95, "effects plot", `${label}: NDE, NIE and TE with 95% bootstrap intervals for the three outcome models`,
      "NDE / NIE / TE for RF 1 → RF 4, 95% bootstrap intervals"]].forEach(([p, x, name, alt, cap]) => {
      let w = W, h = W * imgRatio(p);
      if (h > maxH) { h = maxH; w = h / imgRatio(p); }
      slide.addImage({ path: p, x: x + (W - w) / 2, y: 1.8, w, h, altText: alt, objectName: name });
      caption(slide, cap, x, 1.8 + h + 0.05, W, name + " caption");
    });
  };

  // effects table: rows = (net, outcome model)
  const effectsTable = (slide, nets, pr, key, y, cols) => {
    const rows = [[hdr("Network"), hdr("Outcome model"), hdr("NDE  [95% CI]"), hdr("NIE  [95% CI]"), hdr("TE  [95% CI]"),
      hdr("NIE / TE  [95% CI]")]];
    nets.forEach((n) => OM.forEach((om) => {
      const e = get(n, pr, key).effects[om];
      rows.push([cell(NET[n].label, { align: "left", bold: true, color: cols[n] }), cell(OM_LABEL[om], { align: "left" }),
        cell(ci(e.NDE)), cell(ci(e.NIE)), cell(ci(e.TE)), cell(ci(e["NIE / TE"]))]);
    }));
    slide.addTable(rows, Object.assign({ objectName: "effects table", x: 0.6, y, w: 12.1,
      colW: [1.6, 1.9, 2.05, 2.05, 2.05, 2.45], rowH: 0.47 }, TABLE));
  };

  // within-kernel slopes, one row per net, RF 1-4 columns
  const withinTable = (slide, nets, pr, key, x, y, w, cols) => {
    const rows = [[hdr("Within-kernel slope"), hdr("RF 1"), hdr("RF 2"), hdr("RF 3"), hdr("RF 4")]];
    nets.forEach((n) => {
      const W = get(n, pr, key).within;
      rows.push([cell(NET[n].label, { align: "left", bold: true, color: cols[n] })].concat([1, 2, 3, 4].map((l) =>
        cell([{ text: f(W[l].slope) + stars(W[l].p), options: { breakLine: true, bold: W[l].p < 0.05 } },
              { text: `R² ${W[l].R2.toFixed(2)}`, options: { fontSize: 10, color: C.accent3 } }]))));
    });
    const c0 = 2.0, cw = (w - c0) / 4;
    slide.addTable(rows, Object.assign({ objectName: "within slopes table", x, y, w, colW: [c0, cw, cw, cw, cw], rowH: 0.62 }, TABLE));
  };

  // Key-finding slide: VGG-19's PR 0.9 kernel-size dominance is mostly the chance floor
  const vggFloorSlide = (sectionTitle, col) => {
    const all = get("vgg19", "0.9"), nc = get("vgg19", "0.9", "no_chance"), lo = get("vgg19", "0.7");
    const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle });
    sl.addText("Key finding: VGG-19's split is mostly the chance floor", { placeholder: "title" });
    badge(sl, 0.6, 1.3, "VGG-19", col);
    T(sl, "Pruning rate 0.9 · additive model, general dominance · chance = pruned accuracy ≤ 11%", { objectName: "highlight context",
      x: 2.3, y: 1.3, w: 9, h: 0.36, fontSize: 12, color: C.accent3, valign: "middle" });
    const c12 = all.chance_by_rf[1] + all.chance_by_rf[2], n12 = all.n_by_rf[1] + all.n_by_rf[2];
    const ratios = OM.map((m) => nc.effects[m]["NIE / TE"].est);
    [[`${pct(all.dominance.Kernel_Size.pct)} → ${pct(nc.dominance.scaled_saturation.pct)}`,
      "kernel-size dominance with all runs → saturation dominance once collapsed runs are dropped"],
     [`${c12} / ${n12}`, `RF 1–2 runs prune to chance (${all.chance_by_rf[1]} / ${all.n_by_rf[1]} at RF 1, ${all.chance_by_rf[2]} / ${all.n_by_rf[2]} at RF 2), so Δ is stuck near 0.89 there`],
     ["≈ 1", `NIE / TE without collapsed runs (additive ${f(ratios[0])} · interaction ${f(ratios[1])} · x² ${f(ratios[2])}): saturation carries the effect, as in ResNet-50`],
    ].forEach(([big, label], i) => {
      const x = 0.6 + i * 4.1;
      card(sl, `highlight card ${i + 1}`, x, 1.9, 3.9, 2.85);
      T(sl, big, { objectName: `highlight value ${i + 1}`, x: x + 0.3, y: 2.1, w: 3.3, h: 1.05, fontSize: i === 0 ? 38 : 44,
        bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
      T(sl, label, { objectName: `highlight label ${i + 1}`, x: x + 0.3, y: 3.25, w: 3.3, h: 1.4, fontSize: 14 });
    });
    sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: "caveat strip", x: 0.6, y: 5.0, w: 12.1, h: 0.85, rectRadius: 0.08,
      fill: { color: col }, line: { color: col } });
    T(sl, [{ text: "Caveat:  ", options: { bold: true } },
      { text: `the filtered fit rests on only ${nc.n_by_rf[1]} RF 1 and ${nc.n_by_rf[2]} RF 2 runs (${nc.n} in all), so the small-kernel end of the RF 1 → RF 4 contrast is thin.` }],
      { objectName: "caveat text", x: 0.85, y: 5.0, w: 11.6, h: 0.85, fontSize: 15, color: C.background1, valign: "middle" });
    T(sl, `Consistent with pruning rate 0.7, where only ${Object.values(lo.chance_by_rf).reduce((p, q) => p + q, 0)} VGG-19 runs collapse and saturation already dominates (${pct(lo.dominance.scaled_saturation.pct)}): the 0.9 split between VGG-19 and the residual networks is largely a floor effect.`,
      { objectName: "highlight takeaway", x: 0.6, y: 6.05, w: 12.1, h: 0.8, fontSize: 14 });
    sl.addNotes("Without the collapsed runs, VGG-19's standardization is redone and the fit uses 99 runs (RF 1 / 2 / 3 / 4: 4 / 9 / 44 / 42). The direction matches pruning rate 0.7, but the RF 1-2 estimates rest on very few runs.");
    return sl;
  };

  // Method slide 1: dominance analysis, worked on one network at PR 0.9
  const dominanceMethodSlide = (sectionTitle, net, col) => {
    const r = get(net, "0.9"), dm = r.dominance, sx = dm.scaled_saturation, sy = dm.Kernel_Size;
    const gd = (p) => (p.alone + p.unique) / 2;
    const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle });
    sl.addText("Method: how dominance analysis splits R² between x and y", { placeholder: "title" });
    T(sl, `Three OLS regressions of Δ, fitted on the same runs. Worked example: ${NET[net].label}, pruning rate 0.9.`,
      { objectName: "dominance method intro", x: 0.6, y: 1.3, w: 12.1, h: 0.35, fontSize: 14, color: C.text2 });
    T(sl, `Adding kernel size to saturation raises R² by ${sy.unique.toFixed(3)} (${sx.alone.toFixed(3)} → ${r.R2_both.toFixed(3)}); adding saturation to kernel size raises it by ${sx.unique.toFixed(3)} (${sy.alone.toFixed(3)} → ${r.R2_both.toFixed(3)}).`,
      { objectName: "dominance increments", x: 0.6, y: 3.15, w: 12.1, h: 0.3, fontSize: 12, color: C.accent3, italic: true });
    [["Δ ~ x", "saturation alone", sx.alone], ["Δ ~ y", "kernel size alone", sy.alone], ["Δ ~ x + y", "both (additive model)", r.R2_both]]
      .forEach(([m, sub, v], i) => {
        const x = 0.6 + i * 4.1;
        card(sl, `regression card ${i + 1}`, x, 1.8, 3.9, 1.35);
        T(sl, m, { objectName: `regression formula ${i + 1}`, x: x + 0.3, y: 1.95, w: 2.2, h: 0.5, fontSize: 22, bold: true, color: C.text2,
          fontFace: THEME.headFontFace });
        T(sl, sub, { objectName: `regression label ${i + 1}`, x: x + 0.3, y: 2.5, w: 1.9, h: 0.5, fontSize: 13, color: C.accent3 });
        T(sl, `R² ${v.toFixed(3)}`, { objectName: `regression r2 ${i + 1}`, x: x + 2.0, y: 1.95, w: 1.7, h: 1.05, fontSize: 24, bold: true,
          color: col, align: "right", valign: "middle", fontFace: THEME.headFontFace });
      });
    const pfmt = (p) => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(p < 0.01 ? 3 : 2)}`);
    sl.addTable([
      [hdr("Quantity"), hdr("How it is computed"), hdr("Saturation x"), hdr("Kernel size y")],
      [cell("R² alone", { align: "left", bold: true }), cell("R² of the one-predictor regression", { align: "left" }), cell(sx.alone.toFixed(3)), cell(sy.alone.toFixed(3))],
      [cell("Unique R² (added last)", { align: "left", bold: true }), cell("R²(x + y) − R²(other predictor alone); partial F-test", { align: "left" }),
        cell(`${sx.unique.toFixed(3)}  (${pfmt(sx.p_last)})`), cell(`${sy.unique.toFixed(3)}  (${pfmt(sy.p_last)})`)],
      [cell("General dominance", { align: "left", bold: true }), cell("(R² alone + unique R²) / 2: average over the two orders of entry", { align: "left" }),
        cell(gd(sx).toFixed(3)), cell(gd(sy).toFixed(3))],
      [cell("Share of R²", { align: "left", bold: true }), cell("general dominance / R²(x + y); the two shares sum to 100%", { align: "left" }),
        cell(pct(sx.pct), { bold: sx.pct > sy.pct, color: col }), cell(pct(sy.pct), { bold: sy.pct > sx.pct, color: col })],
    ], Object.assign({ objectName: "dominance method table", x: 0.6, y: 3.55, w: 12.1, colW: [2.6, 5.5, 2.0, 2.0], rowH: 0.5 }, TABLE));
    T(sl, `With two predictors the general-dominance values add up exactly to R²(x + y) (${gd(sx).toFixed(3)} + ${gd(sy).toFixed(3)} = ${r.R2_both.toFixed(3)}). Shared R² = R²x + R²y − R²(x + y) = ${(sx.alone + sy.alone - r.R2_both).toFixed(3)} is the overlap both predictors capture; general dominance splits it evenly between them. The share is about prediction, not causation: the mediation effects on the next slide say which path the kernel-size effect takes.`,
      { objectName: "dominance method note", x: 0.6, y: 6.15, w: 12.1, h: 0.95, fontSize: 13 });
    sl.addNotes("This is the general dominance statistic of Budescu (1993) / Azen & Budescu (2003) for two predictors. It is computed on the additive model only; the interaction and x² models are not decomposed. Code: lr_variance_decomposition in learning_rate_sweep_plotting.py.");
  };

  // Method slide 2: NDE / NIE / TE and the stratified bootstrap
  const bootstrapMethodSlide = (sectionTitle, net, col) => {
    const e = get(net, "0.9").effects.additive;
    const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle });
    sl.addText("Method: NDE, NIE and TE, and how they are bootstrapped", { placeholder: "title" });
    const steps = [
      ["Fit", "the mediator x ~ y and one outcome model Δ = f(x, y): additive, interaction or interaction + x²."],
      ["Predict", "saturation at the two kernel sizes compared: x0 = x̂(y0) at RF 1, x1 = x̂(y1) at RF 4."],
      ["Contrast", "NDE = f(y1, x0) − f(y0, x0)   NIE = f(y1, x1) − f(y1, x0)   TE = NDE + NIE."],
      ["Resample", "runs with replacement within each RF level (n per level fixed), refit both models, recompute. 2000 times, seed 0."],
      ["Report", "point estimate from the original data; 95% CI = 2.5th–97.5th percentiles; p = 2 · min(fraction of draws ≤ 0, fraction ≥ 0)."],
    ];
    steps.forEach(([h, b], i) => {
      const y = 1.4 + i * 0.98;
      sl.addShape(pres.shapes.OVAL, { objectName: `step number ${i + 1}`, x: 0.6, y: y + 0.08, w: 0.55, h: 0.55,
        fill: { color: col }, line: { color: col } });
      T(sl, String(i + 1), { objectName: `step number text ${i + 1}`, x: 0.6, y: y + 0.08, w: 0.55, h: 0.55, fontSize: 18, bold: true,
        color: C.background1, align: "center", valign: "middle" });
      T(sl, [{ text: h + "  ", options: { bold: true, color: C.text2 } }, { text: b }],
        { objectName: `step text ${i + 1}`, x: 1.35, y, w: 6.35, h: 0.85, fontSize: 14, valign: "middle" });
    });
    card(sl, "formula card", 8.0, 1.4, 4.7, 5.35);
    T(sl, "What the contrasts reduce to", { objectName: "formula heading", x: 8.3, y: 1.6, w: 4.2, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
    T(sl, [
      { text: "Mediator x = a0 + a·y", options: { breakLine: true, color: C.accent3 } },
      { text: "Additive  Δ = b0 + bx·x + by·y", options: { bold: true, breakLine: true } },
      { text: "NDE = by·(y1 − y0)", options: { breakLine: true } },
      { text: "NIE = a·bx·(y1 − y0)   (product of paths)", options: { breakLine: true } },
      { text: "Interaction  adds bxy·x·y", options: { bold: true, breakLine: true } },
      { text: "NDE = (by + bxy·x0)·(y1 − y0)", options: { breakLine: true } },
      { text: "NIE = (bx + bxy·y1)·(x1 − x0)", options: { breakLine: true } },
      { text: "+ x²  adds bx2·(x1² − x0²) to the NIE", options: { bold: true } },
    ], { objectName: "formula text", x: 8.3, y: 2.1, w: 4.2, h: 3.0, fontSize: 13, paraSpaceAfter: 4 });
    T(sl, [
      { text: `${NET[net].label}, PR 0.9, additive:`, options: { bold: true, color: col, breakLine: true } },
      { text: `NDE ${ci(e.NDE)}`, options: { breakLine: true } },
      { text: `NIE ${ci(e.NIE)}`, options: { breakLine: true } },
      { text: `TE ${ci(e.TE)}` },
    ], { objectName: "worked example", x: 8.3, y: 5.2, w: 4.2, h: 1.45, fontSize: 13 });
    sl.addNotes("VanderWeele's natural effects for the contrast RF 1 -> RF 4 (smallest to largest standardized kernel size). Stratifying by RF level keeps every bootstrap sample balanced across kernel sizes, so the contrast is always estimable. NIE / TE is bootstrapped the same way but has no p-value; it is unstable whenever TE is near 0. Code: lr_mediation_effects and lr_mediation_bootstrap in learning_rate_sweep_plotting.py.");
  };

  // Folding a Dirac conv into a plain conv (identity kernel, train -> fold -> prune, magnitudes after folding)
  const foldingSlide = (sectionTitle, title) => {
  const IDX = require(__dirname + "/identity_data.json");
  const al = Object.values(IDX.stage_mag.mean_abs_alpha), lm = Object.values(IDX.stage_mag.median_abs_K_learned_only);
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  s.addText(title || "Folding a Dirac conv into a plain conv", { placeholder: "title" });
  // panel 1: the identity kernel
  card(s, "identity kernel card", 0.6, 1.4, 3.95, 4.95);
  T(s, "The identity kernel δ", { objectName: "identity kernel heading", x: 0.85, y: 1.6, w: 3.5, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const grid = (gx, gy, label, centre, name) => {
    const c = 0.42;
    for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) {
      const hit = centre && r === 1 && q === 1;
      s.addShape(pres.shapes.RECTANGLE, { objectName: `${name} cell ${r}${q}`, x: gx + q * c, y: gy + r * c, w: c, h: c,
        fill: { color: hit ? HEX.accent5 : HEX.lt1 }, line: { color: "B8C7D3", width: 0.75 } });
      T(s, hit ? "1" : "0", { objectName: `${name} value ${r}${q}`, x: gx + q * c, y: gy + r * c, w: c, h: c, fontSize: 13, bold: hit,
        color: hit ? C.background1 : C.accent3, align: "center", valign: "middle" });
    }
    T(s, label, { objectName: `${name} label`, x: gx - 0.15, y: gy + 3 * c + 0.06, w: 3 * c + 0.3, h: 0.3, fontSize: 12, color: C.text2, align: "center", bold: true });
  };
  grid(0.95, 2.15, "K[i, i]", true, "diagonal kernel");
  grid(2.75, 2.15, "K[o, i], o ≠ i", false, "off-diagonal kernel");
  T(s, [
    { text: "A conv weight has shape [C_out, C_in, 3, 3]: one 3×3 kernel per (output o, input i) pair.", options: { breakLine: true } },
    { text: "The centre tap is the middle element [1, 1]: it multiplies the pixel at the same position.", options: { breakLine: true } },
    { text: "δ is 1 only on the centre tap of each i → i kernel, so out_i = in_i: the identity, written as a conv." },
  ], { objectName: "identity kernel text", x: 0.85, y: 3.85, w: 3.5, h: 2.4, fontSize: 13, paraSpaceAfter: 6 });
  // panel 2: train -> fold -> prune
  card(s, "folding card", 4.7, 1.4, 4.1, 4.95);
  T(s, "Train → fold → prune", { objectName: "folding heading", x: 4.95, y: 1.6, w: 3.6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  [["Training", "Each forward pass builds K = α·δ + β·normalize(W). W is learned; α, β per output channel (init 1 and 0.1); δ fixed. So the layer computes α·x + β·(Ŵ ∗ x)."],
   ["Folding", "After training, K is computed once and stored as an ordinary conv weight; α, β, δ and W are dropped. Same function, now a plain conv-BN-ReLU chain like VGG-19."],
   ["Pruning", "Global magnitude pruning then ranks identity taps and learned weights in one list, and pruned weights stay zero."]].forEach(([h, b], i) => {
    const y = 2.15 + i * 1.38;
    s.addShape(pres.shapes.OVAL, { objectName: `folding step ${i + 1}`, x: 4.95, y, w: 0.45, h: 0.45, fill: { color: C.accent5 }, line: { color: C.accent5 } });
    T(s, String(i + 1), { objectName: `folding step text ${i + 1}`, x: 4.95, y, w: 0.45, h: 0.45, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
    T(s, [{ text: h, options: { bold: true, color: C.text2, breakLine: true } }, { text: b }],
      { objectName: `folding step body ${i + 1}`, x: 5.55, y: y - 0.05, w: 3.05, h: 1.3, fontSize: 12 });
  });
  // panel 3: magnitudes after folding
  card(s, "magnitude card", 8.95, 1.4, 3.75, 4.95);
  T(s, "After folding", { objectName: "magnitude heading", x: 9.2, y: 1.6, w: 3.3, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  [[`≈ ${Math.min(...al).toFixed(1)}–${Math.max(...al).toFixed(1)}`, "identity taps: K[i, i, 1, 1] = α_i + a tiny learned value"],
   [`${Math.min(...lm).toFixed(4)}–${Math.max(...lm).toFixed(4)}`, "median learned weight ≈ β / √(C_in · 9): normalizing spreads each filter's unit norm"],
   [pct(100 * IDX.summary.identity_share_dense["0.9"]), "of kernel energy on the identity taps, which are only 64 of 36,864 weights in a 64→64 layer (0.17%)"]].forEach(([big, lab], i) => {
    const y = 2.1 + i * 1.38;
    T(s, big, { objectName: `magnitude value ${i + 1}`, x: 9.2, y, w: 3.3, h: 0.5, fontSize: 24, bold: true, color: C.accent5, fontFace: "Cambria" });
    T(s, lab, { objectName: `magnitude label ${i + 1}`, x: 9.2, y: y + 0.5, w: 3.3, h: 0.8, fontSize: 12 });
  });
  T(s, `One global threshold (${IDX.threshold["0.5"].toFixed(4)} at 50% pruning, ${IDX.threshold["0.99"].toFixed(4)} at 99%) never reaches the identity taps, so pruning only removes learned weights.`,
    { objectName: "folding takeaway", x: 0.6, y: 6.5, w: 12.1, h: 0.55, fontSize: 14, bold: true, color: C.text2 });
  s.addNotes("Code: DiracConv2d.transform_weight and fold_dirac in alternate_models/diracnet.py; δ is created with torch.nn.init.dirac_. When a layer changes width (e.g. 64 → 128), only the first min(C_in, C_out) output channels have an identity tap. In a ResNet the identity is a separate skip path that pruning cannot touch; in folded DiracNet-50 it is a weight that pruning could remove but, as measured, never does.");
    return s;
  };

  // Schematic: what NDE, NIE and TE mean (same fixed path colours in every deck)
  // o (optional): { y0, y1, sub, caption, models } to describe a different contrast (default RF 1 -> RF 4, three outcome models)
  const effectsSchematicSlide = (sectionTitle, o = {}) => {
    const y0 = o.y0 || "RF 1", y1 = o.y1 || "RF 4";
    const NDE_C = "D9693A", NIE_C = "1B7F79", TE_C = "17324D";
    const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle });
    sl.addText(o.title || "NDE, NIE and TE: splitting the kernel-size effect in two", { placeholder: "title" });
    // path diagram
    const box = (x, y, label, sub, name) => {
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w: 1.9, h: 0.95, rectRadius: 0.1,
        fill: { color: HEX.lt2 }, line: { color: TE_C, width: 1.5 } });
      T(sl, [{ text: label, options: { bold: true, fontSize: 16, color: TE_C, breakLine: true } }, { text: sub, options: { fontSize: 11, color: HEX.accent3 } }],
        { objectName: name + " text", x, y, w: 1.9, h: 0.95, align: "center", valign: "middle" });
    };
    const arrow = (x, y, w, h, col, name, flipV) => sl.addShape(pres.shapes.LINE, { objectName: name, x, y, w, h, flipV: !!flipV,
      line: { color: col, width: 3, endArrowType: "triangle" } });
    box(0.7, 4.25, "Kernel size  y", o.sub || "RF level 1 → 4", "kernel size box");
    box(2.75, 1.85, "Saturation  x", "the mediator", "saturation box");
    box(4.8, 4.25, "Δ", "accuracy lost when pruning", "delta box");
    arrow(1.75, 2.8, 1.45, 1.45, NIE_C, "y to x arrow", true);
    arrow(4.15, 2.8, 1.45, 1.45, NIE_C, "x to delta arrow");
    arrow(2.6, 4.72, 2.2, 0, NDE_C, "y to delta arrow");
    T(sl, "a", { objectName: "path a label", x: 1.85, y: 3.25, w: 0.5, h: 0.35, fontSize: 16, bold: true, italic: true, color: NIE_C });
    T(sl, [{ text: "b" }, { text: "x", options: { subscript: true } }], { objectName: "path bx label", x: 5.15, y: 3.25, w: 0.5, h: 0.35, fontSize: 16, bold: true, italic: true, color: NIE_C });
    T(sl, [{ text: "b" }, { text: "y", options: { subscript: true } }], { objectName: "path by label", x: 3.45, y: 4.82, w: 0.6, h: 0.35, fontSize: 16, bold: true, italic: true, color: NDE_C, align: "center" });
    T(sl, [{ text: "Indirect path y → x → Δ = NIE", options: { bold: true, color: NIE_C } }, { text: "     " },
      { text: "Direct path y → Δ = NDE", options: { bold: true, color: NDE_C } }, { text: "     " },
      { text: "Both = TE", options: { bold: true, color: TE_C } }],
      { objectName: "path legend", x: 0.7, y: 5.95, w: 6.1, h: 0.35, fontSize: 12 });
    T(sl, o.caption || `Mediator: x ~ y gives x0, x1 = predicted saturation at ${y0} and ${y1}. Outcome: Δ = f(x, y), one of the three outcome models.`,
      { objectName: "diagram caption", x: 0.7, y: 5.4, w: 6.0, h: 0.5, fontSize: 11, color: HEX.accent3, italic: true });
    // definition cards
    [["TE", "Total effect", TE_C, `Move the kernel from ${y0} to ${y1} and let saturation follow, as it naturally would.`, "TE = f(y1, x1) − f(y0, x0) = NDE + NIE"],
     ["NDE", "Natural direct effect", NDE_C, `Move the kernel from ${y0} to ${y1} but hold saturation at its ${y0} value: the part that does not go through saturation.`, "NDE = f(y1, x0) − f(y0, x0)"],
     ["NIE", "Natural indirect effect", NIE_C, `Keep the kernel at ${y1} and move saturation from its ${y0} to its ${y1} value: the part carried by saturation.`, "NIE = f(y1, x1) − f(y1, x0)"],
    ].forEach(([ac, name, col, body, formula], i) => {
      const y = 1.45 + i * 1.42;
      card(sl, `${ac} card`, 7.0, y, 5.7, 1.3);
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `${ac} badge`, x: 7.15, y: y + 0.15, w: 1.05, h: 1.0, rectRadius: 0.08,
        fill: { color: col }, line: { color: col } });
      T(sl, ac, { objectName: `${ac} badge text`, x: 7.15, y: y + 0.15, w: 1.05, h: 1.0, fontSize: 22, bold: true, color: "FFFFFF",
        align: "center", valign: "middle", fontFace: THEME.headFontFace });
      T(sl, [{ text: name, options: { bold: true, color: col, breakLine: true } }, { text: body, options: { breakLine: true } },
        { text: formula, options: { fontFace: "Courier New", fontSize: 11, color: HEX.dk2 } }],
        { objectName: `${ac} definition`, x: 8.35, y: y + 0.08, w: 4.25, h: 1.15, fontSize: 12, valign: "middle" });
    });
    T(sl, [{ text: "NIE / TE", options: { bold: true } },
      { text: " = share of the kernel-size effect carried by saturation: ≈ 1 all of it, ≈ 0 none of it. Above 1 or below 0 when NDE and NIE push in opposite directions; meaningless when TE ≈ 0." }],
      { objectName: "ratio note", x: 7.0, y: 5.75, w: 5.7, h: 0.85, fontSize: 12 });
    sl.addNotes(o.notes || "y0 = RF 1 and y1 = RF 4 (smallest and largest standardized kernel size). x0 and x1 are the mediator model's predicted saturation at those kernel sizes. f is the fitted outcome model (additive, interaction or interaction + x squared), so each outcome model gives its own NDE / NIE / TE. Natural effects in the sense of VanderWeele; uncertainty from a bootstrap stratified by RF level.");
    return sl;
  };

  return { pres, C, HEX, T, card, badge, hdr, cell, TABLE, caption, setupCards, statGrid, compCards, lineOpts, LR_AXIS,
    plotPair, effectsTable, withinTable, vggFloorSlide, dominanceMethodSlide, bootstrapMethodSlide, effectsSchematicSlide, foldingSlide };
}

module.exports = { RES, NET, OM, OM_LABEL, f, fs_, pct, pstr, stars, ci, get, makeDeck, ROOT, DENSE, DENSE_DIR, SUFFIX, SATDEF, IMG };
