// Timing guide for the SYNAPSYS characterisation module, English and Japanese.
// Usage: node build_guide.js   (needs pptxgenjs; figures from make_figures.py)
// Every number here follows synapse_engine.py: _pulse_read_plan (minimum period),
// derive_measurement_averaging (NPLC rule), CURRENT_RANGE_SETTLING_S, LUA_OVERHEAD_MS.
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const VERSION = "5.27";

const COL = {
  ink: "1B1F24", muted: "5B6670", line: "C9D1D6", tint: "EEF3F4", white: "FFFFFF",
  dark: "16262D", stim: "E07A1F", stimTint: "FBE7D3", read: "1F8A8A", readDark: "0E5C5C",
  readTint: "D5ECEA", refused: "C0392B", refusedTint: "F6DAD6",
};

const S = require("./guide_text.js");

function build(lang) {
  const t = S[lang];
  const FONT = t.font, HEAD = t.headFont;
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.title = t.deckTitle;
  pres.author = "SYNAPSYS";
  pres.theme = { headFontFace: HEAD, bodyFontFace: FONT };

  const W = 13.33, M = 0.6;

  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: COL.white },
    objects: [
      { text: { text: t.footer, options: { x: M, y: 7.05, w: 8, h: 0.3, fontFace: FONT, fontSize: 10, color: COL.muted } } },
    ],
    slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 10, color: COL.muted },
  });
  pres.defineSlideMaster({ title: "DARK", background: { color: COL.dark } });

  const txt = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, lang: t.lang, fontFace: FONT, color: COL.ink, fontSize: 15, margin: 0, valign: "top" }, o));
  const title = (slide, text) => txt(slide, text, { x: M, y: 0.4, w: W - 2 * M, h: 0.8, fontFace: HEAD, fontSize: 30, bold: true, color: COL.ink, valign: "middle" });
  const box = (slide, o) => slide.addShape(pres.shapes.RECTANGLE, Object.assign({ line: { type: "none" } }, o));
  const rbox = (slide, o) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ rectRadius: 0.08, line: { type: "none" } }, o));
  const hline = (slide, x, y, w, color, width, dash) => slide.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: width || 1.5, dashType: dash || "solid" } });
  const vline = (slide, x, y, h, color, width, dash) => slide.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color, width: width || 1, dashType: dash || "dash" } });
  const badge = (slide, n, x, y, color) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: 0.46, h: 0.46, fill: { color }, line: { type: "none" } });
    txt(slide, String(n), { x, y, w: 0.46, h: 0.46, align: "center", valign: "middle", bold: true, color: COL.white, fontSize: 15 });
  };
  const span = (slide, x0, x1, y, label, color) => {
    // dimension marker: thin line with end ticks and a label below
    hline(slide, x0, y, x1 - x0, color, 1);
    vline(slide, x0, y - 0.07, 0.14, color, 1, "solid");
    vline(slide, x1, y - 0.07, 0.14, color, 1, "solid");
    txt(slide, label, { x: x0 - 0.3, y: y + 0.08, w: x1 - x0 + 0.6, h: 0.5, align: "center", fontSize: 11, color });
  };

  // 1. Title
  {
    const s = pres.addSlide({ masterName: "DARK" });
    badge(s, "", M, 1.55, COL.stim);
    s.addShape(pres.shapes.OVAL, { x: M + 0.56, y: 1.55, w: 0.46, h: 0.46, fill: { color: COL.read }, line: { type: "none" } });
    txt(s, t.deckTitle, { x: M, y: 2.3, w: 12, h: 1.6, fontFace: HEAD, fontSize: t.sz.deck, bold: true, color: COL.white, valign: "top" });
    txt(s, t.deckSub, { x: M, y: 4.0, w: 11, h: 1.0, fontSize: 20, color: "CFE3E2" });
    txt(s, t.deckFoot, { x: M, y: 6.4, w: 11, h: 0.5, fontSize: 13, color: "9FB3B8" });
  }

  // 2. One period
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s2.title);
    const x0 = 0.9, k = 0.95; // inch per schematic unit
    const seg = { stim: [0, 1.4], delay: [1.4, 2.4], settle: [2.4, 3.6], integ: [3.6, 5.4], end: 8.6 };
    const X = (u) => x0 + u * k;
    const yStim = 3.35, yRead = 5.55, hStim = 0.95, hRead = 0.6;
    txt(s, t.s2.stimRow, { x: M, y: yStim - hStim - 0.55, w: 4, h: 0.35, bold: true, color: COL.stim, fontSize: 13 });
    txt(s, t.s2.readRow, { x: M, y: yRead - hRead - 0.55, w: 4, h: 0.35, bold: true, color: COL.read, fontSize: 13 });
    hline(s, X(0) - 0.2, yStim, X(seg.end) - X(0) + 0.4, COL.muted, 1.25);
    hline(s, X(0) - 0.2, yRead, X(seg.end) - X(0) + 0.4, COL.muted, 1.25);
    box(s, { x: X(seg.stim[0]), y: yStim - hStim, w: (seg.stim[1] - seg.stim[0]) * k, h: hStim, fill: { color: COL.stim } });
    box(s, { x: X(seg.settle[0]), y: yRead - hRead, w: (seg.settle[1] - seg.settle[0]) * k, h: hRead, fill: { color: COL.readTint } });
    const nS = 3, wI = (seg.integ[1] - seg.integ[0]) * k / nS;
    for (let i = 0; i < nS; i++) box(s, { x: X(seg.integ[0]) + i * wI, y: yRead - hRead, w: wI - 0.03, h: hRead, fill: { color: i % 2 ? COL.read : COL.readDark } });
    for (const u of [seg.stim[1], seg.delay[1], seg.settle[1], seg.integ[1]]) vline(s, X(u), yStim - hStim - 0.1, yRead - yStim + hStim + 0.1, COL.line, 0.75);
    span(s, X(seg.stim[0]), X(seg.stim[1]), yStim + 0.25, t.s2.stimWidth, COL.stim);
    span(s, X(seg.delay[0]), X(seg.delay[1]), yStim + 0.25, t.s2.readDelay, COL.ink);
    span(s, X(seg.settle[0]), X(seg.settle[1]), yRead + 0.25, t.s2.settle, COL.read);
    span(s, X(seg.integ[0]), X(seg.integ[1]), yRead + 0.25, t.s2.integ, COL.readDark);
    span(s, X(seg.integ[1]), X(seg.end), yRead + 0.25, t.s2.rest, COL.muted);
    // period marker on top
    span(s, X(0), X(seg.end), 1.75, "", COL.ink);
    txt(s, t.s2.period, { x: X(0), y: 1.42, w: X(seg.end) - X(0), h: 0.3, align: "center", bold: true, fontSize: 13 });
    // side notes
    const nx = 9.75, nw = 3.0;
    rbox(s, { x: nx - 0.2, y: 1.45, w: nw + 0.4, h: 5.3, fill: { color: COL.tint } });
    txt(s, t.s2.notes, { x: nx, y: 1.65, w: nw, h: 4.9, fontSize: t.sz.notes, paraSpaceAfter: 8 });
  }

  // 3. Minimum period
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s3.title);
    rbox(s, { x: M, y: 1.45, w: W - 2 * M, h: 1.15, fill: { color: COL.tint } });
    txt(s, t.s3.formula, { x: M + 0.3, y: 1.45, w: W - 2 * M - 0.6, h: 1.15, fontSize: t.sz.formula, bold: true, valign: "middle", align: "center" });
    // example stacked bar
    txt(s, t.s3.exampleLabel, { x: M, y: 2.95, w: 11, h: 0.4, fontSize: 15, bold: true });
    const parts = [[1, COL.stim, t.s3.p1], [1, "9AA5AD", t.s3.p2], [0.5, COL.readTint, t.s3.p3], [1, COL.read, t.s3.p4], [2, "D2D7DB", t.s3.p5]];
    const bx = M, by = 3.55, scale = 1.1, bh = 0.7;
    let cx = bx;
    for (const [ms, c, lab] of parts) {
      box(s, { x: cx, y: by, w: ms * scale, h: bh, fill: { color: c }, line: { color: COL.white, width: 1.5 } });
      const above = ms < 1;
      txt(s, lab, { x: cx, y: above ? by - 0.32 : by + bh + 0.08, w: Math.max(ms * scale, 1.05), h: 0.3, fontSize: 10, color: COL.muted });
      cx += ms * scale;
    }
    vline(s, bx + 10 * scale, by - 0.25, bh + 0.5, COL.ink, 1.5, "dash");
    txt(s, t.s3.periodMark, { x: bx + 10 * scale - 1.5, y: by - 0.6, w: 3, h: 0.3, fontSize: 12, bold: true, align: "center" });
    txt(s, t.s3.minMark, { x: cx + 0.15, y: by + 0.15, w: 3.2, h: 0.4, fontSize: 12, color: COL.ink });
    txt(s, t.s3.bullets, { x: M, y: 5.2, w: W - 2 * M, h: 1.7, fontSize: 14, paraSpaceAfter: 6 });
  }

  // 4. What the NPLC sets
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s4.title);
    const cw = 3.85, gap = 0.32, cy = 1.55, ch = 4.3;
    t.s4.cards.forEach((c, i) => {
      const x = M + i * (cw + gap);
      rbox(s, { x, y: cy, w: cw, h: ch, fill: { color: COL.tint } });
      txt(s, c.big, { x: x + 0.3, y: cy + 0.3, w: cw - 0.6, h: 1.0, fontFace: HEAD, fontSize: 40, bold: true, color: [COL.read, COL.readDark, COL.stim][i] });
      txt(s, c.head, { x: x + 0.3, y: cy + 1.4, w: cw - 0.6, h: 0.5, fontSize: 17, bold: true });
      txt(s, c.body, { x: x + 0.3, y: cy + 2.0, w: cw - 0.6, h: 2.5, fontSize: 14, color: COL.ink });
    });
    txt(s, t.s4.foot, { x: M, y: 6.35, w: W - 2 * M, h: 0.5, fontSize: 13, color: COL.muted });
  }

  // 5. Read Pulse Width is a budget
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s5.title);
    txt(s, t.s5.rule, { x: M, y: 1.4, w: 6.3, h: 0.7, fontSize: 19, bold: true, color: COL.readDark });
    txt(s, t.s5.body, { x: M, y: 2.2, w: 6.1, h: 4.6, fontSize: 14, paraSpaceAfter: 8 });
    const dx = 7.35, bw = 4.6;
    const row = (y, n, wEach, ok, label) => {
      txt(s, label, { x: dx, y: y - 0.45, w: 5.5, h: 0.35, fontSize: 13, bold: true, color: ok ? COL.readDark : COL.refused });
      rbox(s, { x: dx, y, w: bw, h: 0.7, fill: { color: COL.white }, line: { color: COL.ink, width: 1.5, dashType: "dash" } });
      for (let i = 0; i < n; i++) {
        const x = dx + 0.08 + i * (wEach + 0.05);
        const over = x + wEach > dx + bw;
        box(s, { x, y: y + 0.12, w: wEach, h: 0.46, fill: { color: over ? COL.refused : (i % 2 ? COL.read : COL.readDark) } });
      }
    };
    txt(s, t.s5.windowLabel, { x: dx, y: 1.45, w: bw, h: 0.35, fontSize: 12, color: COL.muted, align: "center" });
    row(2.35, 3, 1.4, true, t.s5.case1);
    row(3.75, 1, 4.4, true, t.s5.case2);
    row(5.15, 4, 1.4, false, t.s5.case3);
    txt(s, t.s5.refusal, { x: dx, y: 6.0, w: 5.4, h: 0.8, fontSize: 11, italic: true, color: COL.refused });
  }

  // 6. The chart
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s6.title);
    s.addImage({ path: path.join(HERE, "figures", `nplc_chart_${lang}.png`), x: 0.45, y: 1.2, w: 9.6, h: 5.72, altText: t.s6.alt });
    rbox(s, { x: 10.2, y: 1.3, w: 2.6, h: 5.5, fill: { color: COL.tint } });
    txt(s, t.s6.howTo, { x: 10.35, y: 1.45, w: 2.3, h: 5.2, fontSize: t.sz.howTo, paraSpaceAfter: 7 });
  }

  // 7. Samples or a longer integration
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s7.title);
    const cw = 5.9, cy = 1.5, ch = 3.3;
    t.s7.cols.forEach((c, i) => {
      const x = M + i * (cw + 0.33);
      rbox(s, { x, y: cy, w: cw, h: ch, fill: { color: i ? COL.readTint : COL.stimTint } });
      txt(s, c.head, { x: x + 0.35, y: cy + 0.3, w: cw - 0.7, h: 0.5, fontSize: 19, bold: true, color: i ? COL.readDark : "9A4B0B" });
      txt(s, c.rec, { x: x + 0.35, y: cy + 0.9, w: cw - 0.7, h: 0.6, fontSize: 16, bold: true });
      txt(s, c.body, { x: x + 0.35, y: cy + 1.6, w: cw - 0.7, h: 2.2, fontSize: 14 });
    });
    rbox(s, { x: M, y: 5.1, w: W - 2 * M, h: 1.1, fill: { color: COL.refusedTint } });
    txt(s, t.s7.caveat, { x: M + 0.3, y: 5.1, w: W - 2 * M - 0.6, h: 1.1, fontSize: 14, valign: "middle" });
  }

  // 8. Current range and settling
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s8.title);
    const hdr = t.s8.head.map((h) => ({ text: h, options: { bold: true, color: COL.white, fill: { color: COL.readDark } } }));
    const rows = [["1 nA", "1 nA", "360 ms"], ["10 nA", "10 nA", "90 ms"], ["100 nA", "100 nA", "15 ms"], ["1 µA", "1 µA", "2.5 ms"],
      ["10 µA", "10 µA", "0.5 ms"], ["100 µA", "100 µA", "0.15 ms"], ["1 mA", "1 mA", "0.1 ms"]];
    s.addTable([hdr, ...rows.map((r, i) => r.map((c) => ({ text: c, options: { fill: { color: i % 2 ? COL.white : COL.tint } } })))],
      { x: M, y: 1.5, w: 5.6, colW: [1.9, 1.9, 1.8], fontFace: FONT, fontSize: 14, color: COL.ink, border: { type: "solid", pt: 0.5, color: COL.line }, rowH: 0.48 });
    txt(s, t.s8.tableNote, { x: M, y: 5.5, w: 5.6, h: 0.6, fontSize: 11, color: COL.muted });
    txt(s, t.s8.body, { x: 6.9, y: 1.5, w: 5.8, h: 5.2, fontSize: 15, paraSpaceAfter: 10 });
  }

  // 9. Timing limits and the report
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s9.title);
    t.s9.rows.forEach((r, i) => {
      const y = 1.5 + i * 1.3;
      badge(s, i + 1, M, y + 0.05, i % 2 ? COL.read : COL.stim);
      txt(s, r.head, { x: M + 0.75, y, w: 11.3, h: 0.45, fontSize: 17, bold: true });
      txt(s, r.body, { x: M + 0.75, y: y + 0.45, w: 11.3, h: 0.8, fontSize: 14, color: COL.ink });
    });
  }

  // 10. Worked example
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    title(s, t.s10.title);
    txt(s, t.s10.intro, { x: M, y: 1.35, w: W - 2 * M, h: 0.5, fontSize: 15, color: COL.muted });
    const cw = 2.85, gap = 0.22, cy = 2.05, ch = 2.7;
    t.s10.steps.forEach((st, i) => {
      const x = M + i * (cw + gap);
      rbox(s, { x, y: cy, w: cw, h: ch, fill: { color: COL.tint } });
      badge(s, i + 1, x + 0.25, cy + 0.25, i < 2 ? COL.read : COL.stim);
      txt(s, st.head, { x: x + 0.25, y: cy + 0.85, w: cw - 0.5, h: 0.5, fontSize: 15, bold: true });
      txt(s, st.body, { x: x + 0.25, y: cy + 1.35, w: cw - 0.5, h: 1.95, fontSize: 13 });
    });
    rbox(s, { x: M, y: 5.05, w: W - 2 * M, h: 1.0, fill: { color: COL.readTint } });
    txt(s, t.s10.result, { x: M + 0.3, y: 5.05, w: W - 2 * M - 0.6, h: 1.0, fontSize: 17, bold: true, valign: "middle", color: COL.readDark });
  }

  // 11. Checklist
  {
    const s = pres.addSlide({ masterName: "DARK" });
    txt(s, t.s11.title, { x: M, y: 0.4, w: W - 2 * M, h: 0.8, fontFace: HEAD, fontSize: 30, bold: true, color: COL.white, valign: "middle" });
    t.s11.items.forEach((it, i) => {
      const col = i < 3 ? 0 : 1, row = i % 3;
      const x = M + col * 6.15, y = 1.55 + row * 1.75;
      badge(s, i + 1, x, y, i % 2 ? COL.read : COL.stim);
      txt(s, it, { x: x + 0.7, y: y - 0.02, w: 5.2, h: 1.5, fontSize: 15, color: COL.white });
    });
  }

  return pres.writeFile({ fileName: path.join(HERE, `SYNAPSYS_timing_guide_${lang}.pptx`) });
}

(async () => {
  for (const lang of ["en", "ja"]) console.log(await build(lang));
})();
