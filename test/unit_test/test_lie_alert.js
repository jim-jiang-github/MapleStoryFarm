const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

function makeStyle() {
  const style = {};
  style.setProperty = (name, value) => { style[name] = value; };
  return style;
}

function classList() {
  const values = new Set();
  return {
    add: (...names) => names.forEach((name) => values.add(name)),
    remove: (...names) => names.forEach((name) => values.delete(name)),
    toggle: (name, force) => {
      if (force === undefined) force = !values.has(name);
      if (force) values.add(name); else values.delete(name);
      return force;
    },
    contains: (name) => values.has(name),
  };
}

function setup() {
  const layer = {
    style: makeStyle(),
    classList: classList(),
    attrs: {},
    setAttribute(name, value) { this.attrs[name] = value; },
  };
  const glow = {
    classList: classList(),
    attrs: {},
    setAttribute(name, value) { this.attrs[name] = value; },
  };
  const box = { style: makeStyle() };
  const context = {
    $: (id) => ({ lieAlertScreenGlow: glow, lieAlertLayer: layer, lieAlertBox: box })[id],
    tile: {
      clientWidth: 600,
      clientHeight: 400,
      getBoundingClientRect: () => ({ left: 100, top: 50 }),
    },
    tileWrap: {
      getBoundingClientRect: () => ({ left: 90, top: 40 }),
    },
    PAD: 10,
    L: { w: 500, h: 350, ox: 20, oy: 15 },
    lastNW: 1000,
    lastNH: 700,
    X: (n) => 20 + n * 500,
    Y: (n) => 15 + n * 350,
    frameSize: () => [1000, 700],
    lieAlertActive: false,
    lieAlertFrameRoi: null,
  };
  vm.createContext(context);
  const layoutStart = html.indexOf("  function layoutLieAlert()");
  const layoutEnd = html.indexOf("  function drawBarRects()", layoutStart);
  const paintStart = html.indexOf("  function paintLieAlert(s)");
  const paintEnd = html.indexOf("  function paintLie(s)", paintStart);
  assert.ok(layoutStart >= 0 && layoutEnd > layoutStart);
  assert.ok(paintStart >= 0 && paintEnd > paintStart);
  vm.runInContext(html.slice(layoutStart, layoutEnd), context);
  vm.runInContext(html.slice(paintStart, paintEnd), context);
  return { context, layer, box, glow };
}

test("lie alert markup is prominent and does not capture input", () => {
  assert.match(html, /<body class="app-loading">\s*<div id="lieAlertScreenGlow" aria-hidden="true"><\/div>/);
  assert.match(html, /<div id="lieAlertLayer" aria-hidden="true"><div id="lieAlertBox"><span class="lie-alert-label">⚠ 正在测谎 ⚠<\/span><\/div><\/div>/);
  assert.match(html, /#lieAlertScreenGlow \{[\s\S]*?position: fixed;[\s\S]*?inset: 0;[\s\S]*?pointer-events: none;/);
  assert.match(html, /#lieAlertLayer \{[\s\S]*?z-index: 90;[\s\S]*?pointer-events: none;/);
  assert.match(html, /#lieAlertLayer \.lie-alert-box \{[\s\S]*?border: 10px solid transparent;[\s\S]*?linear-gradient\([\s\S]*?background-size:[\s\S]*?animation: lieAlertBoxPulse/);
  assert.match(html, /#lieAlertLayer \.lie-alert-box::before \{[\s\S]*?inset: -18px;[\s\S]*?conic-gradient\([\s\S]*?animation: lieAlertOuterPulse/);
  assert.match(html, /#lieAlertLayer \.lie-alert-label \{[\s\S]*?font-weight: 900;[\s\S]*?animation: lieAlertLabelPulse/);
  assert.match(html, /@keyframes lieAlertScreenGlowPulse/);
  assert.match(html, /@keyframes lieAlertBoxPulse/);
  assert.match(html, /@keyframes lieAlertLabelPulse/);
  assert.match(html, /@keyframes lieAlertOuterPulse/);
});

test("lie alert outlines the reported frame ROI while running", () => {
  const { context, layer, box, glow } = setup();
  context.paintLieAlert({ running: true, roi_frame: [100, 140, 500, 420] });
  assert.equal(layer.classList.contains("show"), true);
  assert.equal(layer.attrs["aria-hidden"], "false");
  assert.equal(glow.classList.contains("show"), true);
  assert.equal(glow.attrs["aria-hidden"], "false");
  assert.equal(layer.style.left, "0px");
  assert.equal(layer.style.top, "0px");
  assert.equal(layer.style.width, "620px");
  assert.equal(layer.style.height, "420px");
  assert.equal(box.style.left, "70px");
  assert.equal(box.style.top, "85px");
  assert.equal(box.style.width, "250px");
  assert.equal(box.style.height, "210px");
});

test("lie alert falls back to the whole frame before ROI is ready", () => {
  const { context, box, glow } = setup();
  context.paintLieAlert({ running: true, roi_frame: null });
  assert.equal(box.style.left, "20px");
  assert.equal(box.style.top, "15px");
  assert.equal(box.style.width, "500px");
  assert.equal(box.style.height, "350px");
  assert.equal(glow.classList.contains("show"), true);
});

test("lie alert hides after tracking stops", () => {
  const { context, layer, glow } = setup();
  context.paintLieAlert({ running: true, roi_frame: [100, 140, 500, 420] });
  context.paintLieAlert({ running: false, roi_frame: null });
  assert.equal(layer.classList.contains("show"), false);
  assert.equal(layer.attrs["aria-hidden"], "true");
  assert.equal(glow.classList.contains("show"), false);
  assert.equal(glow.attrs["aria-hidden"], "true");
});

test("lie status drives the overlay on every poll", () => {
  assert.match(html, /function paintLie\(s\) \{[\s\S]{0,120}?paintLieAlert\(s\);/);
});
