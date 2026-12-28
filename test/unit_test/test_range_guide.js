const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

function makeStyle() {
  const style = { cssText: "" };
  style.setProperty = (name, value) => { style[name] = value; };
  return style;
}

function classList() {
  const values = new Set();
  return {
    add: (...names) => names.forEach((name) => values.add(name)),
    remove: (...names) => names.forEach((name) => values.delete(name)),
    contains: (name) => values.has(name),
    toggle(name, force) {
      const active = force === undefined ? !values.has(name) : Boolean(force);
      if (active) values.add(name);
      else values.delete(name);
      return active;
    },
  };
}

function setup() {
  const card = {
    dataset: {},
    offsetWidth: 340,
    offsetHeight: 170,
    style: makeStyle(),
  };
  const hole = { style: makeStyle() };
  const shades = {
    top: { style: makeStyle() },
    bottom: { style: makeStyle() },
    left: { style: makeStyle() },
    right: { style: makeStyle() },
  };
  const root = {
    classList: classList(),
    attributes: {},
    setAttribute(name, value) { this.attributes[name] = value; },
    querySelector(selector) {
      return {
        ".rg-card": card,
        ".rg-hole": hole,
        ".rg-top": shades.top,
        ".rg-bottom": shades.bottom,
        ".rg-left": shades.left,
        ".rg-right": shades.right,
      }[selector];
    },
  };
  const hudBox = {
    getBoundingClientRect: () => ({ left: 80, top: 52, right: 380, bottom: 252 }),
  };
  const hud = { querySelector: (selector) => selector === ".nh-box" ? hudBox : null };
  let cancelHandler;
  let stopCalls = [];
  const listeners = {};
  const scrollCalls = [];
  const window = {
    innerWidth: 1280,
    innerHeight: 720,
    addEventListener(type, fn) { listeners[type] = fn; },
    scrollTo(options) { scrollCalls.push(options); },
  };
  const context = {
    $: (id) => ({
      rangeGuide: root,
      rangeGuideCancel: { addEventListener: (_, fn) => { cancelHandler = fn; } },
      navHudMask: hud,
    })[id],
    window,
    document: { documentElement: { clientWidth: 1280, clientHeight: 720 } },
    mmCal: "zone",
    tile: {},
    stopMmCal: (save) => stopCalls.push(save),
  };
  vm.createContext(context);
  const start = html.indexOf("  const rangeGuideEl = ");
  const end = html.indexOf("  function mmClampPoint(", start);
  assert.ok(start >= 0 && end > start);
  vm.runInContext(html.slice(start, end), context);
  return { context, card, hole, shades, hudBox, root, listeners, scrollCalls, stopCalls, getCancel: () => cancelHandler };
}

test("range guide scrolls to the top and highlights only the minimap", () => {
  const { context, card, hole, shades, root, scrollCalls } = setup();
  context.showRangeGuide();
  assert.equal(scrollCalls.length, 1);
  assert.equal(scrollCalls[0].top, 0);
  assert.equal(scrollCalls[0].behavior, "smooth");
  assert.equal(root.classList.contains("rg-show"), true);
  assert.equal(root.attributes["aria-hidden"], "false");
  assert.equal(hole.style.display, "block");
  assert.equal(hole.style.left, "80px");
  assert.equal(hole.style.top, "52px");
  assert.equal(hole.style.width, "300px");
  assert.equal(hole.style.height, "200px");
  assert.match(shades.top.style.cssText, /height:52px/);
  assert.match(shades.bottom.style.cssText, /top:252px;.*height:468px/);
  assert.match(shades.left.style.cssText, /width:80px;height:200px/);
  assert.match(shades.right.style.cssText, /left:380px;.*width:900px;height:200px/);
  assert.equal(card.dataset.placement, "right");
  assert.equal(card.style.left, "398px");
  assert.equal(card.style.top, "67px");
});

test("range guide follows viewport changes and hides when minimap is offscreen", () => {
  const { context, card, hole, shades, hudBox, listeners } = setup();
  context.showRangeGuide();
  hudBox.getBoundingClientRect = () => ({ left: 900, top: 100, right: 1200, bottom: 300 });
  listeners.scroll();
  assert.equal(card.dataset.placement, "left");
  assert.equal(card.style.left, "542px");
  assert.match(shades.right.style.cssText, /left:1200px;.*width:80px;height:200px/);

  hudBox.getBoundingClientRect = () => ({ left: 80, top: -260, right: 380, bottom: -60 });
  context.paintRangeGuide();
  assert.equal(hole.style.display, "none");
  assert.match(shades.bottom.style.cssText, /top:0;.*height:720px/);
  assert.equal(card.dataset.placement, "center");
});

test("range guide closes when cancelled or when selection ends", () => {
  const { context, root, getCancel, stopCalls } = setup();
  context.showRangeGuide();
  getCancel()();
  assert.deepEqual(stopCalls, [false]);
  context.hideRangeGuide();
  assert.equal(root.classList.contains("rg-show"), false);
  assert.equal(root.attributes["aria-hidden"], "true");
});

test("starting and stopping minimap selection wires the guide lifecycle", () => {
  const startFn = html.slice(html.indexOf("  function startMmCal("), html.indexOf("  function stopMmCal("));
  const stopFn = html.slice(html.indexOf("  function stopMmCal("), html.indexOf("  function mmEvtPos("));
  assert.match(startFn, /if \(mode === "zone"\) showRangeGuide\(\);/);
  assert.match(stopFn, /if \(mode === "zone"\) hideRangeGuide\(\);/);
  assert.match(html, /if \(mmCal\) \{ stopMmCal\(false\); return; \}/);
});

test("minimap range cannot be cleared from the UI", () => {
  assert.doesNotMatch(html, /id="mmClearBtn"/);
  assert.doesNotMatch(html, /postJSON\("\/api\/mm\/zone", \{ zone: \[\] \}\)/);
});

test("out-of-range uses flashing minimap edge and centered text instead of panel text", () => {
  assert.doesNotMatch(html, /id="mmStat"/);
  assert.match(html, /<div id="mmOutHint"[^>]*><span class="mm-out-label">超出范围<\/span><\/div>/);
  assert.match(html, /mmAlertSide === "x1"/);
  assert.match(html, /mmAlertSide === "x2"/);
  assert.match(html, /ts - mmAlertLastFlip >= 350/);
  assert.match(html, /hint\.classList\.toggle\("show", !!side\)/);
});

test("out-of-range alert follows the crossed edge and clears on return", () => {
  const attrs = {};
  const hint = {
    classList: classList(),
    attributes: attrs,
    setAttribute(name, value) { attrs[name] = value; },
  };
  let raf = null;
  let drawCalls = 0;
  const context = {
    hpActiveNow: true,
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1], u: 0.1 },
    mmCal: null,
    $: (id) => id === "mmOutHint" ? hint : null,
    drawMasks: () => { drawCalls += 1; },
    requestAnimationFrame: (fn) => { raf = fn; return 1; },
    cancelAnimationFrame: () => { raf = null; },
  };
  vm.createContext(context);
  const start = html.indexOf("  let mmAlertSide = null;");
  const end = html.indexOf("  function mmRangeBars()", start);
  assert.ok(start >= 0 && end > start);
  vm.runInContext(html.slice(start, end), context);

  context.syncMmOutAlert();
  assert.equal(vm.runInContext("mmAlertSide", context), "x1");
  assert.equal(hint.classList.contains("show"), true);
  assert.equal(attrs["aria-hidden"], "false");
  assert.ok(raf);

  raf(1000);
  raf(1400);
  assert.equal(drawCalls, 1);

  context.mmCfgNow.u = 0.9;
  context.syncMmOutAlert();
  assert.equal(vm.runInContext("mmAlertSide", context), "x2");

  context.mmCfgNow.u = 0.5;
  context.syncMmOutAlert();
  assert.equal(vm.runInContext("mmAlertSide", context), null);
  assert.equal(hint.classList.contains("show"), false);
  assert.equal(attrs["aria-hidden"], "true");
  assert.equal(raf, null);
});

test("out-of-range alert stays hidden until the hp bar is recognized", () => {
  const hint = { classList: classList(), attributes: {}, setAttribute(name, value) { this.attributes[name] = value; } };
  const context = {
    hpActiveNow: false,
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1], u: 0.1 },
    mmCal: null,
    $: (id) => id === "mmOutHint" ? hint : null,
    drawMasks: () => {},
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
  };
  vm.createContext(context);
  const start = html.indexOf("  let mmAlertSide = null;");
  const end = html.indexOf("  function mmRangeBars()", start);
  vm.runInContext(html.slice(start, end), context);
  context.syncMmOutAlert();
  assert.equal(vm.runInContext("mmAlertSide", context), null);
  assert.equal(hint.classList.contains("show"), false);
});

test("minimap range drag handles stay below the minimap", () => {
  const drawFn = html.slice(html.indexOf("  function drawMmZoneLine("), html.indexOf("  function drawMasks("));
  const hitFn = html.slice(html.indexOf("  function mmRangeHit("), html.indexOf("  function mmZoneX("));
  assert.match(html, /const MM_HANDLE_GAP = 7;/);
  assert.match(drawFn, /const lineEnd = g\.y2 \+ MM_HANDLE_GAP;/);
  assert.match(drawFn, /const hy = lineEnd \+ handleH \/ 2;/);
  assert.doesNotMatch(drawFn, /const hy = g\.y2 - handleGap;/);
  assert.match(hitFn, /g\.y2 \+ MM_HANDLE_GAP \+ MM_HANDLE_H \+ 12/);
});

test("minimap range handles render below the minimap", () => {
  const drawFn = html.slice(html.indexOf("  function drawMmZoneLine("), html.indexOf("  function drawMasks("));
  const calls = [];
  const mctx = new Proxy({}, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return (...args) => calls.push([prop, ...args]);
    },
  });
  const context = {
    mctx,
    mmAlertSide: null,
    mmAlertOn: false,
    MM_HANDLE_W: 18,
    MM_HANDLE_H: 10,
    MM_HANDLE_GAP: 7,
    mmRangeBars: () => ({ x1: 10, x2: 40, y1: 5, y2: 20 }),
  };
  vm.createContext(context);
  vm.runInContext(drawFn, context);
  context.drawMmZoneLine();
  const handles = calls.filter((call) => call[0] === "fillRect" && call[2] === 27);
  assert.equal(handles.length, 2);
  assert.deepEqual(handles.map((call) => call[1]), [1, 31]);
  assert.ok(calls.some((call) => call[0] === "lineTo" && call[2] === 27));
});


test("minimap range is projected onto the game preview", () => {
  const barsFn = html.slice(html.indexOf("  function mmPreviewBars()"), html.indexOf("  function mmRangeHit("));
  const drawFn = html.slice(html.indexOf("  function drawPreviewZoneLine()"), html.indexOf("  function drawMasks("));
  const calls = [];
  const mctx = new Proxy({}, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return (...args) => calls.push([prop, ...args]);
    },
  });
  const context = {
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1], view: [0.1, 0, 0.9, 1] },
    window: { navHudBoxNorm: [0.2, 0, 0.8, 1] },
    X: (n) => n * 1000,
    Y: (n) => n * 500,
    mctx,
  };
  vm.createContext(context);
  vm.runInContext(barsFn + "\n" + drawFn, context);
  context.drawPreviewZoneLine();
  const fills = calls.filter((call) => call[0] === "fillRect");
  assert.equal(fills.length, 1);
  assert.ok(Math.abs(fills[0][1] - 275) < 1e-6);
  assert.equal(fills[0][2], 0);
  assert.ok(Math.abs(fills[0][3] - 450) < 1e-6);
  assert.equal(fills[0][4], 500);
  const lineTos = calls.filter((call) => call[0] === "lineTo").map((call) => [call[1], call[2]]);
  assert.ok(lineTos.some(([x, y]) => Math.abs(x - 275) < 1e-6 && y === 492));
  assert.ok(lineTos.some(([x, y]) => Math.abs(x - 725) < 1e-6 && y === 492));
  assert.match(html, /drawPreviewZoneLine\(\);\s*\r?\n\s*drawMmZoneLine\(\);/);
});

test("preview range stays visible when both boundary lines are outside the current view", () => {
  const barsFn = html.slice(html.indexOf("  function mmPreviewBars()"), html.indexOf("  function mmRangeHit("));
  const drawFn = html.slice(html.indexOf("  function drawPreviewZoneLine()"), html.indexOf("  function drawMasks("));
  const calls = [];
  const mctx = new Proxy({}, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return (...args) => calls.push([prop, ...args]);
    },
  });
  const context = {
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1], view: [0.4, 0, 0.6, 1] },
    window: { navHudBoxNorm: [0, 0, 1, 1] },
    X: (n) => n * 1000,
    Y: (n) => n * 500,
    mctx,
  };
  vm.createContext(context);
  vm.runInContext(barsFn + "\n" + drawFn, context);
  context.drawPreviewZoneLine();
  const fills = calls.filter((call) => call[0] === "fillRect");
  assert.equal(fills.length, 1);
  assert.equal(fills[0][1], 0);
  assert.equal(fills[0][3], 1000);
  const barEnds = [...new Set(calls
    .filter((call) => call[0] === "lineTo" && call[2] === 492)
    .map((call) => call[1]))];
  assert.deepEqual(barEnds, [0, 1000]);
});

test("preview keeps two separated edge bars when the zone is entirely off one side", () => {
  const barsFn = html.slice(html.indexOf("  function mmPreviewBars()"), html.indexOf("  function mmRangeHit("));
  const drawFn = html.slice(html.indexOf("  function drawPreviewZoneLine()"), html.indexOf("  function drawMasks("));
  const calls = [];
  const mctx = new Proxy({}, {
    get(target, prop) {
      if (prop in target) return target[prop];
      return (...args) => calls.push([prop, ...args]);
    },
  });
  const context = {
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1], view: [0, 0, 0.1, 1] },
    window: { navHudBoxNorm: [0, 0, 1, 1] },
    X: (n) => n * 1000,
    Y: (n) => n * 500,
    mctx,
  };
  vm.createContext(context);
  vm.runInContext(barsFn + "\n" + drawFn, context);
  const bars = context.mmPreviewBars();
  assert.deepEqual(Array.from(bars.offscreen), ["right", "right"]);
  assert.ok(Math.abs(bars.xs[0] - 992) < 1e-6);
  assert.equal(bars.xs[1], 1000);
  assert.equal(bars.fillX1, null);
  context.drawPreviewZoneLine();
  assert.equal(calls.filter((call) => call[0] === "fillRect").length, 0);
  const barEnds = [...new Set(calls
    .filter((call) => call[0] === "lineTo" && call[2] === 492)
    .map((call) => call[1]))];
  assert.deepEqual(barEnds, [992, 1000]);
});

test("range saves keep an optimistic local interval until fresh server state catches up", () => {
  const paintFn = html.slice(html.indexOf("  function mmZonesMatch("), html.indexOf("  // zone 是导航小地图"));
  const finishFn = html.slice(html.indexOf("  function finishMmRangeDrag("), html.indexOf("  function drawMmZoneLine("));
  assert.match(paintFn, /const localActive = mmZoneLocal && Date\.now\(\) < mmZoneLocal\.until/);
  assert.match(paintFn, /m\.zone = mmZoneLocal\.zone\.slice\(\)/);
  assert.match(finishFn, /mmZoneLocal = \{ zone: submitted\.slice\(\), until: Date\.now\(\) \+ 5000 \}/);
  assert.match(finishFn, /until: Date\.now\(\) \+ 3000/);
  assert.match(html, /body\.phone-preview\.bot-area-mode:not\(\.mobile-range-editing\):not\(\.mm-zoom-on\) #tileWrap #maskLayer \{\s*display: block; pointer-events: none;/);
});

test("range projection prefers the minimap frame used by the active detector", () => {
  const source = html.slice(
    html.indexOf("  function mmMapBox()"),
    html.indexOf("  function mmZoneOfFrame(r)"),
  );
  const context = {
    mmCfgNow: { hud: [100, 20, 300, 120], frame_size: [400, 200] },
    window: { navHudBoxNorm: [0, 0, 0.5, 0.5] },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  assert.deepEqual(Array.from(context.mmMapBox()), [0.25, 0.1, 0.75, 0.6]);
});
