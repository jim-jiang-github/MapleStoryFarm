const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(
  path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
const start = html.indexOf("  function paintHudMask(");
const end = html.indexOf("  async function pollMiniDot()", start);
assert.ok(start >= 0 && end > start, "paintHudMask source must exist");

function setup() {
  const classes = new Set();
  const tag = { style: {} };
  const refresh = { style: {} };
  const hudMask = {
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    },
    querySelector: (selector) => selector === ".nh-refresh" ? refresh : tag,
  };
  const context = {
    window: { lastClientSize: [1366, 768] },
    document: { hidden: false },
    hudMask,
    hudDot: { style: {} },
    hudView: { style: {} },
    hudBox: { style: {} },
    hudName: {},
    zoomMapName: { textContent: "" },
    setMiniWorldMark: () => {},
    tile: { clientWidth: 1366, clientHeight: 768 },
    hudMaskRetryTimer: null,
    hudMaskRetryCount: 0,
    mmCal: null,
    viewA: null,
    viewB: null,
    viewRaf: null,
    lastMiniView: null,
    clearTimeout,
    setTimeout,
    frameSize: () => [1366, 768],
    paintRangeGuide() {},
    paintMiniView() {},
  };
  vm.createContext(context);
  vm.runInContext(html.slice(start, end), context);
  return { context, classes, refresh };
}

test("runtime mini_hud cannot shrink the selected minimap box", () => {
  const { context, classes, refresh } = setup();
  context.paintHudMask(
    { hud_box_refined: [6, 72, 184, 175] },
    { mini_hud: [9, 82, 182, 173] });
  const got = Array.from(context.window.navHudBoxNorm);
  const want = [6 / 1366, 72 / 768, 184 / 1366, 175 / 768];
  got.forEach((value, index) => assert.ok(
    Math.abs(value - want[index]) < 1e-12, `${index}: ${value} != ${want[index]}`));
  assert.equal(classes.has("ng-on"), true);
  assert.equal(refresh.style.left, "6px");
  assert.equal(refresh.style.top, "42px");
});

test("minimap range falls back to refined box without expanding it by 2px", () => {
  const { context } = setup();
  context.paintHudMask(
    { hud_box_refined: [6, 72, 184, 175], hud_box_manual: [1, 2, 3, 4] },
    {});
  const got = Array.from(context.window.navHudBoxNorm);
  const want = [6 / 1366, 72 / 768, 184 / 1366, 175 / 768];
  got.forEach((value, index) => assert.ok(
    Math.abs(value - want[index]) < 1e-12, `${index}: ${value} != ${want[index]}`));
});

test("minimap range falls back to manual box when refined is absent", () => {
  const { context } = setup();
  context.paintHudMask(
    { hud_box_manual: [7, 73, 185, 176] }, { mini_hud: null });
  const got = Array.from(context.window.navHudBoxNorm);
  const want = [7 / 1366, 73 / 768, 185 / 1366, 176 / 768];
  got.forEach((value, index) => assert.ok(
    Math.abs(value - want[index]) < 1e-12, `${index}: ${value} != ${want[index]}`));
});

test("stale mini_hud is ignored after the minimap box is deleted", () => {
  const { context, classes } = setup();
  context.paintHudMask(
    { hud_box_manual: null, hud_box_refined: null },
    { mini_hud: [9, 82, 182, 173] });
  assert.equal(context.window.navHudBoxNorm, null);
  assert.equal(classes.has("ng-on"), false);
});

test("nav-off hides navigation tools without hiding the basic minimap overlay", () => {
  assert.match(html, /#navHudMask \{[^}]*display:block;/);
  assert.match(html, /#navHudMask \.nh-box \{[^}]*display:none;/);
  assert.match(html, /#navHudMask\.ng-on \.nh-box \{ display:block; \}/);
  assert.match(html, /body\.mm-cal-on #navHudMask \.nh-refresh \{ display:none; \}/);
  assert.doesNotMatch(html, /body\.nav-off[^\n]*#navHudMask/);
  assert.match(html,
    /body\.nav-off #navToggle, body\.nav-off #dbgDock,/);
  assert.match(html, /body\.nav-off #navPanel, body\.nav-off \.nav-only/);
});

test("basic minimap UI remains wired when full navigation is unavailable", () => {
  const openCtx = html.slice(
    html.indexOf("  function openCtx("),
    html.indexOf("  ctxMenu.addEventListener(", html.indexOf("  function openCtx("))
  );
  assert.match(openCtx, /\{ act: "hudrefresh", label: "刷新小地图" \}/);
  assert.doesNotMatch(openCtx, /navhud|navdel|点选小地图/);
  assert.doesNotMatch(openCtx, /window\.navAvailable === false\s*\? \[\]/);

  const poll = html.slice(
    html.indexOf("  async function pollMiniDot()"),
    html.indexOf("  const show = on =>", html.indexOf("  async function pollMiniDot()"))
  );
  assert.doesNotMatch(poll, /if \(window\.navAvailable === false\) return;/);
  assert.match(poll, /window\.navAvailable === false[\s\S]*?"\/api\/mm\/dot"/);

  assert.match(html, /fetch\("\/api\/mm\/setup", \{ cache: "no-store" \}\)/);
  const refresh = html.slice(
    html.indexOf("  async function refreshHudArea(silent = false)"),
    html.indexOf("  window.refreshHudArea =", html.indexOf("  async function refreshHudArea(silent = false)"))
  );
  assert.match(refresh, /const detectUrl = "\/api\/mm\/detect_hud_box"/);
  assert.match(refresh, /d = await postJSON\(detectUrl, \{\}\)/);
  assert.doesNotMatch(refresh, /\bpoint\s*:/);
  assert.match(html, /const hudUrl = window\.navAvailable === false \? "\/api\/mm\/hud_box"/);
});

test("manual refresh removes the old minimap frame before reloading", async () => {
  const source = html.slice(
    html.indexOf("  async function refreshHudArea(silent = false)"),
    html.indexOf("  window.refreshHudArea =", html.indexOf("  async function refreshHudArea(silent = false)")),
  );
  const desktop = { disabled: false, textContent: "刷新小地图区域" };
  const mobile = { disabled: false, textContent: "刷新小地图区域" };
  const quick = { disabled: false, classList: {
    values: new Set(),
    add(name) { this.values.add(name); },
    remove(name) { this.values.delete(name); },
  } };
  const hudMask = {
    visible: true,
    classList: { remove(name) { if (name === "ng-on") this.owner.visible = false; } },
  };
  hudMask.classList.owner = hudMask;
  const toasts = [];
  const requests = [];
  let hiddenDuringRequest = false;
  const context = {
    hudRefreshBusy: false,
    hudRefresh: desktop,
    mobileHudRefresh: mobile,
    postJSON: async (url, body) => {
      hiddenDuringRequest = hudMask.visible === false;
      requests.push([url, body]);
      return { ok: true, box: [6, 72, 256, 171] };
    },
    document: {
      getElementById: (id) => ({ hudQuickRefreshBtn: quick, navHudMask: hudMask })[id] || null,
    },
    refreshSetup: async () => {},
    window: {
      navAvailable: false,
      navHudBoxNorm: [0.1, 0.1, 0.2, 0.2],
      toast: (...args) => toasts.push(args),
    },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  await context.refreshHudArea();
  assert.equal(hiddenDuringRequest, true);
  assert.equal(context.window.navHudBoxNorm, null);
  assert.equal(requests[0][0], "/api/mm/detect_hud_box");
  assert.deepEqual(Object.keys(requests[0][1]), []);
  assert.deepEqual(Array.from(toasts[0]), ["正在刷新小地图区域…", false, 0]);
  assert.deepEqual(Array.from(toasts.at(-1)), ["小地图区域已自动刷新"]);
  assert.equal(desktop.disabled, false);
  assert.equal(mobile.disabled, false);
  assert.equal(mobile.textContent, "刷新小地图区域");
  assert.equal(quick.disabled, false);
  assert.equal(quick.classList.values.has("busy"), false);
});

test("basic minimap refresh works when navigation is available", async () => {
  const source = html.slice(
    html.indexOf("  async function refreshHudArea(silent = false)"),
    html.indexOf("  window.refreshHudArea =", html.indexOf("  async function refreshHudArea(silent = false)")));
  const requests = [];
  let autoMatched = false;
  let setupRefreshed = false;
  const context = {
    hudRefreshBusy: false,
    hudRefresh: null,
    mobileHudRefresh: null,
    postJSON: async (url, body) => {
      requests.push([url, body]);
      return { ok: true, box: [16, 72, 117, 129] };
    },
    document: { getElementById: () => null },
    refreshSetup: async () => { setupRefreshed = true; },
    window: {
      navAvailable: true,
      mmAutoMatch: async () => { autoMatched = true; },
      navHudBoxNorm: null,
    },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  await context.refreshHudArea(true);
  assert.equal(JSON.stringify(requests),
    JSON.stringify([["/api/mm/detect_hud_box", {}]]));
  assert.equal(autoMatched, true);
  assert.equal(setupRefreshed, true);
});

test("same-map minimap refresh skips duplicate navigation apply", async () => {
  const source = html.slice(
    html.indexOf("  async function refreshHudArea(silent = false)"),
    html.indexOf("  window.refreshHudArea =", html.indexOf("  async function refreshHudArea(silent = false)")));
  const requests = [];
  let autoMatched = false;
  let setupRefreshed = false;
  const navState = { cfg: { map_id: "101030401" } };
  const context = {
    hudRefreshBusy: false,
    hudRefresh: null,
    mobileHudRefresh: null,
    lastNavState: navState,
    postJSON: async (url, body) => {
      requests.push([url, body]);
      return { ok: true, box: [6, 72, 137, 202], map_id: "101030401" };
    },
    document: { getElementById: () => null },
    refreshSetup: async () => { setupRefreshed = true; },
    window: {
      navAvailable: true,
      navSetupReady: true,
      lastNavState: navState,
      mmAutoMatch: async () => { autoMatched = true; },
      navHudBoxNorm: null,
    },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  await context.refreshHudArea(true);
  assert.equal(JSON.stringify(requests),
    JSON.stringify([["/api/mm/detect_hud_box", {}]]));
  assert.equal(autoMatched, false);
  assert.equal(setupRefreshed, true);
});

test("preview goal selection starts navigation with the real image width", () => {
  const source = html.slice(
    html.indexOf('  const previewMask = document.getElementById("maskLayer")'),
    html.indexOf('  const hudRefresh = document.getElementById("hudRefreshBtn")'));
  assert.match(html, /id="navPickGoalBtn"/);
  assert.match(source, /fetch\("\/api\/navdbg\/goal"/);
  assert.match(source, /image_width: imageWidth, auto: true/);
  assert.match(source, /已设置目标，开始自动寻路/);
});

