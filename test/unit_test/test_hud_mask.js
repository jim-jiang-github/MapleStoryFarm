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
  const hudMask = {
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    },
    querySelector: () => tag,
  };
  const context = {
    window: { lastClientSize: [1366, 768] },
    document: { hidden: false },
    hudMask,
    hudDot: { style: {} },
    hudView: { style: {} },
    hudBox: { style: {} },
    hudName: {},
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
  return { context, classes };
}

test("runtime mini_hud cannot shrink the selected minimap box", () => {
  const { context, classes } = setup();
  context.paintHudMask(
    { hud_box_refined: [6, 72, 184, 175] },
    { mini_hud: [9, 82, 182, 173] });
  const got = Array.from(context.window.navHudBoxNorm);
  const want = [6 / 1366, 72 / 768, 184 / 1366, 175 / 768];
  got.forEach((value, index) => assert.ok(
    Math.abs(value - want[index]) < 1e-12, `${index}: ${value} != ${want[index]}`));
  assert.equal(classes.has("ng-on"), true);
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
  assert.doesNotMatch(html, /body\.nav-off[^\n]*#navHudMask/);
  assert.match(html,
    /body\.nav-off #navToggle, body\.nav-off #dbgDock, body\.nav-off #navGuide,/);
  assert.match(html, /body\.nav-off #navPanel, body\.nav-off \.nav-only/);
});

test("basic minimap UI remains wired when full navigation is unavailable", () => {
  const openCtx = html.slice(
    html.indexOf("  function openCtx("),
    html.indexOf("  ctxMenu.addEventListener(", html.indexOf("  function openCtx("))
  );
  assert.match(openCtx, /\{ act: "navhud", label:/);
  assert.doesNotMatch(openCtx, /window\.navAvailable === false\s*\? \[\]/);

  const poll = html.slice(
    html.indexOf("  async function pollMiniDot()"),
    html.indexOf("  const show = on =>", html.indexOf("  async function pollMiniDot()"))
  );
  assert.doesNotMatch(poll, /if \(window\.navAvailable === false\) return;/);
  assert.match(poll, /window\.navAvailable === false[\s\S]*?"\/api\/mm\/dot"/);

  assert.match(html, /fetch\("\/api\/mm\/setup", \{ cache: "no-store" \}\)/);
  assert.match(html, /const detectUrl = window\.navAvailable === false[\s\S]*?"\/api\/mm\/detect_hud_box"/);
  assert.match(html, /const hudUrl = window\.navAvailable === false \? "\/api\/mm\/hud_box"/);
});

