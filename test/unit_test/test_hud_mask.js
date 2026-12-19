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

test("minimap range uses final backend mini_hud without an extra pixel offset", () => {
  const { context, classes } = setup();
  context.paintHudMask(
    { hud_box_refined: [6, 72, 184, 175] },
    { mini_hud: [9, 82, 182, 173] });
  const got = Array.from(context.window.navHudBoxNorm);
  const want = [9 / 1366, 82 / 768, 182 / 1366, 173 / 768];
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

