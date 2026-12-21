const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

function setup(fetch) {
  const source = html.slice(
    html.indexOf("  let maskLoadVersion = 0;"),
    html.indexOf("  /* 远端先测带宽"),
  );
  const characterRefresh = html.slice(
    html.indexOf("  async function refreshChar()"),
    html.indexOf("  function paintChar(c)"),
  );
  const messages = [];
  const navResetCalls = [];
  const context = {
    fetch,
    window: { resetNavMinimapView() { navResetCalls.push(true); } },
    masks: [{ id: "previous" }],
    fixedMasks: [{ id: "fixed" }],
    maskOn: true,
    selId: "previous",
    editMode: true,
    updateMaskUI() {},
    layoutLayer() {},
    toast: (...args) => messages.push(args),
    paintChar() {},
    waitImageLoad: async () => {},
    $: () => ({}),
  };
  vm.createContext(context);
  vm.runInContext(source + characterRefresh, context);
  return { context, messages, navResetCalls };
}

const response = (data) => ({ ok: true, json: async () => data });

test("refreshing after profile change replaces the previous masks", async () => {
  const urls = [];
  const { context, navResetCalls } = setup(async (url) => {
    urls.push(url);
    return response(url === "/api/masks"
      ? { masks: [], fixed: [{ x1: 0, y1: 0.897, x2: 1, y2: 1 }], on: true }
      : { has_tpl: false });
  });
  await context.refreshCharAfterProfile();
  assert.deepEqual(urls, ["/api/masks", "/api/char"]);
  assert.equal(context.masks.length, 0);
  assert.equal(context.fixedMasks.length, 1);
  assert.equal(context.selId, null);
  assert.equal(context.editMode, false);
  assert.equal(navResetCalls.length, 1);
});

test("failed refresh clears stale masks and reports the error", async () => {
  const { context, messages } = setup(async () => ({ ok: false, status: 503 }));
  await context.loadMasks();
  assert.equal(context.masks.length, 0);
  assert.equal(context.fixedMasks.length, 0);
  assert.match(messages[0][0], /排除区域加载失败.*503/);
  assert.equal(messages[0][1], true);
});

test("an older response cannot overwrite the current profile masks", async () => {
  let resolveFirst;
  const { context } = setup(() => new Promise((resolve) => {
    if (!resolveFirst) resolveFirst = resolve;
    else resolve(response({ masks: [], fixed: [], on: true }));
  }));
  const old = context.loadMasks();
  await context.loadMasks();
  resolveFirst(response({ masks: [{ id: "previous" }], fixed: [] }));
  await old;
  assert.equal(context.masks.length, 0);
});

test("fixed and user masks use separate gray and red hatch patterns", () => {
  const source = html.slice(
    html.indexOf("  function getMaskHatchPattern("),
    html.indexOf("  function toNorm(e)"),
  );
  const operations = [];
  const drawing = {
    createPattern(tile) { return tile.color; },
    clearRect() {}, save() {}, restore() {}, fillRect() {}, setLineDash() {},
    strokeRect() {}, fillText() {},
    set fillStyle(value) { operations.push(["fill", value]); },
    set strokeStyle(value) { operations.push(["stroke", value]); },
  };
  const context = {
    document: {
      createElement: () => {
        const tile = {};
        tile.getContext = () => ({
          set strokeStyle(value) { tile.color = value; },
          beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
        });
        return tile;
      },
    },
    mctx: drawing,
    maskLayer: { clientWidth: 100, clientHeight: 100 },
    maskHatchPatterns: {},
    L: { w: 100, h: 100 },
    X: (v) => v * 100,
    Y: (v) => v * 100,
    mmCal: null,
    hpActiveNow: true,
    botCfgNow: {},
    mmCfgNow: null,
    drawBarRects() {},
    fixedMasks: [{ x1: 0, y1: 0.8, x2: 1, y2: 1 }],
    masks: [{ id: "user", x1: 0, y1: 0, x2: 1, y2: 0.2 }],
    maskOn: true,
    selId: null,
    editMode: false,
    drag: null,
    RED_FILL: "red fill",
    RED_LINE: "red line",
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  context.drawMasks();
  assert.ok(operations.some(([kind, color]) => kind === "stroke" && color === "rgba(156,163,175,.92)"));
  assert.ok(operations.some(([kind, color]) => kind === "stroke" && color === "red line"));
  assert.ok(operations.some(([kind, color]) => kind === "fill" && color === "rgba(156,163,175,.42)"));
  assert.ok(operations.some(([kind, color]) => kind === "fill" && color === "rgba(239,68,68,.42)"));
});
