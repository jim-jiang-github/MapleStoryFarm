const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

test("unfinished calibration control remains hidden", () => {
  assert.match(html, /<button id="navToggle"[^>]*\shidden(?:\s|>)/);
  assert.match(html, /<div id="dbgDock"\s+hidden>/);
  assert.match(html, /<div class="row conf nav-only">\s*<span class="k">寻路 \/ 地形标注<\/span>/);
  assert.match(html, /<div class="row conf nav-only" hidden>\s*<span class="k">标注校准<\/span>/);
});

test("floating debug export requires confirmation before recording", async () => {
  assert.equal((html.match(/id="exportBtn"/g) || []).length, 1);
  assert.match(html, /#exportBtn\s*\{[^}]*position:\s*fixed;[^}]*right:\s*14px;[^}]*bottom:\s*14px/s);
  const source = html.slice(
    html.indexOf('  /* 「导出调试包」'),
    html.indexOf('  /* 「画面」按钮'),
  );
  let handler;
  let approved = false;
  let calls = 0;
  const button = {
    disabled: false,
    textContent: "导出调试包",
    addEventListener: (_, fn) => { handler = fn; },
  };
  const context = {
    document: { getElementById: () => button },
    window: { confirm: (message) => {
      assert.equal(message, "是否确认导出调试数据？");
      return approved;
    } },
    fetch: async () => { calls++; throw new Error("测试失败提示"); },
    toast: () => {},
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  await handler({ currentTarget: button });
  assert.equal(calls, 0);
  assert.equal(button.disabled, false);
  approved = true;
  await handler({ currentTarget: button });
  assert.equal(calls, 1);
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "导出调试包");
});

test("phone preview requests a raw frame without changing the desktop stream", () => {
  const wantSource = html.slice(
    html.indexOf("  function wantStreamW()"),
    html.indexOf("  let curStreamW = 0;"),
  );
  const streamSource = html.slice(
    html.indexOf("  function streamURL()"),
    html.indexOf("  /* 「导出调试包」"),
  );
  const mobilePreview = { matches: true };
  const context = {
    mobilePreview,
    showGame: true,
    curStreamW: 0,
    window: { mmCalOn: false, navEnabled: true, navAnnotReady: true },
    overlayOn: true,
    Date,
  };
  vm.createContext(context);
  vm.runInContext(wantSource + streamSource, context);
  let url = context.streamURL();
  assert.match(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]raw_bars=1(&|$)/);
  assert.match(url, /[?&]bars=1(&|$)/);
  assert.match(url, /[?&]bg=1(&|$)/);
  assert.doesNotMatch(url, /[?&]nav=1(&|$)/);
  context.showGame = false;
  url = context.streamURL();
  assert.doesNotMatch(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bars=1(&|$)/);
  assert.match(url, /[?&]bg=0(&|$)/);
  assert.match(url, /[?&]w=1366(&|$)/);
  assert.match(url, /[?&]q=90(&|$)/);
  context.window.mmCalOn = true;
  url = context.streamURL();
  assert.match(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bg=1(&|$)/);
  context.window.mmCalOn = false;
  mobilePreview.matches = false;
  url = context.streamURL();
  assert.doesNotMatch(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bg=0(&|$)/);
  assert.match(url, /[?&]w=1366(&|$)/);
  assert.match(url, /[?&]q=90(&|$)/);
  assert.match(url, /[?&]nav=1(&|$)/);
});

test("picture toggle is top-left, FPS badge is right-middle, and switch state is preserved", () => {
  const preview = html.slice(
    html.indexOf('<img id="view"'),
    html.indexOf('<div id="profileDock">'),
  );
  assert.match(preview, /id="bgBtn"/);
  assert.match(preview, /id="fpsBadge"/);
  assert.equal((html.match(/id="bgBtn"/g) || []).length, 1);
  assert.match(html, /#bgBtn\s*\{[^}]*left:\s*8px[^}]*top:\s*8px/s);
  assert.match(html, /\.fpsbadge\s*\{[^}]*right:\s*8px[^}]*top:\s*50%/s);

  const source = html.slice(
    html.indexOf('  /* 「画面」按钮'),
    html.indexOf('  /* 只有一条路：MJPEG'),
  );
  let handler;
  const label = {};
  const attrs = {};
  const storage = {};
  const updates = [];
  const button = {
    classList: { toggle: (name, value) => updates.push([name, value]) },
    setAttribute: (name, value) => { attrs[name] = value; },
    addEventListener: (_, fn) => { handler = fn; },
  };
  const context = {
    document: { getElementById: (id) => id === "bgBtn" ? button : label },
    localStorage: { setItem: (key, value) => { storage[key] = value; } },
    showGame: false,
    refresh: (force) => updates.push(["refresh", force]),
    toast: () => {},
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  assert.equal(label.textContent, "画面 关");
  assert.equal(attrs["aria-pressed"], "false");
  handler();
  assert.equal(label.textContent, "画面 开");
  assert.equal(attrs["aria-pressed"], "true");
  assert.equal(storage.showGame, "1");
  assert.deepEqual(updates.at(-1), ["refresh", true]);
});

test("phone frame rate panel collapses and expands with accessible labels", () => {
  const source = html.slice(
    html.indexOf('  $("fpsBadge").addEventListener("click"'),
    html.indexOf("  /* ========== 排除区域"),
  );
  let handler;
  let collapsed = false;
  const attrs = {};
  const badge = {
    classList: { toggle: () => (collapsed = !collapsed) },
    setAttribute: (key, value) => { attrs[key] = value; },
    addEventListener: (_, fn) => { handler = fn; },
  };
  const mobilePreview = { matches: true };
  const context = { $: () => badge, mobilePreview };
  vm.createContext(context);
  vm.runInContext(source, context);
  handler({ currentTarget: badge });
  assert.equal(attrs["aria-expanded"], "false");
  assert.equal(attrs["aria-label"], "展开帧率信息");
  handler({ currentTarget: badge });
  assert.equal(attrs["aria-expanded"], "true");
  assert.equal(attrs["aria-label"], "收起帧率信息");
  mobilePreview.matches = false;
  handler({ currentTarget: badge });
  assert.equal(collapsed, false);
});
