const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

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
    showGame: false,
    curStreamW: 0,
    window: { mmCalOn: false, navEnabled: true, navAnnotReady: true },
    overlayOn: false,
    Date,
  };
  vm.createContext(context);
  vm.runInContext(wantSource + streamSource, context);
  let url = context.streamURL();
  assert.match(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bg=1(&|$)/);
  assert.doesNotMatch(url, /[?&]nav=1(&|$)/);
  mobilePreview.matches = false;
  url = context.streamURL();
  assert.doesNotMatch(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bg=0(&|$)/);
  assert.match(url, /[?&]nav=1(&|$)/);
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
