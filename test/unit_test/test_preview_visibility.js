const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const indexHtml = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
const mobileHtml = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "m.html"), "utf8");

function indexContext() {
  const handlers = { document: {}, window: {} };
  const view = {
    src: "",
    offsetWidth: 1,
    removed: 0,
    removeAttribute(name) {
      assert.equal(name, "src");
      this.removed++;
      this.src = "";
    },
  };
  let streamCount = 0;
  const context = {
    view,
    streamURL: () => "stream://" + (++streamCount),
    requestAnimationFrame: (fn) => fn(),
    document: {
      hidden: false,
      addEventListener: (name, fn) => { handlers.document[name] = fn; },
    },
    window: {
      addEventListener: (name, fn) => { handlers.window[name] = fn; },
    },
  };
  vm.createContext(context);
  return { context, handlers, view };
}

test("main preview reconnects the MJPEG stream after returning from another app", () => {
  const source = indexHtml.slice(
    indexHtml.indexOf("  let refreshToken = 0;"),
    indexHtml.indexOf('  narrowPreview.addEventListener("change", refreshOnWidthChange);'),
  );
  const { context, handlers, view } = indexContext();
  vm.runInContext(source, context);

  context.document.hidden = true;
  handlers.document.visibilitychange();
  assert.equal(view.removed, 1);
  assert.equal(view.src, "");

  context.document.hidden = false;
  handlers.document.visibilitychange();
  assert.equal(view.removed, 1);
  assert.equal(view.src, "stream://1");

  handlers.window.focus();
  assert.equal(view.removed, 1);

  context.document.hidden = true;
  handlers.document.visibilitychange();
  context.document.hidden = false;
  handlers.window.pageshow({ persisted: true });
  assert.equal(view.removed, 2);
  assert.equal(view.src, "stream://2");
});

test("mobile monitor discards stale snapshot requests after returning from another app", () => {
  const shotStart = mobileHtml.indexOf("  let shotTimer = null;");
  const shotEnd = mobileHtml.indexOf("  // ---- 状态 + 血条 + 运动 ----", shotStart);
  const visibleStart = mobileHtml.indexOf("  // 切到后台就停，回来强制重取");
  const visibleEnd = mobileHtml.lastIndexOf("  loadShot();");
  assert.ok(shotStart >= 0 && shotEnd > shotStart);
  assert.ok(visibleStart >= 0 && visibleEnd > visibleStart);

  const handlers = { document: {}, window: {} };
  const images = [];
  class FakeImage {
    set src(value) {
      this._src = value;
      images.push(this);
    }
    get src() { return this._src; }
  }
  const shotClasses = new Set();
  const SHOT = {
    src: "",
    classList: {
      add: (name) => shotClasses.add(name),
      remove: (name) => shotClasses.delete(name),
    },
  };
  const timers = [];
  const cleared = [];
  const RealDate = Date;
  let now = 1000;
  function FakeDate(...args) { return new RealDate(...args); }
  FakeDate.prototype = RealDate.prototype;
  FakeDate.now = () => now++;
  const stamp = { textContent: "" };
  const context = {
    SHOT_W: 640,
    SHOT_Q: 60,
    SHOT_GAP: 800,
    SHOT,
    $: (id) => id === "stamp" ? stamp : { style: {}, textContent: "" },
    setErr: () => {},
    Date: FakeDate,
    Image: FakeImage,
    setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    clearTimeout: (id) => cleared.push(id),
    document: {
      hidden: false,
      addEventListener: (name, fn) => { handlers.document[name] = fn; },
    },
    window: {
      addEventListener: (name, fn) => { handlers.window[name] = fn; },
    },
  };
  vm.createContext(context);
  vm.runInContext(mobileHtml.slice(shotStart, shotEnd) + "\n" + mobileHtml.slice(visibleStart, visibleEnd), context);
  context.loadShot();
  assert.equal(images.length, 1);
  assert.equal(SHOT.src, "");

  context.document.hidden = true;
  handlers.document.visibilitychange();
  assert.ok(cleared.length >= 1);

  context.document.hidden = false;
  handlers.document.visibilitychange();
  assert.equal(images.length, 2);

  images[0].onload();
  assert.equal(SHOT.src, "");
  assert.equal(timers.length, 0);

  images[1].onload();
  assert.match(SHOT.src, /^\/api\/snapshot\?w=640&q=60&t=/);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 800);
});
