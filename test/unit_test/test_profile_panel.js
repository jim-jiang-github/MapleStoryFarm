const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function setup(respond, thresholdRespond) {
  const elements = new Map();
  function makeElement() {
    const classes = new Set();
    return {
      value: "",
      textContent: "",
      listeners: {},
      children: [],
      attributes: {},
      hidden: false,
      classList: {
        add: (value) => classes.add(value),
        remove: (value) => classes.delete(value),
        contains: (value) => classes.has(value),
      },
      addEventListener(name, handler) { this.listeners[name] = handler; },
      replaceChildren(...children) { this.children = children; },
      appendChild(child) { this.children.push(child); },
      setAttribute(name, value) { this.attributes[name] = value; },
      contains(target) { return this === target || this.children.includes(target); },
      focus() {},
    };
  }
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, makeElement());
    }
    return elements.get(id);
  }
  element("profileMenu").hidden = true;
  const messages = [];
  const openedTemplates = [];
  const thresholdRequests = [];
  const transport = async (url, options) => {
    if (url.endsWith("/char-threshold")) {
      thresholdRequests.push([url, options]);
      return thresholdRespond ? thresholdRespond(url, options) : response({ ok: true, thresh: 0.8 });
    }
    return respond(url, options);
  };
  let refreshed = 0;
  const document = {
    getElementById: element,
    createElement: makeElement,
    addEventListener() {},
    body: element("body"),
  };
  const context = {
    document,
    window: { addEventListener() {} },
    fetch: transport,
    prompt: () => "new",
  };
  vm.createContext(context);
  vm.runInContext(
    fs.readFileSync(path.join(__dirname, "..", "..", "webui", "static", "profiles.js"), "utf8"),
    context,
  );
  const panel = context.createProfilePanel({
    api: context.createProfileApi(transport),
    toast: (...args) => messages.push(args),
    refreshCharAfterProfile: async () => { refreshed++; },
    openProfileTemplate: (...args) => openedTemplates.push(args),
  });
  return { element, messages, panel, openedTemplates, thresholdRequests, refreshed: () => refreshed };
}

const profiles = {
  selected: "default",
  active: "default",
  profiles: [{ id: "default", name: "Default" }, { id: "other", name: "Other" }],
};
const response = (data, ok = true) => ({ ok, status: ok ? 200 : 409, json: async () => data });
const flush = () => new Promise((resolve) => setImmediate(resolve));

test("switching updates selection and refreshes character state", async () => {
  const requests = [];
  const ui = setup(async (url, options) => {
    requests.push([url, options]);
    return response(url.endsWith("/select")
      ? { ...profiles, selected: "other", active: "other", stopped: [] }
      : profiles);
  });
  await flush();
  const other = ui.element("profileList").children[1].children[0].children[0];
  await other.listeners.click();
  assert.equal(requests[1][0], "/api/profiles/select");
  assert.equal(JSON.parse(requests[1][1].body).id, "other");
  assert.equal(ui.element("profileSelectedName").textContent, "Other");
  assert.match(ui.element("profileAvatar").children[1].src, /\/api\/profiles\/other\/template\.png/);
  assert.equal(ui.refreshed(), 1);
  assert.equal(ui.element("profileBusy").classList.contains("show"), false);
});

test("avatar displays the selected name image and falls back when missing", async () => {
  const ui = setup(async () => response(profiles));
  await flush();
  const [fallback, image] = ui.element("profileAvatar").children;
  assert.equal(fallback.textContent, "D");
  assert.match(image.src, /\/api\/profiles\/default\/template\.png/);
  assert.equal(image.hidden, true);
  image.listeners.load();
  assert.equal(image.hidden, false);
  assert.equal(fallback.hidden, true);
  image.listeners.error();
  assert.equal(image.hidden, true);
  assert.equal(fallback.hidden, false);
});

test("failed switch restores the selection and clears the busy overlay", async () => {
  const ui = setup(async (url) => url.endsWith("/select")
    ? response({ error: "failed" }, false)
    : response(profiles));
  await flush();
  const other = ui.element("profileList").children[1].children[0].children[0];
  await other.listeners.click();
  assert.equal(ui.element("profileSelectedName").textContent, "Default");
  assert.deepEqual(ui.messages.at(-1), ["failed", true]);
  assert.equal(ui.element("profileBusy").classList.contains("show"), false);
});

test("selected role reserves an empty action slot while other roles show delete", async () => {
  const requests = [];
  const ui = setup(async (url, options) => {
    requests.push([url, options]);
    return response(url.endsWith("/delete")
      ? { ...profiles, profiles: [profiles.profiles[0]], stopped: [] }
      : profiles);
  });
  await flush();
  const rows = ui.element("profileList").children;
  assert.equal(rows[0].children.length, 2);
  assert.equal(rows[0].children[1].children.length, 0);
  assert.equal(rows[1].children[1].children.length, 1);
  rows[1].children[1].children[0].listeners.click();
  assert.match(ui.element("profileDeleteDesc").textContent, /Other/);
  assert.equal(ui.element("profileConfirmBox").classList.contains("open"), true);
  assert.equal(requests.length, 1);
  await ui.element("profileDelOk").listeners.click();
  assert.equal(requests[1][0], "/api/profiles/delete");
  assert.equal(JSON.parse(requests[1][1].body).id, "other");
  assert.equal(ui.refreshed(), 1);
});

test("default role can be deleted when another role is selected", async () => {
  const requests = [];
  const selectedOther = { ...profiles, selected: "other", active: "other" };
  const ui = setup(async (url, options) => {
    requests.push([url, options]);
    if (url.endsWith("/delete")) {
      return response({ ...selectedOther, profiles: [profiles.profiles[1]], stopped: [] });
    }
    return response(selectedOther);
  });
  await flush();
  const rows = ui.element("profileList").children;
  assert.equal(rows[0].children.length, 2);
  assert.equal(rows[1].children.length, 2);
  assert.equal(rows[1].children[1].children.length, 0);
  rows[0].children[1].children[0].listeners.click();
  assert.equal(ui.element("profileConfirmBox").classList.contains("open"), true);
  assert.match(ui.element("profileDeleteDesc").textContent, /Default/);
  await ui.element("profileDelOk").listeners.click();
  assert.equal(requests.at(-1)[0], "/api/profiles/delete");
  assert.equal(JSON.parse(requests.at(-1)[1].body).id, "default");
});

test("resource pack import lives in the startup gate, not profile settings", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.equal(html.includes('id="resourceZip"'), false);
  assert.equal(html.includes('id="resourceImportBtn"'), false);
  assert.equal(html.includes('id="resourcePackInput"'), true);
  assert.equal(html.includes('id="resourceImportButton"'), true);
  assert.equal(html.includes("/api/resources/import"), true);
  assert.equal(html.includes('id="resourceImportProgress"'), true);
  assert.equal(html.includes('id="resourceImportFill"'), true);
  assert.equal(html.includes('id="resourceImportPercent"'), true);
  assert.equal(html.includes("/api/resources/import-progress"), true);
  assert.equal(html.includes("new XMLHttpRequest()"), true);
});

test("normal startup waits for the initialization request before checking restarts", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const chooseStart = html.indexOf("async function chooseMode");
  const pollStart = html.indexOf("async function poll()", chooseStart);
  const chooseMode = html.slice(chooseStart, html.indexOf("async function readLegacyStartupStatus", chooseStart));
  const poll = html.slice(pollStart, html.indexOf("for (const button of modeButtons)", pollStart));
  assert.ok(chooseStart >= 0 && pollStart > chooseStart);
  assert.ok(
    chooseMode.indexOf("switchBaseline = baseline || null") <
    chooseMode.indexOf('rawFetch("/api/launcher/start"'),
  );
  assert.match(poll, /if \(switchAwaitingResponse\)/);
  assert.ok(
    poll.indexOf("if (switchAwaitingResponse)") <
    poll.indexOf("backend.instance !== switchBaseline"),
  );
  assert.match(poll, /window\.location\.reload\(\)/);
});

test("cancel deletion does not change any profile", async () => {
  let requests = 0;
  const ui = setup(async () => { requests++; return response(profiles); });
  await flush();
  ui.element("profileList").children[1].children[1].children[0].listeners.click();
  ui.element("profileDelCancel").listeners.click();
  await ui.element("profileDelOk").listeners.click();
  assert.equal(requests, 1);
  assert.equal(ui.element("profileConfirmBox").classList.contains("open"), false);
});

test("each profile image opens its own manager without switching", async () => {
  const requests = [];
  const ui = setup(async (url) => { requests.push(url); return response(profiles); });
  await flush();
  const rows = ui.element("profileList").children;
  for (const [index, id, name] of [[0, "default", "Default"], [1, "other", "Other"]]) {
    const button = rows[index].children[0].children[1];
    assert.match(button.children[0].src, new RegExp("/api/profiles/" + id + "/template.png"));
    assert.equal(button.children[1].textContent, "⚠ 上传名字截图");
    button.children[0].listeners.load();
    assert.equal(button.children[0].hidden, false);
    assert.equal(button.children[1].hidden, true);
    button.listeners.click();
    assert.deepEqual(ui.openedTemplates.at(-1), [id, name]);
    button.children[0].listeners.error();
    assert.equal(button.children[0].hidden, true);
    assert.equal(button.children[1].hidden, false);
  }
  assert.deepEqual(requests, ["/api/profiles"]);
});

test("each role loads and saves its own recognition accuracy without switching", async () => {
  const requests = [];
  const ui = setup(async (url) => { requests.push(url); return response(profiles); },
    async (url, options) => {
      if (options && options.method === "POST") return response({ ok: true, thresh: JSON.parse(options.body).thresh });
      return response({ ok: true, thresh: url.includes("/other/") ? 0.72 : 0.88 });
    });
  await flush();
  const rows = ui.element("profileList").children;
  const defaultSlider = rows[0].children[0].children[2].children[1];
  const otherSlider = rows[1].children[0].children[2].children[1];
  assert.equal(defaultSlider.value, "0.88");
  assert.equal(otherSlider.value, "0.72");
  otherSlider.value = "0.75";
  otherSlider.listeners.input();
  assert.equal(rows[1].children[0].children[2].children[2].textContent, "0.75");
  otherSlider.listeners.change();
  await flush();
  const [url, options] = ui.thresholdRequests.at(-1);
  assert.equal(url, "/api/profiles/other/char-threshold");
  assert.equal(JSON.parse(options.body).thresh, 0.75);
  assert.deepEqual(requests, ["/api/profiles"]);
});

test("failed accuracy save restores the saved value and reports the error", async () => {
  const ui = setup(async () => response(profiles), async (url, options) => {
    if (options && options.method === "POST") return response({ ok: false, msg: "denied" }, false);
    return response({ ok: true, thresh: 0.8 });
  });
  await flush();
  const slider = ui.element("profileList").children[1].children[0].children[2].children[1];
  slider.value = "0.65";
  slider.listeners.change();
  await flush();
  assert.equal(slider.value, "0.80");
  assert.equal(slider.disabled, false);
  assert.match(ui.messages.at(-1)[0], /denied/);
});

function setupTemplateDialog() {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) {
      const classes = new Set();
      elements.set(id, {
        textContent: "", hidden: false, listeners: {},
        classList: {
          add: (value) => classes.add(value),
          remove: (value) => classes.delete(value),
          contains: (value) => classes.has(value),
        },
        addEventListener(name, callback) { this.listeners[name] = callback; },
        focus() {},
      });
    }
    return elements.get(id);
  }
  const calls = [];
  const messages = [];
  const context = {
    $: element,
    document: { addEventListener() {} },
    fileToDataURL: async () => "image-data",
    postJSON: async (url) => { calls.push(["POST", url]); return { ok: true, size: [20, 10] }; },
    fetch: async (url, options) => {
      calls.push([options.method, url]);
      return response({ ok: true });
    },
    toast: (...message) => messages.push(message),
    profilePanel: { refresh: async () => {} },
    refreshChar: async () => {},
    confirm: () => true,
  };
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const start = html.indexOf("  let charBusy = false;");
  const end = html.indexOf("  function renderBars(", start);
  assert.ok(start >= 0 && end > start);
  vm.createContext(context);
  vm.runInContext(html.slice(start, end), context);
  return { context, element, calls, messages };
}

test("template dialog targets the selected role and cancel resets it", async () => {
  const ui = setupTemplateDialog();
  ui.context.openProfileTemplate("other", "Other");
  await ui.context.useCharImage({ type: "image/png" });
  assert.deepEqual(ui.calls[0], ["POST", "/api/profiles/other/template"]);
  ui.context.openProfileTemplate("other", "Other");
  ui.context.closePaste();
  ui.context.postJSON = async (url) => {
    ui.calls.push(["POST", url]);
    return { ok: true, size: [20, 10], score: 0.9, thresh: 0.8, scale: 1 };
  };
  await ui.context.useCharImage({ type: "image/png" });
  assert.deepEqual(ui.calls[1], ["POST", "/api/char/upload"]);
});

test("template deletion uses the selected role and surfaces errors", async () => {
  const ui = setupTemplateDialog();
  ui.context.openProfileTemplate("default", "Default");
  await ui.element("pasteDelete").listeners.click();
  assert.deepEqual(ui.calls[0], ["DELETE", "/api/profiles/default/template"]);
  ui.context.openProfileTemplate("other", "Other");
  ui.context.fetch = async () => response({ ok: false, msg: "denied" }, false);
  await ui.element("pasteDelete").listeners.click();
  assert.match(ui.messages.at(-1)[0], /denied/);
  assert.equal(ui.element("pasteBox").classList.contains("open"), true);
});

test("failed image upload keeps the target dialog open", async () => {
  const ui = setupTemplateDialog();
  ui.context.openProfileTemplate("other", "Other");
  ui.context.postJSON = async () => { throw new Error("upload failed"); };
  await ui.context.useCharImage({ type: "image/png" });
  assert.match(ui.messages.at(-1)[0], /upload failed/);
  assert.equal(ui.element("pasteBox").classList.contains("open"), true);
  ui.context.confirm = () => false;
  await ui.element("pasteDelete").listeners.click();
  assert.equal(ui.calls.length, 0);
});

test("low-score active template requires confirmation before retrying", async () => {
  const ui = setupTemplateDialog();
  const requests = [];
  ui.context.openProfileTemplate("default", "Default");
  ui.context.postJSON = async (url, body) => {
    requests.push([url, body]);
    if (!body.force) {
      const error = new Error("low score");
      error.data = { need_force: true, score: 0.3, thresh: 0.8 };
      throw error;
    }
    return { ok: true, size: [20, 10], score: 0.3, thresh: 0.8, scale: 1 };
  };
  ui.context.confirm = () => false;
  await ui.context.useCharImage({ type: "image/png" });
  assert.equal(requests.length, 1);
  assert.equal(ui.element("pasteBox").classList.contains("open"), true);
  ui.context.confirm = () => true;
  await ui.context.useCharImage({ type: "image/png" });
  assert.equal(requests.length, 3);
  assert.equal(requests[2][0], "/api/profiles/default/template");
  assert.equal(requests[2][1].force, true);
});


test("mode switch progress advances using its own recorded duration", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const match = html.match(/function switchProgress\(elapsed\) \{[\s\S]*?\n  \}/);
  assert.ok(match, "startup HTML should define switchProgress");
  const context = {
    SWITCH_START_PERCENT: 12,
    SWITCH_END_PERCENT: 94,
    switchExpectedMs: 40000,
  };
  const progress = vm.runInNewContext(match[0] + "\nswitchProgress;", context);
  assert.equal(progress(0), 12);
  assert.equal(progress(20000), 53);
  assert.equal(progress(40000), 94);
  assert.equal(progress(120000), 94);
  assert.match(html, /SWITCH_HISTORY_KEY = "webuiModeSwitchDurationsV1"/);
  assert.match(html, /const switchHistory = readHistory\(SWITCH_HISTORY_KEY\)/);
  assert.match(html, /switchHistory\[switchHistory\.length - 1\]/);
  assert.match(html, /lastProgress = SWITCH_START_PERCENT/);
  assert.match(html, /paint\(switchValue, startingMessage, startingNote\)/);
  assert.match(html, /switchProgressTimer = setInterval\(paintSelectedModeProgress, 100\)/);
  assert.match(html, /function paintSelectedModeProgress\(\)/);
});

test("skill dock spells out its label", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#skillDockTrigger \{\s*width:48px;[^}]*white-space:nowrap;/);
  assert.match(html, />技能<small id="skillDockCount">/);
  assert.doesNotMatch(html, />技<small id="skillDockCount">/);
});

test("single-monster slowdown belongs to each skill", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.doesNotMatch(html, /id="singleSlowBtn"/);
  assert.doesNotMatch(html, /id="singleSlowMs"/);
  assert.match(html, /class="skcd skslow"/);
  assert.match(html, /single_slow: false, single_slow_ms: 600/);
  assert.match(html, /at\(\)\.single_slow = !at\(\)\.single_slow/);
});

test("buff dock uses the shared close button and spells out its label", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#skillModal \.sm-close,\r?\n\s*#buffModal \.sm-close/);
  assert.match(html, />Buff<small id="buffDockCount">/);
  assert.doesNotMatch(html, />B<small id="buffDockCount">/);
});

test("shortcut dock is left of Buff and owns the action key settings", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const keyDockAt = html.indexOf('<div id="keyDock"');
  const buffDockAt = html.indexOf('<div id="buffDock"');
  assert.ok(keyDockAt >= 0 && buffDockAt > keyDockAt, "shortcut dock should precede Buff");
  assert.match(html, /#keyDock \{\s*position:absolute; right:120px; bottom:8px;/);
  assert.match(html, /#buffDock \{\s*position:absolute; right:64px; bottom:8px;/);
  assert.equal((html.match(/id="pickKey"/g) || []).length, 1);
  assert.equal((html.match(/id="jumpKey"/g) || []).length, 1);
  const keyDock = html.slice(keyDockAt, buffDockAt);
  assert.match(keyDock, /id="pickKey"/);
  assert.match(keyDock, /id="jumpKey"/);
  assert.match(keyDock, /拾取间隔固定 200ms/);
});

test("terrain annotation switch is visible when navigation is available", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const at = html.indexOf('<span class="k">寻路 / 地形标注</span>');
  assert.ok(at >= 0);
  const rowStart = html.lastIndexOf("<div", at);
  const rowEnd = html.indexOf("</div>", at);
  const row = html.slice(rowStart, rowEnd);
  assert.match(row, /class="row conf nav-only"/);
  assert.doesNotMatch(row, /hidden/);
  assert.match(row, /id="navSwitch"/);
  assert.match(html, /body\.nav-off \.nav-only \{ display:none !important; \}/);
});

test("model list can be refreshed after model folders change", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const detectRoute = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "web", "routes", "detect.py"), "utf8");
  assert.match(html, /id="modelRefreshBtn"/);
  assert.match(html, /modelRefreshBtn\.addEventListener\("click", \(\) => loadModels\(true\)\)/);
  assert.match(detectRoute, /detector\.refresh_models\(force=True\)/);
});

test("lie settings are a separate dock with profile-scoped counters", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#detDock \{\s*position:absolute; right:252px; bottom:8px;/);
  assert.match(html, /#lieDock \{\s*position:absolute; right:186px; bottom:8px;/);
  assert.match(html, /<div id="lieDock">/);
  assert.match(html, /id="lieRunDot"/);
  assert.match(html, /id="lieSuccessCount"/);
  assert.match(html, /id="lieFailCount"/);
  assert.match(html, /class="lie-release-hint"[^>]*>（按 ESC 释放鼠标）/);
  assert.match(html, /<button id="lieDockBtn"[^>]*>测谎<span id="lieDockBadges">[\s\S]*?id="lieSuccessCount"[\s\S]*?id="lieFailCount"[\s\S]*?<\/span><\/button>/);
  assert.match(html, /#lieDockBadges \{[^}]*right:-6px[^}]*display:inline-flex[^}]*gap:3px[^}]*\}/);
  assert.match(html, /#lieSuccessBadge \{ background:#16a34a; \}/);
  assert.match(html, /#lieFailBadge \{ background:#dc2626; \}/);
  assert.match(html, /body\.phone-preview #tile #lieDock/);
  assert.doesNotMatch(html, /class="lie-counts"/);
  assert.doesNotMatch(html, /lie-state-row/);
  assert.doesNotMatch(html, /class="lie-hint"/);
  assert.doesNotMatch(html, /id="lieManual"/);
  assert.doesNotMatch(html, /id="lieStat"/);
  assert.doesNotMatch(html, /id="lieDebug"/);
});

test("minimap setup uses one point and exposes a refresh button", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /id="hudRefreshBtn"/);
  assert.match(html, /startMmCal\("navpoint"\)/);
  assert.match(html, /\/api\/maptool\/detect_hud_box/);
  assert.match(html, /点选小地图位置/);
  assert.doesNotMatch(html, /选择「框选小地图区域」/);
});

test("only-monster filtering is fixed on and the duplicated FPS row is gone", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const detector = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "vision", "detector.py"), "utf8");
  const route = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "web", "routes", "detect.py"), "utf8");
  assert.doesNotMatch(html, /id="onlyMobSwitch"/);
  assert.doesNotMatch(html, /只识别怪物/);
  assert.doesNotMatch(html, /id="detFpsActual"/);
  assert.doesNotMatch(html, /<span class="k">YOLO实际帧率<\/span>/);
  assert.match(html, /<option value="15" selected>15 帧\/秒<\/option>/);
  assert.match(detector, /"only_mob": True,/);
  assert.match(detector, /"only_mob": True}/);
  assert.match(route, /detector\.det_state\["only_mob"\] = True/);
});
