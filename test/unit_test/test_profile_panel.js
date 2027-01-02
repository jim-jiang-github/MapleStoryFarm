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

test("embedded profile list stays visible while roles are switched", async () => {
  const ui = setup(async (url) => response(url.endsWith("/select")
    ? { ...profiles, selected: "other", active: "other", stopped: [] }
    : profiles));
  await flush();
  ui.panel.setMenuAttached(true);
  assert.equal(ui.element("profileMenu").hidden, false);
  const other = ui.element("profileList").children[1].children[0].children[0];
  await other.listeners.click();
  assert.equal(ui.element("profileMenu").hidden, false);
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

test("optional navigation pack can be imported after the basic pack", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /id="startupOptionalNav"/);
  assert.match(html, /id="startupOptionalNavButton"[^>]*>导入寻路包<\/button>/);
  assert.match(html, /latestResourceStatus\?\.mapdata\?\.navigation_maps/);
  assert.match(html, /optionalNavPanel\.hidden = !\(resourcesReady && navigationMaps === 0\)/);
  assert.equal(html.includes('optionalNavButton.addEventListener("click", openNavigationPicker)'), true);
  assert.equal(html.includes('resourcePackInput.addEventListener("change", handleResourcePackPicked)'), true);
  assert.equal(html.includes('resourcePackInput.addEventListener("cancel"'), true);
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

test("startup device screen appears first and selects the input mode automatically", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.equal(html.includes('id="deviceStage"'), true);
  assert.equal(html.includes('M2.5 6.2 4.8 8.4 9.4 3.7'), true);
  assert.equal(html.includes("const AUTO_SPLASH_MS = 1200"), true);
  assert.equal(html.includes("async function startAutoChoice()"), true);
  assert.equal(
    html.includes('chooseMode(device.available ? "normal" : "admin", { automatic: true })'),
    true,
  );
  assert.equal(html.includes("自动启动不会请求管理员权限"), false);
  assert.equal(html.includes('rawFetch("/api/launcher/input-device"'), true);
  assert.equal(html.includes("waitForStartupBlocker()"), true);
  assert.equal(html.includes("if (!startupInputBlocked()) finish();"), true);
  assert.equal(html.includes("function openNavigationPicker()"), true);
  assert.equal(html.includes("function finishNavigationPicker(selected)"), true);
  assert.equal(html.includes("maybeFinishAfterImport();"), true);
  assert.equal(html.includes("const end = startupInputBlocked() ? 100 : SWITCH_END_PERCENT"), true);
  assert.equal(html.includes("function startupBlockText()"), true);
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
    startupInputBlocked: () => false,
  };
  const progress = vm.runInNewContext(match[0] + "\nswitchProgress;", context);
  assert.equal(progress(0), 12);
  assert.equal(progress(20000), 53);
  assert.equal(progress(40000), 94);
  assert.equal(progress(120000), 94);
  context.startupInputBlocked = () => true;
  assert.equal(progress(20000), 56);
  assert.equal(progress(40000), 100);
  assert.equal(progress(120000), 100);
  assert.match(html, /SWITCH_HISTORY_KEY = "webuiModeSwitchDurationsV1"/);
  assert.match(html, /const switchHistory = readHistory\(SWITCH_HISTORY_KEY\)/);
  assert.match(html, /switchHistory\[switchHistory\.length - 1\]/);
  assert.match(html, /lastProgress = SWITCH_START_PERCENT/);
  assert.match(html, /paint\(switchValue, startingMessage, startingNote\)/);
  assert.match(html, /switchProgressTimer = setInterval\(paintSelectedModeProgress, 100\)/);
  assert.match(html, /function paintSelectedModeProgress\(\)/);
});

test("minimap controls align left and mobile shows the recognized map name", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.equal(html.includes("#mmZoomTools { justify-content: flex-start; align-items: center; }"), true);
  assert.equal(html.includes('id="mmZoomMapName"'), true);
  assert.equal(html.includes(".mm-zoom-map-name { display: inline-block; }"), true);
  assert.equal(html.includes("body.phone-preview .mm-zoom-map-name { display: inline-block; }"), true);
  assert.equal(html.includes('zoomMapName.textContent = cfg.map_id ? "地图：" + mapName : "地图：未识别"'), true);
});

test("map matching runs automatically after the app is ready", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.equal(html.includes("async function tryStartupMapMatch()"), true);
  assert.equal(html.includes('document.body.classList.contains("app-ready")'), true);
  assert.equal(html.includes("capture.window_found || !capture.frame_ready"), true);
  assert.equal(html.includes("const matched = await window.refreshHudArea(true);"), true);
  assert.equal(html.includes("async function refreshHudArea(silent = false)"), true);
  assert.equal(html.includes("window.mmAutoMatch = async (silent = false, prematched = null)"), true);
  assert.equal(html.includes("setInterval(tryStartupMapMatch, 2500)"), true);
});

test("reloading the same service resumes the preview without the startup overlay", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.equal(html.includes('const RESUME_KEY = "webuiEnteredInstanceV1"'), true);
  assert.equal(html.includes('document.body.classList.add("startup-resume-pending")'), true);
  assert.equal(html.includes("body.startup-resume-pending #startupLoading"), true);
  assert.equal(html.includes("function finishResume()"), true);
  assert.equal(html.includes("function cancelResume()"), true);
  assert.equal(html.includes("window.__msfResumeFromReload = reloading;"), true);
  assert.equal(html.includes("resumeSaved && backend.instance === resumeSaved.instance"), true);
  assert.equal(html.includes("let resumeSnapshotPending = window.__msfResumeSnapshot === true;"), true);
  assert.equal(html.includes('view.src = "/api/frame.jpg?t=" + Date.now();'), true);
});

test("skill dock is an icon-only crossed-swords button", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#skillDockTrigger \{\s*width:52px;[^}]*white-space:nowrap;/);
  assert.match(html, /id="skillDockTrigger"[^>]*aria-label="技能：悬停展开技能列表"[^>]*>[\s\S]*?href="#ico-skill"[\s\S]*?<small id="skillDockCount">/);
  assert.doesNotMatch(html, />技能<small id="skillDockCount">/);
});

test("single-monster slowdown belongs to each skill", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.doesNotMatch(html, /id="singleSlowBtn"/);
  assert.doesNotMatch(html, /id="singleSlowMs"/);
  assert.match(html, /class="skcd skslow"/);
  assert.match(html, /single_slow: false, single_slow_ms: 600/);
  assert.match(html, /at\(\)\.single_slow = !at\(\)\.single_slow/);
});

test("each skill has an enable/disable toggle", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const brain = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "bot", "brain.py"), "utf8");
  assert.match(html, /toggle\.className = "switch skdock-toggle"/);
  assert.match(html, /class="skdock-enable" data-slot=/);
  assert.match(html, /skillsNow\[slot\]\.enabled = input\.checked/);
  assert.doesNotMatch(html, /class="switch skswitch"/);
  assert.doesNotMatch(html, /class="skpick"/);
  assert.doesNotMatch(html, /class="sktag"/);
  assert.match(html, /enabled: s\.enabled !== false/);
  assert.match(brain, /not sk\.get\("enabled", True\)/);
});

test("buff dock uses the shared close button and a shield-up icon", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#skillModal \.sm-close,\r?\n\s*#buffModal \.sm-close/);
  assert.match(html, /<symbol id="ico-buff"[^>]*>[\s\S]*?M12 16V9[\s\S]*?<\/symbol>/);
  assert.match(html, /id="buffDockTrigger"[^>]*aria-label="Buff：悬停展开 Buff 列表"[^>]*>[\s\S]*?href="#ico-buff"[\s\S]*?<small id="buffDockCount">/);
  assert.doesNotMatch(html, />Buff<small id="buffDockCount">/);
});

test("shortcut dock is left of Buff and owns the action key settings", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const keyDockAt = html.indexOf('<div id="keyDock"');
  const buffDockAt = html.indexOf('<div id="buffDock"');
  assert.ok(keyDockAt >= 0 && buffDockAt > keyDockAt, "shortcut dock should precede Buff");
  assert.match(html, /#keyDock \{\s*position:absolute; right:128px; bottom:8px;/);
  assert.match(html, /#buffDock \{\s*position:absolute; right:68px; bottom:8px;/);
  assert.equal((html.match(/id="pickKey"/g) || []).length, 1);
  assert.equal((html.match(/id="jumpKey"/g) || []).length, 1);
  assert.equal((html.match(/id="partyKey"/g) || []).length, 1);
  assert.equal((html.match(/id="allChatKey"/g) || []).length, 1);
  assert.equal((html.match(/id="abilityKey"/g) || []).length, 1);
  const keyDock = html.slice(keyDockAt, buffDockAt);
  assert.equal((keyDock.match(/class="shortcut-group"/g) || []).length, 5);
  const pickupStart = keyDock.indexOf('aria-label="拾取设置"');
  const pickup = keyDock.slice(pickupStart, keyDock.indexOf('</section>', pickupStart));
  assert.match(pickup, /id="pickKey"/);
  assert.match(pickup, /id="pickDetectSwitch"/);
  assert.match(pickup, /class="shortcut-label">有掉落宝物才拾取<\/span>/);
  assert.match(pickup, /只有 YOLO 识别到掉落的宝物/);
  assert.match(pickup, /人物走到其上方或旁边时才拾取/);
  assert.match(pickup, /拾取间隔固定 200ms/);
  const jumpStart = keyDock.indexOf('aria-label="跳跃设置"');
  const jump = keyDock.slice(jumpStart, keyDock.indexOf('</section>', jumpStart));
  assert.match(jump, /id="jumpKey"[^>]*data-cfg="jump_key"[^>]*data-def="AltLeft"/);
  assert.doesNotMatch(jump, /id="pickDetectSwitch"/);
  const partyStart = keyDock.indexOf('aria-label="组队设置"');
  const party = keyDock.slice(partyStart, keyDock.indexOf('</section>', partyStart));
  assert.match(party, /id="partyKey"[^>]*data-cfg="party_key"[^>]*data-def="KeyP"/);
  assert.doesNotMatch(party, /id="pickDetectSwitch"/);
  const allChatStart = keyDock.indexOf('aria-label="对所有人说话设置"');
  const allChat = keyDock.slice(allChatStart, keyDock.indexOf('</section>', allChatStart));
  assert.match(allChat, /class="shortcut-group-title">对所有人说话<\/span>/);
  assert.match(allChat, /id="allChatKey"[^>]*data-cfg="all_chat_key"[^>]*data-def="KeyT"/);
  const abilityStart = keyDock.indexOf('aria-label="能力面板设置"');
  const ability = keyDock.slice(abilityStart, keyDock.indexOf('</section>', abilityStart));
  assert.match(ability, /id="abilityKey"[^>]*data-cfg="ability_key"[^>]*data-def="KeyS"/);
  assert.match(ability, /移动速度和跳跃力/);
  assert.doesNotMatch(html, /#keyPopover \.shortcut-row/);
  assert.doesNotMatch(html, /#keyPopover \.shortcut-note/);
  const groupStyle = html.match(/#keyPopover \.shortcut-group \{([^}]*)\}/);
  assert.ok(groupStyle);
  assert.match(groupStyle[1], /background:#f7f6f5/);
  assert.doesNotMatch(groupStyle[1], /border(?:-(?:top|bottom|left|right))?\s*:/);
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
  assert.match(html, /#detDock \{\s*position:absolute; right:248px; bottom:8px;/);
  assert.match(html, /#lieDock \{\s*position:absolute; right:188px; bottom:8px;/);
  assert.match(html, /<div id="lieDock">/);
  assert.match(html, /id="lieRunDot"/);
  assert.match(html, /id="lieSuccessCount"/);
  assert.match(html, /id="lieFailCount"/);
  assert.match(html, /class="lie-release-hint"[^>]*>（按 Ctrl\+Alt\+F12 释放鼠标/);
  assert.match(html, /<button id="lieDockBtn"[^>]*aria-label="测谎"[^>]*>[\s\S]*?href="#ico-lie"[\s\S]*?<span id="lieDockBadges">[\s\S]*?id="lieSuccessCount"[\s\S]*?id="lieFailCount"[\s\S]*?<\/span><\/button>/);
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

test("mobile preview shows lie success and failure counts at lower right", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /\.lie-mobile-hud \{[\s\S]*?position: absolute; right: 8px; bottom: 8px;[\s\S]*?background: rgba\(12,10,9,\.62\)/);
  assert.match(html, /\.lie-mobile-hud \.ok \{ color: #22c55e; \}/);
  assert.match(html, /\.lie-mobile-hud \.bad \{ color: #ef4444; \}/);
  assert.match(html, /#lieMobileHud \{ display: flex; \}/);
  assert.match(html, /body\.phone-preview #lieMobileHud \{ display: flex; \}/);
  assert.match(html, /id="lieMobileSuccess">0<\/span>[\s\S]*?id="lieMobileFail">0<\/span>/);
  assert.match(html, /lieMobileSuccess\.textContent = successText/);
  assert.match(html, /lieMobileFail\.textContent = failureText/);
});

test("minimap setup is automatic without a manual refresh command", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.doesNotMatch(html, /id="hudRefreshBtn"|id="hudQuickRefreshBtn"|act: "hudrefresh"/);
  assert.match(html, /\/api\/mm\/detect_hud_box/);
  assert.doesNotMatch(html, /点选小地图位置/);
  assert.doesNotMatch(html, /startMmCal\("navpoint"\)/);
  assert.doesNotMatch(html, /选择「框选小地图区域」/);
});

test("black-screen status hint is gone", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.doesNotMatch(html, /id="barBlackStat"/);
  assert.doesNotMatch(html, /bar-black-stat/);
  assert.doesNotMatch(html, /黑屏中 · 血量保持上次读数/);
  assert.doesNotMatch(html, /renderBlackState/);
});

test("only-monster filtering is fixed on and the duplicated FPS row is gone", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const detector = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "vision", "detector.py"), "utf8");
  const route = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "web", "routes", "detect.py"), "utf8");
  assert.doesNotMatch(html, /id="onlyMobSwitch"/);
  assert.doesNotMatch(html, /只识别怪物/);
  assert.doesNotMatch(html, /id="detFpsActual"/);
  assert.doesNotMatch(html, /<span class="k">YOLO实际<\/span>/);
  assert.equal((html.match(/<span class="k">YOLO识别帧率<\/span>/g) || []).length, 2);
  assert.equal((html.match(/<span class="k">游戏画面录制帧率<\/span>/g) || []).length, 2);
  assert.equal((html.match(/<span class="k">WebUI渲染帧率<\/span>/g) || []).length, 2);
  const fpsBadgeSource = html.slice(
    html.indexOf('class="fpsbadge"'),
    html.indexOf("</button>", html.indexOf('class="fpsbadge"')),
  );
  assert.match(fpsBadgeSource, /id="capFps"[\s\S]*id="detLiveFps"[\s\S]*id="pushFps"/);
  const fpsSettingsSource = html.slice(
    html.lastIndexOf('<span class="k">游戏画面录制帧率</span>', html.indexOf('id="modelSel"')),
    html.indexOf('id="modelSel"'),
  );
  assert.match(fpsSettingsSource, /id="captureFpsSel"[\s\S]*id="fpsSel"[\s\S]*id="streamFpsSel"/);
  const detectionBody = html.slice(
    html.indexOf('data-cap="识别"'),
    html.indexOf('id="lieDock"'),
  );
  assert.match(
    detectionBody,
    /id="captureSourceSel"[\s\S]*id="captureFpsSel"[\s\S]*id="fpsSel"[\s\S]*id="streamFpsSel"[\s\S]*id="modelSel"[\s\S]*id="yoloDetectSwitch"/,
  );
  assert.match(html, /<option value="15" selected>15 帧\/秒<\/option>/);
  assert.match(detector, /"only_mob": True,/);
  assert.match(detector, /"only_mob": True}/);
  assert.match(route, /detector\.det_state\["only_mob"\] = True/);
});

test("output fps selects are capped by the capture fps", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const screenPy = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "capture", "screen.py"), "utf8");
  const statusPy = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "web", "routes", "status.py"), "utf8");
  const detectorPy = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "vision", "detector.py"), "utf8");
  const helper = html.match(/function syncOutputFpsLimit\(select, captureLimit\) \{[\s\S]*?\r?\n  \}/);
  assert.ok(helper, "capture fps helper should exist");
  const sync = vm.runInNewContext(`${helper[0]}; syncOutputFpsLimit`);
  const makeSelect = (values, selected) => ({
    options: values.map((value) => ({ value: String(value), disabled: false })),
    value: String(selected),
  });
  const yolo = makeSelect([30, 20, 15, 12, 10, 8, 5], 20);
  sync(yolo, 15);
  assert.deepEqual(yolo.options.filter((option) => option.disabled).map((option) => Number(option.value)), [30, 20]);
  assert.equal(yolo.value, "15");
  const stream = makeSelect([60, 50, 40, 30, 25, 20, 15, 12, 10, 8, 5], 30);
  sync(stream, 8);
  assert.deepEqual(stream.options.filter((option) => option.disabled).map((option) => Number(option.value)), [60, 50, 40, 30, 25, 20, 15, 12, 10]);
  assert.equal(stream.value, "8");
  assert.doesNotMatch(html, /<option value="0">不限（跑满）<\/option>/);
  assert.match(html, /旧配置的 0 回落到有效档位/);
  assert.match(detectorPy, /return DET_FPS_DEFAULT if DET_FPS_DEFAULT > 0 else 15/);
  assert.match(screenPy, /self\.stream_fps_limit = min\(self\.stream_fps_limit, val\)/);
  assert.match(screenPy, /val = min\(val, int\(self\.target_fps\)\)/);
  assert.match(html, /streamFpsSel\.value = String\(s\.stream_fps_limit\);\s+syncOutputFpsLimits\(Number\(captureFpsSel\.value\)\)/);
  assert.match(statusPy, /detector\.clamp_max_fps_to_capture\(cfg\["capture_fps_limit"\]\)/);
});

test("picture eye button is compact and FPS button keeps its collapsed shape", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /#bgBtn \{[^}]*width: 26px; height: 26px; padding: 0;[^}]*border-radius: 50%;/);
  assert.match(html, /#fpsBadge\.collapsed \{[^}]*width: 26px; min-width: 26px; height: 26px;/);
  assert.match(html, /#fpsBadge\.collapsed \{[^}]*border-radius: 999px;/);
});

test("packaged builds hide debug mode and debug panel sits below the console", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  assert.match(html, /backend\.debug_available/);
  assert.match(html, /debugButton\.hidden = !debugModeAvailable \|\| isMobileStartupView\(\)/);
  assert.match(html, /mode === "debug" && \(!debugModeAvailable \|\| isMobileStartupView\(\)\)/);
  assert.match(html, /function isMobileStartupView\(\) \{[\s\S]*?startupNarrow\.matches[\s\S]*?userAgentData\.mobile[\s\S]*?Android\.\*Mobile\|iPhone\|iPod/);
  assert.match(html, /\.startup-mode\[hidden\] \{ display:none; \}/);
  assert.match(html, /id="startupDebugBtn"[^>]*>进入调试模式<\/button>/);
  assert.match(html, /chooseMode\("debug", \{ allowInterrupt: true \}\)/);
  assert.match(html, /id="enterDebugBtn"[^>]*hidden[^>]*>调试模式<\/button>/);
  assert.match(html, /postJSON\("\/api\/launcher\/start", \{ mode: "debug" \}\)/);
  const note = html.indexOf('<p class="note">');
  const debugPanel = html.indexOf('id="debugToolsPanel"');
  const navPanel = html.indexOf('id="navPanel"');
  assert.ok(note > 0 && debugPanel > note && debugPanel < navPanel);
});

test("minimap player position is projected onto the preview as a yellow cross", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const match = html.match(/function drawMiniWorldCross\(\) \{[\s\S]*?\n  \}/);
  assert.ok(match, "preview should define the minimap world-position cross");

  const strokes = [];
  let strokePath = [];
  const mctx = {
    save() {}, restore() {},
    beginPath() { strokePath = []; },
    moveTo(x, y) { strokePath.push([x, y]); },
    lineTo(x, y) { strokePath.push([x, y]); },
    stroke() {
      strokes.push({ color: this.strokeStyle, width: this.lineWidth, path: strokePath.slice() });
    },
  };
  const context = {
    window: {
      navHudBoxNorm: [0, 0, 1, 1],
      miniWorldMark: {
        world: [500, 300],
        cam_M: [[1, 0, 0], [0, 1, 10]],
      },
    },
    frameSize: () => [1000, 500],
    L: { ox: 100, oy: 20, w: 500, h: 250 },
    mctx,
  };
  vm.runInNewContext(`${match[0]}; drawMiniWorldCross();`, context);

  assert.equal(strokes.length, 2);
  assert.equal(strokes[0].color, "rgba(15,23,42,.8)");
  assert.equal(strokes[1].color, "#fbbf24");
  assert.deepEqual(strokes[1].path, [
    [341, 156], [359, 174],
    [341, 174], [359, 156],
  ]);

  // 定位管线实际返回的是相机左上角 [x, y]，也要能正常换算。
  strokes.length = 0;
  context.window.miniWorldMark = {
    world: [500, 300],
    cam_M: [0, 10],
  };
  vm.runInNewContext(`${match[0]}; drawMiniWorldCross();`, context);
  assert.equal(strokes.length, 2);
  assert.deepEqual(strokes[1].path, [
    [341, 156], [359, 174],
    [341, 174], [359, 156],
  ]);

  strokes.length = 0;
  context.window.navHudBoxNorm = null;
  vm.runInNewContext(`${match[0]}; drawMiniWorldCross();`, context);
  assert.equal(strokes.length, 0, "removing the minimap should also hide the cross");
});

test("minimap preview polling supplies world coordinates and camera transform", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");
  const debuggerPy = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "navui", "debugger.py"), "utf8",
  );
  assert.match(html, /function setMiniWorldMark\(world, camM, redraw = true\)/);
  assert.match(html, /setMiniWorldMark\(\s*d\.ok \? d\.world : null, d\.ok \? d\.cam_M : null, false\)/);
  assert.match(html, /pollAt - lastMiniPoll < 66/);
  assert.match(html, /setInterval\(pollMiniDot, 50\)/);
  assert.match(debuggerPy, /world = info\.get\("mini_world"\)/);
  assert.match(debuggerPy, /cam_M = info\.get\("cam_M"\)/);
  assert.match(debuggerPy, /cam_M = last_st\.get\("view_M"\)/);
  assert.match(debuggerPy, /"cam_M": cam_M/);
  assert.doesNotMatch(debuggerPy, /cv2\.drawMarker\(out, q, \(255, 0, 0\)/);
  assert.doesNotMatch(debuggerPy, /cv2\.drawMarker\(out, mq, \(0, 255, 255\)/);
});

test("zoomed minimap picks use the original frame size for world projection", () => {
  const html = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "index.html"), "utf8",
  );
  const debuggerPy = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "navui", "debugger.py"), "utf8",
  );
  const match = html.match(/function minimapWorldFromNorm\(point\) \{[\s\S]*?\n  \}/);
  assert.ok(match, "desktop page should define minimapWorldFromNorm");

  const context = {
    window: {
      miniWorldMark: {
        cam_M: [[2, 0, 100], [0, 4, 200]],
      },
      lastMiniViewFullNorm: [0.1, 0.2, 0.5, 0.6],
      // 兼容尚未重启的旧后端：它不返回 frame_size，仍可从统计接口取得整帧尺寸。
      lastClientSize: [1366, 768],
    },
    // 放大码流时页面显示的是一张更小的裁剪图。
    frameSize: () => [250, 120],
  };
  const result = vm.runInNewContext(
    `${match[0]}; minimapWorldFromNorm({x: 0.3, y: 0.4})`, context,
  );
  assert.ok(Math.abs(result[0] - 1466) < 1e-6);
  assert.ok(Math.abs(result[1] - 1736) < 1e-6);

  context.window.lastMiniFrameSize = [1000, 500];
  context.window.lastMiniViewFullNorm = [0.1, 0.2, 0.9, 0.8];
  context.window.lastMiniAnchor = {
    dot: [0.1, 0.2],
    world: [100, 200],
    cam_M: [[1, 0, 0], [0, 1, 0]],
    hud_box: [0, 0, 1000, 500],
    canvas: [100, 50],
    win: [0, 0],
  };
  const anchored = vm.runInNewContext(
    `${match[0]}; minimapWorldFromNorm({x: 0.5, y: 0.5})`, context,
  );
  assert.ok(Math.abs(anchored[0] - 600) < 1e-6);
  assert.ok(Math.abs(anchored[1] - 450) < 1e-6);

  assert.match(html, /window\.lastMiniFrameSize = \[Number\(d\.frame_size\[0\]\)/);
  assert.match(debuggerPy, /"frame_size": frame_size/);
  assert.match(
    html,
    /if \(window\.mmZoomOn === true\) \{[\s\S]{0,260}?window\.navGoalAppPick === true \|\| window\.farmCyclePickGoal === true\) return;/,
  );
});
