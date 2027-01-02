const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

test("navigation control is visible and unfinished controls remain hidden", () => {
  assert.match(html, /body\.phone-preview #navToggle \{ display: none !important; \}/);
  assert.doesNotMatch(html, /const lockIds = \["navToggle"/);
  assert.match(html, /<div id="dbgDock"\s+hidden>/);
  assert.match(html, /<div class="row conf nav-only">\s*<span class="k">寻路 \/ 地形标注<\/span>/);
  assert.match(html, /<div class="row conf nav-only" hidden>\s*<span class="k">标注校准<\/span>/);
});

test("navigation panel reuses the main preview instead of rendering its own maps", () => {
  const navHtml = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "navdbg.html"), "utf8");
  assert.doesNotMatch(navHtml, /id="shot"/);
  assert.doesNotMatch(navHtml, /id="hudminiimg"/);
  assert.doesNotMatch(navHtml, /nextFrame()/);
  assert.match(navHtml, /btnStep/);
  assert.match(html, /previewMask\?\.addEventListener\("click"/);
  assert.match(html, /fetch\("\/api\/navdbg\/goal"/);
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
    document: { getElementById: (id) => id === "exportBtn" ? button : null },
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
  context.window.unlockPreviewOn = true;
  url = context.streamURL();
  assert.match(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]bg=1(&|$)/);
  assert.doesNotMatch(url, /[?&]nav=1(&|$)/);
  context.window.unlockPreviewOn = false;
  context.window.mmZoomOn = true;
  context.window.mmZoomBox = [0.1, 0.2, 0.5, 0.6];
  url = context.streamURL();
  assert.match(url, /[?&]raw=1(&|$)/);
  assert.match(url, /[?&]crop=0\.100000,0\.200000,0\.500000,0\.600000(&|$)/);
  assert.match(url, /[?&]bg=1(&|$)/);
  assert.doesNotMatch(url, /[?&]raw_bars=1(&|$)/);
  assert.doesNotMatch(url, /[?&]bars=1(&|$)/);
  assert.doesNotMatch(url, /[?&]nav=1(&|$)/);
  context.window.mmZoomOn = false;
  context.window.mmZoomBox = null;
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

test("active navigation requests terrain on mobile and is removed when disabled", () => {
  const wantSource = html.slice(
    html.indexOf("  function wantStreamW()"),
    html.indexOf("  let curStreamW = 0;"),
  );
  const streamSource = html.slice(
    html.indexOf("  function streamURL()"),
    html.indexOf("  /* 「导出调试包」"),
  );
  const context = {
    mobilePreview: { matches: true },
    showGame: true,
    curStreamW: 0,
    window: {
      mmCalOn: false, navEnabled: true, navAnnotReady: true,
      navPathActive: true,
    },
    overlayOn: true,
    Date,
  };
  vm.createContext(context);
  vm.runInContext(wantSource + streamSource, context);
  assert.match(context.streamURL(), /[?&]nav=1(&|$)/);
  context.window.navEnabled = false;
  assert.doesNotMatch(context.streamURL(), /[?&]nav=1(&|$)/);
});

test("active navigation refreshes promptly so its overlay clears on completion", () => {
  assert.match(html, /window\.navPathActive = !navOff && \(d\?\.auto_run === true/);
  assert.match(html, /setTimeout\(refreshSetupLoop, window\.navPathActive \? 500 : 5000\)/);
});

test("picture toggle is icon-only, top-left, and switch state is preserved", () => {
  const preview = html.slice(
    html.indexOf('<img id="view"'),
    html.indexOf('<div id="profileDock">'),
  );
  assert.match(preview, /id="bgBtn"/);
  assert.match(preview, /id="fpsBadge"/);
  assert.equal((html.match(/id="bgBtn"/g) || []).length, 1);
  assert.doesNotMatch(html, /id="bgBtnLabel"/);
  assert.match(preview, /class="eye-off"/);
  assert.match(html, /#bgBtn\s*\{[^}]*width:\s*26px;[^}]*height:\s*26px;[^}]*border-radius:\s*50%/s);
  assert.match(html, /#bgBtn\s*\{[^}]*left:\s*8px[^}]*top:\s*8px/s);
  assert.match(html, /\.fpsbadge\s*\{[^}]*right:\s*8px[^}]*top:\s*50%/s);

  const source = html.slice(
    html.indexOf('  /* 「画面」按钮'),
    html.indexOf('  /* 只有一条路：MJPEG'),
  );
  let handler;
  const attrs = {};
  const storage = {};
  const updates = [];
  const button = {
    title: "",
    classList: { toggle: (name, value) => updates.push([name, value]) },
    setAttribute: (name, value) => { attrs[name] = value; },
    addEventListener: (_, fn) => { handler = fn; },
  };
  const context = {
    document: { getElementById: () => button },
    localStorage: { setItem: (key, value) => { storage[key] = value; } },
    showGame: false,
    refresh: (force) => updates.push(["refresh", force]),
    toast: () => {},
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  assert.equal(attrs["aria-pressed"], "false");
  assert.equal(attrs["aria-label"], "显示游戏画面");
  handler();
  assert.equal(attrs["aria-pressed"], "true");
  assert.equal(attrs["aria-label"], "隐藏游戏画面");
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
  const handlers = {};
  const badge = {
    classList: { toggle: () => (collapsed = !collapsed) },
    setAttribute: (key, value) => { attrs[key] = value; },
    addEventListener: (type, fn) => { handlers[type] = fn; },
  };
  const mobilePreview = { matches: true };
  const context = { $: () => badge, mobilePreview };
  vm.createContext(context);
  vm.runInContext(source, context);
  handlers.click({ currentTarget: badge });
  assert.equal(attrs["aria-expanded"], "false");
  assert.equal(attrs["aria-label"], "展开帧率信息");
  handlers.click({ currentTarget: badge });
  assert.equal(attrs["aria-expanded"], "true");
  assert.equal(attrs["aria-label"], "收起帧率信息");
  mobilePreview.matches = false;
  handlers.click({ currentTarget: badge });
  assert.equal(collapsed, true);
  assert.equal(attrs["aria-expanded"], "false");
  assert.equal(attrs["aria-label"], "展开帧率信息");
});

test("frame rate panel starts collapsed before the user opens it", () => {
  const source = html.slice(
    html.indexOf("  function syncFpsDefaultCollapsed()"),
    html.indexOf('  $("fpsBadge").addEventListener("click"'),
  );
  const toggles = [];
  const attrs = {};
  const badge = {
    classList: { toggle: (name, value) => toggles.push([name, value]) },
    setAttribute: (key, value) => { attrs[key] = value; },
  };
  const context = {
    $: () => badge,
    mobilePreview: { matches: false },
    narrowPreview: { addEventListener: () => {} },
    refresh: () => {},
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  assert.deepEqual(toggles, [["collapsed", true]]);
  assert.equal(attrs["aria-expanded"], "false");
  assert.equal(attrs["aria-label"], "展开帧率信息");
});

test("phone preview places picture and FPS controls together on the right", () => {
  const controls = html.slice(
    html.indexOf('<div class="preview-controls">'),
    html.indexOf('<div class="lie-mobile-hud"'),
  );
  assert.ok(controls.indexOf('id="bgBtn"') >= 0);
  assert.ok(controls.indexOf('id="navFloatingStop"') >= 0);
  assert.ok(controls.indexOf('id="navFloatingStop"') < controls.indexOf('id="bgBtn"'));
  assert.ok(controls.indexOf('id="fpsBadge"') > controls.indexOf('id="bgBtn"'));
  assert.ok(controls.indexOf('id="phonePadToggle"') > controls.indexOf('id="fpsBadge"'));
  const fpsStart = controls.indexOf('id="fpsBadge"');
  const fpsEnd = controls.indexOf("</button>", fpsStart);
  assert.doesNotMatch(controls.slice(fpsStart, fpsEnd), /phonePadToggle/);
  assert.match(html, /\.preview-controls \{[\s\S]*?display:\s*flex;[\s\S]*?right:\s*8px;[\s\S]*?top:\s*50%;[\s\S]*?flex-direction:\s*column;[\s\S]*?align-items:\s*flex-end/);
  assert.match(html, /\.preview-controls > #bgBtn,[\s\S]*?\.preview-controls > #phonePadToggle,\s*\.preview-controls > #navFloatingStop \{\s*position:\s*static; left:\s*auto; right:\s*auto; top:\s*auto; transform:\s*none;/);
  assert.match(html, /body\.phone-preview \.preview-controls \{[\s\S]*?position:\s*absolute;\s*right:\s*8px;\s*top:\s*50%;[\s\S]*?flex-direction:\s*column;[\s\S]*?align-items:\s*flex-end/);
});

test("compact desktop widths keep the settings beside the status panel", () => {
  assert.match(html, /\.low \{ display: flex; gap: 14px; align-items: flex-start; \}/);
  assert.doesNotMatch(html, /@media \(min-width: 861px\)/);
  assert.match(html, /body\.desktop-scaled \.wrap \{\s*width: var\(--desktop-base\); max-width: none;\s*zoom: var\(--desktop-scale\);/);
  assert.match(html, /body\.mobile-layout \.low \{ flex-direction: column; align-items: stretch; \}/);
  assert.match(html, /body\.mobile-layout \.bars \{ flex: 0 0 auto; width: 100%; \}/);
  assert.match(html, /content="width=device-width, initial-scale=1, viewport-fit=cover"/);
  assert.match(html, /body\.mobile-layout:fullscreen/);
  assert.match(html, /function requestPhoneFullscreen\(\)/);
  assert.match(html, /function refreshOnWidthChange\(\)[\s\S]*?if \(streamKey\(\) !== lastStreamKey\) refresh\(true\);/);
  assert.match(html, /narrowPreview\.addEventListener\("change", refreshOnWidthChange\);/);
  assert.match(html, /\/api\/stream\/profile/);
  assert.match(html, /window\.streamClientId = window\.streamClientId \|\|/);
  assert.match(html, /landscapePhone\.addEventListener\("change", syncPhoneStreamProfile\)/);
  assert.match(html, /手机横屏触控 -> CH9329F 鼠标/);
  assert.match(html, /\/ws\/phone-control/);
  assert.match(html, /const MOVE_INTERVAL_MS = 16;/);
  assert.match(html, /id="phoneRemoteCursor"/);
  assert.match(html, /#phoneRemoteCursor\.blocked path \{ fill: #f59e0b; \}/);
  assert.match(html, /remote_cursor=0/);
  assert.match(html, /type: "cursor_sync"/);
  assert.match(html, /function predictRemoteCursor\(dx, dy\)/);
  assert.match(html, /const payload = \{ type: "tap", button \};/);
  assert.match(html, /const payload = \{ type: "move_rel", dx: delta\.dx, dy: delta\.dy \};/);
  assert.match(html, /fallbackPost\("\/api\/phone-control\/move-rel", payload\)/);
  assert.match(html, /fallbackPost\("\/api\/phone-control\/tap", payload\)/);
  assert.match(html, /const button = pending\.count === 2 \? "right" : "left";/);
  assert.match(html, /if \(mobilePreview\.matches && landscapePhone\.matches\s+&& !document\.body\.classList\.contains\("phone-pad-hidden"\)\) return;/);
  assert.match(html, /body\.mobile-layout \{ padding: 8px 10px 16px; align-items: flex-start; \}/);
  assert.match(html, /@media \(orientation: landscape\) \{\s*body\.phone-preview #exportBtn \{ display: none !important; \}/);
  assert.match(html, /body\.phone-preview #lieMobileHud \{ display: none !important; \}/);
  assert.match(html, /body\.mobile-layout\.phone-preview #tile \{\s*touch-action: none;/);
});

test("mobile layout and popups stay inside phone notch safe areas", () => {
  assert.match(html, /--safe-top: env\(safe-area-inset-top, 0px\)/);
  assert.match(html, /padding-top: calc\(8px \+ var\(--safe-top\)\)/);
  assert.match(html,
    /body\.app-loading #startupLoading \{\s*padding: calc\(14px \+ var\(--safe-top\)\)[\s\S]*?align-items:start;/);
  assert.match(html,
    /body\.mobile-layout \.wrap \{[\s\S]*?width: 100%; max-width: none; height: 100%;/);
  assert.match(html,
    /body\.mobile-layout \{[\s\S]*?padding: 0; background: #000;/);
  assert.match(html,
    /body\.mobile-layout\.phone-preview \.preview-controls \{[\s\S]*?right: calc\(8px \+ var\(--safe-right\)\)/);
  assert.match(html, /const frame = safeViewportFrame\(12\);/);
  assert.match(html, /const frame = safeViewportFrame\(8\);/);

  const start = html.indexOf("  function safeAreaInsets()");
  const end = html.indexOf("  /* 桌面按 960px", start);
  assert.ok(start >= 0 && end > start);
  const values = {
    "--safe-top": "0px", "--safe-right": "44px",
    "--safe-bottom": "21px", "--safe-left": "44px",
  };
  const context = {
    window: { innerWidth: 844, innerHeight: 390 },
    document: { documentElement: {} },
    getComputedStyle: () => ({ getPropertyValue: (name) => values[name] || "" }),
  };
  vm.createContext(context);
  vm.runInContext(html.slice(start, end), context);
  assert.deepEqual(JSON.parse(JSON.stringify(context.safeViewportFrame(8))), {
    left: 52, top: 8, right: 792, bottom: 361, width: 740, height: 353,
  });
});

test("phone landscape switches to the fast stream profile without reconnecting MJPEG", async () => {
  const wantSource = html.slice(
    html.indexOf("  function wantStreamW()"),
    html.indexOf("  let curStreamW = 0;"),
  );
  const streamSource = html.slice(
    html.indexOf("  function streamURL()"),
    html.indexOf("  /* 「导出调试包」"),
  );
  const fetched = [];
  const mobilePreview = { matches: true };
  const landscapePhone = { matches: false };
  const context = {
    mobilePreview,
    landscapePhone,
    showGame: true,
    curStreamW: 0,
    overlayOn: true,
    window: {
      streamClientId: "phone12345678",
      mmCalOn: false,
      navEnabled: false,
      navAnnotReady: false,
    },
    fetch: async (url, options) => { fetched.push({ url, options }); return { ok: true }; },
    Date,
  };
  vm.createContext(context);
  vm.runInContext(wantSource + streamSource, context);

  const portrait = context.streamURL().replace(/&t=\d+/, "");
  landscapePhone.matches = true;
  const landscape = context.streamURL().replace(/&t=\d+/, "");
  assert.equal(landscape, portrait);
  assert.match(landscape, /[?&]w=1366(&|$)/);
  assert.match(landscape, /[?&]q=90(&|$)/);
  assert.match(landscape, /[?&]client=phone12345678(&|$)/);

  await context.syncPhoneStreamProfile();
  assert.equal(fetched.length, 1);
  assert.equal(fetched[0].url, "/api/stream/profile");
  assert.equal(fetched[0].options.keepalive, undefined);
  assert.deepEqual(JSON.parse(fetched[0].options.body), {
    client: "phone12345678",
    fast: true,
    portrait_h: 720,
  });

  landscapePhone.matches = false;
  await context.syncPhoneStreamProfile();
  assert.deepEqual(JSON.parse(fetched[1].options.body), {
    client: "phone12345678",
    fast: false,
    portrait_h: 720,
  });
});

test("phone portrait quality can be chosen from the quality app popup", () => {
  assert.match(html, /id="qualityRow"/);
  assert.match(html, /id="phoneQualityPicks"/);
  assert.match(html, /button class="mini" type="button" data-h="360">省流 360p<\/button>/);
  assert.match(html, /button class="mini" type="button" data-h="540">标准 540p<\/button>/);
  assert.match(html, /button class="mini" type="button" data-h="720">高清 720p<\/button>/);
  assert.match(html, /\{ id: "quality", label: "画质", icon: "#ico-quality", blocks: \["qualityRow"\], status: "qualityStat" \}/);
  assert.match(html, /localStorage\.setItem\("mobilePortraitHeight"/);
  assert.match(html, /portrait_h: window\.mobilePortraitHeight \|\| 720/);
});

test("phone mouse prefers unreliable WebRTC data channel and keeps WebSocket fallback", () => {
  assert.match(html, /globalThis\.RTCPeerConnection/);
  assert.match(html, /createDataChannel\("phone-move", \{\s*ordered: false,\s*maxRetransmits: 0,/);
  assert.match(html, /createDataChannel\("phone-control", \{\s*ordered: true,/);
  assert.match(html, /new ArrayBuffer\(12\)/);
  assert.match(html, /\/api\/phone-control\/webrtc\/offer/);
  assert.match(html, /function sendControlMessage/);
  assert.match(html, /if \(sendWebrtcMove\(\)\) return;/);
  assert.match(html, /return sendMessage\(message\);/);
});

test("phone landscape exposes a CH9329 joystick and jump/skill buttons", () => {
  assert.match(html, /id="phoneKeyPad" aria-label="手机键盘控制"/);
  assert.match(html, /id="phoneJoystick" class="phone-joystick"/);
  assert.match(html, /id="phoneJumpBtn"[^>]*>跳<\/button>/);
  assert.match(html, /id="phoneSkillBtn"[^>]*>攻击<\/button>/);
  assert.ok(html.indexOf('id="phoneSkillBtn"') < html.indexOf('id="phoneJumpBtn"'));
  assert.match(html, /id="phonePadToggle"[^>]*type="button"[^>]*aria-pressed="true"/);
  assert.match(html, /id="phoneKeyboardBtn"[^>]*aria-label="键盘输入"/);
  assert.match(html, /id="phoneKeyboardModal"[^>]*hidden/);
  assert.match(html, /body.phone-pad-hidden #phoneKeyPad { display: none !important; }/);
  assert.match(html, /body\.mobile-layout #phonePadToggle \{ display: inline-flex; \}/);
  assert.match(html, /id="phonePadToggle"[^>]*>\s*<svg/);
  assert.match(html, /\.phone-action \{[\s\S]*?flex: 0 0 auto; width: 58px; height: 58px;[\s\S]*?aspect-ratio: 1 \/ 1;[\s\S]*?border-radius: 999px;/);
  assert.match(html, /\.phone-action\.phone-skill \{[\s\S]*?width: 74px; height: 74px; min-width: 74px; max-width: 74px;/);
  assert.match(html, /#phoneKeyPad \{[\s\S]*?display: none; position: absolute; inset: 0; z-index: 66;/);
  assert.match(html, /body\.mobile-layout #phoneKeyPad \{ display: block; \}/);
  assert.match(html, /#potKeyPicker, #phoneKeyPad, #phoneKeyboardModal"\)\)/);
  assert.match(html, /function phoneJoystickKeys\(dx, dy, radius\)/);
  assert.match(html, /function updateJoystick[\s\S]*?phoneJoystickKeys\(dx, dy, maxTravel\)/);
  assert.match(html, /joystick\.addEventListener\("pointerdown"[\s\S]*?updateJoystick\(event\)/);
  assert.match(html, /\["jump", jumpBtn\],\s*\["skill", skillBtn\]/);
  assert.match(html, /pointerActions\.set\(event\.pointerId, action\)/);
  assert.match(html, /sendControlMessage\(\{ type: "keyboard", keys \}\)/);
  assert.match(html, /for \(const type of \["pointerup", "pointercancel", "lostpointercapture"\]\)/);
  assert.match(html, /window\.addEventListener\("blur",[\s\S]*?clearPhoneKeyState\(true\)/);
});

test("phone joystick maps offsets to keyboard direction keys", () => {
  const match = html.match(/  function phoneJoystickKeys\([\s\S]*?\n  \}/);
  assert.ok(match, "phoneJoystickKeys should exist");
  const keysFor = vm.runInNewContext(`(${match[0]})`);
  assert.deepEqual(Array.from(keysFor(0, 0, 40)), []);
  assert.deepEqual(Array.from(keysFor(10, 0, 40)), []);
  assert.deepEqual(Array.from(keysFor(-20, 0, 40)), ["left"]);
  assert.deepEqual(Array.from(keysFor(20, 0, 40)), ["right"]);
  assert.deepEqual(Array.from(keysFor(0, -20, 40)), ["up"]);
  assert.deepEqual(Array.from(keysFor(0, 20, 40)), ["down"]);
  assert.deepEqual(Array.from(keysFor(-20, -20, 40)), ["left", "up"]);
  assert.deepEqual(Array.from(keysFor(20, 20, 40)), ["right", "down"]);
});

test("mobile potion chips support iPhone-style delete and keep reset visible", () => {
  assert.match(html, /@keyframes pot-chip-jiggle/);
  assert.match(html, /body\.pot-delete-mode \.pot-chip \{\s*animation: pot-chip-jiggle \.22s linear infinite;/);
  assert.match(html, /body\.pot-delete-mode \.pot-chip \.chip-top \{ position: static; \}/);
  assert.match(html, /body\.pot-delete-mode \.pot-chip \.chip-remove \{[\s\S]*?top: -9px;[\s\S]*?right: auto;[\s\S]*?left: -9px;/);
  assert.doesNotMatch(html, /\.pot-add, \.potclear, \.chip-remove \{ display: none; \}/);
  assert.doesNotMatch(html, /body\.phone-preview \.pot-add, body\.phone-preview \.potclear/);
  assert.match(html, /const POT_LONG_PRESS_MS = 520;/);
  assert.match(html, /window\.setTimeout\(\(\) => \{[\s\S]*?setPotDeleteMode\(true\);[\s\S]*?POT_LONG_PRESS_MS\);/);
  assert.match(html, /if \(mobile && !potDeleteMode\) return;/);
  assert.match(html, /!potDeleteMode \|\| i === 0 \|\| g\.slots\.length <= 1/);
  assert.match(html, /if \(index <= 0 \|\| g\.slots\.length <= 1\) return;/);
  assert.match(html, /id="hpPotAdd"[\s\S]*?class="potclear"[\s\S]*?↺/);
  assert.match(html, /id="hpPotEditAdd" class="pot-edit-add"/);
  assert.match(html, /id="mpPotEditAdd" class="pot-edit-add"/);
  assert.match(html, /body\.pot-delete-mode \.pot-edit-add \{ display: flex; \}/);
  assert.match(html, /body\.pot-delete-mode \.pot-chips\.leave-add-space \{ right: 52px; \}/);
  assert.match(html, /g\.editAdd\.addEventListener\("click",[\s\S]*?addPotChip\(g, \(slot\) => \{[\s\S]*?openPotKeyPicker\(g, slot\);/);
  assert.match(html, /if \(potDeleteMode && slot\.group\) openPotKeyPicker\(slot\.group, slot\);/);
  assert.match(html, /id="potKeyPicker"/);
  assert.match(html, /const POT_KEY_PICKER_QUICK =/);
  assert.match(html, /function openPotKeyPicker\(g, slot\)/);
  assert.match(html, /slot\.set\(code\);\s*slot\.paint\(\);\s*slot\.commit\(\);/);
  assert.match(html, /<span class="bv"><\/span>/);
  assert.match(html, /txt\.textContent = "";/);
  assert.match(html, /id="onboardingRow" hidden/);
  assert.match(html, /id="reviveRow" hidden/);
  assert.match(html, /!\$\("onboardingRow"\)\.hidden/);
  assert.match(html, /!\$\("reviveRow"\)\.hidden/);
});

test("mobile status panel collapses to three lines and restores on outside tap or blur", () => {
  assert.match(html, /body\.mobile-bars-collapsed \.bars \{ gap: 6px; cursor: pointer; \}/);
  assert.match(html, /body\.mobile-bars-collapsed \.bar\.pot-bar \{\s*display: grid; grid-template-columns: 50px minmax\(44px, 1fr\) 44px;/);
  assert.match(html, /body\.mobile-bars-collapsed \.bar\.pot-bar \.pot-head \{ display: contents; \}/);
  assert.match(html, /body\.mobile-bars-collapsed \.bar\.pot-bar\.no-value \{\s*grid-template-columns: 50px minmax\(0, 1fr\);/);
  assert.match(html, /body\.mobile-bars-collapsed \.bar\[data-k="exp"\]\.no-value \{\s*grid-template-columns: 28px minmax\(0, 1fr\);/);
  assert.match(html, /\.bar\.no-value \.bv \{ display: none; \}/);
  assert.match(html, /\.bar\.pot-bar\.no-value \.pot-head \{\s*grid-template-columns: 50px minmax\(0, 1fr\) auto;/);
  assert.match(html, /class="bar pot-bar no-value" data-k="hp"/);
  assert.match(html, /class="bar no-value" data-k="exp"/);
  assert.match(html, /txt\.textContent = "";\s*el\.classList\.add\("no-value"\);/);
  assert.match(html, /body\.mobile-bars-collapsed \.bar\.pot-bar \.pot-chips,[\s\S]*?body\.mobile-bars-collapsed \.bar\.pot-bar \.pot-edit-add \{\s*display: none !important;/);
  assert.match(html, /body\.mobile-bars-collapsed \.pot-hint,[\s\S]*?body\.mobile-bars-collapsed \.trend \{\s*display: none !important;/);
  assert.match(html, /function setMobileBarsExpanded\(expanded, options = \{\}\)/);
  assert.match(html, /document\.body\.classList\.toggle\("mobile-bars-collapsed", !open\)/);
  assert.match(html, /barsBox\.addEventListener\("click", \(event\) => \{[\s\S]*?setMobileBarsExpanded\(true, \{ focus: true \}\);[\s\S]*?if \(!interactive\) setMobileBarsExpanded\(false\);/);
  assert.match(html, /barsBox\.addEventListener\("focusout", \(event\) => \{[\s\S]*?setMobileBarsExpanded\(false\);/);
  assert.match(html, /document\.addEventListener\("pointerdown", \(event\) => \{[\s\S]*?if \(barsBox\.contains\(event\.target\)\)[\s\S]*?setMobileBarsExpanded\(false\);/);
  assert.match(html, /window\.addEventListener\("blur", \(\) => \{[\s\S]*?setMobileBarsExpanded\(false\);/);
  assert.match(html, /narrowPreview\.addEventListener\("change", syncMobileBarsCollapse\);/);
});

test("mobile health bars and minimap marker survive brief HP detection gaps", () => {
  assert.match(html, /const MOBILE_HP_VISIBLE_GRACE_MS = 5000;/);
  assert.match(html, /lastBarValues = r\.display_values \|\| r\.values;/);
  assert.match(html, /renderBars\(hpActiveNow \? lastBarValues : null\);/);

  const source = html.slice(
    html.indexOf('  const overlayOn = true;'),
    html.indexOf('  /* 画面只有一条路'),
  );
  const classes = new Set(['no-hp']);
  const timers = new Map();
  let nextTimer = 1;
  const renders = [];
  const context = {
    mobilePreview: { matches: true },
    document: { body: { classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
    } } },
    window: { setTimeout: (fn, delay) => {
      const id = nextTimer++;
      timers.set(id, { fn, delay });
      return id;
    } },
    clearTimeout: (id) => timers.delete(id),
    renderBars: (vals) => renders.push(vals),
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  assert.equal(context.setGameDataVisible(true), undefined);
  assert.equal(classes.has('no-hp'), false);

  context.setGameDataVisible(false);
  assert.equal(classes.has('no-hp'), false);
  assert.equal(timers.size, 1);
  assert.equal([...timers.values()][0].delay, 5000);
  context.setGameDataVisible(false);
  assert.equal(timers.size, 1);
  context.setGameDataVisible(true);
  assert.equal(timers.size, 0);

  context.setGameDataVisible(false);
  assert.equal(timers.size, 1);
  [...timers.values()][0].fn();
  timers.clear();
  assert.equal(classes.has('no-hp'), true);
  assert.equal(renders.at(-1), null);

  context.mobilePreview.matches = false;
  context.setGameDataVisible(true);
  assert.equal(classes.has('no-hp'), false);
  context.setGameDataVisible(false);
  assert.equal(classes.has('no-hp'), true);
  assert.equal(timers.size, 0);
});

test("phone preview removes tool buttons and zooms the minimap on tap", () => {
  assert.doesNotMatch(html, /id="mobileTools"/);
  assert.doesNotMatch(html, /id="mobileRefreshHudBtn"/);
  assert.doesNotMatch(html, /id="mobileRangeBtn"/);
  assert.doesNotMatch(html, /id="mobileRangePanel"/);
  assert.match(html, /body\.phone-preview #tile #navHudMask\.ng-on \{ display:block; \}/);
  assert.match(html, /body\.phone-preview #tile #navHudMask \.nh-tag \{ display:none !important; \}/);
  assert.match(html, /body\.phone-preview #tile #navHudMask\.ng-on \.nh-box \{\s*pointer-events: auto; cursor: zoom-in;/);
  assert.match(html, /#navHudMask \.nh-box \{[\s\S]*?pointer-events:auto; cursor:zoom-in;/);
  assert.match(html, /body\.mm-zoom-on #tile #navHudMask,[\s\S]*?display: none !important;/);
  assert.match(html, /body\.mm-zoom-on #tile #detDock,[\s\S]*?body\.mm-zoom-on #tile #profileDock,[\s\S]*?body\.mm-zoom-on #tile #skillDock,[\s\S]*?body\.mm-zoom-on #tile #buffDock,[\s\S]*?body\.mm-zoom-on #tile #keyDock,[\s\S]*?body\.mm-zoom-on #tile #lieDock/);
  assert.match(html, /body\.mm-zoom-on \.preview-controls \{ display: none !important; \}/);
  assert.match(html, /hudBox\.addEventListener\("click",[\s\S]*?window\.setMmZoom\(window\.mmZoomOn !== true, box\)/);
  const hudClick = html.slice(
    html.indexOf('hudBox.addEventListener("click"'),
    html.indexOf("let lastNavState", html.indexOf('hudBox.addEventListener("click"')),
  );
  assert.doesNotMatch(hudClick, /mobilePreview|matchMedia|phone-preview/);

  const zoomSource = html.slice(
    html.indexOf("  function streamURL()"),
    html.indexOf("  /* 「导出调试包」"),
  );
  const toggles = [];
  const refreshes = [];
  const context = {
    window: { mmZoomOn: false, mmZoomBox: null },
    document: { body: { classList: {
      toggle: (name, on) => toggles.push([name, on]),
    } } },
    refresh: (force) => refreshes.push(force),
    Number,
    Date,
  };
  vm.createContext(context);
  vm.runInContext(zoomSource, context);
  context.setMmZoom(true, [0.1, 0.2, 0.5, 0.6]);
  assert.equal(context.window.mmZoomOn, true);
  assert.deepEqual(context.window.mmZoomBox, [0.1, 0.2, 0.5, 0.6]);
  assert.deepEqual(toggles, [["mm-zoom-on", true]]);
  assert.deepEqual(refreshes, [true]);

  context.setMmZoom(true, [0.1, 0.2, 0.5, 0.6]);
  assert.equal(refreshes.length, 1);
  context.setMmZoom(false);
  assert.equal(context.window.mmZoomOn, false);
  assert.equal(context.window.mmZoomBox, null);
  assert.deepEqual(toggles.at(-1), ["mm-zoom-on", false]);
  assert.equal(refreshes.length, 2);
});

test("zoomed minimap uses one mode toggle below the preview and defaults to range", () => {
  const tools = html.slice(
    html.indexOf('<div id="mmZoomTools"'),
    html.indexOf('<div class="low">'),
  );
  assert.match(tools, /id="mmZoomModeToggle" class="mm-zoom-toggle range"/);
  assert.match(tools, /id="mmZoomRangeToggle" type="checkbox" checked/);
  assert.match(tools, /id="mmZoomFixedLabel"[^>]*>定点挂机/);
  assert.match(tools, /id="mmZoomAreaLabel"[^>]*>范围挂机/);
  assert.doesNotMatch(tools, /mmZoomFixedBtn|mmZoomAreaBtn|hudQuickRefreshBtn|mmZoomRefreshBtn|刷新小地图/);
  assert.match(html, /#mmZoomTools \{[\s\S]*?display:\s*none;/);
  assert.match(html, /body\.mm-zoom-on #mmZoomTools \{ display: flex; \}/);
  assert.match(html, /body\.mm-zoom-area #tileWrap #maskLayer \{ display: block; pointer-events: auto; \}/);
  assert.doesNotMatch(html, /class="bot-params"|id="botModeSeg"|id="mmRangeRow"|id="inputNow"/);
});

test("normal minimap view has no manual refresh control", () => {
  const mask = html.slice(
    html.indexOf('<div id="navHudMask">'),
    html.indexOf('<div id="skillDock"'),
  );
  assert.match(mask, /<div class="nh-box"><\/div>\s*<div class="nh-view">/);
  assert.doesNotMatch(html, /id="hudQuickRefreshBtn"|id="hudRefreshBtn"|act: "hudrefresh"/);
  assert.doesNotMatch(html, /id="navGuide"|id="maskGuide"|ngStepClick|mgLater|nav-arrow\.png/);
});

test("preview picture controls fade while minimap refresh stays visible", () => {
  assert.match(html, /#tile #bgBtn,\s*#tile #fpsBadge,\s*#tile #phoneKeyboardBtn,\s*#tile #phonePadToggle,\s*#tile #navFloatingStop \{[\s\S]*?opacity: \.3;/);
  assert.match(html, /#tileWrap\.controls-awake #tile #bgBtn,[\s\S]*?#tileWrap\.controls-awake #tile #phonePadToggle,\s*#tileWrap\.controls-awake #tile #navFloatingStop \{ opacity: 1; \}/);
  assert.doesNotMatch(html, /#tile #bgBtn,\s*#tile #fpsBadge,\s*#tile #navHudMask \.nh-refresh/);

  const source = html.slice(
    html.indexOf("  let previewControlsWakeTimer = 0;"),
    html.indexOf('  const maskLayer = $("maskLayer");'),
  );
  const classes = new Set();
  const timers = [];
  let listener = null;
  const tileWrap = {
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
    },
    addEventListener: (event, fn) => {
      if (event === "pointerdown") listener = fn;
    },
  };
  const context = {
    window: { mmZoomOn: false },
    tileWrap,
    clearTimeout: () => {},
    setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  listener();
  assert.equal(classes.has("controls-awake"), true);
  assert.equal(timers.at(-1).ms, 3000);
  timers.at(-1).fn();
  assert.equal(classes.has("controls-awake"), false);
});

test("phone landscape hides unavailable-area masks outside range editing", () => {
  assert.match(html,
    /body\.mobile-layout\.phone-preview:not\(\.mobile-range-editing\):not\(\.mm-zoom-on\)\s+#tileWrap #maskLayer \{ display: none !important; \}/);
  assert.match(html,
    /body\.phone-preview\.bot-area-mode:not\(\.mobile-range-editing\):not\(\.mm-zoom-on\) #tileWrap #maskLayer/);
});

test("version watcher reloads when the service process is replaced", async () => {
  const start = html.indexOf("  let pageVer = null;");
  const source = html.slice(start, html.indexOf("\n  watchVersion();", start));
  const replies = [
    { ver: "same", instance: "old" },
    { ver: "same", instance: "old" },
    { ver: "same", instance: "new" },
  ];
  let reloads = 0;
  const context = {
    fetch: async () => ({ json: async () => replies.shift() }),
    location: { reload() { reloads += 1; } },
    setInterval() {},
  };
  vm.createContext(context);
  vm.runInContext(source, context);
  await context.watchVersion();
  await context.watchVersion();
  assert.equal(reloads, 0);
  await context.watchVersion();
  assert.equal(reloads, 1);
});

test("mobile hides the navigation panel and starts auto walk after a 1.5 second preview hold", () => {
  assert.match(html,
    /body\.phone-preview #navToggle, body\.phone-preview #navPanel \{ display: none !important; \}/);
  assert.doesNotMatch(html, /id="mobileNavHint"|长按画面或小地图/);
  assert.match(html, /id="navLongPress"[\s\S]*?id="navLongPressRing"[\s\S]*?id="navLongPressText"/);
  const source = html.slice(
    html.indexOf("  const NAV_LONG_PRESS_MS = 1500;"),
    html.indexOf("  let hudRefreshBusy = false;"));
  assert.match(source, /NAV_LONG_PRESS_MS = 1500/);
  assert.match(source, /paintNavLongPress\(elapsed\)/);
  assert.match(source, /elapsed >= NAV_LONG_PRESS_MS/);
  assert.match(source, /fetch\("\/api\/navdbg\/goal"/);
  assert.match(source, /body\.x = Math\.round\(nx \* state\.imageWidth\)/);
  assert.match(source, /body\.image_width = state\.imageWidth/);
  assert.match(source, /submitNavGoal\(done, !done\.previewOnly\)/);
  assert.match(source, /已设置目标，开始自动寻路/);
  assert.match(source, /landscapePhone\.matches[\s\S]*?phone-pad-hidden/);
  assert.match(source, /隐藏摇杆后长按画面触发自动寻路/);
  assert.match(source, /window\.startPhoneNavLongPress =/);
  assert.match(html, /const navOn = cfg\.nav_enabled === true;\s*window\.navEnabled = navOn;\s*const navSwitch = document\.getElementById\("navSwitch"\);\s*if \(navSwitch\) navSwitch\.checked = navOn;/);
  assert.match(html, /if \(!phonePadHidden\(\)\)[\s\S]*?sendMouseButton\(true, "left"\)/);
});

test("long press on the minimap sends world coordinates to navigation", () => {
  const source = html.slice(
    html.indexOf("  function minimapWorldFromNorm(point)"),
    html.indexOf("  let hudRefreshBusy = false;"));
  assert.match(source, /function minimapWorldFromNorm\(point\)/);
  assert.match(source, /body\.world_x = state\.worldGoal\[0\]/);
  assert.match(source, /body\.world_y = state\.worldGoal\[1\]/);
  assert.match(source, /const onMinimap = !previewHold/);
  assert.match(source, /worldGoal,\r?\n\s*previewOnly: previewHold/);
});

test("desktop preview also supports 1.5 second hold to auto walk", () => {
  const source = html.slice(
    html.indexOf("  const NAV_LONG_PRESS_MS = 1500;"),
    html.indexOf("  let hudRefreshBusy = false;"));
  assert.match(source, /const previewHold = desktop && event\.button === 2/);
  assert.match(source, /const desktop = !mobilePreview\.matches;/);
  assert.match(source, /mmRangeDrag \|\| mmRangeHit\(event\)/);
  assert.match(source, /window\.addEventListener\("pointermove"/);
  assert.match(source, /submitNavGoal\(done, !done\.previewOnly\)/);
  assert.match(source, /tileWrap\.addEventListener\("contextmenu"/);
  assert.match(source, /tileWrap\.addEventListener\("selectstart"/);
  assert.match(html, /body\.phone-preview #tileWrap \*?:not\(input\):not\(textarea\)/);
  assert.match(html, /id="view"[^>]*draggable="false"/);
});

test("desktop right-button hold previews the route without starting auto walk", () => {
  assert.match(html, /#navLongPress\.preview \.progress \{ stroke: #f59e0b; \}/);
  assert.match(html, /previewOnly: previewHold/);
  assert.match(html, /window\.navRoutePreviewContextUntil = Date\.now\(\) \+ 900/);
  assert.match(html, /submitNavGoal\(done, !done\.previewOnly\)/);
  assert.match(html, /data\.reachable !== true/);

  const sourceStart = html.indexOf(
    "  async function submitNavGoal(state, auto = true) {");
  const source = html.slice(
    sourceStart,
    html.indexOf("  tileWrap.addEventListener(\"pointerdown\"",
                 sourceStart));
  const calls = [];
  const toasts = [];
  let refreshed = 0;
  let goalOk = true;
  const context = {
    toast: (message, error) => toasts.push({ message, error: Boolean(error) }),
    refreshSetup: () => { refreshed++; },
    fetch: async (_url, options) => {
      calls.push(JSON.parse(options.body));
      return {
        ok: true,
        json: async () => (goalOk
          ? { ok: true, reachable: true }
          : { ok: false, reachable: false, err: "不可达：测试目标" }),
      };
    },
  };
  vm.createContext(context);
  vm.runInContext(source + "\nthis.__submitNavGoal = submitNavGoal;", context);
  const state = {
    viewRect: { left: 10, top: 20, width: 800, height: 600 },
    clientX: 410,
    clientY: 320,
    imageWidth: 1600,
    imageHeight: 1200,
    previewOnly: true,
  };
  return context.__submitNavGoal(state, false).then(() => {
    assert.deepEqual(calls, [{
      x: 800, y: 600, image_width: 1600, auto: false,
    }]);
    assert.equal(refreshed, 1);
    assert.deepEqual(toasts.at(-1), {
      message: "路线可达，已标出完整预规划路线", error: false,
    });
    goalOk = false;
    return context.__submitNavGoal(state, false);
  }).then(() => {
    assert.equal(calls.length, 2);
    assert.equal(calls[1].auto, false);
    assert.deepEqual(toasts.at(-1), {
      message: "不可达：测试目标", error: true,
    });
  });
});

test("minimap overlay is aligned to the rendered picture and its size is refreshed after stream switches", () => {
  assert.match(html, /\.mm-zoom-toggle \{[\s\S]*?min-height: 34px;[\s\S]*?border-radius: 8px;/);
  assert.match(html, /\.mm-zoom-toggle\.range #mmZoomAreaLabel \{ color: #0284c7; font-weight: 700; \}/);
  assert.match(html, /const navMask = \$\("navHudMask"\);\s*if \(navMask\) \{[\s\S]*?navMask\.style\.left = contentLeft \+ "px";[\s\S]*?navMask\.style\.height = h \+ "px";/);
  assert.match(html, /for \(const delay of \[120, 400, 1000, 2000\]\)/);
  assert.match(html, /zoomSeq !== window\.mmZoomSwitchSeq/);
});

test("zoomed minimap range bars use the crop's own coordinates and stay draggable", () => {
  const frameSource = html.slice(
    html.indexOf("  function mmMapBox()"),
    html.indexOf("  function mmZoneOfFrame(r)"),
  );
  const rangeSource = html.slice(
    html.indexOf("  function mmRangeBars()"),
    html.indexOf("  function finishMmRangeDrag"),
  );
  const context = {
    window: { mmZoomOn: true, navHudBoxNorm: [0.1, 0.2, 0.5, 0.6] },
    botCfgNow: { bot_mode: "area" },
    mmCfgNow: { zone: [0.2, 0, 0.8, 1] },
    mobileRangeEditing: false,
    mobileRangeDraft: null,
    L: { w: 400, h: 300, ox: 10, oy: 5 },
    X: (n) => 10 + n * 400,
    Y: (n) => 5 + n * 300,
    clamp01: (v) => Math.max(0, Math.min(1, v)),
  };
  vm.createContext(context);
  vm.runInContext(frameSource + rangeSource, context);

  assert.deepEqual(Array.from(context.mmFrameOfZone([0.2, 0, 0.8, 1])),
    [0.2, 0, 0.8, 1]);
  assert.equal(context.mmZoneX(0.4), 0.4);
  assert.deepEqual({ ...context.mmRangeBars() },
    { x1: 90, x2: 330, y1: 5, y2: 305 });
  assert.match(html, /const handleW = zoomed \? 48 : MM_HANDLE_W;/);
  assert.match(html, /const handleH = zoomed \? 26 : MM_HANDLE_H;/);
  assert.match(html, /const bottomPad = zoomArea \? MM_HANDLE_GAP \+ 26 \+ 8 : PAD;/);
  assert.match(html, /body\.mm-zoom-area #tileWrap \{ padding-bottom: 42px; \}/);
  assert.match(html, /const hitHalf = zoomed \? 36/);
  assert.match(html, /if \(typeof window !== "undefined" && window\.mmZoomOn === true\) \{\s*drawMmZoneLine\(\);\s*return;/);

  const drawSource = html.slice(
    html.indexOf("  function drawMmZoneLine()"),
    html.indexOf("  function drawPreviewZoneLine()"),
  );
  const calls = [];
  const drawContext = {
    window: { mmZoomOn: true },
    mctx: new Proxy({}, {
      get(target, prop) {
        return prop in target ? target[prop] : (...args) => calls.push([prop, ...args]);
      },
      set(target, prop, value) { target[prop] = value; return true; },
    }),
    MM_HANDLE_W: 18,
    MM_HANDLE_H: 10,
    MM_HANDLE_GAP: 7,
    mmAlertSide: null,
    mmAlertOn: false,
    mmRangeBars: () => ({ x1: 10, x2: 40, y1: 5, y2: 20 }),
  };
  vm.createContext(drawContext);
  vm.runInContext(drawSource, drawContext);
  drawContext.drawMmZoneLine();
  const handles = calls.filter((call) =>
    call[0] === "fillRect" && call[3] === 48 && call[4] === 26);
  assert.equal(handles.length, 2);
});

test("iPhone touch browsers collapse status lines by default and use a full-width landscape layout", () => {
  const helper = html.slice(
    html.indexOf("  function isTouchMobileBrowser()"),
    html.indexOf("  window.isTouchMobileBrowser = isTouchMobileBrowser;"),
  );
  const context = { navigator: {} };
  vm.createContext(context);
  vm.runInContext(helper, context);

  context.navigator = {
    userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
    maxTouchPoints: 1,
  };
  assert.equal(context.isTouchMobileBrowser(), true);
  context.navigator = {
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 CriOS/120.0.0.0 Safari/605.1.15",
    maxTouchPoints: 5,
  };
  assert.equal(context.isTouchMobileBrowser(), true);
  context.navigator = {
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0 Safari/537.36",
    maxTouchPoints: 0,
  };
  assert.equal(context.isTouchMobileBrowser(), false);

  assert.match(html, /body\.phone-preview:not\(\.mobile-bars-expanded\) \.pot-hint/);
  assert.match(html, /@media \(max-width: 1024px\) and \(max-height: 540px\) and \(orientation: landscape\)[\s\S]*?body\.mobile-layout \{[\s\S]*?position: fixed; inset: 0;[\s\S]*?overflow: hidden; overscroll-behavior: none; touch-action: none;/);
  assert.match(html, /@media \(max-width: 1024px\) and \(max-height: 540px\) and \(orientation: landscape\)[\s\S]*?body\.mobile-layout #tile \{\s*height: 100%; aspect-ratio: auto; border-radius: 0;\s*\}/);
  assert.match(html, /body\.mobile-layout \.low,\s*body\.mobile-layout \.note,\s*body\.mobile-layout \.debug-tools,/);
  assert.match(html, /body\.mobile-layout \.bars \{ flex: 0 0 auto; width: 100%; \}/);

  // potKeyPicker 在折叠逻辑之前初始化，避免首次同步折叠态时触发 TDZ 报错中断主脚本。
  assert.ok(html.indexOf('const potKeyPicker = $("potKeyPicker");')
    < html.indexOf("  function setMobileBarsExpanded("));
  assert.equal((html.match(/const potKeyPicker = \$\("potKeyPicker"\);/g) || []).length, 1);
});

test("app icons stay visible, bot toggles directly, and other app details open in a popup", () => {
  assert.match(html, /<div class="app-grid" id="appGrid" aria-label="功能入口"><\/div>/);
  assert.match(html, /<div class="app-panes" id="appPanes"><\/div>/);
  assert.match(html, /#tile #detDock, #tile #lieDock, #tile #skillDock, #tile #keyDock,\s*#tile #buffDock, #tile #profileDock, #tile #customKeyDock,\s*#tile #botModeDock \{ display: none !important; \}/);
  assert.match(html, /\.app-pane #detDockPanel, \.app-pane #lieDockPanel \{[\s\S]*?opacity: 1; visibility: visible;/);
  assert.match(html, /\.app-pane #skillPopover, \.app-pane #keyPopover, \.app-pane #buffPopover,\s*\.app-pane #botModePopover \{[\s\S]*?display: flex;/);
  assert.match(html, /\.app-icon:hover \.app-tile::after, \.app-icon\.active \.app-tile::after \{[\s\S]*?linear-gradient\(135deg, #38bdf8, #a855f7 50%, #f97316\)/);
  assert.match(html, /\.app-tile \{\s*width: 36px; height: 36px; border-radius: 10px;/);
  assert.match(html, /\.app-tile svg \{\s*width: 18px; height: 18px;/);
  assert.match(html, /\.app-badge \{\s*position: absolute; top: -4px; right: -4px;/);
  assert.match(html, /\{ id: "bot", label: "挂机", icon: "#ico-bot", direct: true \}/);
  assert.match(html, /\{ id: "mode", label: "打怪模式", icon: "#ico-mode", blocks: \["botModeDock"\] \}/);
  assert.doesNotMatch(html, /id="botToggle"|id="botWrap"|blocks: \["actions"\]/);
  assert.match(html, /app\.direct/);
  assert.match(html, /if \(btn\.dataset\.app === "bot"\) \{\s*if \(activeApp\) openApp\(""\);\s*toggleBotFromButton\(btn\);/);
  assert.match(html, /await botFetch\("\/api\/bot\/toggle", \{[\s\S]*?body: JSON\.stringify\(\{ on: desired \}\)/);
  assert.match(html, /paintBotCfg\(r\.cfg\);\s*pollDetProg\(\);/);
  assert.match(html, /button\.matches\(":hover"\) \? "点击停止" : "运行中"/);
  assert.match(html, /setAttribute\("aria-pressed", String\(on\)\)/);
  assert.match(html, /const lockIds = \["lieEnable", "appBotButton", "hpAutoToggle", "mpAutoToggle"\]/);
  assert.match(html, /\.app-icon\[data-app="bot"\]\.bot-running \.app-tile \{[\s\S]*?outline:1\.5px solid #6ee7b7;[\s\S]*?animation:bot-breathe 2\.2s ease-in-out infinite;/);
  assert.match(html, /\.app-icon\[data-app="bot"\]\.bot-running \.app-bot-dot \{[\s\S]*?animation:bot-dot-pulse 1\.6s/);
  assert.match(html, /\.app-icon\[data-app="bot"\]\.bot-starting \.app-tile \{[\s\S]*?animation:bot-tile-pop 220ms/);
  assert.match(html, /@keyframes bot-ripple/);
  assert.match(html, /prefers-reduced-motion: reduce/);
  assert.match(html, /'<span class="app-tile"><svg[\s\S]*?<span class="app-badge"><\/span><\/span>'/);
  assert.doesNotMatch(html, /id="appMenuBtn"/);
  assert.doesNotMatch(html, /id="appMenuClose"/);
  assert.match(html, /\.app-menu \{ display: block; position: relative; \}/);
  assert.match(html, /\.app-panes \{[\s\S]*?display: none; position: absolute; z-index: 75; left: 0; top: 0;/);
  assert.doesNotMatch(html, /\.app-panes \{[^}]*top: calc\(100% \+ 8px\)/);
  assert.match(html, /\.app-panes\.open \{ display: block; \}/);
  assert.match(html, /body\.mobile-layout \.app-menu \{ grid-column: 1 \/ -1; \}/);
  assert.match(html, /body\.desktop-scaled \.app-grid \{\s*grid-template-columns: repeat\(6, minmax\(0, 1fr\)\);/);
  assert.match(html, /body\.desktop-scaled \.wrap \{\s*width: var\(--desktop-base\); max-width: none;\s*zoom: var\(--desktop-scale\);/);
  assert.doesNotMatch(html, /@media \(min-width: 861px\)/);

  const launcher = html.slice(
    html.indexOf("  /* ================= App 图标式功能入口"),
    html.indexOf("  })();", html.indexOf("  /* ================= App 图标式功能入口")),
  );
  for (const id of ["detDock", "lieDock", "skillDock", "keyDock", "buffDock",
                    "botModeDock",
                    "profileDock", "partyRow", "friendRow",
                    "reconnectRow", "channelSwitchRow", "gameShutdownRow", "customKeyDock",
                    "questTaskCard", "qualityRow"]) {
    assert.ok(launcher.includes('"' + id + '"'), "missing app block " + id);
  }
  assert.match(launcher, /panes\.classList\.toggle\("open", !!activeApp\)/);
  assert.match(launcher, /function positionAppPane/);
  assert.match(launcher, /let top = btn\.offsetTop - paneHeight - 8/);
  assert.match(launcher, /document\.addEventListener\("pointerdown", \(event\) => \{[\s\S]*?\.app-panes, \.app-icon, #skillModal, #buffModal, #profileConfirmBox[\s\S]*?\}, true\);/);
  assert.doesNotMatch(html, /#customKeyModal|id="customKeyModal"/);
  assert.match(html, /#customKeyDock \.custom-key-name-input/);
  assert.match(html, /#customKeyDock \.custom-key-fields/);
  assert.match(launcher, /event\.key === "Escape" && panes\.classList\.contains\("open"\)/);
  assert.match(html, /activeSkillAnchor/);
  assert.match(html, /openSkillConfig\(Number\(button\.dataset\.slot\), button\.dataset\.name, button\)/);
  assert.match(html, /activeBuffAnchor/);
  assert.match(html, /<div class="actions" id="actions">/);
  assert.doesNotMatch(html, /id="supplyWrap"|id="supplyToggle"/);
  assert.match(html, /id="hpAutoToggle"[^>]*aria-pressed="false"/);
  assert.match(html, /id="mpAutoToggle"[^>]*aria-pressed="false"/);
  assert.match(html, /\.auto-supply-toggle\[aria-pressed="false"\] \.auto-supply-icon::after/);
  assert.match(html, /paintSupplyToggle\(r\.cfg\)/);
  assert.match(html, /body: JSON\.stringify\(\{ kind, on: desired \}\)/);

  assert.match(html, /<input id="moveJumpSwitch" type="checkbox" aria-label="走动时连续跳跃">/);
  assert.match(html, /<input id="moveJumpMs" type="number" min="400" max="3000" step="100" aria-label="走动跳跃间隔毫秒">/);
  assert.match(html, /<select id="questItem"[^>]*>/);
  assert.match(html, /<input id="questLoops"[^>]*>/);
  assert.match(html, /<input id="questHumanMouse" type="checkbox" checked[^>]*>/);
  assert.match(html, /<button id="questRunBtn"[^>]*>开始任务<\/button>/);
  assert.match(html, /<button id="questStopBtn"[^>]*>停止<\/button>/);
  assert.match(html, /fetch\("\/api\/quest\/status"/);
  assert.match(html, /postJSON\("\/api\/quest\/run"/);
  assert.match(html, /human_mouse: humanMouse/);
  assert.match(html, /postJSON\("\/api\/quest\/stop"/);
  assert.match(html, /function fillQuestItems\(items/);
});

test("phone landscape touch input streams moves and keeps tap gestures distinct", async () => {
  const touchSource = html.slice(
    html.indexOf("  /* ================= 手机横屏触控"),
    html.indexOf("  /* ================= App 图标式功能入口"),
  );

  function makeHarness(active = true, withCursor = false) {
    const handlers = {};
    const tile = {
      clientWidth: 160,
      clientHeight: 90,
      addEventListener(type, fn) { handlers[type] = fn; },
      dispatch(type, event) { handlers[type](event); },
    };
    const cursorClasses = new Set();
    const cursor = {
      style: {},
      classList: {
        toggle(name, on) { if (on) cursorClasses.add(name); else cursorClasses.delete(name); },
      },
    };
    const sockets = [];
    class FakeSocket {
      constructor(url) {
        this.url = url;
        this.readyState = 0;
        this.listeners = {};
        this.sent = [];
        sockets.push(this);
      }
      addEventListener(type, fn) { this.listeners[type] = fn; }
      send(raw) { this.sent.push(JSON.parse(raw)); }
      close() {
        this.readyState = 3;
        if (this.listeners.close) this.listeners.close();
      }
      emit(type, event = {}) {
        if (this.listeners[type]) this.listeners[type](event);
      }
    }
    FakeSocket.CONNECTING = 0;
    FakeSocket.OPEN = 1;

    const mobilePreview = { matches: active };
    const landscapePhone = {
      matches: active,
      addEventListener(type, fn) { this.change = fn; },
    };
    const context = {
      $: (id) => id === "tile" ? tile
        : (id === "phoneRemoteCursor" && withCursor ? cursor : null),
      mobilePreview,
      landscapePhone,
      WebSocket: FakeSocket,
      location: { protocol: "http:", host: "phone.test" },
      performance,
      setTimeout,
      clearTimeout,
      fetch: async () => { throw new Error("测试不应走 HTTP 回退"); },
      toast: () => {},
      toNorm: (event) => ({ x: event.clientX / 100, y: event.clientY / 100 }),
      uiZoom: () => 1,
      L: { w: 100, h: 100 },
      lastNW: 160,
      lastNH: 90,
    };
    vm.createContext(context);
    vm.runInContext(touchSource, context);
    if (sockets.length) {
      sockets[0].readyState = FakeSocket.OPEN;
      sockets[0].emit("open");
    }
    return { tile, sockets, cursor, cursorClasses };
  }

  const target = { closest: () => null };
  const touch = (id, clientX, clientY) => ({ identifier: id, clientX, clientY });
  const touchEvent = (touches) => ({
    touches,
    target,
    preventDefault() {},
  });

  const { tile, sockets } = makeHarness(true);
  assert.equal(sockets.length, 1);
  assert.equal(sockets[0].url, "ws://phone.test/ws/phone-control");

  tile.dispatch("touchstart", touchEvent([touch(1, 10, 10)]));
  assert.equal(sockets[0].sent.length, 0);
  tile.dispatch("touchmove", touchEvent([touch(1, 30, 50)]));
  await new Promise((resolve) => setTimeout(resolve, 25));
  assert.deepEqual(sockets[0].sent.at(-1), { type: "move_rel", dx: 0.2, dy: 0.4 });
  tile.dispatch("touchend", touchEvent([]));
  assert.equal(sockets[0].sent.some((message) => message.type === "tap"), false);

  tile.dispatch("touchstart", touchEvent([touch(2, 40, 60)]));
  tile.dispatch("touchend", touchEvent([]));
  assert.deepEqual(sockets[0].sent.at(-2), {
    type: "tap", button: "left",
  });
  assert.equal(sockets[0].sent.at(-1).type, "cursor_sync");
  assert.equal(sockets[0].sent.at(-1).delay_ms, 60);
  assert.ok(sockets[0].sent.at(-1).id > 0);

  tile.dispatch("touchstart", touchEvent([touch(3, 50, 55)]));
  tile.dispatch("touchstart", touchEvent([
    touch(3, 50, 55), touch(4, 70, 75),
  ]));
  tile.dispatch("touchend", touchEvent([touch(4, 70, 75)]));
  tile.dispatch("touchend", touchEvent([]));
  assert.deepEqual(sockets[0].sent.at(-2), {
    type: "tap", button: "right",
  });
  assert.equal(sockets[0].sent.at(-1).type, "cursor_sync");
  assert.equal(sockets[0].sent.at(-1).delay_ms, 60);

  const local = makeHarness(true, true);
  assert.equal(local.sockets[0].sent[0].type, "cursor_sync");
  assert.equal(local.sockets[0].sent[0].delay_ms, 60);
  assert.ok(local.sockets[0].sent[0].id > 0);
  local.sockets[0].emit("message", {
    data: JSON.stringify({ type: "cursor", x: 0.25, y: 0.5 }),
  });
  assert.equal(local.cursor.style.left, "40px");
  assert.equal(local.cursor.style.top, "45px");
  local.sockets[0].emit("message", {
    data: JSON.stringify({
      type: "cursor", x: 0.25, y: 0.5, controllable: false,
    }),
  });
  assert.equal(local.cursorClasses.has("blocked"), true);
  local.sockets[0].emit("message", {
    data: JSON.stringify({
      type: "cursor", x: 0.25, y: 0.5, controllable: true,
    }),
  });
  assert.equal(local.cursorClasses.has("blocked"), false);
  local.tile.dispatch("touchstart", touchEvent([touch(5, 10, 10)]));
  local.tile.dispatch("touchmove", touchEvent([touch(5, 30, 50)]));
  assert.equal(local.cursor.style.left, "72px");
  assert.equal(local.cursor.style.top, "81px");
  local.tile.dispatch("touchend", touchEvent([]));
  local.sockets[0].emit("message", {
    data: JSON.stringify({ type: "cursor", x: 0.4, y: 0.6 }),
  });
  assert.equal(local.cursor.style.left, "64px");
  assert.equal(local.cursor.style.top, "54px");

  const portrait = makeHarness(false);
  assert.equal(portrait.sockets.length, 0);
  portrait.tile.dispatch("touchstart", touchEvent([touch(1, 20, 20)]));
  assert.equal(portrait.sockets.length, 0);
});

test("phone landscape 0.5s hold presses and drags the mouse until release", async () => {
  const touchSource = html.slice(
    html.indexOf("  /* ================= 手机横屏触控"),
    html.indexOf("  /* ================= App 图标式功能入口"),
  );
  const handlers = {};
  const tile = {
    clientWidth: 160,
    clientHeight: 90,
    addEventListener(type, fn) { handlers[type] = fn; },
    dispatch(type, event) { handlers[type](event); },
  };
  const sockets = [];
  class FakeSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.listeners = {};
      this.sent = [];
      sockets.push(this);
    }
    addEventListener(type, fn) { this.listeners[type] = fn; }
    send(raw) { this.sent.push(JSON.parse(raw)); }
    emit(type, event = {}) {
      if (this.listeners[type]) this.listeners[type](event);
    }
  }
  FakeSocket.CONNECTING = 0;
  FakeSocket.OPEN = 1;

  const context = {
    $: (id) => id === "tile" ? tile : null,
    mobilePreview: { matches: true },
    landscapePhone: { matches: true, addEventListener() {} },
    WebSocket: FakeSocket,
    location: { protocol: "http:", host: "phone.test" },
    performance,
    setTimeout,
    clearTimeout,
    fetch: async () => { throw new Error("测试不应走 HTTP 回退"); },
    toast: () => {},
    toNorm: (event) => ({ x: event.clientX / 100, y: event.clientY / 100 }),
    uiZoom: () => 1,
    L: { w: 100, h: 100 },
  };
  vm.createContext(context);
  vm.runInContext(touchSource, context);
  sockets[0].emit("open");

  const target = { closest: () => null };
  const touch = (id, clientX, clientY) => ({ identifier: id, clientX, clientY });
  const touchEvent = (touches) => ({ touches, target, preventDefault() {} });

  // 短按仍然是普通左键轻点，不能提前按下。
  tile.dispatch("touchstart", touchEvent([touch(1, 10, 10)]));
  tile.dispatch("touchend", touchEvent([]));
  assert.equal(sockets[0].sent.some((m) => m.type === "button"), false);
  assert.deepEqual(sockets[0].sent.at(-2), { type: "tap", button: "left" });

  // 按住 0.5 秒后按住左键，随后滑动按相对位移拖动，抬手释放。
  tile.dispatch("touchstart", touchEvent([touch(2, 10, 10)]));
  await new Promise((resolve) => setTimeout(resolve, 530));
  assert.deepEqual(sockets[0].sent.at(-1), {
    type: "button", down: true, button: "left",
  });
  tile.dispatch("touchmove", touchEvent([touch(2, 30, 50)]));
  await new Promise((resolve) => setTimeout(resolve, 25));
  assert.deepEqual(sockets[0].sent.at(-1), { type: "move_rel", dx: 0.2, dy: 0.4 });
  tile.dispatch("touchend", touchEvent([]));
  assert.deepEqual(sockets[0].sent.at(-2), {
    type: "button", down: false, button: "left",
  });
  assert.equal(sockets[0].sent.at(-1).type, "cursor_sync");
});

test("standalone phone pad toggle hides joystick and keyboard input sends typed text", async () => {
  const touchSource = html.slice(
    html.indexOf("  /* ================= 手机横屏触控"),
    html.indexOf("  /* ================= App 图标式功能入口"),
  );
  const tileHandlers = {};
  const tile = {
    clientWidth: 160, clientHeight: 90,
    addEventListener(type, fn) { tileHandlers[type] = fn; },
  };
  const classes = new Set();
  const storage = {};
  const sockets = [];
  class FakeSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.listeners = {};
      this.sent = [];
      sockets.push(this);
    }
    addEventListener(type, fn) { this.listeners[type] = fn; }
    send(raw) { this.sent.push(JSON.parse(raw)); }
    emit(type, event = {}) {
      if (this.listeners[type]) this.listeners[type](event);
    }
  }
  FakeSocket.CONNECTING = 0;
  FakeSocket.OPEN = 1;

  function makeElement(id) {
    const listeners = {};
    return {
      id, listeners,
      attrs: {},
      dataset: {},
      style: {},
      hidden: id === "phoneKeyboardModal",
      value: "",
      classList: { toggle() {}, add() {}, remove() {} },
      setAttribute(key, value) { this.attrs[key] = value; },
      getAttribute(key) { return this.attrs[key]; },
      addEventListener(type, fn) { listeners[type] = fn; },
      fire(type, event = {}) {
        if (listeners[type]) listeners[type]({
          preventDefault() {}, stopPropagation() {}, currentTarget: this,
          ...event,
        });
      },
      focus() { this.focused = true; },
      blur() {},
      querySelectorAll() { return []; },
    };
  }
  const ids = [
    "phoneRemoteCursor", "phoneKeyPad", "phoneJoystick", "phoneJoystickKnob",
    "phoneJumpBtn", "phoneSkillBtn", "phoneKeyboardBtn", "phoneKeyboardModal",
    "phoneKeyboardInput", "phoneKeyboardSend", "phoneKeyboardClose",
    "phonePadToggle",
  ];
  const els = Object.fromEntries(ids.map((id) => [id, makeElement(id)]));
  const quickEnter = makeElement("quickEnter");
  quickEnter.dataset.phoneKey = "Enter";
  els.phoneKeyboardModal.querySelectorAll = () => [quickEnter];
  const navStarts = [];

  const context = {
    $: (id) => id === "tile" ? tile : els[id] || null,
    document: {
      body: {
        classList: {
          toggle(name, on) {
            const enabled = on === undefined ? !classes.has(name) : on;
            if (enabled) classes.add(name); else classes.delete(name);
          },
          contains(name) { return classes.has(name); },
        },
      },
      addEventListener() {},
    },
    window: {
      addEventListener() {},
      startPhoneNavLongPress(x, y, id) { navStarts.push([x, y, id]); },
      cancelPhoneNavLongPress() {},
    },
    localStorage: {
      getItem: (key) => storage[key] ?? null,
      setItem: (key, value) => { storage[key] = value; },
    },
    mobilePreview: { matches: true },
    landscapePhone: { matches: true, addEventListener() {} },
    WebSocket: FakeSocket,
    location: { protocol: "http:", host: "phone.test" },
    performance,
    setTimeout,
    clearTimeout,
    fetch: async () => { throw new Error("测试不应走 HTTP 回退"); },
    toast: () => {},
    toNorm: (event) => ({ x: event.clientX / 100, y: event.clientY / 100 }),
    uiZoom: () => 1,
    L: { w: 100, h: 100 },
  };
  vm.createContext(context);
  vm.runInContext(touchSource, context);
  sockets[0].emit("open");

  els.phonePadToggle.fire("click");
  assert.equal(classes.has("phone-pad-hidden"), true);
  assert.equal(els.phonePadToggle.getAttribute("aria-pressed"), "false");
  assert.equal(storage.phonePadVisible, "0");
  const beforeHiddenHold = sockets[0].sent.length;
  tileHandlers.touchstart({
    preventDefault() {},
    target: { closest: () => null },
    touches: [{ identifier: 20, clientX: 40, clientY: 40 }],
  });
  assert.deepEqual(navStarts, [[40, 40, 20]]);
  await new Promise((resolve) => setTimeout(resolve, 540));
  assert.equal(sockets[0].sent.slice(beforeHiddenHold).some(
    (m) => m.type === "button" && m.down === true), false);
  tileHandlers.touchend({
    preventDefault() {},
    target: { closest: () => null },
    touches: [],
  });
  els.phonePadToggle.fire("click");
  assert.equal(classes.has("phone-pad-hidden"), false);
  assert.equal(els.phonePadToggle.getAttribute("aria-pressed"), "true");

  els.phoneKeyboardBtn.fire("click");
  assert.equal(els.phoneKeyboardModal.hidden, false);
  assert.equal(els.phoneKeyboardInput.focused, true);
  els.phoneKeyboardInput.value = "Ab1";
  els.phoneKeyboardSend.fire("click");
  assert.ok(sockets[0].sent.some((m) => m.type === "type" && m.text === "Ab1"));
  assert.equal(els.phoneKeyboardModal.hidden, true);

  quickEnter.fire("click");
  assert.deepEqual(sockets[0].sent.at(-1), {
    type: "type", text: String.fromCharCode(10),
  });
});
