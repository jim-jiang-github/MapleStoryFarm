const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

test("mobile mode exposes a configurable one-tap shortcut button", () => {
  assert.match(html, /id="mobileCustomKeyBtn"/);
  assert.match(html, /id="mobileKeyLabelInput"/);
  assert.match(html, /id="mobileKeySelect"/);
  assert.match(html, /id="mobileKeySendBtn"/);
  assert.match(html, /body\.phone-preview #tile #mobileCustomKeyBtn \{ display: inline-flex; \}/);
  assert.match(html, /@media \(max-width: 720px\) \{ #tile #mobileCustomKeyBtn \{ display: inline-flex; \} \}/);
  assert.match(html, /body\.mm-zoom-on #tile #mobileCustomKeyBtn \{ display: none !important; \}/);
});

test("mobile shortcut is wired to the dedicated send endpoint", () => {
  assert.match(html, /await botFetch\("\/api\/bot\/mobile-key", \{/);
  assert.match(html, /paintMobileKey\(cfg\);/);
  assert.match(html, /saveMobileKey\(\{ mobile_key: mobileKeySelect\.value \}\)/);
  assert.match(html, /mobile_key_label/);
});
