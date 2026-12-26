const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

test("mobile preview omits the floating shortcut but keeps a key test selector", () => {
  assert.doesNotMatch(html, /id="mobileCustomKeyBtn"/);
  assert.doesNotMatch(html, /id="mobileKeyLabelInput"/);
  assert.doesNotMatch(html, /#mobileCustomKeyBtn/);
  assert.match(html, /id="mobileKeyRow"/);
  assert.match(html, />测试快捷键/);
  assert.match(html, /id="mobileKeySelect"/);
  assert.match(html, /id="mobileKeySendBtn"/);
});

test("mobile shortcut is wired to the dedicated send endpoint", () => {
  assert.match(html, /await botFetch\("\/api\/bot\/mobile-key", \{/);
  assert.match(html, /paintMobileKey\(cfg\);/);
  assert.match(html, /saveMobileKey\(\{ mobile_key: mobileKeySelect\.value \}\)/);
});
