const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const html = fs.readFileSync(path.join(__dirname, "..", "..", "webui", "index.html"), "utf8");

test("custom keys have a standalone app entry and list", () => {
  assert.doesNotMatch(html, /id="mobileCustomKeyBtn"/);
  assert.doesNotMatch(html, /id="mobileKeyLabelInput"/);
  assert.doesNotMatch(html, /#mobileCustomKeyBtn/);
  assert.doesNotMatch(html, /id="mobileKeyRow"/);
  assert.doesNotMatch(html, />测试快捷键/);
  assert.match(html, /id="customKeyDock"/);
  assert.match(html, /id="customKeyList"/);
  assert.match(html, /id="customKeyAddButton"/);
  assert.doesNotMatch(html, /id="customKeyModal"/);
  assert.doesNotMatch(html, /#customKeyModal/);
  assert.doesNotMatch(html, /closeCustomKeyConfig/);
  assert.doesNotMatch(html, /id="customKeySlot"|id="customKeyAction"/);
  assert.match(html, /className = "custom-key-card"/);
  assert.match(html, /className = "custom-key-name-input"/);
  assert.match(html, /className = "slot custom-key-slot"/);
  assert.match(html, /className = "custom-key-action"/);
  assert.match(html, /label: "自定义按键", icon: "#ico-custom-key", blocks: \["customKeyDock"\]/);
  assert.match(html, /id: "keys", label: "快捷键", icon: "#ico-key", blocks: \["keyDock"\]/);
});

test("custom key configuration saves the list and executes an entry", () => {
  assert.match(html, /paintCustomKeys\(cfg\);/);
  assert.match(html, /setBot\(\{ custom_keys: entries \}\)/);
  assert.match(html, /await botFetch\("\/api\/bot\/custom-key", \{/);
  assert.match(html, /body: JSON\.stringify\(\{ index \}\)/);
  assert.match(html, /const slotControl = makeSlot\(/);
  assert.match(html, /name: entry\.name \|\| ""/);
  assert.match(html, /placeholder = `自定义按键 \$\{index \+ 1\}`/);
  assert.match(html, /CUSTOM_KEY_ACTIONS\.forEach\(\(action\) => \{/);
  assert.match(html, /option\.value = action\.id/);
  assert.match(html, /option\.textContent = action\.label/);
});
