const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("push app exposes Bark key and independent lie/chat switches", () => {
  const html = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "index.html"), "utf8",
  );
  assert.match(html, /<symbol id="ico-push"/);
  assert.match(html, /id: "push", label: "推送", icon: "#ico-push", blocks: \["pushPanel"\]/);
  assert.match(
    html,
    /\.app-icon\[data-app="push"\] \.app-tile \{ background: linear-gradient\([^;]+; \}/,
  );
  assert.match(html, /id="barkDeviceKey"[^>]*type="password"/);
  assert.match(html, /id="pushLie"[^>]*type="checkbox">测谎的时候推送/);
  assert.match(html, /id="pushChat"[^>]*type="checkbox">有人说话的时候推送/);
  assert.match(html, /fetch\("\/api\/push"/);
  assert.match(html, /fetch\("\/api\/push\/set"/);
  assert.match(html, /push_lie: lieInput\.checked/);
  assert.match(html, /push_chat: chatInput\.checked/);
});
