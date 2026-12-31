const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("quest app exposes Sergeant Charlie as the current quest category", () => {
  const html = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "index.html"), "utf8",
  );
  assert.match(
    html,
    /<select id="questCategory"[^>]*><option value="sergeant_charlie">查理中士的任务<\/option><\/select>/,
  );
  assert.match(html, /id="questItem"[^>]*aria-label="任务物品"/);
  assert.match(html, /fillQuestCategories\(s\)/);
  assert.match(html, /questState\.categories\.find/);
  assert.match(html, /const category = questCategory \? questCategory\.value : ""/);
  assert.match(html, /category, item, loops, human_mouse: humanMouse/);
});
