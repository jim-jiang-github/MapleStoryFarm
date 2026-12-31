const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("quest app groups Sergeant Charlie operations in their own card", () => {
  const html = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "index.html"), "utf8",
  );
  assert.match(
    html,
    /<section id="questTaskCard" class="quest-task-card" data-quest-category="sergeant_charlie">\s*<div class="quest-task-heading"><span>查理中士的任务<\/span><\/div>/,
  );
  const cardStart = html.indexOf('id="questTaskCard"');
  const cardEnd = html.indexOf("</section>", cardStart);
  const card = html.slice(cardStart, cardEnd);
  for (const token of [
    'id="questItem"', 'id="questLoops"', 'id="questHumanMouse"',
    'id="questRunBtn"', 'id="questStopBtn"', 'id="questResetBtn"',
    'id="questStat"', 'id="questTrace"',
  ]) {
    assert.ok(card.includes(token), `${token} should be inside the Charlie task card`);
  }
  assert.doesNotMatch(html, /id="questCategory"/);
  assert.match(html, /\.quest-task-card \{[\s\S]*?border: 1px solid #d6d3d1;[\s\S]*?border-radius: 10px;/);
  assert.match(html, /blocks: \["questTaskCard"\], status: "questStat"/);
  assert.match(html, /const QUEST_CATEGORY = "sergeant_charlie"/);
  assert.match(html, /category: QUEST_CATEGORY, item, loops, human_mouse: humanMouse/);
});
