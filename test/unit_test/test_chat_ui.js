const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("chat app exposes deduplicated history and sends through the game", () => {
  const html = fs.readFileSync(
    path.join(__dirname, "..", "..", "webui", "index.html"), "utf8",
  );
  assert.match(html, /<symbol id="ico-chat"/);
  assert.match(
    html,
    /id: "chat", label: "聊天", icon: "#ico-chat", blocks: \["chatPanel"\], status: "chatStatus"/,
  );
  assert.match(
    html,
    /\.app-icon\[data-app="chat"\] \.app-tile \{ background: linear-gradient\([^;]+; \}/,
  );
  assert.match(html, /id="chatMessageInput"[^>]*maxlength="200"/);
  assert.match(html, /id="chatSendButton"[^>]*>发送<\/button>/);
  assert.match(html, /id="chatHistoryList"/);
  assert.match(
    html,
    /#chatHistoryList \{\s*display:flex; flex-direction:column; gap:1px;\s*max-height:42vh; overflow-x:hidden; overflow-y:auto;\s*scrollbar-gutter:stable;/,
  );
  assert.match(
    html,
    /#chatPanel \.chat-history-image \{\s*display:block; width:100%; padding:0; border:0; background:transparent;\s*border-radius:0;/,
  );
  assert.match(html, /#chatPanel \.chat-history-image img \{\s*display:block; width:auto; max-width:none; height:10px; border-radius:0;/);
  assert.match(html, /APP_PANE_WIDTHS = \{ profile: 280, chat: 760 \}/);
  assert.match(
    html,
    /#chatPanel \.chat-compose input,[^{]*\{\s*font-size:16px;\s*\}/,
  );
  assert.doesNotMatch(html, /class="chat-history-meta"/);
  assert.match(html, /fetch\("\/api\/chat\/history\?limit=120"/);
  assert.match(html, /fetch\("\/api\/chat\/send"/);
  assert.match(html, /JSON\.stringify\(\{ text \}\)/);
});
