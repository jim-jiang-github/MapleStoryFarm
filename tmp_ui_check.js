
  const $ = (id) => document.getElementById(id);
  const view = $("view");
  let paused = false;
  const overlayOn = true;         // 定位框常开：画面上一直画出三条状态条的判定框

  /* 画面只有一条路：MJPEG（/stream）。本地和局域网带宽充足，这条最省事、延迟最低，
     编辑屏蔽区 / 标定姿态条也靠它。

     经内网穿透时隧道会把 MJPEG 的长连接憋住（一个字节都不给），所以从公网打开
     本页会直接转到手机页 /m —— 那里是 640px 缩略图、两秒一张、约 50 kbps，
     隧道再烂也看得动。本页的编辑功能（屏蔽区、标定条、识别开关）本来就是给
     坐在电脑前的你用的；真要在公网上强行开本页，加 ?full=1。 */
  const TUNNEL_HOST = /(^|\.)(trycloudflare\.com|ngrok[^.]*\.(app|io)|tunnelmole\.(net|com)|loca\.lt|serveo\.net|localhost\.run|lhr\.life)$/i;
  const isTunnel = TUNNEL_HOST.test(location.hostname);
  const FORCE_FULL = new URLSearchParams(location.search).has("full");
  if (isTunnel && !FORCE_FULL) location.replace("/m" + location.search);

  /* 按"画面上真正占的像素"去要素材，别让服务端傻推 1366 宽的原图：
     原图每帧 200KB+，浏览器每帧都要完整解一次；推流压到 800 宽 / q75 后，
     就会掉到十几帧、看着一顿一顿。按显示尺寸 + q85，体积只有 1/3，
     帧率反而能顶到 30。窗口拉大时会自动重新按新尺寸连一次。 */
  function wantStreamW() {
    return 1366;
  }
  let curStreamW = 0;
  window.navEnabled = true;
  let showGame = false;           // 默认不显示游戏画面，只看标注
  try { showGame = localStorage.getItem("showGame") === "1"; } catch (e) { /* 隐私模式 */ }

  function streamURL() {
    if (paused) return "";
    curStreamW = wantStreamW();
    // 用 window.navAnnotReady 而不是 lastNavStreamReady：初始 refresh() 比导航
    // 区块的 let 声明先执行，直接引用局部变量会抛 TDZ 错误，整个流就没图了。
    const navQ = (window.navEnabled !== false
      && (window.navAnnotReady || window.navHudBoxNorm)
      && !(typeof mmCal !== "undefined" && Boolean(mmCal)) ? "&nav=1" : "");
    return "/stream?w=" + curStreamW + "&q=90&t=" + Date.now() + (overlayOn ? "&bars=1" : "") + navQ
      + (showGame || window.mmCalOn ? "" : "&bg=0");
  }

  /* 「导出调试包」：服务端抓约 1 秒画面 + 状态 + 日志打成 zip，这里只负责下载 */
  document.getElementById("exportBtn").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    if (btn.disabled) return;
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = "打包中…";
    try {
      const r = await fetch("/api/debug/export", { cache: "no-store" });
      if (!r.ok) {
        const j = await r.json().catch(() => null);
        throw new Error((j && j.msg) || ("导出失败 " + r.status));
      }
      const m = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "");
      const blob = await r.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = m ? m[1] : "msfarm-debug.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
      toast("调试包已下载（" + (blob.size / 1048576).toFixed(1) + " MB）");
    } catch (e) {
      toast(e.message || "导出失败", true);
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  });

  /* 「画面」按钮：纯本机偏好，存 localStorage；切换后重连一次流。
     框选小地图 / 活动范围（mmCal）期间不管开关都显示画面，否则没东西可框。 */
  (() => {
    const btn = document.getElementById("bgBtn");
    const paint = () => {
      btn.textContent = "画面: " + (showGame ? "开" : "关");
      btn.classList.toggle("on", showGame);
    };
    paint();
    btn.addEventListener("click", () => {
      showGame = !showGame;
      try { localStorage.setItem("showGame", showGame ? "1" : "0"); } catch (e) { /* 隐私模式 */ }
      paint();
      if (!paused) refresh();
      toast(showGame ? "已显示游戏画面" : "已隐藏游戏画面：只显示标注");
    });
  })();

  /* 只有一条路：MJPEG。别再往「逐帧轮询」上兜底 —— 曾经加过一个看门狗，
     靠 img 的 load 事件判断"有没有来帧"，但 Chrome 对 multipart/x-mixed-replace
     的 <img> 压根不触发 load，于是连接好端端的，6 秒后自己切到 1.8 秒一张，
     本地看着就成了幻灯片。宁可不兜底：真断了按一下暂停/继续（或刷新）重连。 */
  function refresh() {
    if (paused) { view.src = ""; return; }
    view.src = streamURL();
  }

  /* ========== 排除区域：半透明遮罩 · 双击编辑 · 右键菜单 · 角上删除 ========== */
  const tile = $("tile");
  const tileWrap = $("tileWrap");
  const maskLayer = $("maskLayer");
  const mctx = maskLayer.getContext("2d");
  const ctxMenu = $("ctxMenu");

  const RED_FILL = "rgba(239,68,68,.20)", RED_LINE = "rgba(239,68,68,.95)";
  const BLUE_FILL = "rgba(37,99,235,.20)", BLUE_LINE = "#2563eb";
  const ROI_LINE = "#0ea5e9";     // 人物搜索范围的边线（天蓝，跟后端 ME 标记同色系）
  const MIN_N = 0.012;            // 新框最小边长（归一化），小于此值视为误点
  const DEL_SIZE = 20;            // 选区右上角删除按钮边长（px）

  let masks = [];                 // [{id,x1,y1,x2,y2}] 归一化
  let maskOn = true;              // 与后端 det_state["mask"] 同步
  let maskGuideDismissed = false;
  let editMode = false;           // 编辑模式：可拖动 / 缩放 / 删除选区
  let mmCal = null;               // 小地图限位编辑中："zone" / "box" / null
  let selId = null;               // 当前选中的区域
  let drag = null;                // {mode:"new"|"move"|"resize", ...}
  let addArmed = false;           // 右键"添加"后置位：下一次拖拽强制画新框
  let ctxHitId = null;            // 右键菜单针对的区域
  let lastCtxPoint = null;        // 最近一次右键的归一化坐标
  let confirmId = null;           // 等待确认删除的区域
  let lastNW = 0, lastNH = 0;     // 缓存画面原始尺寸（暂停时 naturalWidth 会变 0）
  window.lastFrameSize = () => [lastNW, lastNH];

  /* ========== 状态条（HP / MP / EXP）==========
     三条是固定 UI，后端按色相逐列扫描算百分比；前端只负责显示 + 标定。
     标定 = 在画面上沿条拖一个框（只框彩色部分也行，后端会自动补齐整条槽），一次就够
     bars.json，换分辨率再标一次。 */
  const BAR_ORDER = ["hp", "mp", "exp"];
  const BAR_NAME = { hp: "HP", mp: "MP", exp: "EXP" };
  const BAR_COLORS = { hp: "#dc2626", mp: "#2563eb", exp: "#65a30d" };
  let barsCfg = {};               // kind -> {x1,y1,x2,y2,hue}
  let barCal = null;              // 正在标定的条 kind，null 表示不在标定
  let barQueue = [];              // 待标定的剩余条（按 hp -> mp -> exp 顺序）
  let charHasTpl = false;         // 后端已经有模板
  let charLockUntil = 0;          // 拖人物阈值滑块期间，别让轮询把值拽回去
  /* 人物搜索范围：只在人物可能出现的那一块矩形里找名字牌（四边可调）。
     上下 HUD（小地图/任务栏/血条/聊天）里也印着玩家名字，左右贴边也是 HUD；
     收窄范围等于把它们从搜索里剔掉——误匹配更少，全搜也更快。 */
  let roiCal = false;             // 正在调人物搜索范围
  let roi = { x1: 0, y1: 0.08, x2: 1, y2: 0.90 };
  let roiOrig = null;             // 进入调整时的值，Esc 撤回
  const ROI_EDGE = 14;            // 边界把手命中像素
  const ROI_MIN_H = 0.05;         // 与后端 CHAR_ROI_MIN_H 一致
  const ROI_MIN_W = 0.05;         // 与后端 CHAR_ROI_MIN_W 一致
  let grabberReady = false;       // 抓到画面后才知道画面比例，标定前先确认
  const L = { w: 0, h: 0, ox: 0, oy: 0 }; // 内容区尺寸 + 内容区在 canvas 内的偏移
  // 遮罩 canvas 盖住 tile 并四周外扩 PAD(px)：贴边选区(x2=1.0 等)的把手
  // 在画面边界上，不外扩的话边界像素的事件落不到 canvas，导致边缘把手抓不到、拖了也不保存。
  // canvas 放在 tileWrap 里（tile 有 overflow:hidden 会裁掉外扩部分）
  const PAD = 10;
  const X = (n) => L.ox + n * L.w;   // 归一化 x -> canvas 像素
  const Y = (n) => L.oy + n * L.h;   // 归一化 y -> canvas 像素

  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const pct = (v) => Math.round(v * 100) + "%";

  function normRect(x1, y1, x2, y2) {
    return { x1: clamp01(Math.min(x1, x2)), y1: clamp01(Math.min(y1, y2)),
             x2: clamp01(Math.max(x1, x2)), y2: clamp01(Math.max(y1, y2)) };
  }

  // 把遮罩层对齐到 object-fit:contain 之后的真实画面区域（去掉黑边）
  // 画面真实尺寸：MJPEG 每帧都会更新 naturalWidth/Height
  function frameSize() {
    return [view.naturalWidth || 0, view.naturalHeight || 0];
  }

  function layoutLayer() {
    const [fw, fh] = frameSize();
    if (fw && fh) {
      lastNW = fw; lastNH = fh;
      // 画面比例变了（游戏改分辨率 / 窗口被拉伸）→ 容器比例跟着换，不留黑边
      const ar = lastNW + " / " + lastNH;
      if (tile.style.aspectRatio !== ar) tile.style.aspectRatio = ar;
    }
    const nw = lastNW || 16, nh = lastNH || 9;
    const bw = tile.clientWidth, bh = tile.clientHeight;
    if (!bw || !bh) return;
    const scale = Math.min(bw / nw, bh / nh);
    const w = Math.max(1, Math.round(nw * scale));
    const h = Math.max(1, Math.round(nh * scale));
    L.w = w; L.h = h;
    L.ox = PAD + Math.round((bw - w) / 2);
    L.oy = PAD + Math.round((bh - h) / 2);
    // canvas 比 tile 四周各大一圈 PAD，tileWrap 有空余不裁剪，贴边把手也能收到事件
    const cw = bw + 2 * PAD, ch = bh + 2 * PAD;
    maskLayer.style.width = cw + "px";
    maskLayer.style.height = ch + "px";
    // 用实测矩形定位（tileWrap 有 padding + 负 margin，offsetLeft 不再可靠）
    const tr = tile.getBoundingClientRect(), wr = tileWrap.getBoundingClientRect();
    maskLayer.style.left = (tr.left - wr.left - PAD) + "px";
    maskLayer.style.top = (tr.top - wr.top - PAD) + "px";
    const dpr = window.devicePixelRatio || 1;
    const pxw = Math.round(cw * dpr), pxh = Math.round(ch * dpr);
    if (maskLayer.width !== pxw || maskLayer.height !== pxh) {
      maskLayer.width = pxw; maskLayer.height = pxh;
    }
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawMasks();
  }

  function drawBarRects() {
    if (!barCal || !L.w || !L.h) return;     // 只在标定时显示框，平时看下面的读数即可
    BAR_ORDER.forEach((k) => {
      const b = barsCfg[k];
      if (!b) return;
      const x = X(b.x1), y = Y(b.y1);
      const w = (b.x2 - b.x1) * L.w, h = (b.y2 - b.y1) * L.h;
      mctx.setLineDash([]);
      // 先白后彩：血条本身就是红的，纯红框压在红条上根本看不出来
      mctx.strokeStyle = "rgba(255,255,255,.92)";
      mctx.lineWidth = 3;
      mctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
      mctx.strokeStyle = BAR_COLORS[k];
      mctx.lineWidth = 1.4;
      mctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
    });
  }

  /* 人物搜索范围的可视化：范围外压暗、范围内淡蓝，四条可拖的边线（各带百分比把手）。
     只在「调整」状态下画——平时画面上不需要这个框。 */
  function drawRoiBand() {
    if (!L.w || !L.h) return;
    const x0 = X(roi.x1), x1 = X(roi.x2);
    const yT = Y(roi.y1), yB = Y(roi.y2);
    const w = x1 - x0, h = yB - yT;
    const gx0 = X(0), gx1 = X(1), gy0 = L.oy, gy1 = L.oy + L.h;
    // 范围外压暗：一眼看出「这块以外不会被搜索」
    mctx.fillStyle = "rgba(12,10,9,.55)";
    mctx.fillRect(gx0, gy0, L.w, Math.max(0, yT - gy0));          // 上
    mctx.fillRect(gx0, yB, L.w, Math.max(0, gy1 - yB));           // 下
    mctx.fillRect(gx0, yT, Math.max(0, x0 - gx0), h);             // 左
    mctx.fillRect(x1, yT, Math.max(0, gx1 - x1), h);              // 右
    // 范围内淡蓝
    mctx.fillStyle = "rgba(14,165,233,.10)";
    mctx.fillRect(x0, yT, w, h);
    // 四条边线：先白后蓝（压在浅色地面/黄沙上也看得出来）
    const edge = (ax, ay, bx, by) => {
      mctx.strokeStyle = "rgba(255,255,255,.92)";
      mctx.lineWidth = 3.4;
      mctx.beginPath(); mctx.moveTo(ax, ay); mctx.lineTo(bx, by); mctx.stroke();
      mctx.strokeStyle = ROI_LINE;
      mctx.lineWidth = 1.7;
      mctx.beginPath(); mctx.moveTo(ax, ay); mctx.lineTo(bx, by); mctx.stroke();
    };
    edge(x0, yT, x1, yT);          // 上
    edge(x0, yB, x1, yB);          // 下
    edge(x0, yT, x0, yB);          // 左
    edge(x1, yT, x1, yB);          // 右
    // 每条边中间一个把手，标注各自百分比，提示「这里能拖」
    const handle = (hx, hy, text) => {
      mctx.fillStyle = ROI_LINE;
      mctx.beginPath();
      const bwid = Math.max(44, mctx.measureText(text).width + 16);
      if (mctx.roundRect) mctx.roundRect(hx - bwid / 2, hy - 8, bwid, 16, 8);
      else mctx.rect(hx - bwid / 2, hy - 8, bwid, 16);
      mctx.fill();
      mctx.fillStyle = "#fff";
      mctx.font = "600 10px ui-monospace, Menlo, Consolas, monospace";
      mctx.textAlign = "center";
      mctx.fillText(text, hx, hy + 3.5);
      mctx.textAlign = "left";
    };
    handle((x0 + x1) / 2, yT, `拖 ${pct(roi.y1)}`);
    handle((x0 + x1) / 2, yB, `拖 ${pct(roi.y2)}`);
    handle(x0, (yT + yB) / 2, `拖 ${pct(roi.x1)}`);
    handle(x1, (yT + yB) / 2, `拖 ${pct(roi.x2)}`);
    // 左上角一个汇总标签，调整时不用去面板看数字
    const label = `搜索范围 X ${pct(roi.x1)}~${pct(roi.x2)} · Y ${pct(roi.y1)}~${pct(roi.y2)}`;
    mctx.font = "600 11px ui-monospace, Menlo, Consolas, monospace";
    const tw = mctx.measureText(label).width;
    const ly = yT >= 26 ? yT - 20 : yB + 16;   // 顶太贴画布上沿时挪到下边线下
    mctx.fillStyle = "rgba(12,10,9,.72)";
    mctx.beginPath();
    if (mctx.roundRect) mctx.roundRect(x0 + 6, ly, tw + 12, 17, 5);
    else mctx.rect(x0 + 6, ly, tw + 12, 17);
    mctx.fill();
    mctx.fillStyle = "#fff";
    mctx.fillText(label, x0 + 12, ly + 12.5);
  }

  function roiHit(p) {
    if (!L.h) return null;
    const near = [];
    const dTop = Math.abs(Y(p.y) - Y(roi.y1));
    const dBot = Math.abs(Y(p.y) - Y(roi.y2));
    const dLeft = Math.abs(X(p.x) - X(roi.x1));
    const dRight = Math.abs(X(p.x) - X(roi.x2));
    if (dTop <= ROI_EDGE) near.push(["top", dTop]);
    if (dBot <= ROI_EDGE) near.push(["bottom", dBot]);
    if (dLeft <= ROI_EDGE) near.push(["left", dLeft]);
    if (dRight <= ROI_EDGE) near.push(["right", dRight]);
    if (near.length) { near.sort((a, b) => a[1] - b[1]); return near[0][0]; }
    if (p.x > roi.x1 && p.x < roi.x2 && p.y > roi.y1 && p.y < roi.y2) return "band";
    return null;
  }

  function drawMasks() {
    if (!L.w || !L.h) return;
    mctx.clearRect(0, 0, maskLayer.clientWidth, maskLayer.clientHeight);
    if (mmCal) return;                       // 框小地图时屏蔽区/标定条全隐藏，画面保持干净
    if (roiCal) { drawRoiBand(); return; }   // 调范围时只看这条带，别叠选区
    drawBarRects();
    if (!maskOn) return;

    masks.forEach((m, i) => {
      const x = X(m.x1), y = Y(m.y1);
      const w = (m.x2 - m.x1) * L.w, h = (m.y2 - m.y1) * L.h;
      const sel = m.id === selId;
      mctx.fillStyle = sel ? BLUE_FILL : RED_FILL;
      mctx.fillRect(x, y, w, h);
      mctx.lineWidth = sel ? 2 : 1.25;
      mctx.setLineDash(sel ? [] : [6, 4]);
      mctx.strokeStyle = sel ? BLUE_LINE : RED_LINE;
      mctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
      mctx.setLineDash([]);
      // 编号标识
      if (w > 18 && h > 16) {
        mctx.font = "600 11px ui-monospace, Menlo, Consolas, monospace";
        mctx.fillStyle = sel ? "#1d4ed8" : "#991b1b";
        mctx.fillText(String(i + 1), x + 5, y + 14);
      }
      if (sel && editMode) {
        // 3x3 九点控制柄：够大时画全部，太挤就只画四角
        const pts = handlePts(m).map(([hx, hy]) => [X(hx), Y(hy)]);
        const showAll = w >= 30 && h >= 30;
        pts.forEach(([hx, hy], i) => {
          if (!showAll && i !== 0 && i !== 2 && i !== 6 && i !== 8) return;
          mctx.beginPath();
          if (i === 4) mctx.arc(hx, hy, 3.5, 0, Math.PI * 2);   // 中心点用圆点
          else mctx.rect(hx - 3.5, hy - 3.5, 7, 7);
          mctx.fillStyle = i === 4 ? BLUE_LINE : "#fff";
          mctx.fill();
          mctx.strokeStyle = BLUE_LINE;
          mctx.lineWidth = 1.25;
          mctx.stroke();
        });
        // 右上角删除按钮
        const b = delBtnRect(m);
        mctx.fillStyle = "rgba(220,38,38,.95)";
        mctx.beginPath();
        if (mctx.roundRect) mctx.roundRect(b.x, b.y, b.w, b.h, 5);
        else mctx.rect(b.x, b.y, b.w, b.h);
        mctx.fill();
        mctx.strokeStyle = "#fff";
        mctx.lineWidth = 1.6;
        mctx.beginPath();
        mctx.moveTo(b.x + 6.5, b.y + 6.5);
        mctx.lineTo(b.x + b.w - 6.5, b.y + b.h - 6.5);
        mctx.moveTo(b.x + b.w - 6.5, b.y + 6.5);
        mctx.lineTo(b.x + 6.5, b.y + b.h - 6.5);
        mctx.stroke();
      }
    });

    if (drag && (drag.mode === "new" || drag.mode === "bar")) {
      const r = normRect(drag.start.x, drag.start.y, drag.cur.x, drag.cur.y);
      mctx.fillStyle = "rgba(37,99,235,.16)";
      mctx.fillRect(X(r.x1), Y(r.y1), (r.x2 - r.x1) * L.w, (r.y2 - r.y1) * L.h);
      mctx.setLineDash([5, 4]);
      mctx.strokeStyle = BLUE_LINE;
      mctx.lineWidth = 1.5;
      mctx.strokeRect(X(r.x1), Y(r.y1), (r.x2 - r.x1) * L.w, (r.y2 - r.y1) * L.h);
      mctx.setLineDash([]);
    }
  }

  function toNorm(e) {
    const r = maskLayer.getBoundingClientRect();
    if (!L.w || !L.h) return { x: 0, y: 0 };
    // canvas 四周多出 PAD（外加 tile 内可能的黑边），坐标换算要扣掉
    return { x: clamp01((e.clientX - r.left - L.ox) / L.w),
             y: clamp01((e.clientY - r.top - L.oy) / L.h) };
  }

  const inside = (m, p) => p.x >= m.x1 && p.x <= m.x2 && p.y >= m.y1 && p.y <= m.y2;

  // 九点控制柄：0左上 1上中 2右上 3左中 4中心 5右中 6左下 7下中 8右下
  const HANDLE_CURSORS = ["nwse-resize", "ns-resize", "nesw-resize",
                          "ew-resize", "move", "ew-resize",
                          "nesw-resize", "ns-resize", "nwse-resize"];

  function handlePts(m) {
    const xm = (m.x1 + m.x2) / 2, ym = (m.y1 + m.y2) / 2;
    return [[m.x1, m.y1], [xm, m.y1], [m.x2, m.y1],
            [m.x1, ym], [xm, ym], [m.x2, ym],
            [m.x1, m.y2], [xm, m.y2], [m.x2, m.y2]];
  }

  function hitHandle(m, p) {
    // 角/边容差 9px；中心点小一些(6px)，避免和"拖动整框"打架
    const txA = Math.max(0.008, 9 / (L.w || 1));
    const tyA = Math.max(0.008, 9 / (L.h || 1));
    const txC = Math.max(0.008, 6 / (L.w || 1));
    const tyC = Math.max(0.008, 6 / (L.h || 1));
    const pts = handlePts(m);
    for (let i = 0; i < 9; i++) {
      if (i === 4) continue;                        // 中心点最后判
      if (Math.abs(p.x - pts[i][0]) <= txA && Math.abs(p.y - pts[i][1]) <= tyA) return i;
    }
    if (Math.abs(p.x - pts[4][0]) <= txC && Math.abs(p.y - pts[4][1]) <= tyC) return 4;
    return -1;
  }

  function resizeRect(o, handle, p) {
    let { x1, y1, x2, y2 } = o;
    if (handle === 0) { x1 = p.x; y1 = p.y; }
    else if (handle === 1) { y1 = p.y; }
    else if (handle === 2) { x2 = p.x; y1 = p.y; }
    else if (handle === 3) { x1 = p.x; }
    else if (handle === 5) { x2 = p.x; }
    else if (handle === 6) { x1 = p.x; y2 = p.y; }
    else if (handle === 7) { y2 = p.y; }
    else if (handle === 8) { x2 = p.x; y2 = p.y; }
    return normRect(x1, y1, x2, y2);
  }

  function delBtnRect(m) {
    return { x: X(m.x2) - DEL_SIZE - 4, y: Y(m.y1) + 4, w: DEL_SIZE, h: DEL_SIZE };
  }

  function hitDelBtn(m, p) {
    if (!editMode) return false;
    const px = X(p.x), py = Y(p.y), b = delBtnRect(m);
    return px >= b.x && px <= b.x + b.w && py >= b.y && py <= b.y + b.h;
  }

  /* ---------- 与后端交互 ---------- */
  async function postJSON(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
      cache: "no-store"
    });
    const data = await res.json().catch(() => ({}));
    if (Array.isArray(data.masks)) masks = data.masks;
    if (!res.ok || data.error) throw new Error(data.msg || data.error || ("HTTP " + res.status));
    return data;
  }

  let toastTimer = null;
  function toast(txt, bad) {
    const el = $("toast");
    el.textContent = txt;
    el.style.background = bad ? "rgba(185,28,28,.92)" : "rgba(28,25,23,.9)";
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 1800);
  }

  function updateMaskUI() {
    tileWrap.classList.toggle("editing", maskOn && editMode);
    drawMasks();
    paintMaskGuide();
  }

  function paintMaskGuide() {
    const mg = document.getElementById("maskGuide");
    if (mg) mg.classList.toggle("mg-show",
                                !maskGuideDismissed && maskOn && masks.length === 0
                                && (window.navSetupReady === true || window.navAvailable === false));
  }
  window.paintMaskGuide = paintMaskGuide;

  document.getElementById("mgLater").addEventListener("click", () => {
    maskGuideDismissed = true;
    document.getElementById("maskGuide").classList.remove("mg-show");
  });

  /* 识别设置入口：悬停展开，点击固定/收起 */
  const detDock = document.getElementById("detDock");
  detDock.addEventListener("mouseenter", () => detDock.classList.add("open"));
  detDock.addEventListener("mouseleave", () => {
    if (!detDock.classList.contains("pinned")) detDock.classList.remove("open");
  });
  document.getElementById("detDockBtn").addEventListener("click", () => {
    detDock.classList.toggle("pinned");
    if (!detDock.classList.contains("pinned")) detDock.classList.remove("open");
    else detDock.classList.add("open");
  });

  async function setMaskOn(on) {
    try {
      const r = await (await fetch("/api/detect/mask?on=" + (on ? 1 : 0),
                                   { cache: "no-store" })).json();
      maskOn = !!r.mask;
    } catch (e) { /* 网络异常就保持原状 */ }
    updateMaskUI();
  }

  function enterEdit(id) {
    addArmed = false;
    editMode = true;
    selId = id;
    updateMaskUI();
  }

  function exitEdit() {
    editMode = false;
    selId = null;
    drag = null;
    addArmed = false;
    updateMaskUI();
  }

  async function deleteMask(id) {
    try {
      await postJSON("/api/masks/delete", { id });
      if (selId === id) selId = null;
      toast("已删除并保存");
    } catch (err) {
      toast(err.message || "删除失败", true);
    }
    updateMaskUI();
  }

  async function commitAdd(r) {
    try {
      const data = await postJSON("/api/masks/add", r);
      selId = data.id || null;
      editMode = true;                    // 画完直接进入编辑态，方便微调
      toast("已添加并保存");
    } catch (err) {
      toast(err.message || "保存失败", true);
    }
    updateMaskUI();
  }

  async function commitUpdate(m) {
    try {
      await postJSON("/api/masks/update",
                     { id: m.id, x1: m.x1, y1: m.y1, x2: m.x2, y2: m.y2 });
      toast("已保存");
    } catch (err) {
      toast(err.message || "保存失败", true);
    }
    drawMasks();
  }

  /* ---------- 状态条：标定 / 读数 ---------- */
  function startBarCal() {
    if (!grabberReady) { toast("还没抓到画面，先让游戏窗口在前台", true); return; }
    barQueue = BAR_ORDER.slice();
    nextBarCal();
  }

  function nextBarCal() {
    if (!barQueue.length) {
      barCal = null;
      $("calBtn").className = "";
      $("calBtn").textContent = "标定条";
      toast("三条都标定好了");
      drawMasks();
      return;
    }
    barCal = barQueue.shift();
    $("calBtn").className = "on";
    $("calBtn").textContent = "标定: " + BAR_NAME[barCal];
    toast(`沿 ${BAR_NAME[barCal]} 条从左到右拖一个框：高度贴着条，右侧空槽会自动补齐`);
    drawMasks();
  }

  function cancelBarCal(quiet) {
    barCal = null;
    barQueue = [];
    $("calBtn").className = "";
    $("calBtn").textContent = "标定条";
    if (!quiet) toast("已取消标定");
    drawMasks();
  }

  async function commitBar(d) {
    const kind = d.kind;
    const r = normRect(d.start.x, d.start.y, d.cur.x, d.cur.y);
    if (r.x2 - r.x1 < 0.008 || r.y2 - r.y1 < 0.003) {
      toast("框太小了，重画一次", true);
      drawMasks();
      return;
    }
    try {
      const res = await postJSON("/api/bars/set", { kind, ...r });
      if (!res.ok) throw new Error(res.msg || "保存失败");
      // 后端会把框自动补齐成整条槽，用返回的矩形重画，让用户看到实际生效的范围
      const saved = res.rect || r;
      barsCfg[kind] = { ...saved, hue: res.hue };
      const fixed = Math.abs((saved.x2 - saved.x1) - (r.x2 - r.x1)) > 0.002;
      toast(`${BAR_NAME[kind]} 标定完成${fixed ? "（已自动补齐整条槽）" : ""}`);
      nextBarCal();
    } catch (err) {
      toast(err.message || "保存失败", true);
      drawMasks();
    }
  }

  async function refreshChar() {
    try {
      const c = await (await fetch("/api/char", { cache: "no-store" })).json();
      paintChar(c);
    } catch (e) { /* 服务未就绪 */ }
  }

  let charTplVer = 0;             // 缩略图 URL 的版本号，换模板后强刷缓存
  function showCharTpl(has) {
    charHasTpl = has;
    $("charTpl").hidden = !has;
    $("charNeed").hidden = has;
    if (has) {
      charTplVer++;
      $("charImg").src = `/api/char/template.png?v=${charTplVer}`;
    } else {
      $("charImg").removeAttribute("src");
    }
  }

  function paintChar(c) {
    if (!c) return;
    // 搜索范围以后端为准（换设备/清缓存后也能对上）；正在拖动时不抢，免得跳回去
    if (Array.isArray(c.roi) && !roiCal) {
      const r = c.roi.length === 4
        ? { x1: c.roi[0], y1: c.roi[1], x2: c.roi[2], y2: c.roi[3] }
        : c.roi.length === 2      // 旧格式：只有上下边界，左右恒为整宽
          ? { x1: 0, y1: c.roi[0], x2: 1, y2: c.roi[1] }
          : null;
      if (r && ["x1", "y1", "x2", "y2"].some((k) => Math.abs(roi[k] - r[k]) > 1e-4)) {
        Object.assign(roi, r);
      }
      if (r) paintRoi();
    }
    if (!!c.has_tpl !== charHasTpl) showCharTpl(!!c.has_tpl);
    paintCharStat(c);
    if (!charHasTpl) return;
    if (Date.now() > charLockUntil) {
      const inp = $("charRange");
      if (typeof c.thresh === "number" && Math.abs(parseFloat(inp.value) - c.thresh) > 0.001) {
        inp.value = c.thresh;
        $("charVal").textContent = Number(c.thresh).toFixed(2);
      }
    }
  }

  /* 一句话说清「现在认人认到哪一步了」：
     正常 → 匹配分；丢了 → 多少秒没认到；线程抛异常 → 把错误直接显示出来。
     以前框一没页面上没有任何解释，「没认到」和「识别线程在报错」看着完全一样。 */
  function paintCharStat(c) {
    const el = $("charStat");
    if (!el) return;
    if (!c || !c.has_tpl || c.enabled === false) { el.hidden = true; return; }
    let msg, cls = "";
    const age = typeof c.age === "number" ? c.age : null;
    if (c.error) {
      msg = "识别出错：" + String(c.error).slice(0, 60);
      cls = "err";
    } else if (age === null) {
      msg = "还没认出人：名字牌要基本完整地落在识别区里";
      cls = "warn";
    } else if (age > 2) {
      msg = `已经 ${age < 10 ? age.toFixed(1) : Math.round(age)} 秒没认到人`;
      cls = "warn";
    } else {
      msg = `匹配 ${Number(c.score || 0).toFixed(2)} · 已锁定`;
    }
    el.textContent = msg;
    el.className = "chstat " + cls;
    el.hidden = false;
  }

  /* ---------- 人物搜索范围（ROI） ----------
     人物只可能出现在画面中部的一块矩形里。把匹配收窄到这块，上下左右 HUD 里的
     同名文字天然被排除，误检和全搜耗时一起降。范围存在后端（跟着窗口尺寸归一化），
     换分辨率不用重调。 */
  function paintRoi() {
    /* 面板上的「人物范围」行已删（用户只要一个匹配条），这里留空占位：
       ROI 数据本身还在（识别区拖动/后端存储都依赖它），只是不再显示文字。 */
  }

  async function saveRoi() {
    const q = [roi.x1, roi.y1, roi.x2, roi.y2].map((v) => v.toFixed(3)).join(",");
    try {
      const r = await (await fetch(`/api/char/conf?roi=${q}`, { cache: "no-store" })).json();
      if (Array.isArray(r.roi) && r.roi.length === 4) {
        [roi.x1, roi.y1, roi.x2, roi.y2] = r.roi;
      }
      paintRoi();
      drawMasks();
      refreshChar();
    } catch (e) {
      toast("范围保存失败", true);
    }
  }

  function startRoiCal() {
    roiCal = true;
    roiOrig = { ...roi };
    $("roiBtn").textContent = "完成";
    $("roiBtn").classList.add("on");
    maskLayer.style.cursor = "move";
    drawMasks();
    toast("拖四条边线（或中间把手）把范围收到人物会出现的那一块；拖完点「完成」");
  }

  async function stopRoiCal(revert) {
    if (!roiCal) return;
    roiCal = false;
    $("roiBtn").textContent = "人物识别区";
    $("roiBtn").classList.remove("on");
    maskLayer.style.cursor = "default";
    const back = revert && roiOrig ? { ...roiOrig } : null;
    roiOrig = null;
    if (back) { roi = back; await saveRoi(); }   // Esc：撤回并写回后端
    drawMasks();
  }

  /* 上传名字牌小图：客户端先缩到 600 宽以内再发（base64 比原图小一个量级），
     服务端会在当前画面上扫一遍尺度，把模板重采样到和画面一致的像素尺度。 */
  function fileToDataURL(file, maxW) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        try {
          const s = Math.min(1, maxW / (img.naturalWidth || maxW));
          const w = Math.max(1, Math.round((img.naturalWidth || maxW) * s));
          const h = Math.max(1, Math.round((img.naturalHeight || maxW) * s));
          const cv = document.createElement("canvas");
          cv.width = w; cv.height = h;
          cv.getContext("2d").drawImage(img, 0, 0, w, h);
          resolve(cv.toDataURL("image/png"));
        } catch (err) { reject(err); }
        finally { URL.revokeObjectURL(url); }
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("图片读不了")); };
      img.src = url;
    });
  }

  /* 一张图 → 人物模板。三个入口共用这一段：点按钮选文件 / Ctrl+V 粘贴 / 把图拖进页面。
     截完名字牌直接 Ctrl+V 最顺手：不用存盘、不用翻路径。 */
  let charBusy = false;
  async function useCharImage(f) {
    if (!f || charBusy) return;
    if (f.type && !/^image\//.test(f.type)) { toast("只支持图片文件", true); return; }
    charBusy = true;
    const need = $("charNeed");
    const needTxt = need.textContent;
    need.textContent = "上传中…";
    need.classList.add("busy");
    try {
      const dataUrl = await fileToDataURL(f, 600);
      const res = await postJSON("/api/char/upload", { image: dataUrl });
      if (!res.ok) throw new Error(res.msg || "上传失败");
      showCharTpl(true);
      closePaste();
      const ok = res.score >= res.thresh;
      toast(`已用这张图 ${res.size[0]}×${res.size[1]} 当模板，匹配分 ${res.score.toFixed(2)}`
            + (Math.abs(res.scale - 1) > 0.01 ? `（缩放 ${res.scale.toFixed(2)}×）` : "")
            + (ok ? "" : `，低于门限 ${res.thresh.toFixed(2)}：换个更清楚的名字牌截图，或把「人物匹配」调低`),
            !ok);
      refreshChar();
    } catch (err) {
      toast(err.message || "上传失败", true);
    } finally {
      charBusy = false;
      need.textContent = needTxt;
      need.classList.remove("busy");
    }
  }

  /* 点「上传人物图」先弹一个落点面板：一个虚线框同时支持 粘贴 / 拖入 / 点选文件。
     直接把文件对话框弹出来太硬——大部分人手里已经是剪贴板里的一张截图了。 */
  const pasteBox = $("pasteBox"), pasteZone = $("pasteZone");
  function openPaste() {
    pasteBox.classList.add("open");
    pasteZone.focus();                 // 焦点落在框上，Ctrl+V 一定粘到这里
  }
  function closePaste() {
    pasteBox.classList.remove("open");
    pasteZone.classList.remove("over");
  }
  /* 入口在「人物」那一行：没图时是虚线提示块，有图时点缩略图换一张。 */
  $("charNeed").addEventListener("click", openPaste);
  $("charTpl").addEventListener("click", openPaste);
  $("roiBtn").addEventListener("click", () => {
    if (roiCal) stopRoiCal(false);
    else startRoiCal();
  });
  $("pasteCancel").addEventListener("click", closePaste);
  pasteBox.addEventListener("mousedown", (e) => { if (e.target === pasteBox) closePaste(); });
  pasteZone.addEventListener("click", () => $("charFile").click());
  pasteZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("charFile").click(); }
  });
  /* 拖到虚线框里：只在本框内高亮，别让整页那层提示盖住它 */
  ["dragenter", "dragover"].forEach((ev) => pasteZone.addEventListener(ev, (e) => {
    e.preventDefault();
    e.stopPropagation();
    pasteZone.classList.add("over");
  }));
  pasteZone.addEventListener("dragleave", () => pasteZone.classList.remove("over"));
  pasteZone.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();             // 别让 document 的落点再处理一遍
    pasteZone.classList.remove("over");
    dropz.classList.remove("open");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) useCharImage(f);
  });

  $("charFile").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";                 // 清空 value，同一张图还能再传一次
    if (f) useCharImage(f);
  });

  /* Ctrl+V：剪贴板里有图就直接当模板。焦点在输入框/文本域时不抢——那边粘文字是正事。 */
  document.addEventListener("paste", (e) => {
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    const cd = e.clipboardData;
    if (!cd) return;
    let file = null;
    for (const it of (cd.items || [])) {
      if (it.kind === "file" && /^image\//.test(it.type || "")) { file = it.getAsFile(); break; }
    }
    if (!file) return;
    e.preventDefault();
    useCharImage(file);
  });

  /* 把图拖进页面：整页都是落点，拖动过程中铺一层提示 */
  let dragDepth = 0;
  const dropz = $("dropz");
  document.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes("Files")) return;
    dragDepth++;
    dropz.classList.add("open");
  });
  document.addEventListener("dragover", (e) => {
    if (!dragDepth) return;
    e.preventDefault();                       // 不拦的话浏览器会直接把图当页面打开
    e.dataTransfer.dropEffect = "copy";
  });
  document.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropz.classList.remove("open");
  });
  document.addEventListener("drop", (e) => {
    dragDepth = 0;
    dropz.classList.remove("open");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    e.preventDefault();
    useCharImage(f);
  });

  /* 缩略图右上角那个红叉：删掉模板。标记、分数、框全部归零，找人线程留在原地
     空转；清完再粘/拖一张就接着找，不用重启服务。 */
  $("charDel").addEventListener("click", async (e) => {
    e.stopPropagation();            // 别让缩略图的「点图换一张」跟着触发
    if (!confirm("删掉当前人物模板？")) return;
    try {
      const r = await (await fetch("/api/char/template",
                                   { method: "DELETE", cache: "no-store" })).json();
      showCharTpl(false);
      toast(r && r.thread === false
            ? "已删掉模板；找人线程刚才不在，已重新拉起"
            : "已删掉人物模板：再截一张名字牌粘进来就重新开始");
    } catch (err) {
      toast("删除失败", true);
    }
  });

  (function bindCharRange() {
    const inp = $("charRange"), val = $("charVal");
    let timer = null;
    const send = () => {
      charLockUntil = Date.now() + 800;
      fetch("/api/char/conf?v=" + inp.value, { cache: "no-store" })
        .then((r) => r.json())
        .then((r) => {
          if (typeof r.thresh !== "number") return;
          inp.value = r.thresh;
          val.textContent = Number(r.thresh).toFixed(2);
          refreshChar();
        })
        .catch(() => {});
    };
    inp.addEventListener("input", () => {
      val.textContent = Number(inp.value).toFixed(2);
      charLockUntil = Date.now() + 900;
      clearTimeout(timer);
      timer = setTimeout(send, 120);
    });
    inp.addEventListener("change", () => { clearTimeout(timer); send(); });
  })();

  function renderBars(vals) {
    document.querySelectorAll(".bar").forEach((el) => {
      const k = el.dataset.k;
      const v = vals ? vals[k] : null;
      const fillEl = el.querySelector(".btrack i");
      const txt = el.querySelector(".bv");
      if (v === null || v === undefined) {
        fillEl.style.width = "0%";
        txt.textContent = "—";
        el.classList.add("off");
        el.classList.remove("low");
        return;
      }
      el.classList.remove("off");
      const p = Math.min(100, Math.max(0, v));
      fillEl.style.width = p.toFixed(1) + "%";
      txt.textContent = p.toFixed(1) + "%";
      el.classList.toggle("low", (k === "hp" || k === "mp") && p < 30);
      if (k === "hp" || k === "mp") {
        // 黑竖线（喝药/喝蓝线）的位置由 --thr 驱动、跟三角对齐，这里只更新悬停说明里的数值
        const thr = el.querySelector(".btrack .thr");
        if (thr) {
          const isHp = k === "hp";
          const tv = Math.round(Number($(isHp ? "hpRange" : "mpRange").value) || (isHp ? 40 : 30));
          thr.title = isHp
            ? `喝药线 ${tv}%，血量掉到这条线就自动喝药。按住左右拖动调整`
            : `喝蓝线 ${tv}%，蓝量掉到这条线就自动喝蓝药。按住左右拖动调整`;
        }
      }
    });
  }

  /* ---- EXP 走势：数据记在服务端（explog.jsonl，保留 24h），
     页面刷新 / 服务重启都不丢，页面不开也在记。
     这里按所选窗口拉一次全量，之后靠 /api/bars 里的 exp_last 增量追加。
     纵轴按窗口内的实际范围自适应；固定 0~100 会看成一条贴着 100% 的直线。 */
  let EXP_WIN_MS = 8 * 3600 * 1000;   // 默认 8 小时；上次选过的档位存在本机浏览器里
  try {
    const saved = parseInt(localStorage.getItem("expWin") || "", 10);
    if ([3600000, 28800000, 86400000].includes(saved)) {
      EXP_WIN_MS = saved;
      $("expWin").value = String(saved);
    }
  } catch (e) { /* 隐私模式等拿不到 localStorage：用默认 8 时 */ }
  const expHist = [];             // [[t, v]]
  let expLastT = 0;

  function expTrim() {
    const cut = Date.now() - EXP_WIN_MS;
    while (expHist.length && expHist[0][0] < cut) expHist.shift();
  }

  function recordExp(p) {         // p: [t, v]，来自 /api/bars 的 exp_last
    if (!Array.isArray(p) || typeof p[1] !== "number" || typeof p[0] !== "number") return;
    if (p[0] <= expLastT) return; // 旧点/重复点跳过
    expLastT = p[0];
    expHist.push(p);
    expTrim();
    drawExpChart();
  }

  async function loadExpHistory() {
    try {
      const r = await (await fetch(`/api/exp?ms=${EXP_WIN_MS}`, { cache: "no-store" })).json();
      expHist.length = 0;
      (r.points || []).forEach((p) => {
        if (typeof p[1] === "number") expHist.push(p);
      });
      expLastT = expHist.length ? expHist[expHist.length - 1][0] : 0;
      drawExpChart();
    } catch (e) { /* 服务未就绪：等下一轮轮询再补 */ }
  }

  $("expWin").addEventListener("change", () => {
    EXP_WIN_MS = parseInt($("expWin").value, 10);
    try { localStorage.setItem("expWin", String(EXP_WIN_MS)); } catch (e) { /* 存不下就算了 */ }
    loadExpHistory();
  });

  /* 升级预估：按最近 30 分钟（窗口内不足就全用上）的平均涨速算还剩多久。
     只累计「涨」的增量、时间按整段算——站着挂机不涨的那段会把速度拉低，
     这才是「现实中还要多久」。升级瞬间掉档（dv 突降）不算负增长。 */
  function expEta(cur, now) {
    const from = Math.max(now - 30 * 60000, expHist.length ? expHist[0][0] : now);
    const pts = expHist.filter((p) => p[0] >= from);
    if (pts.length < 3) return null;
    const span = (pts[pts.length - 1][0] - pts[0][0]) / 1000;
    if (span < 30) return null;                    // 跨度太短，算出来全是噪声
    let gain = 0;
    for (let i = 1; i < pts.length; i++) {
      const dv = pts[i][1] - pts[i - 1][1];
      if (dv > 0) gain += dv;
    }
    const rate = gain / span;                      // %/秒
    if (!(rate > 1e-6)) return null;               // 完全没在涨
    return (100 - cur) / rate;                     // 秒
  }

  function fmtEta(sec) {
    if (!isFinite(sec) || sec <= 0) return "";
    if (sec < 60) return "不到 1 分钟";
    if (sec < 3600) return `约 ${Math.round(sec / 60)} 分钟`;
    if (sec < 86400) return `约 ${(sec / 3600).toFixed(1)} 小时`;
    return `约 ${(sec / 86400).toFixed(1)} 天`;
  }

  const hhmm = (ms) => {
    const d = new Date(ms);
    return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
  };

  function drawExpChart() {
    const cv = $("expChart");
    if (!cv) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = cv.clientWidth || 320, ch = cv.clientHeight || 46;
    const pw = Math.round(cw * dpr), ph = Math.round(ch * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const now = Date.now();
    // 数据还没攒满一个窗口时，横轴按实际跨度拉伸（最少 30 秒），
    // 别让刚记的几个点全挤在最右边看成一条缝；攒满后自然回到真实时间轴。
    const span = expHist.length ? now - expHist[0][0] : 0;
    const eff = Math.min(EXP_WIN_MS, Math.max(span + 5000, 30000));
    const x = (t) => Math.max(0, Math.min(cw, cw * (1 - (now - t) / eff)));
    // 底部留一条给时间刻度（左=窗口起点，右=现在），曲线只画在上面那部分
    const AXIS_H = 12;
    const bottom = ch - AXIS_H;
    ctx.strokeStyle = "rgba(120,113,108,.18)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, bottom - 0.5); ctx.lineTo(cw, bottom - 0.5); ctx.stroke();

    // 时间刻度：不管有没有数据都标出来，不然横轴看不出是几点到几点
    ctx.font = "9px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.fillStyle = "rgba(120,113,108,.9)";
    ctx.textBaseline = "bottom";
    ctx.textAlign = "left";
    ctx.fillText(hhmm(now - eff), 0, ch);
    ctx.textAlign = "right";
    ctx.fillText("现在 " + hhmm(now), cw, ch);

    if (expHist.length < 2) {
      $("expRange").textContent = expHist.length
        ? "采集中（每 5 秒一点，稍等）" : "采集中…";
      $("expNow").textContent = expHist.length ? expHist[0][1].toFixed(1) + "%" : "—";
      $("expEta").textContent = expHist.length ? "攒够点才算速度" : "—";
      return;
    }
    let rawLo = Infinity, rawHi = -Infinity;
    expHist.forEach((p) => { rawLo = Math.min(rawLo, p[1]); rawHi = Math.max(rawHi, p[1]); });
    let lo = rawLo, hi = rawHi;
    if (hi - lo < 0.5) { lo -= 0.3; hi += 0.3; }      // 几乎没变化时给点纵向余量
    const pad = 4;
    const y = (v) => bottom - pad - ((v - lo) / (hi - lo)) * (bottom - pad * 2);
    const line = (close) => {
      ctx.beginPath();
      expHist.forEach((p, i) => (i ? ctx.lineTo(x(p[0]), y(p[1])) : ctx.moveTo(x(p[0]), y(p[1]))));
      if (close) {
        ctx.lineTo(x(expHist[expHist.length - 1][0]), bottom);
        ctx.lineTo(x(expHist[0][0]), bottom);
        ctx.closePath();
      }
    };
    line(true);
    const g = ctx.createLinearGradient(0, 0, 0, ch);
    g.addColorStop(0, "rgba(101,163,13,.22)");
    g.addColorStop(1, "rgba(101,163,13,0)");
    ctx.fillStyle = g;
    ctx.fill();
    line(false);
    ctx.strokeStyle = "#65a30d";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    const last = expHist[expHist.length - 1];
    ctx.beginPath();
    ctx.arc(x(last[0]), y(last[1]), 2.2, 0, Math.PI * 2);
    ctx.fillStyle = "#65a30d";
    ctx.fill();

    // 脚注：当前经验 + 按最近涨速估的升级时间（图里那个 0→100% 是窗口范围，不是进度）
    const cur = last[1];
    const eta = expEta(cur, now);
    $("expNow").textContent = `当前 ${cur.toFixed(1)}%`;
    $("expEta").textContent = eta ? `${fmtEta(eta)}升级` : "没在涨，估不出";
    $("expEta").title = eta
      ? `按最近 30 分钟的平均涨速（站着挂机不涨的时间也算进去）估的，仅供参考`
      : "最近登记的点里经验没涨过：挂机没开、或者没在打怪";
    $("expRange").textContent = `${rawLo.toFixed(1)}% → ${rawHi.toFixed(1)}%`;
    $("expRange").title = `窗口内最低/最高：${rawLo.toFixed(2)}% → ${rawHi.toFixed(2)}%`;
  }

  let barsFail = 0;
  async function pollBars() {
    try {
      const r = await (await fetch("/api/bars", { cache: "no-store" })).json();
      barsCfg = r.bars || {};
      renderBars(r.values);
      recordExp(r.exp_last);      // 服务端记录的最新 EXP 点（重启/刷新不丢）
      barsFail = 0;
      try { sessionStorage.removeItem("selfReload"); } catch (e) {}
    } catch (e) {
      /* 服务未就绪：保持上次读数。连续失败 10 秒（25 次）说明页面本身坏了，
         交 selfReload 自愈刷新一次（selfReload 定义在文件末尾，函数声明会提升）。 */
      if (++barsFail > 25) selfReload("血条轮询连续失败");
    }
  }

  /* 标定框一直画在画面上（白框=判定 ROI，洋红框=整条槽，黄线=填充终点），
     不再给开关按钮。标定/自动定位两个按钮平时藏着，
     需要手动框坐标时在地址后面加 ?cal=1 才放出来。 */
  if (new URLSearchParams(location.search).has("cal")) $("calBox").hidden = false;

  $("calBtn").addEventListener("click", () => {
    if (barCal) cancelBarCal();
    else startBarCal();
  });

  /* 标定/自动定位两个按钮平时藏着，需要手动框坐标时在地址后面加 ?cal=1 才放出来。 */
  if (new URLSearchParams(location.search).has("cal")) $("calBox").hidden = false;

  $("autoBtn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    if (!grabberReady) { toast("还没抓到画面，先让游戏窗口在前台", true); return; }
    if (barCal) cancelBarCal();
    btn.disabled = true;
    btn.textContent = "定位中…";
    try {
      const res = await postJSON("/api/bars/autolocate", {});
      if (!res.ok) throw new Error(res.msg || "没找到");
      barsCfg = res.bars || {};
      toast("已自动定位三条槽");
      await pollBars();
    } catch (err) {
      toast(err.message || "自动定位失败", true);
    } finally {
      btn.disabled = false;
      btn.textContent = "自动定位";
    }
  });

  /* ---------- 删除二次确认弹窗 ---------- */
  function askDelete(id) {
    const m = masks.find((x) => x.id === id);
    if (!m) return;
    $("cDesc").textContent =
      `区域 ${pct(m.x1)}, ${pct(m.y1)} → ${pct(m.x2)}, ${pct(m.y2)}，删除后立即生效并写入 masks.json。`;
    confirmId = id;
    $("confirmBox").classList.add("open");
  }

  function closeConfirm() {
    confirmId = null;
    $("confirmBox").classList.remove("open");
  }

  $("cCancel").addEventListener("click", closeConfirm);
  $("confirmBox").addEventListener("click", (e) => {
    if (e.target === $("confirmBox")) closeConfirm();
  });
  $("cOk").addEventListener("click", async () => {
    const id = confirmId;
    closeConfirm();
    if (id) await deleteMask(id);
  });

  /* ---------- 右键菜单 ---------- */
  function closeCtx() {
    ctxMenu.classList.remove("open");
    ctxHitId = null;
  }

  function openCtx(x, y, hitId) {
    ctxHitId = hitId;
    const overHud = lastCtxPoint && window.navHudBoxNorm
      && lastCtxPoint.x >= window.navHudBoxNorm[0] && lastCtxPoint.x <= window.navHudBoxNorm[2]
      && lastCtxPoint.y >= window.navHudBoxNorm[1] && lastCtxPoint.y <= window.navHudBoxNorm[3];
    const items = overHud && window.navHudHasBox
      ? [{ act: "navdel", label: "删除小地图匹配和框选", danger: true }]
      : [
          ...(window.navHudHasBox || window.navAvailable === false
              ? [] : [{ act: "navhud", label: "框选小地图区域" }]),
          { act: "add", label: "添加排除区域" },
          ...(hitId ? [
            { act: "edit", label: "编辑此选区" },
            { act: "del", label: "删除此选区", danger: true },
          ] : []),
          { sep: true },
          { act: "toggle", label: `排除检测：${maskOn ? "开" : "关"}` },
        ];
    ctxMenu.innerHTML = items.map((it) => it.sep ? "<hr/>"
      : `<button data-act="${it.act}"${it.danger ? ' class="danger"' : ""}>${it.label}</button>`).join("");
    ctxMenu.classList.add("open");
    const r = ctxMenu.getBoundingClientRect();
    ctxMenu.style.left = Math.max(6, Math.min(x, innerWidth - r.width - 8)) + "px";
    ctxMenu.style.top = Math.max(6, Math.min(y, innerHeight - r.height - 8)) + "px";
  }

  ctxMenu.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const act = btn.dataset.act, hitId = ctxHitId;
    closeCtx();
    if (act === "navhud") {
      window.dispatchEvent(new Event("nav-guide-step1"));
      startMmCal("navbox");
    } else if (act === "navdel") {
      window.dispatchEvent(new Event("nav-del-map"));
    } else if (act === "add") {
      addArmed = true;
      if (!maskOn) await setMaskOn(true);
      if (!editMode) { editMode = true; updateMaskUI(); }
      toast("在画面上按住拖拽，画出一块新区域");
    } else if (act === "edit" && hitId) {
      enterEdit(hitId);
    } else if (act === "del" && hitId) {
      askDelete(hitId);
    } else if (act === "toggle") {
      await setMaskOn(!maskOn);
      toast(maskOn ? "排除检测已开启" : "排除检测已关闭（全画面识别）");
    }
  });

  document.addEventListener("pointerdown", (e) => {
    if (ctxMenu.classList.contains("open") && !ctxMenu.contains(e.target)) closeCtx();
  }, true);
  window.addEventListener("blur", closeCtx);

  /* ---------- 画布交互 ---------- */
  maskLayer.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (roiCal || mmCal) return;
    const p = toNorm(e);
    const hit = masks.slice().reverse().find((m) => inside(m, p));
    lastCtxPoint = p;
    openCtx(e.clientX, e.clientY, hit ? hit.id : null);
  });

  maskLayer.addEventListener("dblclick", (e) => {
    if (!maskOn || roiCal) return;
    const p = toNorm(e);
    const hit = masks.slice().reverse().find((m) => inside(m, p));
    if (hit) enterEdit(hit.id);          // 双击选区 -> 进入编辑模式
    else if (editMode) exitEdit();       // 双击空白 -> 退出编辑模式
  });

  maskLayer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (!maskOn && !barCal && !roiCal) return;
    e.preventDefault();
    maskLayer.setPointerCapture(e.pointerId);
    const p = toNorm(e);
    if (roiCal) {                        // 调范围：拖上边界 / 下边界 / 整条带走
      drag = { mode: "roi", edge: roiHit(p) || "band", start: p, orig: { ...roi } };
      drawMasks();
      return;
    }
    if (barCal) {                        // 标定模式：任何拖拽都是在画这一条的框
      drag = { mode: "bar", kind: barCal, start: p, cur: p };
      drawMasks();
      return;
    }
    if (!editMode) return;               // 默认不可编辑：只能双击选区 / 右键菜单进入

    if (addArmed) {                      // 右键"添加"后的一次性画新框
      addArmed = false;
      selId = null;
      drag = { mode: "new", start: p, cur: p };
      drawMasks();
      return;
    }

    const sel = masks.find((m) => m.id === selId);
    if (sel && hitDelBtn(sel, p)) { askDelete(sel.id); return; }
    if (sel) {
      const h = hitHandle(sel, p);
      if (h >= 0 && h !== 4) {
        drag = { mode: "resize", id: sel.id, handle: h, orig: { ...sel }, start: p };
        return;
      }
      if (h === 4 || inside(sel, p)) {   // 中心点 / 框内 = 拖动整框
        drag = { mode: "move", id: sel.id, orig: { ...sel }, start: p };
        drawMasks();
        return;
      }
    }
    // 点到别的选区：切换编辑目标；点空白：什么都不做（不画新框）
    const hit = masks.slice().reverse().find((m) => inside(m, p));
    if (hit) {
      selId = hit.id;
      drag = { mode: "move", id: hit.id, orig: { ...hit }, start: p };
      drawMasks();
    }
  });

  maskLayer.addEventListener("pointermove", (e) => {
    if (!maskOn && !barCal && !roiCal) return;
    const p = toNorm(e);
    if (roiCal) {
      if (drag && drag.mode === "roi") {
        const o = drag.orig;
        if (drag.edge === "top") {
          roi.y1 = Math.min(clamp01(p.y), o.y2 - ROI_MIN_H);
        } else if (drag.edge === "bottom") {
          roi.y2 = Math.max(clamp01(p.y), o.y1 + ROI_MIN_H);
        } else if (drag.edge === "left") {
          roi.x1 = Math.min(clamp01(p.x), o.x2 - ROI_MIN_W);
        } else if (drag.edge === "right") {
          roi.x2 = Math.max(clamp01(p.x), o.x1 + ROI_MIN_W);
        } else {                        // 抓范围中间：整块平移，宽高不变
          const dx = Math.min(Math.max(p.x - drag.start.x, -o.x1), 1 - o.x2);
          const dy = Math.min(Math.max(p.y - drag.start.y, -o.y1), 1 - o.y2);
          roi.x1 = o.x1 + dx; roi.x2 = o.x2 + dx;
          roi.y1 = o.y1 + dy; roi.y2 = o.y2 + dy;
        }
        drawMasks();
        return;
      }
      const h = roiHit(p);
      maskLayer.style.cursor =
        (h === "top" || h === "bottom") ? "ns-resize"
        : (h === "left" || h === "right") ? "ew-resize"
        : h === "band" ? "move" : "crosshair";
      return;
    }
    if (barCal) {
      maskLayer.style.cursor = "crosshair";
      if (!drag) return;                 // 标定时不参与选区命中判断
    }
    if (!drag) {
      const sel = masks.find((m) => m.id === selId);
      let cur = "default";
      if (editMode && sel && hitDelBtn(sel, p)) cur = "pointer";
      else if (editMode && sel) {
        const h = hitHandle(sel, p);
        cur = h >= 0 ? HANDLE_CURSORS[h]
          : inside(sel, p) ? "move" : "default";
      }
      if (cur === "crosshair" && masks.some((m) => inside(m, p))) {
        cur = editMode ? "move" : "pointer";
      }
      maskLayer.style.cursor = cur;
      return;
    }
    if (drag.mode === "new" || drag.mode === "bar") { drag.cur = p; drawMasks(); return; }
    const m = masks.find((x) => x.id === drag.id);
    if (!m) return;
    if (drag.mode === "move") {
      const dx = Math.min(Math.max(p.x - drag.start.x, -drag.orig.x1), 1 - drag.orig.x2);
      const dy = Math.min(Math.max(p.y - drag.start.y, -drag.orig.y1), 1 - drag.orig.y2);
      m.x1 = drag.orig.x1 + dx; m.x2 = drag.orig.x2 + dx;
      m.y1 = drag.orig.y1 + dy; m.y2 = drag.orig.y2 + dy;
    } else {
      Object.assign(m, resizeRect(drag.orig, drag.handle, p));
    }
    drawMasks();
  });

  maskLayer.addEventListener("pointerup", () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    if (d.mode === "skill") {
      commitSkills();                      // 松手落库：后端马上按新范围判定
      return;
    }
    if (d.mode === "roi") {
      const moved = ["x1", "y1", "x2", "y2"].some((k) => Math.abs(roi[k] - d.orig[k]) > 1e-4);
      if (moved) saveRoi();             // 松手即存：后端立刻按新范围重找，能马上看到效果
      else drawMasks();
      return;
    }
    if (d.mode === "bar") {
      commitBar(d);
      return;
    }
    if (d.mode === "new") {
      const r = normRect(d.start.x, d.start.y, d.cur.x, d.cur.y);
      if (r.x2 - r.x1 < MIN_N || r.y2 - r.y1 < MIN_N) { drawMasks(); return; }  // 误点
      commitAdd(r);
    } else {
      const m = masks.find((x) => x.id === d.id);
      if (!m) { drawMasks(); return; }
      const o = d.orig;
      const same = ["x1", "y1", "x2", "y2"].every((k) => Math.abs(m[k] - o[k]) < 1e-4);
      if (same) { drawMasks(); return; } // 只是点选了一下，没有真的拖动
      commitUpdate(m);
    }
  });
  maskLayer.addEventListener("pointercancel", () => { drag = null; drawMasks(); });

  document.addEventListener("keydown", (e) => {
    if ($("pasteBox").classList.contains("open")) {
      if (e.key === "Escape") { closePaste(); return; }
    }
    if ($("confirmBox").classList.contains("open")) {
      if (e.key === "Escape") closeConfirm();
      return;
    }
    if (e.key === "Escape") {
      if (mmCal) { stopMmCal(false); return; }
      if (roiCal) { stopRoiCal(true); return; }
      if (barCal) { cancelBarCal(); return; }
      if (ctxMenu.classList.contains("open")) { closeCtx(); return; }
      if (editMode) exitEdit();
      return;
    }
    if (!editMode || !selId) return;
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea") return;
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      askDelete(selId);                  // 键盘删除同样走二次确认
    }
  });

  async function loadMasks() {
    try {
      const r = await (await fetch("/api/masks", { cache: "no-store" })).json();
      masks = r.masks || [];
      maskOn = r.on !== false;
    } catch (e) { /* 服务未就绪时保持空 */ }
    selId = null;
    editMode = false;
    updateMaskUI(); layoutLayer();
  }

  /* 远端先测带宽再定码率；本机直连不用测（局域网几十兆，随便给）。
     这一步会多花 1~3 秒，但换来的是"码流永远小于链路"，才是真的不卡。 */
  refresh();
  drawExpChart();                    // 先把画布按实际宽度铺好，别等第一个数据点

  if (window.ResizeObserver) new ResizeObserver(layoutLayer).observe(tile);
  let relinkTimer = null;
  window.addEventListener("resize", () => {
    layoutLayer();
    drawExpChart();                  // 面板宽度会跟着变，画布要重设分辨率再画
    clearTimeout(relinkTimer);
    relinkTimer = setTimeout(() => {
      if (paused) return;
      if (wantStreamW() !== curStreamW) refresh();   // 只换尺寸，不动帧率
    }, 500);
  });
  loadMasks();

  /* MJPEG 每来一帧都会触发 load（Chrome 里偶尔一次都不触发，所以这里只做
     "有就顺手校正一下" 的事，不拿它当心跳）。badge 由 /api/stats 的轮询统一维护。 */
  view.addEventListener("load", () => {
    const [fw, fh] = frameSize();
    if (fw && (fw !== lastNW || fh !== lastNH)) layoutLayer();
    window.dispatchEvent(new Event("nav-frame-size"));
  });

  $("toggle").addEventListener("click", () => {
    paused = !paused;
    $("toggle").textContent = paused ? "继续" : "暂停";
    refresh();
    if (paused) { $("badge").textContent = "已暂停"; $("dot").className = "dot"; }
  });

  $("focusBtn").addEventListener("click", async () => {
    $("focusBtn").disabled = true;
    try {
      const r = await (await fetch("/api/window/focus", { cache: "no-store" })).json();
      toast(r.ok ? "游戏已前置" : (r.msg || "前置失败"), !r.ok);
    } catch (e) {
      toast("前置失败：服务未响应", true);
    } finally {
      $("focusBtn").disabled = false;
    }
  });

  /* VM 鼠标直通：开启后，预览画面上的点击/拖动转发到虚拟机里的游戏窗口。
     坐标按画面内归一化位置取（toNorm），乘上画面尺寸发给 VM 代理，
     代理那边负责定位游戏窗口、换算成真实屏幕坐标再注入。 */
  let vmMouseOn = false;
  let vmMouseLastMove = 0;
  async function vmMouseSend(x, y, btn, down) {
    const [fw, fh] = frameSize();
    if (!fw || !fh) return;
    try {
      const r = await postJSON("/api/vminput/mouse", { x: x * fw, y: y * fh, btn, down });
      if (!r.ok) toast("VM鼠标: " + (r.err || "发送失败"), true);
    } catch (e) {
      toast("VM鼠标: " + (e.message || "发送失败"), true);
    }
  }
  $("vmMouseBtn").addEventListener("click", async () => {
    if (!vmMouseOn) {
      try {
        const st = await (await fetch("/api/vminput", { cache: "no-store" })).json();
        if (!st.ok) { toast("VM 输入代理没应答：虚拟机里要跑着 启动.bat", true); return; }
        if (st.game_window === false) {
          toast("VM 里没找到游戏窗口（标题要含 冒险岛/MapleStory/mxdc），先开游戏再开 VM鼠标", true);
          return;
        }
      } catch (e) { toast("VM 鼠标状态查询失败", true); return; }
    }
    vmMouseOn = !vmMouseOn;
    $("vmMouseBtn").textContent = vmMouseOn ? "VM鼠标: 开" : "VM鼠标: 关";
    toast(vmMouseOn ? "VM鼠标已开启：在预览画面上点击/拖动即可" : "VM鼠标已关闭");
  });
  maskLayer.addEventListener("pointerdown", (e) => {
    if (!vmMouseOn) return;
    e.stopPropagation(); e.preventDefault();
    maskLayer.setPointerCapture(e.pointerId);
    const p = toNorm(e);
    vmMouseSend(p.x, p.y, e.button === 2 ? "right" : "left", true);
  }, true);
  maskLayer.addEventListener("pointermove", (e) => {
    if (!vmMouseOn) return;
    e.stopPropagation();
    const now = Date.now();
    if (now - vmMouseLastMove < 40) return;
    vmMouseLastMove = now;
    const p = toNorm(e);
    vmMouseSend(p.x, p.y, "", true);
  }, true);
  const vmMouseUp = (e) => {
    if (!vmMouseOn) return;
    e.stopPropagation(); e.preventDefault();
    const p = toNorm(e);
    vmMouseSend(p.x, p.y, e.button === 2 ? "right" : "left", false);
  };
  maskLayer.addEventListener("pointerup", vmMouseUp, true);
  maskLayer.addEventListener("pointercancel", vmMouseUp, true);
  maskLayer.addEventListener("contextmenu", (e) => {
    if (vmMouseOn) e.stopPropagation();
  }, true);

  // 画面断了通常就两种：窗口没了、窗口被最小化。最小化时角标变可点，
  // 点一下直接还原+前置，省得再去任务栏里翻——挂机最常撞的就是这个。
  $("badge").addEventListener("click", async () => {
    if (grabberReady || !$("badge").classList.contains("clickable")) return;
    try {
      const r = await (await fetch("/api/window/focus", { cache: "no-store" })).json();
      toast(r.ok ? "窗口已还原" : (r.msg || "还原失败"), !r.ok);
    } catch (e) {
      toast("还原失败：服务未响应", true);
    }
  });

  let filterTimer = null;
  $("filter").addEventListener("input", (e) => {
    clearTimeout(filterTimer);
    filterTimer = setTimeout(() => {
      fetch("/api/detect/filter?name=" + encodeURIComponent(e.target.value.trim()),
            { cache: "no-store" });
    }, 250);
  });

  /* ---------- 识别冷启动进度 ----------
     点开「识别」不等于马上有框：要先导入 ultralytics、加载/编译 OpenVINO 模型、
     再跑通第一帧，几秒到十几秒。这段空窗期以前只显示「识别: 开」，看着像点了没反应。
     现在按钮文字和底色直接当进度条用，旁边（检测耗时那格）显示阶段 + 已用秒数。 */
  let detProgTimer = null;

  function paintDet(p) {
    const btn = $("detect");
    if (!p) return;
    const busy = !!p.enabled && (p.loading || p.stage === "error");
    if (busy) {
      const fail = p.stage === "error";
      // 模型好了但游戏窗口不在：后端会把进度按在 40% 不再涨（建模已完成、
      // 卡在抓不到画面这一步），按钮直说在等窗口，别让人以为马上就好
      const waiting = !fail && !!p.waiting;
      const pct = Math.max(0, Math.min(99, p.pct || 0));
      btn.textContent = fail ? "识别: 失败" : (waiting ? "识别: 等窗口" : `识别: ${pct}%`);
      btn.title = p.waiting || `${p.label || "启动中"}（${pct}%，估算）`;
      btn.style.setProperty("--p", pct + "%");
      const secs = ((p.elapsed_ms || 0) / 1000).toFixed(1);
      $("dms").textContent = fail
        ? (p.waiting || "启动失败")
        : (waiting ? `${p.waiting} · ${secs}s`
                   : `${p.label || "启动中"}… ${secs}s`);
      $("dms").className = "v" + (fail ? " warn" : "");
    } else {
      btn.style.removeProperty("--p");
      btn.textContent = p.enabled ? "识别: 开" : "识别: 关";
      btn.title = p.waiting || "";
    }
    btn.className = (p.enabled ? "on" : "") + (busy ? " loading" : "");
  }

  async function pollDetProg() {
    try {
      const p = await (await fetch("/api/detect/progress", { cache: "no-store" })).json();
      paintDet(p);
      if (!p.loading) stopDetProg();     // 就绪 / 关掉 / 失败：不用再快轮询
    } catch (e) { /* 服务重启中，下一轮再说 */ }
  }
  function startDetProg() {
    if (detProgTimer) return;
    pollDetProg();
    detProgTimer = setInterval(pollDetProg, 250);
  }
  function stopDetProg() {
    if (detProgTimer) { clearInterval(detProgTimer); detProgTimer = null; }
  }

  $("detect").addEventListener("click", async () => {
    $("detect").disabled = true;
    try {
      const r = await (await fetch("/api/detect/toggle", { cache: "no-store" })).json();
      paintDet(r);
      if (r.loading) startDetProg(); else stopDetProg();
    } finally {
      $("detect").disabled = false;
    }
  });

  /* 识别模式：固定按硬件分类，选项来自后端 MODES，选择即切换模型。 */
  const modelSel = $("modelSel");
  const BUILTIN_MODELS = [{ key: "amd_gpu", label: "AMD 显卡" },
                         { key: "nvidia_gpu", label: "英伟达显卡" },
                         { key: "cpu", label: "纯 CPU" },
                         { key: "intel_gpu", label: "英特尔 GPU" }];
  function fillModels(list, mode) {
    modelSel.replaceChildren(...list.map((m) => {
      const o = document.createElement("option");
      o.value = m.key; o.textContent = m.label;
      return o;
    }));
    if (list.some((m) => m.key === mode)) modelSel.value = mode;
  }
  async function loadModels() {
    try {
      const resp = await fetch("/api/detect/models", { cache: "no-store" });
      if (!resp.ok) throw new Error(String(resp.status));
      const r = await resp.json();
      fillModels(r.models && r.models.length ? r.models : BUILTIN_MODELS, r.mode);
    } catch (e) {
      // 服务是旧代码（没有模型清单接口）时，至少保留这四类可选的列表框
      fillModels(BUILTIN_MODELS, "cpu");
    }
  }
  loadModels();
  modelSel.addEventListener("change", async () => {
    modelSel.disabled = true;
    try {
      const key = modelSel.value;
      const resp = await fetch("/api/detect/models?select=" + encodeURIComponent(key),
                               { cache: "no-store" });
      if (resp.ok) {
        const r = await resp.json();
        if (r.mode && r.mode !== key) modelSel.value = r.mode;
      } else {
        const r = await (await fetch("/api/detect/mode?m=" + encodeURIComponent(key),
                                     { cache: "no-store" })).json();
        if (r.mode && r.mode !== key) modelSel.value = r.mode;
      }
      startDetProg();     // 切到没加载过的模型要现编译，进度条得跟着出现
      toast("模型已切换：" + modelSel.selectedOptions[0].textContent);
    } catch (e) {
      toast("切换失败：" + e);
    } finally {
      modelSel.disabled = false;
    }
  });

  /* 检测频率：给检测循环踩刹车。省的 CPU 占用，不是单帧耗时——单帧还是 66ms，
     只是不再一秒跑 15 次。刹车期间画面保持上一次的框，本来就只在推理后刷新。 */
  const onlyMobSwitch = $("onlyMobSwitch");
  onlyMobSwitch.addEventListener("change", async () => {
    onlyMobSwitch.disabled = true;
    try {
      const r = await (await fetch("/api/detect/onlymob?on=" + (onlyMobSwitch.checked ? 1 : 0),
                                   { cache: "no-store" })).json();
      onlyMobSwitch.checked = r.only_mob;
      toast(r.only_mob ? "只识别怪物（mob/boss）" : "识别全部类别");
    } catch (e) { toast("设置失败: " + e, true); }
    finally { onlyMobSwitch.disabled = false; }
  });

  const vmWindowSel = $("vmWindowSel");
  let vmWindowSaving = false;
  let vmWindowSig = "";

  function paintVmWindows(list, selected) {
    if (!Array.isArray(list) || !selected) return;
    const sig = JSON.stringify([list, selected]);
    if (sig === vmWindowSig) return;
    vmWindowSig = sig;
    const titles = list.map((v) => v.title);
    if (!titles.includes(selected)) titles.unshift(selected);
    const names = new Map(list.map((v) => [v.title, v.name || v.title]));
    vmWindowSel.innerHTML = "";
    titles.forEach((title) => {
      const option = document.createElement("option");
      option.value = title;
      option.textContent = names.get(title) || title;
      option.title = title;
      vmWindowSel.appendChild(option);
    });
    vmWindowSel.value = selected;
  }

  vmWindowSel.addEventListener("change", async () => {
    if (vmWindowSaving || !vmWindowSel.value) return;
    vmWindowSaving = true;
    vmWindowSel.disabled = true;
    try {
      const r = await (await fetch("/api/capture/vm?title=" + encodeURIComponent(vmWindowSel.value),
                                   { cache: "no-store" })).json();
      if (!r.ok) throw new Error(r.msg || "切换失败");
      paintVmCapture(r.capture);
      toast("已切换并保存虚拟机：" + vmWindowSel.options[vmWindowSel.selectedIndex].textContent);
    } catch (e) { toast("虚拟机切换失败：" + e, true); }
    finally {
      vmWindowSel.disabled = false;
      vmWindowSaving = false;
    }
  });

  const captureSourceSel = $("captureSourceSel");
  let captureSourceSaving = false;

  const captureSel = $("captureSel");
  const vmWindowRow = $("vmWindowRow");
  const vmCaptureRow = $("vmCaptureRow");
  const localCaptureRow = $("localCaptureRow");

  function updateCapturePanels() {
    const udp = captureSourceSel.value === "udp";
    vmWindowRow.hidden = udp;
    vmCaptureRow.hidden = udp;
    localCaptureRow.hidden = udp;
  }

  captureSel.addEventListener("change", async () => {
    captureSel.disabled = true;
    try {
      const r = await (await fetch("/api/capture/mode?m=" + encodeURIComponent(captureSel.value),
                                   { cache: "no-store" })).json();
      captureSel.value = r.prefer || captureSel.value;
      toast("采集画面已切换为：" + captureSel.options[captureSel.selectedIndex].textContent);
    } catch (e) { toast("采集画面切换失败：" + e, true); }
    finally { captureSel.disabled = false; }
  });

  updateCapturePanels();

  captureSourceSel.addEventListener("change", async () => {
    if (captureSourceSaving) return;
    captureSourceSaving = true;
    captureSourceSel.disabled = true;
    try {
      const r = await (await fetch("/api/capture/mode?m=" + encodeURIComponent(captureSourceSel.value),
                                   { cache: "no-store" })).json();
      if (r.prefer !== captureSourceSel.value) throw new Error("后端未切换");
      toast("画面来源已切换为：" + captureSourceSel.options[captureSourceSel.selectedIndex].textContent);
      updateCapturePanels();
    } catch (e) { toast("画面来源切换失败：" + e, true); }
    finally {
      captureSourceSel.disabled = false;
      captureSourceSaving = false;
    }
  });

  const vmCaptureWindow = $("vmCaptureWindow");
  const vmCaptureRegion = $("vmCaptureRegion");
  const vmOffsetX = $("vmOffsetX");
  const vmOffsetY = $("vmOffsetY");
  const vmOffsetState = $("vmOffsetState");
  let vmOffsetTimer = null;
  let vmOffsetDirty = false;
  let vmOffsetSaving = false;
  let vmOffsetRevision = 0;
  let vmOffsetPending = null;
  let vmOffsetFailures = 0;

  function readVmOffset() {
    return { x: Number(vmOffsetX.value), y: Number(vmOffsetY.value) };
  }

  function setVmOffsetState(text, warn = false) {
    vmOffsetState.textContent = text;
    vmOffsetState.className = "state" + (warn ? " warn" : "");
  }

  function paintVmCapture(c) {
    if (!c) return;
    vmCaptureWindow.textContent = (c.window_found ? "" : "未找到：") + c.window_title;
    vmCaptureWindow.title = c.window_title;
    const pos = Number.isFinite(c.left) && Number.isFinite(c.top)
      ? " · 屏幕 (" + c.left + "," + c.top + ")" : "";
    vmCaptureRegion.textContent =
      "窗口 " + c.client_width + "×" + c.client_height + " · 截取 "
      + c.region_width + "×" + c.region_height + pos
      + (c.window_too_small ? " · 窗口偏小，缩放兜底" : "");
    if (!vmOffsetDirty) {
      if (document.activeElement !== vmOffsetX) vmOffsetX.value = c.offset_x;
      if (document.activeElement !== vmOffsetY) vmOffsetY.value = c.offset_y;
    }
  }

  function queueVmOffsetSave(delay) {
    const v = readVmOffset();
    if (!Number.isFinite(v.x) || !Number.isFinite(v.y)) {
      setVmOffsetState("请输入整数", true);
      return;
    }
    vmOffsetPending = { rev: ++vmOffsetRevision, x: v.x, y: v.y };
    vmOffsetDirty = true;
    vmOffsetFailures = 0;
    setVmOffsetState("等待保存…");
    clearTimeout(vmOffsetTimer);
    vmOffsetTimer = setTimeout(runVmOffsetSave, delay);
  }

  async function runVmOffsetSave() {
    clearTimeout(vmOffsetTimer);
    if (vmOffsetSaving || !vmOffsetPending) return;
    const item = vmOffsetPending;
    vmOffsetSaving = true;
    setVmOffsetState("保存中…");
    try {
      const r = await (await fetch("/api/capture/offset?x=" + item.x + "&y=" + item.y,
                                   { cache: "no-store" })).json();
      if (!r.ok) throw new Error(r.msg || "保存失败");
      vmOffsetFailures = 0;
      if (item.rev === vmOffsetRevision) {
        vmOffsetPending = null;
        vmOffsetDirty = false;
        vmOffsetX.value = r.offset_x;
        vmOffsetY.value = r.offset_y;
        setVmOffsetState("已保存");
      } else {
        setVmOffsetState("等待保存…");
      }
      paintVmCapture(r.capture);
    } catch (e) {
      vmOffsetFailures += 1;
      setVmOffsetState("保存失败", true);
      toast("偏移保存失败：" + e, true);
      if (vmOffsetFailures >= 3) {
        vmOffsetPending = null;
        vmOffsetDirty = false;
      }
    } finally {
      vmOffsetSaving = false;
      if (vmOffsetPending) {
        clearTimeout(vmOffsetTimer);
        vmOffsetTimer = setTimeout(runVmOffsetSave, vmOffsetFailures ? 800 : 60);
      }
    }
  }

  [vmOffsetX, vmOffsetY].forEach((input) => {
    input.addEventListener("input", () => queueVmOffsetSave(350));
    input.addEventListener("change", () => queueVmOffsetSave(0));
  });

  const fpsSel = $("fpsSel");
  fpsSel.addEventListener("change", async () => {
    fpsSel.disabled = true;
    try {
      const r = await (await fetch("/api/detect/fps?v=" + fpsSel.value,
                                   { cache: "no-store" })).json();
      fpsSel.value = String(r.max_fps);
      toast(r.max_fps ? `检测频率上限 ${r.max_fps} 帧/秒` : "检测频率不限（跑满）");
    } catch (e) {
      toast("设置失败：" + e);
    } finally {
      fpsSel.disabled = false;
    }
  });

    /* ================= 测谎仪 ================= */
  const lieBtn = $("lieBtn"), lieStartBtn = $("lieStartBtn"), lieStopBtn = $("lieStopBtn");
  const lieLogBtn = $("lieLogBtn");
  const liePauseDetect = $("liePauseDetect"), lieStat = $("lieStat");
  const lieLogPanel = $("lieLogPanel"), lieLog = $("lieLog");
  let lieState = null;
  function paintLie(s) {
    if (!s) return;
    lieState = s;
    lieBtn.textContent = s.running ? "测谎: 运行中" : (s.auto ? "测谎: 开" : "测谎: 关");
    lieBtn.className = (s.auto || s.running) ? "on" : "";
    lieStartBtn.disabled = s.running;
    lieStopBtn.disabled = !s.running;
    liePauseDetect.checked = !!s.pause_detect;
    lieStat.textContent = s.running
      ? (s.stage === "loading" ? "加载模型" : (s.stage === "stopping" ? "停止中" : "跟踪中"))
      : (s.error ? ("错误: " + s.error) : (s.auto ? "监听中" : "待机"));
    if (!lieLogPanel.hidden) {
      lieLog.textContent = (s.log || []).join("\n");
      lieLog.scrollTop = lieLog.scrollHeight;
    }
  }
  async function pollLie() {
    try {
      const s = await (await fetch("/api/lie/status", { cache: "no-store" })).json();
      paintLie(s);
    } catch (e) { lieStat.textContent = "服务断开"; }
  }
  lieBtn.addEventListener("click", async () => {
    lieBtn.disabled = true;
    try {
      const s = await postJSON("/api/lie/set", { auto: !(lieState && lieState.auto) });
      paintLie(s);
    } catch (e) { toast("设置失败: " + e, true); }
    finally { lieBtn.disabled = false; }
  });
  lieStartBtn.addEventListener("click", async () => {
    lieStartBtn.disabled = true;
    try {
      const r = await postJSON("/api/lie/start", {});
      if (!r.ok) toast(r.msg || "启动失败", true); else toast("测谎已启动");
    } catch (e) { toast("启动失败: " + e, true); }
    finally { lieStartBtn.disabled = false; }
  });
  lieStopBtn.addEventListener("click", async () => {
    lieStopBtn.disabled = true;
    try {
      await postJSON("/api/lie/stop", {});
      toast("已请求停止测谎");
    } catch (e) { toast("停止失败: " + e, true); }
    finally { lieStopBtn.disabled = false; }
  });
  liePauseDetect.addEventListener("change", async () => {
    liePauseDetect.disabled = true;
    try {
      const s = await postJSON("/api/lie/set", { pause_detect: liePauseDetect.checked });
      paintLie(s);
    } catch (e) { toast("设置失败: " + e, true); }
    finally { liePauseDetect.disabled = false; }
  });
  lieLogBtn.addEventListener("click", () => {
    lieLogPanel.hidden = !lieLogPanel.hidden;
    if (!lieLogPanel.hidden) lieLogPanel.open = true;
    lieLogBtn.textContent = lieLogPanel.hidden ? "测谎日志" : "收起日志";
    if (!lieLogPanel.hidden) pollLie();
  });
  lieLogPanel.addEventListener("toggle", () => {
    if (!lieLogPanel.hidden) lieLogBtn.textContent = lieLogPanel.open ? "收起日志" : "测谎日志";
  });
  pollLie();
  setInterval(pollLie, 1000);

/* ================= 挂机（自动打怪） =================
     后端 /api/bot 拿参数和状态；滑块拖动只改显示，停手才发请求。
     状态行（挂机 · 攻击 Stump 140px）每 500ms 刷一次，节拍比 /api/stats 快一档，
     因为打怪动作变得比统计信息频繁得多。 */
  const botUI = {
    hp: [$("hpRange"), $("hpVal"), "hp_pct", (v) => `${Math.round(v)}%`],
    mp: [$("mpRange"), $("mpVal"), "mp_pct", (v) => `${Math.round(v)}%`],
  };
  let botLockUntil = 0;

  function paintBotVals() {
    for (const k in botUI) {
      const [inp, out, , fmt] = botUI[k];
      out.textContent = fmt(inp.value);
    }
    // 血线/蓝线同步画到 HP/MP 条上（--thr 驱动各自的三角和黑竖线）：
    // 拖滑块、拖三角、轮询回填都走这里，一处更新两边一致。
    const thrBars = [
      ['.bar[data-k="hp"]', "hpRange", 40],
      ['.bar[data-k="mp"]', "mpRange", 30],
    ];
    for (const [sel, rid, def] of thrBars) {
      const bar = document.querySelector(sel);
      if (!bar) continue;
      const v = Math.min(95, Math.max(10, Math.round(Number($(rid).value) || def)));
      bar.style.setProperty("--thr", v + "%");
    }
  }

  /* ---- 可折叠分组：默认收起，哪个组被点开过记在 localStorage；
     收起时标题右侧的状态摘要压缩成一行，展开与否都扫一眼可知关键值 ---- */
  document.querySelectorAll("details.group").forEach((d) => {
    const key = "grp:" + d.dataset.cap;
    if (localStorage.getItem(key) === "1") d.open = true;
    d.addEventListener("toggle", () => localStorage.setItem(key, d.open ? "1" : "0"));
  });

  /* 技能列表的状态（模块实现在后面「技能列表」一段）。提前声明：
     paintGroupSums 在脚本加载时就跑第一次，得让它读得到。 */
  let skillsNow = [];            // 当前技能配置（和后端 cfg.skills 同步）
  const SK_MAX = 5;              // 最多 5 个技能；卡片顺序就是优先触发顺序
  let activeSkillIndex = -1;     // 弹窗当前只展示这一个技能槽位
  let skillLockUntil = 0;        // 本地刚改过技能：这段时间别让轮询覆盖
  let skillSnap = "";            // 上次同步的 skills JSON（没变不重画）
  let skillK = 1;                // 当前画面 / 技能基准宽度的比例（数值上限要跟着缩放）
  let lastFrameW = 0, lastFrameH = 0;

  function paintGroupSums() {
    const key = (id) => { const el = $(id); const s = el ? el.textContent.trim() : ""; return s || (el && el.dataset.hint) || "—"; };
    const opt = (id) => { const el = $(id); return el && el.selectedOptions[0] ? el.selectedOptions[0].textContent : "—"; };
    const set = (id, txt) => { const el = $(id); if (el) el.textContent = txt; };
    set("sumDet", [
      key("detect").replace("识别: ", ""),
      key("confVal"), key("hitVal") + "帧", opt("fpsSel").replace("（跑满）", ""),
    ].join(" · "));
    set("sumSkills", skillsNow.length
      ? `${skillsNow.length}/${SK_MAX} 个 · 按列表顺序优先 · ` + skillsNow.map((s) => potKeyLabel(s.key) || "?").join(" ")
      : "未设置");
  }
  paintGroupSums();

  async function setBot(patch) {
    botLockUntil = Date.now() + 900;        // 这段时间内别让轮询把控件拽回去
    const r = await botFetch("/api/bot/set", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch) });
    return r.cfg;
  }

  /* 挂机接口的统一入口。存在的意义只有一个：后端跑的还是旧代码时（接口 404），
     报一句人话，而不是 "Cannot read properties of undefined (reading 'on')"。
     index.html 是每次从磁盘读的，页面会先于服务进程更新，这个错位很容易撞上。 */
  async function botFetch(url, opts) {
    const res = await fetch(url, Object.assign({ cache: "no-store" }, opts || {}));
    const body = await res.json().catch(() => null);
    if (res.status === 404) {
      throw new Error("服务端没有这个接口，说明它还在跑旧代码 —— 重启一次服务再刷新页面");
    }
    if (!res.ok || !body) {
      throw new Error(`服务端返回 ${res.status}` + (body && body.detail ? ` · ${body.detail}` : ""));
    }
    return body;
  }

  let botErrAt = 0;
  function botFail(e) {
    // 拖滑块会连发请求，同样的错别刷屏
    if (Date.now() - botErrAt < 4000) return;
    botErrAt = Date.now();
    toast("挂机设置失败：" + (e && e.message ? e.message : e));
  }

  for (const k in botUI) {
    const [inp, , key] = botUI[k];
    let timer = null;
    const send = () => { setBot({ [key]: Number(inp.value) }).catch(botFail); };
    inp.addEventListener("input", () => {
      paintBotVals();
      botLockUntil = Date.now() + 900;
      clearTimeout(timer);
      timer = setTimeout(send, 150);
    });
    inp.addEventListener("change", () => { clearTimeout(timer); send(); });
  }

  /* 血线/蓝线三角直接在条上拖：按住左右滑，松手落库。
     拖动时只是改对应滑块的值再派发 input/change，右侧滑块的保存、
     回显、botLock 防回弹逻辑原样生效，不写第二份。HP 管喝药、MP 管喝蓝。 */
  (() => {
    const bindThr = (barSel, rangeId) => {
      const bar = document.querySelector(barSel);
      const thr = bar && bar.querySelector(".btrack .thr");
      const track = bar && bar.querySelector(".btrack");
      if (!thr || !track) return;
      const range = $(rangeId);
      const snap = (clientX) => {
        const r = track.getBoundingClientRect();
        const raw = ((clientX - r.left) / r.width) * 100;
        return Math.min(95, Math.max(10, Math.round(raw / 5) * 5));   // 对齐滑块的 step=5
      };
      thr.addEventListener("pointerdown", (e) => {
        thr.setPointerCapture(e.pointerId);   // 拖出条外也持续收 move
        e.preventDefault();
        const move = (ev) => {
          const v = snap(ev.clientX);
          if (String(v) !== range.value) {
            range.value = v;
            range.dispatchEvent(new Event("input"));
          }
        };
        const up = () => {
          thr.removeEventListener("pointermove", move);
          thr.removeEventListener("pointerup", up);
          thr.removeEventListener("pointercancel", up);
          range.dispatchEvent(new Event("change"));   // 松手立刻保存一次
        };
        thr.addEventListener("pointermove", move);
        thr.addEventListener("pointerup", up);
        thr.addEventListener("pointercancel", up);
      });
    };
    bindThr('.bar[data-k="hp"]', "hpRange");
    bindThr('.bar[data-k="mp"]', "mpRange");
  })();

  /* 键位录制：点格子 → 按一个键 → 存进对应配置。共用一套逻辑的有——
     两条备用药水链（红/蓝，4 格）+ 五个动作键（攻击/跳跃/拾取/红药主键/蓝药主键）。
   键名收的是 KeyboardEvent.code，跟 bot.py 的 CODE_VK 白名单一一对应。 */
  const KEY_CODE_RE = /^(?:Key[A-Z]|Digit\d|Numpad\d|F(?:[1-9]|1[0-2])|Insert|Delete|Home|End|PageUp|PageDown|Shift(?:Left|Right)|Control(?:Left|Right)|Alt(?:Left|Right)|Space|Enter|Semicolon|Quote|Comma|Period|Slash|Backslash|BracketLeft|BracketRight|Minus|Equal)$/;

  function potKeyLabel(code) {
    return ({
      pot8: "8", pot9: "9", pot0: "0",      // 旧版 VK 名，老配置里还会出现
      Insert: "Ins", Delete: "Del", Home: "Home", End: "End",
      PageUp: "PgUp", PageDown: "PgDn", Space: "空格", Enter: "回车",
      ShiftLeft: "LSh", ShiftRight: "RSh",
      ControlLeft: "LCt", ControlRight: "RCt",
      AltLeft: "LAt", AltRight: "RAt",
    })[code]
      || (code.startsWith("Key") ? code.slice(3)
        : code.startsWith("Digit") ? code.slice(5)
        : code.startsWith("Numpad") ? "小" + code.slice(6)
        : code);
  }

  /* 槽 = 一个可录键的格子。get/set 读写当前值，commit 落库（发 /api/bot/set）。 */
  const ALL_SLOTS = [];
  let rec = null;         // 正在录的槽
  let botCfgNow = {};     // 最近一次轮询回来的挂机配置（动作键读值用）

  function makeSlot(el, get, set, commit) {
    const slot = {
      el, get, set, commit,
      paint() {
        const k = this.get() || "";
        el.classList.toggle("set", !!k);
        el.textContent = k ? potKeyLabel(k) : (el.dataset.hint || "");
      },
    };
    el.addEventListener("click", () => {
      if (rec) rec.el.classList.remove("rec");
      rec = slot;
      el.classList.add("rec");
    });
    ALL_SLOTS.push(slot);
    return slot;
  }

  // 药水链：4 格，存 pot_chain / mp_chain
  const CHAINS = [
    { root: $("potChain"), key: "pot_chain" },
    { root: $("mpChain"), key: "mp_chain" },
  ].filter((c) => c.root);
  CHAINS.forEach((c) => {
    c.slots = [...c.root.querySelectorAll(".slot")].map((el) => makeSlot(
      el,
      () => el.dataset.key || "",
      (v) => { el.dataset.key = v; },
      () => setBot({ [c.key]: c.slots.map((s) => s.el.dataset.key || "") }).catch(botFail),
    ));
  });
  function paintChain(chain, keys) {
    chain.slots.forEach((s, i) => {
      if (rec && rec.el === s.el) return;   // 正在录的这格别被轮询刷掉
      s.set((keys && keys[i]) || "");
      s.paint();
    });
  }
  function paintChains(cfg) {
    CHAINS.forEach((c) => paintChain(c, cfg ? cfg[c.key] : null));
  }

  // 动作键：单格（攻击键已并入技能列表，药水主键在血条卡片那排格子里，都不在这里）
  const ACTION_SLOTS = {};
  [["jumpKey", "jump_key", "AltLeft"],
   ["pickKey", "pick_key", "KeyZ"]].forEach(([id, cfgKey, dflt]) => {
    const el = $(id);
    if (!el) return;
    ACTION_SLOTS[cfgKey] = makeSlot(
      el,
      () => botCfgNow[cfgKey] || dflt,
      (v) => { botCfgNow[cfgKey] = v; },
      () => setBot({ [cfgKey]: botCfgNow[cfgKey] || dflt }).catch(botFail),
    );
  });
  function paintActionKeys() {
    Object.values(ACTION_SLOTS).forEach((s) => s.paint());
  }

  // 点到格子外面就取消录制，别让"录音机"一直开着（格子自己的 click 先建录制再冒泡到这里）
  document.addEventListener("click", (e) => {
    if (rec && !e.target.closest(".slot")) {
      rec.el.classList.remove("rec");
      rec.paint();
      rec = null;
    }
  });
  document.addEventListener("keydown", (e) => {
    if (!rec) return;
    e.preventDefault();                   // 录制期间别让 F5 之类触发浏览器行为
    const slot = rec;
    if (e.key === "Escape") {
      rec = null;
      slot.el.classList.remove("rec");
      slot.paint();
      return;
    }
    if (e.key === "Delete" || e.key === "Backspace") {
      rec = null;
      slot.el.classList.remove("rec");
      slot.set("");
      slot.paint();
      slot.commit();
      return;
    }
    if (e.repeat) return;
    // Alt/Ctrl 本身就是游戏要用的键（跳跃/攻击），录它们时修饰键是按着的，放行
    const isMod = /^(Alt|Control|Shift)(Left|Right)$/.test(e.code);
    if ((e.altKey || e.ctrlKey || e.metaKey) && !isMod) return;
    if (!KEY_CODE_RE.test(e.code)) {
      toast("这个键不支持，用字母 / 数字 / F1~F12 / Ins / Home 这类", true);
      return;
    }
    rec = null;
    slot.el.classList.remove("rec");
    slot.set(e.code);
    slot.paint();
    slot.commit();
  });
  $("inputSel").addEventListener("change", () => {
    setBot({ input: $("inputSel").value }).catch(botFail);
  });

  async function toggleBotFlag(key, btn) {
    btn.disabled = true;
    try {
      const on = !btn.classList.contains("on");
      await setBot({ [key]: on });
      btn.classList.toggle("on", on);
      btn.textContent = on ? "开" : "关";
    } catch (e) {
      botFail(e);
    } finally {
      btn.disabled = false;
    }
  }
  $("pickBtn").addEventListener("click", () => toggleBotFlag("pick", $("pickBtn")));
  function paintBotBtn(cfg) {
    $("botBtn").textContent = cfg.on ? "挂机: 开" : "挂机: 关";
    $("botBtn").className = cfg.on ? "on" : "";
  }

  function paintBotCfg(cfg) {
    botCfgNow = cfg;
    if (Date.now() > botLockUntil) {        // 正在拖滑块的这一下不覆盖
      $("hpRange").value = cfg.hp_pct;
      $("mpRange").value = cfg.mp_pct;
      $("inputSel").value = cfg.input;
      paintBotVals();
      paintChains(cfg);                   // 红/蓝备用药水键显示成键名
      paintActionKeys();                  // 跳跃/拾取/红蓝药主键
      syncSkills(cfg);                    // 技能卡片（没变不重画）
    }
    $("pickBtn").classList.toggle("on", !!cfg.pick);
    $("pickBtn").textContent = cfg.pick ? "开" : "关";
    paintBotBtn(cfg);
  }

  $("botBtn").addEventListener("click", async () => {
    $("botBtn").disabled = true;
    try {
      const r = await botFetch("/api/bot/toggle", { method: "POST" });
      paintBotBtn(r.cfg);
      toast(r.on ? "挂机已开启：血低喝药 · 按技能列表打范围内的怪（记得把游戏切回前台）"
                 : "挂机已关闭，按键已全部松开");
    } catch (e) {
      toast("切换失败：" + (e && e.message ? e.message : e));
    } finally {
      $("botBtn").disabled = false;
    }
  });

  /* ================= 外网穿透（一键） =================
     后端 /api/tunnel/start 自己起 cloudflared（没有就退 tunnelmole），公网地址从
     子进程输出里抓。这里管四件事：
       建立中  → 按钮本体当进度条（橙色从左往右灌，假进度到 92% 等地址）
       起来了  → 按钮变「复制外网链接」：点一下把手机版链接放进剪贴板
       关隧道  → 按钮旁的 ✕（开着外网时才出现）
       地址行  → 按钮下面那行，点一下同样能复制
     内网（手机连家里 WiFi 直连局域网地址）照常访问，全程不要口令。 */
  let wanTimer = null;
  let wanTries = 0;
  const WAN_WAIT_S = 8;   // 进度条走满的预期秒数（地址一般 3~8 秒出来）

  async function copyText(txt) {
    try {
      await navigator.clipboard.writeText(txt);
      return true;
    } catch (_) { /* 局域网 http 直连时没有 clipboard API */ }
    try {
      const ta = document.createElement("textarea");
      ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_) { return false; }
  }

  function paintWan(d) {
    const btn = $("wanBtn"), stop = $("wanStop"), line = $("wanLine");
    const waiting = d.running && !d.url && !d.err;   // 隧道活着但地址还没分下来
    btn.classList.toggle("on", !!d.running);
    btn.classList.toggle("busy", waiting);
    if (waiting) {
      btn.textContent = "外网: 建立中…";
      // 假进度：按已耗时灌到 92% 封顶。真实总时长估不准，进度条的意义是
      // 「没死机，还在动」；地址一到（或报错）会切到别的状态收尾
      btn.style.setProperty("--p",
        Math.min(92, (d.elapsed || 0) / WAN_WAIT_S * 100).toFixed(1) + "%");
    } else {
      btn.textContent = d.running ? "外网: 开" : "外网: 关";
      btn.style.removeProperty("--p");
    }
    stop.hidden = !(d.running || waiting);
    if (d.url) {
      line.dataset.url = d.mobile || d.url;
      line.classList.add("show");
      line.innerHTML = "手机打开 → <b>" + (d.mobile || d.url) + "</b>（点这里复制）";
      line.title = "桌面版：" + (d.desktop || d.url);
    } else if (d.err) {
      line.dataset.url = "";
      line.classList.add("show");
      line.textContent = "外网没起来：" + d.err;
    } else if (d.hint) {
      // 进程半路退了（网络/防火墙）：把它的最后一行输出当线索
      line.dataset.url = "";
      line.classList.add("show");
      line.textContent = "外网断了：" + d.hint;
    } else {
      line.dataset.url = "";
      line.classList.remove("show");
    }
  }

  async function wanPoll() {
    let d = null;
    try {
      d = await fetch("/api/tunnel", { cache: "no-store" }).then(r => r.json());
    } catch (_) { return; }
    paintWan(d);
    if (d.running && !d.url && !d.err && wanTries++ < 40) {
      wanTimer = setTimeout(wanPoll, 700);        // 等分配地址，最多约 28 秒
    } else if (d.running) {
      wanTimer = setTimeout(wanPoll, 5000);       // 起来了：5 秒看一眼进程还在不在
    } else {
      wanTimer = null;
    }
  }

  $("wanBtn").addEventListener("click", async () => {
    const btn = $("wanBtn");
    if (btn.classList.contains("busy")) return;   // 建立中不响应，别把节奏打断
    btn.disabled = true;
    try {
      const cur = await fetch("/api/tunnel", { cache: "no-store" }).then(r => r.json());
      if (cur.running && cur.url) {
        // 开着：点按钮 = 复制外网链接（手机版优先，分享给谁都能直接打开）
        const u = cur.mobile || cur.url;
        toast(await copyText(u) ? "已复制外网链接：" + u : u);
        return;
      }
      if (cur.running && !cur.url) {
        toast("正在建立公网地址，地址出来前别急…");
        return;
      }
      await postJSON("/api/tunnel/start", {});
      paintWan({ running: true, url: "", err: "", elapsed: 0 });  // 立刻进「建立中」
      toast("正在建立公网地址，按钮上的进度条会走完…");
      wanTries = 0;
      clearTimeout(wanTimer);
      wanTimer = setTimeout(wanPoll, 700);
    } catch (e) {
      toast("外网操作失败：" + (e && e.message ? e.message : e));
      wanPoll();
    } finally {
      btn.disabled = false;
    }
  });

  $("wanStop").addEventListener("click", async () => {
    $("wanStop").disabled = true;
    try {
      await postJSON("/api/tunnel/stop", {});
      clearTimeout(wanTimer); wanTimer = null;
      paintWan({ running: false, url: "", err: "" });
      toast("外网已关闭（地址失效，内网访问不受影响）");
    } catch (e) {
      toast("关闭失败：" + (e && e.message ? e.message : e));
      wanPoll();
    } finally {
      $("wanStop").disabled = false;
    }
  });

  $("wanLine").addEventListener("click", async () => {
    const u = $("wanLine").dataset.url;
    if (!u) return;
    toast(await copyText(u) ? "已复制：" + u : u);
  });

  /* ================= 技能列表 =================
     键位分组整个换成了技能：每个技能一张卡（快捷键 / 群攻单体 / 方向 / 可跳放），
     最多 5 个；卡片顺序 = 严格优先触发顺序（⠿ 拖动换位）。
     范围只填 宽 / 上 / 下（单位是画面像素，以人物身体中心为基准、按「朝右」量）。
     左/右不再单独填：以人物为中心 = 宽两边各一半，正前方 = 从人物中心往前量宽。
     选项里的 left/right 是旧值，clamp 会归类，这里不用管。
     画面上那条框由后端画（按人物实际朝向翻），但它只用来「看」，不能拖——
     以前在画面上拖框那套已经删掉。 */
  const skillList = $("skillList");
  const SK_DFLT = { key: "", type: "aoe", dir: "center", ground: [150, 150, 50, 40],
                    jump: false, jrect: [210, 210, 120, 40], cd_ms: 0 };

  /* 折叠 / 选中：都是**面板状态**，不进 botconf（那不是挂机参数）。
     - 折叠只收起「范围」那几行，键位/类型/方向留在头部照旧能改；
     - 选中 = 画面上的技能框只画这一张（其余先不画）。多张卡的范围框叠在一起
       时根本分不清哪条是自己正在拖的那条，这是用户要这个的直接原因。
     折叠按卡片下标存 localStorage，拖动排序/删除时会跟着重映射。 */
  let folded = new Set();
  try {
    const rawFold = JSON.parse(localStorage.getItem("skFold") || "[]");
    if (Array.isArray(rawFold)) {
      folded = new Set(rawFold.filter((x) => Number.isInteger(x) && x >= 0));
    }
  } catch (_) {}
  const saveFold = () => {
    try { localStorage.setItem("skFold", JSON.stringify([...folded])); } catch (_) {}
  };

  let skFocus = -1;                 // -1 = 没选中（画面上全画），>=0 = 只画这一张
  function paintFocus() {
    if (!skillList) return;
    [...skillList.querySelectorAll(".skcard")].forEach((c) => {
      const on = +c.dataset.i === skFocus;
      c.classList.toggle("on", on);
      const b = c.querySelector(".skpick");
      if (b) {
        b.textContent = on ? "◉" : "◎";
        b.title = on ? "已选中：画面只画这一张的范围（再点一下取消，恢复全画）"
                     : "只看这个技能的范围：点一下，画面上的框就只画这一张";
      }
    });
  }
  function setFocus(v) {
    skFocus = (Number.isInteger(v) && v >= 0) ? v : -1;
    paintFocus();
    // 后端拿这个值决定画哪个框；只动 UI 状态，cfg 一个字都不碰
    fetch("/api/ui/set", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skill_focus: skFocus }),
    }).catch(() => {});
  }
  // 刷新页面 / 重启服务后把上次选中的那张恢复回来（存在 data/ui.json）
  fetch("/api/ui", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      const f = d ? Number(d.skill_focus) : -1;
      if (Number.isInteger(f) && f >= 0) { skFocus = f; paintFocus(); }
    })
    .catch(() => {});

  // 把 [左,右,上,下] 收成这个方向的规范形态（和后端 bot.norm_skill_rect 一致）
  const normSkillRect = (r, dir) => {
    const h = Math.max(Number(r[0]) || 0, Number(r[1]) || 0);
    return dir === "front" ? [0, h, r[2], r[3]] : [h, h, r[2], r[3]];
  };

  function commitSkills() {
    skillLockUntil = Date.now() + 1200;
    skillSnap = JSON.stringify(skillsNow);
    setBot({ skills: skillsNow }).catch(botFail);
  }

  // 两份技能配置是不是「实质一样」：数字容差 1px，免得后端四舍五入后
  // 每轮轮询都把卡片重建一遍（正在数字框里打字时重建会丢焦点）
  function sameSkills(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    const near = (x, y) => Math.abs(Number(x) - Number(y)) <= 1;
    for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i];
      if (x.key !== y.key || x.type !== y.type || (x.dir || "center") !== (y.dir || "center")
          || !!x.jump !== !!y.jump || Number(x.cd_ms || 0) !== Number(y.cd_ms || 0)) return false;
      if (!x.ground.every((v, j) => near(v, y.ground[j]))) return false;
      if (!!x.jump && !x.jrect.every((v, j) => near(v, y.jrect[j]))) return false;
    }
    return true;
  }

  function syncSkills(cfg) {
    if (!Array.isArray(cfg.skills)) return;
    if (rec && rec.skSkill) return;             // 正在录快捷键
    if (Date.now() < skillLockUntil) return;    // 本地刚改过，等回包
    // 后端存的是「基准画面宽度 base_w」下的像素。换算到当前画面再显示，
    // 否则换分辨率或换系统缩放后，面板上的数字会和后端实际判定对不上。
    const bw = Number(cfg.base_w) || 0;
    const k = (bw > 0 && lastFrameW) ? lastFrameW / bw : 1;
    skillK = k;
    const sc = (r) => r.map((v) => Math.round(Number(v) * k));
    const next = cfg.skills.slice(0, SK_MAX).map((s) => {
      // 方向只有 center / front（旧配置的 both、left、right 后端已经归类过）
      const dir = s.dir === "front" ? "front" : "center";
      return {
        key: s.key || "", type: s.type || "aoe", dir,
        ground: sc(normSkillRect(s.ground || SK_DFLT.ground, dir)),
        jump: !!s.jump, jrect: sc(normSkillRect(s.jrect || SK_DFLT.jrect, dir)),
        cd_ms: Number(s.cd_ms) || 0,
      };
    });
    if (sameSkills(next, skillsNow)) {          // 只是回显：不重画，别打断输入
      skillSnap = JSON.stringify([cfg.skills, bw, Math.round(k * 1000)]);
      return;
    }
    skillsNow = next;
    skillSnap = JSON.stringify([cfg.skills, bw, Math.round(k * 1000)]);
    renderSkills();
  }

  // 改完别每动一下就往后端打：停手 250ms 再落库。滑块拖着的时候画面上的框
  // 要跟着变，所以这个间隔不能太长（以前是 400ms，拖起来明显滞后）。
  let skillCommitT = 0;
  function queueSkillCommit() {
    skillLockUntil = Date.now() + 1500;      // 拖动期间别让轮询把卡片重画（会跟手打架）
    clearTimeout(skillCommitT);
    skillCommitT = setTimeout(() => commitSkills(), 250);
  }

  function renderSkills() {
    if (!skillList) return;
    if (rec && rec.skSkill) return;             // 录键期间别把格子重建了
    skillList.textContent = "";
    skillsNow.slice(0, SK_MAX).forEach((s, i) => {
      if (i !== activeSkillIndex) return;       // 弹窗只画当前点击的那个槽位
      const card = document.createElement("div");
      // 三条滑块：宽 / 上 / 下（拖动时画面上那条框会跟着变）
      const numRow = (w) => `
        <div class="skgrid">
          <label class="skaxis skwide" title="范围总宽（像素）。以人物为中心：左右各占一半；正前方：从人物身体中心往前这么多">
            <span>宽</span>
            <input type="range" class="skr" data-w="${w}" data-a="w"
                   min="0" max="1200" step="1"><output>0</output>
          </label>
          <label class="skaxis" title="上边到人物身体中心多少像素">
            <span>上</span>
            <input type="range" class="skr" data-w="${w}" data-a="u"
                   min="0" max="600" step="1"><output>0</output>
          </label>
          <label class="skaxis" title="下边到人物身体中心多少像素">
            <span>下</span>
            <input type="range" class="skr" data-w="${w}" data-a="d"
                   min="0" max="600" step="1"><output>0</output>
          </label>
        </div>`;
      card.className = "skcard";
      card.dataset.i = i;
      card.innerHTML = `
        <div class="skhead">
          <span class="skhnd" title="按住拖动，调整优先触发顺序（排前面的先触发）">⠿</span>
          <button class="skfold" type="button" title="折叠 / 展开这张卡：只收起「范围」那几行，键位、类型、方向留在头部照旧能改">▾</button>
          <button class="slot skkey" type="button" data-hint="按键" title="这个技能的快捷键，跟游戏里的技能键位对应。点格子 → 按一个键即设置；Del 清空、Esc 取消"></button>
          <select class="sktype" title="技能类型标记；实际触发顺序严格按卡片排列，拖动 ⠿ 调整"><option value="aoe">群攻</option><option value="single">单体</option></select>
          <select class="skdir" title="以人物为中心：框左右对称，人物两侧都打，出手前不用转身；正前方：框从人物身体中心往前伸，只打面前那半边，出手前会先转身对正。两种都跟着人物朝向翻（画面上那条框 = 这一下真正能够着的区域）。"><option value="center">以人物为中心</option><option value="front">正前方</option></select>
          <button class="skpick" type="button" title="只看这个技能的范围">◎</button><span class="sktag" title="优先触发顺序">优先 ${i + 1}</span>
          <button class="skdel" type="button" title="删除这个技能">✕</button>
        </div>
        <div class="sksum"></div>
        <div class="skbody">
          <div class="skrow"><span>范围</span>${numRow("g")}</div>
          <span class="skhint"></span>
          <label class="skjump"><input type="checkbox" class="skjp"> 可跳放（空中施放：跳 → 100ms → 技能键）</label>
          <label class="skcd" title="这个技能自己的冷却（毫秒），照游戏里的 CD 填。没转好就顺延到列表里的下一个技能。0 = 不单独限（只有 150ms 的按键防抖底线）">
            技能CD <input type="number" class="skcdv" min="0" max="30000" step="50"> ms
          </label>
          <div class="skjbox">
            <div class="skrow"><span>跳放</span>${numRow("j")}</div>
            <span class="skjnote">这套只管「跳起来那一下」，和上面的地面范围完全独立。两套都实时画在左边的画面上：实线橙 = 地面，虚线青 = 跳放。</span>
          </div>
        </div>`;
      const at = () => skillsNow[i];
      // 折叠态（头部留着：键位/类型/方向都还能改）
      const foldBtn = card.querySelector(".skfold");
      const paintFold = () => {
        const f = folded.has(i);
        card.classList.toggle("fold", f);
        foldBtn.textContent = f ? "▸" : "▾";
      };
      paintFold();
      foldBtn.addEventListener("click", (e) => {
        e.stopPropagation();                 // 别把这一下当成「选中这张卡」
        if (folded.has(i)) folded.delete(i); else folded.add(i);
        saveFold();
        paintFold();
        if (!folded.has(i)) paintBars();      // 展开时把数字/摘要再对齐一次
        paintSum();
      });
      card.querySelector(".skpick").addEventListener("click", (e) => {
        e.stopPropagation();
        setFocus(skFocus === i ? -1 : i);
      });
      // 点卡片的空白处 = 选中它（画面上的框只画这一张）；再点一次取消
      card.addEventListener("click", (e) => {
        // 拖滑块、点下拉、录键、按删除 —— 都是控件自己的事，不当成选中
        if (e.target.closest("input, select, button, label, .skhnd")) return;
        setFocus(skFocus === i ? -1 : i);
      });
      // 快捷键格子：接进统一的键位录制（makeSlot）
      const keyEl = card.querySelector(".skkey");
      const slot = makeSlot(keyEl,
        () => at() && at().key,
        (v) => { if (at()) at().key = v; },
        () => { if (at()) commitSkills(); });
      slot.skSkill = true;
      slot.paint();
      card.querySelector(".sktype").value = s.type;
      card.querySelector(".skdir").value = s.dir === "front" ? "front" : "center";
      card.querySelector(".skjp").checked = !!s.jump;
      card.querySelector(".skjbox").style.display = s.jump ? "" : "none";
      const cdEl = card.querySelector(".skcdv");
      cdEl.value = s.cd_ms || 0;

      // 三条滑块：把当前值填回去（用户正在拖的那条不覆盖，免得跟手打架）。
      // 配置里存的是 [左,右,上,下]（按朝右量的规范形态），面板只露 宽/上/下，
      // 换算都收在 barVal / setBar 这一层，存盘的东西不用跟着改。
      const bars = [...card.querySelectorAll(".skr")];
      const arrOf = (el) => (el.dataset.w === "g" ? at().ground : at().jrect);
      const isFront = () => (at().dir || "center") === "front";
      const barVal = (el) => {
        const r = arrOf(el), a = el.dataset.a;
        if (a === "w") return Math.round(isFront() ? r[1] : r[0] + r[1]);
        return Math.round(a === "u" ? r[2] : r[3]);
      };
      const setBar = (el, v, max) => {
        const r = arrOf(el), a = el.dataset.a;
        const n = Math.max(0, Math.min(max, Math.round(v) || 0));
        if (a === "w") {
          if (isFront()) { r[0] = 0; r[1] = n; }
          else { const h = Math.round(n / 2); r[0] = h; r[1] = h; }
        } else if (a === "u") r[2] = n;
        else r[3] = n;
      };
      // 后端每个方向最多存 600px：居中模式的「宽」是两边之和（最多 1200），
      // 正前方的「宽」就是往前那 600，滑块量程得跟着变，不然拖过头会弹回来
      const barMax = (el) => {
        const w = el.dataset.a === "w" ? (isFront() ? 600 : 1200) : 600;
        return Math.max(60, Math.round(w * skillK));
      };
      const paintBars = () => {
        bars.forEach((el) => {
          el.max = barMax(el);
          const v = barVal(el);
          if (el.value !== String(v)) el.value = v;
          const out = el.parentElement.querySelector("output");
          if (out) out.textContent = v;
        });
      };
      // 方向不同，「宽」的含义也不同（总数 / 往前多少），把说明写清楚
      const hintEl = card.querySelector(".skhint");
      const paintHint = () => {
        hintEl.textContent = isFront()
          ? "正前方：宽从人物中心往前量，身后打不到"
          : "以人物为中心：宽的一半在左、一半在右";
      };
      // 折叠时的摘要行：和滑块上的数字同口径（地面那套；跳放有没有开单独标）
      const sumEl = card.querySelector(".sksum");
      const paintSum = () => {
        const t = at();
        if (!t || !sumEl) return;
        const g = t.ground || [0, 0, 0, 0];
        const wd = Math.round(isFront() ? (Number(g[1]) || 0)
                                       : (Number(g[0]) || 0) + (Number(g[1]) || 0));
        sumEl.textContent = `宽 ${wd} · 上 ${Math.round(Number(g[2]) || 0)}`
          + ` · 下 ${Math.round(Number(g[3]) || 0)}`
          + (t.jump ? " · 可跳放" : "")
          + (t.cd_ms ? ` · CD ${t.cd_ms}ms` : "");
      };
      paintBars(); paintHint(); paintSum();
      bars.forEach((el) => {
        el.addEventListener("input", () => {
          const t = at();
          if (!t) return;
          // 画面上的框由后端每帧按这份配置重画，拖到这里就等于拖着画面上的框
          setBar(el, Number(el.value), barMax(el));
          const out = el.parentElement.querySelector("output");
          if (out) out.textContent = barVal(el);
          queueSkillCommit();
        });
        // 松手立刻落库，不用等防抖那 250ms
        el.addEventListener("change", () => {
          clearTimeout(skillCommitT);
          if (at()) commitSkills();
        });
        // 滑块里按方向键别被全局键位录制抢走
        el.addEventListener("keydown", (e) => e.stopPropagation());
      });

      card.querySelector(".sktype").addEventListener("change", (e) => {
        if (!at()) return;
        at().type = e.target.value;
        commitSkills();
      });
      card.querySelector(".skdir").addEventListener("change", (e) => {
        if (!at()) return;
        at().dir = e.target.value;
        // 换方向后「宽」的含义变了（总数 ↔ 往前多少）：两套范围都收成新形态，
        // 免得数字看着没变、框却换了个位置
        const front = isFront();
        ["ground", "jrect"].forEach((key) => {
          const r = at()[key];
          const h = Math.round(Math.max(Number(r[0]) || 0, Number(r[1]) || 0));
          if (front) { r[0] = 0; r[1] = h; } else { r[0] = h; r[1] = h; }
        });
        paintBars(); paintHint(); paintSum();
        commitSkills(); drawMasks();
      });
      card.querySelector(".skjp").addEventListener("change", (e) => {
        if (!at()) return;
        at().jump = e.target.checked;
        card.querySelector(".skjbox").style.display = e.target.checked ? "" : "none";
        paintSum();
        commitSkills(); drawMasks();
      });
      cdEl.addEventListener("change", () => {
        if (!at()) return;
        const n = Math.max(0, Math.min(30000, Math.round(Number(cdEl.value) || 0)));
        at().cd_ms = n;
        cdEl.value = n;
        paintSum();
        commitSkills();
      });
      cdEl.addEventListener("keydown", (e) => e.stopPropagation());
      card.querySelector(".skdel").addEventListener("click", () => {
        skillsNow.splice(i, 1);
        // 折叠状态和选中项都按下标存，删掉一张后面整体前移，得跟着挪
        const nf = new Set();
        folded.forEach((x) => { if (x < i) nf.add(x); else if (x > i) nf.add(x - 1); });
        folded = nf; saveFold();
        if (skFocus !== -1) {
          setFocus(skFocus === i ? -1 : (skFocus > i ? skFocus - 1 : skFocus));
        }
        if (activeSkillIndex === i) closeSkillConfig();  // 删的就是当前弹窗这张，直接关
        commitSkills(); renderSkills();
      });
      skillList.appendChild(card);
    });
    paintFocus();               // 重建完把「选中的那张」标回去（卡片是新建的）
    paintSkillDock();
  }

  // 面板是折叠的：展开时画布才有宽度，那时候再画一次示意图
  const skillPanel = skillList && skillList.closest("details");
  if (skillPanel) skillPanel.addEventListener("toggle", () => { if (skillPanel.open) renderSkills(); });

  /* 右下角五个技能槽：点击弹出当前页面内的轻量配置窗；按住按钮拖动排序。 */
  const skillDock = $("skillDock");
  const skillModal = $("skillModal");
  const skillBtns = () => [...skillDock.querySelectorAll(".skdock-btn")];
  const freshSkill = () => ({ ...SK_DFLT, ground: [...SK_DFLT.ground], jrect: [...SK_DFLT.jrect] });
  let skillDrag = null;
  let suppressSkillClick = false;

  function paintSkillDock() {
    const buttons = skillBtns();
    buttons.forEach((btn, priorityIndex) => {
      const slotIndex = Number(btn.dataset.slot);
      const skill = skillsNow[slotIndex];
      const key = skill && skill.key ? potKeyLabel(skill.key) : "";
      const label = key || "未配置";
      const name = btn.firstChild.textContent.trim();
      btn.querySelector("small").textContent = key ? `快捷键：${key}` : label;
      btn.title = `点击配置${name}（${key ? `快捷键：${key}` : label}；当前优先 ${priorityIndex + 1}）；按住拖动按钮调整优先触发顺序`;
    });
    paintGroupSums();
  }

  function positionSkillPopup() {
    if (!skillModal.classList.contains("open")) return;
    const dockRect = skillDock.getBoundingClientRect();
    const viewportWidth = window.innerWidth, viewportHeight = window.innerHeight;
    const popupWidth = Math.min(440, viewportWidth - 24);
    skillModal.style.width = `${popupWidth}px`;
    const roomAbove = Math.max(160, dockRect.top - 18);
    const popupMaxHeight = Math.max(160, Math.min(620, Math.round(viewportHeight * .72), roomAbove));
    skillModal.style.maxHeight = `${popupMaxHeight}px`;
    const popupHeight = skillModal.offsetHeight;
    const left = Math.max(12, Math.min(viewportWidth - popupWidth - 12, dockRect.right - popupWidth));
    let top = dockRect.top - popupHeight - 10;
    if (top < 8) top = Math.min(dockRect.bottom + 10, viewportHeight - popupHeight - 8);
    skillModal.style.left = `${left}px`;
    skillModal.style.top = `${Math.max(8, Math.min(top, viewportHeight - popupHeight - 8))}px`;
  }

  function openSkillConfig(slotIndex, name) {
    if (!skillPanel || !skillModal || !Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= SK_MAX) return;
    const missing = slotIndex + 1 - skillsNow.length;
    if (missing > 0) {
      for (let count = 0; count < missing; count++) skillsNow.push(freshSkill());
      commitSkills();
    }
    activeSkillIndex = slotIndex;
    const displayName = name || `技能 ${slotIndex + 1}`;
    const titleEl = $("skillModalTitle");
    const hintEl = $("skillModalHint");
    if (titleEl) titleEl.textContent = `${displayName} 配置`;
    if (hintEl) hintEl.textContent = `只显示${displayName}的配置；按住拖动右下角技能按钮可调整优先触发顺序。`;
    renderSkills();
    setFocus(slotIndex);
    skillPanel.open = true;
    skillModal.classList.add("open");
    positionSkillPopup();
  }

  function closeSkillConfig() {
    if (!skillModal || !skillModal.classList.contains("open") || !skillPanel) return;
    skillModal.classList.remove("open");
    activeSkillIndex = -1;
    const titleEl = $("skillModalTitle");
    const hintEl = $("skillModalHint");
    if (titleEl) titleEl.textContent = "技能配置";
    if (hintEl) hintEl.textContent = "点击技能按钮弹出对应配置；按住并拖动按钮可调整优先触发顺序，最多配置 5 个技能。";
    paintSkillDock();
  }

  function skillDropIndexAt(clientX, clientY) {
    const hit = document.elementFromPoint(clientX, clientY);
    const hitButton = hit && hit.closest ? hit.closest(".skdock-btn") : null;
    if (hitButton && skillDock.contains(hitButton)) return skillBtns().indexOf(hitButton);
    const dockRect = skillDock.getBoundingClientRect();
    if (clientX < dockRect.left - 12 || clientX > dockRect.right + 12
        || clientY < dockRect.top - 12 || clientY > dockRect.bottom + 12) return -1;
    let bestIndex = -1, bestDistance = Infinity;
    skillBtns().forEach((button, buttonIndex) => {
      const rect = button.getBoundingClientRect();
      const centerX = rect.left + rect.width / 2;
      const centerY = rect.top + rect.height / 2;
      const distance = Math.hypot(clientX - centerX, clientY - centerY);
      if (distance < bestDistance) { bestDistance = distance; bestIndex = buttonIndex; }
    });
    return bestIndex;
  }

  function addSkillDragListeners() {
    document.addEventListener("pointermove", onSkillPointerMove, { passive: false });
    document.addEventListener("pointerup", onSkillPointerUp);
    document.addEventListener("pointercancel", onSkillPointerCancel);
  }

  function removeSkillDragListeners() {
    document.removeEventListener("pointermove", onSkillPointerMove);
    document.removeEventListener("pointerup", onSkillPointerUp);
    document.removeEventListener("pointercancel", onSkillPointerCancel);
  }

  function clearSkillDragVisual(drag) {
    removeSkillDragListeners();
    drag.button.classList.remove("dragging");
    drag.button.style.position = "";
    drag.button.style.zIndex = "";
    drag.button.style.pointerEvents = "";
    drag.button.style.transform = "";
    drag.button.style.willChange = "";
    drag.button.querySelectorAll("*").forEach((child) => { child.style.pointerEvents = ""; });
    skillBtns().forEach((button) => button.classList.remove("dragover"));
    skillDrag = null;
  }

  function applySkillOrder(fromIndex, toIndex) {
    if (!Number.isInteger(fromIndex) || !Number.isInteger(toIndex) || fromIndex < 0 || toIndex < 0
        || fromIndex >= SK_MAX || toIndex >= SK_MAX || fromIndex === toIndex) return;
    while (skillsNow.length <= Math.max(fromIndex, toIndex)) skillsNow.push(freshSkill());
    const buttons = skillBtns();
    const targetButton = buttons[toIndex];
    const draggedButton = buttons[fromIndex];
    if (!targetButton || !draggedButton) return;
    if (fromIndex < toIndex) skillDock.insertBefore(draggedButton, targetButton.nextSibling);
    else skillDock.insertBefore(draggedButton, targetButton);
    const movedSkill = skillsNow[fromIndex];
    skillsNow.splice(fromIndex, 1);
    skillsNow.splice(toIndex, 0, movedSkill);
    skillBtns().forEach((button, buttonIndex) => { button.dataset.slot = String(buttonIndex); });
    const remap = (oldIndex) => {
      if (oldIndex === fromIndex) return toIndex;
      if (fromIndex < toIndex) return (oldIndex > fromIndex && oldIndex <= toIndex) ? oldIndex - 1 : oldIndex;
      return (oldIndex < fromIndex && oldIndex >= toIndex) ? oldIndex + 1 : oldIndex;
    };
    const nextFolded = new Set();
    folded.forEach((oldIndex) => nextFolded.add(remap(oldIndex)));
    folded = nextFolded; saveFold();
    if (skFocus >= 0) setFocus(remap(skFocus));
    if (activeSkillIndex >= 0) activeSkillIndex = remap(activeSkillIndex);
    commitSkills();
    renderSkills();
    toast("已按新顺序优先触发");
  }

  function onSkillPointerMove(event) {
    const drag = skillDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const deltaX = event.clientX - drag.startX;
    const deltaY = event.clientY - drag.startY;
    if (!drag.moved) {
      if (Math.hypot(deltaX, deltaY) < 6) return;
      drag.moved = true;
      if (skillModal.classList.contains("open")) closeSkillConfig();
      drag.button.classList.add("dragging");
      drag.button.style.position = "relative";
      drag.button.style.zIndex = "2";
      drag.button.style.pointerEvents = "none";
      drag.button.style.willChange = "transform";
      drag.button.querySelectorAll("*").forEach((child) => { child.style.pointerEvents = "none"; });
    }
    event.preventDefault();
    drag.button.style.transform = `translate(${deltaX}px, ${deltaY}px)`;
    const dropIndex = skillDropIndexAt(event.clientX, event.clientY);
    drag.dropIndex = dropIndex;
    skillBtns().forEach((button, buttonIndex) =>
      button.classList.toggle("dragover", buttonIndex === dropIndex && buttonIndex !== drag.fromIndex));
  }

  function onSkillPointerUp(event) {
    const drag = skillDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const dropIndex = drag.moved ? skillDropIndexAt(event.clientX, event.clientY) : -1;
    const wasMoved = drag.moved;
    clearSkillDragVisual(drag);
    if (wasMoved) {
      suppressSkillClick = true;
      setTimeout(() => { suppressSkillClick = false; }, 0);
      if (dropIndex >= 0) applySkillOrder(drag.fromIndex, dropIndex);
    }
  }

  function onSkillPointerCancel(event) {
    const drag = skillDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const wasMoved = drag.moved;
    clearSkillDragVisual(drag);
    if (wasMoved) {
      suppressSkillClick = true;
      setTimeout(() => { suppressSkillClick = false; }, 0);
    }
  }

  skillBtns().forEach((button) => {
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || skillDrag) return;
      const fromIndex = skillBtns().indexOf(button);
      if (fromIndex < 0 || fromIndex >= skillsNow.length) return;
      skillDrag = {
        button, fromIndex, pointerId: event.pointerId,
        startX: event.clientX, startY: event.clientY, moved: false, dropIndex: -1,
      };
      addSkillDragListeners();
    });
    button.addEventListener("click", (event) => {
      if (suppressSkillClick) { event.preventDefault(); event.stopPropagation(); return; }
      openSkillConfig(Number(button.dataset.slot), button.firstChild.textContent.trim());
    });
  });
  $("skillModalClose").addEventListener("click", closeSkillConfig);
  document.addEventListener("pointerdown", (event) => {
    if (!skillModal.classList.contains("open")) return;
    if (skillModal.contains(event.target) || (event.target.closest && event.target.closest(".skdock-btn"))) return;
    closeSkillConfig();
  }, true);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && skillModal.classList.contains("open")) {
      event.stopPropagation();
      closeSkillConfig();
    }
  }, true);
  window.addEventListener("resize", positionSkillPopup);
  window.addEventListener("scroll", positionSkillPopup, { passive: true });
  paintSkillDock();


  async function pollBot() {
    try {
      const res = await fetch("/api/bot", { cache: "no-store" });
      if (!res.ok) {
        // 接口 404 = 服务进程还是旧代码（页面已经更新了，进程没重启）
        $("botBtn").title = res.status === 404
          ? "服务在跑旧代码，重启后可用" : `接口 ${res.status}`;
        return;
      }
      const r = await res.json();
      if (!r.cfg) return;
      paintBotCfg(r.cfg);
      const st = r.status || {};
      // 状态行已删，异常状态（出错/失焦/识别没开）挂到挂机按钮的悬浮提示上，不占面板
      const warn = st.err
        || (r.detect_on ? "" : "识别没开，脚本看不到怪（只会巡逻）")
        || (r.cfg.on && !r.foreground ? "只有游戏窗口在前台时才能发按键：切回游戏就会自己继续" : "");
      $("botBtn").title = (st.act ? `当前：${st.act}${st.target ? ` · ${st.target}` : ""}\n` : "") + warn;

      // 按键出口：真用上硬件才显示端口号，退到软件注入就明说（降级要看得见）
      const inp = r.input || {};
      const nm = inp.now || "—";
      $("inputNow").textContent = nm.startsWith("硬件 ") ? nm.slice(3)
        : (inp.err ? "软件·降级" : "软件");
      $("inputNow").className = "sub" + (inp.err ? " warn" : "");
      $("inputNow").title = inp.err || nm;
    } catch (e) {
      /* 页面断开时保持上一次显示 */
    }
  }
  pollBot();
  setInterval(pollBot, 500);
  wanPoll();        // 刷新页面后把「外网: 开/关」和已有链接恢复出来

  /* 面板上两个实时参数：识别阈值（浮点）和稳定帧数（整数）。共用一套绑定：
     拖动时先改数字（立刻有反馈），停手 120ms 再发请求，避免每一像素都打一次后端。 */
  const confRange = $("confRange"), confVal = $("confVal");
  const hitRange = $("hitRange"), hitVal = $("hitVal");
  let confLockUntil = 0;
  const paintConf = (v) => { confVal.textContent = Number(v).toFixed(2); };
  const paintHits = (v) => { hitVal.textContent = String(Math.round(v)); };

  function bindRange(input, paint, url) {
    let timer = null;
    const send = () => {
      confLockUntil = Date.now() + 800;    // 这段时间内别让轮询把滑块拽回去
      fetch(url + "?v=" + input.value, { cache: "no-store" })
        .then((r) => r.json())
        .then((r) => {
          if (typeof r.show_conf !== "number") return;
          confRange.value = r.show_conf; paintConf(r.show_conf);
          hitRange.value = r.show_hits; paintHits(r.show_hits);
        })
        .catch(() => {});
    };
    input.addEventListener("input", () => {
      paint(input.value);
      confLockUntil = Date.now() + 900;
      clearTimeout(timer);
      timer = setTimeout(send, 120);
    });
    input.addEventListener("change", () => { clearTimeout(timer); send(); });
  }
  bindRange(confRange, paintConf, "/api/detect/conf");
  bindRange(hitRange, paintHits, "/api/detect/stability");

  async function tick() {
    try {
      const s = await (await fetch("/api/stats", { cache: "no-store" })).json();
      const found = s.window_found;
      const mini = !!s.window_minimized;      // 窗口在、只是被最小化 → 可以一键还原
      // 窗口在、但抓屏一直失败 / 帧已经好几秒没更新 —— 这时候画面和所有读数都是旧的，
      // 必须显式说出来，否则会误判成「人物识别不到」去调模板。
      const stalled = found && (!!s.error || s.frame_age_ms > 1500);
      grabberReady = found && !stalled;
      $("dot").className = "dot " + (found && !stalled ? "on" : "off");
      if (!paused) {
        $("badge").textContent = found
          ? (stalled ? "抓屏失败" : "实时")
          : (mini ? "窗口最小化" : "无信号");
      }
      // 窗口标题 / 报错信息改成角标上的悬浮提示，页面上不再占一行文字
      $("badge").title = (found && !stalled)
        ? `窗口「${s.window_title}」· ${s.capture_mode === "window" ? "窗口直读（原生像素）" : "屏幕抓取"}`
        : (s.error || "未找到游戏窗口") + (mini ? "\n点这里还原窗口" : "");
      $("badge").classList.toggle("clickable", !found && mini);
      $("cfps").textContent = found ? `${s.capture_fps.toFixed(1)} 帧/秒` : "—";
      $("sfps").textContent = found ? `${s.stream_fps.toFixed(1)} 帧/秒` : "—";
      const age = s.frame_age_ms;
      $("age").textContent = age >= 0 ? `${Math.round(age)} ms` : "—";
      $("age").className = "v" + (age > 800 ? " warn" : "");
      // 单帧耗时（这是 YOLO 的固定成本，调频率不会变）+ 实际推理帧率（调频率才会变）
      $("dms").textContent = s.detect_ready && s.detect_enabled
        ? `${s.infer_ms} ms · ${s.det_fps} 帧/秒` : "—";
      $("dms").className = "v";
      // 识别按钮 + 冷启动进度（按钮本身就是进度条；加载期间会覆盖上面这行 dms 文本）
      paintDet({ enabled: s.detect_enabled, loading: s.detect_loading,
                 stage: s.detect_stage, label: s.detect_stage_label,
                 pct: s.detect_progress, elapsed_ms: s.detect_elapsed_ms,
                 waiting: s.detect_waiting });
      paintGroupSums();   // 收起的分组标题摘要跟着轮询刷新
      if (s.detect_loading) startDetProg(); else stopDetProg();
      $("targets").textContent = s.detect_enabled ? s.targets : "—";
      // 两个滑块以后端为准（可能被别的标签页 / 重启后的存盘改过），但拖动期间不覆盖
      if (Date.now() > confLockUntil) {
        if (typeof s.show_conf === "number" && Math.abs(parseFloat(confRange.value) - s.show_conf) > 0.001) {
          confRange.value = s.show_conf;
          paintConf(s.show_conf);
        }
        if (typeof s.show_hits === "number" && Number(hitRange.value) !== s.show_hits) {
          hitRange.value = s.show_hits;
          paintHits(s.show_hits);
        }
      }
      paintChar(s.char);          // 人物定位状态（有无模板 / 匹配分 / 是否已定位）
      paintMm(s.mm);              // 小地图限位：当前位置 / 范围 / 黄点丢没丢
      // 技能范围的像素是按「量的时候画面多宽」存的：记下当前帧尺寸，同步配置时换算
      if (s.client_size && s.client_size[0]) {
        lastFrameW = s.client_size[0];
        lastFrameH = s.client_size[1];
        const prevClientSize = window.lastClientSize || [];
        if (prevClientSize[0] !== lastFrameW || prevClientSize[1] !== lastFrameH) {
          window.lastClientSize = [lastFrameW, lastFrameH];
          window.dispatchEvent(new Event("nav-frame-size"));
        }
      }
      // 轮询回填：后端记录的模型和当前选中不一致（另一端改过/存盘值）时同步回来
      if (typeof s.mode === "string" && Array.from(modelSel.options).some((o) => o.value === s.mode)
          && modelSel.value !== s.mode) modelSel.value = s.mode;
      if (maskOn !== s.mask) { maskOn = s.mask; updateMaskUI(); }   // 与后端保持一致
      if (typeof s.only_mob === "boolean" && onlyMobSwitch.checked !== s.only_mob) {
        onlyMobSwitch.checked = s.only_mob;
      }
      if (s.vm_capture) paintVmCapture(s.vm_capture);
      if (s.vm_windows) paintVmWindows(s.vm_windows, s.vm_capture && s.vm_capture.window_title);
      if (typeof s.capture_prefer === "string") {
        const source = s.capture_prefer === "udp" ? "udp" : "screen";
        if (captureSourceSel.value !== source) captureSourceSel.value = source;
        if (["auto", "window", "screen"].includes(s.capture_prefer)
            && captureSel.value !== s.capture_prefer) captureSel.value = s.capture_prefer;
        updateCapturePanels();
      }
      if (typeof s.max_fps === "number" && Number(fpsSel.value) !== s.max_fps) {
        const opt = Array.from(fpsSel.options).some((o) => Number(o.value) === s.max_fps);
        fpsSel.value = opt ? String(s.max_fps) : "0";   // 存盘里是自定义值时退回「不限」
      }
      // 游戏窗口改尺寸 / 改分辨率后，画面比例跟着变，遮罩层要重新贴合。
      // MJPEG 的 naturalWidth 在部分 Chrome 版本上一直是 0，用服务端报的客户区尺寸兜底。
      const [fw0, fh0] = frameSize();
      const fw = fw0 || (s.client_size && s.client_size[0]) || 0;
      const fh = fh0 || (s.client_size && s.client_size[1]) || 0;
      if (fw && fh && (fw !== lastNW || fh !== lastNH)) {
        lastNW = fw; lastNH = fh;
        layoutLayer();
      }
      if (!paused) {
        $("badge").textContent = s.detect_loading
          ? (s.detect_waiting ? "等游戏窗口"
             : `${s.detect_stage_label || "启动"} ${s.detect_progress || 0}%`)
          : (s.detect_enabled ? "识别中" : (found ? "实时" : "无信号"));
      }
    } catch (e) {
      $("dot").className = "dot off";
      $("badge").title = "服务已断开";
    }
  }
  /* ================= 小地图限位 =================
     编辑直接在预览画面上拖（不弹截图窗）：编辑期间 drawMasks 见 mmCal 早退，
     屏蔽区/标定条等叠加全隐藏，画面保持原样最好对位。
     「圈范围」矩形按整帧拖，保存时换算成 mm_box 里的归一化坐标；
     「小地图框」矩形就是 mm_box 本身。再点一次按钮 = 完成，Esc 取消。 */
  const mmLayer = $("mmLayer"), mmSelEl = $("mmSel");
  let mmRectNorm = null;          // 编辑中的矩形（整帧归一化 [x1,y1,x2,y2]）
  let mmDragFrom = null;
  let mmCfgNow = null;            // 最近一次 /api/stats 的 mm 段

  function paintMm(m) {
    if (m) mmCfgNow = m;
    const el = $("mmStat");
    if (!el) return;
    const z = mmCfgNow && mmCfgNow.zone;
    $("mmClearBtn").style.display = (z && z.length) ? "" : "none";
    if (!z || !z.length) {
      el.textContent = "未启用";
      el.className = "sub";
      return;
    }
    const lo = Math.round(z[0] * 100), hi = Math.round(z[2] * 100);
    if (mmCfgNow.u == null) {
      el.textContent = `限 ${lo}~${hi}% · 黄点没读到`;
      el.className = "sub warn";
    } else {
      el.textContent = `人在 ${Math.round(mmCfgNow.u * 100)}% · 限 ${lo}~${hi}%`;
      el.className = "sub";
    }
  }

  // zone（mm_box 里归一化）↔ 整帧归一化矩形
  function mmFrameOfZone(z) {
    const b = mmCfgNow && mmCfgNow.box;
    if (!b || b.length !== 4) return null;
    return [b[0] + z[0] * (b[2] - b[0]), b[1] + z[1] * (b[3] - b[1]),
            b[0] + z[2] * (b[2] - b[0]), b[1] + z[3] * (b[3] - b[1])];
  }
  function mmZoneOfFrame(r) {
    const b = mmCfgNow && mmCfgNow.box;
    if (!b || b.length !== 4) return null;
    const bw = b[2] - b[0], bh = b[3] - b[1];
    return [(r[0] - b[0]) / bw, (r[1] - b[1]) / bh,
            (r[2] - b[0]) / bw, (r[3] - b[1]) / bh];
  }

  function paintMmSel() {
    if (!mmRectNorm) { mmSelEl.style.display = "none"; return; }
    const r = mmRectNorm;
    mmSelEl.style.display = "block";
    mmSelEl.style.left = (r[0] * 100) + "%";
    mmSelEl.style.top = (r[1] * 100) + "%";
    mmSelEl.style.width = ((r[2] - r[0]) * 100) + "%";
    mmSelEl.style.height = ((r[3] - r[1]) * 100) + "%";
  }

  function mmBtnPaint() {
    $("mmBtn").textContent = mmCal === "zone" ? "完成" : "圈范围";
    $("mmBtn").classList.toggle("on", mmCal === "zone");
    $("mmBoxBtn").textContent = mmCal === "box" ? "完成" : "小地图框";
    $("mmBoxBtn").classList.toggle("on", mmCal === "box");
  }

  function startMmCal(mode) {
    if (mmCal) stopMmCal(false);
    mmCal = mode;
    window.mmCalOn = true;
    if (!showGame && !paused) refresh();
    mmRectNorm = mode === "navbox" ? null : mode === "box"
      ? ((mmCfgNow && mmCfgNow.box && mmCfgNow.box.length === 4) ? mmCfgNow.box.slice() : null)
      : ((mmCfgNow && mmCfgNow.zone && mmCfgNow.zone.length === 4) ? mmFrameOfZone(mmCfgNow.zone) : null);
    maskLayer.style.pointerEvents = "none";    // 屏蔽区不接收事件也不再显示
    drawMasks();                               // mmCal 早退 → 叠加全清掉
    mmLayer.style.display = "block";
    if (mode === "navbox") $("navHudMask").classList.remove("ng-on");
    mmBtnPaint();
    syncNavStream();
    paintMmSel();
    toast(mode === "navbox"
      ? "在预览上拖一个框，只圈小地图深色内容区；松手后自动保存"
      : mode === "box"
      ? "在预览上拖一个框把小地图圈进去；再点「完成」保存，Esc 取消"
      : "在预览上拖一个框（圈小地图上允许活动的那块）；再点「完成」保存，Esc 取消");
  }

  function stopMmCal(save) {
    const mode = mmCal;
    mmCal = null;
    window.mmCalOn = false;
    if (!showGame && !paused) refresh();
    mmDragFrom = null;
    mmLayer.style.display = "none";
    maskLayer.style.pointerEvents = "";
    mmBtnPaint();
    syncNavStream();
    drawMasks();                               // 恢复屏蔽区显示
    if (!save) { mmRectNorm = null; return; }
    if (!mmRectNorm || mmRectNorm[2] - mmRectNorm[0] < 0.02) {
      toast("先在预览上拖一个框", true);
      return;
    }
    const r = mmRectNorm.slice();
    mmRectNorm = null;
    if (mode === "navbox") {
      const box = [Math.round(r[0] * lastNW), Math.round(r[1] * lastNH),
                   Math.round(r[2] * lastNW), Math.round(r[3] * lastNH)];
    const body = { box };
    if (lastNW && lastNH) body.frame = [lastNW, lastNH];
    postJSON("/api/navdbg/hud_box", body)
        .then((res) => {
          if (!res || !res.ok) throw new Error(res && res.msg || "保存失败");
          const panel = document.getElementById("navPanel");
          const frame = document.getElementById("navFrame");
          if (panel && !panel.hidden && frame && frame.src) frame.src = "/navdbg";
          toast("小地图区域已保存；正在吸附并自动匹配大地图…");
          if (window.mmAutoMatch) window.mmAutoMatch().catch(() => {});
          refreshNavSetup();
        })
        .catch((e) => toast(e.message || "保存失败", true));
      return;
    }
    const body = mode === "box" ? { box: r } : { zone: mmZoneOfFrame(r) || r };
    postJSON(mode === "box" ? "/api/mm/box" : "/api/mm/zone", body)
      .then((res) => {
        if (!res || !res.ok) throw new Error();
        if (mode === "zone" && !(res.zone && res.zone.length))
          throw new Error("范围没存上：拖大一点，把框落进小地图里再试");
        toast(mode === "box" ? "小地图位置已保存" : "范围已保存，黄点跟踪开始生效");
      })
      .catch((e) => toast((e && e.message) || "保存失败", true));
  }

  function mmEvtPos(e) {
    const b = mmLayer.getBoundingClientRect();
    return [Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)),
            Math.max(0, Math.min(1, (e.clientY - b.top) / b.height))];
  }
  mmLayer.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !mmCal) return;
    e.preventDefault();
    mmDragFrom = mmEvtPos(e);
    mmRectNorm = [mmDragFrom[0], mmDragFrom[1], mmDragFrom[0], mmDragFrom[1]];
    paintMmSel();
  });
  window.addEventListener("mousemove", (e) => {
    if (!mmDragFrom || !mmCal) return;
    const p = mmEvtPos(e);
    mmRectNorm = [Math.min(mmDragFrom[0], p[0]), Math.min(mmDragFrom[1], p[1]),
                  Math.max(mmDragFrom[0], p[0]), Math.max(mmDragFrom[1], p[1])];
    paintMmSel();
  });
  window.addEventListener("mouseup", () => {
    if (mmCal === "navbox" && mmDragFrom) stopMmCal(true);
    mmDragFrom = null;
  });
  async function refreshNavSetup() {
    try {
      const d = await (await fetch("/api/navdbg/state", { cache: "no-store" })).json();
      if (window.paintNavSetup) window.paintNavSetup(d);
    } catch (e) { /* 忽略临时失败 */ }
  }

  $("mmBtn").addEventListener("click", () => mmCal === "zone" ? stopMmCal(true) : startMmCal("zone"));
  $("mmBoxBtn").addEventListener("click", () => mmCal === "box" ? stopMmCal(true) : startMmCal("box"));
  $("mmClearBtn").addEventListener("click", async () => {
    try {
      const r = await postJSON("/api/mm/zone", { zone: [] });
      if (r && r.ok) toast("已清掉小地图限位");
      if (mmCal === "zone") stopMmCal(false);
    } catch (e) { toast("清除失败", true); }
  });

  tick();
  setInterval(tick, 1000);

  /* 标注校准：识别面板里的横/纵偏移，读写 navdbg 配置里的 cam_dx/cam_dy */
  (() => {
    const dx = $("calCamDx"), dy = $("calCamDy"), apply = $("calApply");
    let saving = false;
    let saveTimer = null;
    async function load() {
      try {
        const r = await fetch("/api/navdbg/state", { cache: "no-store" });
        const d = await r.json();
        if (d && d.cfg) {
          if (d.cfg.cam_dx != null) dx.value = d.cfg.cam_dx;
          if (d.cfg.cam_dy != null) dy.value = d.cfg.cam_dy;
        }
      } catch (e) { /* 静默：面板打开时再试 */ }
    }
    async function push() {
      if (saving) return;
      saving = true;
      try {
        await postJSON("/api/navdbg/config", {
          cam_dx: Number(dx.value) || 0,
          cam_dy: Number(dy.value) || 0
        });
        toast(`校准已应用 (x=${dx.value}, y=${dy.value})`);
      } catch (e) { toast(e.message || "保存失败", true); }
      finally { saving = false; }
    }
    function schedule() {
      clearTimeout(saveTimer);
      saveTimer = setTimeout(push, 300);
    }
    for (const el of [dx, dy]) el.addEventListener("input", schedule);
    apply.addEventListener("click", push);
    load();
  })();

  /* 定位调试开关：左下角快速切「只用小黄点 / 名牌精定位」和防抖 */
  (() => {
    const dock = $("dbgDock"), btn = $("dbgBtn"), stat = $("dbgStat");
    const name = $("dbgName"), stab = $("dbgStab");
    const limits = $("dbgLimits");
    const miniEdgeOn = $("dbgMiniEdgeOn");
    const miniCamera = $("dbgMiniCamera");
    const modelCam = $("dbgModelCam");
    const flowCam = $("dbgFlowCam");
    const terrainLogOn = $("dbgTerrainLog");
    const limitNums = {
      mini_jump: $("dbgMiniJump"),
      stab_player_jump: $("dbgPlayerJump"),
      stab_cam_jump: $("dbgCamJump"),
      stab_switch_frames: $("dbgSwitchFrames"),
      stab_cand_tol: $("dbgCandTol")
    };
    const smoothNums = {
      stab_ema: $("dbgEma"),
      cam_dead_zone: $("dbgCamDeadZone")
    };
    const camNums = {
      cam_dx: $("dbgCamDx"),
      cam_dy: $("dbgCamDy")
    };
    const nums = { ...limitNums, ...smoothNums, ...camNums };
    const edgeNums = { mini_edge: $("dbgMiniEdge") };
    let saving = false;
    async function load() {
      try {
        const r = await fetch("/api/navdbg/state", { cache: "no-store" });
        const d = await r.json();
        if (!d || !d.cfg) return;
        name.checked = d.cfg.name_on !== false;
        stab.checked = d.cfg.stab_on !== false;
        limits.checked = d.cfg.stab_limits_on !== false;
        miniEdgeOn.checked = d.cfg.mini_edge_on !== false;
        miniCamera.checked = d.cfg.use_mini_camera === true;
        modelCam.checked = d.cfg.model_cam === true;
        flowCam.checked = d.cfg.use_flow !== false;
        terrainLogOn.checked = d.cfg.terrain_log_on === true;
        for (const [key, el] of Object.entries(nums))
          if (d.cfg[key] != null) el.value = d.cfg[key];
        for (const [key, el] of Object.entries(edgeNums))
          if (d.cfg[key] != null) el.value = d.cfg[key];
        const info = d.info || {};
        const pw = info.player_world;
        const pos = Array.isArray(pw) ? `${Math.round(pw[0])}, ${Math.round(pw[1])}` : "—";
        stat.textContent = `来源 ${info.source || "—"} · 位置 ${pos}`
          + ` · 黄点置信 ${info.mini_conf ?? "—"}`;
        syncLimitsUi();
      } catch (e) { stat.textContent = "读取状态失败"; }
    }
    async function save() {
      if (saving) return;
      saving = true;
      try {
        await postJSON("/api/navdbg/config", {
          name_on: name.checked,
          stab_on: stab.checked
        });
        await load();
      } catch (e) { toast(e.message || "保存失败", true); }
      finally { saving = false; }
    }
    async function saveNums() {
      if (saving) return;
      saving = true;
      try {
        const body = {};
        body.stab_limits_on = limits.checked;
        body.mini_edge_on = miniEdgeOn.checked;
        body.use_mini_camera = miniCamera.checked;
        body.model_cam = modelCam.checked;
        body.use_flow = flowCam.checked;
        body.terrain_log_on = terrainLogOn.checked;
        for (const [key, el] of Object.entries({...nums, ...edgeNums}))
          body[key] = Number(el.value);
        await postJSON("/api/navdbg/config", body);
        await load();
        toast("定位参数已应用");
      } catch (e) { toast(e.message || "保存失败", true); }
      finally { saving = false; }
    }
    function syncLimitsUi() {
      for (const el of Object.values(limitNums)) el.disabled = !limits.checked;
      for (const el of Object.values(smoothNums)) el.disabled = !stab.checked;
    }
    btn.addEventListener("click", async () => {
      dock.classList.toggle("open");
      if (dock.classList.contains("open")) await load();
    });
    name.addEventListener("change", save);
    stab.addEventListener("change", async () => { syncLimitsUi(); await save(); });
    limits.addEventListener("change", () => { syncLimitsUi(); saveNums(); });
    miniEdgeOn.addEventListener("change", saveNums);
    terrainLogOn.addEventListener("change", saveNums);
    syncLimitsUi();
    $("dbgSaveNums").addEventListener("click", saveNums);
    load();
  })();

  /* 标注就绪状态变化（含框选编辑开始/结束）时重连一次 /stream：
     服务端按 nav=1 把地形画进 YOLO 图层，不就绪时 nav=0，零开销。 */
  let lastNavStreamReady = null;
  function syncNavStream() {
    const ready = Boolean(window.navAnnotReady)
      && !(typeof mmCal !== "undefined" && Boolean(mmCal));
    if (lastNavStreamReady === ready) return;
    lastNavStreamReady = ready;
    if (!paused) refresh();
  }

  (() => {
    const input = $("navSwitch");
    let applied = null;
    function hideVisuals() {
      const mask = $("navHudMask");
      if (!mask) return;
      mask.classList.remove("ng-on");
      const view = mask.querySelector(".nh-view");
      const dot = mask.querySelector(".nh-dot");
      if (view) view.style.display = "none";
      if (dot) dot.style.display = "none";
    }
    function apply(on) {
      const needRefresh = (applied !== null && applied !== on)
        || (applied === null && !on);
      applied = on;
      window.navEnabled = on;
      input.checked = on;
      if (needRefresh && !paused) refresh();
    }
    async function load() {
      try {
        const d = await (await fetch("/api/navdbg/state", { cache: "no-store" })).json();
        apply(d?.cfg?.nav_enabled !== false);
      } catch (e) {
        apply(true);
      }
    }
    input.addEventListener("change", async () => {
      const on = input.checked;
      try {
        await postJSON("/api/navdbg/config", { nav_enabled: on });
        apply(on);
        toast(!on ? "已关闭：只关寻路和地形线" : "已开启：寻路和地形线");
      } catch (e) {
        toast(e.message || "保存失败", true);
        await load();
      }
    });
    load();
  })();

  pollBars();                       // 血蓝经验条读数：独立轮询，比统计信息快一档
  loadExpHistory();                 // EXP 走势：先把服务端存的历史拉进来画
  setInterval(pollBars, 400);

  /* 自愈：轮询的 try/catch 会把错误全吞掉，脚本挂了页面就僵在旧状态
     （比如血条一直「—」）。两路兜底，连续出问题就自动刷新一次：
       1) window error —— 未捕获异常（多半是浏览器缓存的旧 JS 配上刚改的 HTML）
       2) pollBars 连续失败 10 秒 —— 轮询本身坏了
     防死循环：sessionStorage 记号，刷过一次后必须等一轮「健康」才允许再刷。 */
  function selfReload(reason) {
    if (sessionStorage.getItem("selfReload")) return;
    try { sessionStorage.setItem("selfReload", "1"); } catch (e) { /* 隐私模式 */ }
    console.warn("页面异常，自动刷新自愈：" + reason);
    location.reload();
  }
  let jsErrs = 0, jsErrTimer = null;
  window.addEventListener("error", (e) => {
    if (!e || !e.message) return;
    jsErrs += 1;
    clearTimeout(jsErrTimer);
    jsErrTimer = setTimeout(() => { jsErrs = 0; }, 5000);
    if (jsErrs >= 3) selfReload("脚本连续出错");
  });

  /* 页面热更新：index.html 一改（mtime/size 变化）就自动刷新，
     避免对着浏览器的旧缓存误以为改动没生效。 */
  let pageVer = null;
  async function watchVersion() {
    try {
      const r = await (await fetch("/api/ver", { cache: "no-store" })).json();
      if (!r.ver) return;
      if (pageVer === null) pageVer = r.ver;
      else if (r.ver !== pageVer) { location.reload(); return; }
    } catch (e) { /* 服务重启中，忽略 */ }
  }
  watchVersion();
  setInterval(watchVersion, 1500);


(() => {
  const guide = document.getElementById("navGuide");
  const panel = document.getElementById("navPanel");
  const frame = document.getElementById("navFrame");
  const toggle = document.getElementById("navToggle");
  const close = document.getElementById("navClose");
  const lockIds = ["navToggle", "toggle", "botBtn", "focusBtn", "wanBtn", "wanStop"];
  function setStep(id, done, num) {
    const el = document.getElementById(id);
    el.classList.toggle("ng-ok", done);
    el.querySelector(".ng-dot").textContent = done ? "✓" : String(num);
  }
  const hudMask = document.getElementById("navHudMask");
  const hudBox = hudMask.querySelector(".nh-box");
  const hudView = hudMask.querySelector(".nh-view");
  const hudDot = hudMask.querySelector(".nh-dot");
  const hudName = hudMask.querySelector(".nh-name");
  let lastNavState = null;
  let lastMiniView = null;
  let viewA = null;
  let viewB = null;
  let viewAnimStart = 0;
  let viewAnimDur = 500;
  let viewRaf = null;
  let lastMiniPoll = 0;
  let guideRightClicked = false;
  let hudMaskRetryTimer = null;
  let hudMaskRetryCount = 0;
  function paintMiniView(v) {
    if (!window.navHudBoxNorm || !Array.isArray(v) || v.length !== 4 ||
        v.some(n => !Number.isFinite(n))) {
      hudView.style.display = "none";
      return;
    }
    const clamp = n => Math.max(0, Math.min(1, n));
    const [x0, y0, x1, y1] = v.map(clamp);
    if (x1 <= x0 || y1 <= y0) {
      hudView.style.display = "none";
      return;
    }
    hudView.style.left = (x0 * 100) + "%";
    hudView.style.top = (y0 * 100) + "%";
    hudView.style.width = ((x1 - x0) * 100) + "%";
    hudView.style.height = ((y1 - y0) * 100) + "%";
    hudView.style.display = "block";
  }
  function paintMiniViewInterp() {
    if (!Array.isArray(viewB) || viewB.length !== 4) {
      paintMiniView(lastMiniView);
      return;
    }
    if (!Array.isArray(viewA) || viewA.length !== 4) {
      paintMiniView(viewB);
      return;
    }
    const a = Math.max(0, Math.min(1, (performance.now() - viewAnimStart) / viewAnimDur));
    paintMiniView(viewA.map((v, i) => v + (viewB[i] - v) * a));
  }
  function animateMiniView() {
    paintMiniViewInterp();
    const a = Math.max(0, Math.min(1, (performance.now() - viewAnimStart) / viewAnimDur));
    if (a < 1) {
      viewRaf = requestAnimationFrame(animateMiniView);
    } else {
      viewRaf = null;
    }
  }
  function paintHudMask(cfg, info) {
    if (hudMaskRetryTimer) {
      clearTimeout(hudMaskRetryTimer);
      hudMaskRetryTimer = null;
    }
    const box = Array.isArray(cfg.hud_box_refined)
      ? cfg.hud_box_refined
      : (Array.isArray(cfg.hud_box_manual) ? cfg.hud_box_manual : null);
    const editing = typeof mmCal !== "undefined" && mmCal === "navbox";
    if (!box || box.length !== 4 || editing) {
      window.navHudBoxNorm = null;
      hudMask.classList.remove("ng-on");
      hudDot.style.display = "none";
      hudView.style.display = "none";
      viewA = null;
      viewB = null;
      if (viewRaf) { cancelAnimationFrame(viewRaf); viewRaf = null; }
      hudMaskRetryCount = 0;
      return;
    }
    // 框选坐标按原始游戏帧保存；流会被网页宽度压缩，不能拿流尺寸算比例
    const clientSize = (window.lastClientSize && window.lastClientSize[0]) ? window.lastClientSize : frameSize();
    const fw = clientSize[0], fh = clientSize[1];
    if (!fw || !fh) {
      if (hudMaskRetryCount < 20) {
        hudMaskRetryCount += 1;
        hudMaskRetryTimer = setTimeout(() => paintHudMask(cfg, info), 150);
      }
      return;
    }
    hudMaskRetryCount = 0;
    const [nx0, ny0, nx1, ny1] = box.map((v, i) => v / (i % 2 ? fh : fw))
      .map((v, i) => v + (i >= 2 ? (i % 2 ? 2 / fh : 2 / fw) : 0));
    const [x0, y0, x1, y1] = [nx0, ny0, nx1, ny1];
    hudBox.style.left = (x0 * 100) + "%";
    hudBox.style.top = (y0 * 100) + "%";
    hudBox.style.width = ((x1 - x0) * 100) + "%";
    hudBox.style.height = ((y1 - y0) * 100) + "%";
    const tag = hudMask.querySelector(".nh-tag");
    tag.style.display = "flex";
    tag.style.left = "auto";
    tag.style.right = Math.max(1, (1 - x1) * 100) + "%";
    tag.style.top = (y0 * 100) + "%";
    tag.style.transform = "translateY(-100%)";
    const dot = info?.mini_dot_norm;
    if (Array.isArray(dot) && dot.length === 2) {
      hudDot.style.left = (dot[0] * 100) + "%";
      hudDot.style.top = (dot[1] * 100) + "%";
      hudDot.style.display = "block";
    } else {
      hudDot.style.display = "none";
    }
    const parts = [info?.map_street, info?.map_name].filter(Boolean);
    hudName.textContent = cfg.map_id
      ? (parts.length ? parts.join(" · ") : "已匹配地图")
      : "未匹配地图";
    window.navHudBoxNorm = [x0, y0, x1, y1];
    hudMask.classList.add("ng-on");
    paintMiniView(lastMiniView || info?.mini_view_norm);
  }
  async function pollMiniDot() {
    if (window.navAvailable === false) return;
    try {
      const d = await (await fetch("/api/navdbg/mini_dot", { cache: "no-store" })).json();
      const now = performance.now();
      const next = Array.isArray(d.view) ? d.view : null;
      const prev = Array.isArray(d.view_prev) ? d.view_prev : lastMiniView;
      if (next) {
        const moved = prev && next.some((v, i) => v !== prev[i]);
        viewA = moved ? prev : next;
        viewB = next;
        if (moved) {
          const dtMs = Math.max(80, Math.min(1500, (Number(d.view_dt) || 0.5) * 1000));
          const ageMs = Math.max(0, Math.min(dtMs, (Number(d.view_age) || 0) * 1000));
          viewAnimDur = dtMs;
          viewAnimStart = now - ageMs;
        } else {
          viewAnimDur = 1;
          viewAnimStart = now - 1;
        }
        if (!viewRaf) viewRaf = requestAnimationFrame(animateMiniView);
      }
      lastMiniView = next;
      lastMiniPoll = now;
      if (lastNavState?.info) lastNavState.info.mini_view_norm = lastMiniView;
      if (d.ok && Array.isArray(d.dot) && d.dot.length === 2) {
        hudDot.style.left = (d.dot[0] * 100) + "%";
        hudDot.style.top = (d.dot[1] * 100) + "%";
        hudDot.style.display = "block";
      } else {
        hudDot.style.display = "none";
      }
    } catch (e) {
      hudDot.style.display = "none";
      hudView.style.display = "none";
    }
  }
  const show = on => {
    panel.hidden = !on;
    if (on && !frame.src) frame.src = "/navdbg";
    if (on) panel.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  function setLocked(locked) {
    for (const id of lockIds) {
      const b = document.getElementById(id);
      if (!b) continue;
      b.disabled = locked;
      b.classList.toggle("navlocked", locked);
      b.title = locked ? "先右键框选小地图区域并匹配大地图" : b.dataset.title || "";
    }
  }
  /* 服务端没有地图数据：寻路整块停用。入口全部收起，其它按钮不再等「小地图就绪」。 */
  function paintUnavailable() {
    lastNavState = null;
    window.navHudHasBox = false;
    window.navHudBoxNorm = null;
    window.navSetupReady = false;
    window.navAnnotReady = false;
    show(false);
    syncNavStream();
    if (window.paintMaskGuide) window.paintMaskGuide();
    setLocked(false);
    return false;
  }
  function paintSetup(d) {
    const off = d?.available === false;
    window.navAvailable = !off;
    document.body.classList.toggle("nav-off", off);
    if (off) return paintUnavailable();
    const cfg = d?.cfg || {};
    lastNavState = d;
    const hasBox = Array.isArray(cfg.hud_box_manual) && cfg.hud_box_manual.length === 4;
    const hasMap = Boolean(cfg.map_id);
    window.navHudHasBox = hasBox;
    const step1 = guideRightClicked || hasBox;
    const ready = step1 && hasBox && hasMap;
    window.navSetupReady = ready;
    window.navAnnotReady = ready && d?.setup?.ready !== false &&
                           cfg.show_annot !== false && cfg.show_frame !== false;
    syncNavStream();
    if (window.paintMaskGuide) window.paintMaskGuide();
    setStep("ngStepClick", step1, 1);
    setStep("ngStepBox", hasBox, 2);
    setStep("ngStepMap", hasMap, 3);
    document.getElementById("ngStatus").textContent = !step1
      ? "右键打开菜单；选择「框选小地图区域」。"
      : (ready ? "三项都已完成，小地图设置已就绪。"
               : (hasBox ? "小地图框选已完成；正在自动匹配大地图。"
                         : "已选择框选；拖拽圈出小地图深色内容区。"));
    guide.classList.toggle("ng-show", !ready);
    paintHudMask(cfg, d?.info || {});
    setLocked(!ready);
    return ready;
  }
  async function refreshSetup() {
    try {
      const d = await (await fetch("/api/navdbg/state", { cache: "no-store" })).json();
      paintSetup(d);
    } catch (e) { /* 服务重启中，保留当前状态 */ }
  }
  for (const id of lockIds) {
    const b = document.getElementById(id);
    if (b) b.dataset.title = b.title || "";
  }
  toggle.addEventListener("click", () => { if (!toggle.disabled) show(panel.hidden); });
  close.addEventListener("click", () => show(false));
  window.addEventListener("nav-guide-step1", () => {
    guideRightClicked = true;
    refreshSetup();
  });
  window.addEventListener("nav-frame-size", () => {
    if (lastNavState) paintHudMask(lastNavState.cfg || {}, lastNavState.info || {});
  });
  const guideArrow = document.querySelector("#navGuide .ng-arrow");
  if (guideArrow) guideArrow.src = "/nav-arrow.png?v=" + Date.now();
  window.addEventListener("nav-del-map", async () => {
    try {
      guideRightClicked = false;
      let r = await fetch("/api/navdbg/clear_map", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: "{}", cache: "no-store"
      });
      let d = r.ok ? await r.json().catch(() => ({})) : null;
      if (r.status === 404 || !d || !d.ok) {
        const box = lastNavState && lastNavState.cfg && lastNavState.cfg.hud_box_manual;
        if (Array.isArray(box) && box.length === 4) {
          r = await fetch("/api/navdbg/hud_box", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ box }), cache: "no-store"
          });
          d = await r.json().catch(() => ({}));
        }
        if (!r.ok || !d.ok) {
          r = await fetch("/api/navdbg/config", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ map_id: "" }), cache: "no-store"
          });
          d = await r.json().catch(() => ({}));
        }
      }
      await fetch("/api/navdbg/hud_box", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ box: null }), cache: "no-store"
      });
      if (!r.ok || !d.ok) throw new Error(d.msg || "删除失败");
      await refreshSetup();
      if (window.toast) window.toast(d.msg || "已删除地图匹配，请重新匹配");
    } catch (e) {
      if (window.toast) window.toast(e.message || "删除失败", true);
    }
  });
  refreshSetup();
  setInterval(refreshSetup, 5000);
  setInterval(pollMiniDot, 33);
  window.paintNavSetup = paintSetup;
})();


(() => {
  const box = document.getElementById("mapMatchBox");
  const canvas = document.getElementById("mmatchCanvas");
  const status = document.getElementById("mmatchStatus");
  const cands = document.getElementById("mmatchCands");
  const runBtn = document.getElementById("mmatchRun");
  let hudBox = null;
  let frameImg = null;

  const setBusy = on => {
    runBtn.disabled = on;
    runBtn.textContent = on ? "匹配中…" : "开始匹配";
  };
  const say = (text, bad) => {
    status.textContent = text;
    status.classList.toggle("bad", Boolean(bad));
  };
  const esc = s => String(s ?? "").replace(/[<>&"]/g, c =>
    ({"<":"&lt;",">":"&gt;","&":"&amp;",'"':"&quot;"}[c]));

  function useRefinedBox(d) {
    if (!d || !Array.isArray(d.box)) return;
    hudBox = d.box.map(Number);
    draw();
    if (window.refreshNavSetup) window.refreshNavSetup();
  }

  function draw() {
    if (!frameImg) return;
    canvas.width = frameImg.naturalWidth || 640;
    canvas.height = frameImg.naturalHeight || 360;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(frameImg, 0, 0);
    if (!hudBox || hudBox.length !== 4) return;
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#35d07f";
    ctx.strokeRect(hudBox[0] + 1, hudBox[1] + 1,
                   hudBox[2] - hudBox[0] - 2, hudBox[3] - hudBox[1] - 2);
  }

  async function loadState() {
    const d = await (await fetch("/api/navdbg/state", { cache: "no-store" })).json();
    const b = d?.cfg?.hud_box_manual;
    hudBox = Array.isArray(b) && b.length === 4 ? b.slice() : null;
    if (!hudBox) say("还没有保存小地图框选；请先在主页预览上右键框选。", true);
  }

  async function loadFrame() {
    const r = await fetch("/api/maptool/frame", { cache: "no-store" });
    if (!r.ok) {
      const j = await r.json().catch(() => null);
      throw new Error(j?.msg || "抓帧失败");
    }
    const blob = await r.blob();
    frameImg = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("帧解码失败"));
      img.src = URL.createObjectURL(blob);
    });
    draw();
  }

  async function match() {
    if (!hudBox) { say("请先框选小地图区域。", true); return; }
    setBusy(true);
    cands.innerHTML = '<div class="hint">正在比对 mapdata 指纹…</div>';
    say("正在比对地图指纹…");
    try {
      await loadFrame();
      const r = await fetch("/api/maptool/match", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ box: hudBox })
      });
      const d = await r.json();
      useRefinedBox(d);
      if (!r.ok || !d.ok) throw new Error(d.msg || d.result?.msg || "匹配失败");
      const cs = d.result?.candidates || [];
      if (!cs.length) { say("没有候选；确认框里只有小地图内容区。", true); cands.innerHTML = ""; return; }
      cands.innerHTML = cs.map((c, i) =>
        `<div class="cand"><span><b>${esc(c.map_id)}</b>` +
        `${c.name ? " · " + esc(c.name) : ""}` +
        `<br><span class="score">${(c.conf * 100).toFixed(1)}%</span></span>` +
        `<button data-i="${i}" type="button">应用</button></div>`).join("");
      say(d.result?.msg || "匹配完成；确认地图名后点「应用」。");
      for (const b of cands.querySelectorAll("button"))
        b.addEventListener("click", () => apply(cs[Number(b.dataset.i)]));
    } catch (e) {
      say(e.message || String(e), true);
      cands.innerHTML = "";
    } finally {
      setBusy(false);
    }
  }

  async function apply(c) {
    say(`正在应用 ${c.map_id}…`);
    try {
      const r = await fetch("/api/maptool/apply", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ map_id: c.map_id })
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.msg || "应用失败");
      say(d.msg || "已应用；小地图设置已就绪。");
      if (window.paintNavSetup) {
        const d2 = await (await fetch("/api/navdbg/state", { cache: "no-store" })).json();
        window.paintNavSetup(d2);
      }
    } catch (e) {
      say(e.message || String(e), true);
    }
  }

  window.mmAutoMatch = async () => {
    await loadState();
    if (!hudBox) throw new Error("小地图框选丢失");
    await loadFrame();
    const r = await fetch("/api/maptool/match", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ box: hudBox })
    });
    const d = await r.json();
    useRefinedBox(d);
    if (!r.ok || !d.ok) throw new Error(d.msg || d.result?.msg || "匹配失败");
    const cs = (d.result?.candidates || []).slice()
      .sort((a, b) => (b.conf || 0) - (a.conf || 0));
    if (!cs.length) throw new Error("没有匹配到候选地图，请重新框选");
    const best = cs[0];
    await apply(best);
    if (window.toast) window.toast(`已自动匹配：${best.name || best.map_id}`);
  };

  async function open() {
    box.classList.add("open");
    say("正在加载画面…");
    cands.innerHTML = '<div class="hint">点击「开始匹配」后显示候选地图。</div>';
    try {
      await Promise.all([loadState(), loadFrame()]);
      if (hudBox) say("画面和框选区域已加载，点「开始匹配」。");
    } catch (e) {
      say(e.message || String(e), true);
    }
  }
  const close = () => box.classList.remove("open");

  runBtn.addEventListener("click", match);
  document.getElementById("mmatchClose").addEventListener("click", close);
  document.getElementById("mmatchClose2").addEventListener("click", close);
  window.mmOpenTool = open;
})();
