# -*- coding: utf-8 -*-
"""状态条识别（HP / MP / EXP）：定位、取色、测量与后台测量线程。"""
import json
import threading
import time

import cv2
import numpy as np

from capture import screen
from infra import jsonstore
from infra import paths as apppaths
from vision import explog
from vision import masks


# ---------------- 状态条识别（HP / MP / EXP） ----------------
# 三条是固定 UI：位置固定、颜色固定、只沿水平方向变化。所以不走训练/推理，
# 直接按"色相 + 饱和度"逐列扫描，既准（逐像素）又快（3 个 ~160x15 的 ROI，
# 亚毫秒级），也完全不受模型召回率影响。
BAR_FILE = apppaths.data_file("bars.json")
BAR_KINDS = ("hp", "mp", "exp")
BAR_LABEL = {"hp": "HP", "mp": "MP", "exp": "EXP"}
BAR_HUE_TOL = 30        # 色相容差（OpenCV 色相 0~180，对应 0~360°）
BAR_S_MIN, BAR_V_MIN = 50, 25   # 填充色看"够艳"，受伤变暗时 V 会掉到 50 左右
BAR_TEXT_GAP_RATIO = 0.03       # 条上文字会打断几列，允许合并的小断口
BAR_LEAD_GAP_RATIO = 0.12       # 左侧文字/边框最多遮住这么多宽度，仍算填充起点
BAR_EDGE_V = 110        # 槽内（含右侧浅灰空槽）V>=150，槽外 HUD 底板 V≈68，取中间值
BAR_JUMP_MIN = 12       # 相邻列中位色的跳变阈值（BGR 三通道差之和），用来判断"是不是一条槽"

# 默认坐标：1366×768 怀旧服实测（归一到客户区宽高）。
# 实测三条槽（含左右 1px 边框）：红 465-631 / 蓝 633-799 / 黄绿 809-975，都在 y 747-763。
# 注意存的必须是"整条槽"而不是彩色填充的范围——满血时填充会一直顶到槽底，
# 只框填充的话分母会偏小，读数永远 100%（这就是 HP 95.9% 读成 100% 的原因）。
# measure_bar 里还有一层自动外扩兜底，标定时只框住填充也能自动补齐。
DEFAULT_BARS = json.loads(
    apppaths.default_config_file("bars.json").read_text(encoding="utf-8")
)["bars"]

bar_lock = threading.Lock()
BAR_CFG = {}
# 坐标是谁定的：auto = 自动定位（分辨率/客户端变了可以自己重定位）；manual = 用户手框过，不再自动覆盖
BAR_META = {"source": "auto", "res": None}


def _clean_hue(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:                                  # NaN
        return None
    # OpenCV 色相 0~180，允许端点外的值归一回来
    f = f % 180.0
    return round(f, 1)


def _clean_rect(raw):
    """把坐标整理成合法归一化矩形；太小或非法返回 None。"""
    if not isinstance(raw, dict):
        return None
    try:
        x1 = masks._clamp01(float(raw["x1"]))
        y1 = masks._clamp01(float(raw["y1"]))
        x2 = masks._clamp01(float(raw["x2"]))
        y2 = masks._clamp01(float(raw["y2"]))
    except (KeyError, TypeError, ValueError):
        return None
    if any(v != v for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 < 0.01 or y2 - y1 < 0.003:
        return None
    return {"x1": round(x1, 4), "y1": round(y1, 4),
            "x2": round(x2, 4), "y2": round(y2, 4)}


def load_bars():
    cfg = {k: dict(v) for k, v in DEFAULT_BARS.items()}
    meta = {"source": "auto", "res": None}
    if BAR_FILE.exists():
        try:
            data = json.loads(BAR_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("source") in ("auto", "manual"):
                    meta["source"] = data["source"]
                res = data.get("res")
                if isinstance(res, (list, tuple)) and len(res) == 2:
                    meta["res"] = [int(res[0]), int(res[1])]
            raw = data.get("bars", {}) if isinstance(data, dict) else {}
            for k in BAR_KINDS:
                item = raw.get(k)
                if not isinstance(item, dict):
                    continue
                rect = _clean_rect(item)
                if rect is None:
                    continue
                cfg[k] = {**rect, "hue": _clean_hue(item.get("hue"))}
        except Exception as e:  # noqa: BLE001
            print(f"[bars] 读取 {BAR_FILE.name} 失败，改用默认坐标: {e}")
    BAR_META.update(meta)
    return cfg


def save_bars():
    if apppaths.PROFILE_SWITCHING:
        return
    with bar_lock:
        data = {k: dict(v) for k, v in BAR_CFG.items()}
        meta = dict(BAR_META)
    jsonstore.write_json(BAR_FILE, {"source": meta.get("source", "auto"),
                                    "res": meta.get("res"), "bars": data})


def mark_bars(source=None, res=None):
    """记录坐标来源和定这套坐标时的客户区分辨率。"""
    with bar_lock:
        if source in ("auto", "manual"):
            BAR_META["source"] = source
        if res is not None:
            BAR_META["res"] = [int(res[0]), int(res[1])]


BAR_CFG = load_bars()
_profile_generation = 0


def bar_snapshot():
    with bar_lock:
        return {k: dict(v) for k, v in BAR_CFG.items()}


def reload_profile():
    global BAR_FILE, _profile_generation
    BAR_FILE = apppaths.data_file("bars.json")
    cfg = load_bars()
    with bar_lock:
        BAR_CFG.clear()
        BAR_CFG.update(cfg)
        bar_state["values"] = {k: None for k in BAR_KINDS}
        bar_state["display_values"] = {k: None for k in BAR_KINDS}
        bar_state["updated"] = 0.0
        bar_state["error"] = ""
        bar_state["note"] = ""
        _profile_generation += 1


def _roi_px(rect, w, h):
    x1 = int(round(rect["x1"] * w))
    x2 = int(round(rect["x2"] * w))
    y1 = int(round(rect["y1"] * h))
    y2 = int(round(rect["y2"] * h))
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return x1, y1, x2, y2


def slot_bounds(frame, x1, y1, x2, y2):
    """把框自动外扩成"整条槽"的左右边界（像素，含左右边框）。

    条内不管填充色还是右侧浅灰空槽都够亮（V>=150），槽外是 HUD 深色底板（V≈68），
    中间还夹着 1px 全黑的分隔列。所以按列亮度找"包含框中心的连续亮区"，两端就是槽的边框。
    这样即使用户只框住左边的彩色填充（满血时最容易这么框），分母也还是整条槽——
    否则空槽被排除在外，读数会永远卡在 100%（HP 562/586 被读成 100% 就是这个坑）。

    找不到可信的槽（亮区顶到搜索窗边界，说明外面也亮，不可信）就原样返回。
    """
    h, w = frame.shape[:2]
    pad = max(24, int(w * 0.16))
    wx1 = max(0, x1 - pad)
    wx2 = min(w, x2 + pad)
    a = y1 + int((y2 - y1) * 0.2)
    b = max(a + 1, y2 - int((y2 - y1) * 0.2))
    if b - a < 2 or wx2 - wx1 < 8:
        return x1, x2
    v = cv2.cvtColor(frame[a:b, wx1:wx2], cv2.COLOR_BGR2HSV)[..., 2]
    colv = np.median(v, axis=0)
    bright = colv >= BAR_EDGE_V
    c = min(max((x1 + x2) // 2 - wx1, 0), len(colv) - 1)
    if not bright[c]:
        idx = np.flatnonzero(bright)     # 框中心正好压在暗处，取最近的亮列重新起步
        if idx.size == 0:
            return x1, x2
        c = int(idx[np.argmin(np.abs(idx - c))])
    lo = c
    while lo > 0 and bright[lo - 1]:
        lo -= 1
    hi = c
    while hi < len(colv) - 1 and bright[hi + 1]:
        hi += 1
    if hi - lo < 8 or (lo == 0 and wx1 == 0) or (hi == len(colv) - 1 and wx2 == w):
        return x1, x2
    return wx1 + lo, wx1 + hi


def _runs_of(mask, minlen=30):
    """把布尔序列切成连续 True 段，返回 [(start, end)]（含端点）。"""
    out, s = [], None
    for i, b in enumerate(mask):
        if b and s is None:
            s = i
        elif not b and s is not None:
            if i - s >= minlen:
                out.append((s, i - 1))
            s = None
    if s is not None and len(mask) - s >= minlen:
        out.append((s, len(mask) - 1))
    return out


def find_bar_slots(frame):
    """在画面底部自动找三条并排的细长槽（HP / MP / EXP 的固定排版）。

    换客户端、换分辨率、换皮肤时不用手动标定——前提是"三条横排、等宽、靠屏幕下方"。
    做法：在底部 20% 高度逐行找亮段（V>=110），挑三条宽度接近、间隔很小、细长
    （宽高比>=5、高<=4.5%画面高）的相邻段，再按三条中心列向上/向下延伸出高度。
    候选取"最贴底"的那组，所以状态条被 UI 抬高一点也照样能找到。

    返回 [(x1, y1, x2, y2), ...]（像素，含边框，从左到右），找不到返回 None。
    """
    h, w = frame.shape[:2]
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]
    best = None
    for y in range(h - 1, int(h * 0.80) - 1, -1):
        rs = [r for r in _runs_of(v[y] >= BAR_EDGE_V, 30) if r[1] - r[0] + 1 <= w * 0.4]
        for i in range(len(rs) - 2):
            trio = rs[i:i + 3]
            ws = [t[1] - t[0] + 1 for t in trio]
            gaps = [trio[j + 1][0] - trio[j][1] - 1 for j in range(2)]
            if not all(0 <= g <= max(6, int(0.12 * max(ws))) for g in gaps):
                continue
            spread = max(ws) - min(ws)
            if spread > 0.3 * max(ws) or sum(ws) < w * 0.12:
                continue
            cols = [(a + b) // 2 for a, b in trio]
            y1 = y2 = y
            while y1 - 1 >= 0 and all(v[y1 - 1, c] >= BAR_EDGE_V for c in cols):
                y1 -= 1
            while y2 + 1 < h and all(v[y2 + 1, c] >= BAR_EDGE_V for c in cols):
                y2 += 1
            hh = y2 - y1 + 1
            if not (5 <= hh <= h * 0.045) or min(ws) / hh < 5:
                continue
            score = (abs(y2 - (h - 1)), spread / max(ws))   # 先求贴底，再求等宽
            if best is None or score < best[0]:
                best = (score, trio, y1, y2)
    if not best:
        return None
    _, trio, y1, y2 = best
    return [(a, y1, b, y2) for a, b in trio]


def autolocate_bars(frame):
    """自动定位三条槽，按 HP / MP / EXP 从左到右写入配置。返回 (ok, 说明, 配置)。"""
    slots = find_bar_slots(frame)
    if not slots:
        return False, "没在画面底部找到三条并排的槽，请手动标定", None
    h, w = frame.shape[:2]
    cfg = {}
    hues = {}
    for kind, (x1, y1, x2, y2) in zip(BAR_KINDS, slots):
        rect = {"x1": round(x1 / w, 4), "y1": round(y1 / h, 4),
                "x2": round(x2 / w, 4), "y2": round(y2 / h, 4)}
        hue = sample_bar_hue(frame, rect)
        hues[kind] = hue
        if hue is None:                       # 空条采样不到，退回该条默认色相
            hue = DEFAULT_BARS[kind]["hue"]
        cfg[kind] = {**rect, "hue": hue}
    # 三条全采样不到颜色 -> 多半是把别的东西（白底对话框之类）当成了槽，别覆盖原配置
    if all(v is None for v in hues.values()):
        return False, "找到的三段没有填充色，可能是误判，请手动标定", None
    ok, why = bars_valid(frame, cfg)           # 几何对了但指错地方，也别写进去
    if not ok:
        return False, f"定位结果没通过自检：{why}", None
    with bar_lock:
        BAR_CFG.clear()
        BAR_CFG.update(cfg)
    mark_bars(source="auto", res=(w, h))
    save_bars()
    return True, "已自动定位", cfg


def sample_bar_hue(frame, rect):
    """从条内左侧 1/4 采样填充色相。

    三条都是从左往右填充，左侧几乎总有颜色，所以标定那一刻顺手把颜色学下来，
    之后就不用猜"这个条是红是蓝"。采样不到（空条/框歪了）返回 None，测量时
    自动退化为纯饱和度+亮度判定。
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _roi_px(rect, w, h)
    x1, x2 = slot_bounds(frame, x1, y1, x2, y2)
    x2s = max(x1 + 1, x1 + max(2, (x2 - x1) // 4))
    sub = frame[y1:y2, x1:x2s]
    if sub.size == 0:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > BAR_S_MIN) & (hsv[..., 2] > BAR_V_MIN)
    if int(m.sum()) < 8:
        return None
    return _clean_hue(np.median(hsv[..., 0][m]))


def measure_bar(frame, rect, hue=None):
    """返回填充比例 0~1；ROI 无效返回 None。

    先把框自动补齐成整条槽（slot_bounds），再切成一列列：每列看中间 60% 高度的
    像素，够艳够亮（且色相对得上填充色）就算已填充。然后从左边数连续填充列，
    允许中间断 2 列（条上的高光/渐变会把个别列盖掉），断更多就认为到了空槽。
    分母是槽的内部宽度（去掉左右各 1px 边框），不是彩色填充的宽度。
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _roi_px(rect, w, h)
    if x2 - x1 < 8 or y2 - y1 < 2:
        return None
    sx1, sx2 = slot_bounds(frame, x1, y1, x2, y2)
    # 深色皮肤的槽（EXP 常见：空槽是暗的、不"亮"）会让 slot_bounds 把"彩色填充段"
    # 误当成整条槽 —— 分母缩到填充宽度，读数永远 100%。槽不可能比 ROI 还窄，
    # 遇到这种明显缩水的就退回用 ROI 当分母。
    if sx2 - sx1 < (x2 - x1) * 0.6:
        sx1, sx2 = x1, x2
    x1, x2 = sx1 + 1, sx2                # 去掉左右 1px 边框，numpy 切片末端正好排掉右框
    if x2 - x1 < 4:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    Hh = hsv[..., 0].astype(np.int16)
    S = hsv[..., 1].astype(np.int16)
    V = hsv[..., 2].astype(np.int16)

    hh = Hh.shape[0]
    a = int(hh * 0.2)
    b = max(a + 1, int(hh * 0.8))
    Hh, S, V = Hh[a:b], S[a:b], V[a:b]

    m = (S > BAR_S_MIN) & (V > BAR_V_MIN)
    if hue is not None:
        d = np.abs(Hh - int(round(hue)))
        m &= np.minimum(d, 180 - d) <= BAR_HUE_TOL
    col = m.mean(axis=0) > 0.35

    n = len(col)
    if n == 0:
        return None

    # 把"亮红/暗红/亮蓝/暗蓝"都当成同一类填充：判据是饱和度 + 色相，不再看绝对亮度。
    # 条上的白色文字会把填充切成几段，所以先把足够小的断口合并，再取最左边那段。
    runs = []
    start = None
    for i, v in enumerate(col):
        if bool(v) and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i - 1])
            start = None
    if start is not None:
        runs.append([start, n - 1])
    if not runs:
        return 0.0

    gap_limit = max(4, int(n * BAR_TEXT_GAP_RATIO))
    merged = []
    for s, e in runs:
        if not merged or s - merged[-1][1] - 1 > gap_limit:
            merged.append([s, e])
        else:
            merged[-1][1] = e

    lead_limit = max(8, int(n * BAR_LEAD_GAP_RATIO))
    candidates = [r for r in merged if r[0] <= n * 0.85]
    if not candidates:
        return 0.0
    run = min(candidates, key=lambda r: r[0])
    fill_start = 0 if run[0] <= lead_limit else run[0]
    fill_end = run[1] + 1
    return min(1.0, max(0.0, (fill_end - fill_start) / n))


def bars_valid(frame, cfg=None):
    """自检：手上这套坐标现在还是不是"三条并排的槽"。返回 (ok, 原因)。

    纯颜色/几何判据，不认字也不认皮肤：
      1. 槽宽 —— 真槽被 slot_bounds 撑出来最多比框宽一点；指到一片亮底板时会撑到几百像素。
      2. 横向跳变 —— 真槽横向只有"填充 → 空槽"一处颜色跳变；指错地方时整条都在花。
      3. 三条等宽 —— 三条槽是同一套 UI 画的，宽度必然接近。
    自检只用来判断"该不该重新自动定位"，不会改任何配置。
    """
    cfg = bar_snapshot() if cfg is None else cfg
    h, w = frame.shape[:2]
    widths = []
    for kind in BAR_KINDS:
        rect = cfg.get(kind)
        if not rect:
            return False, f"{BAR_LABEL[kind]} 还没有坐标"
        x1, y1, x2, y2 = _roi_px(rect, w, h)
        if x2 - x1 < 8 or y2 - y1 < 2:
            return False, f"{BAR_LABEL[kind]} 的框太小"
        sx1, sx2 = slot_bounds(frame, x1, y1, x2, y2)
        ws = sx2 - sx1
        if ws > max(int((x2 - x1) * 2.2), (x2 - x1) + 40):
            return False, f"{BAR_LABEL[kind]} 附近不是一条槽"
        sub = frame[y1:y2, sx1 + 1:sx2]
        if sub.shape[1] < 8 or sub.shape[0] < 2:
            return False, f"{BAR_LABEL[kind]} 裁出来的区域太小"
        med = np.median(sub.astype(np.int16), axis=0)          # 每列中位色
        d = np.abs(np.diff(med, axis=0)).sum(axis=1)
        d = np.convolve(d, np.ones(3, np.float32) / 3, mode="same")
        jumps = int((d > BAR_JUMP_MIN).sum())
        if jumps > max(4, int(ws * 0.15)):
            return False, f"{BAR_LABEL[kind]} 那一带颜色太碎"
        widths.append(ws)
    if widths and max(widths) - min(widths) > 0.3 * max(widths):
        return False, "三条槽宽度差太多"
    return True, ""


def bars_overlay_frame(frame, thresh=0.5):
    """把状态条的定位结果画在画面上（只给人看，不参与测量）。

    三种线各说一件事：
      白框  —— 参与判定的 ROI（bars.json 里存的那个框，实测会再自动外扩成整条槽）
      洋红框 —— slot_bounds 找出来的"整条槽"，也就是百分比的分母
      黄竖线 —— 当前算出来的填充终点（位置 = 读数）
    """
    out = frame.copy()
    h, w = out.shape[:2]
    cfg = bar_snapshot()
    for kind in BAR_KINDS:
        rect = cfg.get(kind)
        if not rect:
            continue
        x1, y1, x2, y2 = _roi_px(rect, w, h)
        try:
            val = measure_bar(frame, rect, rect.get("hue"))
        except Exception:  # noqa: BLE001
            val = None
        sx1, sx2 = slot_bounds(frame, x1, y1, x2, y2)
        top, bot = max(0, y1 - 2), min(h - 1, y2 + 2)
        # 槽（分母）：洋红，画在条上下的空白处，不压条本身
        cv2.rectangle(out, (sx1, top), (sx2 - 1, bot), (255, 0, 255), 1)
        # 填充终点：黄竖线
        if val is not None:
            fx = int(round(sx1 + 1 + val * max(1, sx2 - sx1 - 2)))
            cv2.line(out, (fx, max(0, y1 - 5)), (fx, min(h - 1, y2 + 5)), (0, 255, 255), 1)
        # ROI：白描边（画在框外一圈，因为条本身可能是白的/红的）
        cv2.rectangle(out, (max(0, x1 - 1), max(0, y1 - 1)),
                      (min(w - 1, x2 + 1), min(h - 1, y2 + 1)), (255, 255, 255), 1)
    return out


def bars_debug_frame(frame):
    """给前端/自检用：把三个 ROI 和逐列判定结果画出来。"""
    out = frame.copy()
    cfg = bar_snapshot()
    h, w = out.shape[:2]
    for kind in BAR_KINDS:
        rect = cfg.get(kind)
        if not rect:
            continue
        x1, y1, x2, y2 = _roi_px(rect, w, h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 1)
        cv2.putText(out, kind.upper(), (x1, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA)
    return out


bar_state = {
    "enabled": True,
    "values": {k: None for k in BAR_KINDS},
    "display_values": {k: None for k in BAR_KINDS},
    "updated": 0.0,
    "error": "",
    "note": "",          # 自检/自动定位的结果说明，给前端显示
    "fps": 0.0,
}
_bar_thread_started = [False]


BAR_CHECK_EVERY = 20        # 每 20 帧（约 2s）做一次自检
BAR_RETRY_SEC = 5.0         # 自检不过时，最多每 5s 重定位一次，别把 CPU 吃满
BAR_DROP_CONFIRM = 3        # HP/MP 掉血要连续这么多帧确认，挡单帧误识别导致的乱喝药
BAR_DISPLAY_WINDOW_SEC = 2.0  # WebUI 血条只看最近 2 秒，过滤受伤时约 1 秒的闪动
BAR_DISPLAY_DEADBAND = 0.7    # 小于约 1 像素的百分比变化不更新显示


def maybe_autolocate(frame):
    """坐标来源是 auto 时，自己判断要不要重新定位。

    触发条件：客户区分辨率变了，或者周期自检判定现在这套坐标已经不像三条槽
    （换客户端/换皮肤/窗口被识别成别的尺寸都会撞上）。手动标定过就不动，只提示。
    """
    h, w = frame.shape[:2]
    source = BAR_META.get("source", "auto")
    res = BAR_META.get("res")
    moved = bool(res) and (abs(res[0] - w) > 2 or abs(res[1] - h) > 2)
    ok, why = bars_valid(frame, bar_snapshot())
    if ok and not moved:
        bar_state["note"] = "自动定位有效" if source == "auto" else "手动标定有效"
        return False
    if source == "manual":
        bar_state["note"] = "手动标定的坐标对不上这个画面，可点「自动定位」" if not ok else "手动标定有效"
        return False
    if time.time() < bar_state.get("_next_try", 0.0):
        return False
    bar_state["_next_try"] = time.time() + BAR_RETRY_SEC
    ok2, msg, _ = autolocate_bars(frame)
    bar_state["note"] = msg if ok2 else f"自动定位失败：{msg}"
    return ok2


def _stable_display_value(kind, value, prev, samples, now):
    """面板显示值：HP/MP 使用最近两秒的中位数，避免短时闪烁。

    挂机决策继续读 bar_state["values"]，这里只产出给前端画的值。
    单帧读不到时保留上一次显示值，免得面板一闪变成「—」。
    """
    if kind not in ("hp", "mp"):
        if value is not None:
            prev[kind] = value
        return prev.get(kind)

    if value is None:
        return prev.get(kind)

    queue = samples.setdefault(kind, [])
    queue.append((now, float(value)))
    cutoff = now - BAR_DISPLAY_WINDOW_SEC
    while queue and queue[0][0] < cutoff:
        queue.pop(0)
    ordered = sorted(v for _, v in queue)
    mid = len(ordered) // 2
    median = (ordered[mid] if len(ordered) % 2
              else (ordered[mid - 1] + ordered[mid]) / 2.0)

    old = prev.get(kind)
    if old is None:
        prev[kind] = median
    elif abs(median - old) >= BAR_DISPLAY_DEADBAND:
        prev[kind] = median
    return prev.get(kind)


def bars_loop():
    prev = {}
    drop_streak = {}
    display_prev = {}
    display_samples = {}
    profile_generation = _profile_generation
    n, t0 = 0, time.perf_counter()
    tick = 0
    while True:
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        if profile_generation != _profile_generation:
            profile_generation = _profile_generation
            prev.clear()
            drop_streak.clear()
            display_prev.clear()
            display_samples.clear()
        if not bar_state["enabled"] or not screen.grabber.window_found:
            time.sleep(0.25)
            continue
        frame = screen.grabber.snapshot()
        tick += 1
        if tick == 1 or tick % BAR_CHECK_EVERY == 1:
            try:
                if maybe_autolocate(frame):
                    prev.clear()
                    display_prev.clear()
                    display_samples.clear()
                    continue           # 换了一套坐标，这一帧作废，下一帧用新坐标算
            except Exception as e:  # noqa: BLE001
                bar_state["error"] = f"autolocate: {type(e).__name__}: {e}"
        cfg = bar_snapshot()
        vals = {}
        display_vals = {}
        now = time.monotonic()
        for kind in BAR_KINDS:
            rect = cfg.get(kind)
            try:
                p = measure_bar(frame, rect, rect.get("hue")) if rect else None
            except Exception as e:  # noqa: BLE001
                bar_state["error"] = f"{kind}: {type(e).__name__}: {e}"
                p = None
            if p is not None:
                last = prev.get(kind)
                # 掉血要立刻反映（alpha 大），回血慢慢跟上（alpha 小）
                alpha = 0.9 if last is None or p < last else 0.35
                smooth = p if last is None else last + (p - last) * alpha
                if kind in ("hp", "mp") and last is not None and smooth < last:
                    # 单帧误读（槽边高光/UI 遮挡）会把读数瞬间拉低，进而触发乱喝药。
                    # 掉血连续确认 BAR_DROP_CONFIRM 帧才采信；这期间维持上一次读数。
                    n_drop = drop_streak.get(kind, 0) + 1
                    drop_streak[kind] = n_drop
                    if n_drop < BAR_DROP_CONFIRM:
                        smooth = last
                else:
                    drop_streak[kind] = 0
                prev[kind] = smooth
                vals[kind] = round(smooth * 100, 1)
            else:
                drop_streak[kind] = 0
                vals[kind] = None
            display_vals[kind] = _stable_display_value(
                kind, vals[kind], display_prev, display_samples, now)
        if profile_generation != _profile_generation:
            continue
        with bar_lock:
            bar_state["values"] = vals
            bar_state["display_values"] = display_vals
            bar_state["updated"] = time.time()
        explog.exp_record(vals.get("exp"))
        n += 1
        dt = time.perf_counter() - t0
        if dt >= 2.0:
            bar_state["fps"], n, t0 = n / dt, 0, time.perf_counter()
        time.sleep(0.1)


def ensure_bars_thread():
    if _bar_thread_started[0]:
        return
    _bar_thread_started[0] = True
    threading.Thread(target=bars_loop, daemon=True, name="bars").start()


def start():
    """启动状态条测量线程。"""
    ensure_bars_thread()
