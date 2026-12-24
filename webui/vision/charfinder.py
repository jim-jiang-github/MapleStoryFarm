# -*- coding: utf-8 -*-
"""人物定位：名字牌模板匹配（多级搜索、框级防抖、尺度自标定）。"""
import base64
import json
import threading
import time

import cv2
import numpy as np

from capture import screen
from infra import jsonstore
from infra import paths as apppaths
import bot as botmod


# ---------------- 人物定位（名字牌模板匹配） ----------------
# 2D 客户端里名字牌是叠在画面上的 UI 文本，像素尺寸不随分辨率变（换分辨率它还是
# 那么高），所以拿 WebUI 上框出来的一小块名字牌当模板，用 TM_CCOEFF_NORMED 在
# 整幅画面里找最强响应就能定位人物——比找人形轮廓稳得多，也不吃模型。
#
# 全画面直搜 1366x768 要 15~25ms，所以分两级：半分辨率粗搜（~4ms）+ 命中点附近
# 按原尺寸精修（~2ms）。跑在独立线程里按 15fps 走，不占检测线程的推理时间。
CHAR_TPL_FILE = apppaths.data_file("chartpl.png")
CHAR_CONF_FILE = apppaths.data_file("charconf.json")
CHAR_THRESH_DEFAULT = 0.80
CHAR_MIN_W, CHAR_MIN_H = 24, 8      # 比这还小的框多半是框歪了
CHAR_LOST_AFTER = 6.0               # 没命中后按住旧位置多久才当真丢了（秒）。
                                    # 人物经常只是名字牌被挡（怪贴脸/掉落物/特效
                                    # 盖住），等一会儿自己就恢复：期间按住最后
                                    # 认到的位置不动（画面标记照画、bot 拿旧框
                                    # 照常打），超时才清框走「丢失」逻辑。
CHAR_FPS = 15
# 怪物框与人物身体框的重叠比例（交集/较小框面积）超过它，就当这只怪「和人物
# 完全重叠」：人挡怪/怪挡人时 YOLO 的框会乱抖，锁定和挂机跟着乱选目标，不如
# 当没看见。人物丢了（模板没匹配上）时不做这个过滤。
CHAR_OVERLAP_HIDE = 0.8
# 尺度只在「分数确实很硬」时采信：画面里没有这块图时，随便一个尺度也能刷到 0.7 上下
# 的假高分，按它把模板压扁，之后就永远匹配不上了。名字牌真身在 0.95 以上，所以
# 0.88 这条线足够区分「真找到了、只是尺度差了 2%」和「画面里压根没有人」。
CHAR_SCALE_MIN_SCORE = 0.88
CHAR_SCALE_COARSE_MIN = 0.80    # 半分辨率粗扫的采信线（会回全图复核）
CHAR_SCALE_ACCEPT = 0.82        # 全尺度扫描采纳新尺度的实际底线：
                                # 名字牌被特效/称号压住一角时常只有 0.84~0.86，
                                # 仍远高于面板阈值；旧代码固定 0.88 会把正确尺度丢掉。

char_lock = threading.Lock()
char_conf_lock = threading.RLock()
char_state = {
    "enabled": True,
    "thresh": CHAR_THRESH_DEFAULT,
    "tpl": None,          # 模板原图（灰度，未裁紧；换尺度时由它重算）
    "tpl_w": None,        # 裁紧 + 平滑后的白字掩码：实际参与匹配的就是它
    "size": (0, 0),
    "box": None,          # 最近一次命中的框 [x1,y1,x2,y2]（全分辨率）
    "last_box": None,     # 清框后仍保留的上次可信位置，供遮挡时局部重捕获
    "nav_hint": None,     # 寻路小地图粗定位给出的屏幕脚底提示 (x,y,expire_ts)
    "dir": "above",       # 箭头恒朝上（名字牌在脚下）。原来的「朝下/朝上」选项已去掉。
    "scale": 1.0,         # 匹配用的缩放（上传的图和实际画面像素尺度不一致时自动标定）
    "calib_w": None,      # 标定尺度时的画面宽度：名字牌像素尺寸 ∝ 窗口宽度，靠它自愈
    "score": 0.0,
    "ts": 0.0,
    "misses": 0,
    "pending": None,      # 嫌疑跳变候选 (box, hits)：攒够帧数才切过去
    "guard": 0,           # 当前 pending 的命中帧数（0 = 正常跟踪）
    "force_switch": False,  # 传送后下一帧直接接受新框，不等 4 帧确认
    "frame_size": None,   # 标定/上次重标时的画面尺寸 (W, H)：只有它变了才允许改尺度
    "sweep_fails": 0,     # 连扫几次都没结果就停手，别每 4 秒全尺度空扫
    "face": 0,            # 从画面位移观察到的朝向（1 右 / -1 左 / 0 未知）：挂机关着时也更新
    "face_anchor": None,  # 朝向观测锚点：人物身体中心的上一次参考位置
    "error": "",
    "errors": 0,          # 连续抛异常的轮数：连抛就丢掉这个框重找，别死抱着它
}
# 找人的线程句柄。以前用一个 [False] 布尔记「起过了」，一旦线程因为异常挂了，
# 这个标记还是 True，之后就不再有人去匹配了 —— 表现就是「清掉模板之后再传图，
# 人物标记再也不回来」。改成看 is_alive()，挂了能自己重新拉起来。
from infra.worker import Worker

char_thread = Worker("character")
stop = char_thread.stop
_profile_generation = 0


def observe_face(box):
    """从人物框的水平位移观察朝向（阈值和 bot._watch_face 是同一套）。

    bot 只在挂机跑的时候才观测朝向：挂机关着、你手动用方向键走的时候，画面上
    那个「身前」技能的框就一直是停在上一次的朝向。这里在找人线程里一直观测，
    手动走两步框就跟着翻（模板抖动只有 ±几像素，凑不够阈值，不会误翻）。
    """
    cx = (float(box[0]) + float(box[2])) / 2.0
    with char_lock:
        a = char_state["face_anchor"]
        if a is None:
            char_state["face_anchor"] = cx
            return
        d = cx - a
        if d >= botmod.MOVE_FACE_PX:
            char_state["face"], char_state["face_anchor"] = 1, cx
        elif d <= -botmod.MOVE_FACE_PX:
            char_state["face"], char_state["face_anchor"] = -1, cx


def reset_face():
    """朝向记忆作废（丢人/没模板）：别拿旧朝向画框。"""
    with char_lock:
        char_state["face"] = 0
        char_state["face_anchor"] = None


def _clamp_thresh(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return CHAR_THRESH_DEFAULT
    return round(min(0.95, max(0.30, v)), 2)


def _save_char_conf():
    with char_conf_lock:
        if apppaths.PROFILE_SWITCHING:
            return
        try:
            jsonstore.write_json(CHAR_CONF_FILE, {
                "enabled": char_state["enabled"], "thresh": char_state["thresh"],
                "scale": char_state["scale"], "calib_w": char_state["calib_w"]},
                indent=None)
        except Exception:
            pass


def _read_profile_conf(path):
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("人物识别配置格式无效")
    return raw


def profile_threshold(path, active):
    if active:
        with char_lock:
            return char_state["thresh"]
    with char_conf_lock:
        return _clamp_thresh(_read_profile_conf(path).get("thresh", CHAR_THRESH_DEFAULT))


def set_profile_threshold(path, value, active):
    value = _clamp_thresh(value)
    if active:
        with char_lock:
            with char_conf_lock:
                data = _read_profile_conf(path)
                data.update({key: char_state[key] for key in ("enabled", "scale", "calib_w")})
                data["thresh"] = value
                jsonstore.write_json(path, data, indent=None)
                char_state["thresh"] = value
                char_state["misses"] = 0
    else:
        with char_conf_lock:
            data = _read_profile_conf(path)
            data["thresh"] = value
            jsonstore.write_json(path, data, indent=None)
    return value


def _load_char_conf():
    try:
        raw = json.loads(CHAR_CONF_FILE.read_text("utf-8"))
    except Exception:
        raw = {}
    char_state["enabled"] = bool(raw.get("enabled", True))
    char_state["thresh"] = _clamp_thresh(raw.get("thresh", CHAR_THRESH_DEFAULT))
    char_state["dir"] = "above"      # 箭头固定朝上：旧配置文件里的 dir 一律忽略
    try:
        char_state["scale"] = min(3.0, max(0.25, float(raw.get("scale", 1.0))))
    except (TypeError, ValueError):
        char_state["scale"] = 1.0
    try:                             # 旧配置没有这一项：留 None，下次跟丢时按扫描标定
        cw = raw.get("calib_w")
        char_state["calib_w"] = int(cw) if cw and int(cw) > 0 else None
    except (TypeError, ValueError):
        char_state["calib_w"] = None
CHAR_WHITE_THR = 185       # 帧里「白字」的亮度下限
CHAR_TXT_THR = 150         # 模板里白字的亮度下限
CHAR_BLUR_SIGMA = 1.0      # 匹配前的高斯平滑（把 1~2px 笔画糊到 3~4px，峰变宽）
# 白字图里 99% 是 0（黑）。直接做 TM_CCOEFF_NORMED，那些全黑的小窗口方差≈0，
# 归一化时除出来一堆 1.000 的假峰（实测 top5 全是 1.000，真身只有 0.958 排不上）。
# 给两边都加 0.02 的底噪，常值窗口的相关系数就退回 0，假峰全消失。
CHAR_EPS = 0.02
CHAR_LOCAL_RADIUS = 60     # 锁定后先在上一帧位置 ±60px 里找
CHAR_WIDE_RADIUS = 200     # 找不到再放宽到 ±200（跳跃/瞬移，不改走全图）
CHAR_REACQ_MISS = 6        # 连续 miss 这么多帧才回退全图重找
CHAR_DIST_PENALTY = 0.05   # 多候选时对「离上次位置远」的轻微惩罚
# 跟踪可以比「重新捕获」松一点：名字牌被怪名/伤害数字压住一角时分数会从 0.92 掉到
# 0.78 左右，但位置纹丝不动。这种照收，否则会闪一下「丢了」再重找，看着就是框在闪。
# 前提是峰值离原位置不超过 CHAR_TRACK_PX（真的没动），位置对不上就老实判丢。
CHAR_TRACK_DROP = 0.10
CHAR_TRACK_PX = 12.0
# 名字牌被怪名 / 掉落物 / 对话框盖住一角时，整块模板分数会掉到门限以下。
# 用模板左 / 中 / 右三段在旧框附近兜底匹配，只要一段仍清楚、位置也紧贴旧框，
# 就按整块名字牌的位置继续跟，不让 ME 标记在挂机途中突然消失。
CHAR_PARTIAL_MIN_SCORE = 0.62
CHAR_PARTIAL_NEAR_PX = 48.0
CHAR_PARTIAL_GLOBAL_MIN = 0.68
CHAR_PARTIAL_SMALL_MIN_SCORE = 0.70
# 屏幕 HUD 区（底部状态栏/顶部/左右两条）里也印着玩家名字，而且那处白字的形状和
# 名字牌完全一样（实测分数 0.92，只比真身低 0.06）。人物走出画面时全图搜索会锁到
# 那儿去，看起来就是「框突然跳到左下角」。落在这些区域里的候选要额外扣分。
CHAR_HUD_PENALTY = 0.12
CHAR_HUD_BOTTOM = 0.90     # y > 90%H；底部角色栏/状态栏里的同名文字比这还低
CHAR_HUD_TOP = 0.05        # y < 5%H
CHAR_HUD_SIDE = 0.09       # 左上角 9% 宽是小地图；不能整条惩罚右侧，目标 2
                           # 在相机右边界钳制时会站在画面 x≈93% 的位置。
CHAR_HUD_LEFT_BOTTOM = 0.25  # 左侧 HUD 只占左上角；底部平台的角色也能站在最左边，
                             # 不能因为 x<9% 就把真实名字牌整条丢掉（真机实测）。
# 小地图粗定位给的屏幕提示与旧框差太远 = 旧框已经跟到别的白字（怪物名/掉落数字/
# 其他角色）。此时不再用旧框做局部续命，改从提示附近重找。
CHAR_HINT_TRUST_PX = 160.0
CHAR_HINT_RADIUS = 90

# ---- 人物框的防抖 / 防跳变 ----
# 局部搜索已经把位置约束在上一帧附近，但「附近」在 ±200px 宽搜时足够装下另一行
# 同名白字（小地图里的自己、队伍栏、聊天窗冒出的同名字）；一次误匹配就会把框甩到
# 那边去，下一帧又甩回来，看着像「标记被别的东西引走了」。所以对框本身再加三道闸：
CHAR_DEADZONE_PX = 2.5     # 位移小于这个当没动（匹配峰在原地 ±1px 抖，别让框跟着颤）
CHAR_SMOOTH_PX = 12.0      # 这么小的位移做 EMA，把抖动吃掉；更大的直接跟手
CHAR_SMOOTH_ALPHA = 0.60   # EMA 系数：越小越稳、越滞后（0.6 时 7px/帧 的慢走滞后约 5px）
CHAR_JUMP_PX = 90.0        # 单帧位移超过它就算「跳变」：正常跑动一帧只走 10~40px
CHAR_JUMP_CONFIRM = 4      # 跳变位置要连续这么多帧落在同一处，才承认是真瞬移（约 0.27s）


def _white_map(gray, thr=None):
    """帧 -> 白字似然图。

    为什么不用灰度/边缘做相关：名字牌是纯白细笔画，底下是滚动的地面和特效，同一行字
    相邻两帧的灰度分能从 1.00 掉到 0.77；灰度还要求背景亮度也一致（实测模板背景均值
    19、帧里 136，直接灰度匹配峰值只有 0.74，而且误检能到 0.64，根本分不开）。

    这里只保留「亮且细」的像素：顶帽 = 原图 - 开运算。开运算会把大块亮区（云、白墙、
    地面高光）留下来，相减后归零；只有 1~2px 宽的笔画会被保留。这样背景怎么变都不影响，
    剩下的纯白细结构里，模板的形状就是唯一线索。
    """
    thr = CHAR_WHITE_THR if thr is None else thr
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k)
    top = cv2.subtract(gray, opened)
    m = ((gray >= thr) & (top >= 18)).astype(np.float32)
    if m.sum() < 8:                       # 这一块压根没有白字
        return m + CHAR_EPS
    return cv2.GaussianBlur(m, (0, 0), CHAR_BLUR_SIGMA) + CHAR_EPS


def _text_spread(gray):
    """白字在图上铺开的比例 (宽比, 高比)。两者都很大 = 传的是整张截图，不是名字牌。"""
    m = (gray >= CHAR_TXT_THR)
    if int(m.sum()) < 25:
        return 0.0, 0.0
    ys, xs = np.where(m)
    h, w = gray.shape[:2]
    return ((xs.max() - xs.min() + 1) / float(w), (ys.max() - ys.min() + 1) / float(h))


def _char_tpl_mask(gray):
    """模板灰度图 -> (裁紧后的灰度, 白字掩码[未模糊])。

    上传的图往往带一圈背景（实测用户那张 20px 高里有 3 行纯背景），背景会把相关分数
    拉低、还会把框撑大。这里按白字外接框裁紧，只留 2px 余量。
    """
    m = (gray >= CHAR_TXT_THR).astype(np.uint8)
    if int(m.sum()) >= 25:
        ys, xs = np.where(m > 0)
        pad = 2
        y0, y1 = max(0, int(ys.min()) - pad), min(gray.shape[0], int(ys.max()) + 1 + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(gray.shape[1], int(xs.max()) + 1 + pad)
        gray = gray[y0:y1, x0:x1]
        m = (gray >= CHAR_TXT_THR).astype(np.uint8)
    if int(m.sum()) < 20:                 # 不是纯白字（灰字/描边字）：按分位数兜底
        t = float(np.percentile(gray, 90))
        m = (gray >= t).astype(np.uint8)
    return gray, m.astype(np.float32)


def _tpl_mask_at(gray, scale=1.0):
    """按指定缩放生成匹配用的模板（裁紧 + 缩放 + 平滑）。"""
    _, m = _char_tpl_mask(gray)
    if abs(scale - 1.0) > 0.005:
        w = max(8, int(round(m.shape[1] * scale)))
        h = max(5, int(round(m.shape[0] * scale)))
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(m, (0, 0), CHAR_BLUR_SIGMA) + CHAR_EPS


def _gray_from_image(raw):
    """bytes -> 灰度图。解码失败返回 None。"""
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _decode_data_url(s):
    """data:image/png;base64,xxx -> bytes。只认 data URL，避免读任意路径。"""
    if not isinstance(s, str) or "," not in s:
        return None
    head, b64 = s.split(",", 1)
    if "base64" not in head:
        return None
    try:
        return base64.b64decode(b64)
    except Exception:
        return None


def _set_char_tpl(gray, scale=1.0):
    """装上模板。gray 存原图（换尺度时重算用），tpl_w 是实际参与匹配的掩码。"""
    tpl_w = _tpl_mask_at(gray, scale)
    # 缩得太小就别认这个尺度：掩码只剩十几个像素时，画面里随便一小块白边都能刷到
    # 0.8 以上，框会画到血条边、EXP 条那种地方去。宁可回 1:1。
    if tpl_w.shape[1] < CHAR_MIN_W or tpl_w.shape[0] < CHAR_MIN_H:
        scale = 1.0
        tpl_w = _tpl_mask_at(gray, scale)
    h, w = tpl_w.shape[:2]
    with char_lock:
        char_state["tpl"] = gray
        char_state["tpl_w"] = tpl_w
        char_state["size"] = (w, h)
        char_state["scale"] = scale
        char_state["box"] = None
        char_state["last_box"] = None
        char_state["nav_hint"] = None
        char_state["score"] = 0.0
        char_state["misses"] = 0
        char_state["pending"] = None
        char_state["guard"] = 0
        char_state["error"] = ""


def _probe_scale(fw, gray, sc):
    """在某个尺度上试一次，返回 (score, scale, 显著性) 或 None。

    显著性 = 最高分 - 99.9 分位分（降采样算，够用且快）。
    """
    H, W = fw.shape[:2]
    t = _tpl_mask_at(gray, sc)
    # 尺寸下限用 CHAR_MIN_W/CHAR_MIN_H：比这更小的掩码匹配出来的峰毫无意义
    # （21×6 的小块在血条边缘能刷到 0.83，之前就是这么把框画到血条上去的）
    if (t.shape[0] < CHAR_MIN_H or t.shape[1] < CHAR_MIN_W
            or t.shape[0] >= H or t.shape[1] >= W):
        return None
    r = cv2.matchTemplate(fw, t, cv2.TM_CCOEFF_NORMED)
    # 不能只取全局最高分：底部角色栏里也印着一样的名字，某些尺度下它的相关分
    # 比真名字牌还高（实测 0.90 对 0.83）。先取多个峰，再按 HUD 位置扣分，
    # 选第一个落在正常游戏区域的峰。
    best = None
    for score, px, py in _best_peaks(r, 8):
        box = [px, py, px + t.shape[1], py + t.shape[0]]
        value = score - _hud_penalty(box, W, H)
        if best is None or value > best[0]:
            best = (value, score)
    if best is None:
        return None
    return float(best[1]), sc, 1.0     # 第三项留给以后换度量用，CCOEFF 不需要


def _char_scale_sweep(gray, frame_gray):
    """找一个让模板和画面像素尺度对得上的缩放，返回 (score, scale)。

    名字牌是 2D UI，同一台机器稳定运行时 1:1 就够；但换窗口大小、换分辨率、或者
    上传的图是从别的分辨率截图（4K、手机截图）裁的，尺度能差一倍。实测尺度差 2%
    分数就从 0.98 掉到 0.93，差 8% 直接跳到别处。

    全程在**全分辨率**上扫：曾经试过半分辨率粗扫省时间，但名字牌在半分辨率下只剩
    十几像素宽，笔画糊成一片，0.5 和 0.32 分数一样 —— 扫出来的尺度全是错的。
    全图扫 0.30~3.00（步长 5%）几百毫秒，只在「上传」和「跟丢 4 秒后重标」时跑，
    不进每帧路径。上限放到 3.0 是因为窗口能从 1366 拉到 2049（名字牌 1.5 倍），
    以前卡在 1.62，大窗口的尺度根本扫不到，只能永远 1:1 匹配不上。
    """
    fw = _white_map(frame_gray)   # 全图搜索
    H, W = fw.shape[:2]
    # 底部角色栏和顶部状态栏不参与尺度标定。它们会重复显示玩家名字，
    # 相关峰可以高过人物脚下的真名字牌，把 scale 带偏（1.00 -> 1.08）。
    fw[:int(H * CHAR_HUD_TOP), :] = CHAR_EPS
    fw[int(H * CHAR_HUD_BOTTOM):, :] = CHAR_EPS
    best = None                          # (score, scale, sig)
    for sc in np.arange(0.30, 3.001, 0.05):
        got = _probe_scale(fw, gray, round(float(sc), 3))
        if got is not None and (best is None or got[0] > best[0]):
            best = got
    if best is None:
        return 0.0, 1.0
    if best[0] >= CHAR_SCALE_COARSE_MIN:
        # 在最佳尺度附近再细调一次，免得 5% 的步长把分数压在 0.93 这种半高不高的位置
        for d in (-0.035, -0.02, 0.02, 0.035):
            got = _probe_scale(fw, gray, round(best[1] + d, 3))
            if got is not None and got[0] > best[0]:
                best = got
    # 采纳线取「固定底线」和「面板阈值」里更严的那个，但不再无脑卡 0.88：
    # 0.84 的峰在阈值 0.79 下已经是可靠命中，退回 1:1 反而彻底认不出。
    accept = max(CHAR_SCALE_ACCEPT, float(char_state["thresh"]) + 0.02)
    if best[0] < accept:
        return best[0], 1.0
    return best[0], round(best[1], 3)


def _install_char_tpl(gray, preserve_existing=False):
    """装模板并标定尺度：返回 (score, scale)。

    更新已有模板时优先保留原尺度。名字牌模板只是局部替换（同一角色、同一分辨率），
    重新全尺度扫描会把底部角色栏里的同名文字当真身，之前正确的 1.00 被扫成
    1.08，之后人物就认不到了。只有首次上传、或画面宽度确实变了才重新标定。
    """
    frame = screen.grabber.snapshot()
    fg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = fg.shape[:2]
    with char_lock:
        had_tpl = char_state["tpl"] is not None
        old_scale = float(char_state["scale"])
        old_calib_w = char_state["calib_w"]
        thresh = float(char_state["thresh"])

    score = 0.0
    scale = None
    if preserve_existing and had_tpl and old_calib_w:
        pred = old_scale
        if abs(W - old_calib_w) >= 4:
            pred = min(3.0, max(0.25, old_scale * float(W) / float(old_calib_w)))
        tpl_w = _tpl_mask_at(gray, pred)
        if tpl_w.shape[0] < H and tpl_w.shape[1] < W:
            score = _char_score(fg, tpl_w)
        # 旧尺度在当前画面仍然说得过去就沿用，包括同宽度的情况。当前配置本身
        # 存着被误标出来的 1.08 时，它在真名字牌上的分数只有 0.68，明显低于
        # 0.70，此时必须重新标定；否则「保留旧值」会把坏配置一直传下去。
        if score >= max(0.70, thresh - 0.10):
            scale = round(pred, 3)
    if scale is None:
        score, scale = _char_scale_sweep(gray, fg)
    _set_char_tpl(gray, scale)
    with char_lock:
        char_state["scale"] = scale
        # 记住标定时的画面尺寸/宽度：以后窗口一变，名字牌像素尺寸跟着变，
        # 就按宽度比例把尺度换过去（calib_w 是给这条自愈用的）
        char_state["frame_size"] = (fg.shape[1], fg.shape[0])
        char_state["calib_w"] = int(fg.shape[1])
    _save_char_conf()
    # 立刻在整幅画面上跑一次，命中就把标记点上，前端马上能看到
    box, sc2 = find_char(frame)
    with char_lock:
        char_state["score"] = round(sc2, 3)
        if sc2 >= char_state["thresh"]:
            char_state["box"] = box
            char_state["ts"] = time.time()
            char_state["misses"] = 0
    ensure_char_thread()
    return sc2, scale


def probe_char_template(gray, frame=None):
    """只算候选模板在当前画面里的最佳匹配分和尺度，不改状态、不落盘。

    上传前的硬门限要用它：旧流程先把图写进 chartpl.png，再在分数很低时
    只弹个提示，结果「HERO」这种截错的图也会被保存成人物模板，之后
    find_char 永远认不到人，挂机看起来就像 YOLO 有怪但人物不打。
    """
    if frame is None:
        frame = screen.grabber.snapshot()
    fg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return _char_scale_sweep(gray, fg)


def load_char_tpl():
    if not CHAR_TPL_FILE.exists():
        return
    try:
        buf = np.frombuffer(CHAR_TPL_FILE.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    except Exception:
        img = None
    if img is None or not img.size or img.shape[1] < CHAR_MIN_W:
        return
    _set_char_tpl(img, char_state["scale"])


def reload_profile():
    global CHAR_TPL_FILE, CHAR_CONF_FILE, _profile_generation
    CHAR_TPL_FILE = apppaths.data_file("chartpl.png")
    CHAR_CONF_FILE = apppaths.data_file("charconf.json")
    with char_lock:
        char_state.update({
            "enabled": True,
            "thresh": CHAR_THRESH_DEFAULT,
            "tpl": None,
            "tpl_w": None,
            "size": (0, 0),
            "box": None,
            "last_box": None,
            "nav_hint": None,
            "scale": 1.0,
            "calib_w": None,
            "score": 0.0,
            "ts": 0.0,
            "misses": 0,
            "pending": None,
            "guard": 0,
            "force_switch": False,
            "frame_size": None,
            "sweep_fails": 0,
            "face": 0,
            "face_anchor": None,
            "error": "",
            "errors": 0,
        })
        _profile_generation += 1
    _load_char_conf()
    load_char_tpl()


def _best_peaks(res, n=5, rx=24, ry=8):
    """取 n 个非极大峰（分数降序），就地抹掉邻域。返回 [(score, x, y)]。"""
    out = []
    r = res.copy()
    for _ in range(n):
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx <= 0:
            break
        out.append((float(mx), int(loc[0]), int(loc[1])))
        x, y = loc
        r[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1.0
    return out


def _local_search(g, tpl_w, box, radius):
    """在 box 周围 ±radius 里搜一次，返回 (box, score) 或 None（峰压在边界上）。

    box 用的是**这张图 g 的坐标**。要是上一帧的框跑到这张图外面或窗口刚变过尺寸，
    切出来就是空矩阵，morphologyEx 直接抛
    `!_src.empty()`；异常被 char_loop 吞掉后 misses 不涨、box 不清，下一轮拿同一个
    坏框再抛一次 —— **永久卡死**（实测：框停在画面外，两分钟一次都没刷新，
    用户看到的就是「有概率识别不到」）。所以先确认切得出东西，再动 OpenCV。
    """
    th, tw = tpl_w.shape[:2]
    H, W = g.shape[:2]
    x1, y1 = max(0, int(box[0]) - radius), max(0, int(box[1]) - radius)
    x2, y2 = min(W, int(box[2]) + radius), min(H, int(box[3]) + radius)
    if x2 - x1 < tw or y2 - y1 < th:      # 空切片 / 比模板还小：这一级没得搜
        return None
    local = _white_map(g[y1:y2, x1:x2])
    if local.shape[0] < th or local.shape[1] < tw:
        return None
    res = cv2.matchTemplate(local, tpl_w, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    # 峰压在局部切片边上：人已经走出去了，这一级的结果不可信
    if (loc[0] <= 1 or loc[1] <= 1 or
            loc[0] >= res.shape[1] - 2 or loc[1] >= res.shape[0] - 2):
        return None
    bx, by = x1 + int(loc[0]), y1 + int(loc[1])
    box = [bx, by, bx + tw, by + th]
    if _hud_penalty(box, W, H) > 0:
        return None
    return box, float(mx)


def _local_search_partial(g, tpl_w, box, radius):
    """用名字牌的左/中/右三段在旧框附近兜底，返回 (整框, 分数) 或 None。

    整块匹配在遮挡时会掉到 0.3~0.7，但未被盖住的那段字仍然很清晰。这里只认
    靠近旧框的结果，避免把 HUD 里的同名文字或怪名当成人物。
    """
    th, tw = tpl_w.shape[:2]
    H, W = g.shape[:2]
    x1, y1 = max(0, int(box[0]) - radius), max(0, int(box[1]) - radius)
    x2, y2 = min(W, int(box[2]) + radius), min(H, int(box[3]) + radius)
    if x2 - x1 < tw * 0.6 or y2 - y1 < th:
        return None
    local = _white_map(g[y1:y2, x1:x2])
    best = None
    for frac in (0.60, 0.40, 0.30, 0.25):
        seg_w = max(8, int(round(tw * frac)))
        starts = tuple(sorted({0, max(0, (tw - seg_w) // 2), tw - seg_w}))
        floor = (CHAR_PARTIAL_MIN_SCORE if frac >= 0.5
                 else CHAR_PARTIAL_SMALL_MIN_SCORE)
        for sx in starts:
            seg = tpl_w[:, sx:sx + seg_w]
            sh, sw = seg.shape[:2]
            if local.shape[0] < sh or local.shape[1] < sw:
                continue
            res = cv2.matchTemplate(local, seg, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < floor:
                continue
            if (loc[0] <= 1 or loc[1] <= 1 or
                    loc[0] >= res.shape[1] - 2 or loc[1] >= res.shape[0] - 2):
                continue
            fx, fy = x1 + loc[0] - sx, y1 + loc[1]
            if fx < 0 or fy < 0 or fx + tw > W or fy + th > H:
                continue
            full = [fx, fy, fx + tw, fy + th]
            if _hud_penalty(full, W, H) > 0:
                continue
            dist = _bbox_dist(full, box)
            if dist > CHAR_PARTIAL_NEAR_PX:
                continue
            # 单字片段更容易出现 1~2 字的平移歧义，用距离做轻微排序惩罚。
            val = float(mx) - 0.002 * dist
            if best is None or val > best[0]:
                best = (val, full, float(mx))
    return None if best is None else (best[1], best[2])


def _global_partial_search(g, tpl_w, ref=None):
    """没有历史框时，用未遮挡的名字牌片段在整幅画面重新锁定。

    角色站在梯子/前景后面时整块名牌分数可能低于 0.80，但剩余字仍可稳定
    匹配。只靠局部兜底解决不了“服务刚启动时刚好被遮挡、还没有旧框”的情况，
    因此在全画面按左/中/右三段搜索，并重罚底部/侧边 HUD 里的同名文字。
    """
    th, tw = tpl_w.shape[:2]
    H, W = g.shape[:2]
    fw = _white_map(g)
    seg_w = max(12, int(round(tw * 0.6)))
    starts = (0, max(0, (tw - seg_w) // 2), tw - seg_w)
    diag = (W * W + H * H) ** 0.5
    if ref is None:
        ref_xy = (W / 2.0, H * 0.55)
    else:
        ref_xy = _bbox_center(ref)
    best = None
    for sx in starts:
        seg = tpl_w[:, sx:sx + seg_w]
        if seg.shape[0] >= fw.shape[0] or seg.shape[1] >= fw.shape[1]:
            continue
        res = cv2.matchTemplate(fw, seg, cv2.TM_CCOEFF_NORMED)
        for score, px, py in _best_peaks(res, 5):
            if score < CHAR_PARTIAL_MIN_SCORE:
                continue
            fx, fy = px - sx, py
            if fx < 0 or fy < 0 or fx + tw > W or fy + th > H:
                continue
            full = [fx, fy, fx + tw, fy + th]
            # 部分模板比整块更容易在 HUD/小地图里刷到高相似度；扣分仍可能
            # 被 0.9+ 的假峰压过真实遮挡名牌，这一级直接排除 HUD 候选。
            hud = _hud_penalty(full, W, H)
            if hud > 0:
                continue
            cx, cy = _bbox_center(full)
            d = ((cx - ref_xy[0]) ** 2 + (cy - ref_xy[1]) ** 2) ** 0.5
            val = float(score) - CHAR_DIST_PENALTY * (d / diag)
            if best is None or val > best[0]:
                best = (val, float(score), full)
    if best is None or best[1] < CHAR_PARTIAL_GLOBAL_MIN:
        return None
    return best[2], best[1]


def _track_ok(hit, lb, thresh):
    """跟踪这一级采不采信这次命中（lb = 上一帧的框，块内坐标）。"""
    b, sc = hit
    if sc >= thresh:
        return True
    dx = (b[0] + b[2]) / 2.0 - (lb[0] + lb[2]) / 2.0
    dy = (b[1] + b[3]) / 2.0 - (lb[1] + lb[3]) / 2.0
    return (sc >= thresh - CHAR_TRACK_DROP
            and dx * dx + dy * dy <= CHAR_TRACK_PX * CHAR_TRACK_PX)


def _hud_penalty(box, W, H):
    """Penalize top and bottom HUD areas that repeat the player name."""
    cx = (box[0] + box[2]) / 2.0 / W
    cy = (box[1] + box[3]) / 2.0 / H
    if (cy > CHAR_HUD_BOTTOM or cy < CHAR_HUD_TOP
            or (cx < CHAR_HUD_SIDE and cy < CHAR_HUD_LEFT_BOTTOM)):
        return CHAR_HUD_PENALTY
    return 0.0


def set_nav_hint(x, y, ttl=1.0):
    """记录寻路粗定位给出的屏幕脚底提示，供遮挡时局部重捕获。

    小地图黄点只有约一格（十几像素）精度，但足够把名字牌搜索限制在
    很小的窗口内；精确坐标再由露出的任意名字片段恢复。
    """
    with char_lock:
        char_state["nav_hint"] = (
            float(x), float(y), time.time() + max(0.1, float(ttl)))


def find_char(frame):
    """Find the nameplate over the whole frame.

    The first two passes remain local for cheap tracking. Once the character
    is lost, the search falls back to the complete frame with HUD penalties.
    """
    with char_lock:
        tpl_w = char_state["tpl_w"]
        current_box = char_state["box"]
        # 清框只是告诉控制层“当前帧没有可靠锚点”，不应丢掉最后可信位置。
        # 名牌被梯子/平台遮住时还要靠它在附近继续局部重捕获。
        last = current_box or char_state.get("last_box")
        hint = char_state.get("nav_hint")
        misses = char_state["misses"]
        thresh = char_state["thresh"]
    if tpl_w is None:
        return None, 0.0
    th, tw = tpl_w.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    H, W = g.shape[:2]
    if th >= H or tw >= W:
        return None, 0.0

    hint_box = None
    if hint is not None and time.time() <= float(hint[2]):
        hx, hy = float(hint[0]), float(hint[1])
        hint_box = [hx - tw / 2.0, hy - th / 2.0,
                    hx + tw / 2.0, hy + th / 2.0]
        if (last is not None
                and _bbox_dist(last, hint_box) > CHAR_HINT_TRUST_PX):
            # 旧框离小地图提示太远：它已经锁在别的相似白字上，不能再用
            # 局部兜底把它永久续命；先从小地图给出的真实位置附近找回。
            last = None

    # 已经锁在底部角色栏时，局部搜索只会在错误位置附近越跟越死，直接回全图重找。
    if (last is not None and misses <= CHAR_REACQ_MISS
            and _hud_penalty(last, W, H) == 0):
        for radius in (CHAR_LOCAL_RADIUS, CHAR_WIDE_RADIUS):
            hit = _local_search(g, tpl_w, last, radius)
            if hit is not None and _track_ok(hit, last, thresh):
                return hit[0], hit[1]
            if hit is not None and radius == CHAR_WIDE_RADIUS:
                break
        partial = _local_search_partial(g, tpl_w, last, CHAR_LOCAL_RADIUS)
        if partial is not None:
            return partial[0], partial[1]

    if hint_box is not None:
        hit = _local_search(g, tpl_w, hint_box, CHAR_HINT_RADIUS)
        if hit is not None and hit[1] >= max(0.70, thresh - CHAR_TRACK_DROP):
            return hit
        partial = _local_search_partial(
            g, tpl_w, hint_box, CHAR_HINT_RADIUS)
        if partial is not None:
            return partial[0], partial[1]

    fw = _white_map(g)
    res = cv2.matchTemplate(fw, tpl_w, cv2.TM_CCOEFF_NORMED)
    cands = _best_peaks(res, 5)
    if not cands:
        return None, 0.0

    focus = hint_box if hint_box is not None else last
    if focus is not None:
        ref = ((focus[0] + focus[2]) / 2.0, (focus[1] + focus[3]) / 2.0)
    else:
        ref = (W / 2.0, H * 0.55)
    diag = (W * W + H * H) ** 0.5
    best = None
    for sc, x, y in cands:
        box = [x, y, x + tw, y + th]
        # HUD 中的同名文字（人物栏/任务栏/小地图）不是场景角色。整块与部分
        # 重捕获统一直接排除，避免松门限时把分数 0.9+ 的 UI 文字锁成人物。
        if _hud_penalty(box, W, H) > 0:
            continue
        d = (((x + tw / 2.0) - ref[0]) ** 2
             + ((y + th / 2.0) - ref[1]) ** 2) ** 0.5
        val = sc - CHAR_DIST_PENALTY * (d / diag)
        if best is None or val > best[0]:
            best = (val, sc, x, y)
    if best is None:
        return None, 0.0
    val, sc, x, y = best
    # 全图重新捕获与局部跟踪采用同一松门限，否则名牌被平台/梯子遮住一角后
    # 分数落在两者之间：跟踪能用、丢框后却永远重新捕获不到。HUD 同名文字已有
    # 固定惩罚，再保留 0.70 的全局底线。
    accept = max(0.70, thresh - CHAR_TRACK_DROP)
    if val >= accept:
        return [x, y, x + tw, y + th], float(sc)
    partial = _global_partial_search(g, tpl_w, focus)
    if partial is not None:
        return partial
    return None, float(sc)


def _bbox_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _bbox_dist(a, b):
    ax, ay = _bbox_center(a)
    bx, by = _bbox_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _bbox_int(b):
    """框一律存整数像素。

    EMA 平滑出来的是浮点，float 的框写回 char_state 之后，下一帧 _local_search 会拿它
    做 g[y1:y2] 切片 —— TypeError: slice indices must be integers。异常被 char_loop
    的 try 吞掉，表现为「人物标记突然不动了、error 一直刷」。
    """
    return [int(round(float(v))) for v in b]


def _bbox_blend(cur, new, k):
    return _bbox_int([cur[i] + (new[i] - cur[i]) * k for i in range(4)])


def chase_char_box(cur, new, pending):
    """给人物框加防抖 / 防跳变。返回 (这一帧显示的框, 新 pending, 事件)。

    cur     上一帧显示的框（None = 还没锁定）
    new     这一帧匹配到的框
    pending 正在等确认的跳变候选 (box, hits)，没有就是 None

    事件只用于日志和面板提示：
      first  首次锁定（拿到模板后第一次命中）
      track  正常跟随（含小位移平滑）
      hold   疑似跳到别处，这一帧不认，继续按住旧框
      switch 跳变候选连续确认够了，承认是真瞬移/被击退

    三道闸：
      1) 死区：位移 < CHAR_DEADZONE_PX 当作没动。匹配峰本来就在原地 ±1px 抖，
         不设死区的话框会一直微颤。
      2) 小位移 EMA：位移 < CHAR_SMOOTH_PX 时按 CHAR_SMOOTH_ALPHA 融合。慢速走动
         时框走得比匹配结果稳，快速移动时（> 12px/帧）直接跟手，不拖后腿。
      3) 跳变确认：位移 > CHAR_JUMP_PX 一律先按住旧框，同一处再连续出现
         CHAR_JUMP_CONFIRM 帧才切过去。这一步就是「别被别处的同名白字引走」——
         一次误匹配只会让框停在原地，不会甩出去再甩回来。
    """
    if cur is None:
        return _bbox_int(new), None, "first"
    d = _bbox_dist(cur, new)
    if d <= CHAR_DEADZONE_PX:
        return _bbox_int(cur), None, "track"
    if d <= CHAR_JUMP_PX:
        k = CHAR_SMOOTH_ALPHA if d <= CHAR_SMOOTH_PX else 1.0
        return _bbox_blend(cur, new, k), None, "track"
    hits = 1
    if pending is not None and _bbox_dist(pending[0], new) <= CHAR_JUMP_PX:
        hits = pending[1] + 1          # 连续落在同一处：可能是真瞬移
    if hits >= CHAR_JUMP_CONFIRM:
        return _bbox_int(new), None, "switch"
    return _bbox_int(cur), (_bbox_int(new), hits), "hold"


def _char_score(frame_gray, tpl_mask):
    """Score one candidate template scale over the complete frame."""
    fw = _white_map(frame_gray)
    if fw.shape[0] <= tpl_mask.shape[0] or fw.shape[1] <= tpl_mask.shape[1]:
        return 0.0
    res = cv2.matchTemplate(fw, tpl_mask, cv2.TM_CCOEFF_NORMED)
    for score, x, y in _best_peaks(res, 8):
        box = [x, y, x + tpl_mask.shape[1], y + tpl_mask.shape[0]]
        if _hud_penalty(box, fw.shape[1], fw.shape[0]) > 0:
            continue
        return float(score)
    return 0.0


def _apply_char_scale(tpl, scale, frame_gray):
    """把模板重采样到 scale 并记账（尺度 + 标定宽度 + 画面尺寸），落盘。"""
    _set_char_tpl(tpl, scale)
    with char_lock:
        char_state["scale"] = scale
        char_state["calib_w"] = int(frame_gray.shape[1])
        char_state["frame_size"] = (frame_gray.shape[1], frame_gray.shape[0])
        char_state["misses"] = 0
        char_state["sweep_fails"] = 0
    _save_char_conf()


def _auto_recalibrate(frame):
    """跟丢后纠正匹配尺度 —— 名字牌是 2D UI，像素尺寸只跟窗口大小走。

    以前只认「窗口尺寸变了」这一个证据，而且 frame_size 只存在内存里：重启后
    第一次进来只纪录尺寸就 return，从此永远认为「窗口没变过」，尺度卡死在旧值上
    （用户实测：模板是 1366 窗口下截的，游戏拉到 2049 后名字牌大了 1.5 倍，
    匹配分只有 0.6，框永远不出现，怎么等都不会自己好）。

    现在两条路，按可靠性排序：
      ① 有 calib_w（标定时的窗口宽度）→ 尺度正比于窗口宽度，直接算出来，
         在当前帧上验证：分数到门限才采纳。比例是确定的，没有假峰风险。
      ② 没有 calib_w（老配置/第一次）→ 全尺度扫描兜底，门槛 0.88，
         宁可不动也别把好模板改成坏的（老注释里那次的教训）。
    窗口宽度没变、也没有待验证的比例 → 什么都不做，别每 4 秒扫一遍。

    只由 char_loop 在跟丢 4 秒后自动调用。面板上那个「重标尺度」按钮已经删了：
    换窗口/换分辨率时第 ① 条本来就会自动跟上，手动点它并不比等这 4 秒多做
    任何事情（用户实测「点了也没用」，判断是对的）。
    """
    with char_lock:
        tpl = char_state["tpl"]
        old_scale = char_state["scale"]
        calib_w = char_state["calib_w"]
        prev_size = char_state["frame_size"]
        thresh = char_state["thresh"]
    if tpl is None:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]

    # ① 窗口宽度变了 → 按比例换算尺度，验证过关就采纳
    if calib_w and abs(W - calib_w) >= 4:
        pred = min(3.0, max(0.25, old_scale * float(W) / float(calib_w)))
        if abs(pred - old_scale) > 0.02:
            tpl_w = _tpl_mask_at(tpl, pred)
            if (tpl_w.shape[1] >= CHAR_MIN_W and tpl_w.shape[0] >= CHAR_MIN_H
                    and _char_score(gray, tpl_w) >= thresh):
                _apply_char_scale(tpl, round(pred, 3), gray)
                return True

    # ② 兜底：全尺度扫描。窗口尺寸没变过就没必要扫（缩放不会自己变）。
    #    扫不出结果最多试 3 次（人物可能正好被特效/对话框遮住），之后等窗口
    #    尺寸再变才重扫——不然每 4 秒一轮全尺度扫描太费 CPU。
    if prev_size == (W, H):
        return False
    with char_lock:
        if char_state["sweep_fails"] >= 3:
            return False
    score, scale = _char_scale_sweep(tpl, gray)
    accept = max(CHAR_SCALE_ACCEPT, thresh + 0.02)
    if score < accept or abs(scale - old_scale) <= 0.02:
        with char_lock:
            char_state["sweep_fails"] += 1
            if char_state["sweep_fails"] >= 3:
                char_state["frame_size"] = (W, H)    # 放弃，等窗口尺寸下次变化
        return False
    _apply_char_scale(tpl, scale, gray)
    with char_lock:
        char_state["sweep_fails"] = 0
    return True


def char_loop():
    """独立线程：按 CHAR_FPS 找人，结果写进 char_state 供画面叠加用。"""
    while not char_thread.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        profile_generation = _profile_generation
        with char_lock:
            enabled, has_tpl = char_state["enabled"], char_state["tpl"] is not None
        if not enabled or not has_tpl or not screen.grabber.window_found:
            time.sleep(0.25)
            continue
        if time.time() - screen.grabber.stamp() > 1.0:
            # 抓屏断了：别拿几秒前的旧帧算分数、更别拿它给 ME 框续命
            # （续命会在冻结的画面上钉一个「幽灵 ME」，看着就像识别不到）
            time.sleep(0.25)
            continue
        try:
            frame = screen.grabber.snapshot()
            box, score = find_char(frame)
        except Exception as e:  # noqa: BLE001
            if profile_generation != _profile_generation:
                continue
            # 整轮包起来：以前 snapshot 在 try 外面，取帧一抛异常线程就静悄悄死了
            with char_lock:
                char_state["error"] = f"{type(e).__name__}: {e}"
                char_state["errors"] += 1
                # 连着几轮都抛，说明手里这个框是坏的（跑到搜索块外面、坐标越界…）：
                # 不丢掉它就会每轮拿同一个坏框再抛一次 —— 永久卡死，看着就是
                # 「识别不到了」但错误提示一直在。清掉重找才有出路。
                if char_state["errors"] >= 3:
                    char_state["box"] = None
                    char_state["pending"] = None
                    char_state["guard"] = 0
                    char_state["misses"] = CHAR_REACQ_MISS + 1
            time.sleep(0.3)
            continue
        if profile_generation != _profile_generation:
            continue
        now = time.time()
        face_box = None            # 这次被采信的框：拿去观测朝向（锁外调用，锁不可重入）
        with char_lock:
            if profile_generation != _profile_generation:
                continue
            char_state["error"] = ""
            char_state["errors"] = 0
            char_state["score"] = round(score, 3)
            # 跟踪允许比重新捕获松 CHAR_TRACK_DROP（名字牌被压住一角时分数会掉一点，
            # 但位置没动）：判分口径在 find_char 里，这里别再拿原门限二次卡一遍，
            # 否则那个「松一点」等于没生效。
            if box is not None and score >= char_state["thresh"] - CHAR_TRACK_DROP:
                if char_state.get("force_switch"):
                    shown, pend, ev = _bbox_int(box), None, "switch"
                    char_state["force_switch"] = False
                else:
                    shown, pend, ev = chase_char_box(
                        char_state["box"], box, char_state["pending"])
                char_state["box"] = shown
                char_state["pending"] = pend
                char_state["guard"] = pend[1] if pend else 0
                char_state["misses"] = 0
                # hold 不续命：一直按着旧框说明这次匹配没被采信，CHAR_LOST_AFTER
                # 到点就把标记收掉，别在旧位置留一个「幽灵 ME」。
                if ev != "hold":
                    char_state["ts"] = now
                    char_state["last_box"] = shown
                    face_box = shown
                # 老配置没有 calib_w（不知道模板是按多宽的画面标定的）：既然这个
                # 尺度在当前画面上真认到了人，就把当前画面宽度记成标定宽度。
                # 以后窗口尺寸一变（换 DPI / RDP 重连）就能按比例自愈，不用重标。
                if char_state["calib_w"] is None:
                    char_state["calib_w"] = int(frame.shape[1])
                    _save_char_conf()
            else:
                char_state["pending"] = None
                char_state["guard"] = 0
                char_state["misses"] += 1
                # 这一下没认到 ≠ 丢了：大概率名字牌被挡住（怪贴脸/掉落物盖住），
                # 按住最后认到的位置 CHAR_LOST_AFTER 秒等它自己恢复——期间画面
                # 标记和 bot 用的框都停在旧位置不动，别一丢就清框触发「往回走」
                # 的误动作。清框按时间不按 miss 帧数判：帧率会抖，时间窗才稳。
                # misses 只留给 find_char 决定局部跟还是全图重找，不再管清框。
                if char_state["ts"] > 0 and now - char_state["ts"] > CHAR_LOST_AFTER:
                    char_state["box"] = None
                    char_state["ts"] = 0.0
                    char_state["face"] = 0                    # 没定位就没有朝向可言
                    char_state["face_anchor"] = None
        if face_box is not None:
            observe_face(face_box)
        # 丢了 4 秒还没回来：可能是窗口大小/分辨率变了，重标一次尺度
        with char_lock:
            lost_long = char_state["misses"] > CHAR_FPS * 4
        if lost_long:
            try:
                _auto_recalibrate(frame)
            except Exception:  # noqa: BLE001
                pass
            with char_lock:
                char_state["misses"] = 0
        time.sleep(1.0 / CHAR_FPS)


def ensure_char_thread():
    """确保找人的线程活着。线程挂了（异常/被回收）就重新拉一个。

    之前这里用一次性布尔标记，线程一死就再也不会有新的——模板明明在、开关也开着，
    人物标记却永远不出现，看着就像「功能被我点坏了」。
    """
    char_thread.start(char_loop)


_load_char_conf()
load_char_tpl()


def start():
    """已有人物模板就把找人线程拉起来；没有模板时等上传后再起。"""
    if char_state["tpl"] is not None:
        ensure_char_thread()
