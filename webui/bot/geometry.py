# -*- coding: utf-8 -*-
"""挂机几何：人物身体框、技能判定框、走位边界、小地图墙。

全是纯函数，决策（bot/brain.py）和画面叠加（vision/render.py）共用同一份。
"""
from __future__ import annotations




# ---------------- 决策 ----------------
def _cx(box):
    return (float(box[0]) + float(box[2])) / 2


def _cy(box):
    return (float(box[1]) + float(box[3])) / 2


def char_body_box(box):
    """名字牌框 -> 人物身体框 [x1,y1,x2,y2]（浮点）。

    这个游戏把名字牌挂在角色**脚下**，身体在牌子上方（实测 16px 高的牌子
    对应约 60px 高的人物，脚底离牌顶 8px），身宽约为身高的 0.9（人形比高瘦，
    bw 是半宽）。换分辨率/缩放时牌子等比变高变矮，所以全部按牌高归一。
    攻击区域、识别框、攻击范围带用的都是这一个函数——改这里就全跟着变了
    （画面叠加 vision/render.py 也引用这一份，别在两边各写一份）。
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    ph = max(8.0, y2 - y1)
    k = ph / 16.0
    body_h = 60.0 * k
    gap = 8.0 * k
    bw = max(10.0, body_h * 0.45)
    cx = (x1 + x2) / 2.0
    return [cx - bw, y1 - gap - body_h, cx + bw, y1 - gap]


def _intersects(a, b):
    """两个 [x1,y1,x2,y2] 框是否有交集（ touching 不算，得真叠上）。"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def skill_rects(skill, char_box, face=0, k=1.0):
    """一个技能的两个判定框（全画面坐标 [x1,y1,x2,y2]）。

    ground/jrect 存的是相对人物身体中心的偏移 [左, 右, 上, 下]，
    是「人物朝右时、画面宽度 = cfg["base_w"] 时」量出来的形态。k = 当前画面
    宽度 / base_w：换分辨率、换系统缩放（游戏是 DPI-unaware，窗口会被 Windows
    位图拉伸）后等比放大/缩小，技能在世界里够得着的距离不变，画面上的框和实际
    判定也始终是同一个东西。

    方向只有两种，这里再按方向收一遍形态（存的时候 clamp 已经收过，这里是
    兜底——配置可能来自旧版本或被手改）：
      center 以人物为中心：左 = 右 = 宽/2，人物两侧都打。
      front  正前方：左 = 0，从人物身体中心往前伸 宽，身后那块打不到。

    **框永远跟着朝向翻**（朝右存 [左,右]，朝左整体镜像成 [右,左]）。center
    对称，翻不翻看着一样；front 翻过去就是「人物面朝哪边打哪边」——挂机关着、
    手动按方向键走路时也一样（server.observe_face 一直在观测位移）。
    face=0（朝向还没读到）就按朝右画，别偷偷对称展开：以前 front 在 face=0 时
    按 max(左,右) 两边展开当「感知范围」，结果面板填 左15 右191、画面上却是
    ±191 的大框，看着就像填反了。

    跳放没开就没有第二个框。server 的 draw_skill_ranges 画的就是它。
    """
    b = char_body_box(char_box)
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    front = (skill.get("dir") or "center") == "front"

    def mk(l, r, u, d):
        l, r = (0.0, max(l, r)) if front else (max(l, r),) * 2
        if face < 0:
            l, r = r, l               # 朝左：整体镜像（对称的框等于没变）
        return [cx - l, cy - u, cx + r, cy + d]

    l, r, u, d = (float(v) * k for v in skill["ground"])
    ground = mk(l, r, u, d)
    jump = None
    if skill.get("jump"):
        jl, jr, ju, jd = (float(v) * k for v in skill["jrect"])
        jump = mk(jl, jr, ju, jd)
    return ground, jump


def skill_scale(cfg, size):
    """当前画面相对技能基准宽度的比例（base_w 未知就 1:1）。

    钳在 0.3~3.0：再离谱的值只可能是尺寸读错（窗口最小化时 client_size 是 0），
    与其把范围放大成整屏，不如按 1:1 打。
    """
    bw = float((cfg or {}).get("base_w") or 0)
    if bw <= 0 or not size or not size[0]:
        return 1.0
    return min(3.0, max(0.3, float(size[0]) / bw))


MM_DOT_STALE = 1.2         # 黄点这么多秒没读到就当墙失效（闪烁/被挡时别把人钉死在原地）
CHAR_BODY_WIDTH_REF = 54.0 # 1366 宽基准下的人物身体宽度（像素）
MM_MIN_CENTER_SPAN = 1e-4  # 范围比人物还窄时保留极小的中心活动区间
def _mm_inside(zone, dot):
    """人物黄点是否仍在 mm_zone 左右范围内（只看小地图归一化的 X）。"""
    if not zone or len(zone) < 4 or not dot or len(dot) < 2:
        return False
    u = float(dot[0])
    return zone[0] <= u <= zone[2]


def _mm_body_margin_u(char_box, cfg, view, size, hud):
    """人物身体半宽换算成小地图 HUD 归一化单位。

    范围线约束的是整个人物，黄点则是人物中心。中心左右各需要让出半个
    身位，合计让出一个完整身位宽度。人物名牌不可用时按当前画面缩放比例
    取基准身宽，保证丢失定位的短暂阶段仍保留身体余量。
    """
    if not view or len(view) < 4 or not hud or len(hud) < 4:
        return 0.0
    try:
        view_span = float(view[2]) - float(view[0])
        hud_w = float(hud[2]) - float(hud[0])
    except (TypeError, ValueError):
        return 0.0
    if view_span <= 0 or hud_w <= 0:
        return 0.0
    body_w = 0.0
    try:
        if char_box is not None and len(char_box) == 4:
            body = char_body_box(char_box)
            body_w = max(0.0, float(body[2]) - float(body[0]))
    except (TypeError, ValueError):
        body_w = 0.0
    if body_w <= 0 and size and size[0]:
        body_w = CHAR_BODY_WIDTH_REF * skill_scale(cfg, size)
    if body_w <= 0:
        return 0.0
    # 屏幕像素 -> 小地图 HUD 像素的横向比例是 view_span，
    # 再除以 HUD 宽度得到归一化 u。半宽即单侧需要让出的距离。
    half_u = 0.5 * body_w * view_span / hud_w
    return max(0.0, min(0.5, half_u))


def _mm_center_zone(zone, margin=0.0):
    """把范围线换算成黄点中心可到达的安全区间。"""
    if not zone or len(zone) < 4:
        return zone
    try:
        lo, hi = float(zone[0]), float(zone[2])
        margin = max(0.0, float(margin))
    except (TypeError, ValueError):
        return zone
    if hi < lo:
        lo, hi = hi, lo
    if hi <= lo:
        return []
    if margin <= 0.0:
        return [lo, 0.0, hi, 1.0]
    if hi - lo <= margin * 2.0:
        mid = (lo + hi) / 2.0
        half = MM_MIN_CENTER_SPAN / 2.0
        return [mid - half, 0.0, mid + half, 1.0]
    return [lo + margin, 0.0, hi - margin, 1.0]


def _mm_center_zone_asym(zone, left_margin=0.0, right_margin=0.0):
    """按左右各自的内缩量换算黄点中心安全区间（制动余量只加在行进侧）。"""
    if not zone or len(zone) < 4:
        return zone
    try:
        lo, hi = sorted((float(zone[0]), float(zone[2])))
        left_margin = max(0.0, float(left_margin))
        right_margin = max(0.0, float(right_margin))
    except (TypeError, ValueError):
        return zone
    if hi - lo <= left_margin + right_margin + MM_MIN_CENTER_SPAN:
        mid = (lo + hi) / 2.0
        half = MM_MIN_CENTER_SPAN / 2.0
        return [mid - half, 0.0, mid + half, 1.0]
    return [lo + left_margin, 0.0, hi - right_margin, 1.0]


def _mm_return_dir(zone, dot):
    """黄点到达左右安全边界时，返回应走的 X 方向。"""
    if not zone or len(zone) < 4 or not dot or len(dot) < 2:
        return None
    u = float(dot[0])
    if u <= zone[0]:
        return 1
    if u >= zone[2]:
        return -1
    return None


def _mm_block(zone, dot):
    """小地图边界：黄点到达允许范围的边线，就封死继续向外的方向。

    返回 -1（不能再往左）/ 1（不能再往右）/ None（不拦：没圈范围、没黄点、
    或人在范围中间）。zone 是 [u1,v1,u2,v2]，只用 u1/u2 做左右边界，dot 是
    server 喂的黄点 [u, v]——黄点超过 MM_DOT_STALE 秒没读到时 server 直接
    喂 None，这里自然不拦（失效开放，别让人物在原地被钉死）。

    传入的是扣掉人物身位后的中心安全区间，到达边线即停止朝外。
    """
    if not zone or len(zone) < 4 or not dot or len(dot) < 2:
        return None
    u = float(dot[0])
    if u <= zone[0]:
        return -1
    if u >= zone[2]:
        return 1
    return None


AREA_MOB_MARGIN = 0.0     # 只用于追怪范围；技能命中范围外的怪不受它限制


def _mini_u_from_screen(view, screen_x, frame_w, hud=None):
    """把画面里的 X 映射到小地图 HUD 的归一化 u。

    view 是寻路模块算出的当前游戏视野，坐标是整帧归一化 [x0,y0,x1,y1]；
    hud 是小地图内容区在原帧里的像素框 [x0,y0,x1,y1]。先把屏幕 X 投到
    view，再换算到 hud 内，才和 mm_zone / mm.dot 的坐标系一致。

    hud 缺失时退回整帧归一化，仅保留给需要单独换算的旧调用；
    范围模式由 _area_mobs 统一拒绝缺少 HUD 的目标，避免用错坐标系。
    """
    if (not view or len(view) < 4 or not frame_w
            or screen_x is None):
        return None
    try:
        x0 = float(view[0])
        x1 = float(view[2])
        sx = float(screen_x)
        fw = float(frame_w)
    except (TypeError, ValueError):
        return None
    span = x1 - x0
    if span <= 0 or fw <= 0:
        return None
    u = x0 + (sx / fw) * span
    if not hud or len(hud) < 4:
        return u
    try:
        hx0 = float(hud[0])
        hx1 = float(hud[2])
    except (TypeError, ValueError):
        return None
    hud_w = hx1 - hx0
    if hud_w <= 0:
        return None
    return (u * fw - hx0) / hud_w


def _area_mobs(monsters, zone, view, size, margin=AREA_MOB_MARGIN, hud=None):
    """只保留可作为追怪目标的小地图横坐标落在范围线内的怪。

    范围线外的怪不追，但只要当前技能框罩得住仍可攻击；缺少视野、
    HUD、画面尺寸或坐标映射失败时不能确认追怪目标是否在范围内，
    所以这里不返回它，避免把人物带出界。
    """
    if (not zone or len(zone) < 4 or not view or not size or not size[0]
            or not hud):
        return []
    kept = []
    for m in monsters or []:
        box = m.get("box") if isinstance(m, dict) else None
        if not box or len(box) != 4:
            continue
        u = _mini_u_from_screen(view, _cx(box), size[0], hud=hud)
        if (u is not None and
                float(zone[0]) - margin <= u <= float(zone[2]) + margin):
            kept.append(m)
    return kept


def _nearest_box(monsters, cx):
    """列表里水平离 cx 最近的一只怪的框（monsters 元素带 box）。"""
    best, best_d = None, None
    for m in monsters:
        d = abs(_cx(m["box"]) - cx)
        if best_d is None or d < best_d:
            best, best_d = m["box"], d
    return best


def _area_side_scores(char_box, monsters, band, dy_tol, approach_px=0.0):
    """按左右两侧统计「可达怪」密度，并找出最近的可贴近目标。

    只统计纵向落在技能候选带（band 下扩 dy_tol）里的怪，跟 _band_target
    的可达口径一致，避免隔着两层平台的怪把人物引向错误方向。距离越近权重
    越高；approach_px 是技能带水平外侧「短距离贴近」的阈值（像素）。

    返回 (left_score, right_score, left_target, right_target)。
    """
    if not char_box or not band or not monsters:
        return 0.0, 0.0, None, None
    cx = _cx(char_box)
    top = float(band[1])
    bot = float(band[3]) + float(dy_tol)
    scale_d = max(120.0, float(band[2]) - float(band[0]))
    scores = {-1: 0.0, 1: 0.0}
    nearest = {-1: (None, None), 1: (None, None)}
    for m in monsters:
        box = m.get("box") if isinstance(m, dict) else None
        if not box or len(box) != 4:
            continue
        if not (box[1] < bot and box[3] > top):
            continue
        dx = _cx(box) - cx
        side = 1 if dx >= 0 else -1
        dist = abs(dx)
        scores[side] += 1.0 / (1.0 + dist / scale_d)
        gap = max(0.0, float(band[0]) - float(box[2]), float(box[0]) - float(band[2]))
        if gap <= float(approach_px):
            prev_d = nearest[side][0]
            if prev_d is None or gap < prev_d:
                nearest[side] = (gap, m)
    return scores[-1], scores[1], nearest[-1][1], nearest[1][1]


def _band_target(char_box, monsters, band, dy_tol):
    """技能范围罩不到时的走路目标：候选带（所有技能判定框的并集，往下再扩
    dy_tol 容下一层平台）里最近的一只。带外的怪不追——隔着两层平台追过去
    只会对着空气挥刀。"""
    if band is None or not monsters:
        return None
    cx = _cx(char_box)
    top = band[1]
    bot = band[3] + float(dy_tol)
    best, best_d = None, None
    for m in monsters:
        box = m.get("box")
        if not box or len(box) != 4:
            continue
        if not (box[1] < bot and box[3] > top):
            continue
        d = abs(_cx(box) - cx)
        if best_d is None or d < best_d:
            best, best_d = m, d
    return best


def _reachable_x(char_box, tb, band):
    """Whether moving to the target's x makes the skill band overlap it."""
    if band is None or not tb:
        return False
    cx = _cx(char_box)
    dx = _cx(tb) - cx
    return band[0] + dx < tb[2] and tb[0] < band[2] + dx
