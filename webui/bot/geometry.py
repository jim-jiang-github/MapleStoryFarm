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
    （server.py 通过 botmod.char_body_box 引用，别在两边各写一份）。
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


MM_EDGE = 0.02             # 小地图墙的内缩余量（归一化 0~1）：黄点贴到范围边 2% 就算到墙
MM_DOT_STALE = 1.2         # 黄点这么多秒没读到就当墙失效（闪烁/被挡时别把人钉死在原地）
WALK_EDGE_MARGIN = 0.03   # 走位时人物身体中心离识别区左右边界至少留这么多（占画面宽）
WALK_CHASE_MARGIN = 0.15  # 识别区外有怪时允许再往外追这么多（占画面宽）
WALK_HUD_SIDE = 0.11      # 追怪也不越过 x < 11%W / x > 89%W：HUD 条里印着同名文字，认不准


def _mm_block(zone, dot):
    """小地图墙：黄点已贴到允许范围的哪条边，就封死往那个方向走。

    返回 -1（不能再往左）/ 1（不能再往右）/ None（不拦：没圈范围、没黄点、
    或人在范围中间）。zone 是 [u1,v1,u2,v2]（在 mm_box 里归一化），dot 是
    server 喂的黄点 [u, v]——黄点超过 MM_DOT_STALE 秒没读到时 server 直接
    喂 None，这里自然不拦（失效开放，别让人物在原地被钉死）。
    """
    if not zone or len(zone) < 4 or not dot or len(dot) < 2:
        return None
    u = float(dot[0])
    if u <= zone[0] + MM_EDGE:
        return -1
    if u >= zone[2] - MM_EDGE:
        return 1
    return None


def walk_x_limits(size, roi, chase=0.0):
    """挂机走位允许的人物身体中心 x 范围 (lo, hi)；没配识别区就返回 None（不限）。

    「人物识别区」（面板上那个框）不只是找人的搜索窗，它同时是挂机的**活动
    边界**：身体中心一走出一左右边界，名字牌就有一半落在框外，模板匹配分数
    立刻掉下来——这就是用户说的「太靠左太靠右就脱离识别区」。所以走位以它
    当墙，左右各留一点余量（名字牌本身有半个牌宽，贴边也会被切掉半边）。

    chase > 0 时（识别区外面有怪要够）：墙往外放 chase 个画面宽。放出去的
    那一小段靠 find_char 的「搜索块并上上一帧的框」照样跟得住人；追太远
    名字牌会撞进左右 HUD 条（小地图/任务栏里印着同一个名字，分数一样高，
    会把框引走），所以再怎么放也不越过 WALK_HUD_SIDE。
    """
    if not size or not roi:
        return None
    try:
        w = float(size[0])
        x1, x2 = float(roi[0]), float(roi[2])
    except (TypeError, ValueError, IndexError):
        return None
    if w <= 0 or x2 <= x1:
        return None
    m = max(24.0, w * WALK_EDGE_MARGIN)
    lo, hi = x1 * w + m, x2 * w - m
    if chase and chase > 0:
        d = w * float(chase)
        hl, hr = w * WALK_HUD_SIDE, w * (1.0 - WALK_HUD_SIDE)
        lo = max(lo - d, min(hl, lo))
        hi = min(hi + d, max(hr, hi))
    if hi - lo < 8.0:                 # 识别区窄到没有活动余地：围绕中心给一条缝
        mid = (x1 + x2) * w / 2.0
        lo, hi = mid - 8.0, mid + 8.0
    return lo, hi


def _nearest_box(monsters, cx):
    """列表里水平离 cx 最近的一只怪的框（monsters 元素带 box）。"""
    best, best_d = None, None
    for m in monsters:
        d = abs(_cx(m["box"]) - cx)
        if best_d is None or d < best_d:
            best, best_d = m["box"], d
    return best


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


def _reachable_x(char_box, tb, band, size, roi):
    """朝 tb 走过去（最多走到走位边界，含追击余量）之后，技能带横向还压得住它吗。

    走位是活的：人往前挪多少，技能带就跟着挪多少，所以「够不够得着」不能只按现在
    的位置判——怪在识别区外面一点点，走两步就够了；怪在屏幕那一头，走到底也够不
    着，追出去只是白丢一次定位（追到墙角傻站着，回来还得重新找人）。band 是当前
    朝向下的判定框并集，取它的横向跨度做判据。
    """
    if band is None or not tb:
        return False
    cx = _cx(char_box)
    dx = _cx(tb) - cx
    lim = walk_x_limits(size, roi, WALK_CHASE_MARGIN)
    if lim is not None:
        dx = max(lim[0] - cx, min(lim[1] - cx, dx))
    return band[0] + dx < tb[2] and tb[0] < band[2] + dx
