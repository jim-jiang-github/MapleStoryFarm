# -*- coding: utf-8 -*-
"""导航图：把 530 段 foothold + 15 条绳梯变成可 A* 搜索的有向图。

节点 = 每段地面按 step_len（默认 SAMPLE=40，A* 内部网格密度）采样出的落脚点 (x, y, foothold_id)。
它只决定图的疏密与可达性，不是「真机走一格多长」的标定项：执行层用连续巡航
+ 在线测速，走路步长与它解耦。
边   = 4 种动作，cost 含「动作代价」，A* 才会优先走平地而不是乱跳：
    walk  同一段/相邻(prev-next)段上的水平行走          双向
    jump  跳到更高(或齐平)的平台                        单向为主
    drop  从平台边缘走出去下落（按住方向键可斜落漂移，上限随高度 sqrt 增长）；
          或平台中间按住 下+跳 直接下穿软平台到正下方（step 带 through=True）
                                                                 单向
    climb 沿绳索/梯子上下，连通上下两层地面             双向

v2 相对 v1 的关键修复（这三条直接决定了「能不能爬到地图顶端」）：
  1) 绳梯吸附：v1 用 _snap(端点y, tol_y=34) 只吸附到采样节点，端点常落在
     两根采样点之间或离地面几十像素 → 15 条只连上 12 条，且连错层。
     v2 先把端点吸附到「覆盖绳梯 x 的地面段」(按段插值求 y)，再取段上 x 最近的
     采样节点，容差放宽到 ±55px → 15/15 全连上，上下层打通。
  2) 跳跃物理：v1 的 jump 边 both=True 且只判 |dy|<135 / |dx|<175，会连出
     大量「贴着天花板往上跳」的假边，A* 还会用它们走出不存在的路径。
     v2 用椭圆包络 jump_feasible()：越往上跳，能同时跨越的水平距离越短，
     跳不上去的距离一律不连边（用户明确要求「自己判断哪些跳得上去」）。
  3) drop 收敛：v1 对每个节点都往下连（27000+ 条边糊成一片）。v2 只从
     「平台端点节点」往下连，且限制水平偏移，边数降一个数量级。

从右下角玩家 (2264,1839) 到地图顶端 (2109,-536)：59 步 / 41 走 5 爬 12 跳，
所有跳跃都落在物理包络内 —— 见 test/unit_test/test_nav_autopilot.py。
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict

# ---- 运动学参数（世界像素；按怀旧服手感调，统一给规划器和执行器用） --------
SAMPLE = 40.0          # 地面采样间距
WALK_COST = 1.0        # 平地每像素代价

# 跳跃包络：一次跳跃能上升 JUMP_UP，在地面上能水平跨 JUMP_DX。
# 越高，水平可达越短（椭圆）：max_dx(dy) = JUMP_DX * sqrt(1-(up/JUMP_UP)^2)。
JUMP_UP = 120.0
JUMP_DX = 165.0
JUMP_COST = 55.0       # 起跳固定代价
JUMP_SLACK = 12.0      # 采样/落地容差
JUMP_FALL_GAIN = 0.45  # 往下跳时滞空更久，每像素下落追加的水平距离
DOUBLE_JUMP_DX = 190.0  # 二段跳平地水平距离；垂直上限仍沿用 jump_up
DOUBLE_JUMP_COST = 35.0  # 二段跳额外代价：普通单跳能到时不抢路

# 真机手感约束（离线默认 0 = 不启用，保证 test_nav_autopilot 零回归）：
#  1) 最小起跳高度：按一下跳键至少腾空 JUMP_MIN_UP，没法「轻点小跳」，
#     所以高度差 0~min_up 的相邻台阶跳不上去（会越过），只能隔着跳。
#  2) 落点内缩：A* 为省代价总爱挑平台端点当落点，角色容易没站稳就掉下去。
#     落点必须离所在 foothold 端点 >= LAND_INSET（短平台放宽到中点）。
JUMP_MIN_UP = 0.0
LAND_INSET = 0.0

DROP_DX = 90.0         # 主动下落允许的水平偏移
DROP_MAX = 620.0       # 最大下落高度
DROP_COST = 22.0
DROP_THRU_DX = 36.0    # 下穿软平台（按住下+点跳）允许的水平偏移：基本原地往下
DROP_REF_H = 120.0     # drop_dx 标定参考高度：drop_dx = 下落该高度时按住
                       # 方向键能漂移的水平距离（下落时长 ∝ sqrt(高度)）

CLIMB_TOLX = 32.0      # 绳梯 x 吸附到地面的容差
CLIMB_TOLY = 55.0      # 绳梯端点吸附到地面的 y 容差
ROPE_GRAB_GAP = 6.0     # 绳梯底端比站立面高出 ≤ 这个 → 直接按「上」就能抓；再高站着够不到，必须跳起抓
ROPE_GRAB_DX = 40.0    # 判定人在绳上的 x 容差：抓绳半径 + 脚底定位噪声
CLIMB_COST = 1.9       # 爬绳每像素（比走路慢）
ROPE_JUMP_COST = 5.0   # 近距侧跳抓绳的固定代价：让半程安全锚点优于绕到绳底
ROPE_LAUNCH_SAFETY = 1.00       # 抓绳起跳距离的安全系数（按上升交点时间反推）
ROPE_LAUNCH_GRAB_TOL = 8.0      # 抓绳碰撞窗口允许的额外横向误差
CELL = 200.0           # 空间网格，避免 O(n²) 找跳/落邻居
VERTICAL_JUMP_DX = 12.0  # |dx| ≤ 此值的 jump 是「垂直跳」（原地上跳不按方向键）
# 游戏里的跳只有两种姿态（真机 2026-11-21 用户结论）：垂直跳、≈45° 斜跳。
# 像 dx=-24/dy=-99 这种「又陡又偏」的斜跳（76°）物理上做不出来 —— 按住方向
# 键的水平速度是固定的，跳得越高必然飞得越远。斜率带 = rise/|dx| 允许区间，
# 约束开启时规划器不再连带外的 jump 边（执行/画面闸门同一份判据）。
JUMP_DIAG_LO = 0.50      # 斜率下限（≈27°）：再平就说不上一次「斜跳爬升」了
JUMP_DIAG_HI = 1.80      # 斜率上限（≈61°）：再陡就该用垂直跳而不是斜跳
JUMP_FLAT_RISE = 40.0    # rise ≤ 此值的向上跳算「矮台阶/跨缝小跳」（hop），
                         # 不按 45° 带约束 —— 跨缝平跳的反向就是浅上升，
                         # 按 45° 管会把正常的助跑跨缝边误杀
# 规划层「严格两档」（2026-11-21 用户二次明确）：路线里的跳只能画成
# 正垂直 或 正 45°，不要 30°、歪 12px 这种「斜一点点」的。执行闸门仍用
# 上面的宽判据容差（真机站位有偏差，严格判据会误判不停重规划）。
VERTICAL_STRICT_DX = 4.0  # 严格垂直：|dx| ≤ 4px（画面上就是一条正竖线）
JUMP_45_TOL = 6.0         # 严格 45°：||dx| - rise| ≤ 6px（落点平台宽度的容差）
SHAPE_LAND_INSET = 0.8    # 姿态跳落点内缩系数：窄平台差 1~2px 会卡断短路线
# 人物碰撞箱半宽：foothold 端点接竖直墙时，人物中心必须离墙至少这么多，
# 否则按方向键会顶在墙上，或起跳/落点贴墙被弹回（真机 2026-12-23）。
BODY_HALF_W = 22.0
# jump_up_dx 是按「全程按住方向键的平跳」标定的；小横漂（dx≤46）只需点一下
# 方向键，峰值更接近垂直跳。留 4px 容差，避免 60px 竖直台阶被 58px 斜跳
# 上限卡死，又不把真正的斜跳上限整体放宽。
DRIFT_UP_TOL = 10.0
# 起跳点贴边软代价（2026-11-22）：**只加代价，绝不硬禁**。离线实测「起跳点
# 必须离端点 ≥8px」会让整张地图不可达 —— 大量 13~23px 的窄台几何上只有端点
# 能起跳，硬禁会把爬升链全切断。改成给贴边跳加代价，A* 有内侧起跳点可选时
# 优先避开（实测 159→154 步），选不到仍保留这条边。
TAKEOFF_EDGE_COST = 45.0  # 端点起跳满额惩罚（≈多走 45px），越靠内惩罚越小
# 向下坡站立分界线（°）：真机实测能站住的斜坡 fid268 = 14.6°，
# 再陡一点朝下就站不住 → 取 15° 作为分界线。朝上坡不限。
JUMP_DOWN_SLOPE_MAX_DEG = 15.0
JUMP_LONG_SOFT_DX = 90.0       # 超过这个横距的长跳开始额外计价
JUMP_LONG_COST_PER_PX = 0.8    # 长跳加价：优先「先落中间平台再走过去」
JUMP_SHORT_DX = 80.0           # 横距 ≤ 此值算「短跳」：可以更早、更靠内起跳
JUMP_SHORT_INSET = 30.0        # 短跳起跳点离平台端点的目标余量（px）
SHAPE_DRIFT_MIN_RISE = 40.0  # 高抬升小漂移档的最低抬升：再低就是平跳/小跳
SHAPE_DRIFT_MAX_DX = 40.0    # 高抬升小漂移档的最大横漂：再大就是 45° 斜跳了
SHAPE_DRIFT_LINK_DX = 60.0   # 小漂移跳跃连边（含真机安全余量）的最大横漂


def jump_shape_strict(dx, dy):
    """规划连边专用：只允许「正垂直」「正 45°」或「高抬升小漂移」。

    'vert' |dx|≤VERTICAL_STRICT_DX / 'diag' |dx|≈rise /
    'drift' 高抬升小横漂（上台阶这类跳游戏里能跳过去，但不是 45°）/
    'hop' 矮台阶跨缝小跳（rise≤40，真机 2026-11-22：左台→右台
    dx≈100/rise≈13 能跳，硬拦会把路线绕成 104 步）/ 'flat' 平跳下跳 /
    None 不合法。与 jump_shape() 的区别：后者是执行闸门的宽容差判据。
    """
    if dy >= 0:
        return "flat"
    if abs(dx) <= VERTICAL_STRICT_DX:
        return "vert"
    if abs(abs(dx) - (-dy)) <= JUMP_45_TOL:
        return "diag"
    if -dy <= JUMP_FLAT_RISE:
        return "hop"
    if -dy >= SHAPE_DRIFT_MIN_RISE and abs(dx) <= SHAPE_DRIFT_MAX_DX:
        return "drift"
    return None


def jump_shape(dx, dy):
    """向上跳（dy<0）的合法姿态分类；None = 不合法（开启约束时不许连）。

    'vert' 垂直跳（|dx|≤12）/ 'diag' ≈45° 斜跳（rise>40 且斜率带内）/
    'drift' 高抬升小横漂（rise>40 且 |dx|≤40）/ 'hop' 矮台阶小跳
    （rise≤40，仍受椭圆与 min_up 管辖）/ 'flat' 平跳下跳。
    """
    if dy >= 0:
        return "flat"
    if abs(dx) <= VERTICAL_JUMP_DX:
        return "vert"
    rise = -dy
    if rise <= JUMP_FLAT_RISE:
        return "hop"
    if rise >= SHAPE_DRIFT_MIN_RISE and abs(dx) <= SHAPE_DRIFT_MAX_DX:
        return "drift"
    s = rise / abs(dx)
    return "diag" if JUMP_DIAG_LO <= s <= JUMP_DIAG_HI else None

def jump_up_for(dx, up=JUMP_UP, up_dx=None):
    """这一跳允许的峰值高度：垂直跳用 up，带方向跳用独立标定值。

    真机逐帧定位会受动画帧、脚底锚点和采样的影响。方向跳观测峰值偶尔
    比原地跳高几像素（最近一次 77.5 对 74），这是测量结果，不能再用旧
    假定强行夹回垂直上限。两者都保留各自标定值；up_dx=None 时兼容旧调用。
    """
    if abs(dx) <= VERTICAL_JUMP_DX:
        return up
    return up if up_dx is None else float(up_dx)


def rope_side_launch_dx(rise, up=JUMP_UP, air_speed=0.0,
                        airtime=0.0, max_dx=100.0, dxmax=JUMP_DX):
    """根据绳底相对脚底的高度，反推侧方抓绳的建议起跳距离。

    角色按下跳键后，脚底在上升段经过绳底高度 t_up 时，横向已经移动
    vx × t_up。起跳点离绳心保持这个距离，人物到达绳底高度时才正好
    位于绳心附近；绳底越高，到达该高度用时越长，允许起跳越远。
    抛物线由已标定的 jump_up / jump_airtime / jump_air_speed 确定，
    再乘安全系数留出定位延迟和抓绳碰撞窗口。
    """
    rise = max(0.0, float(rise))
    up = max(1.0, float(up))
    max_dx = max(0.0, float(max_dx))
    if rise <= 0.0 or rise >= up or max_dx <= 0.0:
        return 0.0
    t = float(airtime) if airtime > 0.0 else 0.56
    vx = (float(air_speed) if air_speed > 0.0
          else max(60.0, float(dxmax) / t))
    v0 = 4.0 * up / t
    g = 8.0 * up / (t * t)
    disc = v0 * v0 - 2.0 * g * rise
    if disc < 0.0:
        return 0.0
    t_up = (v0 - math.sqrt(disc)) / g
    return min(max_dx, max(0.0, vx * t_up * ROPE_LAUNCH_SAFETY))


def jump_dx_limit(dy, up=JUMP_UP, dxmax=JUMP_DX, min_up=JUMP_MIN_UP, dx=None,
                  shape=False, air_speed=None, airtime=None):
    """给定垂直位移 dy，这一跳允许的最大 |dx|；不可行时返回 -1。

    判断框、步骤列表的「余量」、规划器连边全部走同一份判据，绝不出现
    「框里看着能跳、规划器却连了跳不到的边」的错位。

    min_up：最小起跳高度。游戏里按一下跳键至少腾空这么多，所以按住方向键
    的斜跳去跳 0 < rise < min_up 的「一小格矮台阶」会整只越过去、落不稳。

    dx 豁免：传 dx 且 |dx| ≤ VERTICAL_JUMP_DX（垂直跳）时 min_up 清零。
    游戏平台从下方可以直接跳穿落上去，矮台阶「原地跳上去」是玩家最自然
    的走法（真机 2026-11-21 用户实测：明明能直接跳上去却绕一大圈）；
    min_up 死区只该拦斜跳。dx=None = 旧行为（离线自测零回归）。

    shape：开启「垂直 或 ≈45° 斜跳」姿态约束（jump_shape()）。爬升跳
    （rise>40 且非垂直）的 |dx| 上限再被斜率带截一刀（rise/DIAG_LO）；
    连最陡允许斜率（rise/DIAG_HI）都超上限 → 这个高度斜跳根本够不着，
    返回 -1。矮台阶小跳（rise≤40）不受带约束。只在传了 dx（有具体跳向）
    时生效；dx=None 的纯展示调用保持椭圆上限。
    """
    if dx is not None and abs(dx) <= VERTICAL_JUMP_DX:
        min_up = 0.0
    if dy < 0:
        rise = -dy
        if rise > up:
            return -1.0
        if (shape and dx is not None and abs(dx) > VERTICAL_JUMP_DX
                and rise <= JUMP_FLAT_RISE):
            min_up = 0.0
        if min_up > 0 and rise < min_up:
            return -1.0
    if air_speed and airtime and up > 0.0:
        # 真机标定抛物线：h=v0²/(2g)、T=2v0/g。给定跳高、滞空和
        # 空中横速后，任意高度 dy 的最大横移就是 vx×下降交点时间。
        v0 = 4.0 * float(up) / float(airtime)
        gravity = 8.0 * float(up) / (float(airtime) ** 2)
        disc = v0 * v0 + 2.0 * gravity * float(dy)
        if disc < 0.0:
            return -1.0
        lim = float(air_speed) * ((v0 + math.sqrt(disc)) / gravity)
    elif dy < 0:                            # 往上跳（旧椭圆回退）
        rise = -dy
        # 矮台阶小跳（rise ≤ JUMP_FLAT_RISE）在 jump_shape 里已归为
        # 'hop'、免 45° 姿态带；min_up 死区也只该管真正的爬升斜跳，
        # 否则 20~40px 的跨缝浅上跳全被判不可行，A* 只能绕整张图
        # （真机 2026-11-22：相邻平台点个目标直接规划出 104 步）。
        lim = dxmax * math.sqrt(max(0.0, 1.0 - (rise / up) ** 2)) + JUMP_SLACK
    else:
        lim = dxmax + min(dy, 200.0) * JUMP_FALL_GAIN + JUMP_SLACK
    if dy < 0:
        rise = -dy
        if (shape and dx is not None and abs(dx) > VERTICAL_JUMP_DX
                and rise > JUMP_FLAT_RISE):
            lim = min(lim, rise / JUMP_DIAG_LO)
            if lim < rise / JUMP_DIAG_HI:
                return -1.0                 # 这个高度斜跳也够不着，只能垂直跳
        return lim
    return lim


def jump_feasible(dx, dy, up=JUMP_UP, dxmax=JUMP_DX, min_up=JUMP_MIN_UP,
                  shape=False, air_speed=None, airtime=None):
    """一次跳跃能否从 (0,0) 到 (dx,dy)。y 向下为正，dy<0 = 目标更高。

    这是「哪些距离跳得上去」的唯一判据：规划器只连可行边，执行器也用它复核。
    往上跳用椭圆包络（越高越跳不远）+ 最小起跳高度（只拦斜跳，垂直跳
    可直接跳穿矮平台落上去）；往下/平跳滞空更久能跳更远。

    shape：开启后向上跳还必须姿态合法（jump_shape）——垂直 或 ≈45° 斜跳；
    dx=-24/dy=-99 这种陡斜跳直接判不可行。
    """
    if shape and jump_shape(dx, dy) is None:
        return False
    lim = jump_dx_limit(dy, up, dxmax, min_up, dx=dx, shape=shape,
                        air_speed=air_speed, airtime=airtime)
    return lim >= 0.0 and abs(dx) <= lim


def double_jump_dx_limit(dy, up=JUMP_UP, dxmax=DOUBLE_JUMP_DX):
    """二段跳在该高度上的保守水平上限。

    空中第二次点跳主要延长水平滞空，不能借它越过单跳的垂直上限。
    60px 高差时仍可跨越一段楼梯缺口，再高逐渐收紧；向下沿用单跳的
    滞空增量。
    """
    if dy < 0.0:
        rise = -float(dy)
        if rise > float(up):
            return -1.0
        return max(0.0, float(dxmax) - 0.25 * max(0.0, rise - 40.0))
    return float(dxmax) + min(max(0.0, float(dy)), 200.0) * JUMP_FALL_GAIN


class NavGraph:
    def __init__(self, md, jump_up=None, jump_dx=None,
                 jump_min_up=None, land_inset=None, step_len=None,
                 climb_cost=None, jump_up_dx=None, rope_anchor=False,
                 rope_jump_dx=None, drop_dx=None, drop_through=False,
                 jump_safety=None, jump_shape=False, takeoff_inset=None,
                 body_half_w=None, jump_air_speed=None,
                 jump_airtime=None, double_jump=False,
                 double_jump_dx=None):
        self.md = md
        self.body_half_w = (float(getattr(md, "body_half_w", 0.0))
                            if body_half_w is None else float(body_half_w))
        # A* 内部网格密度（地面采样间距）。只决定图的疏密与可达性：调太大
        # 节点变稀、链路会断。真机走路步长由执行层「连续巡航 + 在线测速」
        # 自行闭环，跟这里无关，不是需要按真机手感标定的「一格长度」。
        # 默认 SAMPLE=40，保证离线自测零回归。
        self.step_len = SAMPLE if step_len is None else max(5.0, float(step_len))
        # 一次跳跃能上升多少。默认 120 是**离线标定值**；真机实测固定峰值只有
        # ~78px（trial4: 脚底 1932→1854→1932），可用 NavGraph(md, jump_up=78)
        # 或 tools/nav_autorun.py --jump-up 78 校准，规划器就不会再连跳不上去的边。
        self.jump_up = JUMP_UP if jump_up is None else float(jump_up)
        # 原地跳与带方向跳分别保存真机标定值。定位噪声会让两者相差几
        # 像素，不能先验地把方向跳夹到原地跳上限以下。None = 同上限。
        self.jump_up_dx = (self.jump_up if jump_up_dx is None
                           else float(jump_up_dx))
        # 绳梯锚点：在绳梯底/顶端地面精确补节点（自适应停在绳子底下）。
        # 默认关（离线闭环零回归）；单步页默认开。离线仿真器在个别重叠平台
        # 区域（如 102000000 的 2440-2560/370-580）会在新路线上暴露
        # 「落点平台走两步就滑落」的旧几何缺陷，与锚点本身无关。
        self.rope_anchor = bool(rope_anchor)
        # 斜跳上绳：离绳水平距离 ≤ rope_jump_dx 的同段地面节点直接连一条
        # 向上的 climb 边 —— 玩家惯用操作是「不用走到绳子正下方，朝绳方向
        # 跳起来按上直接抓」，规划器也应该允许在绳附近顺势起跳。None/0 =
        # 旧行为（必须走到绳底锚点才连 climb），离线/自测零回归。
        self.rope_jump_dx = max(0.0, float(rope_jump_dx or 0.0))
        # 下落漂移（斜落）：从平台端点走出去下落时按住方向键会水平漂移，
        # 且越高漂得越远（下落时长 ∝ sqrt(高度)，物理上不是固定距离）。
        # drop_dx = 下落 DROP_REF_H 高度时能漂移的水平距离（真机标定），
        # limit(dy) = drop_dx * sqrt(dy / DROP_REF_H)。None = 旧行为
        # （恒定 DROP_DX=90，离线零回归）。
        self.drop_dx = (max(0.0, float(drop_dx)) if drop_dx else None)
        # 下穿软平台：站在平台中间按住 下 + 点跳 就能落到正下方，
        # 不必走到平台端点走出去（真机用户确认游戏里普遍可行）。
        # 默认关（离线零回归）；单步页默认开。
        self.drop_through = bool(drop_through)
        # 规划层安全余量：连 jump 边时要求 |dx| <= LIM - jump_safety。
        # 真机峰值/落点都有几 px 抖动，贴着能力上限的边（余量 1~3px）几乎
        # 必失败；以前只在执行层「执行前闸门」补救（反复重规划），这里从
        # 源头不连这种边。0 = 旧行为（离线零回归），页面默认 12px。
        self.jump_safety = max(0.0, float(jump_safety or 0.0))
        # 跳跃姿态约束（2026-11-21 用户结论）：跳只有两种 —— 垂直跳、≈45°
        # 斜跳。开启后爬升 jump 边（rise>40 且非垂直）必须落在斜率带
        # [JUMP_DIAG_LO, JUMP_DIAG_HI] 内（矮台阶小跳 hop 不受带管）；
        # dx=-24/dy=-99 这种 76° 陡斜跳不再连边，执行/画面闸门同一份判据。
        # 默认关（离线零回归），单步页默认开。
        self.jump_shape = bool(jump_shape)
        # 严格姿态跳的精确落点节点（按 45°/垂直反推出来的），内缩检查按
        # 0.8 倍放宽：窄平台差 1~2px 就会把短路线卡断、A* 绕 100+ 步。
        self._shape_land_pts = set()      # (fid, x)
        self._shape_land_ids = set()      # 节点 id
        self._walls = []                  # 竖直碰撞墙 [(layer, x, ylo, yhi)]；仅 body_half_w>0 时启用
        self._vertical_fids = {
            int(s["id"]) for s in md.footholds
            if self._is_vertical_foothold(s)
        }
        # 一次跳跃能水平跨多远。原来写死 165，与 jump_up 完全解耦：用户把
        # jump_up 收紧到 42 时，dy≈0 的平跳仍允许 165px -> 连出真机跳不到的边
        # （真机轨迹里从未成功跨过 >105px）。现在独立可校准。
        self.jump_dx = JUMP_DX if jump_dx is None else float(jump_dx)
        # 真机拟合的抛物线参数：滞空 T 与空中横速 vx。>0 时用物理可达
        # 包络取代经验椭圆；旧地图/旧配置缺省为 0 保持兼容。
        self.jump_air_speed = max(0.0, float(jump_air_speed or 0.0))
        self.jump_airtime = max(0.0, float(jump_airtime or 0.0))
        # 二段跳默认关闭，避免没有空中跳技能的角色被规划到不可达路线。
        self.double_jump = bool(double_jump)
        self.double_jump_dx = (DOUBLE_JUMP_DX if double_jump_dx is None
                               else max(self.jump_dx, float(double_jump_dx)))
        # 最小起跳高度：跳跃是固定腾空高度，rise 落在 (0, min_up) 的「一小格
        # 矮台阶」跳起来会越过、落不稳，规划器不该连这种边（只能隔着跳）。
        self.jump_min_up_raw = (JUMP_MIN_UP if jump_min_up is None
                                else float(jump_min_up))
        # min_up 太接近 jump_up 会让「能跳的高度区间」被压空、A* 直接不可达
        # （实测 up=42 + min_up=30 不可达）。夹紧到 jump_up/2，并在 state 里
        # 暴露生效值，页面上才算得准。
        self.jump_min_up = min(max(0.0, self.jump_min_up_raw),
                               self.jump_up * 0.5)
        # 落点内缩：A* 为省代价爱挑平台端点当落点，角色容易没站稳就掉下去。
        # jump/drop 的落点必须离所在 foothold 端点 >= 该值；短平台放宽到中点。
        self.land_inset = LAND_INSET if land_inset is None else float(land_inset)
        # 起跳安全余量：起跳点离所在平台端点 < 该值视为「危险贴边跳」。
        # 0/None = 旧行为（起跳点完全不受限，离线自测零回归）。真机由
        # navdebug cfg / --takeoff-inset 传 12 这类值：规划层加软代价、
        # 执行层禁止快续强制停稳再跳。
        self.takeoff_inset = (0.0 if takeoff_inset is None
                              else max(0.0, float(takeoff_inset)))
        # 爬绳每像素代价（默认 1.9，比走路 1.0 贵）。A* 按总代价选路，
        # climb 太贵时它会宁可「绕平路 / 跳一大圈」也不直接爬眼前的绳梯，
        # 视觉上就是「明明能直接上去，却绕一大圈」。调小它（如 0.5）就会
        # 优先走绳梯。默认保持原行为，离线/自测零回归。
        self.climb_cost = CLIMB_COST if climb_cost is None else float(climb_cost)
        # down_jump（annotations version >= 10）：按 from_fh -> spans 索引，
        # 只约束「平台中间下穿」drop，不约束平台端点走出去的 walk-off。
        # 老地图没有该字段时保持旧逻辑。
        self._down_jump_enabled = False
        self._down_jump_map_forbidden = False
        self._down_jump_max_drop = DROP_MAX
        self._down_jump_by_fh = defaultdict(list)
        self._init_down_jump()
        self.nodes = []                    # [(x, y, fid)]
        self.edges = []                    # [ {to: (cost, action)} ]
        self.inset = []                    # 每个节点距所在段最近端点的距离
        self.seglen = []                   # 每个节点所在 foothold 的长度
        self.wall_req = []                 # 节点靠竖直墙时所需的最小中心离墙距离
        self.by_fid = defaultdict(list)
        self.platform_bounds = {}          # fid -> 连续同高平台的真实左右边界
        self.grid = defaultdict(list)      # (cx,cy) -> [node ids]
        self.climb_edges = []              # 兼容旧接口：[(kind,x,ya,yb,top,bot)]
        self.climbs = []                   # 新：完整绳梯元数据 dict
        self._climb_by_ids = {}            # (from_id,to_id) -> climb dict
        self._endpoint_nodes = set()
        self._double_jump_edges = set()    # (from,to)：该 jump 需要空中再点一次
        self._build()
        # 竖直 foothold 是碰撞边，不是能站人的平台。它们保留在图里兼容
        # 旧诊断，但起点/终点吸附不能选到这些永远没有入边的节点。
        self._standable_nodes = tuple(
            i for i, (_x, _y, fid) in enumerate(self.nodes)
            if self.wall_req[i] <= 0.0 and int(fid) not in self._vertical_fids
        )
        self._standable_set = frozenset(self._standable_nodes)

    # ---- 基础工具 -------------------------------------------------------
    def _init_down_jump(self):
        md = self.md
        try:
            version = int(getattr(md, "annotations_version", 0) or 0)
        except (TypeError, ValueError):
            version = 0
        dj = getattr(md, "down_jump", None)
        if version < 10 or not isinstance(dj, dict):
            return
        self._down_jump_enabled = True
        self._down_jump_map_forbidden = bool(dj.get("map_forbidden", False))
        try:
            self._down_jump_max_drop = float(dj.get("max_drop", DROP_MAX))
        except (TypeError, ValueError):
            self._down_jump_max_drop = DROP_MAX
        for sp in dj.get("spans") or []:
            if not isinstance(sp, dict):
                continue
            try:
                fid = int(sp["from_fh"])
                x0 = float(sp["x0"])
                x1 = float(sp["x1"])
            except (KeyError, TypeError, ValueError):
                continue
            self._down_jump_by_fh[fid].append({
                "x0": min(x0, x1),
                "x1": max(x0, x1),
                "can_down_jump": bool(sp.get("can_down_jump")),
                "target_fh": sp.get("target_fh"),
                "drop": sp.get("drop"),
                "reason": sp.get("reason"),
            })

    def _can_down_jump(self, x, from_fh, target_fh=None):
        """世界坐标 x 是否允许从 from_fh 下穿到 target_fh。"""
        if not self._down_jump_enabled or self._down_jump_map_forbidden:
            return False
        try:
            x = float(x)
            fid = int(from_fh)
            target = None if target_fh is None else int(target_fh)
        except (TypeError, ValueError):
            return False
        for sp in self._down_jump_by_fh.get(fid, ()):
            if x < sp["x0"] - 1e-6 or x > sp["x1"] + 1e-6:
                continue
            if not sp["can_down_jump"]:
                continue
            if target is not None:
                try:
                    if (sp["target_fh"] is None
                            or int(sp["target_fh"]) != target):
                        continue
                except (TypeError, ValueError):
                    continue
            drop = sp["drop"]
            if (isinstance(drop, (int, float))
                    and drop > self._down_jump_max_drop):
                continue
            return True
        return False

    def _add(self, x, y, fid):
        i = len(self.nodes)
        self.nodes.append((x, y, fid))
        self.edges.append({})
        self.inset.append(0.0)
        self.seglen.append(0.0)
        self.wall_req.append(0.0)
        self.by_fid[fid].append(i)
        self.grid[(int(x // CELL), int(y // CELL))].append(i)
        return i

    @staticmethod
    def _is_vertical_foothold(s):
        """地图导出的竖直碰撞边不是可站立地面，不能当 walk 坡面走。"""
        return (abs(float(s["x2"]) - float(s["x1"])) <= 1.0
                and abs(float(s["y2"]) - float(s["y1"])) > 10.0)

    def _horizontal_continues(self, s, x, y):
        """该水平段的端点是否与同层另一段首尾相接。

        WZ 常把一条完整平台切成多个 foothold。分段接缝不是平台边缘，
        不能拿“走到端点”来生成普通 drop；否则人物会沿连续平台一直走，
        腿脚永远等不到掉落。只有真正没有后续地面的端点才允许 walk-off。
        """
        sid = int(s["id"])
        layer = int(s.get("layer") or 0)
        for other in self.md.footholds:
            if int(other.get("id") or 0) == sid:
                continue
            if int(other.get("layer") or 0) != layer:
                continue
            if self._is_vertical_foothold(other):
                continue
            for ox, oy in ((float(other["x1"]), float(other["y1"])),
                           (float(other["x2"]), float(other["y2"]))):
                if math.hypot(float(x) - ox, float(y) - oy) <= 2.0:
                    return True
        return False

    def _flat_chain_bounds(self):
        """把 WZ 拆开的同层、同高、首尾相接水平段合成真实平台边界。"""
        flat = {}
        for s in self.md.footholds:
            if self._is_vertical_foothold(s):
                continue
            try:
                x1, y1, x2, y2 = (float(s["x1"]), float(s["y1"]),
                                  float(s["x2"]), float(s["y2"]))
            except (KeyError, TypeError, ValueError):
                continue
            if abs(y2 - y1) > 2.0:
                continue
            flat[int(s["id"])] = (int(s.get("layer") or 0),
                                   min(x1, x2), max(x1, x2), y1)
        parent = {fid: fid for fid in flat}

        def find(fid):
            while parent[fid] != fid:
                parent[fid] = parent[parent[fid]]
                fid = parent[fid]
            return fid

        for fid, (layer, lo, hi, y) in flat.items():
            s = self.md._by_id.get(fid) or {}
            for other_id in (s.get("prev"), s.get("next")):
                try:
                    other_id = int(other_id or 0)
                except (TypeError, ValueError):
                    continue
                other = flat.get(other_id)
                if other is None:
                    continue
                olayer, olo, ohi, oy = other
                if olayer != layer or abs(oy - y) > 2.0:
                    continue
                gap = min(abs(hi - olo), abs(hi - ohi),
                          abs(lo - olo), abs(lo - ohi))
                if gap > 2.0:
                    continue
                ra, rb = find(fid), find(other_id)
                if ra != rb:
                    parent[rb] = ra
        groups = defaultdict(list)
        for fid in flat:
            groups[find(fid)].append(fid)
        bounds = {}
        for ids in groups.values():
            blo = min(flat[fid][1] for fid in ids)
            bhi = max(flat[fid][2] for fid in ids)
            for fid in ids:
                bounds[fid] = (blo, bhi)
        return bounds

    def _wall_sides(self, s):
        """水平段左右端点是否顶着高于站立面的竖直碰撞墙。"""
        x1, y1, x2, y2 = (float(s["x1"]), float(s["y1"]),
                          float(s["x2"]), float(s["y2"]))
        lo, hi = min(x1, x2), max(x1, x2)
        y = (y1 + y2) / 2.0
        s_layer = int(s.get("layer") or 0)
        left = right = False
        for v in self.md.footholds:
            if not self._is_vertical_foothold(v):
                continue
            if int(v.get("layer") or 0) != s_layer:
                continue
            vx = (float(v["x1"]) + float(v["x2"])) / 2.0
            vlo = min(float(v["y1"]), float(v["y2"]))
            vhi = max(float(v["y1"]), float(v["y2"]))
            # 只有从脚下往上长的墙才挡人；平台下方的峭壁不挡沿顶面走。
            if not (vlo < y - 3.0 and y <= vhi + 5.0):
                continue
            if abs(lo - vx) <= 2.0:
                left = True
            if abs(hi - vx) <= 2.0:
                right = True
        return left, right

    def _stand_bounds(self, s):
        """考虑人物碰撞半宽后，这段水平地面允许人物中心停留的 x 区间。"""
        x1, y1, x2, y2 = (float(s["x1"]), float(s["y1"]),
                          float(s["x2"]), float(s["y2"]))
        lo, hi = min(x1, x2), max(x1, x2)
        y = (y1 + y2) / 2.0
        s_layer = int(s.get("layer") or 0)
        slo, shi = lo, hi
        for v in self.md.footholds:
            if not self._is_vertical_foothold(v):
                continue
            if int(v.get("layer") or 0) != s_layer:
                continue
            vx = (float(v["x1"]) + float(v["x2"])) / 2.0
            vlo = min(float(v["y1"]), float(v["y2"]))
            vhi = max(float(v["y1"]), float(v["y2"]))
            if not (vlo < y - 3.0 and y <= vhi + 5.0):
                continue
            if vx <= lo + self.body_half_w:
                slo = max(slo, vx + self.body_half_w)
            elif vx >= hi - self.body_half_w:
                shi = min(shi, vx - self.body_half_w)
        return slo, shi

    def jump_up_for_link(self, dx):
        """连边/执行闸门共用的跳跃峰值上限：小横漂给 jump_up_dx 一点容差。"""
        up = jump_up_for(dx, self.jump_up, self.jump_up_dx)
        if (self.body_half_w > 0
                and self.jump_up_dx is not None
                and abs(dx) <= SHAPE_DRIFT_LINK_DX
                and up < self.jump_up):
            return min(self.jump_up, up + DRIFT_UP_TOL)
        return up

    def link_shape_ok(self, dx, dy):
        """连边姿态：标准严格两档；有碰撞半宽的地图额外放行墙前小漂移。"""
        if not self.jump_shape:
            return True
        if jump_shape_strict(dx, dy) is not None:
            return True
        return bool(self.body_half_w > 0 and dy < 0
                    and -dy >= SHAPE_DRIFT_MIN_RISE
                    and abs(dx) <= SHAPE_DRIFT_LINK_DX)

    def _safe_landing(self, j):
        """j 能不能当跳/落的落脚点：离所在平台两端至少 land_inset。

        短平台本身没有「内侧」，放宽到「至少落在中点附近」，否则地图上
        大量短台阶会全被判不可落，A* 直接不可达。
        """
        fid = int(self.nodes[j][2])
        fh = self.md._by_id.get(fid)
        if fh is not None and self._is_vertical_foothold(fh):
            return False
        if self.land_inset <= 0:
            return True
        need = max(min(self.land_inset, self.seglen[j] * 0.5 - 1e-6),
                   self.wall_req[j])
        if j in self._shape_land_ids:       # 按 45°/垂直反推的精确落点
            need = max(self.wall_req[j],
                       min(self.land_inset, self.seglen[j] * 0.5 - 1e-6)
                       * SHAPE_LAND_INSET)
        return self.inset[j] >= need

    def _takeoff_penalty(self, i, dx=None):
        """起跳点 i 贴平台端点的软代价（A* 避让用，不禁止连边）。

        端点起跳罚满 TAKEOFF_EDGE_COST，越往平台内侧线性递减，到
        takeoff_inset 处归零。**绝不返回「不可连」**：硬禁会把 13~23px
        窄台的爬升链整条切断、全图不可达（离线实测 ≥8px 即 inf）。
        """
        want = self.takeoff_inset
        if (want > 0 and dx is not None
                and abs(dx) <= JUMP_SHORT_DX):
            # 短跳不必贴边极限起跳：把软代价的归零点外推到
            # JUMP_SHORT_INSET，A* 有内侧节点时会自然往前停。
            want = max(want, JUMP_SHORT_INSET)
        if want <= 0:
            return 0.0
        d = min(self.inset[i], want)
        if want > self.takeoff_inset:
            # 短跳只在「超过原安全余量」的部分给奖励：12px 以内仍然罚满，
            # 否则 A* 会觉得 6px 直接跳比多走 20px + 从 24px 处跳更便宜。
            if d < self.takeoff_inset:
                return (TAKEOFF_EDGE_COST
                        * (2.0 - d / self.takeoff_inset))
            span = want - self.takeoff_inset
            return TAKEOFF_EDGE_COST * (want - d) / span
        return TAKEOFF_EDGE_COST * (1.0 - d / want)

    def _long_jump_penalty(self, dx):
        """长跳加价：A* 有两段短跳+走路可选时别一口气贴着极限飞过去。

        真机 2026-11-22：dx=122/rise=19 的一跳比「dx=77 落中间平台 +
        45px 走路」便宜 1.8，规划器就选了长跳，执行时站偏几像素直接
        标 OUT OF REACH。只加软代价、不硬禁长跳，地图断链时仍可直达。
        """
        return JUMP_LONG_COST_PER_PX * max(0.0, abs(dx) - JUMP_LONG_SOFT_DX)

    def _jump_link_ok(self, dx, dy, up, mu):
        """连 jump 边用的判据 = 基础可行性 + 跳跃姿态 + 规划层安全余量。

        与画面 OUT OF REACH / 执行前闸门同一份 jump_dx_limit，只是把上限
        再收窄 jump_safety：贴着能力上限的边（余量 1~3px）真机站偏两像素
        就失败，不该让 A* 把它当成一条正常可行边选进最短路。
        姿态约束（jump_shape）在连边层用 **严格两档** jump_shape_strict()：
        只允许正垂直（|dx|≤4）或正 45°（|dx|≈rise），30° 斜跳、歪 12px
        的伪垂直一律不连边（用户 2026-11-21 明确要求路线里不要这种）。
        执行闸门/画面仍用宽容差的 jump_shape()，真机站位偏几像素不会
        被判成「跳不到」而无限重规划。
        """
        if not self.link_shape_ok(dx, dy):
            return False
        shape_eff = (self.jump_shape
                     and jump_shape_strict(dx, dy) is not None)
        if not jump_feasible(dx, dy, up=up, dxmax=self.jump_dx, min_up=mu,
                             shape=shape_eff,
                             air_speed=self.jump_air_speed,
                             airtime=self.jump_airtime):
            return False
        lim = jump_dx_limit(dy, up, self.jump_dx, mu, dx=dx,
                            shape=shape_eff,
                            air_speed=self.jump_air_speed,
                            airtime=self.jump_airtime)
        return abs(dx) <= lim - self.jump_safety

    def _double_jump_link_ok(self, dx, dy):
        """二段跳边：水平更长，但仍受单跳垂直上限和规划安全余量约束。"""
        if not self.double_jump:
            return False
        lim = double_jump_dx_limit(dy, self.jump_up, self.double_jump_dx)
        return lim >= 0.0 and abs(dx) <= lim - self.jump_safety

    def _slope_takeoff_ok(self, fid, jdir):
        """站在斜坡上能不能起跳（用户 2026-11-22 真机规则）。

        向下的斜坡 > JUMP_DOWN_SLOPE_MAX_DEG 不许起跳——脚下坡面会让人
        滑出去，跳了也是掉下去；向上的斜坡不受限。jdir=0（原地/垂直跳）
        站在陡下坡上落回坡面同样危险，一并拦下。这不是软代价：连边层
        直接不生成这条边，A* 必须找平地或上坡方向起跳。
        """
        ids = self.by_fid.get(fid) or ()
        if len(ids) < 2:
            return True
        x0, y0, _ = self.nodes[ids[0]]
        x1, y1, _ = self.nodes[ids[-1]]
        if abs(x1 - x0) < 1e-6:
            return True
        grade = (y1 - y0) / (x1 - x0)      # >0 = 越往右越低（向下坡）
        if math.degrees(math.atan(abs(grade))) <= JUMP_DOWN_SLOPE_MAX_DEG:
            return True
        if jdir > 0:
            return grade <= 0
        if jdir < 0:
            return grade >= 0
        return False

    def _link(self, i, j, cost, action, both=False, double=False):
        if i == j:
            return
        e = self.edges[i]
        if j not in e or cost < e[j][0]:
            e[j] = (cost, action)
            if action == "jump":
                if double:
                    self._double_jump_edges.add((i, j))
                else:
                    self._double_jump_edges.discard((i, j))
        if both:
            e2 = self.edges[j]
            if i not in e2 or cost < e2[i][0]:
                e2[i] = (cost, action)
                if action == "jump":
                    if double:
                        self._double_jump_edges.add((j, i))
                    else:
                        self._double_jump_edges.discard((j, i))

    def drop_dx_limit(self, dy):
        """dy 高度下落、按住方向键能漂移的水平距离（斜落边唯一判据）。

        下落时长 ∝ sqrt(高度)，漂移也 ∝ sqrt(高度)：drop_dx 标定的是
        下落 DROP_REF_H 高度时的漂移量，其余高度按 sqrt 缩放。
        drop_dx=None → 旧行为恒定 DROP_DX（离线零回归）。
        """
        if self.drop_dx is None:
            return DROP_DX
        return self.drop_dx * math.sqrt(max(0.0, dy) / DROP_REF_H)

    def _near(self, x, y, rx, ry):
        cx0, cx1 = int((x - rx) // CELL), int((x + rx) // CELL)
        cy0, cy1 = int((y - ry) // CELL), int((y + ry) // CELL)
        out = []
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                out.extend(self.grid.get((cx, cy), ()))
        return out

    def _seg_y_at(self, s, x):
        """斜坡：地面段 s 在 x 处的站立 y（复用 MapData 的逻辑）。"""
        return self.md.seg_y_at(s, x)

    def _snap_ground(self, x, y):
        """把绳梯端点 (x,y) 吸附到附近可站立地面的一个采样节点。

        两步：先在邻域节点里找（快、精确）；找不到就对「x 范围覆盖绳梯 x 的
        地面段」按插值求 y，命中容差后取该段上 x 最近的节点（覆盖端点落在
        两根采样点之间的情况）。v1 只有第一步，直接漏掉 3 条绳梯。
        """
        best, score = None, 1e18
        for i in self._near(x, y, CLIMB_TOLX + CELL, CLIMB_TOLY + CELL):
            nx, ny, _ = self.nodes[i]
            if abs(nx - x) > CLIMB_TOLX or abs(ny - y) > CLIMB_TOLY:
                continue
            sc = abs(nx - x) + abs(ny - y) * 0.6
            if sc < score:
                best, score = i, sc
        if best is not None:
            return best
        best, score = None, 1e18
        for s in self.md.footholds:
            lo, hi = min(s["x1"], s["x2"]), max(s["x1"], s["x2"])
            if not (lo - CLIMB_TOLX <= x <= hi + CLIMB_TOLX):
                continue
            yy = self._seg_y_at(s, x)
            if yy is None:
                yy = (s["y1"] + s["y2"]) / 2.0
            if abs(yy - y) > CLIMB_TOLY:
                continue
            ids = self.by_fid.get(int(s["id"]), [])
            if not ids:
                continue
            j = min(ids, key=lambda i: abs(self.nodes[i][0] - x))
            sc = abs(self.nodes[j][0] - x) * 0.5 + abs(yy - y) * 0.6
            if sc < score:
                best, score = j, sc
        return best

    def _snap(self, x, y, tol_x=CLIMB_TOLX, tol_y=CLIMB_TOLY):
        """兼容旧接口的简单吸附（只找节点）。"""
        best, score = None, 1e18
        for i in self._near(x, y, tol_x + CELL, tol_y + CELL):
            nx, ny, _ = self.nodes[i]
            if abs(nx - x) > tol_x or abs(ny - y) > tol_y:
                continue
            sc = abs(nx - x) + abs(ny - y) * 0.5
            if sc < score:
                best, score = i, sc
        return best

    def _add_shape_anchors(self, anchors):
        """按「目标平台可站落点」反推精确起跳点，两者都作为采样锚点。

        图节点本来是 step_len 均匀采样，两个平台间的 (dx,dy) 完全由地形 +
        网格凑出来，几乎不可能恰好 0 或 45°（实测真机楼梯全是 30° 斜跳、
        歪 12px 的伪垂直）。这里反过来：对每对上下平台，取高处平台可站
        区间内的落点 xt，按两种合法姿态反推起跳点 xs（垂直 xs=xt、45°
        xs=xt∓rise），把 xs/xt 都插进各自平台的采样序列 —— A* 就能
        「先走到精确起跳点，再正垂直/正 45° 跳上去」，而不是绕过整个
        楼梯区走 100+ 步平路。只处理近水平段（地图平台绝大多数是平的）。
        """
        segs = []
        for s in self.md.footholds:
            if self.body_half_w > 0 and self._is_vertical_foothold(s):
                continue
            x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
            # 近水平段放宽到 |dy|≤14：地图上有不少带一点坡度的窄台子
            # （真机 2026-11-21 蓝箭头案例：段265 |dy|=7 / 段266 |dy|=9），
            # 旧的 ≤2 一刀切把它们排除出锚点候选 → 高处窄台永远没有跳边，
            # A* 只能绕整个地图走 100+ 步。rise 改用实际 y 值精算。
            if abs(y2 - y1) > 14.0:
                continue
            lo, hi = min(x1, x2), max(x1, x2)
            L = hi - lo
            need = min(self.land_inset, L * 0.5 - 1e-6)
            pad = need * (1.0 - SHAPE_LAND_INSET)
            wlo, whi = (self._stand_bounds(s) if self.body_half_w > 0
                        else (lo, hi))
            # 空判也按放宽后的可站区间算：L=20/30 的窄平台 need=L/2，
            # 旧判定（内缩后为空就整段跳过）把它们排除出锚点候选 →
            # 高处窄平台永远没有跳边，A* 只能绕整个地图走 100+ 步
            # （land_inset=20 恰好抵消 L/2）。落点 xt 反正用放宽区间。
            if hi - need + pad <= lo + need - pad:
                continue
            segs.append((int(s["id"]), lo, hi, need,
                         (y1 + y2) / 2.0, s, wlo, whi))
        for fidB, _blo, _bhi, needB, yB, sB, wblo, wbhi in segs:
            # 落点按 SHAPE_LAND_INSET 放宽：和 _safe_landing 白名单同一份
            # 系数，否则反推出的 xt 会比实际允许的落点窄 1~2px，短路线
            # 那一跳就凭空消失，A* 只能绕整个楼梯区。
            pad = needB * (1.0 - SHAPE_LAND_INSET)
            oklo = max(_blo + needB - pad, wblo)
            okhi = min(_bhi - needB + pad, wbhi)
            if oklo > okhi:
                continue
            for fidA, alo, ahi, _needA, yA, sA, walo, wahi in segs:
                if fidA == fidB:
                    continue
                rise0 = yA - yB
                if not (0.0 < rise0 <= self.jump_up):
                    continue
                takeoff_lo, takeoff_hi = max(alo, walo), min(ahi, wahi)
                if takeoff_lo > takeoff_hi:
                    continue
                # 目标平台可站区间的两端 + 中点当候选落点；窄平台自然合并。
                # 斜段用实际 y：候选先按平均 rise 粗筛，再用 _seg_y_at 精算，
                # 45° 的 xs 用真实 rise 再校正一次（斜段两三 px 误差，
                # 连边时严格判据还有 ±6 容差，足够兜住）。
                for xt in sorted({oklo, (oklo + okhi) / 2.0, okhi}):
                    yBx = self._seg_y_at(sB, xt)
                    if yBx is None:
                        continue
                    for dxs in (0.0, rise0, -rise0):
                        xs = xt - dxs
                        if not (takeoff_lo <= xs <= takeoff_hi):
                            continue
                        yAx = self._seg_y_at(sA, xs)
                        if yAx is None:
                            continue
                        rise = yAx - yBx
                        if not (0.0 < rise <= self.jump_up):
                            continue
                        if dxs > 0.0:
                            xs2 = xt - rise
                        elif dxs < 0.0:
                            xs2 = xt + rise
                        else:
                            xs2 = xs
                        if not (takeoff_lo <= xs2 <= takeoff_hi):
                            continue
                        yAx2 = (self._seg_y_at(sA, xs2)
                                if xs2 != xs else yAx)
                        if yAx2 is None:
                            continue
                        anchors[fidB].append((abs(xt - sB["x1"]), xt, yBx))
                        anchors[fidA].append((abs(xs2 - sA["x1"]), xs2, yAx2))
                        self._shape_land_pts.add((fidB, xt))

    # ---- 构图 -----------------------------------------------------------
    def _ground_near(self, x, y):
        """绳梯端点 (x,y) 竖直 ≤CLIMB_TOLY 内的可站地面 (seg, 站立y)；没有 None。"""
        best, bd = None, 1e18
        for s in self.md.footholds:
            lo, hi = min(s["x1"], s["x2"]), max(s["x1"], s["x2"])
            if not (lo <= x <= hi):
                continue
            gy = self._seg_y_at(s, x)
            if gy is None:
                continue
            d = abs(gy - y)
            if d <= CLIMB_TOLY and d < bd:
                bd, best = d, s
        if best is None:
            return None
        return best, self._seg_y_at(best, x)

    def _rope_launch_dx(self, rise):
        return rope_side_launch_dx(
            rise, up=self.jump_up, air_speed=self.jump_air_speed,
            airtime=self.jump_airtime, max_dx=self.rope_jump_dx,
            dxmax=self.jump_dx)

    def _build(self):
        md = self.md
        self.platform_bounds = self._flat_chain_bounds()
        # 0) 绳梯锚点：底端/顶端在地面的精确落点（按 foothold 分组，参数 t）。
        # 均匀采样网格不一定正好落在绳梯 x 上，最近节点可能偏离半个 step_len
        # —— 路径就会「走过绳子再回头爬」，step_len 越大偏得越多。先把锚点
        # 算好、采样时精确插进去：不管 step_len 多大，路径都能正好走到绳子
        # 底下停住再爬（自适应停靠，不用把 step_len 调小硬凑）。
        anchors = defaultdict(list)              # fid -> [(t, x, y)]
        if self.rope_anchor:
            for r in list(md.ropes) + list(md.ladders):
                x, ya, yb = r["x"], min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
                for y_end in (ya, yb):
                    hit = self._ground_near(x, y_end)
                    if hit is None:
                        continue
                    s2, gy = hit
                    t = math.hypot(x - s2["x1"], gy - s2["y1"])
                    anchors[int(s2["id"])].append((t, x, gy))
                # 侧跳起跳点由绳底离地高度反推。在绳底地面左右各放一个
                # 高度对应的精确锚点，让 A* 停到合适位置再抓绳；锚点高度
                # 跟随附近可站立地面。
                bot_hit = self._ground_near(x, yb)
                side_dx = (self._rope_launch_dx(bot_hit[1] - yb)
                           if bot_hit is not None else 0.0)
                if bot_hit is not None and side_dx > 0.0:
                    _bot_s, bot_gy = bot_hit
                    for sign in (-1.0, 1.0):
                        sx = x + sign * side_dx
                        side_hit = self._ground_near(sx, bot_gy)
                        if side_hit is None:
                            continue
                        s2, gy = side_hit
                        t = math.hypot(sx - s2["x1"], gy - s2["y1"])
                        anchors[int(s2["id"])].append((t, sx, gy))
        # 0b) 严格姿态跳锚点：让规划器主动构造正垂直 / 正 45° 的跳
        if self.jump_shape:
            self._add_shape_anchors(anchors)
        # 0c) 竖直墙碰撞半宽的内侧边界锚点：人物中心能站到墙前 BODY_HALF_W，
        # 站位与起跳/落点都从这里取，避免贴墙被弹回。
        if self.body_half_w > 0:
            for s in md.footholds:
                if self._is_vertical_foothold(s):
                    continue
                x1, y1 = float(s["x1"]), float(s["y1"])
                x2, y2 = float(s["x2"]), float(s["y2"])
                if abs(y2 - y1) > 14.0:
                    continue
                lo, hi = min(x1, x2), max(x1, x2)
                slo, shi = self._stand_bounds(s)
                for bx in (slo, shi):
                    if lo + 1.0 <= bx <= hi - 1.0:
                        anchors[int(s["id"])].append((abs(bx - x1), bx,
                                                      (y1 + y2) / 2.0))

        # 1) 采样 + 段内行走边
        for s in md.footholds:
            fid = int(s["id"])
            x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
            L = math.hypot(x2 - x1, y2 - y1)
            n = max(1, int(math.ceil(L / self.step_len)))
            ts = [k * L / n for k in range(n + 1)]
            # 锚点插进采样序列；离已有采样点 <6px 就合并，避免重复节点
            for t, _ax, _ay in sorted(anchors.get(fid, [])):
                if all(abs(t - u) >= 6.0 for u in ts):
                    ts.append(t)
            ts.sort()
            ids = [self._add(x1 + (x2 - x1) * t / L, y1 + (y2 - y1) * t / L, fid)
                   for t in ts]
            # 记录每个采样点到所在段最近端点的距离，供落点内缩判据使用
            for t, i in zip(ts, ids):
                self.seglen[i] = L
                self.inset[i] = min(t, L - t)
                if fid in self.platform_bounds:
                    blo, bhi = self.platform_bounds[fid]
                    nx = float(self.nodes[i][0])
                    self.seglen[i] = max(L, bhi - blo)
                    self.inset[i] = max(0.0, min(nx - blo, bhi - nx))
            vertical = self._is_vertical_foothold(s)
            if vertical or not self._horizontal_continues(s, x1, y1):
                self._endpoint_nodes.add(ids[0])
            if vertical or not self._horizontal_continues(s, x2, y2):
                self._endpoint_nodes.add(ids[-1])
            # 竖直碰撞边保留采样节点（绳梯吸附/旧图节点数依赖它们），
            # 但绝不能连成 walk 坡面 —— 人物按方向键爬不上竖直墙。
            if not vertical:
                for a, b in zip(ids, ids[1:]):
                    if self.wall_req[a] > 0 or self.wall_req[b] > 0:
                        continue
                    c = math.hypot(self.nodes[b][0] - self.nodes[a][0],
                                   self.nodes[b][1] - self.nodes[a][1]) * WALK_COST
                    self._link(a, b, c, "walk", both=True)

        # 1a) 竖直墙碰撞半宽：靠墙的采样节点留作绳梯吸附，但不许走/跳落贴墙
        if self.body_half_w > 0:
            walls = []
            for v in md.footholds:
                if self._is_vertical_foothold(v):
                    walls.append((int(v.get("layer") or 0),
                                  (float(v["x1"]) + float(v["x2"])) / 2.0,
                                  min(float(v["y1"]), float(v["y2"])),
                                  max(float(v["y1"]), float(v["y2"]))))
            self._walls = walls
            for i, (x, y, fid) in enumerate(self.nodes):
                fh = md._by_id.get(int(fid)) or {}
                flayer = int(fh.get("layer") or 0)
                for wlayer, vx, vlo, vhi in walls:
                    if wlayer != flayer:
                        continue
                    if (vlo < y - 3.0 and y <= vhi + 5.0
                            and abs(x - vx) < self.body_half_w):
                        self.wall_req[i] = self.body_half_w
                        break
        # 撤回刚连的入墙 walk 边（节点仍保留给绳梯吸附）。但从贴墙节点
        # 朝平台内部离开墙的方向必须保留，否则起点若正好贴在墙前半宽边界，
        # A* 会把它当成孤立节点并选一个“原地横跳 80px”来脱困。
        original_walks = {
            i: [(j, e) for j, e in row.items() if e[1] == "walk"]
            for i, row in enumerate(self.edges)
        }
        for i, req in enumerate(self.wall_req):
            if req <= 0:
                continue
            for j in list(self.edges[i]):
                if self.edges[i][j][1] == "walk":
                    del self.edges[i][j]
            for j, e in enumerate(self.edges):
                if i in e and e[i][1] == "walk":
                    del e[i]
        if self.body_half_w > 0:
            for i, req in enumerate(self.wall_req):
                if req <= 0:
                    continue
                xi, yi, fid = self.nodes[i]
                layer = int((md._by_id.get(int(fid)) or {}).get("layer") or 0)
                same_layer = [vx for wl, vx, lo, hi in self._walls
                              if wl == layer and lo < yi - 3.0 and yi <= hi + 5.0]
                if not same_layer:
                    continue
                nearest_wall = min(same_layer, key=lambda vx: abs(xi - vx))
                base_dist = abs(xi - nearest_wall)
                for j, edge in original_walks.get(i, ()):
                    xj = self.nodes[j][0]
                    if abs(xj - nearest_wall) > base_dist + 1.0:
                        self._link(i, j, edge[0], "walk")

        # 1b) 标记姿态跳的精确落点节点（内缩按 SHAPE_LAND_INSET 放宽）
        for fid, xt in self._shape_land_pts:
            for k in self.by_fid.get(fid, ()):
                if abs(self.nodes[k][0] - xt) <= 2.0:
                    self._shape_land_ids.add(k)

        # 2) prev/next 相邻地面段端点接起来（连续地面）
        for s in md.footholds:
            nxt = int(s.get("next", 0))
            if not nxt or nxt not in md._by_id:
                continue
            t = md._by_id[nxt]
            if self._is_vertical_foothold(s) or self._is_vertical_foothold(t):
                continue
            ax, ay, bx, by = s["x2"], s["y2"], t["x1"], t["y1"]
            d = math.hypot(bx - ax, by - ay)
            if d > 60:
                continue
            A = self.by_fid.get(int(s["id"]), [])
            B = self.by_fid.get(nxt, [])
            if not A or not B:
                continue
            ia = min(A, key=lambda i: (self.nodes[i][0] - ax) ** 2
                     + (self.nodes[i][1] - ay) ** 2)
            ib = min(B, key=lambda i: (self.nodes[i][0] - bx) ** 2
                     + (self.nodes[i][1] - by) ** 2)
            if self.wall_req[ia] > 0 or self.wall_req[ib] > 0:
                continue
            self._link(ia, ib, max(1.0, d), "walk", both=True)

        # 3) 绳梯：两端吸附到地面，连双向 climb 边
        for kind, r in ([("rope", x) for x in md.ropes]
                        + [("ladder", x) for x in md.ladders]):
            x, ya, yb = r["x"], min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
            top = self._snap_ground(x, ya)
            bot = self._snap_ground(x, yb)
            if top is None or bot is None or top == bot:
                continue
            bot_y = self.nodes[bot][1]
            gap = bot_y - yb            # >0 = 绳梯底端悬在地面上方
            # 真机实测（2026-11-21）：绳底比脚底高 23px 时站着按上抓不到，
            # 旧阈值 36px 会把这种绳标成不用跳 → 执行器干按上不动 → 卡住
            # 检测抢在补跳前判死 → 重规划原地循环。阈值收紧到 6px，
            # 只要悬空就明确告诉执行器「要跳」。
            need_jump = gap > ROPE_GRAB_GAP
            cost = (yb - ya) * self.climb_cost + 20.0
            self._link(bot, top, cost, "climb", both=True)
            info = {"kind": kind, "x": x, "ya": ya, "yb": yb,
                    "top": top, "bot": bot, "gap": gap,
                    "need_jump": need_jump, "height": yb - ya}
            self.climbs.append(info)
            self.climb_edges.append((kind, x, ya, yb, top, bot))
            self._climb_by_ids[(bot, top)] = info
            self._climb_by_ids[(top, bot)] = info
            # 斜跳上绳边：同一高度带、离绳 x ≤ rope_jump_dx 的地面节点直接
            # 连向上的 climb（只连向上 —— 从绳顶下来仍应落在绳底正下方）。
            # 抓绳是独立的碰撞动作，不等于「斜跳落到绳底高度」：人物从相邻
            # 地面段离绳约 100px、绳底高出 65px 时也能侧跳抓住。不能只扫
            # 绳底同一 foothold，也不能套用普通斜跳的落点包络；只需保证
            # 地面高度接近、绳底在本次跳跃高度内，起跳距离由上升轨迹反推。
            if self.rope_jump_dx > 0:
                for nid, (nx, ny, _fid) in enumerate(self.nodes):
                    if nid in (bot, top):
                        continue
                    d = abs(nx - x)
                    if d > self.rope_jump_dx or d < 1.0:
                        continue
                    if abs(ny - bot_y) > CLIMB_TOLY:
                        continue
                    rise = ny - yb               # 绳底比该节点脚底高多少
                    if rise < 0:                 # 绳底在脚下：走绳底锚点即可
                        continue
                    if rise > self.jump_up - 8.0:
                        continue
                    launch_dx = self._rope_launch_dx(rise)
                    if d > launch_dx + ROPE_LAUNCH_GRAB_TOL:
                        continue
                    self._link(nid, top,
                               cost + ROPE_JUMP_COST + d * 0.2, "climb")
                    self._climb_by_ids[(nid, top)] = dict(
                        info, side_launch_dx=launch_dx)

        # 4) 跳 / 落：空间网格找候选，只在不同地面段之间连
        #    搜索框水平半径要罩住最大斜落漂移（drop_dx 开启时随高度缩放）
        _jump_rx = max(
            self.jump_dx,
            self.double_jump_dx if self.double_jump else 0.0,
        )
        _drop_rx = max(
            _jump_rx + 90,
            (self.drop_dx_limit(DROP_MAX) + 10.0
             if self.drop_dx is not None else DROP_DX + 10.0),
        )
        for i, (x, y, fid) in enumerate(self.nodes):
            for j in self._near(x, y, _drop_rx, max(self.jump_up, DROP_MAX)):
                if j == i:
                    continue
                x2, y2, fid2 = self.nodes[j]
                if fid2 == fid:
                    continue
                dx, dy = x2 - x, y2 - y          # dy>0 = 目标更低
                if dy < -self.jump_up or dy > DROP_MAX:
                    continue
                # 斜坡起跳限制：向下 >20° 的坡面不生成 jump 边（上坡不限）。
                jdir0 = (1 if dx > 0.5 else (-1 if dx < -0.5 else 0))
                if not self._slope_takeoff_ok(fid, jdir0):
                    continue
                # 落点必须离平台端点有内缩，否则角色跳到最边缘容易没站稳就掉下去。
                # 起跳点不受限（从平台边缘起跳是正常且必要的）。
                if not self._safe_landing(j):
                    continue
                mu = self.jump_min_up
                up = self.jump_up_for_link(dx)
                # 贴边起跳加软代价：A* 有内侧起跳点可替代时优先选，选不到
                # 也仍保留该边（硬禁会切断窄台爬升链，见 TAKEOFF_EDGE_COST）。
                pen = self._takeoff_penalty(i, dx)
                if dy < 0:                        # 往上跳：单向（低→高）
                    if self._jump_link_ok(dx, dy, up, mu):
                        self._link(i, j, math.hypot(dx, dy) + JUMP_COST
                                   + pen + self._long_jump_penalty(dx),
                                   "jump")
                    elif self._double_jump_link_ok(dx, dy):
                        self._link(
                            i, j,
                            math.hypot(dx, dy) + JUMP_COST
                            + DOUBLE_JUMP_COST + pen
                            + self._long_jump_penalty(dx),
                            "jump", double=True,
                        )
                elif dy <= 40:                    # 齐平/微下跳：跨小缝
                    # 普通单跳仍要求两个方向都可行，避免轻微下坡的单向边。
                    # 二段跳按当前方向判断：从左平台右缘跳到右平台内部是
                    # 合法单向边；反向会另从右侧节点连到左侧内部落点，不能
                    # 因为同一对节点的反向落点贴边，就把正向捷径一起删掉。
                    if (self._jump_link_ok(dx, dy, up, mu)
                            and self._jump_link_ok(-dx, -dy, up, mu)):
                        c = (math.hypot(dx, dy) + JUMP_COST + pen
                             + self._long_jump_penalty(dx))
                        self._link(i, j, c, "jump")
                        if self._safe_landing(i):
                            self._link(j, i, c, "jump")
                    elif self._double_jump_link_ok(dx, dy):
                        self._link(
                            i, j,
                            math.hypot(dx, dy) + JUMP_COST
                            + DOUBLE_JUMP_COST + pen
                            + self._long_jump_penalty(dx),
                            "jump", double=True,
                        )
                else:                             # 明显往下：落
                    # 斜落（walk-off 漂移）：端点走出去下落时按住方向键，
                    # 漂移上限随高度 sqrt 增长（drop_dx None = 恒定 DROP_DX）
                    lim = self.drop_dx_limit(dy)
                    # 下穿软平台：站平台中间按住 下+点跳 落到正下方，
                    # 不必走到端点；水平偏移很小（基本原地往下穿）
                    walkoff_ok = (i in self._endpoint_nodes
                                  and abs(dx) <= lim and dy <= DROP_MAX)
                    through_ok = (self.drop_through
                                  and abs(dx) <= DROP_THRU_DX
                                  and dy <= DROP_MAX)
                    if through_ok and self._down_jump_enabled:
                        through_ok = self._can_down_jump(x, fid, fid2)
                    if walkoff_ok or through_ok:
                        self._link(i, j,
                                   dy * 0.30 + abs(dx) * 0.5 + DROP_COST,
                                   "drop")

        # 5) 已验证的连续组合动作。它不是绕过 A* 的专用分支，而是图中
        # 真正有代价的有向边：从地面起点连到上层平台落点，A* 会和普通
        # walk/jump/climb/drop 路线一起比较，选总成本更低的一条。
        from .fast_route import iter_fast_route_edges
        for source, target, _step, cost in iter_fast_route_edges(
                getattr(md, "map_id", ""), self.nodes, self.climb_cost):
            self._link(source, target, cost, "fast_route")

        self.stats = {
            "nodes": len(self.nodes),
            "edges": sum(len(e) for e in self.edges),
            "climb": len(self.climbs),
            "ropes": len(md.ropes) + len(md.ladders),
            "step_len": self.step_len,
            "climb_cost": self.climb_cost,
            "jump_up": self.jump_up,
            "jump_up_dx": self.jump_up_dx,
            "jump_safety": self.jump_safety,
            "takeoff_inset": self.takeoff_inset,
            "jump_shape": self.jump_shape,
            "double_jump": self.double_jump,
            "double_jump_edges": len(self._double_jump_edges),
            "rope_jump_dx": self.rope_jump_dx,
            "drop_dx": self.drop_dx,
            "drop_through": self.drop_through,
            "down_jump": self._down_jump_enabled,
        }

    # ---- 目标 -----------------------------------------------------------
    def top_goal(self):
        """地图最顶端（y 最小的那片平台）的中心世界坐标，作为默认目标。"""
        ys = [(s["y1"] + s["y2"]) / 2.0 for s in self.md.footholds]
        ymin = min(ys)
        top = [s for s in self.md.footholds
               if abs((s["y1"] + s["y2"]) / 2.0 - ymin) < 60]
        gx = sum((s["x1"] + s["x2"]) / 2.0 for s in top) / len(top)
        return (gx, ymin)

    def reach(self, start_xy, goal_xy=None):
        """从 start 沿现有边洪泛，返回可达性诊断（A* 不可达时定位原因用）。

        A* 只会说 None，不会说为什么。洪泛 O(V+E) 一次就能回答：
        起点有没有落在节点上（snap 偏大 = 中心→脚底 anchor_dy 或定位偏了）、
        可达节点占比、可达集合最高爬到哪、离目标还差多少。
        """
        target = self.top_goal() if goal_xy is None else goal_xy
        raw_start = self.nearest(*start_xy)
        s = self._path_start_node(start_xy, goal_xy=target)
        sx, sy, _ = self.nodes[raw_start]
        g = self.nearest(*target)
        seen = {s}
        stack = [s]
        while stack:
            i = stack.pop()
            for j in self.edges[i]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if seen:
            best = min(seen, key=lambda i: self.nodes[i][1])
            fx, fy, _ = self.nodes[g]
            fr = min(seen, key=lambda i: math.hypot(self.nodes[i][0] - fx,
                                                    self.nodes[i][1] - fy))
            frontier = (self.nodes[fr][0], self.nodes[fr][1])
            best_y = self.nodes[best][1]
        else:
            frontier, best_y = None, 0.0
        return {
            "start_node": s, "goal_node": g, "goal_reachable": g in seen,
            "reachable": len(seen), "total": len(self.nodes),
            "snap": math.hypot(sx - start_xy[0], sy - start_xy[1]),
            "best_y": best_y, "goal_y": self.nodes[g][1],
            "frontier": frontier,
        }

    # ---- A* --------------------------------------------------------------
    def nearest(self, wx, wy):
        cand = self._near(wx, wy, CELL * 4, CELL * 4)
        if not cand:
            cand = range(len(self.nodes))
        # 顶着竖墙的采样点只留给绳梯锚点/诊断，人物中心不能站在那。
        # 若地面定位漂到墙里几像素，旧实现会吸附到该墙节点，随后规划出的
        # 第一跳从“物理上站不到”的位置起跳，执行器便一路顶墙重规划。
        standable = [i for i in cand if i in self._standable_set]
        if standable:
            cand = standable
        elif self._standable_nodes:
            # 点击正好压在竖直碰撞边上时，附近候选可能全是不可站节点。
            # 回退到全图可站节点，避免把这种点直接判成不可达。
            cand = self._standable_nodes
        return min(cand, key=lambda i: (self.nodes[i][0] - wx) ** 2
                   + (self.nodes[i][1] - wy) ** 2 * 1.2)

    def on_rope(self, wx, wy):
        """判定 (wx, wy) 是否正在某根绳/梯上（x 对齐且 y 在绳身中间）。

        不能用 self.climbs：只有两端都成功吸附到地面、建了图边的绳才
        会出现在那里，很多悬空绳会被漏掉。这里直接用原始 md 数据。
        排除两端附近，避免站在绳底/绳顶地面时误判成还在绳上。
        返回 {x, ya, yb, kind}。
        """
        best = None
        bd = float("inf")
        for kind, rows in (("rope", self.md.ropes),
                           ("ladder", self.md.ladders)):
            for r in rows:
                x, ya, yb = r["x"], min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
                d = abs(wx - x)
                if d > ROPE_GRAB_DX or d >= bd:
                    continue
                if not (ya - 5.0 < wy < yb - 12):
                    continue
                # 已经站上顶端平台（脚底落在地面线上）就不算还在梯上；
                # 离平台线几 px 以下、x 贴梯 = 挂在梯顶，必须继续按上翻上去。
                g = self.md.ground_at(wx, wy, tol=20.0)
                if g is not None and abs(float(g[1]) - wy) <= 4.0:
                    continue
                bd, best = d, {"x": x, "ya": ya, "yb": yb, "kind": kind}
        return best

    def _rope_exit_y(self, rope, start_y, goal_xy=None):
        """绳上起步时，按目标所在方向选择先离开绳子的上端或下端。"""
        if goal_xy is not None:
            try:
                goal_y = float(goal_xy[1])
                ya, yb = float(rope["ya"]), float(rope["yb"])
                return ya if abs(goal_y - ya) <= abs(goal_y - yb) else yb
            except (KeyError, TypeError, ValueError, IndexError):
                pass
        # 没有目标时保留旧行为：靠近绳顶先上平台，其余先下到绳底。
        return (float(rope["ya"]) if float(start_y) <= float(rope["ya"]) + 15.0
                else float(rope["yb"]))

    def _path_start_node(self, start_xy, goal_xy=None):
        """解析 A* 起点；在绳上时从目标方向对应的绳端地面起步。"""
        s = self.nearest(*start_xy)
        rope = self.on_rope(*start_xy)
        if rope is not None:
            exit_y = self._rope_exit_y(
                rope, float(start_xy[1]), goal_xy=goal_xy)
            s = self.nearest(rope["x"], exit_y)
        return s

    def _astar_nodes(self, s, g):
        """两个图节点之间的 A*，返回 (node_ids, actions, total_cost)。"""
        if s == g:
            return [s], [], 0.0
        gx, gy, _ = self.nodes[g]

        def heur(i):
            x, y, _ = self.nodes[i]
            return math.hypot(x - gx, y - gy) * 0.85

        dist = {s: 0.0}
        prev = {}
        pq = [(heur(s), 0.0, s)]
        seen = set()
        while pq:
            _, d, i = heapq.heappop(pq)
            if i in seen:
                continue
            seen.add(i)
            if i == g:
                break
            for j, (c, act) in self.edges[i].items():
                nd = d + c
                if nd < dist.get(j, float("inf")):
                    dist[j] = nd
                    prev[j] = (i, act)
                    heapq.heappush(pq, (nd + heur(j), nd, j))
        if g not in dist:
            return None, None, float("inf")
        ids, acts = [g], []
        cur = g
        while cur != s:
            p, act = prev[cur]
            acts.append(act)
            ids.append(p)
            cur = p
        ids.reverse(); acts.reverse()
        return ids, acts, dist[g]

    def path(self, start_xy, goal_xy):
        """A*。返回 (node_ids, actions, total_cost)；不可达返回 (None,None,inf)。"""
        s = self._path_start_node(start_xy, goal_xy=goal_xy)
        g = self.nearest(*goal_xy)
        return self._astar_nodes(s, g)

    def edge_recovery(self, position, margin=60.0):
        """人物被惯性带出图网时，返回 (向内方向, 安全图节点坐标)。

        小地图黄点在角色走出画面后仍会贴着 HUD 边缘移动；此时坐标可能已经
        超过导航节点范围。单靠最近节点可能把人物继续吸向外侧，所以先选一个
        明确位于图网内部的节点作为临时目标。落在正常图网范围时返回 None。
        """
        try:
            x, y = float(position[0]), float(position[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not self.nodes:
            return None
        xs = [float(n[0]) for n in self.nodes]
        lo, hi = min(xs), max(xs)
        edge_margin = max(1.0, float(margin))
        if lo + edge_margin <= x <= hi - edge_margin:
            return None
        direction = 1 if x < lo + edge_margin else -1
        inside = []
        for node in self.nodes:
            nx, ny = float(node[0]), float(node[1])
            if ((direction > 0 and nx >= lo + edge_margin)
                    or (direction < 0 and nx <= hi - edge_margin)):
                # 优先保持当前高度所在的路线；横向选离边缘最近的安全节点。
                inside.append((abs(ny - y) * 3.0 + abs(nx - x), nx, ny))
        if not inside:
            return None
        _score, nx, ny = min(inside)
        return direction, (nx, ny)

    def fast_route(self, start_xy, goal_xy):
        """返回地图内已验证的连续组合路线；未命中时回退普通 A*。"""
        from .fast_route import build_fast_route_step
        step = build_fast_route_step(getattr(self.md, "map_id", ""),
                                     start_xy, goal_xy)
        return [step] if step is not None else []

    def partial_path(self, start_xy, goal_xy):
        """规划到可达区域里最接近目标的节点，返回不可达区间。

        右键“规划路线”需要同时展示已能到达的部分和真正断开的部分。
        完整可达时 blocked 为 None；不可达时 blocked 是从最远可达节点
        指向点击目标的红色区间。
        """
        s = self._path_start_node(start_xy, goal_xy=goal_xy)
        g = self.nearest(*goal_xy)
        seen = {s}
        stack = [s]
        while stack:
            i = stack.pop()
            for j in self.edges[i]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if g in seen:
            ids, acts, cost = self._astar_nodes(s, g)
            return ids, acts, cost, None

        gx, gy, _ = self.nodes[g]
        frontier = min(
            seen,
            key=lambda i: math.hypot(self.nodes[i][0] - gx,
                                     self.nodes[i][1] - gy),
        )
        ids, acts, cost = self._astar_nodes(s, frontier)
        if ids is None:
            ids, acts, cost = [s], [], 0.0
            frontier = s
        fx, fy, _ = self.nodes[frontier]
        blocked = {"from": [round(fx, 1), round(fy, 1)],
                   "to": [round(float(goal_xy[0]), 1),
                          round(float(goal_xy[1]), 1)]}
        return ids, acts, cost, blocked

    # ---- 结构化步骤（给执行器消费） --------------------------------------
    def steps(self, ids, acts, start_xy=None, goal_xy=None,
              continuous=False):
        """把 A* 结果压成执行器要的 step 列表；顺手丢掉零长度的接缝 walk。

        每个 step: {action, from, to, dx, dy, ...}
          walk : dir (-1/0/1)
          jump : dir, feasible（一定为 True，规划器只连可行边），
                 air_jumps=1/2（2 表示离地后还要再点一次跳）
          drop : dir
          climb: rope_x, rope(ya,yb), climb_dir(up/down), need_jump, height
        """
        out = []
        # 起点在绳上时，先从目标所在方向对应的绳端离开；A* 的起点节点
        # 也是这个绳端，随后才能接着执行地面路线。
        if start_xy is not None:
            rope = self.on_rope(*start_xy)
            if rope is not None:
                sy = float(start_xy[1])
                dest_y = self._rope_exit_y(rope, sy, goal_xy=goal_xy)
                out.append({
                    "action": "climb",
                    "from": [round(float(start_xy[0]), 1),
                             round(sy, 1)],
                    "to": [round(rope["x"], 1), round(dest_y, 1)],
                    "dx": 0.0,
                    "dy": round(dest_y - sy, 1),
                    "dir": 0,
                    "rope_x": rope["x"],
                    "rope": [rope["ya"], rope["yb"]],
                    "climb_dir": "up" if dest_y < sy else "down",
                    "need_jump": False,
                    "height": abs(dest_y - sy),
                })
        for k, act in enumerate(acts or []):
            a, b = self.nodes[ids[k]], self.nodes[ids[k + 1]]
            fx, fy = a[0], a[1]
            tx, ty = b[0], b[1]
            dx, dy = tx - fx, ty - fy
            if act == "fast_route":
                from .fast_route import build_fast_route_step
                step_from = (start_xy if k == 0 and start_xy is not None
                             else (fx, fy))
                step_goal = (goal_xy if goal_xy is not None
                             else (tx, ty))
                route_step = build_fast_route_step(
                    getattr(self.md, "map_id", ""), step_from, step_goal)
                if route_step is not None:
                    out.append(route_step)
                continue
            if abs(dx) < 0.5 and abs(dy) < 0.5:
                continue                       # prev/next 接缝的零位移步，跳过
            st = {"action": act,
                  "from": [round(fx, 1), round(fy, 1)],
                  "to": [round(tx, 1), round(ty, 1)],
                  "dx": round(dx, 1), "dy": round(dy, 1),
                  "dir": 1 if dx > 0.5 else (-1 if dx < -0.5 else 0)}
            # 平台边缘 x 范围（起点所在 foothold 段）：执行层据此判断
            # 「人离行走方向侧边缘还有多远」，贴近边缘时自动降速微调，
            # 别全速冲过去 + 松键惯性滑出边缘掉落（真机 2026-11-22）。
            # 写进 step 本身而不是靠 Pilot 的 plan[i+1] —— 巡航分段会把
            # jump 步切到另一段、单步页一次只塞一步，那种上下文判断全失效。
            fid = a[2]
            st["fid"] = fid
            bounds = self.platform_bounds.get(fid)
            if bounds is not None:
                edge_lo, edge_hi = bounds
            else:
                _xs = [self.nodes[j][0] for j in self.by_fid.get(fid, ())]
                edge_lo = min(_xs) if _xs else fx
                edge_hi = max(_xs) if _xs else fx
            st["edge_lo"] = round(edge_lo, 1)
            st["edge_hi"] = round(edge_hi, 1)
            if act == "climb":
                info = self._climb_by_ids.get((ids[k], ids[k + 1]), {})
                st.update({
                    "rope_x": info.get("x", (fx + tx) / 2),
                    "rope": [info.get("ya"), info.get("yb")],
                    "climb_dir": "up" if dy < 0 else "down",
                    "need_jump": bool(info.get("need_jump")) if dy < 0 else False,
                    "height": info.get("height", abs(dy)),
                    "side_launch_dx": info.get("side_launch_dx", 0.0),
                })
            elif act == "jump":
                is_double = (ids[k], ids[k + 1]) in self._double_jump_edges
                st["air_jumps"] = 2 if is_double else 1
                if is_double:
                    st["feasible"] = self._double_jump_link_ok(dx, dy)
                    st["dx_max"] = round(double_jump_dx_limit(
                        dy, self.jump_up, self.double_jump_dx), 1)
                else:
                    up = self.jump_up_for_link(dx)
                    shape_eff = (self.jump_shape
                                 and jump_shape_strict(dx, dy) is not None)
                    st["feasible"] = jump_feasible(
                        dx, dy, up=up, dxmax=self.jump_dx,
                        min_up=self.jump_min_up, shape=shape_eff,
                        air_speed=self.jump_air_speed,
                        airtime=self.jump_airtime)
                    st["dx_max"] = round(jump_dx_limit(
                        dy, up, self.jump_dx, self.jump_min_up, dx=dx,
                        shape=shape_eff, air_speed=self.jump_air_speed,
                        airtime=self.jump_airtime), 1)
                # 起跳点离所在平台端点多远；< takeoff_inset = 「危险贴边跳」。
                # 写进 step 本身，执行层（巡航分段/单步页）据此禁止快续、
                # 强制松键站稳后再起跳 —— 脚下 0px 余量时带着惯性进 jump
                # 步就会直接滑出边缘掉下去（真机 2026-11-22）。
                st["takeoff_inset"] = round(self.inset[ids[k]], 1)
                st["takeoff_edge"] = bool(self.takeoff_inset > 0
                                          and self.inset[ids[k]]
                                          < self.takeoff_inset)
                # 墙前起跳必须站到墙前半宽边界，差几 px 提前跳就会撞墙/够不到落点
                tx, ty, _ = self.nodes[ids[k]]
                fid_k = self.nodes[ids[k]][2]
                fh_k = self.md._by_id.get(int(fid_k)) or {}
                layer_k = int(fh_k.get("layer") or 0)
                st["takeoff_wall"] = bool(self.body_half_w > 0 and any(
                    wlayer == layer_k
                    and vlo < ty - 3.0 and ty <= vhi + 5.0
                    and abs(tx - vx) <= self.body_half_w + 2.0
                    for wlayer, vx, vlo, vhi in self._walls))
            if act == "drop":
                # 从非端点节点落下 = 下穿软平台（按住下+点跳），执行器据此
                # 选「原地按住下再点跳」而不是「走出去」
                st["through"] = ids[k] not in self._endpoint_nodes
                if not st["through"]:
                    # 端点下落在物理上分两段：先朝**开放边缘**走出平台，
                    # 离地后才改成朝落点方向空中漂移。旧 step 只写目标方向，
                    # 左边缘向右落时会一直沿平台走，右边缘向左落同样永远
                    # 不掉下去。edge_dir 与 air_dir 分开后，执行器才能先
                    # 离开平台再反推。
                    lo = float(st.get("edge_lo", fx))
                    hi = float(st.get("edge_hi", fx))
                    st["edge_dir"] = (-1 if abs(fx - lo) <= abs(hi - fx) else 1)
                    st["air_dir"] = (1 if dx > 0.5
                                     else (-1 if dx < -0.5 else 0))
                    st["dir"] = st["edge_dir"]
            if act in ("jump", "drop"):
                # 落点离平台端点多远：< land_inset 就是不稳妥（页面会标红）
                st["land_inset"] = round(self.inset[ids[k + 1]], 1)
                st["land_safe"] = self._safe_landing(ids[k + 1])
            out.append(st)

        # 起点不总在 30/40px 采样节点上。A* 会把起点吸附到最近节点，但执行层
        # 仍从真实脚底坐标起步；直接执行第一条 jump 会出现「计划按 366 起跳、
        # 实际从 356 起跳」的 dx 放大（真机因此卡进 jump-gate 重规划死循环）。
        # 起点与首节点同属一段连续地面时，先补一条走到首节点的 walk，再执行
        # 原始动作。该步后紧接 jump，会被自动标成 to_jump 并交给精定位执行。
        if (start_xy is not None and out
                and out[0]["action"] == "jump"):
            sx, sy = float(start_xy[0]), float(start_xy[1])
            fx, fy = (float(out[0]["from"][0]),
                      float(out[0]["from"][1]))
            if abs(sx - fx) > 0.5 or abs(sy - fy) > 0.5:
                hit0 = self.md.ground_at(sx, sy, tol=45.0)
                hit1 = self.md.ground_at(fx, fy, tol=15.0)
                if hit0 is not None and hit1 is not None:
                    ground_continuous = True
                    for k in range(1, 5):
                        p = k / 4.0
                        px = sx + (fx - sx) * p
                        py = float(hit0[1]) + (float(hit1[1]) - float(hit0[1])) * p
                        hit = self.md.ground_at(px, py, tol=10.0)
                        if hit is None or abs(float(hit[1]) - py) > 6.0:
                            ground_continuous = False
                            break
                    if ground_continuous:
                        fid = int(hit0[0]["id"])
                        bounds = self.platform_bounds.get(fid)
                        if bounds is None:
                            bounds = sorted((float(hit0[0]["x1"]),
                                             float(hit0[0]["x2"])))
                        wdx = fx - sx
                        out.insert(0, {
                            "action": "walk",
                            "from": [round(sx, 1), round(sy, 1)],
                            "to": [round(fx, 1), round(fy, 1)],
                            "dx": round(wdx, 1),
                            "dy": round(fy - sy, 1),
                            "dir": (1 if wdx > 0.5
                                    else (-1 if wdx < -0.5 else 0)),
                            "fid": fid,
                            "edge_lo": round(float(bounds[0]), 1),
                            "edge_hi": round(float(bounds[1]), 1),
                        })
        # 「跳板接近步」标记：完整路线里下一步是 jump 的 walk 步。写进 step
        # 自身，执行层即使被巡航分段截断（seg 里只剩 walk）也能识别，
        # 才知道这一步要收紧到达、贴边降速、绝不越线冲过去。
        # 贴边跳起跳点内移（规划层，2026-11-22 第二次掉落事故）：执行层的
        # 10px 内移只改起跳判定，walk 步仍把人送到端点最后 1px 上「松键
        # 站稳」——站稳等待期间一点定位抖动/惯性就滑出边缘掉落。这里把
        # 前置 walk 的停稳点和 jump 的起跳点一起**沿 foothold 线段**向平台
        # 内侧挪到 takeoff_inset 安全余量；斜坡段同步插值 y，否则只改 x
        # 会把起跳点挪到半空、还生成「dx=0 但 dy≠0」的假 walk 步。
        # 短跳（dx≤JUMP_SHORT_DX）额外把目标余量抬到 JUMP_SHORT_INSET：
        # 平台间距离不远时不该贴边极限起跳，早点跳、稳一点（用户 2026-11-22）。
        for k, st in enumerate(out):
            if st["action"] != "jump":
                continue
            if st.get("air_jumps", 1) > 1:
                continue
            jdir = st.get("dir", 0)
            if jdir == 0 or abs(st.get("dx", 0.0)) > JUMP_SHORT_DX:
                continue
            want_inset = max(self.takeoff_inset, JUMP_SHORT_INSET)
            if want_inset <= st.get("takeoff_inset", 0.0):
                continue
            prev = out[k - 1] if k > 0 else None
            if (prev is None or prev.get("action") != "walk"
                    or prev.get("to") != st["from"]):
                continue
            seg = self.by_fid.get(st.get("fid"), ())
            if len(seg) < 2:
                continue
            e0, e1 = self.nodes[seg[0]], self.nodes[seg[-1]]
            x0, y0 = e0[0], e0[1]
            x1, y1 = e1[0], e1[1]
            if x1 < x0:
                x0, y0, x1, y1 = x1, y1, x0, y0
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 1.0:
                continue
            ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
            # 想移到 JUMP_SHORT_INSET，但如果整段内移会让跳跃超能力上限，
            # 就往回找“仍可行的最大内移”；不能像以前那样整段失败后完全
            # 放弃，把角色留在端点上。
            t_from = ((prev["from"][0] - x0) * ux
                      + (prev["from"][1] - y0) * uy)
            # 旧 takeoff_inset 兜底仍用执行器宽容差；只有往 30px 额外外推
            # 的新候选才必须保持规划层的严格姿态。
            relax_strict = st.get("takeoff_inset", 0.0) < self.takeoff_inset
            want_t = (seg_len - want_inset if jdir > 0 else want_inset)
            lo_t, hi_t = ((want_t, t_from - 0.5) if jdir > 0
                          else (t_from + 0.5, want_t))
            if (jdir > 0 and lo_t > hi_t) or (jdir < 0 and lo_t > hi_t):
                continue
            t_step = 0.5 if jdir > 0 else -0.5
            t_new = None
            cand = lo_t
            while ((cand <= hi_t + 1e-9) if jdir > 0
                   else (cand >= hi_t - 1e-9)):
                cx, cy = x0 + cand * ux, y0 + cand * uy
                cd = st["to"][0] - cx
                cyd = st["to"][1] - cy
                cup = self.jump_up_for_link(cd)
                if ((relax_strict or jump_shape_strict(cd, cyd) is not None)
                        and jump_feasible(cd, cyd, up=cup,
                                          dxmax=self.jump_dx,
                                          min_up=self.jump_min_up,
                                          shape=self.jump_shape,
                                          air_speed=self.jump_air_speed,
                                          airtime=self.jump_airtime)):
                    t_new = cand
                    break
                cand += t_step
            if t_new is None:
                continue
            nx, ny = x0 + t_new * ux, y0 + t_new * uy
            pf = prev["from"]
            ndx = st["to"][0] - nx
            ndy = st["to"][1] - ny
            up = self.jump_up_for_link(ndx)
            if ((not relax_strict and jump_shape_strict(ndx, ndy) is None)
                    or not jump_feasible(ndx, ndy, up=up,
                                         dxmax=self.jump_dx,
                                         min_up=self.jump_min_up,
                                         shape=self.jump_shape,
                                         air_speed=self.jump_air_speed,
                                         airtime=self.jump_airtime)):
                continue
            st["from"] = [round(nx, 1), round(ny, 1)]
            st["dx"] = round(ndx, 1)
            st["dy"] = round(ndy, 1)
            st["dir"] = 1 if ndx > 0.5 else (-1 if ndx < -0.5 else 0)
            st["feasible"] = True
            st["dx_max"] = round(jump_dx_limit(ndy, up, self.jump_dx,
                                               self.jump_min_up, dx=ndx,
                                               shape=self.jump_shape,
                                               air_speed=self.jump_air_speed,
                                               airtime=self.jump_airtime), 1)
            # 余量按「起跳方向那侧的平台端点」算：短斜坡另一端点很近
            # 并不会让人从跳向那侧滑出去，误标贴边会触发执行层再内移
            # 10px（又把起跳点挪离坡面）。
            new_inset = ((seg_len - t_new) if jdir > 0 else t_new)
            st["takeoff_inset"] = round(new_inset, 1)
            st["takeoff_edge"] = bool(new_inset < self.takeoff_inset)
            prev["to"] = [round(nx, 1), round(ny, 1)]
            prev["dx"] = round(nx - prev["from"][0], 1)
            prev["dy"] = round(ny - prev["from"][1], 1)
            prev["dir"] = (1 if prev["dx"] > 0.5
                           else (-1 if prev["dx"] < -0.5 else 0))

        # 点击目标不必正好落在 40px 网格节点上。A* 仍用最近节点搜路，但最后
        # 补/改一小段“精确落点 walk”，执行器用低频点按收尾。否则最后一步会
        # 沿用普通 walk 的 14px 到达余量，人物稳定停在点击点外 10~30px；
        # 当起点和终点吸附成同一节点时，旧实现甚至返回空计划直接报不可达。
        if goal_xy is not None:
            gx, gy = float(goal_xy[0]), float(goal_xy[1])
            if out:
                last_pt = out[-1]["to"]
            elif start_xy is not None:
                last_pt = (float(start_xy[0]), float(start_xy[1]))
            elif ids:
                last_pt = self.nodes[ids[-1]][:2]
            else:
                last_pt = None
            if last_pt is not None:
                lx, ly = float(last_pt[0]), float(last_pt[1])
                gdx, gdy = gx - lx, gy - ly
                max_tail = max(self.step_len * 1.75, 70.0)
                if abs(gdy) <= 8.0 and abs(gdx) <= max_tail:
                    # 必须整段都能在点击目标所在高度上找到连续地面，不能凭
                    # 相同 y 跨过一条 20px 的坑硬走。
                    samples = (lx + gdx * k / 4.0 for k in (1, 2, 3, 4))
                    ground_continuous = True
                    for sx in samples:
                        hit = self.md.ground_at(sx, (ly + gy) / 2.0, tol=10.0)
                        if hit is None or abs(float(hit[1]) - gy) > 5.0:
                            ground_continuous = False
                            break
                    if ground_continuous:
                        if (out and out[-1]["action"] == "walk"
                                and abs(float(out[-1]["to"][1]) - gy) <= 5.0):
                            st = out[-1]
                            st["to"] = [round(gx, 1), round(gy, 1)]
                            st["dx"] = round(gx - st["from"][0], 1)
                            st["dy"] = round(gy - st["from"][1], 1)
                            st["dir"] = (1 if st["dx"] > 0.5
                                          else (-1 if st["dx"] < -0.5 else 0))
                            st["precise"] = True
                        elif abs(gdx) > 0.5 or abs(gdy) > 0.5:
                            hit = self.md.ground_at(gx, gy, tol=10.0)
                            fid = int(hit[0]["id"]) if hit else None
                            bounds = (self.platform_bounds.get(fid)
                                      if fid is not None else None)
                            xs = ([self.nodes[j][0]
                                   for j in self.by_fid.get(fid, ())]
                                  if fid is not None else [])
                            elo = bounds[0] if bounds else (min(xs) if xs else gx)
                            ehi = bounds[1] if bounds else (max(xs) if xs else gx)
                            out.append({
                                "action": "walk",
                                "from": [round(lx, 1), round(ly, 1)],
                                "to": [round(gx, 1), round(gy, 1)],
                                "dx": round(gdx, 1), "dy": round(gdy, 1),
                                "dir": 1 if gdx > 0.5 else (-1 if gdx < -0.5 else 0),
                                "fid": fid,
                                "edge_lo": round(float(elo), 1),
                                "edge_hi": round(float(ehi), 1),
                                "precise": True,
                            })
        for k, st in enumerate(out):
            st["to_jump"] = (k + 1 < len(out)
                             and out[k + 1]["action"] == "jump")
            st["to_jump_up"] = bool(
                st["to_jump"]
                and float(out[k + 1]["to"][1]) < float(out[k + 1]["from"][1])
            )
            st["to_climb"] = (k + 1 < len(out)
                              and out[k + 1]["action"] == "climb")
            st["to_drop"] = bool(
                k + 1 < len(out)
                and out[k + 1]["action"] == "drop"
                and out[k + 1].get("through")
            )
        if continuous and out:
            first = out[0]
            last = out[-1]
            dx = float(last["to"][0]) - float(first["from"][0])
            dy = float(last["to"][1]) - float(first["from"][1])
            return [{
                "action": "continuous_route",
                "from": list(first["from"]),
                "to": list(last["to"]),
                "dx": round(dx, 1), "dy": round(dy, 1),
                "dir": 1 if dx > 0.5 else (-1 if dx < -0.5 else 0),
                "steps": out,
                "verified": any(st.get("action") == "fast_route"
                                for st in out),
            }]
        return out

    def describe(self, ids, acts):
        """兼容旧接口：节点+动作压成可读步骤。"""
        if not ids:
            return []
        out = []
        for k, act in enumerate(acts or []):
            a, b = self.nodes[ids[k]], self.nodes[ids[k + 1]]
            row = {"action": act, "from": (round(a[0]), round(a[1])),
                   "to": (round(b[0]), round(b[1])),
                   "dx": round(b[0] - a[0]), "dy": round(b[1] - a[1])}
            if (ids[k], ids[k + 1]) in self._double_jump_edges:
                row["air_jumps"] = 2
            out.append(row)
        return out

    def path_ok(self, ids, acts):
        """复核一条路径里每个 jump 是否都在物理包络内。"""
        for k, act in enumerate(acts or []):
            if act != "jump":
                continue
            a, b = self.nodes[ids[k]], self.nodes[ids[k + 1]]
            dx, dy = b[0] - a[0], b[1] - a[1]
            if (ids[k], ids[k + 1]) in self._double_jump_edges:
                if not self._double_jump_link_ok(dx, dy):
                    return False
                continue
            shape_eff = (self.jump_shape
                         and jump_shape_strict(dx, dy) is not None)
            if (not self.link_shape_ok(dx, dy)
                    or not jump_feasible(dx, dy,
                                 up=self.jump_up_for_link(dx),
                                 dxmax=self.jump_dx, min_up=self.jump_min_up,
                                 shape=shape_eff,
                                 air_speed=self.jump_air_speed,
                                 airtime=self.jump_airtime)):
                return False
        return True
