# -*- coding: utf-8 -*-
"""离线运动学模拟器：吃和真机一样的按键事件，产出 player_world 供闭环自测。

用途（用户去睡觉、没法盯真机时用它自己测试）：
  - SimWorld 实现 sender(name, down) 接口，直接塞给 Pilot；它按住/松开键，
    按与规划器**独立**的抛物线可达性模型驱动人物：地面走、绳梯爬、起跳落到
    可行平台、走出边缘下落。
  - driver.AutoRunner 把 SimWorld 当「假游戏」跑完整条 定位→规划→执行→反馈
    链路，验证能一路爬到地图顶端、卡住会重规划、失焦会松键。

诚实边界：这是**约束级**运动学模型，不是像素级游戏物理。它证明的是控制软件
（规划/按键时序/闭环/重规划/安全）自洽且收敛；真实游戏里的手感、跳跃精确落点、
绳梯抓取判定，仍要靠 tools/nav_autorun.py 连真机（管理员 + 窗口前台）实测校准。
模拟器刻意用「抛物线」判可达，规划器用「椭圆包络」，两者互为独立校验。

坐标：世界 x 向右、y 向下；人物脚底即 player_world。
"""
from __future__ import annotations

import math

from .mapdata import MapData

# 模拟器物理常数（刻意与 navgraph 的椭圆参数不同，避免"自己验自己"）
WALK = 190.0        # 地面水平速度 px/s
CLIMB = 165.0       # 绳梯竖直速度 px/s
GRAV = 1400.0       # 重力 px/s²
V0 = 648.0          # 起跳初速 → 最大高度 ≈ V0²/(2g) ≈ 150px
AIR_SPEED = 205.0   # 空中水平速度 px/s
HMAX = V0 * V0 / (2 * GRAV)
ALIGN = 18.0        # 绳梯 x 对齐容差
REACH = 40.0        # 站在地面能直接抓住绳梯底端的最大落差
GROUND_TOL = 70.0   # 走路时脚下地面 y 的搜索容差


def sim_reachable(dx, dy):
    """抛物线模型：一次跳跃能否到达相对位移 (dx,dy)。

    与 navgraph.jump_feasible（椭圆包络）独立。上升 rise 时，人物在下降段
    t=(V0+sqrt(V0²-2g·rise))/g 才落到该高度，这期间最多水平飞 AIR_SPEED·t。
    实测该模型在 rise∈[0,120] 上比椭圆宽松，因此规划器认可的跳，模拟器都能落。
    """
    rise = max(0.0, -dy)
    if rise > HMAX:
        return False
    disc = V0 * V0 - 2 * GRAV * rise
    t = (V0 + math.sqrt(max(0.0, disc))) / GRAV
    if dy > 0:                       # 往下跳：多一段下落时间，飞得更远
        t += math.sqrt(2 * dy / GRAV)
    return abs(dx) <= AIR_SPEED * t + 14.0


class SimWorld:
    """一台假的冒险岛。sender 接口 + advance(dt) + player_world()。"""

    def __init__(self, md_or_id=102000000, start=(2265.0, 1935.0), noise=0.0,
                 anchor_dy=0.0):
        """start 是「脚底」坐标（与 NavGraph 节点同一系）。

        anchor_dy：模拟真实流水线里 player_world 是「人物中心/小地图黄点」而非
        脚底这件事 —— 实测黄点比脚底高约 96px。内部物理全用脚底坐标，
        player_world() 返回 (x, y - anchor_dy) 给上层，配合 AutoRunner 的
        anchor_dy 还原成脚底，闭环就与真机完全同构。0 = 纯几何仿真。
        """
        self.md = md_or_id if isinstance(md_or_id, MapData) else MapData(md_or_id)
        self.x, self.y = float(start[0]), float(start[1])
        self.noise = float(noise)
        self.anchor_dy = float(anchor_dy)
        self._keys = set()
        self._prev_jump = False
        self.mode = "ground"         # ground / rope / air
        self.rope = None
        self.air = None              # (target_x, target_y, t, T)
        self.events = []             # 记录 (t, name, down)，便于断言按键时序
        self.t = 0.0
        self._rng = 0
        # 起手先把人物吸到最近地面，避免从空中开始
        g = self._ground(self.x, self.y)
        if g:
            self.y = g[1]

    # ---- sender 接口 ----------------------------------------------------
    def __call__(self, name, down):
        self.events.append((round(self.t, 3), name, bool(down)))
        if down:
            self._keys.add(name)
        else:
            self._keys.discard(name)

    @property
    def held(self):
        return set(self._keys)

    def player_world(self):
        # 脚底 → 人物中心（小地图黄点）：y 减 anchor_dy
        cx, cy = self.x, self.y - self.anchor_dy
        if self.noise <= 0:
            return (cx, cy)
        # 确定性伪噪声（不用 random，测试可复现）
        self._rng += 1
        a = math.sin(self._rng * 12.9898) * 43758.5453
        b = math.sin(self._rng * 78.233) * 12345.6789
        return (cx + (a - math.floor(a) - 0.5) * 2 * self.noise,
                cy + (b - math.floor(b) - 0.5) * 2 * self.noise)

    def feet(self):
        """调试/验收用：真实的脚底坐标（图节点同系）。"""
        return (self.x, self.y)

    # ---- 地面/绳梯查询 --------------------------------------------------
    def _ground(self, x, wy):
        """返回 (seg, 站立y)：x 处、y 最接近 wy 的可站立地面。"""
        best, gap = None, GROUND_TOL
        for s in self.md.footholds:
            y = self.md.seg_y_at(s, x)
            if y is None:
                continue
            d = abs(y - wy)
            if d < gap:
                best, gap = (s, y), d
        return best

    def _rope_near(self, x):
        best, gap = None, ALIGN
        for r in list(self.md.ropes) + list(self.md.ladders):
            d = abs(r["x"] - x)
            if d < gap:
                best, gap = r, d
        return best

    def _ground_points(self):
        """所有地面段上按 16px 采样的落脚点（给跳跃落点搜索）。"""
        pts = []
        for s in self.md.footholds:
            x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
            n = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / 16.0)))
            for k in range(n + 1):
                pts.append((x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n, s))
        return pts

    def _jump_landing(self, dir_sign):
        """按当前按住的方向，在抛物线可达范围内挑一个最高的落点。

        只看与当前位置满足 sim_reachable 的落脚点；优先更高(y 更小)、其次离得近。
        挑不到就原地小跳（不移动），让上层重规划兜底。
        """
        best, score = (self.x, self.y, None), -1e18
        for px, py, s in self._ground_points():
            dx, dy = px - self.x, py - self.y
            if abs(dx) < 8 and abs(dy) < 8:
                continue
            if dir_sign and dx * dir_sign < -8:
                continue
            if not sim_reachable(dx, dy):
                continue
            # 越高越好，同时惩罚横向距离（别一跳飞过整片平台）
            sc = (-dy) * 1.0 - abs(dx) * 0.25
            if sc > score:
                best, score = (px, py, s), sc
        return best

    # ---- 一帧物理 -------------------------------------------------------
    def advance(self, dt):
        dt = max(0.0, min(0.2, float(dt)))
        self.t += dt
        keys = self._keys
        jump = "jump" in keys
        jump_edge = jump and not self._prev_jump
        self._prev_jump = jump
        left = "left" in keys
        right = "right" in keys
        up = "up" in keys
        down = "down" in keys
        dir_sign = 1 if right else (-1 if left else 0)

        if self.mode == "air":
            tx, ty, t, T = self.air
            t += dt
            if t >= T:                       # 落地
                self.x, self.y = tx, ty
                self.mode = "ground"
                self.air = None
                g = self._ground(self.x, self.y)
                if g:
                    self.y = g[1]
            else:
                p = t / T
                # 抛物线：先升高再回落，水平匀速
                self.x = self._air_x0 + (tx - self._air_x0) * p
                rise = min(HMAX, max(20.0, -min(0.0, ty - self._air_y0)))
                arc = 4 * p * (1 - p) * rise
                self.y = self._air_y0 + (ty - self._air_y0) * p - arc
                self.air = (tx, ty, t, T)    # ← 必须写回，否则时间冻结在第一帧
            return

        if self.mode == "rope":
            r = self.rope
            ya, yb = min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
            if up:
                self.y -= CLIMB * dt
            elif down:
                self.y += CLIMB * dt
            self.x = r["x"]
            if left or right or jump_edge:      # 左右/跳 = 离开绳子
                self.mode = "ground"
                self.rope = None
                g = self._ground(self.x, self.y)
                if g:
                    self.y = g[1]
            elif self.y <= ya:                  # 爬到顶 → 踏上顶层地面
                self.y = ya
                self.mode = "ground"
                self.rope = None
                g = self._ground(self.x, self.y)
                if g:
                    self.y = g[1]
            elif self.y >= yb:                  # 爬到底 → 踏上底层地面
                self.y = yb
                self.mode = "ground"
                self.rope = None
                g = self._ground(self.x, self.y)
                if g:
                    self.y = g[1]
            self.y = max(ya, min(yb, self.y))
            return

        # ---- 地面 ----
        r = self._rope_near(self.x) if (up or down) else None
        if r is not None and up:
            ya, yb = min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
            # 绳梯底端悬得太高：站地上够不着 → 起跳后(air)才能抓
            reachable = (yb - self.y) <= REACH
            if reachable:
                self.mode = "rope"
                self.rope = r
                self.x = r["x"]
                self.y = min(self.y, yb)
                return
            if jump_edge:
                # 跳起抓绳：直接吸附到绳梯底端
                self.mode = "rope"
                self.rope = r
                self.x = r["x"]
                self.y = yb
                return

        if jump_edge:
            land = self._jump_landing(dir_sign)
            self._air_x0, self._air_y0 = self.x, self.y
            T = 0.55 if abs(land[1] - self.y) < 30 else 0.72
            self.air = (land[0], land[1], 0.0, T)
            self.mode = "air"
            return

        if down and (left or right):
            # 下 + 方向：走出边缘下落，找正下方最高的一块地面
            cand = []
            for px, py, s in self._ground_points():
                dx, dy = px - self.x, py - self.y
                if dy > 20 and abs(dx) <= 90 and dy <= 620 and dx * dir_sign >= -8:
                    cand.append((py, abs(dx), px))
            if cand:
                cand.sort()
                self._air_x0, self._air_y0 = self.x, self.y
                self.air = (cand[0][2], cand[0][0], 0.0, 0.7)
                self.mode = "air"
                return

        # 平地行走
        if dir_sign:
            nx = self.x + dir_sign * WALK * dt
            g = self._ground(nx, self.y)
            if g is not None:
                self.x, self.y = nx, g[1]
            # 找不到地面（走到悬崖）就停住，等上层重规划/下落
