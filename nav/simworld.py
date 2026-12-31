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

# 默认模拟器物理常数（刻意与 navgraph 的椭圆参数不同，避免"自己验自己"）。
# 它们用于约束级闭环验收，应当比默认规划包络宽松；真机标定值由
# SimWorld.from_calibration() 注入，不能拿默认仿真值替代当前角色。
WALK = 190.0        # 地面水平速度 px/s
CLIMB = 165.0       # 绳梯竖直速度 px/s
GRAV = 1400.0       # 重力 px/s²
V0 = 648.0          # 起跳初速 → 最大高度 ≈ V0²/(2g) ≈ 150px
AIR_SPEED = 205.0   # 空中水平速度 px/s
HMAX = V0 * V0 / (2 * GRAV)
ALIGN = 18.0        # 绳梯 x 对齐容差
REACH = 40.0        # 站在地面能直接抓住绳梯底端的最大落差
GROUND_TOL = 70.0   # 走路时脚下地面 y 的搜索容差
WALK_DECEL = 177.0  # 松键后约 43px 停住（与真机 0.348s 等效提前量一致）
AIR_GLIDE_SEC = 0.24  # 空中松方向后仍按当前横速滑行的可见响应延迟


def sim_reachable(dx, dy, *, air_speed=None, gravity=None, takeoff_v0=None):
    """抛物线模型：一次跳跃能否到达相对位移 (dx,dy)。

    与 navgraph.jump_feasible（椭圆包络）独立。上升 rise 时，人物在下降段
    t=(V0+sqrt(V0²-2g·rise))/g 才落到该高度，这期间最多水平飞 AIR_SPEED·t。
    实测该模型在 rise∈[0,120] 上比椭圆宽松，因此规划器认可的跳，模拟器都能落。
    """
    air_speed = AIR_SPEED if air_speed is None else float(air_speed)
    gravity = GRAV if gravity is None else float(gravity)
    takeoff_v0 = V0 if takeoff_v0 is None else float(takeoff_v0)
    rise = max(0.0, -dy)
    hmax = takeoff_v0 * takeoff_v0 / (2.0 * gravity)
    if rise > hmax:
        return False
    disc = takeoff_v0 * takeoff_v0 - 2 * gravity * rise
    t = (takeoff_v0 + math.sqrt(max(0.0, disc))) / gravity
    if dy > 0:                       # 往下跳：多一段下落时间，飞得更远
        t += math.sqrt(2 * dy / gravity)
    return abs(dx) <= air_speed * t + 14.0


class SimWorld:
    """一台假的游戏。sender 接口 + advance(dt) + player_world()。"""

    def __init__(self, md_or_id=102000000, start=(2265.0, 1935.0), noise=0.0,
                 anchor_dy=0.0, air_physics=False, walk_inertia=False,
                 walk_speed=None, climb_speed=None, gravity=None,
                 takeoff_v0=None, air_speed=None, walk_decel=None,
                 air_glide_sec=None, double_jump=True,
                 double_jump_speed_scale=1.45):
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
        # 连续空中物理。关闭时保留旧的“起跳瞬间选择最高落点”模型，避免
        # 既有手动测试零回归；精确落点验收开启，空中左右键逐帧控制。
        self.air_physics = bool(air_physics)
        self.walk_inertia = bool(walk_inertia)
        self.double_jump = bool(double_jump)
        self.double_jump_speed_scale = max(
            1.0, float(double_jump_speed_scale or 1.0))
        # 角色装备会改变基础移动参数。None / 非正数沿用模块标定值；
        # from_calibration() 可以把当前角色的一键标定结果注入模拟器。
        self.walk_speed = self._physics_value(walk_speed, WALK)
        self.climb_speed = self._physics_value(
            climb_speed, CLIMB)
        self.gravity = self._physics_value(gravity, GRAV)
        self.takeoff_v0 = self._physics_value(takeoff_v0, V0)
        self.air_speed = self._physics_value(air_speed, AIR_SPEED)
        self.walk_decel = self._physics_value(walk_decel, WALK_DECEL)
        self.air_glide_sec = self._nonnegative_value(
            air_glide_sec, AIR_GLIDE_SEC)
        self.hmax = self.takeoff_v0 * self.takeoff_v0 / (2.0 * self.gravity)
        self._keys = set()
        self._prev_jump = False
        self.mode = "ground"         # ground / rope / air
        self.rope = None
        self.air = None              # (target_x, target_y, t, T)
        self.vy = 0.0
        self.vx = 0.0
        self._air_jumps_used = 0
        self._air_speed_scale = 1.0
        self._air_coast_t = 0.0
        self._standing_layer = None
        self._drop_ignore_y = None
        self.events = []             # 记录 (t, name, down)，便于断言按键时序
        self.t = 0.0
        self._rng = 0
        # 起手先把人物吸到最近地面，避免从空中开始
        g = self._ground(self.x, self.y)
        if g:
            self.y = g[1]
            self._standing_layer = g[0].get("layer")

    @staticmethod
    def _physics_value(value, default):
        if value is None:
            return float(default)
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            # 0 是 navdbg 中“该角色尚未标定此项”的哨兵值。
            return float(default)
        return value

    @staticmethod
    def _nonnegative_value(value, default):
        if value is None:
            return float(default)
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            return float(default)
        return value

    @classmethod
    def from_calibration(cls, md_or_id, cfg, **kwargs):
        """按角色 navdbg 配置建立模拟世界。

        ``cfg`` 是 NavDebugger 保存的字典。旧配置没有新字段时回退到
        内置标定值，因此升级前创建的角色也能运行同一套地图回归。
        """
        cfg = cfg if isinstance(cfg, dict) else {}
        values = {
            "walk_speed": cfg.get("walk_speed"),
            "gravity": cfg.get("jump_gravity"),
            "takeoff_v0": cfg.get("jump_takeoff_vy"),
            "air_speed": cfg.get("jump_air_speed"),
        }
        # 兼容仅保存了滞空时间的旧标定：g*T/2 可还原起跳初速。
        if not values["takeoff_v0"]:
            gravity = float(cfg.get("jump_gravity") or 0.0)
            airtime = float(cfg.get("jump_airtime") or 0.0)
            if gravity > 0.0 and airtime > 0.0:
                values["takeoff_v0"] = gravity * airtime / 2.0
        for key, value in values.items():
            if value is not None and float(value) > 0.0:
                kwargs.setdefault(key, value)
        return cls(md_or_id, **kwargs)

    # ---- sender 接口 ----------------------------------------------------
    def __call__(self, name, down):
        self.events.append((round(self.t, 3), name, bool(down)))
        if down:
            self._keys.add(name)
        else:
            self._keys.discard(name)

    def pulse(self, name, ms=40):
        """模拟 CH9329/系统的短按脉冲。

        真机标定下 40ms 方向脉冲从静止只推进约 2~6px，不会把角色加速到
        全速再滑行 40px。普通 ``__call__`` 在离散仿真里把任何方向状态都按
        整帧全速处理，不能拿它替代短按；这里按同一行走速度换算可见位移。
        """
        duration = max(1.0, min(250.0, float(ms))) / 1000.0
        self.events.append((round(self.t, 3), name, True))
        self.events.append((round(self.t, 3), name, False))
        direction = 1.0 if name == "right" else (-1.0 if name == "left" else 0.0)
        if not direction or self.mode != "ground":
            return False, "sim"
        nx = self._wall_blocked(
            self.x, self.x + direction * self.walk_speed * duration,
            self.y, self._standing_layer,
        )
        ground = self._ground(nx, self.y)
        if (ground is not None
                and abs(ground[1] - self.y) <= max(
                    12.0, self.walk_speed * duration + 2.0)):
            self.x, self.y = nx, ground[1]
            self.vx = 0.0
        elif abs(nx - self.x) > 1e-6:
            self.x = nx
            self.mode = "air"
            self.air = None
            self.vx = direction * self.air_speed
            self.vy = 0.0
            self._drop_ignore_y = self.y + 4.0
        return True, "sim"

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

    def _wall_blocked(self, old_x, new_x, y, layer):
        """同一地形层里，竖直 foothold 是墙；不能横穿。"""
        if abs(new_x - old_x) < 1e-9 or layer is None:
            return new_x
        half_w = float(getattr(self.md, "body_half_w", 0.0) or 0.0)
        result = new_x
        for s in self.md.footholds:
            if abs(s["x2"] - s["x1"]) >= 1.0 or s.get("layer") != layer:
                continue
            wall_x = float(s["x1"])
            lo, hi = sorted((float(s["y1"]), float(s["y2"])))
            # 与 NavGraph._wall_sides 同一几何语义：只有在平台面**下方**
            # 已经延伸出来的墙才挡人。墙从站立面本身向下伸出时，人物可以
            # 从平台边缘走出去下落，不能被当成横向栏杆。
            if not (lo < y - 3.0 and y <= hi + 5.0):
                continue
            if old_x < wall_x <= new_x:
                # 人物已经贴住/进入墙侧时，不能因为半个碰撞箱而瞬间倒传
                # 十几像素；真实输入只会停止前进，不会把人弹回身后。
                result = min(result, max(old_x, wall_x - half_w))
            elif old_x > wall_x >= new_x:
                result = max(result, min(old_x, wall_x + half_w))
        return result

    def _separate_from_walls(self, x, y, layer):
        """把已经与竖墙重叠的人物中心推回最近的可站一侧。

        空中横向越过高台边沿后竖直下落时，旧模型只检查“本帧横向是否
        穿过墙”，会允许半身卡在墙里直到落地。游戏里的碰撞箱会把人物留
        在墙外至少半个身宽，这里只在真正处于墙体高度范围时做分离。
        """
        if layer is None:
            return x
        half_w = float(getattr(self.md, "body_half_w", 0.0) or 0.0)
        if half_w <= 0:
            return x
        result = x
        for s in self.md.footholds:
            if abs(s["x2"] - s["x1"]) >= 1.0 or s.get("layer") != layer:
                continue
            wall_x = float(s["x1"])
            lo, hi = sorted((float(s["y1"]), float(s["y2"])))
            if not (lo < y - 3.0 and y <= hi + 5.0):
                continue
            if wall_x - half_w < result < wall_x + half_w:
                result = (wall_x - half_w if result <= wall_x
                          else wall_x + half_w)
        return result

    def _next_ground_below(self, x, y):
        """下穿时找正下方最高的一层地面；不把墙线当地板。"""
        best = None
        for s in self.md.footholds:
            sy = self.md.seg_y_at(s, x)
            if sy is None or sy <= y + 8.0 or sy - y > 620.0:
                continue
            if best is None or sy < best[1]:
                best = (s, sy)
        return best

    def _advance_air_physics(self, dt, keys):
        """角色逐帧受左右键控制的抛物线运动，平台只在下降段落地。"""
        jump_edge = "jump" in keys and not self._prev_jump
        self._prev_jump = "jump" in keys
        left = "left" in keys
        right = "right" in keys
        up = "up" in keys
        down = "down" in keys
        direction = 1 if right else (-1 if left else 0)

        if self.mode == "rope":
            r = self.rope
            ya, yb = sorted((float(r["y1"]), float(r["y2"])))
            if up:
                self.y -= self.climb_speed * dt
            elif down:
                self.y += self.climb_speed * dt
            self.x = float(r["x"])
            g = self._ground(self.x, self.y)
            if (left or right or jump_edge) and g is not None:
                self.mode, self.rope = "ground", None
                self.y = g[1]
                self._standing_layer = g[0].get("layer")
            elif self.y <= ya:
                self.y = ya
                self.mode, self.rope = "ground", None
                if g is not None:
                    self.y = g[1]
                    self._standing_layer = g[0].get("layer")
            elif self.y >= yb:
                self.y = yb
                self.mode, self.rope = "ground", None
                if g is not None:
                    self.y = g[1]
                    self._standing_layer = g[0].get("layer")
            else:
                self.y = max(ya, min(yb, self.y))
            return

        if self.mode == "air":
            # 上键靠近绳/梯即可抓住；抓取判定与旧模型一致，但空中坐标由
            # 逐帧输入产生，不再在起跳瞬间偷偷选择落点。
            if up:
                r = self._rope_near(self.x)
                if r is not None:
                    ya, yb = sorted((float(r["y1"]), float(r["y2"])))
                    if ya - 8.0 <= self.y <= yb + 12.0:
                        self.mode, self.rope = "rope", r
                        self.x = float(r["x"])
                        self.y = max(ya, min(yb, self.y))
                        self.vx = self.vy = 0.0
                        self._air_jumps_used = 0
                        self._air_speed_scale = 1.0
                        return

            old_x, old_y = self.x, self.y
            if (jump_edge and self.double_jump
                    and self._air_jumps_used == 1):
                # 空中二段跳（Flash Jump 一类）会提高水平推进；垂直轨迹
                # 不再额外抬高，避免规划器把二段跳误当成两次垂直跳。
                self._air_jumps_used = 2
                self._air_speed_scale = self.double_jump_speed_scale
            if direction:
                self.vx = direction * self.air_speed * self._air_speed_scale
                self._air_coast_t = 0.0
            elif self.vx and self._air_coast_t < self.air_glide_sec:
                self._air_coast_t += dt
            else:
                self.vx = 0.0
            nx = old_x + self.vx * dt
            nx = self._wall_blocked(old_x, nx, old_y, self._standing_layer)
            vy0 = self.vy
            ny = old_y + vy0 * dt + 0.5 * self.gravity * dt * dt
            self.vy = vy0 + self.gravity * dt
            self.x = self._separate_from_walls(
                nx, ny, self._standing_layer)
            self.y = ny

            # 单向下落：只有垂直速度向下时才会落到平台。取本帧最先撞到
            # （y 最小）的水平/斜坡地面，并落回精确交点。
            if self.vy >= 0.0:
                hit = None
                ignore_y = self._drop_ignore_y
                land_x = self.x
                for s in self.md.footholds:
                    sy = self.md.seg_y_at(s, land_x)
                    if sy is None:
                        continue
                    if ignore_y is not None and sy <= ignore_y:
                        continue
                    if old_y <= sy + 0.5 and ny >= sy:
                        if hit is None or sy < hit[1]:
                            hit = (s, sy)
                if hit is not None:
                    self.x = self._separate_from_walls(
                        self.x, hit[1], hit[0].get("layer"))
                    self.y = hit[1]
                    self.mode, self.air = "ground", None
                    self._standing_layer = hit[0].get("layer")
                    self.vx = self.vy = 0.0
                    self._air_jumps_used = 0
                    self._air_speed_scale = 1.0
                    self._drop_ignore_y = None
            return

        # ---- 地面 ----
        g_now = self._ground(self.x, self.y)
        if g_now is not None:
            self._standing_layer = g_now[0].get("layer")
        r = self._rope_near(self.x) if (up or down) else None
        if r is not None and up and not jump_edge:
            ya, yb = sorted((float(r["y1"]), float(r["y2"])))
            if (yb - self.y) <= REACH:
                self.mode, self.rope = "rope", r
                self.x = float(r["x"])
                self.y = min(self.y, yb)
                self.vx = self.vy = 0.0
                return

        if jump_edge:
            if down:
                below = self._next_ground_below(self.x, self.y)
                if below is not None:
                    self.mode, self.air = "air", None
                    self._drop_ignore_y = self.y + 4.0
                    self._air_coast_t = 0.0
                    self.vx = direction * self.air_speed
                    self.vy = 0.0
                    return
            # 起跳当帧先开始上升，后续每帧才根据左右键改变水平速度。
            self.mode = "air"
            self.vy = -self.takeoff_v0
            self._air_jumps_used = 1
            self._air_speed_scale = 1.0
            self.vx = direction * self.air_speed
            self._air_coast_t = 0.0
            self._drop_ignore_y = None
            return

        if self.walk_inertia:
            if direction:
                self.vx = float(direction) * self.walk_speed
            elif abs(self.vx) > 0.0:
                dec = self.walk_decel * dt
                self.vx = (0.0 if abs(self.vx) <= dec
                           else self.vx - math.copysign(dec, self.vx))
        elif direction:
            self.vx = float(direction) * self.walk_speed
        else:
            self.vx = 0.0

        if self.vx:
            ox = self.x
            nx = self._wall_blocked(
                ox, ox + self.vx * dt, self.y, self._standing_layer
            )
            g = self._ground(nx, self.y)
            # 地面搜索只允许平滑坡面；旧 GROUND_TOL=70 会把 60px 高台
            # 当“可步行上去”，凭空传送。
            same_ground = (g is not None
                           and abs(g[1] - self.y) <= max(
                               12.0, self.walk_speed * dt + 2.0))
            if same_ground:
                self.x, self.y = nx, g[1]
            elif abs(nx - ox) > 1e-6 or down:
                # 走出平台边缘自然下落；down 只是让玩家主动走下边缘。
                self.x, self.y = nx, self.y
                self.mode, self.air = "air", None
                self.vx = (direction * self.air_speed
                           if direction
                           else math.copysign(self.air_speed, self.vx))
                self.vy = 0.0
                self._drop_ignore_y = self.y + 4.0
            else:
                self.vx = 0.0
            if same_ground and abs(nx - ox) < 1e-6:
                self.vx = 0.0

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
            # WZ 的 0/1/2/3... 竖直段是墙/攀爬碰撞线，不是可以落脚的平台。
            # 旧实现把它们也按 16px 采样，人物一跳就会被吸到墙中间并悬空，
            # 之后规划器又找不到对应地面，形成假的 no_progress。
            if self.air_physics and abs(x2 - x1) < 1.0:
                continue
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
            if not sim_reachable(
                    dx, dy, air_speed=self.air_speed,
                    gravity=self.gravity, takeoff_v0=self.takeoff_v0):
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
        if self.air_physics:
            self._advance_air_physics(dt, keys)
            return
        # 走出平台边缘/下跳后没有预选落点（air=None），旧模型却仍按
        # ``tx, ty, t, T = self.air`` 解包，下一帧直接 TypeError。
        # 这类自由落体复用逐帧空中物理，直到落到正下方平台或抓到绳梯。
        if self.mode == "air" and self.air is None:
            self._advance_air_physics(dt, keys)
            return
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
                rise = min(self.hmax,
                           max(20.0, -min(0.0, ty - self._air_y0)))
                arc = 4 * p * (1 - p) * rise
                self.y = self._air_y0 + (ty - self._air_y0) * p - arc
                self.air = (tx, ty, t, T)    # ← 必须写回，否则时间冻结在第一帧
            return

        if self.mode == "rope":
            r = self.rope
            ya, yb = min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
            if up:
                self.y -= self.climb_speed * dt
            elif down:
                self.y += self.climb_speed * dt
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
            nx = self.x + dir_sign * self.walk_speed * dt
            g = self._ground(nx, self.y)
            if g is not None:
                self.x, self.y = nx, g[1]
            # 找不到地面（走到悬崖）就停住，等上层重规划/下落
