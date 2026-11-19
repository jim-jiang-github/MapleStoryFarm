# -*- coding: utf-8 -*-
"""动作执行器：把 NavGraph.steps() 的每一步翻译成真实按键，靠定位反馈闭环推进。

键位（用户拍板）：方向键 上/下/左/右 = 人物上下左右，Alt = 跳。
  walk   按住 左/右 一直到 x 到达目标
  jump   按住 朝向方向 + 点一下 Alt（起跳），空中按 x 反馈松/续方向，落地判完成
          —— 只有 NavGraph.jump_feasible() 判为可行的跳才会进计划，够不到的距离
             规划器根本不会连边（「自己判断哪些跳得上去」）
  climb  先对齐到 rope_x，按 上 爬；绳梯底端悬空够不到时(need_jump)先点一下
         Alt 跳起再按 上 抓绳；下绳按 下
  drop   按住 朝向方向 + 下，走出平台边缘自然落下

设计要点：
  - 纯逻辑，不发真键：所有按键经构造时传入的 sender(name, down) 出去。
    真实运行塞 bot.Sender，离线测试塞录音器/物理模拟器（绝不往系统发键）。
  - 不 sleep、不依赖墙钟：tick(player_world, dt) 由外层循环驱动，dt 是「本帧
    过去多少秒」，离线测试可以用假时钟把整段攀爬在几百毫秒内跑完。
  - 键是「状态」不是「事件」：每次 tick 算出这一帧该按住哪些键，与上一帧做差，
    只发变化（松/按），避免每帧狂发 SendInput。Alt 用短脉冲模拟一次点按。
  - 卡住/偏离检测：一段窗口内位移过小 → 返回 "stuck"；让 AutoRunner 从当前
    实际位置重新 A*，而不是死按一个到不了的目标。

方位与坐标：世界 y 向下为正，目标更高 = dy<0。
"""
from __future__ import annotations

from collections import deque

# ---- 手感/容差参数（世界像素、秒） ----------------------------------------
LEFT, RIGHT, UP, DOWN, JUMP = "left", "right", "up", "down", "jump"

ARRIVE_X = 14.0          # walk 到达 x 的容差
JUMP_ARRIVE_X = 22.0     # jump 空中接近目标 x 就松方向（避免冲过平台）
LAND_Y = 26.0            # jump/drop 落地 y 容差
LAND_STABLE = 4.0        # y 连续变化小于这个才算站稳（排除空中掠过目标高度）
CLIMB_DONE_Y = 10.0      # 爬绳到达 rope 顶端/底端的容差
ROPE_ALIGN_X = 16.0      # 对齐绳梯 x 的容差
JUMP_TAP_SEC = 0.06      # Alt 点按时长
ROPE_JUMP_RETRY = 0.55   # 抓绳够不到时，隔多久补一次跳

# 每类动作的超时（秒），超时即判 stuck
TIMEOUT = {"walk": 4.0, "jump": 2.2, "climb": 8.0, "drop": 3.0}
STUCK_WINDOW = 1.2       # 观察窗口
STUCK_MOVE = 7.0         # 窗口内最大位移小于这个 = 卡住


def _dir_key(dx):
    return RIGHT if dx > 0 else LEFT if dx < 0 else None


class Pilot:
    """把一条 steps 计划逐帧执行完。

    用法：
        pilot = Pilot(sender)
        pilot.set_plan(steps)
        pilot.begin(player_world)
        while ...:
            status = pilot.tick(player_world, dt)
            # status["state"] ∈ running / step_done / plan_done / stuck / lost
    """

    def __init__(self, sender, tol=None):
        self.sender = sender
        self.tol = tol or {}
        self._held = set()
        self._pulses = {}          # name -> 剩余按住秒数（Alt 点按用）
        self.plan = []
        self.i = 0
        self.step = None
        self.t = 0.0               # 本步已用时间
        self.total_t = 0.0         # 全局逻辑时钟
        self.step_start = None
        self.hist = deque()        # (t, x, y) 卡住检测
        self.jumped = False        # 本步是否已点过跳
        self.last_jump_t = -99.0
        self.released = False
        self.status = {"state": "idle"}

    # ---- 键输出 ---------------------------------------------------------
    def _apply(self, want):
        """把 want(集合) 与当前按住状态做差；并把 Alt 脉冲叠加进去。"""
        target = set(want)
        # 脉冲还剩时间的键，这一帧也保持按下
        for name, left in list(self._pulses.items()):
            if left > 0:
                target.add(name)
        for name in sorted(self._held - target):
            self.sender(name, False)
        for name in sorted(target - self._held):
            self.sender(name, True)
        self._held = target

    def _pulse(self, name, sec=JUMP_TAP_SEC):
        """点一下键：立即按下，sec 秒后随 _apply 自动抬起。"""
        self._pulses[name] = sec
        self.sender(name, True)
        self._held.add(name)

    def _tick_pulses(self, dt):
        for name in list(self._pulses):
            self._pulses[name] -= dt
            if self._pulses[name] <= 0:
                del self._pulses[name]
                # 抬起在 _apply 里按集合差自动完成

    def release_all(self):
        for name in sorted(self._held):
            self.sender(name, False)
        self._held.clear()
        self._pulses.clear()
        self.released = True

    # ---- 计划 -----------------------------------------------------------
    def set_plan(self, steps):
        self.plan = list(steps or [])
        self.i = 0
        self.step = self.plan[0] if self.plan else None
        self._begin_step(None)

    def begin(self, player_world=None):
        self.total_t = 0.0
        self.release_all()
        self.set_plan(self.plan)
        self.step_start = player_world
        self.released = False

    def _begin_step(self, player_world):
        self.t = 0.0
        self.jumped = False
        self.last_jump_t = -99.0
        self.hist.clear()
        self._ys = deque(maxlen=4)       # y 稳定窗口，必须每步清空
        self._y0 = None                  # 本步起始 y（判「离地又落地」）
        self.rise = 0.0                 # 本步最大上升量
        self.fall = 0.0                 # 本步最大下落量
        if player_world:
            self.hist.append((self.total_t, player_world[0], player_world[1]))

    def _advance(self, player_world):
        self.i += 1
        if self.i >= len(self.plan):
            self.step = None
            self._apply(set())            # 计划走完先松键，别让角色继续跑
            self.status = {"state": "plan_done", "i": self.i,
                           "n": len(self.plan), "pos": list(player_world)}
            return True
        self.step = self.plan[self.i]
        self._begin_step(player_world)
        return False

    # ---- 卡住检测 -------------------------------------------------------
    def _stuck(self, now, x, y):
        """要观察满一个窗口才判卡住：起跳/抓绳的头几帧人物本来就几乎不动，
        3 帧(0.1s)就判 stuck 会把每个动作都打断。"""
        self.hist.append((now, x, y))
        while self.hist and now - self.hist[0][0] > STUCK_WINDOW:
            self.hist.popleft()
        if len(self.hist) < 5 or now - self.hist[0][0] < STUCK_WINDOW * 0.75:
            return False
        xs = [p[1] for p in self.hist]
        ys = [p[2] for p in self.hist]
        return (max(xs) - min(xs) < STUCK_MOVE
                and max(ys) - min(ys) < STUCK_MOVE)

    # ---- 主 tick --------------------------------------------------------
    def tick(self, player_world, dt):
        """推进一帧。player_world=None 表示这一帧定位丢了 → 立刻松键等下一帧。"""
        dt = max(0.0, min(0.2, float(dt)))
        self.total_t += dt
        self._tick_pulses(dt)

        if player_world is None:
            self._apply(set())
            self.status = {"state": "lost", "i": self.i, "n": len(self.plan)}
            return self.status
        x, y = float(player_world[0]), float(player_world[1])

        if self.step is None:
            self._apply(set())
            self.status = {"state": "plan_done", "i": self.i,
                           "n": len(self.plan), "pos": [x, y]}
            return self.status

        st = self.step
        self.t += dt
        act = st["action"]

        # 超时 / 卡住 → 交给外层重新规划
        if self.t > TIMEOUT.get(act, 4.0) or self._stuck(self.total_t, x, y):
            self._apply(set())
            self.status = {"state": "stuck", "i": self.i, "n": len(self.plan),
                           "action": act, "pos": [x, y],
                           "t": round(self.t, 2)}
            return self.status

        done, want = self._control(st, act, x, y, dt)
        self._apply(want)
        self.released = False

        if done:
            self._apply(set())
            if self._advance(player_world):
                return self.status
            self.status = {"state": "step_done", "i": self.i,
                           "n": len(self.plan), "action": act, "pos": [x, y]}
            return self.status

        self.status = {"state": "running", "i": self.i, "n": len(self.plan),
                       "action": act, "pos": [round(x, 1), round(y, 1)],
                       "t": round(self.t, 2), "keys": sorted(want)}
        return self.status

    # ---- 每种动作这一帧该按住的键 ---------------------------------------
    def _control(self, st, act, x, y, dt):
        tx, ty = st["to"]
        dx, dy = st["dx"], st["dy"]

        if act == "walk":
            delta = tx - x
            planned = 1 if dx > 0 else -1 if dx < 0 else 0
            # 到达，或小幅越过（避免斜坡/惯性导致永远差一点）
            done = (abs(delta) <= ARRIVE_X
                    or (planned and delta * planned < 0 and abs(delta) < 45))
            want = set() if done else {RIGHT if delta > 0 else LEFT}
            return done, want

        if act == "jump":
            # 起跳：朝向方向 + 点一下 Alt
            if not self.jumped:
                self._pulse(JUMP)
                self.jumped = True
                self.last_jump_t = self.t
            if self._y0 is None:
                self._y0 = y
            self.rise = max(self.rise, self._y0 - y)   # 离地高度
            dirk = _dir_key(dx)
            want = set()
            # 空中闭环打方向：还没接近目标 x 才按，接近就松（防冲过窄平台）
            if dirk and (tx - x) * (1 if dirk == RIGHT else -1) > JUMP_ARRIVE_X:
                want.add(dirk)
            # 「完成」= 已经跳起来过、又落回地面（y 稳住）。不强求落在规划器给的
            # 那个精确节点：真实游戏落点由物理决定，外层 AutoRunner 会从实际位置
            # 重新 A*（滚动时域），这样跳偏了也能继续往上，不会死等一个到不了的点。
            jumped_up = self.rise > 18.0
            landed = self.t > 0.35 and jumped_up and self._y_stable(y, dt)
            # 已经落到目标平台附近，或起跳后落地 → 都算这一步完成
            done = landed or (abs(x - tx) <= JUMP_ARRIVE_X + 18
                              and abs(y - ty) <= LAND_Y and jumped_up)
            return done, want

        if act == "climb":
            rx = st["rope_x"]
            ya, yb = st["rope"]
            up = st["climb_dir"] == "up"
            # 阶段 1：对齐绳梯 x
            delta = rx - x
            if abs(delta) > ROPE_ALIGN_X:
                return False, {RIGHT if delta > 0 else LEFT}
            # 阶段 2：按上/下爬。need_jump 且还没起跳 → 先点一下 Alt 跳起抓绳
            want = {UP if up else DOWN}
            if up and st.get("need_jump"):
                if not self.jumped:
                    self._pulse(JUMP)
                    self.jumped = True
                    self.last_jump_t = self.t
                # 抓不到就周期性补跳（跳起→按上）
                elif (self.t - self.last_jump_t > ROPE_JUMP_RETRY
                      and y > yb + 20):
                    self._pulse(JUMP)
                    self.last_jump_t = self.t
            edge = ya if up else yb
            done = ((y <= edge + CLIMB_DONE_Y) if up
                    else (y >= edge - CLIMB_DONE_Y))
            return done, want

        if act == "drop":
            # 走出边缘 + 下，落地判完成（同样是「落稳即完成」，靠重规划兜底）
            dirk = _dir_key(dx) or (RIGHT if tx > x else LEFT)
            want = {dirk, DOWN}
            if self._y0 is None:
                self._y0 = y
            self.fall = max(self.fall, y - self._y0)
            stable = self._y_stable(y, dt)
            done = ((self.t > 0.35 and self.fall > 18.0 and stable)
                    or (abs(y - ty) <= LAND_Y and stable
                        and abs(x - tx) <= JUMP_ARRIVE_X + 40))
            return done, want

        return True, set()

    # ---- y 稳定（判断是否已站到平台上，而不是空中经过） -----------------
    def _y_stable(self, y, dt):
        if not hasattr(self, "_ys"):
            self._ys = deque(maxlen=4)
        self._ys.append(y)
        if len(self._ys) < 3:
            return False
        return max(self._ys) - min(self._ys) <= LAND_STABLE

    # ---- 便捷查询 -------------------------------------------------------
    def progress(self):
        return {"i": self.i, "n": len(self.plan),
                "action": self.step["action"] if self.step else None,
                "state": self.status.get("state")}
