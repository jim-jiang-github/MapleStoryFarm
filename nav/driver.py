# -*- coding: utf-8 -*-
"""自动寻路主循环：抓屏 → 定位 → 规划 → 执行一步 → 反馈 → 再规划，闭环往上爬。

设计成「依赖注入」，同一套逻辑既能连真机、也能跑离线仿真（用户睡觉时自测）：
    AutoRunner(graph, observe, send, goal, ...)
      observe()  -> (player_world | None, frame)   定位 + 取帧
      send(name, down)                             按键出口
      fg()       -> bool                           游戏是否在前台（安全闸门）
      focus()                                      把窗口抬到前台

真机：observe 用 NavPipeline.update(grab_window())，send 用 bot.Sender，
      fg/focus 用 server 的窗口判断/前置，且必须管理员启动（SendInput 同权限）。
离线：observe 直接返回 SimWorld.player_world()，send 塞给 SimWorld，
      fg 恒真、focus 空操作 —— 不碰系统按键、不碰游戏窗口。

安全（和 bot.Bot 同一套前提）：
  - **只在游戏前台时发按键**；一旦失焦立刻 release_all，绝不往别的窗口打字。
  - 定位连续丢失 → 松键等待，不盲按。
  - 到达目标 / 超时 / 卡死重试耗尽 → 松键停机，返回可读结果。
"""
from __future__ import annotations

import math
import time

from .pilot import Pilot

# 判定「爬到最顶端」：y 进入顶端带（goal_y + 这段容差）且 x 大致在目标附近
GOAL_Y_TOL = 55.0
GOAL_X_TOL = 260.0
LOST_FRAMES = 25          # 连续多少帧定位丢失就松键等待
MAX_REPLAN = 120          # 最多重规划次数（滚动时域每跳一次都会重规划，要留够）
DEFAULT_TICK = 0.033      # ~30Hz
REPLAN_ACTS = ("jump", "climb", "drop", "fast_route", "continuous_route")
# 连续失焦这么久就停机：真机上用户切走窗口后，安全闸门已经松键，再空转到
# max_seconds 只会让报告伪装成 "timeout"（看起来像时间不够，其实是没人管了）。
# 主动报 focus_lost，跑的人一眼知道要重跑、且要把游戏窗口留在前台。
FOCUS_LOST_LIMIT = 150    # ~5s @30Hz
# 原地打转保护：真机上若规划器认为能跳上去、实际一跳就掉回底层，会陷入
# 「跳→stuck→重规划→再跳」的死循环（实测 90s 内 43 次重规划零进展）。
# 连续这么多次重规划都没有刷新最高点就停机，别把时间空耗在同一级台阶。
NO_PROGRESS_REPLANS = 8
NO_PROGRESS_MIN_PX = 10.0
# 只看 x 是否推进：真机「跳不上去→掉回底层」时 y 会在两级台阶间上下弹
# 70~80px，用欧氏距离会误判成"有进展"；但 x 始终不变，才是原地打转的铁证。
NO_PROGRESS_DX = 45.0


class AutoRunner:
    def __init__(self, graph, observe, send, goal=None, fg=None, focus=None,
                 on_event=None, tick=DEFAULT_TICK, max_seconds=180.0,
                 replan_every=None, anchor_dy=0.0, walk_lead=0.0,
                 jump_lead=None, speed_brake=0.0, cruise=False,
                 jump_align=None, edge_slow=None, goal_tolerance=None,
                 rope_jump_dx=None):
        self.graph = graph
        self.observe = observe
        self.send = send
        self.goal = tuple(goal) if goal else graph.top_goal()
        # 历史 CLI/自测把 goal 当成“到达顶端带”，因此默认保留宽松的 x 容差。
        # 点击地图任意精确目标（WebUI 同场景）必须显式传 (22, 25)，否则会在
        # 还离目标两百多像素时误报 reached。
        self.goal_tolerance = (
            None if goal_tolerance is None
            else (max(0.0, float(goal_tolerance[0])),
                  max(0.0, float(goal_tolerance[1])))
        )
        self.fg = fg or (lambda: True)
        self.focus = focus or (lambda: True)
        self.on_event = on_event or (lambda kind, data: None)
        self.tick = float(tick)
        self.max_seconds = float(max_seconds)
        self.replan_every = replan_every     # 每 N 步主动重规划一次（None=只在卡住时）
        # NavPipeline 给的 player_world 是人物中心(小地图黄点)，比脚底高约 96px；
        # 图节点/路径都是脚底坐标。规划与反馈前统一 +anchor_dy 还原成脚底。
        # 0 = 纯几何仿真（SimWorld 直接给脚底）。
        self.anchor_dy = float(anchor_dy)
        # walk_lead / jump_lead 透传给执行器：真机每格松键过冲 / 跳跃落点
        # 冲过头的提前量补偿（0 / None = 完全保持原行为，离线零回归）
        # speed_brake：在线测速 × 该延迟 = 自动提前松键量（0 = 关，离线零回归）
        # cruise：段内换步不松方向键（单步页连续巡航同款；默认关，离线零回归）
        _tol = {"walk_lead": walk_lead, "speed_brake": speed_brake,
                "cruise": bool(cruise)}
        if rope_jump_dx is None:
            rope_jump_dx = getattr(graph, "rope_jump_dx", 0.0)
        _tol["rope_jump_dx"] = max(0.0, float(rope_jump_dx or 0.0))
        if self.goal_tolerance is not None:
            _tol["goal_eps"] = self.goal_tolerance[0]
        if jump_lead is not None:
            _tol["jump_lead"] = jump_lead
        # jump_align：起跳前预对齐容差（None = 用 Pilot 默认 10px；0 = 关）
        if jump_align is not None:
            _tol["jump_align"] = jump_align
        # edge_slow：贴平台边缘降速微调区半径（None = Pilot 默认 60px；0 = 关）
        if edge_slow is not None:
            _tol["edge_slow"] = edge_slow
        self.pilot = Pilot(send, tol=_tol)
        self.start = None
        self.replans = 0
        self.frames = 0
        self.result = None
        self.history = []
        self.min_y = None
        self._lost = 0
        self._focus_lost = 0
        self._steps_since_replan = 0
        self._best_at_replan = None       # 上次重规划时的 min_y
        self._last_replan_pos = None      # 上次重规划时的位置
        self._stale_replans = 0           # 连续"原地打转"的重规划次数

    @staticmethod
    def _split_observe(got):
        """observe() 允许两种返回，统一拆成 (player_world, frame)：

          - (player_world, frame) 二元组，player_world 是 [x,y]/None；
          - 直接返回 player_world 本身（[x,y]、(x,y) 或 None）。

        关键是别把裸坐标 tuple (x, y) 误当成 (pw, frame) —— 那种情况 got[0]
        是 float，不满足下面的容器判断，会整体当作 player_world 返回。
        """
        if (isinstance(got, tuple) and len(got) == 2
                and (got[0] is None or isinstance(got[0], (tuple, list)))):
            return got[0], got[1]
        return got, None

    # ---- 规划 -----------------------------------------------------------
    def _plan_from(self, pw):
        plan_goal = self.goal
        recovery = getattr(self.graph, "edge_recovery", None)
        edge = recovery(pw) if callable(recovery) else None
        if edge is not None:
            direction, safe_point = edge
            inward = (float(plan_goal[0]) - float(pw[0])) * direction
            edge = ((direction, safe_point) if inward > 120.0 else None)
        if edge is not None:
            # 先走回最近的图内节点，再从正常 A* 继续。这个临时目标只用于
            # 脱困；_reached 仍对比用户原目标，因此到安全点后会自动续规划。
            _direction, plan_goal = edge
        ids, acts, cost = self.graph.path(pw, plan_goal)
        if ids is None:
            return None, None
        steps = self.graph.steps(
            ids, acts, start_xy=tuple(pw), goal_xy=plan_goal,
            continuous=True)
        info = {"cost": cost, "raw": len(acts), "steps": len(steps)}
        if edge is not None:
            info["recovery"] = list(plan_goal)
        return steps, info

    def _reached(self, pw):
        gx, gy = self.goal
        if self.goal_tolerance is None:
            return pw[1] <= gy + GOAL_Y_TOL and abs(pw[0] - gx) <= GOAL_X_TOL
        x_tol, y_tol = self.goal_tolerance
        if abs(pw[1] - gy) > y_tol or abs(pw[0] - gx) > x_tol:
            return False
        # 精确点击目标必须是“已经站稳在地面上”。只比较 y 会在下落/爬梯
        # 擦过目标高度时提前停机（最终停在目标上方 10~20px），用户看到的
        # 就是路线走完了但人物没真正落到点。
        md = getattr(self.graph, "md", None)
        ground_at = getattr(md, "ground_at", None)
        if ground_at is not None:
            return ground_at(pw[0], pw[1], tol=8.0, x_tol=8.0) is not None
        return True

    # ---- 单帧推进 -------------------------------------------------------
    def step_once(self, pw=None, frame=None, dt=None, force_dt=None):
        """跑一帧。pw/frame 可由外层直接喂（离线）；真机走 observe()。"""
        dt = self.tick if dt is None else float(dt)
        self.frames += 1
        if pw is None and frame is not None:
            pw, _ = self._split_observe(self.observe(frame=frame))
        elif pw is None and frame is None:
            pw, frame = self._split_observe(self.observe())

        # 人物中心 → 脚底（只在离线/真机统一做一次；pw 已是 (x,y) 元组/列表）
        if pw is not None and self.anchor_dy:
            pw = (float(pw[0]), float(pw[1]) + self.anchor_dy)

        if self.start is None and pw is not None:
            self.start = (pw[0], pw[1])
        if pw is not None:
            self.min_y = pw[1] if self.min_y is None else min(self.min_y, pw[1])

        # 1) 失焦：立刻松键，不发任何按键；连续太久就停机（不空转到超时）
        if not self.fg():
            self.pilot.release_all()
            self._lost = 0
            self._focus_lost += 1
            return {"state": "no_focus", "pos": pw,
                    "focus_lost": self._focus_lost}
        self._focus_lost = 0

        # 2) 定位丢失：松键等待
        if pw is None:
            self.pilot.release_all()
            self._lost += 1
            return {"state": "lost", "lost": self._lost}
        self._lost = 0

        # 3) 到达顶端。快速路线正在进行时，即使宽松的 CLI 目标带已经
        # 覆盖上半平台，也必须等组合动作真正落到点击位置才结束。
        step_action = (self.pilot.step or {}).get("action")
        active_fast = step_action == "fast_route"
        if step_action == "continuous_route":
            continuous_state = (getattr(
                self.pilot, "_continuous_route_state", None) or {})
            active_fast = continuous_state.get("current_action") == "fast_route"
        if self._reached(pw) and not active_fast:
            self.pilot.release_all()
            return {"state": "reached", "pos": list(pw), "frames": self.frames}

        # 4) 首次规划
        if not self.pilot.plan or self.pilot.step is None:
            steps, info = self._plan_from(pw)
            if not steps:
                self.pilot.release_all()
                return {"state": "unreachable", "pos": list(pw)}
            self.pilot.set_plan(steps)
            self.on_event("plan", dict(info, pos=list(pw), replan=self.replans))

        # 5) 执行一帧
        st = self.pilot.tick(pw, dt)
        self.history.append(st)
        state = st["state"]

        # 6) 卡住 / 计划走完 → 从当前实际位置重新 A*
        need_replan = False
        if state == "stuck":
            need_replan = True
            self.on_event("stuck", dict(st))
        elif state == "plan_done" and not self._reached(pw):
            need_replan = True
        elif state == "step_done":
            # 滚动时域：跳/爬/落这类动作，实际落点由物理决定，大概率和规划器给的
            # 节点不同 —— 完成后立刻从当前实际位置重新 A*，才不会沿着一张已经
            # 对不上的旧计划硬走。walk 是确定性的，沿用剩余计划省算力。
            if st.get("action") in REPLAN_ACTS:
                need_replan = True
            elif self.replan_every:
                self._steps_since_replan += 1
                if self._steps_since_replan >= self.replan_every:
                    need_replan = True
                    self._steps_since_replan = 0

        if need_replan:
            if self.replans >= MAX_REPLAN:
                self.pilot.release_all()
                return {"state": "gave_up", "pos": list(pw), "replans": self.replans}
            # 原地打转检测：必须「位置几乎没动」**且**「最高点没刷新」。
            # 只看 min_y 会误杀正常推进——min_y 是历史最低点，角色爬高后
            # 在同一高度附近小幅上下都不会刷新它。
            improved = (self._best_at_replan is None
                        or (self.min_y is not None
                            and self._best_at_replan - self.min_y
                            >= NO_PROGRESS_MIN_PX))
            moved = (self._last_replan_pos is None
                     or abs(pw[0] - self._last_replan_pos[0]) >= NO_PROGRESS_DX)
            if improved or moved:
                self._stale_replans = 0
            else:
                self._stale_replans += 1
            if improved:
                self._best_at_replan = self.min_y
            self._last_replan_pos = (float(pw[0]), float(pw[1]))
            if self._stale_replans >= NO_PROGRESS_REPLANS:
                self.pilot.release_all()
                return {"state": "no_progress", "pos": list(pw),
                        "replans": self.replans,
                        "min_y": self.min_y,
                        "stale_replans": self._stale_replans}
            steps, info = self._plan_from(pw)
            if not steps:
                self.pilot.release_all()
                return {"state": "unreachable", "pos": list(pw)}
            self.pilot.release_all()
            self.pilot.set_plan(steps)
            self.replans += 1
            self.on_event("replan", dict(info, pos=list(pw), replan=self.replans))

        return st

    # ---- 完整运行 -------------------------------------------------------
    def run(self, clock=None, max_frames=None):
        """跑到到达/放弃/超时。clock: 返回 (pw, frame) 或 pw 的可调用（离线注入）。

        真机留空：内部用 wall-clock 调 observe()；离线传 SimWorld 包装。
        """
        t0 = time.perf_counter()
        self.focus()
        last = None
        prev = None
        while True:
            if clock is not None:
                pw, _ = self._split_observe(clock())
                st = self.step_once(pw=pw, frame=None, dt=self.tick)
                # 离线：让物理世界按 dt 前进（由 clock 自己负责，或 world.advance）
            else:
                # 真机：用真实帧间隔驱动逻辑时钟（含抓屏+定位耗时），Pilot 的
                # 超时/落地稳定窗口/Alt 脉冲才与墙钟同步。钳位防抖：至少 tick
                # （sleep 已保证帧间隔），最多 0.15s（卡顿/失焦回来别一步跨太多）。
                now = time.perf_counter()
                dt = self.tick if prev is None else min(0.15, max(self.tick, now - prev))
                prev = now
                st = self.step_once(dt=dt)
            last = st
            if st["state"] in ("reached", "gave_up", "unreachable",
                               "no_progress"):
                break
            if st.get("focus_lost", 0) >= FOCUS_LOST_LIMIT:
                self.pilot.release_all()
                last = {"state": "focus_lost", "pos": st.get("pos"),
                        "focus_lost_frames": st["focus_lost"]}
                break
            if self.max_seconds and (time.perf_counter() - t0) > self.max_seconds:
                self.pilot.release_all()
                last = {"state": "timeout", "pos": st.get("pos")}
                break
            if max_frames and self.frames >= max_frames:
                self.pilot.release_all()
                last = {"state": "max_frames", "pos": st.get("pos")}
                break
            if clock is None:
                time.sleep(self.tick)
        self.pilot.release_all()
        self.result = dict(last, frames=self.frames, replans=self.replans,
                           min_y=self.min_y, start=self.start,
                           elapsed=round(time.perf_counter() - t0, 2))
        return self.result
