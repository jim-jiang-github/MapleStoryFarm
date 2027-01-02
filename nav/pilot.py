# -*- coding: utf-8 -*-
"""动作执行器：把 NavGraph.steps() 的每一步翻译成真实按键，靠定位反馈闭环推进。

键位（用户拍板）：方向键 上/下/左/右 = 人物上下左右，Alt = 跳。
  walk   按住 左/右 一直到 x 到达目标
  jump   按住 朝向方向 + 点一下 Alt（起跳），空中按 x 反馈松/续方向，落地判完成
          —— 只有 NavGraph.jump_feasible() 判为可行的跳才会进计划，够不到的距离
             规划器根本不会连边（「自己判断哪些跳得上去」）
         二段跳步（air_jumps=2）在确认离地后会保持方向再点一次 Alt
  climb  向上抓绳时在 rope_jump_dx 窗口内提前朝绳心斜跳并按 上 抓绳；
         已站在绳心附近才直接按 上，绳底悬空时原地起跳。下绳按 下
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

import threading
import time
from collections import deque

from nav.navgraph import VERTICAL_JUMP_DX      # 垂直跳阈值单一来源在规划器

# ---- 手感/容差参数（世界像素、秒） ----------------------------------------
LEFT, RIGHT, UP, DOWN, JUMP = "left", "right", "up", "down", "jump"

ARRIVE_X = 14.0          # walk 到达 x 的容差
JUMP_ARRIVE_X = 22.0     # jump 空中接近目标 x 就松方向（避免冲过平台）
WALK_NUDGE_EPS = 4.0     # 微调步的紧到达容差：整步长度比正常到达余量还短时，
                         # 沿用 arrive_x 会在第一帧就判「已到达」、方向键一下
                         # 不按（真机 2026-11-21：Δ8px 的垂直跳锚点对齐步原地
                         # 判 done，闸门看到 dx=12.5 判「非垂直非45°」
                         # IMPOSSIBLE 死循环）。微调步收紧到 4px 逼它真的
                         # 走过去；短脉冲惯性小，冲过目标由「越线即到」兜住。
WALK_NUDGE_CROSS = 16.0  # 微调步越线判定的过冲上限（正常步 45）
JUMP_ALIGN_X = 10.0      # 起跳前预对齐容差：jump 步按下 Alt 前先核对实际站位
                         # 与规划起跳点 from[0] 的偏差；超过就先微调走过去、
                         # 停住再跳。真机 2026-11-22：跳板起跳点贴平台边缘，
                         # walk 的到达余量+越线容忍+惯性会让人直接走出边缘
                         # 掉下去 —— 现在跳板接近步收紧 + 起跳前预对齐双保险。
JUMP_SETTLE_FRAMES = 2   # 起跳前 x 连续静止帧数：别带着步行惯性起跳
JUMP_SETTLE_MOVE = 3.0   # 单帧横移 > 此值算还在滑行（避开机位噪声）
JUMP_PLATEAU_SEC = 0.5   # 跳到顶点就是平台面时，y 稳定这么久可判落地
# ---- 边缘降速微调（真机 2026-11-22 用户要求） ----------------------------
# 全速巡航冲到贴边起跳点，即使提前松键，惯性仍会滑 15~20px 直接出边缘。
# 解法：跳板接近步进入「离平台边缘 EDGE_SLOW px」后，不再持续按住方向键，
# 改成短脉冲点按（按 EDGE_TAP 秒、松 EDGE_PERIOD-EDGE_TAP 秒），人物低速
# 挪到起跳点，松键时速度本来就低、过冲自然小 —— 这就是「到边缘自动降速
# 微调」。EDGE_SLOW=0 关闭（旧行为）。边缘坐标由规划器写进 step 的
# edge_lo/edge_hi（起点所在 foothold 的 x 范围），执行层不依赖地图。
EDGE_SLOW = 60.0         # 离行走方向侧平台边缘多少 px 内开始降速（默认 60）
EDGE_TAP = 0.05          # 慢速区每次点按方向键的时长（秒）
EDGE_PERIOD = 0.16       # 点按周期（秒）；占空比 ≈31%，速度降到约 1/3
PRECISION_NUDGE_MAX = 60.0  # 停止后剩下这么短的定位步，用“点一下→等响应”逼近
PRECISION_TAIL_MAX = 32.0   # 普通终点只 precision_walk 最后 32px；更远交给预测刹车连续走
PRECISION_JUMP_MAX = 28.0   # 跳板起跳点只在最后 28px 进入点按精定位；
                            # 60px 就开始逐次点按会明显拖慢并放大抖动。
PRECISION_PULSE_GAP = 0.28  # 一次方向点按后的最短等待；真机可见响应约 0.1~0.2s
PRECISION_STILL = 0.08      # 画面连续静止这么久才允许下一次点按（防滑行中连按）
PRECISION_TAP_MS = 40.0     # 硬件/系统层短按时长；控制帧脉冲会多按住一整个 tick
PRECISION_EPS = 4.0         # 精定位到达阈值
PRECISION_GOAL_EPS = 20.0   # 点击终点的默认验收带；调用方可传自己的目标容差
PRECISION_BRAKE_SPEED = 24.0  # 进入精定位时速度还超过此值就先松键滑停，
                              # 否则会带着惯性点一下直接冲过目标再退回来。
PRECISION_TIMEOUT = 20.0    # 精定位按脉冲节拍逐次收敛，不能用普通连续行走的 4 秒超时
LAND_Y = 26.0            # jump/drop 落地 y 容差
LAND_X = 16.0            # jump 提前完成判定的 x 容差（空中掠过目标高度不算）
LAND_STABLE = 4.0        # y 连续变化小于这个才算站稳（排除空中掠过目标高度）
CLIMB_DONE_Y = 3.0       # 爬绳到达 rope 顶端/底端的容差；顶端要继续按上直到
                        # 真正翻上平台，差 9px 松键会挂在梯顶按右不动
ROPE_ALIGN_X = 16.0      # 抓绳后锁存/起步在绳上的横向定位容差
ROPE_GRAB_X = 4.0        # 离绳 ≤ 此值才视为精确贴合（空中补方向阈值）
ROPE_STALL_SEC = 0.7     # 按住上却这么久没净上升 -> 判定够不到绳，跳起来再抓。
ROPE_ALIGN_SPEED = 12.0  # 绳心精调前速度降到此值以下，避免带着滑行惯性过冲
#   必须 < 卡住检测的 0.9s 窗口（STUCK_WINDOW*0.75），否则「干按上不动」的
#   停顿会被 stuck 先判死，补跳永远等不到（真机绳底悬空 23px 实测死锁）。
ROPE_JUMP_GAP = 6.0      # 绳底比脚底高出这个数 → 站着肯定够不到，立刻起跳抓
ROPE_RISE_MIN = 20.0     # 视为"真的在往上爬"的最小净上升像素
# 真机试跑暴露：角色爬到绳顶会站上旁边平台，脚底 y 往往比 rope 端点低 40~50px，
# 硬等 y<=端点 永远不成立 -> 顶着 up 到 stuck -> 跳回底层 -> 死循环。
# 与 jump/drop 同一套哲学：净上升够 + 站稳即完成，外层从实际位置重新 A*。
CLIMB_SETTLE_RISE = 60.0   # 允许"站稳即完成"的最小净上升
CLIMB_SETTLE_SEC = 0.6     # 起步 0.6s 内不判站稳（避免爬绳中途短暂停顿误判）
CLIMB_TOP_BAND = 60.0      # 站稳完成只认绳顶附近：绳顶自动翻平台后脚底
                           # 可比端点多出几十像素，但不能把半空短暂停顿当成
                           # 已经爬到顶（那会提前松上键滑回绳底）。
CLIMB_TOP_FRAMES = 3       # 绳顶连续命中才松上键：真机松键后还会自动翻上平台
CLIMB_TOP_DISMOUNT_BAND = 22.0  # 卡在绳顶下方十几像素时主动朝下一跳方向翻台
JUMP_TAP_SEC = 0.18      # 真机约 15 FPS 时至少覆盖两到三帧，避免短脉冲被漏掉
DOUBLE_JUMP_SECOND_DELAY = 0.24  # 首跳按住 180ms，再留约 60ms 释放间隔
DOUBLE_JUMP_RETRY = 0.22         # 首次点跳完全没离地时重新点跳
DOUBLE_JUMP_LEAD = 8.0           # 只留最后几像素余量，不能提前松键停在缝里
ROPE_JUMP_RETRY = 0.55   # 抓绳够不到时，隔多久补一次跳
ROPE_RETRY_LAUNCH_DX = 48.0
ROPE_RETRY_FINAL_DX = 8.0
ROPE_RETRY_STILL_FRAMES = 2
ROPE_GRIP_HOLD_SEC = 0.60   # 持续离地这么久才算真正抓上绳（普通单跳滞空约 0.56s）
JUMP_AIR_GLIDE = 0.12    # 空中松方向后的残余漂移时间（秒）：实测速度越快
                         # 提前量越大，避免落窄平台时惯性滑出边缘。
# 上升段抓屏延迟+松键后漂移的真机实测约 0.24s（125px/s × 0.24s≈30px）。
# 落点窄到 37px 时，旧 0.12s 会固定多滑 15px，正好从平台内沿滑到端点外。
JUMP_RISE_GLIDE = 0.24
DROP_THRU_DELAY = 0.15   # 下穿软平台：先按住「下」这么久再点跳（下+跳落穿）
DROP_THRU_RETRY = 0.55   # 点跳后没穿下去（没离地），隔多久补一次跳
# 在线速度辨识 / 自动预测刹车：从连续帧位移测出人物真实水平速度，
# 松键后的惯性过冲量 = v * speed_brake，用它自动算提前松键量，
# 就不用再人工标定「一格多走几像素」。默认 speed_brake=0 完全关闭。
SPEED_WINDOW = 0.45      # 测速滑动窗口（秒）
SPEED_MIN_SAMPLES = 4    # 窗口内至少这么多帧才估计
SPEED_MIN_SPAN = 0.12    # 窗口至少跨这么久才估速，避免短基线放大定位噪声
SPEED_MIN_DRIFT = 24.0   # 窗口净位移折算速度低于此值视为原地抖动
SPEED_MAX = 260.0        # 速度上限 px/s：超过视为定位跳变/传送，不采信
                         # 本机标定常速约 137px/s；600 会把一次定位跳帧
                         # 当成 400px/s 的瞬时速度，预测刹车直接把长巡航
                         # 在离终点百余像素处判完成。
BRAKE_LAG_MAX = 0.50     # speed_brake 上限（秒，含输入/画面响应延迟）

# 每类动作的超时（秒），超时即判 stuck
TIMEOUT = {"walk": 4.0, "jump": 4.0, "climb": 8.0, "drop": 3.0,
           "fast_route": 12.0, "continuous_route": 120.0}
STUCK_WINDOW = 1.2       # 观察窗口
STUCK_MOVE = 7.0         # 窗口内最大位移小于这个 = 卡住
TRACE_MAX = 120          # 执行轨迹环形缓冲条数（20Hz 下约 6 秒窗口）
KEY_ABBR = {"left": "L", "right": "R", "up": "U", "down": "D", "jump": "J"}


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

    def __init__(self, sender, tol=None, clock=None, sleeper=None,
                 cancel=None):
        self.sender = sender
        self.tol = tol or {}
        # 连续路线按真实时间控制长按和测速；外层轮询可能因截屏/定位变慢，
        # 不能把固定 33ms 的逻辑步长当成真实按键时长。普通动作保持原逻辑时钟。
        self._clock = time.monotonic if clock is None else clock
        self._sleep = time.sleep if sleeper is None else sleeper
        self._cancel = cancel
        self._io_lock = threading.RLock()
        # tol 以前只是预留口子没接线。walk_lead = 提前松键量：真机松开方向键后
        # 角色还会惯性前冲几像素，每格实际位移比规划目标多一点点、逐步累积
        # 就越走越偏。到达判定提前 walk_lead 触发，正好抵消这段过冲。
        # 默认 0 = 完全保持原行为（离线/自测零回归）。
        self.walk_lead = max(0.0, float(self.tol.get("walk_lead", 0.0)))
        self.arrive_x = ARRIVE_X + self.walk_lead
        # jump_lead = 跳跃空中提前松方向量：空中离目标 x 还剩这么多就松开
        # 方向键（真机空中按键有持续推力，贴着目标才松会冲过落点）。默认
        # JUMP_ARRIVE_X=22 保持原行为；落点总是冲过头就调大，落不到就调小。
        self.jump_lead = max(0.0, float(self.tol.get("jump_lead", JUMP_ARRIVE_X)))
        # jump_lead_trim = 落点自学习修正量：每次斜跳落地后量「实际落点
        # 相对目标沿跳向偏了多少」，偏太多就加 trim（更早松方向）、
        # 落不到就减。由上层（navdbg / AutoRunner）写回 tol，运行时收敛。
        self.jump_lead_trim = float(self.tol.get("jump_lead_trim", 0.0))
        # 实测标定值：空中横速与落地稳态步速。没有在线样本时也有一份
        # 可信初值；运行时测到当前角色的速度后仍会覆盖，兼容切换角色。
        self.jump_air_speed = max(
            0.0, float(self.tol.get("jump_air_speed", 0.0) or 0.0))
        calibrated_walk_speed = max(
            0.0, float(self.tol.get("walk_speed", 0.0) or 0.0))
        self.jump_dev = None            # 最近一次斜跳的落点偏差（+ = 冲过头）
        # jump_align = 起跳前预对齐容差：jump 步按下 Alt 前先核对实际站位与
        # 规划起跳点 from[0] 的偏差，超过就先微调走过去、停住再跳；已越过
        # 起跳点（朝跳的方向=边缘侧）时立刻原地起跳，绝不继续走。0 = 旧行为
        # （一到 jump 步立即起跳，站位全靠前面的 walk 步碰运气）。
        self.jump_align = max(0.0, float(self.tol.get("jump_align",
                                                      JUMP_ALIGN_X)))
        # 真机导航会在对齐步后等更久，确保输入/画面延迟期间已经产生的
        # 地面惯性完全走完；离线/旧调用保持 2 帧零回归。
        self.jump_settle_frames = max(
            1, int(self.tol.get("jump_settle_frames", JUMP_SETTLE_FRAMES)))
        # edge_slow = 边缘降速区半径（px）：跳板接近步里，人离行走方向侧
        # 平台边缘 ≤ 该值时改用短脉冲点按降速微调，避免全速冲到边缘 +
        # 松键惯性滑出去掉落。0 = 关闭（旧行为）。默认 60。
        self.edge_slow = min(200.0, max(0.0,
                            float(self.tol.get("edge_slow", EDGE_SLOW))))
        # rope_jump_dx：向上爬绳时，进入绳心这么远就提前朝绳斜跳抓取。
        # 0 = 关闭提前斜跳，回到精确走到绳心再按上的兼容模式。
        self.rope_jump_dx = max(0.0, float(self.tol.get("rope_jump_dx", 0.0)))
        # 连续巡航：一次 set_plan 里多个同向 walk 步连着跑，段内换步**不松
        # 方向键**（AutoRunner 同款语义）。只由单步页自动寻路的巡航段开启，
        # 默认关 = 旧行为（每步松键停下）。
        self.cruise = bool(self.tol.get("cruise", False))
        # 在线测速 → 自动预测刹车：松键后人物还会按当前速度惯性前冲一小段，
        # 提前量 = 实测速度 v(px/s) × speed_brake(秒)。0 = 关闭（离线零回归），
        # 页面/CLI 传 0.10 左右；walk_lead 仍可作额外人工微调叠加。
        self.brake_lag = min(BRAKE_LAG_MAX,
                             max(0.0, float(self.tol.get("speed_brake", 0.0))))
        self.precision_goal_eps = max(
            PRECISION_EPS,
            float(self.tol.get("goal_eps", PRECISION_GOAL_EPS) or 0.0))
        self.speed = calibrated_walk_speed  # 在线测速未出时的标定初值
        self.current_speed = 0.0      # 滑动窗口的稳健速度；松键滑行时也会下降
        self._speed_hist = deque()    # (total_t, x)，平地行走/滑行采样
        self._held = set()
        self._pulses = {}          # name -> 剩余按住秒数（Alt 点按用）
        self._peak_y = None        # 本步最高点（y 最小），判「已从顶点下降」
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
        # 执行轨迹：每帧一行「时间 动作 (x,y) [键] 进度」，stuck 后回看最后
        # 几帧就知道卡住时人物在哪、按着什么键、动作进行到哪一步。
        self.trace = deque(maxlen=TRACE_MAX)
        self.note = ""               # 本帧动作进度摘要（_control 里填）
        self._fast_route_state = None
        self._continuous_route_state = None
        self._nudge_phase = None     # None / pressing / settling
        self._nudge_timer = 0.0
        self._nudge_still = 0.0
        self._nudge_last_x = None
        self._precision_active = False
        self._drop_still_n = 0
        self._climb_top_n = 0
        self._dismount_sent = False
        self._dismount_dir = 0
        self._dismount_t = 0.0

    # ---- 键输出 ---------------------------------------------------------
    def _apply(self, want, resend=()):
        with self._io_lock:
            return self._apply_locked(want, resend)

    def _apply_locked(self, want, resend=()):
        """把 want(集合) 与当前按住状态做差；并把 Alt 脉冲叠加进去。"""
        target = set(want)
        resend_names = set(resend or ())
        if self._stop_requested():
            # 急停信号先于调试器总锁置位；当前 tick 即使拿着旧计划，也绝不
            # 能在取消后又把刚松开的键重新按下。
            target = set()
            resend = ()
            resend_names.clear()
            self._pulses.clear()
        # 脉冲还剩时间的键，这一帧也保持按下
        for name, left in list(self._pulses.items()):
            if left > 0:
                target.add(name)
                # 真机 15 FPS 的定位周期里，单帧 HID 状态可能被游戏漏掉。
                # 已验证脚本会在点跳时立即重发一次完整状态；跳跃脉冲同样
                # 纳入强制重发，不能只重发持续按住的方向键。
                resend_names.add(name)
        def send(name, down, force=False):
            if force:
                try:
                    return self.sender(name, down, force=True)
                except TypeError:
                    pass
            return self.sender(name, down)

        for name in sorted(self._held - target):
            # 强制抬起即使本地状态已清也要再发一次，避免 CH9329 偶发漏帧后
            # 机端仍把方向键或跳跃键当成按住。
            send(name, False, force=True)
        # 按键顺序硬约束：斜跳必须「先按住方向键，再按跳」——按下顺序
        # 里 jump 永远排最后（_pulse 曾在这里抢先发跳，导致先跳后按方向，
        # 人物朝反方向飞出平台；真机 2026-11-22）。
        for name in sorted(target - self._held, key=lambda k: (k == "jump", k)):
            self.sender(name, True)
        for name in sorted(resend_names & target):
            # 连续路线按帧重发完整状态。普通动作仍只在状态变化时发帧，
            # 默认行为不受影响。
            send(name, True, force=True)
        self._held = target

    def _stop_requested(self):
        return bool(self._cancel is not None and self._cancel.is_set())

    def _interruptible_sleep(self, seconds):
        """等待若干秒；存在急停信号时最多 20ms 就会醒来。"""
        seconds = max(0.0, float(seconds))
        if self._cancel is None:
            self._sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while not self._stop_requested():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            self._cancel.wait(min(0.02, remaining))

    def _pulse(self, name, sec=JUMP_TAP_SEC):
        """预约一次点按：本帧由 _apply 按正确顺序按下，sec 秒后自动抬起。"""
        self._pulses[name] = sec

    def _tick_pulses(self, dt):
        for name in list(self._pulses):
            self._pulses[name] -= dt
            if self._pulses[name] <= 0:
                del self._pulses[name]
                # 抬起在 _apply 里按集合差自动完成

    def release_all(self):
        with self._io_lock:
            for name in sorted(self._held):
                self.sender(name, False)
            self._held.clear()
            self._pulses.clear()
            self._precision_active = False
            self.released = True

    def _trace_add(self, tag, x=None, y=None, keys=""):
        """往执行轨迹里记一行。keys 传缩写串（如 "DL"=下+左），"-"=已松键。"""
        pos = f"({x:.0f},{y:.0f})" if x is not None else ""
        self.trace.append(f"t={self.total_t:6.2f} {tag:<14} {pos:<14} "
                          f"[{keys}] {self.note}".rstrip())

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
        # set_plan 只能带 None 初始化；begin 知道真实起步坐标时再初始化
        # 一次，让 CLIMB 能判断「起步已在绳上」并直接锁存对齐。
        self._begin_step(player_world)

    def _begin_step(self, player_world, step=None, keep_journey=False):
        control_step = self.step if step is None else step
        self.t = 0.0
        self.jumped = False
        self.last_jump_t = -99.0
        self._jump_started_t = None
        self._double_jump_pending = False
        self._double_jump_used = False
        self.note = ""
        self._fast_route_state = None
        if not keep_journey:
            self._continuous_route_state = None
        if control_step and control_step.get("action") == "fast_route":
            self._fast_route_state = {
                "stage": "ground",
                "rope_y0": player_world[1] if player_world else None,
                "rope_best_y": player_world[1] if player_world else None,
                "jump_until": 0.0,
                "jump_started": None,
                "y_peak": None,
                "land_y": deque(maxlen=3),
                "rope_prev_x": None,
                "rope_vx": 0.0,
                "cross_released": False,
                "cross_prev_x": None,
                "cross_step": 8.0,
                "cross_xs": deque(maxlen=3),
            }
        if (control_step
                and control_step.get("action") == "continuous_route"):
            substeps = [dict(st, _continuous=True)
                        for st in control_step.get("steps") or []]
            self._continuous_route_state = {
                "substeps": substeps,
                "index": 0,
                "primed": False,
                "started": self._clock(),
                "sub_started": self._clock(),
                "current_action": (substeps[0]["action"]
                                   if substeps else "continuous_route"),
            }
        self._nudge_phase = None
        self._nudge_timer = 0.0
        self._nudge_still = 0.0
        self._nudge_last_x = None
        self._precision_active = False
        self._drop_still_n = 0
        self._climb_top_n = 0
        self.hist.clear()
        self._ys = deque(maxlen=8)       # y 稳定窗口，必须每步清空
        self._peak_y = None
        self._y0 = None                  # 本步起始 y（判「离地又落地」）
        self._jump_settle_n = self.jump_settle_frames
        self._prejump_walked = False     # 本步是否刚做过起跳前横移对齐
        self._y_stable_t = 0.0
        self.rise = 0.0                 # 本步最大上升量
        self.fall = 0.0                 # 本步最大下落量
        self._rope_started_on = False   # 起步坐标已在绳身上（不再跳抓补步）
        # 爬绳专用：对齐锁存 + 抓绳失败检测（真机 45s 试跑暴露的问题）
        self._rope_aligned = False      # 一旦对齐就锁住，不再因 x 噪声退回左右
        self._rope_y0 = None            # 进入爬绳时的 y，用来算净上升
        self._rope_best_y = None        # 爬绳过程中的最小 y（最高点）
        self._rope_dir0 = 0             # 斜跳抓绳时朝绳方向（避免越过绳心）
        self._rope_passed = False       # 空中已越过绳心，只按上不再推方向
        self._rope_xerr_t = 0.0         # 锁存后 x 持续偏离绳心的累计时长
        self._rope_xerr_y0 = None       # 偏离窗口起点的 y（判断有没有净上升）
        self._climb_lastx = None        # 上一帧 x（判断爬绳时还在滑行）
        self._climb_moving = False      # 本帧是否仍在明显移动（>2px/帧）
        self._grab_n = 0                # 本步跳抓绳的次数（诊断用）
        self._rope_grab_phase = ""      # air / approach / settle
        self._rope_grab_land_n = 0
        self._rope_grab_still_n = 0
        self._rope_grab_prev_y = None
        self._rope_grab_target_dx = 0.0
        self._rope_launch_y = None      # 最近一次真正起跳时的地面 y
        self._rope_hold_t = 0.0         # 持续处于离地高度的时长
        self._climb_prev_y = None
        # 起步就在绳上：CLIMB 步开始时脚底已在 rope x/y 范围内，直接锁存
        # 对齐并开始爬。否则定位 x 的一次抖动会被当成「还没抓绳」，反复
        # 触发斜跳抓绳，把本来应该按上爬的一步耗到超时。
        if (player_world and control_step
                and control_step["action"] == "climb"
                and control_step.get("rope_x") is not None):
            rx = float(control_step["rope_x"])
            ya, yb = control_step.get("rope") or (None, None)
            x0, y0 = player_world[0], player_world[1]
            if (ya is not None and abs(x0 - rx) <= ROPE_ALIGN_X
                    and min(ya, yb) + 8 <= y0 <= max(ya, yb) - 8):
                self._rope_aligned = True
                self._rope_y0 = y0
                self._rope_best_y = y0
                # 只确认了“人在绳的几何范围内”，还不能证明已经抓住绳。
                # 需要先观察到净上升，才能把 _rope_started_on 锁成 True；
                # 否则经过绳身但没抓牢时，会永久跳过补跳分支，直到 STUCK。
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

    # ---- 斜跳抓绳 ---------------------------------------------------------
    def _rope_jump_grab(self, x, delta, y, dt):
        """离绳还有一段距离时，朝绳心斜跳并按住上去抓。

        旧实现会先走到离绳几像素，再故意向外退，最后重新斜跳。这里不再
        后退：进入 rope_jump_dx 窗口就直接从当前位置起跳。空中朝绳心推
        方向，接近或越过绳心就松开方向键，只保留 Up 抓绳。
        """
        launch_dx = max(
            0.0,
            float((self.step or {}).get("side_launch_dx")
                  or self.rope_jump_dx),
        )
        if self._rope_y0 is None:
            self._rope_y0 = y
            self._rope_best_y = y
            self._rope_dir0 = 1 if delta > 0 else -1
            self._rope_passed = False
            self._rope_launch_y = y
        prev_y = self._rope_grab_prev_y
        self._rope_grab_prev_y = y
        self._rope_best_y = min(self._rope_best_y, y)
        rised = self._rope_y0 - self._rope_best_y
        prev_x = getattr(self, "_prev_x", None)
        x_stable = prev_x is None or abs(x - prev_x) <= 3.0

        # 真的升到绳上后锁存对齐。用横向距离约束，避免只看起跳弧线
        # 上升 20px 就把一次抓空的跳跃误判为已抓住；空中方向修正一直
        # 按到绳心 7px 内。还要 x 连续帧基本静止：斜跳横穿绳子时也会
        # 短暂经过 7px 内且高度上升，但下一帧会继续飞出去（真机 2026-12-24
        # 实测在 x=977 误确认，随后飞到 x=1043 才发现其实没抓住）。
        grab_x = ROPE_GRAB_X + 3.0
        if rised >= ROPE_RISE_MIN and abs(delta) <= grab_x and x_stable:
            self._rope_aligned = True
            # 真正抓到绳后锁死补跳，避免攀爬阶段重复发送 Jump 把人物震下绳。
            self._rope_started_on = True
            self._rope_y0 = self._rope_best_y
            self._rope_grab_phase = "aligned"
            return False, {UP}

        # 从远处斜跳仍是首选。只有真的落回起跳面、确认这次没有抓上后，
        # 才改为走近再跳。旧逻辑会在原地按固定间隔持续重跳，人在最大
        # 跳距边缘时可能连续十几次抓空，既耗时也不收敛。
        if not self._rope_grab_phase:
            self._rope_grab_phase = "air"
            self._rope_grab_prev_y = y
            self._rope_land_n = 0

        if self._rope_grab_phase == "air":
            y_stable = (prev_y is not None
                        and abs(y - prev_y) <= 3.0)
            launch_y = (self._rope_launch_y
                        if self._rope_launch_y is not None
                        else self._rope_y0)
            landed = (self._grab_n > 0
                      and self.t - self.last_jump_t >= ROPE_JUMP_RETRY
                      and y >= launch_y - 8.0
                      and y_stable)
            self._rope_grab_land_n = (
                self._rope_grab_land_n + 1 if landed else 0)
            if self._rope_grab_land_n >= 2:
                # 第一次失败后先回到规划给出的安全起跳窗内；再失败则到
                # 绳底附近做垂直起跳抓绳。新导航步骤带 side_launch_dx，
                # 会把这个窗口继续收近；旧步骤仍兼容原来的约 48px 重试。
                if self._grab_n <= 1:
                    self._rope_grab_target_dx = (
                        min(ROPE_RETRY_LAUNCH_DX, launch_dx)
                        if launch_dx > 0.0 else ROPE_RETRY_LAUNCH_DX)
                else:
                    self._rope_grab_target_dx = ROPE_RETRY_FINAL_DX
                self._rope_grab_phase = "approach"
                self._rope_grab_still_n = 0
                self.jumped = False
                self._rope_y0 = y
                self._rope_best_y = y
                self._rope_launch_y = y
                self._rope_hold_t = 0.0
                self._rope_passed = False

        if self._rope_grab_phase == "approach":
            dirk = _dir_key(delta)
            if abs(delta) > self._rope_grab_target_dx + 4.0:
                self._rope_grab_still_n = 0
                self.note = (f"jumpgrab retry approach d={abs(delta):.0f} "
                             f"target={self._rope_grab_target_dx:.0f}")
                return False, ({dirk} if dirk else set())
            self._rope_grab_phase = "settle"

        if self._rope_grab_phase == "settle":
            self._rope_grab_still_n = (
                self._rope_grab_still_n + 1 if x_stable else 0)
            if self._rope_grab_still_n < ROPE_RETRY_STILL_FRAMES:
                self.note = (f"jumpgrab retry settle d={abs(delta):.0f} "
                             f"n={self._rope_grab_still_n}")
                return False, set()
            self._rope_grab_phase = "air"
            self._rope_grab_land_n = 0
            self._rope_grab_prev_y = y
            self._rope_y0 = y
            self._rope_best_y = y
            self._rope_launch_y = y
            self._rope_hold_t = 0.0
            self._rope_dir0 = 1 if delta > 0 else -1
            self._rope_passed = False
            self._rope_grab_still_n = 0
            self._pulse(JUMP)
            self.jumped = True
            self.last_jump_t = self.t
            self._grab_n += 1
            self.note = (f"jumpgrab retry n={self._grab_n} "
                         f"d={abs(delta):.0f}")
            want = {UP}
            dirk = _dir_key(delta)
            if dirk and abs(delta) > grab_x:
                want.add(dirk)
            return False, want

        want = {UP}
        dirk = _dir_key(delta)
        if not self._rope_passed and delta * self._rope_dir0 < 0:
            self._rope_passed = True
        # 空中方向修正一直保持到绳心 7px 内。停得太早（旧版 16px）会让
        # 斜跳差十几像素根本够不到绳，落地后又补跳，看起来像「抓住又跳下来」。
        # 越过绳心后仍要朝绳心反向修正；旧逻辑一旦 passed 就永久松方向，
        # 人物会越过绳子落到另一侧并只剩 Up，表现为原地停住。
        if dirk and abs(delta) > grab_x:
            want.add(dirk)

        if not self.jumped:
            self._pulse(JUMP)
            self.jumped = True
            self.last_jump_t = self.t
            self._grab_n += 1
        self.note = (f"jumpgrab n={self._grab_n} d={abs(delta):.0f} "
                     f"rise={rised:.0f}")
        return False, want

    def _rope_dismount_dir(self, st):
        """绳顶翻台方向：优先跟下一步走/跳的方向，缺省选平台余量更大的一侧。"""
        rx = float(st.get("rope_x", self.step.get("to", (0.0, 0.0))[0]))
        for nxt in self.plan[self.i + 1:self.i + 3]:
            if nxt.get("action") not in ("walk", "jump", "drop"):
                continue
            target_x = float(nxt.get("to", (rx, 0.0))[0])
            if abs(target_x - rx) > 4.0:
                return 1 if target_x > rx else -1
        lo = float(st.get("edge_lo", rx - 60.0))
        hi = float(st.get("edge_hi", rx + 60.0))
        return -1 if rx - lo > hi - rx else 1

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

        if self._stop_requested():
            self._apply(set())
            self.status = {"state": "cancelled", "i": self.i,
                           "n": len(self.plan), "pos": (list(player_world)
                           if player_world is not None else None)}
            return self.status

        if player_world is None:
            self._apply(set())
            self._trace_add("lost", keys="-")
            self.status = {"state": "lost", "i": self.i, "n": len(self.plan)}
            return self.status
        x, y = float(player_world[0]), float(player_world[1])
        self._prev_x = getattr(self, "_last_x", None)
        self._last_x = x

        if self.step is None:
            self._apply(set())
            self.status = {"state": "plan_done", "i": self.i,
                           "n": len(self.plan), "pos": [x, y]}
            return self.status

        st = self.step
        self.t += dt
        act = st["action"]

        # 精定位本来就按“一次短脉冲 → 等画面稳定 → 再补一下”的节拍推进。
        # 真机上 40ms 脉冲常常只移动 1~3px，普通 1.2 秒/<7px 的卡住判据会
        # 在正常收敛途中把路线打断。精定位单独用更长的总超时，期间不跑
        # 连续动作的卡住检测；脉冲仍会被总超时兜底，失联不会永久循环。
        limit = (PRECISION_TIMEOUT if self._precision_active
                 else TIMEOUT.get(act, 4.0))
        if act == "walk" and not self._precision_active:
            # 巡航会按同向连续段合并，一步可能跨几百像素。固定 4 秒会把
            # 正常行走误报成卡住；按本步总长度和已标定步速留出启动余量。
            span = max(abs(float(st["to"][0]) - float(st["from"][0])),
                       abs(float(st["to"][0]) - x))
            speed = max(40.0, float(self.speed or 0.0))
            limit = max(limit, span / speed + 2.0)
        # 跳跃只有约 0.6s，但全景配准/名字牌在腾空时可能短暂冻结 1s 左右。
        # 把这种「没有新定位」当成 1.2s 原地停滞，会刚起跳就松键重规划。
        # 跳跃改由 2.2s 总超时兜底，定位恢复后仍按真实弧线继续闭环。
        stuck = (False if self._precision_active
                 or act in ("jump", "drop", "fast_route",
                            "continuous_route")
                 else self._stuck(self.total_t, x, y))
        if self.t > limit or stuck:
            why = (f"超时>{limit:.0f}s" if self.t > limit
                   else f"停滞{STUCK_WINDOW:.1f}s位移<{STUCK_MOVE:.0f}px")
            held = sorted(self._held)
            self._apply(set())
            self._trace_add(f"STUCK:{why}", x, y, "-")
            self.status = {"state": "stuck", "i": self.i, "n": len(self.plan),
                           "action": act, "pos": [x, y],
                           "t": round(self.t, 2), "why": why, "keys": held}
            return self.status

        done, want = self._control(st, act, x, y, dt)
        if self._stop_requested():
            self._apply(set())
            self.status = {"state": "cancelled", "i": self.i,
                           "n": len(self.plan), "pos": [x, y]}
            return self.status
        failed = ((self._continuous_route_state or {}).get("failed")
                  or (self._fast_route_state or {}).get("failed"))
        if failed:
            held = sorted(self._held)
            self._apply(set())
            self._trace_add(f"STUCK:{failed}", x, y, "-")
            self.status = {
                "state": "stuck", "i": self.i, "n": len(self.plan),
                "action": act, "pos": [x, y],
                "t": round(self.t, 2), "why": failed, "keys": held,
            }
            return self.status
        track_act = act
        if act == "continuous_route":
            track_act = ((self._continuous_route_state or {}).get(
                "current_action") or act)
        self._track_speed(x, track_act, want)
        resend = (tuple(want) if act in ("fast_route", "continuous_route")
                  else ())
        self._apply(
            want,
            resend=resend,
        )
        self.released = False

        if done:
            self._trace_add(f"done:{act}", x, y, "")
            # 巡航段内换步不松键（方向键由 _control 保持按住）；非巡航仍按
            # 老规矩每步完成先松键停下。段末 plan_done 由 _advance 统一松键。
            if not self.cruise:
                self._apply(set())
            if self._advance(player_world):
                return self.status
            self.status = {"state": "step_done", "i": self.i,
                           "n": len(self.plan), "action": act, "pos": [x, y]}
            return self.status

        self.status = {"state": "running", "i": self.i, "n": len(self.plan),
                       "action": act, "pos": [round(x, 1), round(y, 1)],
                       "t": round(self.t, 2), "keys": sorted(want),
                       "speed": round(self.speed, 1)}
        self._trace_add("run:" + act, x, y,
                        "".join(KEY_ABBR.get(k, k) for k in sorted(want)))
        return self.status

    # ---- 在线速度辨识 -----------------------------------------------------
    def _track_speed(self, x, act, want):
        """用滑动窗口的相邻帧速度中位数估计水平速度。

        旧实现用最近两帧直接相除，帧间隔偏短或定位跳动一帧就会把
        正常约 110~140px/s 的角色算成 200px/s 以上，预测刹车随即将
        长巡航在离终点几十像素处判完成。这里保留最近 SPEED_WINDOW
        秒的位置，逐相邻帧算速度并取中位数；单帧尖峰不会控制结果。
        """
        if act not in ("walk", "climb"):
            self.current_speed = 0.0
            self._speed_hist.clear()
            return

        self._speed_hist.append((self.total_t, float(x)))
        while (self._speed_hist
               and self.total_t - self._speed_hist[0][0] > SPEED_WINDOW):
            self._speed_hist.popleft()

        samples = list(self._speed_hist)
        if len(samples) >= SPEED_MIN_SAMPLES:
            window_span = samples[-1][0] - samples[0][0]
            velocities = []
            for (t0, x0), (t1, x1) in zip(samples, samples[1:]):
                span = t1 - t0
                if span < 0.015:
                    continue
                v = abs(x1 - x0) / span
                # 定位瞬移/传送产生的高速区间整段排除；中位数挡住
                # 普通单帧尖峰，窗口净位移再压掉原地正负抖动。
                if v <= SPEED_MAX:
                    velocities.append(v)
            if window_span >= SPEED_MIN_SPAN and velocities:
                ordered = sorted(velocities)
                mid = len(ordered) // 2
                if len(ordered) % 2:
                    measured = ordered[mid]
                else:
                    measured = (ordered[mid - 1] + ordered[mid]) / 2.0
                net_speed = abs(samples[-1][1] - samples[0][1]) / window_span
                if net_speed > SPEED_MAX:
                    # 传送/大幅跳变后旧窗口不再代表当前速度。
                    self._speed_hist.clear()
                    self._speed_hist.append(samples[-1])
                    self.current_speed = 0.0
                elif net_speed < SPEED_MIN_DRIFT:
                    self.current_speed = 0.0
                else:
                    self.current_speed = min(measured, net_speed)
            else:
                self.current_speed = 0.0

        if (act not in ("walk", "climb")
                or not ({LEFT, RIGHT} & set(want))):
            return
        if len(samples) >= SPEED_MIN_SAMPLES and velocities:
            self.speed = self.current_speed

    # ---- 边缘降速微调 -----------------------------------------------------
    def _near_edge(self, st, x, delta):
        """人是否已进入「行走方向侧平台边缘」的降速区。

        edge_lo/edge_hi 由规划器写进 step（起点所在 foothold 的 x 范围）。
        往右走看右端点 edge_hi，往左走看左端点 edge_lo；delta 决定方向。
        没有边缘数据（旧 step / 手写测试步）时返回 False，行为零回归。
        """
        if self.edge_slow <= 0 or delta == 0:
            return False
        lo, hi = st.get("edge_lo"), st.get("edge_hi")
        if lo is None or hi is None:
            return False
        ex = hi if delta > 0 else lo
        return abs(ex - x) <= self.edge_slow

    def _slow_keys(self, dirk, slow):
        """慢速区用短脉冲点按代替持续按住：占空比 ≈ EDGE_TAP/EDGE_PERIOD。

        人物低速挪动，松键时速度本来就低，惯性过冲随之变小 —— 这是
        「到地形边缘自动降速微调」的核心。slow=False 时完全等同旧行为。
        """
        if not dirk:
            return set()
        if slow and (self.total_t % EDGE_PERIOD) >= EDGE_TAP:
            return set()
        return {dirk}

    def _precision_walk(self, x, delta, dt, planned, to_jump):
        """从静止开始逼近短距离目标，一次只点按一下方向键。

        真机抓屏与按键响应之间有约 0.2s 延迟：连续按住到“看起来快到了”
        再松开时，游戏里已经多走了几十像素，靠平台边缘就会掉下去。
        这里每次只让方向键成立一帧，随后完全松键等画面追上；看见角色
        再次停稳后才判断还差多少，再决定是否补一下。过冲时不再反向
        追着抖，尤其跳板接近步允许直接带着几像素偏差起跳。
        """
        self._precision_active = True
        dirk = RIGHT if delta > 0 else LEFT
        if (self._nudge_phase is None
                and abs(self.current_speed) > PRECISION_BRAKE_SPEED):
            # 还带着明显滑行速度：先完全松键让这一帧的惯性走完，
            # 等 current_speed 衰减后再发第一个精确脉冲。
            self.note = f"precision brake v={self.current_speed:.0f}"
            return False, set()
        if self._nudge_phase == "pressing":
            # 上一帧已经发出按下。本帧先抬起；真正的画面位移会稍后出现。
            self._nudge_phase = "settling"
            self._nudge_timer = 0.0
            self._nudge_still = 0.0
            self._nudge_last_x = x
            self.note = f"precision pulse d={delta:.0f} wait"
            return False, set()

        if self._nudge_phase == "settling":
            self._nudge_timer += dt
            if self._nudge_last_x is None or abs(x - self._nudge_last_x) <= 1.2:
                self._nudge_still += dt
            else:
                self._nudge_still = 0.0
            self._nudge_last_x = x
            if (self._nudge_timer + 1e-9 >= PRECISION_PULSE_GAP
                    and self._nudge_still + 1e-9 >= PRECISION_STILL):
                self._nudge_phase = None
            else:
                self.note = (f"precision settle d={delta:.0f} "
                             f"t={self._nudge_timer:.2f}")
                return False, set()

        # 只有脉冲已经送完、画面重新稳定后才允许判定完成。旧顺序先判
        # abs(delta)<=eps，会在刚松键、人物仍按惯性滑行时立刻结束微调；
        # 紧接着的 jump 来不及在同一帧按下，人已经滑出平台边缘。
        eps = PRECISION_EPS if to_jump else self.precision_goal_eps
        done = abs(delta) <= eps
        crossed = bool(planned and delta * planned < 0)
        if not done and crossed:
            # 终点精定位必须留在调用方同一验收带内（_at_goal 8px），
            # 不能额外放宽 2px 让上层又判「还没到」启动下一轮微调。
            # 跳板越线则允许立即收住，随后马上起跳，不再往回退。
            done = bool(to_jump or abs(delta) <= eps)
        if done:
            self._nudge_phase = None
            self._precision_active = False
            self.note = f"precision done d={delta:.0f}"
            return True, set()

        # 有硬件/系统层短按时，直接在同一个 tick 内完成按下→抬起。否则
        # 控制循环一帧通常 40~70ms，20Hz 的“按一帧再松”会产生几十 px 滑行。
        if hasattr(self.sender, "pulse"):
            self.sender.pulse(dirk, PRECISION_TAP_MS)
            self._nudge_phase = "settling"
            self._nudge_timer = 0.0
            self._nudge_still = 0.0
            self._nudge_last_x = x
            self.note = f"precision tap d={delta:.0f} {PRECISION_TAP_MS:.0f}ms"
            return False, set()

        self._nudge_phase = "pressing"
        self._nudge_timer = 0.0
        self._nudge_still = 0.0
        self._nudge_last_x = x
        self.note = f"precision pulse d={delta:.0f} press"
        return False, {dirk}

    # ---- 每种动作这一帧该按住的键 ---------------------------------------
    def _continuous_route_control(self, st, x, y, dt):
        """在同一计划步里连续推进 A* 子动作，不向页面交回中间停顿。"""
        q = self._continuous_route_state
        if not q or not q.get("substeps"):
            return True, set()
        if not q.get("primed"):
            self._begin_step((x, y), q["substeps"][0], keep_journey=True)
            q["primed"] = True
        while q["index"] < len(q["substeps"]):
            sub = q["substeps"][q["index"]]
            act = sub["action"]
            q["current_action"] = act
            if self._clock() - float(q["sub_started"]) > (
                    12.0 if act == "fast_route" else 20.0):
                q["failed"] = f"continuous_route 子动作超时 {act}"
                return False, set()
            done, want = self._control(sub, act, x, y, dt)
            fast_state = self._fast_route_state or {}
            if fast_state.get("failed"):
                q["failed"] = fast_state["failed"]
                return False, set()
            if not done:
                self.note = (f"连续 {q['index'] + 1}/{len(q['substeps'])} "
                             f"{act} {self.note}")
                return False, want
            q["index"] += 1
            if q["index"] >= len(q["substeps"]):
                q["current_action"] = "continuous_route"
                return True, set()
            q["sub_started"] = self._clock()
            q["current_action"] = q["substeps"][q["index"]]["action"]
            self._begin_step((x, y), q["substeps"][q["index"]],
                             keep_journey=True)
        return True, set()

    def _fast_route_control(self, st, x, y, dt):
        """一次连续完成绳梯与跨越平台，中途不交回外层重规划。"""
        r = st["route"]
        q = self._fast_route_state
        now = self._clock()
        stage = q["stage"]

        if stage == "ground":
            approach = float(r["approach_x"])
            if x < approach:
                self.note = f"fast rope approach {x:.0f}/{approach:.0f}"
                return False, {RIGHT}
            q["stage"] = "rope_jump"
            q["rope_y0"] = y
            q["rope_best_y"] = y
            q["jump_until"] = now + 0.10
            q["rope_prev_x"] = x
            q["rope_vx"] = 0.0
            stage = "rope_jump"

        if stage == "rope_jump":
            rope_x = float(r["rope_x"])
            want = {UP}
            prev_x = q.get("rope_prev_x")
            if prev_x is not None:
                step_x = x - float(prev_x)
                dt_safe = max(0.01, float(dt))
                measured_vx = step_x / dt_safe
                # 单帧定位跳变不参与惯性预测；正常抓绳横速约 150~300px/s。
                if abs(step_x) <= 24.0 and abs(measured_vx) <= 500.0:
                    old_vx = float(q.get("rope_vx") or 0.0)
                    q["rope_vx"] = old_vx * 0.55 + measured_vx * 0.45
            q["rope_prev_x"] = x
            if x < float(r["rope_release_x"]):
                want.add(RIGHT)
            else:
                # 画面位置有延迟；接近绳心仍继续向右飘时，原地只松开右键
                # 往往已经晚了一帧。按实测横速预测滑行：会越过绳子才短按左
                # 制动，并持续按上，既不原地停，也不再冲出绳心。
                lag = max(0.14, self.brake_lag)
                projected_x = x + max(0.0, float(q.get("rope_vx") or 0.0)) * lag
                if projected_x > rope_x + 16.0:
                    want.add(LEFT)
            if now <= float(q["jump_until"]):
                want.add(JUMP)
            q["rope_best_y"] = min(float(q["rope_best_y"]), y)
            rise = float(q["rope_y0"]) - float(q["rope_best_y"])
            if rise >= 90.0 and abs(x - rope_x) <= 22.0:
                q["stage"] = "climb"
                self.note = f"fast rope grabbed rise={rise:.0f}"
                return False, {UP}
            self.note = f"fast rope jump rise={rise:.0f} x={x:.0f}"
            return False, want

        if stage == "climb":
            rope_x = float(r["rope_x"])
            platform_y = float(r["platform_y"])
            if abs(x - rope_x) <= 25.0 and abs(y - platform_y) <= 5.0:
                q["stage"] = "platform"
                q["platform_started"] = now
                self.note = "fast rope topped"
                return False, {LEFT}
            self.note = f"fast rope climb y={y:.0f}"
            return False, {UP}

        if stage == "platform":
            remaining = (float(r["jump_after_sec"])
                         - (now - float(q["platform_started"])))
            if remaining > 0.0:
                # 左键从绳顶起一直按住；这里只等到预定起跳时刻，角色持续左跑。
                self._interruptible_sleep(remaining)
            now = self._clock()
            q["stage"] = "jump"
            q["jump_started"] = now
            q["jump_until"] = now + float(r["jump_hold_sec"])
            q["y_peak"] = y
            q["land_y"].clear()
            self.note = f"fast cross jump after={max(0.0, remaining):.2f}s"
            return False, {LEFT, JUMP}

        # 跨越平台：方向键全速跑向目标，接近目标时按当前一帧的实际位移提前
        # 松开，利用自然惯性恰好滑到点击点。若像旧逻辑那样越过目标才松键，
        # 会因画面定位滞后再滑出几到十几像素，外层不得不补一条小碎步重规划。
        target_x = float(st["to"][0])
        elapsed = now - float(q["jump_started"] or now)
        prev_x = q.get("cross_prev_x")
        if elapsed >= 0.45 and prev_x is not None:
            frame_step = abs(float(prev_x) - x)
            # 忽略落地瞬间的定位跳变；正常全速约为一帧 5~15px。
            if 2.0 <= frame_step <= 18.0:
                q["cross_step"] = frame_step
        q["cross_prev_x"] = x
        if not q.get("cross_released"):
            # 真机落台后松左键仍会沿水平方向滑约 3 帧（30Hz 下 130ms）。
            # 使用本动作实测的一帧位移，而不是行走的 speed_brake：跨平台是
            # 同向连续按键，不能把普通停稳标定值硬套进空中。
            stop_margin = min(
                42.0,
                max(12.0, 3.0 * float(q.get("cross_step") or 8.0)))
            if x <= target_x + stop_margin:
                q["cross_released"] = True
                q["cross_release_x"] = x
        want = set() if q.get("cross_released") else {LEFT}
        if now <= float(q["jump_until"]):
            want.add(JUMP)
        q["y_peak"] = y if q["y_peak"] is None else min(q["y_peak"], y)
        if q.get("cross_released") and elapsed >= 0.45:
            q["cross_xs"].append(x)
        landed = False
        if (elapsed >= 0.45
                and abs(y - float(r["upper_y"])) <= 6.0
                and float(r["upper_x_min"]) <= x <= float(r["upper_x_max"])):
            q["land_y"].append(y)
            if (len(q["land_y"]) >= 3
                    and max(q["land_y"]) - min(q["land_y"]) <= 2.0):
                landed = True
        else:
            q["land_y"].clear()
        self.note = (f"fast cross air rise={y - q['y_peak']:.0f} "
                     f"land={int(landed)} x={x:.0f}")
        xs = list(q["cross_xs"])
        stopped = (len(xs) >= 3 and max(xs) - min(xs) <= 4.0)
        near_goal = abs(x - target_x) <= self.precision_goal_eps
        if landed and q.get("cross_released") and stopped and near_goal:
            return True, set()
        if stopped and not near_goal:
            q["failed"] = (f"fast_route 惯性落点偏差 x={x:.0f} "
                            f"target={target_x:.0f} "
                            f"release={q.get('cross_release_x', x):.0f}")
            return False, set()
        if elapsed > 1.2 and y > float(r["upper_y"]) + 80.0:
            q["failed"] = f"fast_route 落地失败 x={x:.0f} y={y:.0f}"
            return False, set()
        return False, want

    def _control(self, st, act, x, y, dt):
        if act == "continuous_route":
            return self._continuous_route_control(st, x, y, dt)
        if act == "fast_route":
            return self._fast_route_control(st, x, y, dt)
        tx, ty = st["to"]
        dx, dy = st["dx"], st["dy"]
        continuous = bool(st.get("_continuous"))

        if act == "walk":
            delta = tx - x
            planned = 1 if dx > 0 else -1 if dx < 0 else 0
            precise = bool(st.get("precise"))
            # 在线测速 → 预测刹车：松键后按当前速度惯性前冲 v*brake_lag，
            # 提前这么多触发到达正好抵消过冲；speed_brake=0 时退回旧行为。
            brake_speed = self.current_speed
            # 精确终点按自身验收带（8px）做预测刹车；普通网格路点仍用
            # ARRIVE_X(14px)。否则精确终点总在目标前 14px 就结束，外层
            # 只能再补一条微调步，平白多一次停顿和重规划。
            base_stop = (self.precision_goal_eps if precise
                         else ARRIVE_X + self.walk_lead)
            self.arrive_x = (base_stop
                             + brake_speed * self.brake_lag)
            # 微调步：计划步长比「基础到达余量」（ARRIVE_X+walk_lead）还短
            # —— 沿用 arrive_x 会一帧不按键就「已到达」（见 WALK_NUDGE_EPS
            # 注释）。这种步改用紧容差 + 惯性预测项，逼它真的按键走完，
            # 锚点才能站准；分类用计划步长（稳定），不用随速度变的 arrive_x。
            precise_near = (precise
                            and abs(delta) <= PRECISION_TAIL_MAX)
            nudge = precise or abs(dx) <= ARRIVE_X + self.walk_lead
            # 跳板接近步：**读 step 自带标记**（规划器在完整路线里写好）。
            # 不能用 plan[i+1] 判断 —— 自动寻路的连续巡航把 jump 切到另一段、
            # 单步页一次只塞一步，那个判断永远 False，正是 2026-11-22
            # 「参数没效果、人还是掉下去」的根因。起跳点常贴平台边缘，
            # 普通到达余量（14+lead+brake 可达 50px）和 45px 越线容忍会让
            # 人冲过边缘直接掉下去：紧到达 + 取消越线捷径 + 贴边降速。
            # 所有跨平台 JUMP 都可能是“缺口边缘起跳”，需要对齐；drop
            # 和绳梯斜抓不需要逐像素精定位。
            to_jump = bool(st.get("to_jump"))
            to_climb = bool(st.get("to_climb"))
            jump_climb = bool(to_climb and self.rope_jump_dx > 0)
            # 终点精确落点始终脱离巡航停稳；巡航只负责中间长直路，不能把
            # 终点精度交给带刹车间隙的 `arrive_x`，否则距离 31px 会被误
            # 当成“已到达”。跳板接近步在巡航中仍保持连续移动，临近边缘
            # 自然转入慢速/跳步，避免每一次点按都触发长刹停而滑出平台。
            edge_precision = to_jump or (to_climb and not jump_climb)
            precision_limit = (PRECISION_JUMP_MAX if edge_precision
                               else PRECISION_TAIL_MAX)
            if (not continuous and abs(delta) <= precision_limit
                    and (precise
                         or (edge_precision
                             and (not self.cruise or to_climb)))):
                return self._precision_walk(x, delta, dt, planned,
                                            edge_precision)
            # 边缘降速区：跳板接近步 + 人已离行走方向侧平台边缘 ≤ edge_slow
            # → 短脉冲点按低速微调，松键时速度本就低、惯性过冲自然小。
            slow = (not continuous and (
                precise_near or (to_jump and self._near_edge(st, x, delta))))
            if jump_climb:
                # 给下一帧 CLIMB 留出提前斜跳窗口；不需要走到绳心。
                ax = self.rope_jump_dx
            elif to_climb:
                ax = WALK_NUDGE_EPS + brake_speed * self.brake_lag
            elif to_jump:
                # 慢速区不加 brake 预测项：脉冲测速会失真，且低速本身
                # 惯性就小；固定紧容差逼它真的走到起跳点再停。
                # 但容差必须至少覆盖一帧的移动量：离线/轻惯性时一帧可能
                # 直接跨 6px，把 4px 阈值从台内跨到台外（真机 20Hz 下也会
                # 因定位抖动发生）。保留一帧的实际位移，宁可早停 1~2px，
                # 也不跨过安全起跳点掉下平台。
                frame_step = self.speed * max(0.0, float(dt))
                ax = max(WALK_NUDGE_EPS + 3.0, frame_step + 2.0)
                if not continuous:
                    ax += brake_speed * self.brake_lag
            elif nudge:
                ax = WALK_NUDGE_EPS + brake_speed * self.brake_lag
            else:
                ax = self.arrive_x
            done = abs(delta) <= ax
            if not done and not to_jump and not to_climb and not precise:
                done = (planned and delta * planned < 0
                        and abs(delta) < (WALK_NUDGE_CROSS if nudge else 45))
            if not done and to_jump:
                # 跳板接近步：一旦越过起跳点立即判「到达」松键停下，
                # 绝不带惯性继续朝平台边缘走（走过去 = 直接掉下去）。
                # 停下后由 jump 步的 prewalk / 越线即跳兜底。
                done = bool(planned and delta * planned < 0)
            self.note = (f"d={delta:.0f} ax={ax:.0f}"
                         + (" N" if nudge else "") + (" J" if to_jump else "")
                         + (" C" if to_climb else "")
                         + (" S" if slow else "")
                         + (" P" if precise and not continuous else ""))
            if not done:
                dirk = RIGHT if delta > 0 else LEFT
                want = self._slow_keys(dirk, slow)
            elif (self.cruise and self.i + 1 < len(self.plan)
                  and self.plan[self.i + 1]["action"] == "walk"):
                # 巡航段内换步：方向键保持按住，下一帧直接走向下一个节点，
                # 不松键、不停顿 —— 这才是「边走边检测」。
                nxt = self.plan[self.i + 1]
                want = {RIGHT if nxt.get("dir", 0) > 0 else LEFT}
            else:
                want = set()
            return done, want

        if act == "jump":
            # 起跳前预对齐（跳板边缘保护）：按下 Alt 前先核对实际站位与规划
            # 起跳点 from[0] 的偏差。
            #   - 还没到起跳点且偏差超容差 → 先微调走过去、停住再跳
            #     （用户要求：先微调几个步走到边缘不动，然后再起跳）；
            #   - 已越过起跳点（朝跳的方向 = 边缘侧）→ 立刻原地起跳，绝不
            #     继续走：dx 变小只会更稳，走下去就是掉下边缘（真机 2026-11-22
            #     走过头掉落事故）。垂直跳（jdir=0）两侧都可能，超差就走过去。
            if not self.jumped:
                sx = st["from"][0]
                jdir_pre = 1 if dx > 0.5 else (-1 if dx < -0.5 else 0)
                if (st.get("takeoff_edge") and jdir_pre
                        and not st.get("takeoff_wall")):
                    # 危险贴边跳（起跳点余量 0）：实际起跳点向平台内侧
                    # 挪 10px，不再站在最后 1px 上跳。落点沿弧线也内移
                    # 10px，仍在落点内缩区里（land_inset≥10），换来的是
                    # 停稳/微调时不会滑出边缘。
                    sx -= jdir_pre * 10.0
                pdx = sx - x
                jdir = jdir_pre
                past = (jdir != 0 and pdx * jdir < 0)
                align = (min(self.jump_align, WALK_NUDGE_EPS)
                         if st.get("takeoff_wall") else self.jump_align)
                if (not continuous and align > 0 and abs(pdx) > align
                        and not past):
                    # prewalk 就在贴边起跳点附近，同样走慢速脉冲微调，
                    # 别让最后这几像素又全速冲出边缘。
                    pslow = self._near_edge(st, x, pdx)
                    self.note = (f"prewalk d={pdx:.0f}"
                                 + (" S" if pslow else ""))
                    self._prejump_walked = True
                    self._jump_settle_n = 0
                    return False, self._slow_keys(_dir_key(pdx), pslow)
                if (not continuous and st.get("takeoff_edge")
                        and jdir and past
                        and not st.get("takeoff_wall")
                        and abs(pdx) > 2.0):
                    # 贴边跳且人已越过「内移起跳点」：先向平台内侧走回去
                    # 再跳。内移量常被 jump_align 抵消（贴边对齐判「已到位」），
                    # 不退回去就会站在最后几 px 上起跳 —— 弧线被边缘前方
                    # 的斜坡/凸台嘴唇挡住，人物滑下去（真机 2026-11-22）。
                    # 向平台内侧走绝不掉落，退到 sx 附近才点跳。
                    pslow = self._near_edge(st, x, pdx)
                    self.note = (f"prewalk-back d={pdx:.0f}"
                                 + (" S" if pslow else ""))
                    self._prejump_walked = True
                    self._jump_settle_n = 0
                    return False, self._slow_keys(_dir_key(pdx), pslow)
                # 垂直跳前等残余横移停稳：快续/巡航上一步带着 ~100px/s
                # 的惯性，垂直跳即使松了方向键也会沿惯性飞出去几十 px
                # （真机 2026-11-22：(2430,1681) 垂直上跳落到了 2384）。
                # 斜跳仍保持「先方向后跳」的既有按键时序不变。
                if (not continuous and st.get("takeoff_wall")
                        and abs(pdx) > WALK_NUDGE_EPS):
                    # 墙前起跳不允许提前跳：先连续按住方向走到墙前半宽边界
                    # （不用慢速脉冲，几 px 的脉冲 CH9329/游戏可能完全丢掉）。
                    self.note = f"prewalk-wall d={pdx:.0f}"
                    self._prejump_walked = True
                    self._jump_settle_n = 0
                    return False, {_dir_key(pdx)}
                prev_x = getattr(self, "_prev_x", None)
                moving = (prev_x is not None
                          and abs(x - prev_x) > JUMP_SETTLE_MOVE)
                # 垂直跳，或刚刚做过起跳前横移对齐时，必须等地面惯性归零。
                # 对齐命令发出后画面会晚几帧才动；若立刻起跳，这段尚未显示
                # 的滑行速度会带进整个空中弧线，把人物直接送过整段平台。
                if ((not continuous and abs(tx - x) < VERTICAL_JUMP_DX)
                        or getattr(self, "_prejump_walked", False)):
                    settled = getattr(self, "_jump_settle_n",
                                      self.jump_settle_frames)
                    self._jump_settle_n = 0 if moving else settled + 1
                    if self._jump_settle_n < self.jump_settle_frames:
                        self.note = (f"pre-jump settle "
                                     f"n={self._jump_settle_n}")
                        return False, set()
                self._pulse(JUMP)
                self.jumped = True
                self.last_jump_t = self.t
                self._jump_started_t = self.t
                self._double_jump_pending = st.get("air_jumps", 1) > 1
                self._double_jump_used = False
            if self._y0 is None:
                self._y0 = y
            self.rise = max(self.rise, self._y0 - y)   # 离地高度
            self._peak_y = (y if self._peak_y is None
                            else min(self._peak_y, y))
            if self._double_jump_pending:
                since_jump = self.t - float(self._jump_started_t or self.t)
                if self.rise >= 3.0 and since_jump >= DOUBLE_JUMP_SECOND_DELAY:
                    # 第一跳已经确认离地，空中再点一次；方向键仍由下方
                    # 的闭环逻辑保持，不能用松键重按的方式把横移打断。
                    self._pulse(JUMP)
                    self._double_jump_used = True
                    self._double_jump_pending = False
                    self.last_jump_t = self.t
                elif self.rise < 3.0 and since_jump >= DOUBLE_JUMP_RETRY:
                    # 第一次输入被游戏吞掉时，把没离地的重试也算作首跳。
                    self._pulse(JUMP)
                    self._jump_started_t = self.t
            # 两种跳分开执行：目标几乎在正上方（|dx| 很小，上楼梯那种）是
            # 垂直跳，按住方向键会斜着飞出去；只有水平分量够大才是按方向键
            # 的斜跳。垂直跳空中也不打方向，落点就是起跳点正上方。
            dirk = (_dir_key(dx) if abs(dx) >= VERTICAL_JUMP_DX else None)
            want = set()
            # 空中闭环打方向：还没接近目标 x 才按，接近就松（防冲过窄平台）。
            # 提前量随实测速度自适应：空中松键后仍按惯性漂移 JUMP_AIR_GLIDE
            # 秒（104px/s ≈ 12px），固定 lead=22 速度一快落窄平台就滑出去。
            # 上跳（dy<-12）另用更紧的提前量：落短了会掉回起跳侧缝里，
            # 落到目标 x±几 px 才稳（平台向跳向延伸，冲过头是安全的）。
            rising = float(st.get("dy", 0.0)) < -12.0
            # 两个量不是相加关系：旧实现把固定 22px 和速度项累加，实际空中
            # 松键后的有效滑行仍只由速度与响应延迟决定。
            air_speed = self.jump_air_speed or self.speed
            raw_lead = max(
                6.0,
                air_speed * JUMP_RISE_GLIDE + self.jump_lead_trim,
                (0.0 if rising else self.jump_lead + self.jump_lead_trim),
            )
            if st.get("air_jumps", 1) > 1 and self._double_jump_used:
                raw_lead = max(raw_lead, DOUBLE_JUMP_LEAD
                               + self.jump_lead_trim)
            remaining = abs(tx - x) if dirk else 0.0
            # 很短的剩余位移（≤12px）直接原地跳，偏差仍在下一段可接受带内；
            # 12px 以上若提前量比全程还大，至少保留 8px 的可见转向区，避免
            # “一次方向键都不按”而落到目标后方 20px 以上。真实太短时
            # 仍选择不按，防止一次完整空中脉冲把人物送过窄平台。
            if remaining <= 12.0:
                lead_eff = remaining
            elif raw_lead >= remaining:
                lead_eff = max(6.0, remaining - 8.0)
            else:
                lead_eff = raw_lead
            # 已经掉到目标平台下方 → 松方向原地落，别带方向键走出更远。
            # 但起跳瞬间人必然在目标下方，斜跳又必须先按方向再按跳 ——
            # 只在起跳 0.3s（已过上升主力段）后才允许按 y 判定松键。
            y_ok = (y - ty) <= LAND_Y
            air_t = ((self.t - self._jump_started_t)
                     if self._jump_started_t is not None else -1.0)
            if dirk:
                direction = 1 if dirk == RIGHT else -1
                signed_rem = (tx - x) * direction
                if (air_t < 0.3 or y_ok) and signed_rem > lead_eff:
                    want.add(dirk)
                elif signed_rem < -4.0:
                    # 已经越过目标：主动按反方向制动，不再只靠松键等惯性
                    # 把人物继续带离落点。4px 死区吸收定位抖动。
                    want.add(LEFT if dirk == RIGHT else RIGHT)
            # 「完成」= 已经跳起来过、又落回地面（y 稳住）。不强求落在规划器给的
            # 那个精确节点：真实游戏落点由物理决定，外层 AutoRunner 会从实际位置
            # 重新 A*（滚动时域），这样跳偏了也能继续往上，不会死等一个到不了的点。
            jumped_up = self.rise > 18.0
            stable = self._y_stable(y, dt)
            if stable and (y - ty) <= LAND_Y:
                self._y_stable_t += dt
            else:
                self._y_stable_t = 0.0
            # 顶点恰好就是上层平台面时，游戏里不会再下降 8px；y 稳定
            # 超过 JUMP_PLATEAU_SEC 就认作已落地，交给外层按实际位置续跑。
            landed = (self.t > 0.35 and jumped_up and stable
                      and (y - self._peak_y >= 8.0
                           or self._y_stable_t >= JUMP_PLATEAU_SEC))
            self.note = (f"rise={self.rise:.0f} land={int(landed)}"
                         + (" dj2" if self._double_jump_used else ""))
            # 已经落到目标平台附近，或起跳后落地 → 都算这一步完成；
            # 但掉到目标平台下方不算（那是掉落事故，交给超时重规划）。
            # 提前完成必须同时满足 x 贴目标 + y 站稳：上跳弧线在半空中
            # 会掠过目标高度，旧判据 x 容差 40px 会在 x 还差 38px 时
            # 宣布完成，接着下一步 WALK 的小碎步就把人带进缝里掉下去。
            near = (abs(x - tx) <= LAND_X and abs(y - ty) <= LAND_Y
                    and jumped_up and self._y_stable(y, dt)
                    and y - self._peak_y >= 8.0)
            # 落地判定不能只要求“已经离过地且暂时静止”：下落途中定位若
            # 冻结几帧会产生假稳定，Pilot 会误以为已落在目标层并结束。
            # 至少要到目标高度带附近；若落到更低层，则允许在目标下方完成
            # 并由外层按实际坐标重规划。
            done = y_ok and y >= ty - LAND_Y and (landed or near)
            if done and dirk:
                # 沿跳向的落点偏差：+ = 冲过目标（掉到平台另一侧），
                # - = 落不到。上层据此调 jump_lead_trim。
                self.jump_dev = (x - tx) * (1 if dirk == RIGHT else -1)
            return done, want

        if act == "climb":
            rx = st["rope_x"]
            ya, yb = st["rope"]
            launch_dx = max(
                0.0,
                float(st.get("side_launch_dx")
                      or self.rope_jump_dx),
            )
            up = st["climb_dir"] == "up"
            if up and self._dismount_sent:
                want = {RIGHT if self._dismount_dir > 0 else LEFT}
                grounded = (self._y_stable(y, dt)
                            and self.t - self._dismount_t >= 0.25)
                done = grounded or self.t - self._dismount_t > 1.2
                self.note = "dismount done" if done else "dismount"
                return done, want
            # 滑行检测：快续/巡航冲进爬绳步时人还带着水平惯性，
            # 此时锁存对齐或起跳 = 朝着惯性方向飞出去（真机 2026-11-22
            # 「在绳子下面往外跳」）。位移 >2px/帧 视为仍在滑行。
            self._climb_moving = (self._climb_lastx is not None
                                  and abs(x - self._climb_lastx) > 2.0)
            self._climb_lastx = x
            # 阶段 1：向上抓绳时提前斜跳。进入 rope_jump_dx 窗口就从
            # 当前位置朝绳心起跳，不再先走到绳下，也不先向外退。只有已经
            # 停在绳心 4px 内才跳过斜跳，直接按上或原地起跳抓绳。
            if not self._rope_aligned:
                delta = rx - x
                ad = abs(delta)
                if up and launch_dx > 0:
                    # 已经起跳就始终交给 _rope_jump_grab：它在空中继续
                    # 朝绳修正，直到确认升上绳才锁存。若这里仅因水平
                    # 进入 16px 就直接锁存，会提前松开方向键，人物带着
                    # 惯性飞过绳子（真机 2026-12-24 实测到 x=1041）。
                    if (ad <= ROPE_ALIGN_X and not self.jumped
                            and not st.get("need_jump")):
                        self._rope_aligned = True
                        self._rope_y0 = y
                        self._rope_best_y = y
                        self._rope_launch_y = y
                        self._rope_passed = False
                        # 已经处在绳身范围内才算真的抓在绳上。站在绳底
                        # 平台上时仍允许随后由阶段 2 起跳抓绳。
                        # 仅几何对齐不等于抓住；统一由持续离地时长确认。
                    elif (ad <= launch_dx or self.jumped
                          or st.get("need_jump")):
                        return self._rope_jump_grab(x, delta, y, dt)
                    else:
                        self.note = (f"rope approach d={delta:.0f} "
                                     f"jump<={launch_dx:.0f}")
                        return False, {_dir_key(delta)}
                else:
                    # rope_jump_dx=0 或向下抓绳时保留精确对齐回退。
                    if ad > PRECISION_NUDGE_MAX:
                        stop_margin = (abs(self.current_speed) * self.brake_lag
                                       + 8.0)
                        if (self._climb_moving
                                or abs(self.current_speed) > ROPE_ALIGN_SPEED):
                            if ad > PRECISION_NUDGE_MAX + stop_margin:
                                return False, {_dir_key(delta)}
                            self.note = (f"rope-brake d={delta:.0f} "
                                         f"v={self.current_speed:.0f}")
                            return False, set()
                        return False, {_dir_key(delta)}
                    if (self._climb_moving
                            or abs(self.current_speed) > ROPE_ALIGN_SPEED):
                        self.note = (f"rope-brake d={delta:.0f} "
                                     f"v={self.current_speed:.0f}")
                        return False, set()
                    planned = 1 if delta > 0 else -1
                    done, want = self._precision_walk(
                        x, delta, dt, planned, to_jump=True)
                    if not done:
                        self.note = f"rope {self.note}"
                        return False, want
                    self._rope_aligned = True
                    self._rope_y0 = y
                    self._rope_best_y = y

            # 阶段 2：按上/下爬
            want = {UP if up else DOWN}
            delta = rx - x
            # 抓绳确认后仍要核对是否真的在往上爬。若落回起跳地面，
            # 说明刚才只是路过绳旁时误判抓上；必须清除 grip 锁存并交给
            # 重试流程，否则会一直只按上停在原地。
            if (up and getattr(self, "_rope_started_on", False)
                    and self._rope_launch_y is not None
                    and y >= self._rope_launch_y - 8.0):
                self._rope_aligned = False
                self._rope_started_on = False
                self._rope_grab_phase = "approach"
                self._rope_grab_target_dx = ROPE_RETRY_FINAL_DX
                self._rope_grab_still_n = 0
                self._rope_xerr_t = 0.0
                self._rope_y0 = y
                self._rope_best_y = y
                self._rope_launch_y = y
                self._rope_hold_t = 0.0
                self._rope_passed = False
                self.jumped = False
                self.note = f"grip lost d={abs(rx - x):.0f}"
                return self._rope_jump_grab(x, delta, y, dt)
            # 锁存纠错：真在绳上时 x 会一直贴着绳心；锁存后却持续偏离
            # 超过对齐容差（噪声是抖动的，不会 0.5s 一直偏在同侧），
            # 说明其实没抓到绳（抓空落地/定位漂移），解除锁存重新对齐。
            # 真机 2026-11-22：锁存后按住上干等 → STUCK 1.2s 才兜底重规划。
            if abs(rx - x) > ROPE_ALIGN_X:
                # 只要已经确认抓上绳（上升过 ROPE_RISE_MIN），x 的定位
                # 抖动绝不能触发解除锁存并补跳 —— 那会把正在爬绳的人物
                # 直接震下来。未确认抓绳时才允许重新对齐。
                if getattr(self, "_rope_started_on", False):
                    self._rope_xerr_t = 0.0
                else:
                    self._rope_xerr_t += dt
                    if self._rope_xerr_t == dt:      # 偏离窗口起点，记基准 y
                        self._rope_xerr_y0 = y
                    if (self._rope_xerr_t > 0.5
                            and self._rope_xerr_y0 - y < ROPE_RISE_MIN):
                        # x 持续偏离且 y 没有净上升 = 确实没抓到绳，
                        # 解锁重新对齐。
                        self._rope_aligned = False
                        self._rope_y0 = None
                        self._rope_best_y = None
                        self._rope_dir0 = 0
                        self._rope_passed = False
                        self._rope_xerr_t = 0.0
                        self.jumped = False
                        self.note = f"unlatch d={rx - x:.0f}"
                        return False, set()
                    elif self._rope_xerr_t > 0.5:
                        self._rope_xerr_t = 0.0
            else:
                self._rope_xerr_t = 0.0
            if up:
                self._rope_best_y = min(self._rope_best_y, y)
                rised = self._rope_y0 - self._rope_best_y
                prev_x = getattr(self, "_prev_x", None)
                x_stable = prev_x is None or abs(x - prev_x) <= 3.0
                prev_y = self._climb_prev_y
                self._climb_prev_y = y
                rising_now = prev_y is None or y <= prev_y + 2.0
                # 人物抓在绳上时，相对于起跳地面会保持一个固定离地高度；
                # 普通跳跃只会短暂悬空，随后落回地面。用持续离地时长确认，
                # 不再凭一帧上升就锁死 grip。
                elevated = (self._rope_launch_y is not None
                            and self._rope_launch_y - y >= ROPE_RISE_MIN)
                self._rope_hold_t = (
                    self._rope_hold_t + dt if elevated else 0.0)
                if (not getattr(self, "_rope_started_on", False)
                        and self._rope_hold_t >= ROPE_GRIP_HOLD_SEC
                        and abs(rx - x) <= ROPE_ALIGN_X):
                    # 持续离地超过普通跳跃滞空，且横向仍在绳身附近：
                    # 确认已抓住绳，后续不再发送补跳把人震下来。
                    self._rope_started_on = True
                # 够不到绳（按住上却迟迟没净上升）→ 跳起来再按上抓绳。
                # 三条触发线互为兜底：
                #   a. 数据驱动：绳底比脚底高 > ROPE_JUMP_GAP（悬空）→ 立刻跳，
                #      不用等 1.5s——卡住检测 0.9s 就会先把干按上的一步判死；
                #   b. 规划器 need_jump 标记（绳底悬空，阈值与 a 一致）；
                #   c. 兜底：等 ROPE_STALL_SEC 还没净上升（数据错了也能自愈）。
                # 判断当前是否仍在绳上必须看「此刻离地高度」，不能用历史
                # 最高点 rised；否则跳空落地后仍记得曾经升高过，补跳会被
                # 永久抑制，人物只按上停在地面。
                current_rise = (
                    self._rope_launch_y - y
                    if self._rope_launch_y is not None else rised)
                on_rope = current_rise >= ROPE_RISE_MIN
                out_of_reach = (up and not on_rope
                                and y > yb + ROPE_JUMP_GAP)
                stalled = (self.t > ROPE_STALL_SEC
                           and current_rise < ROPE_RISE_MIN)
                if (stalled or (st.get("need_jump") and not on_rope)
                        or out_of_reach) and not elevated \
                        and not self._climb_moving \
                        and not getattr(self, "_rope_started_on", False):
                    if not self.jumped:
                        self._pulse(JUMP)
                        self.jumped = True
                        self.last_jump_t = self.t
                        self._grab_n += 1
                    elif (self.t - self.last_jump_t > ROPE_JUMP_RETRY
                          and y > yb + ROPE_JUMP_GAP
                          and current_rise < ROPE_RISE_MIN):
                        self._pulse(JUMP)
                        self.last_jump_t = self.t
                        self._grab_n += 1
                    # 只有绳心发生定位漂移时才在空中补一点方向，正常直接
                    # 原地起跳按上抓绳，不再来回横跳。
                    dk = _dir_key(rx - x)
                    if dk and abs(rx - x) > ROPE_GRAB_X:
                        want.add(dk)
            edge = ya if up else yb
            if up:
                # 绳顶会有一段“自动翻上平台”的动画，定位可能在 90~140px
                # 间跳两帧。旧版单帧越过 edge+3 就松 UP，结果人还挂在绳上，
                # 随后自动翻台把位置甩到另一侧并触发安全停机。要求连续
                # 3 帧都落在绳顶小带内再完成，期间保持 UP。
                # 到顶判定只设上界：抓绳上升较快时一帧就能从 131 跳到
                # 113/102，旧的 [edge-8, edge+5] 窄带会被整段跨过，结果
                # 一直按着上键冲过平台（真机 2026-12-24 实测到 y=60 卡住）。
                # 连续 3 帧都在绳顶以上即确认，仍保留抗单帧定位噪声的能力。
                near_top = y <= edge + 5.0
                self._climb_top_n = self._climb_top_n + 1 if near_top else 0
                done = self._climb_top_n >= CLIMB_TOP_FRAMES
            else:
                done = y >= edge - CLIMB_DONE_Y
            # 「爬上去站稳了」也算完成：真机角色爬到绳顶会站到旁边平台，
            # 脚底 y 比 rope 端点低几十像素，硬等精确端点会死循环。
            # 但人还贴在绳心（x 没偏离）时必须继续按上翻上平台，否则
            # 停在梯顶 y=edge+9 松键，下一步 WALK 按右完全不生效。
            if (not done and up and self.t > CLIMB_SETTLE_SEC
                    and edge + 15.0 < y <= edge + CLIMB_TOP_BAND):
                rised = self._rope_y0 - self._rope_best_y
                if rised >= CLIMB_SETTLE_RISE and self._y_stable(y, dt):
                    done = True
            if (not done and up and self.t > CLIMB_SETTLE_SEC
                    and edge - 20.0 <= y <= edge + CLIMB_TOP_DISMOUNT_BAND
                    and self._y_stable(y, dt)):
                # 真机绳顶可能停在 edge+16 左右：继续按住上不动，单靠松键
                # 后 walk 也不生效。朝下一步方向点一次跳，主动翻上平台，
                # 等重新落稳后再把 climb 步判完成。
                self._dismount_dir = self._rope_dismount_dir(st)
                self._dismount_sent = True
                self._dismount_t = self.t
                self._ys.clear()
                self._pulse(JUMP)
                self.note = "dismount jump"
                return False, {RIGHT if self._dismount_dir > 0 else LEFT}
            rise_n = ((self._rope_y0 - self._rope_best_y)
                      if self._rope_y0 is not None else 0.0)
            self.note = (f"al={int(self._rope_aligned)} "
                         f"grip={int(getattr(self, '_rope_started_on', False))} "
                         f"grabs={self._grab_n} rise={rise_n:.0f} "
                         f"rx={rx:.0f}")
            return done, want

        if act == "drop":
            # 落地判完成（同样是「落稳即完成」，靠重规划兜底）。两种下落：
            # 常规 = 走出平台边缘 + 下（按住方向键空中漂移，斜落）；
            # through = 站在平台中间按住 下 + 点跳 直接落穿软平台到正下方，
            # 不需要也不应该走到边缘。没穿下去（点跳后仍没离地）就补跳。
            dirk = _dir_key(dx) or (RIGHT if tx > x else LEFT)
            if st.get("through"):
                # DOWN 只在“下+跳”穿过当前这块平台时按。若下落途中一直
                # 按着，落到下一层时会被再次当作下穿，连续穿透目标层直接
                # 掉进下层空洞（真机目标 5：125→365 被穿到 y=578）。
                want = set()
                if not self.jumped:
                    # 下穿前先把水平惯性刹干净。边走边按“下+跳”会把游戏
                    # 里残留横速清零，实际比规划点短几十像素，直接错过下方
                    # 平台。等画面连续两帧静止后再开始延时按下穿，之后空中
                    # 再按目标方向横向修正。
                    prev_x = getattr(self, "_prev_x", None)
                    still = (prev_x is None or abs(x - prev_x) <= 1.2)
                    self._drop_still_n = (self._drop_still_n + 1
                                            if still else 0)
                    if self._drop_still_n < 2:
                        self.note = f"drop-align v={self.current_speed:.0f}"
                        self.fall = max(self.fall, y - (self._y0 or y))
                        return False, set()
                    if self.t >= DROP_THRU_DELAY:
                        want.add(DOWN)
                        self._pulse(JUMP)
                        self.jumped = True
                        self.last_jump_t = self.t
                elif (self.fall < 8.0
                      and self.t - self.last_jump_t > DROP_THRU_RETRY):
                    want.add(DOWN)
                    self._pulse(JUMP)
                    self.last_jump_t = self.t
                if self.jumped and self.fall > 0.5 and dirk:
                    lead = max(6.0, self.speed * JUMP_AIR_GLIDE)
                    # 空中按“当前位置到目标”动态选方向；越过目标后要按
                    # 反向键制动。旧实现一直按规划初始方向且用 abs(dx)，
                    # 越过目标后反而继续朝同一边推，直接飞过窄平台。
                    steer = _dir_key(tx - x)
                    if steer and abs(tx - x) > lead:
                        want.add(steer)
            else:
                # 走出平台边缘时先朝开放边缘走；已经离地后再朝规划的落点
                # 横向漂移。边缘方向与落点方向相反时，这是必须的两段控制。
                falling = (self.fall > 0.5
                           or (self._y0 is not None and y > self._y0 + 1.0))
                edge_dir = int(st.get("edge_dir", 0) or 0)
                air_dir = int(st.get("air_dir", 0) or 0)
                want = set()
                if falling:
                    lead = max(6.0, self.speed * JUMP_AIR_GLIDE)
                    steer = _dir_key(tx - x)
                    if steer and abs(tx - x) > lead:
                        want.add(steer)
                elif edge_dir:
                    want = {DOWN, RIGHT if edge_dir > 0 else LEFT}
                elif dirk:
                    want = {DOWN, dirk}
            if self._y0 is None:
                self._y0 = y
            self.fall = max(self.fall, y - self._y0)
            stable = self._y_stable(y, dt)
            self.note = (f"fall={self.fall:.0f} stable={int(stable)} "
                         f"dx={x - tx:.0f}")
            done = ((self.t > 0.35 and self.fall > 18.0 and stable)
                    or (abs(y - ty) <= LAND_Y and stable
                        and abs(x - tx) <= self.jump_lead + 40))
            return done, want

        return True, set()

    # ---- y 稳定（判断是否已站到平台上，而不是空中经过） -----------------
    def _y_stable(self, y, dt):
        if not hasattr(self, "_ys"):
            self._ys = deque(maxlen=4)
        self._ys.append(y)
        # 至少连续 6 个控制周期（真机约 0.2s）保持同高才算落地。下落途中
        # 稳定器偶尔把旧坐标保持 3~4 帧；只取 3 帧会把那种“冻结”误判成
        # 已落到半空，松键后人物继续掉到下一层。
        if len(self._ys) < 6:
            return False
        return max(self._ys) - min(self._ys) <= LAND_STABLE

    # ---- 便捷查询 -------------------------------------------------------
    def progress(self):
        return {"i": self.i, "n": len(self.plan),
                "action": self.step["action"] if self.step else None,
                "state": self.status.get("state")}
