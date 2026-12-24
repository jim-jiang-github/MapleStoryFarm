# -*- coding: utf-8 -*-
"""动作执行器：把 NavGraph.steps() 的每一步翻译成真实按键，靠定位反馈闭环推进。

键位（用户拍板）：方向键 上/下/左/右 = 人物上下左右，Alt = 跳。
  walk   按住 左/右 一直到 x 到达目标
  jump   按住 朝向方向 + 点一下 Alt（起跳），空中按 x 反馈松/续方向，落地判完成
          —— 只有 NavGraph.jump_feasible() 判为可行的跳才会进计划，够不到的距离
             规划器根本不会连边（「自己判断哪些跳得上去」）
  climb  离绳 ≤4px 直接按 上 爬；4~16px（差一点对齐）先朝远离绳方向退
         出去再斜跳；16px 外直接朝绳斜跳抓绳（rope_jump_dx 窗口内）——
         空中方向键自带对齐，比硬凑精确站位成功率高；绳底悬空够不到时
         (need_jump)先点一下 Alt 跳起再按 上 抓绳；下绳按 下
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
PRECISION_PULSE_GAP = 0.40  # 一次方向点按后等画面响应/滑行结束的时长
PRECISION_STILL = 0.10      # 画面连续静止这么久才允许下一次点按
PRECISION_TAP_MS = 40.0     # 硬件/系统层短按时长；控制帧脉冲会多按住一整个 tick
PRECISION_EPS = 4.0         # 精定位到达阈值
PRECISION_GOAL_EPS = 8.0    # 点击终点的默认验收带；调用方可传自己的目标容差
PRECISION_TIMEOUT = 20.0    # 精定位按脉冲节拍逐次收敛，不能用普通连续行走的 4 秒超时
LAND_Y = 26.0            # jump/drop 落地 y 容差
LAND_X = 16.0            # jump 提前完成判定的 x 容差（空中掠过目标高度不算）
LAND_STABLE = 4.0        # y 连续变化小于这个才算站稳（排除空中掠过目标高度）
CLIMB_DONE_Y = 3.0       # 爬绳到达 rope 顶端/底端的容差；顶端要继续按上直到
                        # 真正翻上平台，差 9px 松键会挂在梯顶按右不动
ROPE_ALIGN_X = 16.0      # 对齐绳梯 x 的容差（rope_jump_dx=0 时的旧行为阈值）
ROPE_GRAB_DX = 40.0      # 判定起步已在绳上的 x 容差：抓绳半径 + 定位噪声
ROPE_GRAB_X = 4.0        # 离绳 ≤ 此值才算"真正对齐"（直接按上爬）。4~16px 是
                         # 最危险的区间：看着对齐了，按上/原地跳都蹭不到绳
                         # （差几 px 手够不着，原地跳空中又不推方向）——
                         # 处理办法是朝远离绳方向退出去，交给斜跳抓绳窗口
                         # （真机 2026-11-21 用户结论：往后退一点再斜着跳，
                         # 空中方向键自带对齐，比硬凑精确对齐成功率高得多）
ROPE_STALL_SEC = 0.7     # 按住上却这么久没净上升 -> 判定够不到绳，跳起来再抓。
#   必须 < 卡住检测的 0.9s 窗口（STUCK_WINDOW*0.75），否则「干按上不动」的
#   停顿会被 stuck 先判死，补跳永远等不到（真机绳底悬空 23px 实测死锁）。
ROPE_JUMP_GAP = 6.0      # 绳底比脚底高出这个数 → 站着肯定够不到，立刻起跳抓
ROPE_BACKOFF_X = 20.0    # 后退对齐的目标距离：退到离绳这么远就停稳起跳。
                         # 26 太远（起跳点离绳更远了），20 = 退一点点刚好。
ROPE_RISE_MIN = 20.0     # 视为"真的在往上爬"的最小净上升像素
# 真机试跑暴露：角色爬到绳顶会站上旁边平台，脚底 y 往往比 rope 端点低 40~50px，
# 硬等 y<=端点 永远不成立 -> 顶着 up 到 stuck -> 跳回底层 -> 死循环。
# 与 jump/drop 同一套哲学：净上升够 + 站稳即完成，外层从实际位置重新 A*。
CLIMB_SETTLE_RISE = 60.0   # 允许"站稳即完成"的最小净上升
CLIMB_SETTLE_SEC = 0.6     # 起步 0.6s 内不判站稳（避免爬绳中途短暂停顿误判）
CLIMB_TOP_FRAMES = 3       # 绳顶连续命中才松上键：真机松键后还会自动翻上平台
JUMP_TAP_SEC = 0.06      # Alt 点按时长
ROPE_JUMP_RETRY = 0.55   # 抓绳够不到时，隔多久补一次跳
ROPE_STAND_REACH = 40.0  # 站在地上按"上"能直接抓住绳底的最大高度差。
                         # 绳底在这个范围内就走路对齐，不跳（rope_anchor
                         # 的锚点节点都在绳底地面，跳反而提前起跳脱手）。
ROPE_APPROACH_SLOW = 70.0  # 绳梯前 70px 内改用低频点按，防松键惯性冲过绳心
ROPE_APPROACH_TAP = 0.04
ROPE_APPROACH_PERIOD = 0.26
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
SPEED_MAX = 600.0        # 速度上限 px/s：超过视为定位跳变/传送，不采信
BRAKE_LAG_MAX = 0.50     # speed_brake 上限（秒，含输入/画面响应延迟）

# 每类动作的超时（秒），超时即判 stuck
TIMEOUT = {"walk": 4.0, "jump": 2.2, "climb": 8.0, "drop": 3.0}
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

    def __init__(self, sender, tol=None):
        self.sender = sender
        self.tol = tol or {}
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
        self.jump_dev = None            # 最近一次斜跳的落点偏差（+ = 冲过头）
        # jump_align = 起跳前预对齐容差：jump 步按下 Alt 前先核对实际站位与
        # 规划起跳点 from[0] 的偏差，超过就先微调走过去、停住再跳；已越过
        # 起跳点（朝跳的方向=边缘侧）时立刻原地起跳，绝不继续走。0 = 旧行为
        # （一到 jump 步立即起跳，站位全靠前面的 walk 步碰运气）。
        self.jump_align = max(0.0, float(self.tol.get("jump_align",
                                                      JUMP_ALIGN_X)))
        # edge_slow = 边缘降速区半径（px）：跳板接近步里，人离行走方向侧
        # 平台边缘 ≤ 该值时改用短脉冲点按降速微调，避免全速冲到边缘 +
        # 松键惯性滑出去掉落。0 = 关闭（旧行为）。默认 60。
        self.edge_slow = min(200.0, max(0.0,
                            float(self.tol.get("edge_slow", EDGE_SLOW))))
        # rope_jump_dx = 斜跳上绳距离：向上爬绳时离绳水平距离在
        # (ROPE_ALIGN_X, 该值] 内就不走到正下方，朝绳方向跳起来按上直接抓
        # （玩家惯用操作，省掉精确对齐的走位与步间校对）。0 = 旧行为。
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
        self.speed = 0.0              # 最近一次按住方向键行走的实测速度 px/s
        self.current_speed = 0.0      # 最近两帧的真实速度，松键滑行时也会下降
        self._motion_sample = None    # (total_t, x)
        self._speed_hist = deque()    # (total_t, x)，只在平地行走时采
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
        self._nudge_phase = None     # None / pressing / settling
        self._nudge_timer = 0.0
        self._nudge_still = 0.0
        self._nudge_last_x = None
        self._precision_active = False
        self._drop_still_n = 0
        self._climb_top_n = 0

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
        # 按键顺序硬约束：斜跳必须「先按住方向键，再按跳」——按下顺序
        # 里 jump 永远排最后（_pulse 曾在这里抢先发跳，导致先跳后按方向，
        # 人物朝反方向飞出平台；真机 2026-11-22）。
        for name in sorted(target - self._held, key=lambda k: (k == "jump", k)):
            self.sender(name, True)
        self._held = target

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

    def _begin_step(self, player_world):
        self.t = 0.0
        self.jumped = False
        self.last_jump_t = -99.0
        self.note = ""
        self._nudge_phase = None
        self._nudge_timer = 0.0
        self._nudge_still = 0.0
        self._nudge_last_x = None
        self._precision_active = False
        self._drop_still_n = 0
        self._climb_top_n = 0
        self.hist.clear()
        self._ys = deque(maxlen=4)       # y 稳定窗口，必须每步清空
        self._peak_y = None
        self._y0 = None                  # 本步起始 y（判「离地又落地」）
        self._jump_settle_n = JUMP_SETTLE_FRAMES
        self._y_stable_t = 0.0
        self.rise = 0.0                 # 本步最大上升量
        self.fall = 0.0                 # 本步最大下落量
        self._rope_started_on = False   # 起步坐标已在绳身上（不再跳抓补步）
        # 爬绳专用：对齐锁存 + 抓绳失败检测（真机 45s 试跑暴露的问题）
        self._rope_aligned = False      # 一旦对齐就锁住，不再因 x 噪声退回左右
        self._rope_y0 = None            # 进入爬绳时的 y，用来算净上升
        self._rope_best_y = None        # 爬绳过程中的最小 y（最高点）
        self._rope_dir0 = 0             # 起跳时朝绳的方向（判断是否已越过绳心）
        self._rope_passed = False       # 空中已越过绳心 → 松方向只按上
        self._rope_backoff = False      # 主动后退过：说明本来就要跳抓
        self._rope_xerr_t = 0.0         # 锁存后 x 持续偏离绳心的累计时长
        self._rope_xerr_y0 = None       # 偏离窗口起点的 y（判断有没有净上升）
        self._rope_settle_x = None      # 后退停稳检测的基准 x
        self._rope_settle_n = 0         # 连续静止帧数
        self._rope_jdir0 = 0            # 补跳起跳时朝绳的方向
        self._rope_jpassed = False      # 补跳空中已越过绳心 → 松方向只按上
        self._climb_lastx = None        # 上一帧 x（判断爬绳时还在滑行）
        self._climb_moving = False      # 本帧是否仍在明显移动（>2px/帧）
        self._grab_n = 0                # 本步跳抓绳的次数（诊断用）
        # 起步就在绳上：CLIMB 步开始时脚底已在 rope x/y 范围内，直接锁存
        # 对齐并开始爬。否则定位 x 的一次抖动会被当成「还没抓绳」，反复
        # 触发斜跳抓绳，把本来应该按上爬的一步耗到超时。
        if (player_world and self.step["action"] == "climb"
                and self.step.get("rope_x") is not None):
            rx = float(self.step["rope_x"])
            ya, yb = self.step.get("rope") or (None, None)
            x0, y0 = player_world[0], player_world[1]
            if (ya is not None and abs(x0 - rx) <= ROPE_GRAB_DX
                    and min(ya, yb) + 8 <= y0 <= max(ya, yb) - 8):
                self._rope_aligned = True
                self._rope_y0 = y0
                self._rope_best_y = y0
                self._rope_started_on = True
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
        """向上爬绳且离绳不远时的替代对齐：朝绳方向跳起来按上直接抓。

        净上升超过 ROPE_RISE_MIN 就认为抓到了（锁存对齐，交给正常爬绳阶段）；
        起跳弧线本身也会上升 20px+，误判时下个阶段「按住上没净上升」的
        stalled 检测会补跳再抓，自愈。一直抓不到最终由 stuck/超时兜底。
        _grab_n 记跳了几次（轨迹面板 note 里可见），真机排查「跳了好几次
        都抓不到」时直接看这个数——通常说明绳底比跳跃峰值还高。
        """
        if self._rope_y0 is None:            # 进入抓绳模式的基准 y
            self._rope_y0 = y
            self._rope_best_y = y
            self._rope_dir0 = 1 if delta > 0 else -1
            self._rope_passed = False
            self._rope_settle_x = None
        self._rope_best_y = min(self._rope_best_y, y)
        if self._rope_y0 - self._rope_best_y > ROPE_RISE_MIN:
            # 抓住了：以最高点为基准重新计净上升，方向键交给阶段 2 松开
            self._rope_aligned = True
            self._rope_y0 = self._rope_best_y
            return False, {UP}
        want = {UP}
        dirk = _dir_key(delta)
        # 空中方向修正只按到"贴近绳子"为止：全程按住会整个人飞过绳子再
        # 掉回来，只能反复补跳（真机 jumpgrab n=3~5 抓不到的主因）。
        # 已越过绳心（delta 变号）或 |dx| 已很小都立刻松方向，只按上抓绳。
        if not self._rope_passed and delta * self._rope_dir0 < 0:
            self._rope_passed = True
        if dirk and not self._rope_passed and abs(delta) > ROPE_GRAB_X + 3.0:
            want.add(dirk)
        # 后退停稳：带着后退惯性直接起跳 = 人还在向远离绳方向滑，
        # 跳跃方向错、直接飞出平台（真机 2026-11-22）。先松键等 x
        # 连续 3 帧不动（≈0.15s），再按住朝绳方向点跳。
        if self._rope_backoff and not self.jumped:
            if self._rope_settle_x is None:
                self._rope_settle_x, self._rope_settle_n = x, 0
            elif abs(x - self._rope_settle_x) > 1.5:
                self._rope_settle_x, self._rope_settle_n = x, 0
            else:
                self._rope_settle_n += 1
            if self._rope_settle_n < 3:
                self.note = (f"settle n={self._rope_settle_n} "
                             f"d={abs(delta):.0f}")
                return False, set()
            self._rope_settle_x = None
        if not self.jumped:
            self._pulse(JUMP)
            self.jumped = True
            self.last_jump_t = self.t
            self._grab_n += 1
        elif self.t - self.last_jump_t > ROPE_JUMP_RETRY:
            self._pulse(JUMP)                # 落回地面没抓到：隔一会儿补一跳
            self.last_jump_t = self.t
            self._grab_n += 1
        self.note = (f"jumpgrab n={self._grab_n} "
                     f"d={abs(delta):.0f} rise={self._rope_y0 - self._rope_best_y:.0f}")
        return False, want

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
        stuck = (False if self._precision_active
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
        self._track_speed(x, act, want)
        self._apply(want)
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
        """从连续帧位移在线测人物水平速度（px/s）。

        只在平地 walk 且按住左右键时采样：空中、静止、动作切换都不污染。
        窗口 SPEED_WINDOW 秒，至少 4 帧；速度上限挡定位跳变/传送尖峰。
        段内换步不清窗口 —— 速度本来就该跨步连续测。
        """
        # current_speed 每帧都从位置变化更新：松键后人物可能继续滑行，
        # 刹车提前量必须跟着衰减。旧实现只在一路按着方向键时更新，滑行
        # 阶段一直用过期高速，最终停在目标前 15~25px 反复重规划。
        if act in ("walk", "climb") and self._motion_sample is not None:
            t0, x0 = self._motion_sample
            span = self.total_t - t0
            if span > 1e-6:
                v = abs(x - x0) / span
                self.current_speed = v if v <= SPEED_MAX else 0.0
        elif act not in ("walk", "climb"):
            self.current_speed = 0.0
        if act in ("walk", "climb"):
            self._motion_sample = (self.total_t, x)
        else:
            self._motion_sample = None

        if (act not in ("walk", "climb")
                or not ({LEFT, RIGHT} & set(want))):
            return
        h = self._speed_hist
        h.append((self.total_t, x))
        while h and self.total_t - h[0][0] > SPEED_WINDOW:
            h.popleft()
        if len(h) < SPEED_MIN_SAMPLES:
            return
        t0, x0 = h[0]
        t1, x1 = h[-1]
        if t1 - t0 < 0.12:
            return
        v = abs(x1 - x0) / (t1 - t0)
        if v <= SPEED_MAX:
            self.speed = v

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
            done = bool(to_jump or abs(delta) <= eps + abs(planned) * 2.0)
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
    def _control(self, st, act, x, y, dt):
        tx, ty = st["to"]
        dx, dy = st["dx"], st["dy"]

        if act == "walk":
            delta = tx - x
            planned = 1 if dx > 0 else -1 if dx < 0 else 0
            # 在线测速 → 预测刹车：松键后按当前速度惯性前冲 v*brake_lag，
            # 提前这么多触发到达正好抵消过冲；speed_brake=0 时退回旧行为。
            brake_speed = self.current_speed
            self.arrive_x = (ARRIVE_X + self.walk_lead
                             + brake_speed * self.brake_lag)
            # 微调步：计划步长比「基础到达余量」（ARRIVE_X+walk_lead）还短
            # —— 沿用 arrive_x 会一帧不按键就「已到达」（见 WALK_NUDGE_EPS
            # 注释）。这种步改用紧容差 + 惯性预测项，逼它真的按键走完，
            # 锚点才能站准；分类用计划步长（稳定），不用随速度变的 arrive_x。
            precise = bool(st.get("precise"))
            precise_near = (precise
                            and abs(delta) <= PRECISION_NUDGE_MAX)
            nudge = precise or abs(dx) <= ARRIVE_X + self.walk_lead
            # 跳板接近步：**读 step 自带标记**（规划器在完整路线里写好）。
            # 不能用 plan[i+1] 判断 —— 自动寻路的连续巡航把 jump 切到另一段、
            # 单步页一次只塞一步，那个判断永远 False，正是 2026-11-22
            # 「参数没效果、人还是掉下去」的根因。起跳点常贴平台边缘，
            # 普通到达余量（14+lead+brake 可达 50px）和 45px 越线容忍会让
            # 人冲过边缘直接掉下去：紧到达 + 取消越线捷径 + 贴边降速。
            to_jump = bool(st.get("to_jump"))
            to_climb = bool(st.get("to_climb"))
            to_drop = bool(st.get("to_drop"))
            # 终点精确落点始终脱离巡航停稳；巡航只负责中间长直路，不能把
            # 终点精度交给带刹车间隙的 `arrive_x`，否则距离 31px 会被误
            # 当成“已到达”。跳板接近步在巡航中仍保持连续移动，临近边缘
            # 自然转入慢速/跳步，避免每一次点按都触发长刹停而滑出平台。
            if (abs(delta) <= PRECISION_NUDGE_MAX
                    and (precise
                         or ((to_jump or to_drop) and not self.cruise))):
                return self._precision_walk(x, delta, dt, planned, to_jump)
            # 边缘降速区：跳板接近步 + 人已离行走方向侧平台边缘 ≤ edge_slow
            # → 短脉冲点按低速微调，松键时速度本就低、惯性过冲自然小。
            slow = precise_near or (to_jump and self._near_edge(st, x, delta))
            if to_climb:
                ax = WALK_NUDGE_EPS + brake_speed * self.brake_lag
            elif to_jump or to_drop:
                # 慢速区不加 brake 预测项：脉冲测速会失真，且低速本身
                # 惯性就小；固定紧容差逼它真的走到起跳点再停。
                # 但容差必须至少覆盖一帧的移动量：离线/轻惯性时一帧可能
                # 直接跨 6px，把 4px 阈值从台内跨到台外（真机 20Hz 下也会
                # 因定位抖动发生）。保留一帧的实际位移，宁可早停 1~2px，
                # 也不跨过安全起跳点掉下平台。
                frame_step = self.speed * max(0.0, float(dt))
                ax = max(WALK_NUDGE_EPS + 3.0,
                         frame_step + 2.0) + brake_speed * self.brake_lag
            elif nudge:
                ax = WALK_NUDGE_EPS + brake_speed * self.brake_lag
            else:
                ax = self.arrive_x
            done = abs(delta) <= ax
            if not done and not to_jump and not precise:
                done = (planned and delta * planned < 0
                        and abs(delta) < (WALK_NUDGE_CROSS if nudge else 45))
            if not done and to_jump:
                # 跳板接近步：一旦越过起跳点立即判「到达」松键停下，
                # 绝不带惯性继续朝平台边缘走（走过去 = 直接掉下去）。
                # 停下后由 jump 步的 prewalk / 越线即跳兜底。
                done = bool(planned and delta * planned < 0)
            self.note = (f"d={delta:.0f} ax={ax:.0f}"
                         + (" N" if nudge else "") + (" J" if to_jump else "")
                         + (" S" if slow else "") + (" P" if precise else ""))
            if not done:
                dirk = RIGHT if delta > 0 else LEFT
                if to_climb and abs(delta) <= ROPE_APPROACH_SLOW:
                    phase = self.total_t % ROPE_APPROACH_PERIOD
                    want = {dirk} if phase < ROPE_APPROACH_TAP else set()
                else:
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
                if (align > 0 and abs(pdx) > align
                        and not past):
                    # prewalk 就在贴边起跳点附近，同样走慢速脉冲微调，
                    # 别让最后这几像素又全速冲出边缘。
                    pslow = self._near_edge(st, x, pdx)
                    self.note = (f"prewalk d={pdx:.0f}"
                                 + (" S" if pslow else ""))
                    return False, self._slow_keys(_dir_key(pdx), pslow)
                if (st.get("takeoff_edge") and jdir and past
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
                    return False, self._slow_keys(_dir_key(pdx), pslow)
                # 垂直跳前等残余横移停稳：快续/巡航上一步带着 ~100px/s
                # 的惯性，垂直跳即使松了方向键也会沿惯性飞出去几十 px
                # （真机 2026-11-22：(2430,1681) 垂直上跳落到了 2384）。
                # 斜跳仍保持「先方向后跳」的既有按键时序不变。
                if st.get("takeoff_wall") and abs(pdx) > WALK_NUDGE_EPS:
                    # 墙前起跳不允许提前跳：先连续按住方向走到墙前半宽边界
                    # （不用慢速脉冲，几 px 的脉冲 CH9329/游戏可能完全丢掉）。
                    self.note = f"prewalk-wall d={pdx:.0f}"
                    return False, {_dir_key(pdx)}
                prev_x = getattr(self, "_prev_x", None)
                moving = (prev_x is not None
                          and abs(x - prev_x) > JUMP_SETTLE_MOVE)
                if abs(dx) < VERTICAL_JUMP_DX:
                    settled = getattr(self, "_jump_settle_n",
                                      JUMP_SETTLE_FRAMES)
                    self._jump_settle_n = 0 if moving else settled + 1
                    if self._jump_settle_n < JUMP_SETTLE_FRAMES:
                        self.note = (f"pre-jump settle "
                                     f"n={self._jump_settle_n}")
                        return False, set()
                self._pulse(JUMP)
                self.jumped = True
                self.last_jump_t = self.t
            if self._y0 is None:
                self._y0 = y
            self.rise = max(self.rise, self._y0 - y)   # 离地高度
            self._peak_y = (y if self._peak_y is None
                            else min(self._peak_y, y))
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
            lead_eff = max(
                6.0,
                self.speed * JUMP_RISE_GLIDE + self.jump_lead_trim,
                (0.0 if rising else self.jump_lead + self.jump_lead_trim),
            )
            # 提前量不能大于这一跳需要横移的距离本身，否则短平跳/下跳从
            # 起跳第一帧就被判“已经够近”，方向键一次都不按，人物垂直落回原地。
            if dirk:
                lead_eff = min(lead_eff, max(0.0, abs(dx) - 6.0))
            # 已经掉到目标平台下方 → 松方向原地落，别带方向键走出更远。
            # 但起跳瞬间人必然在目标下方，斜跳又必须先按方向再按跳 ——
            # 只在起跳 0.3s（已过上升主力段）后才允许按 y 判定松键。
            y_ok = (y - ty) <= LAND_Y
            air_t = ((self.t - self.last_jump_t)
                     if self.last_jump_t is not None else -1.0)
            if (dirk and (air_t < 0.3 or y_ok)
                    and (tx - x) * (1 if dirk == RIGHT else -1) > lead_eff):
                want.add(dirk)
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
            self.note = f"rise={self.rise:.0f} land={int(landed)}"
            # 已经落到目标平台附近，或起跳后落地 → 都算这一步完成；
            # 但掉到目标平台下方不算（那是掉落事故，交给超时重规划）。
            # 提前完成必须同时满足 x 贴目标 + y 站稳：上跳弧线在半空中
            # 会掠过目标高度，旧判据 x 容差 40px 会在 x 还差 38px 时
            # 宣布完成，接着下一步 WALK 的小碎步就把人带进缝里掉下去。
            near = (abs(x - tx) <= LAND_X and abs(y - ty) <= LAND_Y
                    and jumped_up and self._y_stable(y, dt)
                    and y - self._peak_y >= 8.0)
            done = y_ok and (landed or near)
            if done and dirk:
                # 沿跳向的落点偏差：+ = 冲过目标（掉到平台另一侧），
                # - = 落不到。上层据此调 jump_lead_trim。
                self.jump_dev = (x - tx) * (1 if dirk == RIGHT else -1)
            return done, want

        if act == "climb":
            rx = st["rope_x"]
            ya, yb = st["rope"]
            up = st["climb_dir"] == "up"
            # 滑行检测：快续/巡航冲进爬绳步时人还带着水平惯性，
            # 此时锁存对齐或起跳 = 朝着惯性方向飞出去（真机 2026-11-22
            # 「在绳子下面往外跳」）。位移 >2px/帧 视为仍在滑行。
            self._climb_moving = (self._climb_lastx is not None
                                  and abs(x - self._climb_lastx) > 2.0)
            self._climb_lastx = x
            # 阶段 1：对齐绳梯 x —— **带锁存**。真机小地图黄点定位有 ±16~32px
            # 噪声，x 会反复穿越 ROPE_ALIGN_X；若每次都退回按左右，就会松开 up
            # 让角色脱绳下滑，实测 8 秒里 step 卡在 10/55、y 上下震荡。
            # 一旦对齐成功就锁住，之后无论 x 怎么抖都保持按上。
            if not self._rope_aligned:
                delta = rx - x
                ad = abs(delta)
                # 需要先退出一小段再跳抓时，把阈值留出 8px 回差。旧版
                # 以 20px 为边界，角色刚过 20 就被慢速接近分支推回 16px，
                # 永远到不了跳抓分支，真机在绳子旁来回横跳十几秒。
                approach_floor = max(
                    ROPE_ALIGN_X,
                    ROPE_BACKOFF_X + 8.0 if self.rope_jump_dx > 0 else 0.0)
                if (up and abs(y - yb) <= 8.0 and ad > approach_floor
                        and not self._rope_backoff):
                    # 绳底就在脚边：按在线测得的滑行距离提前松键，直接
                    # 刹到绳心，不再用固定占空比点按（那种点按在一个 1.2s
                    # 卡住窗口里可能只挪 6px，随后被误判 STUCK）。
                    dirk = _dir_key(delta)
                    stop_dist = self.current_speed * self.brake_lag
                    want = ({dirk} if ad > stop_dist + 4.0 else set())
                    self.note = (f"rope-align d={ad:.0f} "
                                 f"stop={stop_dist:.0f}")
                    return False, want
                # 斜跳上绳（默认方式）：向上爬且离绳水平距离在 (对齐容差,
                # rope_jump_dx] 内就不走到正下方像素级对齐，朝绳方向跳起来
                # 按上直接抓——空中按住方向键自带对齐修正，成功率远高于
                # 「先精确对齐再按上」。抓空回落由补跳续命（_grab_n 计次），
                # 一直抓不到最终由 stuck/超时兜底交外层重规划。
                # 前提：绳底悬空够不着（底端比脚底高 REACH 以上）。绳底就在
                # 脚边时（rope_anchor 常态）走过去按上就行，跳只会「还没到
                # 绳子就起跳」白白掉下来。
                if (up and self.rope_jump_dx > 0
                        and ROPE_BACKOFF_X < ad <= self.rope_jump_dx
                        and ((y - yb) > ROPE_STAND_REACH
                             or self._rope_backoff
                             or self._rope_y0 is not None)):
                    return self._rope_jump_grab(x, delta, y, dt)
                if up and self.rope_jump_dx > 0 \
                        and ROPE_GRAB_X < ad <= ROPE_BACKOFF_X:
                    # 差几像素"看似对齐"：直接判对齐按上，手够不着绳只会
                    # 原地干跳（空中推方向的条件 |dx|>16 此时不满足）。
                    # 朝**远离绳**方向退出去——后退几帧越过 ROPE_ALIGN_X
                    # 就落入上面的斜跳窗口，由 _rope_jump_grab 带方向跳抓。
                    # 远离绳方向必然朝人物所在侧的平台内部，不会踩空。
                    self.note = f"backoff d={ad:.0f}"
                    self._rope_backoff = True
                    return False, {_dir_key(-delta)}
                if abs(delta) > ROPE_ALIGN_X:
                    return False, {RIGHT if delta > 0 else LEFT}
                if self._climb_moving:
                    # 还在滑行：先不锁存不按上，松键等惯性归零再对齐
                    self.note = f"slide d={delta:.0f}"
                    return False, set()
                self._rope_aligned = True
                self._rope_y0 = y
                self._rope_best_y = y

            # 阶段 2：按上/下爬
            want = {UP if up else DOWN}
            # 锁存纠错：真在绳上时 x 会一直贴着绳心；锁存后却持续偏离
            # 超过对齐容差（噪声是抖动的，不会 0.5s 一直偏在同侧），
            # 说明其实没抓到绳（抓空落地/定位漂移），解除锁存重新对齐。
            # 真机 2026-11-22：锁存后按住上干等 → STUCK 1.2s 才兜底重规划。
            if abs(rx - x) > ROPE_ALIGN_X:
                self._rope_xerr_t += dt
                if self._rope_xerr_t == dt:      # 偏离窗口起点，记基准 y
                    self._rope_xerr_y0 = y
                if self._rope_xerr_t > 0.5 and self._rope_xerr_y0 - y < ROPE_RISE_MIN:
                    # x 持续偏离且 y 没有净上升 = 真没抓到绳（抓空/漂移），
                    # 解锁重新对齐；y 还在升就是定位噪声，保持锁存。
                    self._rope_aligned = False
                    self._rope_y0 = None
                    self._rope_best_y = None
                    self._rope_backoff = False
                    self._rope_passed = False
                    self._rope_settle_x = None
                    self._rope_jdir0 = 0
                    self._rope_jpassed = False
                    self._rope_xerr_t = 0.0
                    self.jumped = False
                    self.note = f"unlatch d={rx - x:.0f}"
                    return False, set()
                elif self._rope_xerr_t > 0.5:
                    self._rope_xerr_t = 0.0      # 有净上升：当作噪声放过
            else:
                self._rope_xerr_t = 0.0
            if up:
                self._rope_best_y = min(self._rope_best_y, y)
                rised = self._rope_y0 - self._rope_best_y
                # 够不到绳（按住上却迟迟没净上升）→ 跳起来再按上抓绳。
                # 三条触发线互为兜底：
                #   a. 数据驱动：绳底比脚底高 > ROPE_JUMP_GAP（悬空）→ 立刻跳，
                #      不用等 1.5s——卡住检测 0.9s 就会先把干按上的一步判死；
                #   b. 规划器 need_jump 标记（绳底悬空，阈值与 a 一致）；
                #   c. 兜底：等 ROPE_STALL_SEC 还没净上升（数据错了也能自愈）。
                on_rope = rised >= ROPE_RISE_MIN
                out_of_reach = (up and not on_rope
                                and y > yb + ROPE_JUMP_GAP)
                stalled = (self.t > ROPE_STALL_SEC
                           and rised < ROPE_RISE_MIN)
                if (stalled or (st.get("need_jump") and not on_rope)
                        or out_of_reach) and not self._climb_moving \
                        and not getattr(self, "_rope_started_on", False):
                    if not self.jumped:
                        self._pulse(JUMP)
                        self.jumped = True
                        self.last_jump_t = self.t
                        self._rope_jdir0 = (1 if (rx - x) > 0 else -1
                                            if abs(rx - x) > 1.0 else 0)
                        self._rope_jpassed = False
                    elif (self.t - self.last_jump_t > ROPE_JUMP_RETRY
                          and y > yb + ROPE_JUMP_GAP
                          and rised < ROPE_RISE_MIN):
                        self._pulse(JUMP)
                        self.last_jump_t = self.t
                        self._rope_jdir0 = (1 if (rx - x) > 0 else -1
                                            if abs(rx - x) > 1.0 else 0)
                        self._rope_jpassed = False
                    # 空中朝绳方向推一把：人还离绳有水平距离时原地直上直下
                    # 永远蹭不到绳（抓绳时按住左右键不影响攀爬）。阈值用
                    # ROPE_GRAB_X：差 4px 以上就该空中修正，16px 太宽——
                    # 「看似对齐」的原地补跳正是抓空的主因（真机 2026-11-21）
                    # 但只推到贴近绳心为止：全程按住会整个人飞过绳子再掉到
                    # 平台外面（真机 2026-11-22 掉下去的主因）。越过绳心
                    # （delta 变号）立刻松方向只按上。
                    dk = _dir_key(rx - x)
                    if (not self._rope_jpassed
                            and self._rope_jdir0
                            and (rx - x) * self._rope_jdir0 < 0):
                        self._rope_jpassed = True
                    if (dk and not self._rope_jpassed
                            and abs(rx - x) > ROPE_GRAB_X):
                        want.add(dk)
            edge = ya if up else yb
            if up:
                # 绳顶会有一段“自动翻上平台”的动画，定位可能在 90~140px
                # 间跳两帧。旧版单帧越过 edge+3 就松 UP，结果人还挂在绳上，
                # 随后自动翻台把位置甩到另一侧并触发安全停机。要求连续
                # 3 帧都落在绳顶小带内再完成，期间保持 UP。
                near_top = edge - 8.0 <= y <= edge + 5.0
                self._climb_top_n = self._climb_top_n + 1 if near_top else 0
                done = self._climb_top_n >= CLIMB_TOP_FRAMES
            else:
                done = y >= edge - CLIMB_DONE_Y
            # 「爬上去站稳了」也算完成：真机角色爬到绳顶会站到旁边平台，
            # 脚底 y 比 rope 端点低几十像素，硬等精确端点会死循环。
            # 但人还贴在绳心（x 没偏离）时必须继续按上翻上平台，否则
            # 停在梯顶 y=edge+9 松键，下一步 WALK 按右完全不生效。
            if (not done and up and self.t > CLIMB_SETTLE_SEC
                    and y > edge + 15.0):
                rised = self._rope_y0 - self._rope_best_y
                if rised >= CLIMB_SETTLE_RISE and self._y_stable(y, dt):
                    done = True
            rise_n = ((self._rope_y0 - self._rope_best_y)
                      if self._rope_y0 is not None else 0.0)
            self.note = (f"al={int(self._rope_aligned)} rise={rise_n:.0f} "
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
                    if abs(tx - x) > lead:
                        want.add(dirk)
            else:
                # 走出平台边缘时先朝开放边缘走；已经离地后再朝规划的落点
                # 横向漂移。边缘方向与落点方向相反时，这是必须的两段控制。
                falling = (self.fall > 0.5
                           or (self._y0 is not None and y > self._y0 + 1.0))
                edge_dir = int(st.get("edge_dir", 0) or 0)
                air_dir = int(st.get("air_dir", 0) or 0)
                want = {DOWN}
                if falling and air_dir:
                    want.add(RIGHT if air_dir > 0 else LEFT)
                elif edge_dir:
                    want.add(RIGHT if edge_dir > 0 else LEFT)
                elif dirk:
                    want.add(dirk)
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
        if len(self._ys) < 3:
            return False
        return max(self._ys) - min(self._ys) <= LAND_STABLE

    # ---- 便捷查询 -------------------------------------------------------
    def progress(self):
        return {"i": self.i, "n": len(self.plan),
                "action": self.step["action"] if self.step else None,
                "state": self.status.get("state")}
