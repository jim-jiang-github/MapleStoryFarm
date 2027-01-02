# -*- coding: utf-8 -*-
"""挂机决策：一个线程按优先级决定「什么时候按哪个键」。"""
from __future__ import annotations

import math
import threading
import time

from bot import config
from bot import geometry
from bot import tuning
from inputs import keymap
from inputs.sender import Sender


class Bot:
    """一个线程 + 一份配置 + 一份状态。

    get_state() 由 runtime/botrun.py 提供，返回：
        {"fg": bool,            # 游戏窗口是否在前台
         "hp": float | None,    # 血量百分比 0~100，读不到就是 None
         "char": [x1,y1,x2,y2] | None,      # 人物名字牌框（全分辨率像素）
         "size": (w, h) | None,             # 画面尺寸：char 丢了拿它造中心锚点
         "monsters": [{"name","box","conf"}]}
    按键通过 self.sender(name, down) 发，测试时可以换成记录器。
    """

    TICK = 0.02          # 主循环节拍
    TAP_MS = 55          # 「点一下」的按住时长：够游戏识别成一次按键，又不至于走出一步
    PICK_DETECT_RADIUS = 45.0  # 掉落检测拾取：脚底到掉落框的距离（按名字牌高度缩放）
    LOST_FLIP_SEC = 2.0  # 丢定位后往一边走这么久还没认回来 → 掉头往另一边找
    MP_READ_HOLD_SEC = 0.6  # 蓝条闪动读不到时，短暂沿用最近一次有效 MP
    CHASE_STALL_SEC = 1.2          # 追怪时目标距离多久没缩短就算卡住
    CHASE_STALL_PX = 4.0           # 距离至少缩短这么多像素才算有推进
    CHASE_RECOVER_COOLDOWN_SEC = 1.8  # 脱困动作之间的最短间隔
    BUFF_SEND_RETRY_SEC = 0.5      # 按键发送失败后的重试间隔
    BUFF_REPEAT_COUNT = 5          # 到期后连续重发：单次容易被其他动作卡掉
    BUFF_REPEAT_INTERVAL_SEC = 0.1 # 两次按键之间的间隔
    MM_RETURN_BLIND_SEC = 3.0      # 已确认越界后黄点短暂丢失时，最多盲走回程多久
    MM_WALL_BLIND_SEC = 0.5       # 黄点刚丢失时，最后确认的边界墙继续封锁多久
    SMART_SMOOTH_SEC = 0.35        # 左右怪物密度平滑时间常数，抗单帧漏检
    APPROACH_MAX_SEC = 0.8         # 单侧短距离贴近的最长时间，防止卡住来回蹭
    TOGO_TOL_U = 0.025            # 回到定点的小地图横向容差（HUD 宽度占比）
    TOGO_DEFAULT_SPEED_U_S = 0.06  # 未采样到移动速度时的保守估计（HUD 宽度/秒）
    TOGO_MIN_SPEED_U_S = 0.02
    TOGO_MAX_SPEED_U_S = 0.50
    TOGO_MARGIN_S = 0.5           # 倒推出发时刻的额外余量
    def __init__(self, get_state, sender=None, defer_sender=False,
                 startup_hook=None):
        self.get_state = get_state
        self.cfg = config.load_cfg()
        # sender 传进来时是测试用的假出口（只记录事件，不发真按键）；
        # 不传就按界面配置打开全局键鼠出口。
        self.sender = sender or Sender(self.cfg["input"], self.cfg["hid_port"],
                                       defer_start=defer_sender)
        self._lock = threading.Lock()
        self._activity_lock = threading.RLock()
        self._input_pause_owner = ""
        self._input_override = None
        self._status = {"act": "空闲", "target": "", "hp": None, "face": 0,
                        "atk": 0, "pot": 0, "mpot": 0, "buff": 0,
                        "pick": 0, "jmp": 0, "err": "", "ability": None}
        self._thread = None
        self._stop_event = threading.Event()
        # 挂机启动前的运行时步骤（当前用于打开/读取/关闭能力面板）。
        # 单测和纯决策调用不传时保持旧行为。
        self._startup_hook = startup_hook
        self._startup_pending = False
        self._ability = None
        self._held = 0            # 当前按住的左右方向：-1 / 0 / 1
        self._down = set()        # 当前真的按住没松的键（别对没按的键发抬起）
        self._face = 0            # 上一次转向的方向（攻击朝这一侧）
        self._face_anchor = None  # 朝向观测锚点：人物身体中心的最近参考位置
        self._last_cx = None      # 最后认到人时的身体中心：丢定位后往回走的方向参考
        self._lost_since = None   # 丢定位的起始时刻（掉头搜索的节拍）
        self._lost_dir = 1        # 丢定位期间往哪边走
        self._t_turn = 0.0        # 上一次转身的时刻：转完要等一帧再打，否则打的是旧朝向
        self._was_fg = False      # 上一轮游戏是否在前台（重新拿回焦点时朝向不可信）
        self._t_pots = [0.0] * config.POT_SLOTS  # 每格红药上次按下的时刻，各格独立冷却
        self._pot_counts = [0] * config.POT_SLOTS  # 每格红药本轮按下次数
        self._pot_key = None      # 当前在用的红药键
        self._pot_slot = -1       # 最近一次选中的红药格，用于状态说明
        self._t_mpots = [0.0] * config.POT_SLOTS  # 每格蓝药上次按下的时刻，各格独立冷却
        self._mpot_counts = [0] * config.POT_SLOTS  # 每格蓝药本轮按下次数
        self._mp_key = None       # 当前在用的蓝药键
        self._mp_slot = -1        # 最近一次选中的蓝药格，用于状态说明
        self._last_mp = None      # 最近一次有效 MP，供短暂识别失败期间判断技能可用性
        self._last_mp_at = 0.0
        self._t_atk = 0.0
        self._t_jump = 0.0
        self._t_sk = {}         # 每个技能上次出手的时刻（键 = 技能键名）
        self._t_buffs = {}      # 每个 Buff 上次释放的时刻（键 = 格位 + 按键）
        self._buff_counts = {}  # 每个 Buff 本次运行的释放次数
        self._t_pick = 0.0
        self._chase_side = 0       # 上次追怪方向
        self._chase_last_dist = None  # 上次追怪时的目标距离
        self._chase_stuck_since = None  # 目标距离停止缩短的起点
        self._chase_recover_at = 0.0  # 下次允许脱困的时刻
        self._buff_retry_at = {}    # 每个 Buff 发送失败后的重试时刻
        self._buff_bursts = {}      # 正在进行的到期连发：格位 -> 次数/下次时刻
        self._jcast = None      # 跳放待续段：(待按动作, 按键, 到期时刻)。负数延迟先跳、
                                # 后补技能；正数延迟先放技能、后补跳；到期后清空。
        self._patrol_dir = 1
        self._patrol_last_u = None     # 上次确认有推进时的小地图黄点横坐标
        self._patrol_stall_since = 0.0  # 黄点多久没按巡逻方向推进
        self._mm_wall = None      # 小地图墙（-1/1/None），每帧按黄点重算
        self._mm_wall_last = None     # 最后一次确认的边界墙，黄点刚丢失时继续封外侧
        self._mm_wall_last_at = 0.0
        self._togo_next_at = 0.0
        self._togo_anchor_at = 0.0
        self._togo_stay_until = 0.0
        self._togo_phase = ""
        self._togo_speed_u_s = 0.0
        self._togo_last_u = None
        self._togo_last_u_at = 0.0
        self._mm_wall_zone = None     # 边界墙对应的范围，换范围后旧墙立即作废
        self._area_return_dir = None  # 已确认越界后的回程方向，黄点闪烁时短暂沿用
        self._area_return_at = 0.0
        self._area_return_zone = None
        self._area_speed_u_s = 0.0    # 黄点实测移动速度（HUD 宽度/秒），用于边界预测
        self._area_last_u = None
        self._area_last_u_at = 0.0
        self._smart_left = 0.0        # 平滑后的左右可达怪密度分
        self._smart_right = 0.0
        self._smart_at = 0.0
        self._approach_side = 0       # 短距离贴近的当前方向
        self._approach_since = 0.0
        # 只读诊断：导出调试包时把「YOLO 看到什么、挂机按什么规则筛掉」一起带出去。
        # 更新它不改任何按键或走位，只记录当前一轮决策的现场。
        self._diag = {}
        self._export_capture = False

    # ---- 对外 ----
    def snapshot(self):
        with self._lock:
            st = dict(self._status)
            st["pot_counts"] = list(self._pot_counts)
            st["mpot_counts"] = list(self._mpot_counts)
            return dict(self.cfg), st

    def reset_pot_counts(self, kind=None):
        """只清界面上的每格喝药计数，不碰按键配置和各格冷却。

        kind 传 hp/mp 时只清对应一组，删除喝药点后用它避免格位前移造成计数错位。
        """
        with self._lock:
            if kind != "mp":
                self._pot_counts = [0] * config.POT_SLOTS
            if kind != "hp":
                self._mpot_counts = [0] * config.POT_SLOTS

    def diag_snapshot(self):
        with self._lock:
            out = dict(self._diag)
            out["export_capture"] = self._export_capture
            return out

    def set_export_capture(self, active):
        """调试包采样期间保留挂机决策。

        只有 CH9329F 这类不依赖本机前台窗口的出口才会打开；
        软件注入时点击 WebUI 会把焦点从游戏抢走，继续发键会打进浏览器。
        """
        with self._lock:
            self._export_capture = bool(active)

    @staticmethod
    def _diag_mobs(monsters, limit=16):
        rows = []
        for m in list(monsters or [])[:limit]:
            box = m.get("box") if isinstance(m, dict) else None
            try:
                box = [float(v) for v in box] if box and len(box) == 4 else None
            except (TypeError, ValueError):
                box = None
            rows.append({"name": m.get("name") if isinstance(m, dict) else None,
                         "box": box,
                         "conf": m.get("conf") if isinstance(m, dict) else None,
                         "hp_pct": m.get("hp_pct") if isinstance(m, dict) else None,
                         "hp_state": m.get("hp_state") if isinstance(m, dict) else None,
                         "hp_ghost": m.get("hp_ghost") if isinstance(m, dict) else None})
        return rows

    @staticmethod
    def _drop_near_char(char, drops, radius):
        """人物脚底（名字牌中心）到掉落框的最短距离是否足够近。

        掉落物画在人物脚下附近，按名字牌高度把半径等比缩放，换分辨率/缩放时
        判定范围跟着人物一起变，不会在放大后缩水或缩小后变得过宽。
        """
        if not char or len(char) != 4 or not drops:
            return False
        try:
            cx = (float(char[0]) + float(char[2])) / 2.0
            cy = (float(char[1]) + float(char[3])) / 2.0
            k = max(8.0, float(char[3]) - float(char[1])) / 16.0
            limit = float(radius) * k
        except (TypeError, ValueError):
            return False
        for d in drops:
            box = d.get("box") if isinstance(d, dict) else None
            if not box or len(box) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            dx = max(x1 - cx, 0.0, cx - x2)
            dy = max(y1 - cy, 0.0, cy - y2)
            if dx * dx + dy * dy <= limit * limit:
                return True
        return False

    def _pick_needed(self, cfg, st):
        """这一轮该不该按拾取键。

        默认关闭掉落检测时保持原行为：自动补给开着就每 200ms 按一次。
        开启后只在 YOLO 看到掉落物且人物已经走到上面/旁边时按，
        其它地方不按；人物丢失或检测没开时也不按。
        """
        if not cfg.get("pick_detect", False):
            return True
        if not st.get("detect_on") or not st.get("drops"):
            return False
        return self._drop_near_char(st.get("char"), st.get("drops"),
                                    self.PICK_DETECT_RADIUS)

    def _set_diag(self, **kw):
        with self._lock:
            self._diag.update(kw)

    def set_input_override(self, mode):
        if mode not in (None, "hid", "soft"):
            raise ValueError("未知的启动输入模式")
        with self._lock:
            self._input_override = mode
        self.update_cfg({}, save=False)

    def update_cfg(self, patch, save=True, source="config"):
        patch = dict(patch or {})
        with self._lock:
            # 兼容还开着旧页面发来的 patrol 开关：新逻辑只有 bot_mode。
            if "bot_mode" not in patch and "patrol" in patch:
                if patch.get("patrol"):
                    patch["bot_mode"] = "patrol"
                elif self.cfg.get("bot_mode") == "patrol":
                    patch["bot_mode"] = "fixed"
            old_on = bool(self.cfg.get("on"))
            merged = dict(self.cfg)
            merged.update(patch)
            self.cfg = config.clamp_cfg(merged)
            cfg = dict(self.cfg)
            input_mode = self._input_override or cfg["input"]
        if old_on != bool(cfg.get("on")):
            print(f"[bot] 挂机状态 {old_on}->{bool(cfg.get('on'))} "
                  f"source={source} time={time.strftime('%H:%M:%S')}", flush=True)
        if save:
            config.save_cfg(cfg)
        mode_changed = any(k in patch for k in ("bot_mode", "area_style"))
        if mode_changed:
            # 动态切换打怪模式时清掉上一套算法的临时记忆，避免旧密度分/制动速度
            # 或旧回程墙带进新模式。
            self._smart_left = self._smart_right = 0.0
            self._smart_at = 0.0
            self._approach_side = 0
            self._approach_since = 0.0
            self._area_speed_u_s = 0.0
            self._area_last_u = None
            self._area_last_u_at = 0.0
            self._area_return_dir = None
            self._area_return_at = 0.0
            self._area_return_zone = None
            self._mm_wall_last = None
            self._mm_wall_last_at = 0.0
            self._mm_wall_zone = None
        if any(k in patch for k in ("bot_mode", "area_style", "togo_enabled",
                                    "togo_interval", "togo_stay", "togo_x")):
            was_togo = self._togo_phase
            self._reset_togo(cfg)
            if was_togo:
                self._set_dir(0)
        # 换按键出口：先把手上的键松开（硬件那边关串口时会补一帧全零，
        # 软件注入的键得自己抬），再重连。测试用的假出口没有 configure，就跳过。
        if hasattr(self.sender, "configure"):
            self.release_all()
            try:
                self.sender.configure(input_mode, cfg["hid_port"])
            except Exception as e:  # noqa: BLE001
                self._set_status(err=f"切换输入方式失败: {e}")
            # 换出口后必须把本地「按住中」状态也清掉：否则 bot 以为方向键
            # 还按着，_set_dir 不会再发按下帧，新出口（尤其 CH9329）收不到键。
            self.release_all()
        return cfg

    def input_info(self):
        """面板上「按键出口」那几行：现在实际用的是什么、为什么退到软件。"""
        s = self.sender
        if not hasattr(s, "describe"):
            return {"now": "测试替身", "err": "", "mode": "test", "port": ""}
        route = s.active_route() if hasattr(s, "active_route") else s.mode
        return {"now": s.describe(), "err": s.err, "mode": s.mode,
                "route": route,
                "port": s.hid.port if s.hid is not None else s.req_port}

    def area_monster_count(self):
        """当前范围过滤后的可见怪物数，供循环刷怪判断区域是否暂时清空。"""
        with self._lock:
            try:
                return max(0, int(self._diag.get("filtered_monster_count") or 0))
            except (AttributeError, TypeError, ValueError):
                return 0

    def begin_input_pause(self, owner):
        """等待当前决策帧结束，释放按键并阻止后续自动输入。"""
        owner = str(owner or "").strip()
        if not owner:
            raise ValueError("暂停输入必须有所有者")
        with self._activity_lock:
            with self._lock:
                current = self._input_pause_owner
                if current and current != owner:
                    return False
                self._input_pause_owner = owner
            # 当前决策帧已结束，此时释放可确保没有旧动作和聊天按键交错。
            self.release_all()
            self._set_status(act="聊天中", target="", err="")
        return True

    def end_input_pause(self, owner):
        """恢复自动决策；下一次决策线程节拍会继续原来的挂机/补给状态。"""
        owner = str(owner or "").strip()
        with self._activity_lock:
            with self._lock:
                if self._input_pause_owner == owner:
                    self._input_pause_owner = ""
                    return True
        return False

    def set_on(self, on, save=True, source="bot"):
        on = bool(on)
        self._buff_bursts.clear()
        patch = {"on": on}
        if on:
            # 挂机打开时自动补血/补魔，并单独开启自动拾取。
            patch["auto_supplies"] = True
            patch["auto_hp"] = True
            patch["auto_mp"] = True
            patch["pick"] = True
            self._ability = None
            self._set_status(ability=None)
        self.update_cfg(patch, save=save, source=source)
        if on:
            self.release_all()        # 启动时清掉所有残留按键状态，重发第一帧
            self._reset_togo(self.cfg)
            if self._startup_hook is not None:
                self._startup_pending = True
                begin = getattr(self._startup_hook, "begin", None)
                if callable(begin):
                    begin()
            else:
                self._startup_pending = False
                self._after_startup(self.cfg)
            self._reset_face()        # 刚开：不知道角色现在朝哪，第一下必须转身
            self._t_turn = 0.0
            self._patrol_last_u = None
            self._patrol_stall_since = 0.0
            self._ensure_thread()
        else:
            self.release_all()
            self._reset_togo(self.cfg, active=False)
        return on

    def set_auto_supplies(self, on, save=True):
        """自动补 HP / MP 的兼容总开关；拾取由挂机流程单独控制。"""
        on = bool(on)
        if self.cfg.get("on", False) and not on:
            on = True
        patch = {"auto_supplies": on, "auto_hp": on, "auto_mp": on}
        self.update_cfg(patch, save=save)
        if on:
            self.release_all()
            self._ensure_thread()
        elif not self.cfg.get("on", False):
            self.release_all()
        return on

    def set_auto_potion(self, kind, on, save=True):
        """分别开关自动补 HP / MP；挂机开启时保持自动打开。"""
        if kind not in ("hp", "mp"):
            raise ValueError("未知的自动补给类型")
        on = bool(on)
        if self.cfg.get("on", False) and not on:
            on = True
        patch = {f"auto_{kind}": on}
        hp = bool(self.cfg.get("auto_hp", False))
        mp = bool(self.cfg.get("auto_mp", False))
        if kind == "hp":
            hp = on
        else:
            mp = on
        patch["auto_supplies"] = hp or mp
        self.update_cfg(patch, save=save, source=f"auto-{kind}")
        if patch["auto_supplies"]:
            self.release_all()
            self._ensure_thread()
        elif not self.cfg.get("on", False):
            self.release_all()
        return on

    def ensure_active(self):
        """配置变化后按需启动决策线程；Buff 只在挂机运行时执行。"""
        if self.cfg.get("on") or self.cfg.get("auto_supplies"):
            self._ensure_thread()

    def _ensure_thread(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="bot", daemon=True)
        self._thread.start()

    def stop(self):
        with self._lock:
            self.cfg["on"] = False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("bot did not stop within 10 seconds")
            self._thread = None
        self.release_all()
        if hasattr(self.sender, "close"):
            self.sender.close()

    # ---- 按键封装 ----
    @staticmethod
    def _send_ok(result):
        # 测试替身沿用旧接口，返回 None 视为成功；真实 Sender 返回 (ok, route)。
        if result is None:
            return True
        if isinstance(result, tuple):
            return bool(result[0])
        return bool(result)

    def _press(self, name):
        ok = self._send_ok(self.sender(name, True))
        self._down.add(name)
        return ok

    def _release(self, name):
        # 只抬真的按着的键：失焦时每轮都会调一次 release_all，无脑发抬起会有两个坏处
        # ——每 20ms 空转 8 次 SendInput，更糟的是你在别的窗口按着 Ctrl，会被它按掉。
        if name not in self._down:
            return True
        ok = self._send_ok(self.sender(name, False))
        # CH9329 的键盘帧是全量状态。抬起失败时不能把本地状态清掉，否则
        # release_all 也认为没有键，硬件里残留的按下状态就再也收不到抬起帧。
        if ok:
            self._down.discard(name)
        return ok

    def _tap(self, name, ms=None):
        pressed = self._press(name)
        time.sleep((ms or self.TAP_MS) / 1000.0)
        released = self._release(name)
        return pressed and released

    def _tap_together(self, names, ms=None):
        """同一时刻按下并松开多个键；有批量出口时合成同一输入帧。"""
        keys = []
        for name in names:
            if name and name not in keys:
                keys.append(name)
        if not keys:
            return True
        bulk = hasattr(self.sender, "set_keys")
        if bulk:
            pressed = self._send_ok(self.sender.set_keys(keys, True))
            self._down.update(keys)
        else:
            pressed = True
            for name in keys:
                pressed = self._press(name) and pressed
        time.sleep((ms or self.TAP_MS) / 1000.0)
        if bulk:
            active = [name for name in keys if name in self._down]
            if active:
                released = self._send_ok(self.sender.set_keys(active, False))
                if released:
                    self._down.difference_update(active)
            else:
                released = True
        else:
            released = True
            for name in keys:
                released = self._release(name) and released
        return pressed and released

    def _move_jump_step(self, cfg, now):
        """移动途中按配置间隔点跳：方向键保持按住，边走边跳。

        只在没有怪进入攻击范围、人物确实正在走（_held 非 0）时调用；
        跳放连招等待段不会插入移动跳，_t_jump 也沿用同一个跳跃冷却时钟。
        """
        if not cfg.get("move_jump") or not self._held or self._jcast:
            return
        try:
            interval_ms = float(cfg.get("move_jump_ms") or tuning.JUMP_COOLDOWN_MS)
        except (TypeError, ValueError):
            interval_ms = tuning.JUMP_COOLDOWN_MS
        if (now - self._t_jump) * 1000.0 < interval_ms:
            return
        if not self._tap(cfg.get("jump_key") or "AltLeft"):
            return
        self._t_jump = now
        self._count("jmp")
        act = str(self._status.get("act") or "")
        if "边走边跳" not in act:
            self._set_status(act=(act + " · 边走边跳") if act else "边走边跳")

    def _set_dir(self, want, force=False, limit=True):
        """把「按住的左右」调整到 want（-1 左 / 0 松 / 1 右）。

        force 用于卡住超时后重新按下同一个方向：内部状态以为键还按着，
        但游戏可能因为切出口/失焦/串口复位没收到，必须补一帧抬起+按下。
        limit=False 只给贴边转身用，出站放技能后立刻松手。
        """
        if want and limit and not self._can_walk(want):
            want = 0
        if want == self._held and not force:
            if want == 0:
                # 本地以为松手了，但 _down 里还留着方向键时补发抬起。
                for name in ("left", "right"):
                    self._release(name)
            return
        if force:
            self._release("left")
            self._release("right")
        elif self._held == -1:
            self._release("left")
        elif self._held == 1:
            self._release("right")
        self._held = 0
        if want == -1:
            self._press("left")
        elif want == 1:
            self._press("right")
        self._held = want

    def _jump_off_rope(self):
        """开始挂机前先下绳：按住一侧方向键，再点一下跳跃。

        方向沿用上次朝向，未知时默认向右。动作一律走 self.sender，
        因此 CH9329 / 软件注入的选择跟挂机其它按键保持一致。
        """
        side = -1 if self._face < 0 else 1
        if self._mm_wall == side:
            side = -side
        self._set_dir(side)
        time.sleep(0.04)
        self._tap(self.cfg.get("jump_key") or "AltLeft")
        self._t_jump = time.time()
        self._set_dir(0)

    def release_all(self):
        for name in list(self._down):
            if self._send_ok(self.sender(name, False)):
                self._down.discard(name)
        # 让硬件出口发一帧全零状态：即使 bot 的 _down 已失同步，
        # CH9329 里残留的按下状态也会被这一帧清掉。
        sender_release = getattr(self.sender, "release_all", None)
        if sender_release is not None:
            try:
                sender_release()
            except Exception:  # noqa: BLE001
                pass
        self._held = 0
        # 空中的跳放连招一并作废：键都松了（失焦/停机/换配置），续招没有意义
        self._jcast = None
        self._area_return_dir = None
        self._area_return_at = 0.0
        self._area_return_zone = None
        self._mm_wall_last = None
        self._mm_wall_last_at = 0.0
        self._area_speed_u_s = 0.0
        self._area_last_u = None
        self._area_last_u_at = 0.0
        self._smart_left = 0.0
        self._smart_right = 0.0
        self._smart_at = 0.0
        self._approach_side = 0
        self._approach_since = 0.0

    # ---- 状态 ----
    def _can_walk(self, side):
        """身体移动只看扣掉人物身位后的左右安全边界。"""
        return self._mm_wall != side

    def _reset_togo(self, cfg, now=None, active=True):
        """开挂机、修改 ToGo 参数或手动重置后重排固定周期。"""
        self._togo_phase = ""
        self._togo_stay_until = 0.0
        self._togo_last_u = None
        self._togo_last_u_at = 0.0
        if active and cfg.get("togo_enabled"):
            interval = max(1.0, float(cfg.get("togo_interval") or 60))
            anchor = time.time() if now is None else float(now)
            self._togo_anchor_at = anchor
            self._togo_next_at = anchor + interval
        else:
            self._togo_anchor_at = 0.0
            self._togo_next_at = 0.0

    def reset_togo_time(self, now=None):
        """用户刚吃到 Buff 时调用：把当前时刻作为新的循环起点。"""
        with self._lock:
            cfg = dict(self.cfg)
        self._reset_togo(cfg, now)
        if self._togo_phase:
            self._set_dir(0)
        return cfg

    def _togo_step(self, cfg, st, now):
        """按固定 Buff 周期倒推提前出发，回到黄线点位并停留。

        返回 True 表示本轮接管移动。周期锚点固定，提前量只影响本轮
        出发时间，不会把误差带入后续周期。
        """
        interval = max(1.0, float(cfg.get("togo_interval") or 60))
        stay = max(0.0, float(cfg.get("togo_stay") or 0))
        if not self._togo_next_at:
            self._reset_togo(cfg, now)
        cycles = max(1, int((now - self._togo_anchor_at) // interval) + 1)
        cycle_at = self._togo_anchor_at + cycles * interval
        self._togo_next_at = cycle_at
        if self._togo_phase == "stay":
            self._set_dir(0)
            if now >= self._togo_stay_until:
                self._togo_phase = ""
                return False
            self._set_status(
                act=f"回点：停留 {max(0, int(self._togo_stay_until - now))} 秒吃 Buff",
                target="", err="", togo_phase="stay",
                togo_remaining_s=round(self._togo_stay_until - now, 1))
            return True

        dot = st.get("dot")
        target = float(cfg.get("togo_x", 0.5))
        u = float(dot[0]) if dot and len(dot) >= 2 else None
        speed = self._togo_speed_u_s or self.TOGO_DEFAULT_SPEED_U_S
        if self._togo_phase == "return" and u is not None \
                and self._togo_last_u is not None \
                and now > self._togo_last_u_at:
            moved = abs(u - self._togo_last_u)
            dt = now - self._togo_last_u_at
            if moved >= 0.002 and dt >= 0.03:
                sample = min(self.TOGO_MAX_SPEED_U_S,
                             max(self.TOGO_MIN_SPEED_U_S, moved / dt))
                self._togo_speed_u_s = (sample if not self._togo_speed_u_s
                                        else 0.7 * self._togo_speed_u_s + 0.3 * sample)
        if u is not None:
            self._togo_last_u = u
            self._togo_last_u_at = now
        travel = ((abs(target - u) if u is not None else 0.25) / speed
                  + self.TOGO_MARGIN_S)
        # 停留窗口盖住 Buff 时刻：提前半个停留时长 + 预计走路时间出发。
        depart_at = cycle_at - stay / 2.0 - travel
        if self._togo_phase == "" and now >= depart_at:
            self._togo_phase = "return"
            self._jcast = None
        if self._togo_phase == "":
            return False

        if u is None:
            self._set_dir(0)
            self._set_status(act="回点：等待小地图黄点", target="", err="",
                             togo_phase="return",
                             togo_remaining_s=round(cycle_at - now, 1))
            return True
        diff = target - u
        if abs(diff) <= self.TOGO_TOL_U:
            self._set_dir(0)
            self._togo_phase = "stay" if stay > 0 else ""
            self._togo_stay_until = now + stay
            if not self._togo_phase:
                return False
            self._set_status(
                act=f"回点：停留 {max(0, int(stay))} 秒吃 Buff",
                target="", err="", togo_phase="stay",
                togo_remaining_s=round(stay, 1))
            return True
        side = 1 if diff > 0 else -1
        self._set_dir(side)
        self._face = side
        self._patrol_last_u = u
        self._patrol_stall_since = now
        self._set_status(
            act=f"回点：前往黄线位置（{int(round(target * 100))}%）",
            target="", err="", togo_phase="return",
            togo_remaining_s=round(self._togo_next_at - now, 1))
        self._move_jump_step(cfg, now)
        return True

    def _can_turn(self, side, zone=None, dot=None):
        """转身只看扣掉人物身位后的安全边线，到达边线后禁止继续朝外。

        黄点丢了或范围未知时没有安全边界，沿用 _can_walk 的保守判断。
        """
        if not side:
            return False
        if zone is None:
            zone = self.cfg.get("mm_zone") if self.cfg.get("bot_mode") == "area" else []
        if dot is None:
            dot = self._diag.get("dot")
        if not zone or len(zone) < 4 or not dot or len(dot) < 2:
            return self._can_walk(side)
        u = float(dot[0])
        if side > 0 and u >= float(zone[2]):
            return False
        if side < 0 and u <= float(zone[0]):
            return False
        return True

    def _tap_dir(self, side, ms=None, limit=True):
        """点一下方向键；活动边界禁止的方向默认不发送。"""
        if not side or (limit and not self._can_walk(side)):
            self._set_dir(0)
            return False
        # 先松掉持续按住的方向：_tap 自己会按下再抬起，如果它跟 _held
        # 是同一个方向，bot 的 _down 会被清掉但 _held 还以为键按着，
        # 后续 _set_dir(0) 就不会再补发抬起帧。
        if self._held:
            self._set_dir(0)
        return self._tap("right" if side > 0 else "left", ms)

    def _air_turn(self, side, cfg=None, now=None):
        """定点模式转向：先跳，起跳 100ms 后在空中点方向，只改朝向不挪位置。

        这个游戏在空中按方向不会横向移动，所以定点模式不能像范围模式那样
        在地面点方向转身；那一下会把人物带出很小的定点范围。
        """
        cfg = cfg or self.cfg
        now = time.time() if now is None else float(now)
        jump_key = cfg.get("jump_key") or "AltLeft"
        if self._held:
            self._set_dir(0)   # 空中点方向前先松掉持续按住的左右键
        self._tap(jump_key)
        time.sleep(tuning.AIR_TURN_DELAY_MS / 1000.0)
        ok = self._tap("right" if side > 0 else "left")
        self._t_jump = now
        self._count("jmp")
        return ok

    def _area_return_for(self, zone, dot, now, margin=0.0):
        """触边回程方向缓存：黄点短暂丢失时继续朝圈内走，回到内侧才恢复巡逻。

        margin 是回程迟滞带：必须回到安全线内侧这么多才清除回程状态，
        避免在边线附近刚松手就又朝外走，反复越界。
        """
        if not zone or len(zone) < 4:
            self._area_return_dir = None
            self._area_return_at = 0.0
            self._area_return_zone = None
            return None
        key = tuple(round(float(v), 4) for v in zone[:4])
        if dot is not None:
            return_dir = geometry._mm_return_dir(zone, dot)
            if return_dir is not None:
                self._area_return_dir = return_dir
                self._area_return_at = now
                self._area_return_zone = key
                return return_dir
            if (margin > 0 and self._area_return_dir is not None
                    and self._area_return_zone == key):
                inner = geometry._mm_center_zone(zone, margin)
                u = float(dot[0])
                if inner and len(inner) >= 4 and inner[0] < u < inner[2]:
                    self._area_return_dir = None
                    self._area_return_at = 0.0
                    self._area_return_zone = None
                    return None
                return self._area_return_dir
            self._area_return_dir = None
            self._area_return_at = 0.0
            self._area_return_zone = None
            return None
        if (self._area_return_dir is not None
                and self._area_return_zone == key
                and 0.0 <= now - self._area_return_at <= self.MM_RETURN_BLIND_SEC):
            return self._area_return_dir
        self._area_return_dir = None
        self._area_return_at = 0.0
        self._area_return_zone = None
        return None

    def _defer_patrol_stall(self, dot, now):
        """范围内有可攻击目标时暂停巡逻卡住计时，攻击优先但不改巡逻方向。"""
        if dot and len(dot) >= 2:
            self._patrol_last_u = float(dot[0])
        self._patrol_stall_since = now

    def _area_smart_turn(self, cfg, char, monsters, band, k, dot, zone, now):
        """按可达怪密度选边、贴边无怪提前折返、技能带外短距离贴近。

        返回 (turn_hint, turn_reason, approach_side)。只产出方向建议，
        真正的移动仍由 _area_walk / _set_dir 过 _can_walk 边界检查。
        """
        if (cfg.get("area_style") == "classic"
                or not cfg.get("area_smart_turn", True)
                or not zone or not band or not char):
            self._smart_left = self._smart_right = 0.0
            self._smart_at = 0.0
            self._approach_side = 0
            return 0, "", 0
        dy_tol = float(cfg["dy_tol"]) * k
        approach_px = float(cfg.get("area_approach_px", 80)) * k
        ls, rs, lt, rt = geometry._area_side_scores(
            char, monsters, band, dy_tol, approach_px)
        dt = max(0.0, now - self._smart_at) if self._smart_at else 1.0
        alpha = min(1.0, max(0.12, 1.0 - math.exp(-dt / self.SMART_SMOOTH_SEC)))
        self._smart_left = self._smart_left * (1 - alpha) + ls * alpha
        self._smart_right = self._smart_right * (1 - alpha) + rs * alpha
        self._smart_at = now
        turn_hint, turn_reason = 0, ""
        cur_d = self._patrol_dir or 1
        cur = self._smart_left if cur_d < 0 else self._smart_right
        opp = self._smart_right if cur_d < 0 else self._smart_left
        hyst = max(1.0, float(cfg.get("area_turn_hysteresis", 1.5)))
        if opp >= 0.25 and opp >= cur * hyst and self._can_walk(-cur_d):
            turn_hint, turn_reason = -cur_d, "范围：按怪物分布转向"
        else:
            edge = float(cfg.get("area_edge_margin_u", 0.10))
            # 安全区间本身就窄于 3 倍提前余量时不做提前折返，避免贴身位边界反复翻向
            if dot and edge > 0 and float(zone[2]) - float(zone[0]) > edge * 3:
                u = float(dot[0])
                near = ((cur_d > 0 and u >= float(zone[2]) - edge)
                        or (cur_d < 0 and u <= float(zone[0]) + edge))
                ahead = self._smart_right if cur_d > 0 else self._smart_left
                if near and ahead < 0.15 and self._can_walk(-cur_d):
                    turn_hint, turn_reason = -cur_d, "范围：前方无怪，提前折返"
        approach_side = 0
        if not turn_hint and dot is not None:
            target = rt if self._patrol_dir > 0 else lt
            if target is None:
                target = lt if rt is None else rt
            if target is not None:
                side = 1 if geometry._cx(target["box"]) >= geometry._cx(char) else -1
                if self._can_walk(side) and self._can_turn(side, zone, dot):
                    approach_side = side
        return turn_hint, turn_reason, approach_side

    def _area_walk(self, zone, dot, now, return_dir=None, cfg=None,
                   turn_hint=0, turn_reason=""):
        """按黄点 X 在安全范围内左右往返，触边时先朝圈内走。

        地形卡住时黄点会长时间不动，原来只有撞到小地图边界才掉头，于是
        人物会一直顶着同一个方向，看着像清完怪就停住。这里沿用旧巡逻的
        无推进兜底：持续没往目标方向走就掉头，往反方向走了也立刻掉头。
        turn_hint 来自 _area_smart_turn，用来按怪物分布提前换向或贴边折返；
        所有移动仍然先过 _can_walk，绝不越过小地图边界。
        """
        if not zone or len(zone) < 4:
            return
        need_repress = False
        smart_act = turn_reason if (turn_hint and turn_hint != self._patrol_dir
                                    and self._can_walk(turn_hint)) else ""
        if smart_act:
            self._patrol_dir = turn_hint
            self._patrol_last_u = None
            self._patrol_stall_since = now
        if dot:
            if len(dot) < 2:
                return
            u = float(dot[0])
            if return_dir is None:
                return_dir = geometry._mm_return_dir(zone, dot)
        elif return_dir is None:
            # 黄点丢失时只能沿最后确认的墙往回走；墙也失效就停住等定位。
            # 继续按上次方向盲走会在边界附近把人物带出范围。
            u = None
            wall = self._mm_wall_last
            classic = (cfg or {}).get("area_style") == "classic"
            stale_limit = (self.MM_WALL_BLIND_SEC if classic else max(
                self.MM_RETURN_BLIND_SEC,
                float((cfg or {}).get("area_stale_wall_sec", self.MM_WALL_BLIND_SEC)),
            ))
            if wall is not None and now - self._mm_wall_last_at <= stale_limit:
                self._mm_wall = wall
                self._patrol_dir = -wall
                self._patrol_last_u = None
                self._patrol_stall_since = now
                self._set_dir(self._patrol_dir)
                self._face = self._patrol_dir
                self._set_status(act="范围：黄点丢失，沿最后边界退回", err="")
            else:
                self._set_dir(0)
                self._set_status(act="范围：黄点丢失，保持边界等待定位"
                                 if wall is not None else "范围：黄点丢失，等待定位",
                                 err="")
            self._set_diag(held=self._held, patrol_dir=self._patrol_dir)
            return
        else:
            u = None
        if return_dir is not None:
            self._patrol_dir = return_dir
            self._patrol_last_u = u
            self._patrol_stall_since = now
            held_key = "right" if self._patrol_dir > 0 else "left"
            need_repress = (self._held == self._patrol_dir
                            and held_key not in self._down)
            act = "范围：到达边界，正在返回范围内"
        else:
            if not self._can_walk(self._patrol_dir):
                self._patrol_dir = -self._patrol_dir
                self._patrol_last_u = u
                self._patrol_stall_since = now
            act = "范围：左右往返"
            if smart_act:
                act = smart_act
            if u is not None:
                if self._patrol_last_u is None:
                    self._patrol_last_u = u
                    self._patrol_stall_since = now
                else:
                    delta = u - self._patrol_last_u
                    moved = delta * self._patrol_dir
                    if moved >= tuning.PATROL_U_PROGRESS:
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                    elif moved <= -tuning.PATROL_U_PROGRESS:
                        self._patrol_dir = -self._patrol_dir
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                        act = "范围：走反了，掉头搜索"
                    elif now - self._patrol_stall_since >= tuning.PATROL_STALL_SEC:
                        self._patrol_dir = -self._patrol_dir
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                        act = "范围：地形卡住，掉头搜索"
                        need_repress = True
                    if not self._can_walk(self._patrol_dir):
                        self._patrol_dir = -self._patrol_dir
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                        act = "范围：到达边界，等待黄点更新"
        if self._patrol_last_u is None:
            self._patrol_stall_since = now
        # 超时掉头被边界挡回去、最终方向跟内部按住方向一样时，必须重新
        # 抬起+按下，补发游戏可能没收到的一次 key-down。
        force = need_repress and self._patrol_dir == self._held
        if force:
            act = "范围：按键无推进，重新按方向"
        if self._can_walk(self._patrol_dir):
            self._set_dir(self._patrol_dir, force=force)
            self._face = self._patrol_dir
            self._set_status(act=act, err="")
        else:
            self._set_dir(0)
            self._set_status(act="范围：到达边界，等待黄点更新", err="")
        self._set_diag(held=self._held, patrol_dir=self._patrol_dir)
        if cfg is not None:
            self._move_jump_step(cfg, now)

    def _reset_face(self):
        """朝向记忆作废（死亡/失焦回来/丢定位）：锚点一起清，从当前位移重新攒。"""
        self._face = 0
        self._face_anchor = None

    def _watch_face(self, char):
        """朝向从观察到的位移来：人物在画面上往哪边挪，就朝哪边。

        _face 原来只记「自己按过什么键」——你手动走两步、被击退、复活，
        记忆就失准了，身前技能的框和判定全跟着错。这里直接看身体中心
        相对锚点的累计位移：往一边挪过 MOVE_FACE_PX 就算朝那边并把锚点
        挪过来。匹配抖动（±几像素）永远凑不够阈值，不会误翻；bot 自己
        走路/巡逻产生的位移和按键记忆是同向的，互相印证不打架。
        """
        cx = geometry._cx(char)
        if self._face_anchor is None:
            self._face_anchor = cx
            return
        d = cx - self._face_anchor
        if d >= tuning.MOVE_FACE_PX:
            self._face, self._face_anchor = 1, cx
        elif d <= -tuning.MOVE_FACE_PX:
            self._face, self._face_anchor = -1, cx

    def _set_status(self, **kw):
        with self._lock:
            self._status.update(kw)
            # 朝向跟着状态一起出：server 画攻击区域要按真实朝向画单侧，
            # 不然「正前方」模式画出来的框和实际判定对不上。
            self._status["face"] = self._face

    def _count(self, key):
        with self._lock:
            self._status[key] += 1

    def _after_startup(self, cfg):
        # 定点范围很小，启动时按方向+跳会直接跳出目标位置；只有范围模式才下绳。
        if cfg.get("bot_mode") in ("area", "patrol"):
            self._jump_off_rope()  # 绳子上必须按住左/右再跳一下才能下来

    def _poll_startup(self, cfg):
        """推进挂机启动前的运行时步骤，成功后仍必须再过一轮才进入决策。"""
        if not self._startup_pending:
            return "done"
        if self._startup_hook is None:
            self._startup_pending = False
            self._after_startup(cfg)
            return "done"
        result = self._startup_hook.step(
            self._tap, cfg.get("ability_key") or config.DEFAULTS["ability_key"])
        state = str((result or {}).get("state") or "running")
        if state == "done":
            metrics = dict((result or {}).get("metrics") or {})
            self._startup_pending = False
            self._ability = metrics
            self._set_status(
                act=(f"能力读取完成：移动速度 {metrics.get('move_speed')}% / "
                     f"跳跃力 {metrics.get('jump_power')}%"),
                err="", ability=metrics)
            self._after_startup(cfg)
            return "done"
        if state == "error":
            message = str((result or {}).get("message") or "能力面板读取失败")
            self._startup_pending = False
            self.release_all()
            # 启动动作未完成时不能继续自动补给，也不能让角色进入打怪决策。
            self.update_cfg({"on": False, "auto_supplies": False,
                             "auto_hp": False, "auto_mp": False},
                            save=False, source="ability-panel")
            self._set_status(act="能力面板读取失败", err=message, ability=None)
            return "error"
        self._set_status(
            act=str((result or {}).get("message") or "读取能力面板"), err="")
        return "running"

    # ---- 主循环 ----
    def _loop(self):
        while not self._stop_event.is_set():
            with self._activity_lock:
                with self._lock:
                    cfg = dict(self.cfg)
                    paused = bool(self._input_pause_owner)
                if paused:
                    self.release_all()
                    self._set_status(act="聊天中", target="", err="")
                else:
                    self._loop_tick(cfg)
            self._stop_event.wait(self.TICK)

    def _loop_tick(self, cfg):
        """执行一次自动决策；调用方持有 activity 锁，聊天可整帧暂停。"""
        # 用户中途关挂机时，先把已经由我们打开的能力面板关掉。
        if (self._startup_pending and not cfg.get("on")
                and self._startup_hook is not None):
            result = self._startup_hook.abort_step(
                self._tap,
                cfg.get("ability_key") or config.DEFAULTS["ability_key"])
            message = str((result or {}).get("message") or "已停止")
            if str((result or {}).get("state") or "") == "idle":
                self._startup_pending = False
            self.release_all()
            self._set_status(act=message, err="")
            return
        active = bool(cfg.get("on")) or bool(cfg.get("auto_supplies"))
        if not active:
            self.release_all()
            # 全停时也继续观测朝向：画面上的身前技能框得跟着你手动转向翻
            st = self.get_state() or {}
            if st.get("char"):
                self._watch_face(st["char"])
            self._set_status(act="已停止")
            return
        if cfg.get("on") and self._startup_pending:
            self._poll_startup(cfg)
            return
        try:
            self._step(cfg)
        except Exception as e:  # noqa: BLE001
            # 单帧出错不能让整个线程死掉：松键、记下来、下一轮继续
            self.release_all()
            self._set_status(act="出错", err=f"{type(e).__name__}: {e}")

    POT_COOLDOWN_MS = 1000   # 每格药水按下后，这一格 1 秒内不再按

    def _pot_chain(self, cfg):
        """喝药尝试顺序：界面药水链就是完整顺序；老配置没链才退回 pot_key。"""
        seen, order = set(), []
        for k in cfg.get("pot_chain", []) or []:
            if k and k not in seen:
                seen.add(k)
                order.append(k)
        return order or [cfg["pot_key"]]

    def _pot_entries(self, cfg):
        """界面红药的原始格位、键和血量阈值，按界面从左到右。"""
        def to_thr(raw):
            try:
                n = float(raw)
            except (TypeError, ValueError):
                return 0.0
            if n != n:                      # NaN
                return 0.0
            return round(min(95.0, max(0.0, n)), 1)

        thresholds = cfg.get("pot_thresholds") or []
        entries = []
        for i, key in enumerate(cfg.get("pot_chain", []) or []):
            if not key:                     # 空格跳过；每格独立，同键也可占多格
                continue
            raw = thresholds[i] if i < len(thresholds) else cfg["hp_pct"]
            entries.append((i, key, to_thr(raw)))
        if not entries:
            raw = thresholds[0] if thresholds else cfg["hp_pct"]
            entries.append((0, cfg["pot_key"], to_thr(raw)))
        return entries

    def _mp_entries(self, cfg):
        """界面蓝药的原始格位、键和蓝量阈值，按界面从左到右。"""
        def to_thr(raw):
            try:
                n = float(raw)
            except (TypeError, ValueError):
                return 0.0
            if n != n:
                return 0.0
            return round(min(95.0, max(0.0, n)), 1)

        thresholds = cfg.get("mp_thresholds") or []
        entries = []
        for i, key in enumerate(cfg.get("mp_chain", []) or []):
            if not key:
                continue
            raw = thresholds[i] if i < len(thresholds) else cfg["mp_pct"]
            entries.append((i, key, to_thr(raw)))
        if not entries:
            raw = thresholds[0] if thresholds else cfg["mp_pct"]
            entries.append((0, cfg["mp_key"], to_thr(raw)))
        return entries

    def _skill_mp_value(self, mp, now):
        """返回技能判断可用的 MP，并在短暂识别失败时沿用最近有效值。"""
        if mp is not None:
            try:
                value = float(mp)
            except (TypeError, ValueError):
                value = None
            if value is not None and value == value:
                self._last_mp = value
                self._last_mp_at = now
                return value
        if (self._last_mp is not None
                and now - self._last_mp_at <= self.MP_READ_HOLD_SEC):
            return self._last_mp
        return None

    def _skill_mp_ok(self, sk, mp):
        """这个技能自己的最低蓝量门限。0 = 不限制，老配置就是这个行为。

        蓝量读不到且没有可沿用的最近值时，设置了门限的技能暂时不可释放。
        技能范围仍会参与走位判断，防止把视野中的怪误判成不存在后直接穿过去。
        """
        try:
            need = float(sk.get("mp_min_pct") or 0)
        except (TypeError, ValueError):
            return True
        if need != need or need <= 0:
            return True
        if mp is None:
            return False
        try:
            return float(mp) >= need
        except (TypeError, ValueError):
            return False

    def _buff_step(self, cfg, hp, mp, now):
        """按每个 Buff 自己的间隔和 HP/MP 下限释放，完全不看怪物坐标。

        只在挂机运行时按间隔释放；间隔到点且条件满足就开始连发，
        每隔 100ms 按一次，共 5 次，避免一次按键被其他动作卡住。
        HP/MP 下限为 0 表示不限制。
        条件设了但血量/魔法读不到时保守跳过，免得误放。诊断里保留每个
        Buff 的放行原因，方便从调试包判断是条件没到还是冷却没到。
        """
        with self._lock:
            enabled = bool(self.cfg.get("on", False))
        if not enabled:
            self._buff_bursts.clear()
            self._set_diag(buffs=[])
            return
        configured = set()
        for index, buff in enumerate(cfg.get("buffs") or []):
            if isinstance(buff, dict) and buff.get("key") in keymap.CODE_VK:
                configured.add((index, buff.get("key")))
        for stamp_key in tuple(self._buff_bursts):
            if stamp_key not in configured:
                self._buff_bursts.pop(stamp_key, None)
        rows = []
        fired = []
        for index, buff in enumerate(cfg.get("buffs") or []):
            if not isinstance(buff, dict):
                continue
            key = buff.get("key")
            if key not in keymap.CODE_VK:
                continue

            def pct(name):
                try:
                    value = float(buff.get(name) or 0)
                except (TypeError, ValueError):
                    return 0.0
                return 0.0 if value != value else min(100.0, max(0.0, value))

            hp_min = pct("hp_min_pct")
            mp_min = pct("mp_min_pct")
            try:
                interval = float(buff.get("interval_ms") or 0) / 1000.0
            except (TypeError, ValueError):
                interval = 60.0
            if interval != interval or interval <= 0:
                interval = 60.0
            interval = min(3600.0, max(1.0, interval))

            row = {"index": index, "key": key, "interval_s": round(interval, 1),
                   "hp_min_pct": hp_min, "mp_min_pct": mp_min,
                   "fired": False, "reason": ""}
            rows.append(row)

            # 一旦进入连发，HP/MP 条件只负责决定是否开始。中途被其他动作
            # 干扰时仍完成剩余次数；停止挂机才会立即取消。
            stamp_key = (index, key)
            burst = self._buff_bursts.get(stamp_key)
            if burst is not None:
                next_at = float(burst.get("next_at") or 0.0)
                if now + 1e-6 < next_at:
                    row["reason"] = f"连续释放等待({next_at - now:.1f}s)"
                    continue
                with self._lock:
                    if not bool(self.cfg.get("on", False)):
                        self._buff_bursts.clear()
                        row["reason"] = "挂机已停止"
                        break
                attempts = int(burst.get("attempts") or 1) + 1
                ok = self._tap(key)
                if ok:
                    self._buff_counts[stamp_key] = (
                        self._buff_counts.get(stamp_key, 0) + 1)
                    self._count("buff")
                    fired.append(key)
                    row["fired"] = True
                else:
                    err = getattr(self.sender, "err", "")
                    if err:
                        self._set_status(err=f"Buff 按键失败: {err}")
                row["reason"] = (
                    f"连续释放 {attempts}/{self.BUFF_REPEAT_COUNT}")
                if attempts >= self.BUFF_REPEAT_COUNT:
                    self._buff_bursts.pop(stamp_key, None)
                else:
                    burst["attempts"] = attempts
                    burst["next_at"] = now + self.BUFF_REPEAT_INTERVAL_SEC
                continue

            if hp_min > 0:
                try:
                    hp_value = None if hp is None else float(hp)
                except (TypeError, ValueError):
                    hp_value = None
                if hp_value is None or hp_value < hp_min:
                    row["reason"] = "血量不足或未识别"
                    continue
            if mp_min > 0:
                try:
                    mp_value = None if mp is None else float(mp)
                except (TypeError, ValueError):
                    mp_value = None
                if mp_value is None or mp_value < mp_min:
                    row["reason"] = "魔法不足或未识别"
                    continue

            last = self._t_buffs.get(stamp_key)
            if last is not None:
                left = interval - (now - last)
                if left > 0:
                    row["reason"] = f"冷却中({left:.1f}s)"
                    continue
            elif now < self._buff_retry_at.get(stamp_key, 0.0):
                left = self._buff_retry_at[stamp_key] - now
                row["reason"] = f"发送失败重试({left:.1f}s)"
                continue

            # 等待期间用户可能已经关闭挂机；停止后不再补发任何 Buff。
            with self._lock:
                if not bool(self.cfg.get("on", False)):
                    row["reason"] = "挂机已停止"
                    break

            # 只有按键出口真的接受了这次按下/抬起，才算这次 Buff 释放成功。
            # 否则不能推进 last，不然 CH9329/软件注入失败时会静默漏掉整整一轮。
            if not self._tap(key):
                self._buff_retry_at[stamp_key] = now + self.BUFF_SEND_RETRY_SEC
                row["reason"] = "按键发送失败"
                err = getattr(self.sender, "err", "")
                if err:
                    self._set_status(err=f"Buff 按键失败: {err}")
                continue

            self._buff_retry_at.pop(stamp_key, None)
            self._t_buffs[stamp_key] = now
            self._buff_counts[stamp_key] = self._buff_counts.get(stamp_key, 0) + 1
            self._count("buff")
            fired.append(key)
            row["fired"] = True
            row["reason"] = f"连续释放 1/{self.BUFF_REPEAT_COUNT}"
            if self.BUFF_REPEAT_COUNT > 1:
                self._buff_bursts[stamp_key] = {
                    "key": key,
                    "attempts": 1,
                    "next_at": now + self.BUFF_REPEAT_INTERVAL_SEC,
                }

        self._set_diag(buffs=rows)
        if fired:
            labels = ", ".join(keymap._key_label(key) for key in fired)
            self._set_status(act=f"释放 Buff {labels}", err="")

    def _pot_step(self, cfg, hp, now):
        """红药按界面格位从左到右逐格判断。

        每格有自己的血量阈值，0 = 关闭；血量 <= 阈值就按这一格并停手。
        正常把最低血量才吃的药放第一格：满血时第一格被跳过，再看第二格，
        以此类推。每次先确定当前第一个命中的格位，再只检查这一格自己的
        1 秒冷却。该格冷却时停在原地等待，不会顺带把后面的药连续喝掉；
        血量继续下降并命中更靠前的紧急格位时，仍可立即升级。
        """
        selected = None
        for i, key, thr in self._pot_entries(cfg):
            if thr > 0 and hp <= thr:
                selected = (i, key, thr)
                break
        if selected is None:
            self._pot_slot = -1
            return

        slot, key, thr = selected
        self._pot_slot = slot
        self._pot_key = key
        if (now - self._t_pots[slot]) * 1000.0 < self.POT_COOLDOWN_MS:
            return

        self._tap(key)
        self._t_pots[slot] = now
        with self._lock:
            self._pot_counts[slot] += 1
        self._count("pot")
        self._set_status(act=f"喝药 {keymap._key_label(key)}（血量≤{thr:g}%）", err="")

    def _mpot_step(self, cfg, mp, now):
        """蓝药和红药同一套规则：按界面格位从左到右逐格判断。

        每格有自己的蓝量阈值，0 = 关闭；蓝量 <= 阈值就按这一格并停手。
        正常把最低蓝量才吃的药放第一格；每次只检查当前命中格的 1 秒冷却，
        冷却期间不连带把后面的药连续喝掉。
        """
        selected = None
        for i, key, thr in self._mp_entries(cfg):
            if thr > 0 and mp <= thr:
                selected = (i, key, thr)
                break
        if selected is None:
            self._mp_slot = -1
            return

        slot, key, thr = selected
        self._mp_slot = slot
        self._mp_key = key
        if (now - self._t_mpots[slot]) * 1000.0 < self.POT_COOLDOWN_MS:
            return

        self._tap(key)
        self._t_mpots[slot] = now
        with self._lock:
            self._mpot_counts[slot] += 1
        self._count("mpot")
        self._set_status(act=f"喝蓝 {keymap._key_label(key)}（蓝量≤{thr:g}%）", err="")

    def _step(self, cfg, now=None):
        """跑一轮决策。now 只有测试会传（假时钟），线上留空取真实时间。"""
        st = self.get_state() or {}
        with self._lock:
            export_capture = self._export_capture
        hp = st.get("hp")
        mp = st.get("mp")
        now = time.time() if now is None else float(now)
        self._set_diag(
            t=now,
            on=bool(cfg.get("on")),
            mode=cfg.get("bot_mode"),
            fg=bool(st.get("fg")),
            export_capture=export_capture,
            hp=hp, mp=mp, buffs=[],
            char=list(st.get("char")) if st.get("char") else None,
            size=list(st.get("size")) if st.get("size") else None,
            face=self._face,
            raw_monster_count=len(st.get("monsters") or []),
            raw_monsters=self._diag_mobs(st.get("monsters")),
            dot=list(st.get("dot")) if st.get("dot") else None,
            view=list(st.get("view")) if st.get("view") else None,
            hud=list(st.get("hud")) if st.get("hud") else None,
            area_zone=list(cfg.get("mm_zone") or []) if cfg.get("bot_mode") == "area" else [],
        )
        self._set_status(hp=hp, mp=mp)
        if hp is not None and hp <= 0:
            # 死了：复活点出生时朝向右，之前的朝向记忆不可信
            self._reset_face()

        # 失焦：绝对不能发按键（会打进别的窗口），同时把按住的键松开。
        # 调试包采样时硬件出口不靠本机焦点，允许继续跑完这 10 秒复现问题。
        if not st.get("fg") and not export_capture:
            self.release_all()
            self._buff_bursts.clear()
            self._was_fg = False
            self._set_status(act="游戏不在前台", target="", err="")
            return
        if not self._was_fg:
            # 重新拿回焦点：这期间你可能手动走过、转过，朝向记忆作废，下一轮先转身
            self._was_fg = True
            self._reset_face()
            if cfg.get("togo_enabled"):
                self._reset_togo(cfg, now)

        bot_mode = cfg.get("bot_mode", "fixed")
        if bot_mode not in ("fixed", "area", "patrol"):
            bot_mode = "fixed"

        # 自动补给是独立功能；HP / MP 分别开关，旧配置只写 auto_supplies 时两项都跟随它。
        legacy_supplies = bool(cfg.get("auto_supplies", cfg.get("on", False)))
        explicit_auto = bool(cfg.get("auto_hp", False) or cfg.get("auto_mp", False))
        auto_hp = bool(cfg.get("auto_hp", False)) or (legacy_supplies and not explicit_auto)
        auto_mp = bool(cfg.get("auto_mp", False)) or (legacy_supplies and not explicit_auto)
        auto_supplies = auto_hp or auto_mp
        if auto_hp:
            # 1) 喝药：按格位顺序找第一个到阈值且本格不在冷却中的药
            if hp is not None:
                self._pot_step(cfg, hp, now)

        if auto_mp:
            # 1.5) 喝蓝：按格位顺序找第一个到阈值且本格不在冷却中的药
            if mp is not None:
                self._mpot_step(cfg, mp, now)

        # 拾取只在挂机运行中触发，和自动补 HP / MP 两套开关互不绑定。
        if (cfg.get("on", False) and cfg["pick"] and self._pick_needed(cfg, st)
                and (now - self._t_pick) * 1000.0 >= config.PICK_INTERVAL_MS):
            self._tap(cfg["pick_key"], 25)
            self._t_pick = now
            self._count("pick")

        if not cfg.get("on", False):
            # 只开自动补给时绝不攻击/走位；方向键保持松开，朝向继续跟着手动走位翻。
            self._set_dir(0)
            self._jcast = None
            if st.get("char"):
                self._watch_face(st["char"])
            self._set_status(act="自动补给中" if auto_supplies else "已停止")
            return

        # 小地图限位要在跳放等待段之前算：连招等待期间也必须用当前黄点
        # 松掉朝外方向键，不能等续招结束才发现人已经走出范围。
        dot = st.get("dot")
        view = st.get("view")
        hud = st.get("hud")
        frame_size = st.get("size")
        area_zone = cfg.get("mm_zone") if bot_mode == "area" else []
        area_classic = bot_mode == "area" and cfg.get("area_style") == "classic"
        body_margin = (geometry._mm_body_margin_u(
            st.get("char"), cfg, view, frame_size, hud)
            if bot_mode == "area" and area_zone else 0.0)
        # 制动余量：状态滞后、20ms 决策节拍和松键到游戏真正停住之间，
        # 人物还会往前走一小段，只在实际行进（或刚松键仍有速度）的那侧提前内缩；
        # 静止贴边转身打怪不该被制动余量误判成越界。
        brake = (0.0 if area_classic else float(cfg.get("area_brake_margin_u", 0.0))
                 if bot_mode == "area" and area_zone else 0.0)
        moving = self._area_speed_u_s > 0.0
        left_brake = brake if (self._held < 0 or (self._held == 0 and moving and self._face < 0)) else 0.0
        right_brake = brake if (self._held > 0 or (self._held == 0 and moving and self._face > 0)) else 0.0
        body_zone = (geometry._mm_center_zone(area_zone, body_margin)
                     if bot_mode == "area" and area_zone else [])
        move_zone = (geometry._mm_center_zone_asym(
            area_zone, body_margin + left_brake, body_margin + right_brake)
                     if bot_mode == "area" and area_zone else [])
        # 速度估计与预测黄点：低帧率/高延迟下按当前方向提前预判越界。
        if bot_mode == "area" and dot and len(dot) >= 2:
            u_dot = float(dot[0])
            if (self._area_last_u is not None and now > self._area_last_u_at):
                dt_u = now - self._area_last_u_at
                moved_u = abs(u_dot - self._area_last_u)
                if 0.015 <= dt_u and 0.001 <= moved_u <= 0.12:
                    sample = min(self.TOGO_MAX_SPEED_U_S,
                                 max(self.TOGO_MIN_SPEED_U_S, moved_u / dt_u))
                    self._area_speed_u_s = (sample if not self._area_speed_u_s
                                            else 0.7 * self._area_speed_u_s + 0.3 * sample)
            self._area_last_u = u_dot
            self._area_last_u_at = now
            predict_sec = 0.0 if area_classic else float(cfg.get("area_predict_sec", 0.0))
            lead = min(0.15, self._area_speed_u_s * predict_sec)
            pred_dot = ([u_dot + self._held * lead, float(dot[1])]
                        if self._held and lead > 0 else dot)
        else:
            pred_dot = dot
            if bot_mode != "area":
                self._area_speed_u_s = 0.0
                self._area_last_u = None
                self._area_last_u_at = 0.0
        # 越界回程按「真实黄点 + 身位安全线」判定；制动余量/预测只用于提前松键，
        # 不能把贴边站着转身打怪误判成已经出界。
        return_dir = (self._area_return_for(
            body_zone, dot, now,
            margin=0.0 if area_classic else float(cfg.get("area_return_margin_u", 0.0)))
                      if bot_mode == "area" else None)
        if bot_mode != "area":
            self._area_return_for([], None, now)
        # 横向越界时仍允许迈回范围，不能把已经出界直接变成永久停走。
        area_ready = bot_mode != "area" or (
            bool(area_zone) and (dot is not None or return_dir is not None))
        # 墙缓存按物理安全线（不含动态制动余量）识别，换向/加减速不该清掉已确认的边界。
        zone_key = (tuple(round(float(v), 4) for v in body_zone[:4])
                    if body_zone and len(body_zone) >= 4 else None)
        if zone_key != self._mm_wall_zone:
            self._mm_wall_last = None
            self._mm_wall_last_at = 0.0
            self._mm_wall_zone = zone_key
        stale_wall_sec = (self.MM_WALL_BLIND_SEC if area_classic else
                          float(cfg.get("area_stale_wall_sec", self.MM_WALL_BLIND_SEC)))
        wall = geometry._mm_block(move_zone, pred_dot) if bot_mode == "area" else None
        if wall is not None:
            self._mm_wall_last = wall
            self._mm_wall_last_at = now
        elif (area_classic and dot is None and self._mm_wall_last is not None
              and now - self._mm_wall_last_at <= stale_wall_sec):
            # 经典范围保持旧行为：黄点刚丢失时短暂沿用最后确认的墙，超时后开放。
            wall = self._mm_wall_last
        elif (not area_classic and dot is None and self._mm_wall_last is not None
              and cfg.get("area_fail_closed", True)):
            # 黄点丢失时不允许继续朝外：过期后保守封住最后确认的外侧，
            # 直到新的可信黄点确认人在安全区内才解锁。
            wall = self._mm_wall_last
            if now - self._mm_wall_last_at > stale_wall_sec:
                self._set_status(act="范围：黄点丢失，保持边界封锁", err="")
        else:
            self._mm_wall_last = None
            self._mm_wall_last_at = 0.0
        self._mm_wall = wall
        # 走到墙边时立刻松开之前残留的朝外方向键，避免在其它分支返回前继续按住。
        # ToGo 回点阶段按黄线目标直走，不受范围往返的触边逻辑打断。
        togo_returning = (bot_mode == "area" and cfg.get("togo_enabled")
                          and self._togo_phase == "return")
        if self._held and not self._can_walk(self._held) and not togo_returning:
            self._set_dir(0)
        self._set_diag(mm_wall=self._mm_wall, area_ready=area_ready,
                       return_dir=return_dir,
                       pred_dot=list(pred_dot) if pred_dot else None,
                       area_zone=list(area_zone) if area_zone else [],
                       move_zone=list(move_zone) if move_zone else [],
                       body_margin=body_margin, brake_margin=brake,
                       area_speed_u_s=self._area_speed_u_s,
                       held=self._held, patrol_dir=self._patrol_dir)

        # 2.5) 跳放连招的等待段：先跳时这里等技能，先放技能时这里等补跳。
        #      等待期间循环照常每 20ms 一拍跑（喝药/拾取/失焦检查都不停），
        #      到点那一轮续招、然后回到正常决策。连招期间不出别的招，直接 return。
        if self._jcast is not None:
            if bot_mode == "area" and cfg.get("togo_enabled") \
                    and self._togo_step(cfg, st, now):
                return
            if bot_mode == "area" and return_dir is not None:
                # 已经出界：取消连招，下一帧优先走回圈内。
                self._jcast = None
                self._set_dir(0)
                self._set_status(act="范围：取消连招，先回到安全区域", err="")
                return
            if bot_mode == "area" and not area_ready:
                # 黄点丢失/范围未知：巡逻继续，连招本身作废；否则人物会停着等续招。
                self._jcast = None
                if area_zone:
                    self._area_walk(move_zone, None, now, cfg=cfg)
                else:
                    self._set_dir(0)
                    self._set_status(act="范围：请先圈定活动范围", err="")
                return
            if bot_mode == "area":
                # 跳放等待段人物本来就会停，不能拿这段时间判定巡逻卡住。
                self._defer_patrol_stall(dot, now)
            action, jkey, due_at = self._jcast
            if now >= due_at:
                self._jcast = None
                if action == "skill":
                    self._tap(jkey)
                    self._t_atk = now
                    self._t_sk[jkey] = now
                    self._count("atk")
                    self._set_status(act=f"跳放 {keymap._key_label(jkey)}", err="")
                else:
                    self._tap(jkey)
                    self._t_jump = now
                    self._count("jmp")
                    self._set_status(act="跳放连招补跳", err="")
            else:
                self._set_status(act=(f"空中待出招 {keymap._key_label(jkey)}"
                                      if action == "skill" else "等待补跳"), err="")
            return

        # Buff 只在挂机运行时按各自间隔与 HP/MP 下限释放。
        # 跳放连招等待段不插入别的按键。
        if cfg.get("on", False):
            self._buff_step(cfg, hp, mp, now)

        if bot_mode == "area" and cfg.get("togo_enabled") \
                and self._togo_step(cfg, st, now):
            return

        size = st.get("size")
        char = st.get("char")
        if not char:
            # 定点不能靠移动找人；范围模式只按导航黄点的 X 判断，因为黄点
            # 还在时即使名字牌短暂丢失，也能安全地继续往返或先走回范围内。
            if bot_mode == "fixed":
                self._set_dir(0)
                self._reset_face()
                self._lost_since = None
                self._set_status(act="定点模式：人物未识别，停止移动", target="", err="")
                return
            if bot_mode == "area":
                self._reset_face()
                self._lost_since = None
                if not area_zone:
                    self._set_dir(0)
                    self._set_status(act="范围：请先圈定活动范围", target="", err="")
                elif return_dir is not None:
                    self._area_walk(move_zone, dot, now, return_dir=return_dir, cfg=cfg)
                elif dot is None:
                    self._area_walk(move_zone, None, now, cfg=cfg)
                else:
                    self._area_walk(move_zone, dot, now, cfg=cfg)
                return
            # 旧 patrol 配置仍保留兼容：识别不到人时反向搜索，直到找回人物。
            # 识别不到人时不拿画面中心当假锚点继续打。沿着最后移动方向
            # 反走并等待识别恢复，走一阵还没找回来说明方向猜反了，掉头再找。
            if not size:
                # 连画面尺寸都没有（窗口没了/最小化）：松手认栽
                self._set_dir(0)
                self._reset_face()
                self._lost_since = None
                self._set_status(act="找不到人物", target="")
                return
            if self._lost_since is None:
                self._lost_since = now
                # 走丢的方向其实是知道的：丢失前一刻手上还按着哪个方向，
                # 人就是往哪边出的界（一直往右走着走着不见了）——反方向
                # 走回来就行。站着丢的（被击退/手动跑出去）按最后认到的
                # 位置猜：人在哪半边就往中间走。从来没认到过人就沿用上一
                # 次的搜索方向。
                if self._held:
                    self._lost_dir = -self._held
                elif self._last_cx is not None:
                    mid = size[0] / 2.0
                    self._lost_dir = 1 if self._last_cx < mid else -1
            elif now - self._lost_since >= self.LOST_FLIP_SEC:
                self._lost_dir = -self._lost_dir
                self._lost_since = now
            # 朝向记忆作废（丢定位期间每帧作废一次没副作用：没有朝向也不出手）
            self._reset_face()
            if cfg["move"]:
                self._set_dir(self._lost_dir)
                self._set_status(act="丢定位，往中间走", target="", err="")
            else:
                self._set_dir(0)
                self._set_status(act="丢定位（移动关着，站着等）", target="", err="")
            return
        self._lost_since = None
        self._last_cx = geometry._cx(char)
        self._watch_face(char)    # 朝向跟实际位移走：手动走两步也能翻框
        # 范围模式一旦越界，回程必须优先于攻击和追怪。若仍先进入技能/追怪
        # 流程，人物会在显示“超出范围”时继续停着打怪或被目标带着往圈外走。
        if return_dir is not None:
            self._chase_side = 0
            self._chase_last_dist = None
            self._chase_stuck_since = None
            self._set_diag(return_dir=return_dir, filtered_monster_count=0,
                           filtered_monsters=[], chase_target=[],
                           selected_key=None, selected_hits=[])
            self._set_status(target="")
            self._area_walk(move_zone, dot, now, return_dir=return_dir, cfg=cfg)
            return
        # 3) 技能选择：逐个技能算判定框（skill_rects），数框里的怪。
        #    列表顺序 = 技能使用顺序；从第一个罩到怪且 CD 已转好的技能开始，
        #    前面的技能在 CD 里就顺延到下一个。地面框罩到 = 直接放；只在跳放框里 =
        #    跳 → 100ms → 技能键。全部技能都罩不到 → 走路 / 巡逻。
        monsters = st.get("monsters") or []
        # 血条只提供辅助状态，不否决 YOLO 已经给出的目标。否则血条误判成
        # dead 后，画面上还有怪但挂机却直接跳过，极难判断是哪一层丢了。
        # 范围只限制人物站位，不限制技能命中：范围外的怪仍进入技能候选，
        # 但不会进入追怪分支，人物不会因为圈外的怪走出去。
        area_monsters = list(monsters)
        outside_monsters = []
        if bot_mode == "area" and area_zone:
            area_monsters = geometry._area_mobs(
                monsters, area_zone, view, size, hud=hud)
            inside_ids = {id(m) for m in area_monsters}
            outside_monsters = [m for m in monsters if id(m) not in inside_ids]
        self._set_diag(filtered_monster_count=len(area_monsters),
                       filtered_monsters=self._diag_mobs(area_monsters),
                       outside_monster_count=len(outside_monsters),
                       outside_monsters=self._diag_mobs(outside_monsters),
                       return_dir=return_dir)
        k = geometry.skill_scale(cfg, size)   # 换分辨率/换 DPI 后技能范围等比换算
        skill_mp = self._skill_mp_value(mp, now)
        cands = []          # 当前真正可释放、且罩到怪的技能
        blocked_cands = []  # 范围罩到怪，但因蓝量门限暂时不能释放的技能
        band = None         # 所有已录按键技能的并集
        cast_band = None    # 当前可释放技能的并集，用来决定是否需要继续靠近
        diag_skills = []

        def _hit_is_walkable(m):
            """命中只看技能框是否罩住；朝外转身由出手分支单独拦住。"""
            if bot_mode == "area" and not area_ready:
                return False
            box = m.get("box") if isinstance(m, dict) else None
            return bool(box) and len(box) == 4

        def _blocked_outward_turn():
            """朝范围外转身会被拦住时继续巡逻，不让人物停在边界空等。"""
            self._set_dir(0)
            if bot_mode == "area" and area_zone:
                self._area_walk(move_zone, dot, now, return_dir=return_dir, cfg=cfg)
            else:
                self._set_status(act="范围：目标在边界外，停止向外转身", err="")

        def _skill_hits(sk, face):
            g, j = geometry.skill_rects(sk, char, face, k)
            gm = [m for m in monsters
                  if _hit_is_walkable(m) and geometry._intersects(g, m["box"])]
            jm = [m for m in monsters
                  if j and _hit_is_walkable(m) and geometry._intersects(j, m["box"])]
            return g, j, gm, jm

        for sk in cfg.get("skills") or []:
            if not sk.get("key") or not sk.get("enabled", True):
                continue                     # 没录按键或已禁用的技能不参与
            st_face = self._face
            g, j, gm, jm = _skill_hits(sk, st_face)
            hit_face = st_face
            # 范围/巡逻：正前方技能按技能长度算射程，回头能打到的怪也算
            # 「在攻击范围内」。先看当前朝向，没罩到再试反向；反向有怪时
            # 用反向判定框建候选，出手分支会先转身。定点仍走空中转身流程。
            if ((not gm and not jm)
                    and (sk.get("dir") or "center") == "front"
                    and bot_mode in ("area", "patrol")):
                back_face = -st_face if st_face else -1
                bg, bj, bgm, bjm = _skill_hits(sk, back_face)
                if bgm or bjm:
                    g, j, gm, jm, hit_face = bg, bj, bgm, bjm, back_face
            mp_ok = self._skill_mp_ok(sk, skill_mp)
            diag_skills.append({
                "key": sk.get("key"), "dir": sk.get("dir"),
                "ground": list(sk.get("ground") or []),
                "jrect": list(sk.get("jrect") or []),
                "mp_min_pct": sk.get("mp_min_pct"), "mp_ok": mp_ok,
                "face": hit_face,
                "rect": list(g), "jump_rect": list(j) if j else None,
                "ground_hits": self._diag_mobs(gm), "jump_hits": self._diag_mobs(jm),
            })
            if gm or jm:
                row = (sk, g, j, gm, jm)
                if mp_ok:
                    cands.append(row)
                else:
                    blocked_cands.append(row)
            for rect in ([g] if j is None else [g, j]):
                band = rect if band is None else [
                    min(band[0], rect[0]), min(band[1], rect[1]),
                    max(band[2], rect[2]), max(band[3], rect[3])]
                if mp_ok:
                    cast_band = rect if cast_band is None else [
                        min(cast_band[0], rect[0]), min(cast_band[1], rect[1]),
                        max(cast_band[2], rect[2]), max(cast_band[3], rect[3])]
        self._set_diag(skill_scale=k, skill_mp=skill_mp,
                       skills=diag_skills,
                       cand_keys=[c[0].get("key") for c in cands],
                       blocked_keys=[c[0].get("key") for c in blocked_cands],
                       band=list(band) if band else None,
                       cast_band=list(cast_band) if cast_band else None)
        if bot_mode == "area" and (cands or blocked_cands):
            # 怪已经进技能框，接下来会转身/等 CD/出手。这段算攻击停顿，
            # 暂停巡逻卡住计时，避免半路打架把巡逻方向翻掉。
            self._defer_patrol_stall(dot, now)

        if not cands and bot_mode == "fixed":
            # 定点模式仍要打左右两侧。当前朝向打不到时，检查反方向是否在
            # 技能框里；只点一下方向键转身，不离开站位。
            best_fixed = None
            for sk in cfg.get("skills") or []:
                if not sk.get("key") or not sk.get("enabled", True):
                    continue
                if not self._skill_mp_ok(sk, skill_mp):
                    continue                 # 定点转身也不考虑蓝量不够的技能
                for face in (-1, 1):
                    g, j = geometry.skill_rects(sk, char, face, k)
                    hits = [
                        m for m in monsters
                        if m.get("box") and (
                            geometry._intersects(g, m["box"])
                            or (j and geometry._intersects(j, m["box"])))
                    ]
                    for m in hits:
                        dist = abs(geometry._cx(m["box"]) - geometry._cx(char))
                        if best_fixed is None or dist < best_fixed[0]:
                            best_fixed = (dist, face, m, sk)
            if best_fixed:
                _, side, target, sk = best_fixed
                if not self._air_turn(side, cfg, now):
                    self._set_status(
                        target=f"{target.get('name', '?')} {int(best_fixed[0])}px",
                        act="定点空中转身失败", err="")
                    return
                self._face = side
                self._t_turn = now + tuning.AIR_TURN_DELAY_MS / 1000.0
                label = f"{target.get('name', '?')} {int(best_fixed[0])}px"
                if sk.get("jump"):
                    # 这一次跳跃已经用在转向上了，技能紧接着在空中打出去，
                    # 不再等下一轮跳放，也不会在地面点方向挪位。
                    gap_ms = max(tuning.ATK_GAP_MS, float(sk.get("cd_ms", 0) or 0))
                    if ((now - self._t_atk) * 1000.0 >= gap_ms
                            and (now - self._t_sk.get(sk["key"], 0.0)) * 1000.0 >= gap_ms):
                        self._tap(sk["key"])
                        self._t_atk = now
                        self._t_sk[sk["key"]] = now
                        self._count("atk")
                        label = f"定点空中转向跳放 {keymap._key_label(sk['key'])} · {label}"
                self._set_status(target=label, act="定点空中转身朝目标", err="")
                return

        if bot_mode != "area" and not cands and blocked_cands and cast_band is None:
            # 只有当前没有任何技能可释放时，技能框里的怪才需要原地等待。
            # 若另一个技能不耗蓝或蓝量足够，仍要继续接近目标，让该技能进入
            # 攻击范围；不能因为远处技能暂时不可用而冻结整个人物。
            hits = [m for c in blocked_cands for m in c[3] + c[4]]
            blocked = min(hits, key=lambda m: abs(
                geometry._cx(m["box"]) - geometry._cx(char)))
            dist = abs(geometry._cx(blocked["box"]) - geometry._cx(char))
            self._set_dir(0)
            self._set_status(
                target=f"{blocked.get('name', '?')} {int(dist)}px",
                act=("蓝量不足，等待技能可用" if skill_mp is not None
                     else "魔法识别中，等待技能可用"),
                err="")
            return

        if not cands:
            # 没有技能罩得住的怪：朝最近的目标走 / 巡逻
            self._set_status(target="")
            # 一个目标够不着不代表没人可打：把它剔除后继续找下一个。
            # 典型场景：怪就在面前但低一层——技能带横向压着它，
            # 纵向差太多，走过去也打不到；以前这里直接站住，现在换目标。
            remaining = list(area_monsters)
            tgt, why, tgt_below = None, "", False
            # 范围模式的怪已经由 _area_mobs 过滤到范围内；技能够不到的怪不追，
            # 继续按原方向巡逻。旧 patrol 模式仍保留追怪兼容。
            can_chase = bot_mode == "patrol" and area_ready
            while remaining:
                cand = geometry._band_target(char, remaining, band, cfg["dy_tol"] * k)
                if cand is None:
                    break
                tb = cand["box"]
                dx = geometry._cx(tb) - geometry._cx(char)
                side = 1 if dx >= 0 else -1
                if return_dir is not None and side != return_dir:
                    why = "越界回程：只打沿路目标"
                    remaining.remove(cand)
                    continue
                if band[0] < tb[2] and tb[0] < band[2]:
                    # 水平已经挨着技能带，只差纵向：
                    # - 怪在下方（下一层）：走过去可能掉下去够到，保留为可接近目标
                    # - 怪在上方：走过去也打不到，换下一只
                    if tb[3] <= band[1]:
                        why = "高度够不着"
                        remaining.remove(cand)
                        continue
                    below = tb[1] >= band[3]
                else:
                    below = False
                if not can_chase:
                    if bot_mode == "fixed":
                        why = "定点模式：目标不在攻击范围"
                    elif not area_zone:
                        why = "范围：请先圈定活动范围"
                    elif dot is None:
                        why = "范围：黄点丢失，停止移动"
                    else:
                        why = "目标太远"
                    break
                if self._mm_wall == side:
                    why = "怪在小地图范围外"
                    remaining.remove(cand)
                    continue
                if not geometry._reachable_x(char, tb, band):
                    why = "目标够不着"
                    remaining.remove(cand)
                    continue
                tgt = cand
                tgt_below = below
                break
            self._set_diag(no_cand_reason=why, can_chase=can_chase,
                           chase_target=self._diag_mobs([tgt]) if tgt else [],
                           chase_below=tgt_below)
            side = 0
            if tgt:
                tb = tgt["box"]
                dx = geometry._cx(tb) - geometry._cx(char)
                side = 1 if dx >= 0 else -1
                dist = float(abs(dx))
                self._set_status(target=f"{tgt.get('name', '?')} {int(dist)}px")

                # 追怪时目标距离长时间不缩短，通常是方向键状态丢了，或者被
                # 绳子/人墙/地形卡住。先重新按方向键并点一下跳，避免一直站着。
                if (side != self._chase_side
                        or self._chase_last_dist is None
                        or dist + self.CHASE_STALL_PX < self._chase_last_dist):
                    self._chase_side = side
                    self._chase_last_dist = dist
                    self._chase_stuck_since = now
                    self._set_diag(chase_stuck=False)
                elif self._chase_stuck_since is None:
                    self._chase_stuck_since = now
                    self._chase_last_dist = dist
                elif (now - self._chase_stuck_since >= self.CHASE_STALL_SEC
                      and now >= self._chase_recover_at):
                    self._set_dir(0)
                    self._tap(cfg.get("jump_key") or "AltLeft")
                    self._t_jump = now
                    self._count("jmp")
                    self._set_dir(side)
                    self._chase_stuck_since = now
                    self._chase_last_dist = dist
                    self._chase_recover_at = now + self.CHASE_RECOVER_COOLDOWN_SEC
                    self._set_diag(chase_stuck=True)
                    self._set_status(act="追怪卡住，跳跃脱困", err="")
                    return

                # 够得着就追，只受小地图边界限制。
                self._set_dir(side)
                self._face = side
                act = "走向下方目标" if tgt_below else "走向目标"
                self._set_status(act=act, err="")
                self._move_jump_step(cfg, now)
            else:
                self._chase_side = 0
                self._chase_last_dist = None
                self._chase_stuck_since = None
                self._set_diag(chase_stuck=False)
            if side:
                self._patrol_last_u = None
                self._patrol_stall_since = now
                return
            patrol_on = bot_mode == "patrol"
            area_on = bot_mode == "area" and bool(area_zone)
            smart_dir, smart_reason, approach_side = 0, "", 0
            if (area_on and not area_classic and area_ready and return_dir is None
                    and cfg.get("area_smart_turn", True)):
                smart_dir, smart_reason, approach_side = self._area_smart_turn(
                    cfg, char, area_monsters, band, k, dot, body_zone, now)
            if area_on and approach_side and not smart_dir:
                if self._approach_side != approach_side:
                    self._approach_side = approach_side
                    self._approach_since = now
                if now - self._approach_since <= self.APPROACH_MAX_SEC:
                    self._set_dir(approach_side)
                    self._face = approach_side
                    self._patrol_last_u = None
                    self._patrol_stall_since = now
                    self._set_status(act="范围：短距离贴近目标", err="")
                    self._set_diag(smart_dir=approach_side, approach=True,
                                   left_score=round(self._smart_left, 2),
                                   right_score=round(self._smart_right, 2))
                    self._move_jump_step(cfg, now)
                    return
            else:
                self._approach_side = 0
            if bot_mode == "area" and not area_zone:
                self._patrol_last_u = None
                self._patrol_stall_since = now
                self._set_dir(0)
                self._set_status(act="范围：请先圈定活动范围")
            elif bot_mode == "area" and dot is None:
                self._patrol_last_u = None
                self._area_walk(move_zone, None, now, cfg=cfg)
            elif area_on:
                self._area_walk(move_zone, dot, now, cfg=cfg,
                                turn_hint=smart_dir, turn_reason=smart_reason)
            elif patrol_on:
                u = None
                if dot is not None and len(dot) >= 2:
                    # 旧全图 patrol 兼容：看整张地图边缘，并靠长期无推进兜底掉头。
                    u = max(0.0, min(1.0, float(dot[0])))
                    if u >= 1.0 - tuning.PATROL_U_EDGE and self._patrol_dir > 0:
                        self._patrol_dir = -1
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                    elif u <= tuning.PATROL_U_EDGE and self._patrol_dir < 0:
                        self._patrol_dir = 1
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                    elif self._patrol_last_u is None:
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                    elif abs(u - self._patrol_last_u) >= tuning.PATROL_U_PROGRESS:
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                    elif now - self._patrol_stall_since >= tuning.PATROL_STALL_SEC:
                        self._patrol_dir = -self._patrol_dir
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                else:
                    self._patrol_last_u = None
                    self._patrol_stall_since = now
                if not self._can_walk(self._patrol_dir):
                    self._patrol_dir = -self._patrol_dir
                    if u is not None:
                        self._patrol_last_u = u
                        self._patrol_stall_since = now
                if self._can_walk(self._patrol_dir):
                    self._set_dir(self._patrol_dir)
                    self._face = self._patrol_dir
                    self._set_status(act="全图巡逻往返", err="")
                    self._move_jump_step(cfg, now)
                else:
                    self._set_dir(0)
                    self._set_status(act="全图巡逻边界，等待黄点更新")
            else:
                self._patrol_last_u = None
                self._patrol_stall_since = now
                self._set_dir(0)
                self._set_status(act=why or "定点守候")
            return

        # 按配置排列顺序依次尝试：cands 已按 cfg["skills"] 顺序排列，选第一个
        # 罩到怪且自身 CD 已转好的技能；前面的技能没转好就顺延到下一个，
        # 全部没转好时仍盯第一个，状态栏报「等CD」。
        def _cand_targets(c):
            # 同一只怪可能同时落在地面框和跳放框里，按对象去重
            return len({id(m) for m in c[3] + c[4]})

        def _eff_cd_ms(c):
            cd = float(c[0].get("cd_ms") or 0)
            if c[0].get("single_slow") and _cand_targets(c) == 1:
                cd = max(cd, float(c[0].get("single_slow_ms") or 0))
            return cd

        def _sk_ready(c):
            return (now - self._t_sk.get(c[0]["key"], 0.0)) * 1000.0 >= _eff_cd_ms(c)

        ready = [c for c in cands if _sk_ready(c)]
        sel = (ready or cands)[0]
        sk, g, j, gm, jm = sel
        eff_cd_ms = _eff_cd_ms(sel)
        single_slow_on = bool(sk.get("single_slow")) and _cand_targets(sel) == 1
        self._set_diag(selected_key=sk.get("key"), selected_hits=self._diag_mobs(gm or jm))

        def _cd_left_s():
            return max(0.0, eff_cd_ms
                       - (now - self._t_sk.get(sk["key"], 0.0)) * 1000.0) / 1000.0

        mb = geometry._nearest_box(gm or jm, geometry._cx(char))
        dx = geometry._cx(mb) - geometry._cx(char)
        side = 1 if dx >= 0 else -1
        turn_at_wall = bot_mode == "area" and self._mm_wall == side
        self._set_status(target=f"{keymap._key_label(sk['key'])} 技能 · {int(abs(dx))}px")

        # 单怪降频用全局上次出手时间兜底，换技能也绕不过这个间隔
        atk_gap_ms = max(tuning.ATK_GAP_MS, eff_cd_ms) if single_slow_on else tuning.ATK_GAP_MS
        atk_ready = (now - self._t_atk) * 1000.0 >= atk_gap_ms
        settling = (now - self._t_turn) * 1000.0 < tuning.TURN_SETTLE_MS
        # 上一次转身之后还没出过手 = 朝向只是「记得对」，不是「刚确认过」。
        # 被击退、复活、手动走两步都会让记忆失准；范围只盖一边的技能失准就是
        # 空放，所以单侧技能每刀前都重新点一次方向键对正（转身 50ms + 等 130ms
        # 塞得进攻击冷却里，几乎不损攻速）。
        calibrated = self._t_turn > self._t_atk
        one_sided = (sk.get("dir") or "center") == "front"  # 正前方：出手前先对正
        self._set_diag(side=side, atk_gap_ms=atk_gap_ms, atk_ready=atk_ready,
                       settling=settling, calibrated=calibrated, one_sided=one_sided)

        # 范围模式里 cands 非空就是范围内的怪已经能打到：先原地处理，
        # 包括转身和等 CD；技能够不到时上面已经回到巡逻，不会走到这里。
        # 攻击停顿由 _defer_patrol_stall 兜住，不会把巡逻方向翻掉。
        # 进范围了：普通技能先站住。单侧技能要一直按着方向键到技能出手那一刻，
        # 游戏是看「按技能的瞬间」方向键决定朝向的；提前松开再打就会朝反方向放。
        if not one_sided:
            self._set_dir(0)
        if gm:
            # 地面框里有怪：转身 → 等朝向生效 → 出手
            if self._face != side or (one_sided and atk_ready and not calibrated):
                # 这个游戏只能靠按方向键转身。轻点一下位置几乎不动，但朝向会变。
                # 转完这一轮**不打**：转身和攻击挨着发，游戏会按旧朝向出招。
                if one_sided and bot_mode == "fixed":
                    # 定点不能地面点方向转身，会挪位置；跳起后空中点方向只改朝向。
                    self._air_turn(side, cfg, now)
                elif one_sided:
                    # 范围模式：正前方技能按住方向键直到技能按下，松手太早会打反方向。
                    # 转身只看真实范围线；到达边界后才禁止继续朝外。
                    if not self._can_turn(side, body_zone, dot):
                        _blocked_outward_turn()
                        return
                    if turn_at_wall:
                        self._patrol_dir = -side
                    self._set_dir(side, limit=False)
                elif (not self._can_turn(side, body_zone, dot)
                      or not self._tap_dir(side, tuning.TURN_TAP_MS, limit=False)):
                    _blocked_outward_turn()
                    return
                self._face = side
                self._t_turn = (now + tuning.AIR_TURN_DELAY_MS / 1000.0
                                if one_sided and bot_mode == "fixed" else now)
                self._set_status(act="转身朝目标", err="")
                return
            if settling:
                # 刚转完身，等游戏把朝向渲染出来再出手
                self._set_status(act="等朝向生效")
                return
            if atk_ready and _sk_ready(sel):
                self._tap(sk["key"])
                if one_sided:
                    self._set_dir(0)      # 技能已经按下，方向键到此为止
                self._t_atk = now
                self._t_sk[sk["key"]] = now
                self._count("atk")
                act = f"放技能 {keymap._key_label(sk['key'])}"
                if single_slow_on:
                    act += "（单怪降频）"
                self._set_status(act=act, err="")
            elif not atk_ready:
                self._set_status(act="等冷却")
            else:
                self._set_status(act=("单怪降频等CD " if single_slow_on else "等CD ")
                                 + f"{_cd_left_s():.1f}s")
        else:
            # 怪只在跳放框里（头顶 / 更远）：起跳 → 空中按技能键。
            # 以人物为中心的框两边都够，直接跳；正前方先对正再起跳，
            # 别跳起来打反方向。
            jump_ready = (now - self._t_jump) * 1000.0 >= tuning.JUMP_COOLDOWN_MS
            if one_sided and bot_mode == "fixed" and (self._face != side or not calibrated):
                if not jump_ready:
                    self._set_status(act="等跳跃冷却")
                    return
                if not atk_ready or not _sk_ready(sel):
                    self._set_status(act="等冷却")
                    return
                self._air_turn(side, cfg, now)
                self._tap(sk["key"])
                self._t_atk = now
                self._t_sk[sk["key"]] = now
                self._count("atk")
                self._face = side
                self._t_turn = now + tuning.AIR_TURN_DELAY_MS / 1000.0
                self._set_status(
                    act=f"定点空中转向跳放 {keymap._key_label(sk['key'])}", err="")
                return
            if one_sided and jump_ready and (self._face != side or not calibrated):
                if (not self._can_turn(side, body_zone, dot)
                        or not self._tap_dir(side, tuning.TURN_TAP_MS, limit=False)):
                    _blocked_outward_turn()
                    return
                if turn_at_wall:
                    self._patrol_dir = -side
                self._face = side
                self._t_turn = now
                self._set_status(act="转身朝目标", err="")
                return
            if one_sided and settling:
                # 站放已经等朝向生效；跳放以前少了这一步，转身后下一拍就起跳，
                # 方向键刚松开，游戏仍可能按带方向的方式起跳，看着像往前跳。
                self._set_status(act="等朝向生效")
                return
            if not jump_ready or not atk_ready or not _sk_ready(sel):
                act = ("等跳跃冷却" if not jump_ready else
                       ("单怪降频等冷却" if single_slow_on else "等冷却") if not atk_ready else
                       ("单怪降频等CD " if single_slow_on else "等CD ")
                       + f"{_cd_left_s():.1f}s")
                self._set_status(act=act)
                return
            try:
                delay_ms = max(-3000, min(3000,
                    int(sk.get("jump_delay_ms", -tuning.JUMP_CAST_MS))))
            except (TypeError, ValueError):
                delay_ms = -tuning.JUMP_CAST_MS
            skill_label = keymap._key_label(sk["key"])
            if delay_ms == 0:
                # 0 = 真正同时按：两键一起按下、保持，再一起抬起。
                self._tap_together((sk["key"], cfg["jump_key"]))
                self._t_atk = now
                self._t_sk[sk["key"]] = now
                self._count("atk")
                self._t_jump = now
                self._count("jmp")
                self._set_status(act=f"跳放 {skill_label}（同时起跳）", err="")
                return
            if delay_ms < 0:
                # 负数：先跳，等待 |delay| ms 后在上面的 2.5 段放技能
                self._tap(cfg["jump_key"])
                self._t_jump = now
                self._jcast = ("skill", sk["key"], now - delay_ms / 1000.0)
                self._count("jmp")
                self._set_status(act=f"起跳（准备空中放 {skill_label}）", err="")
            else:
                # 正数：先放技能，等待 delay ms 后在上面的 2.5 段补跳
                self._tap(sk["key"])
                self._t_atk = now
                self._t_sk[sk["key"]] = now
                self._jcast = ("jump", cfg["jump_key"], now + delay_ms / 1000.0)
                self._count("atk")
                self._set_status(act=f"放技能 {skill_label}（准备补跳）", err="")
