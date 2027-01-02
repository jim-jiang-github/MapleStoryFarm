"""多区域循环刷怪协调器。

把挂机和寻路作为互斥的两种输入模式：当前区域打怪 → 暂停挂机 → 寻路到
下一区域 → 到达后立即结束寻路和标注 → 恢复挂机。配置按角色数据目录保存，
服务启动或角色切换后不会自动恢复运行。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from infra import jsonstore

OWNER = "farm-cycle"
TICK = 0.2
NAV_TIMEOUT = 90.0
NAV_RETRY_MAX = 2


def _num(value, default, lo, hi):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v))


def _clean_area(raw):
    if not isinstance(raw, dict):
        return None
    goal = raw.get("goal")
    zone = raw.get("mm_zone")
    if not (isinstance(goal, (list, tuple)) and len(goal) >= 2
            and isinstance(zone, (list, tuple)) and len(zone) == 4):
        return None
    try:
        goal = [float(goal[0]), float(goal[1])]
        zone = [float(v) for v in zone]
    except (TypeError, ValueError):
        return None
    if any(not (lo <= v <= hi) for v, lo, hi in zip(
            zone, (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0))):
        return None
    if zone[2] <= zone[0] or zone[3] <= zone[1]:
        return None
    return {
        "name": str(raw.get("name") or "区域").strip()[:30] or "区域",
        "goal": goal,
        "mm_zone": zone,
        "max_seconds": _num(raw.get("max_seconds"), 60.0, 5.0, 3600.0),
        "clear_seconds": _num(raw.get("clear_seconds"), 2.0, 0.5, 60.0),
        "monster_threshold": int(_num(raw.get("monster_threshold"), 0, 0, 50)),
    }


class FarmCycleController:
    def __init__(self, bot, nav_getter, config_path, focus_getter=None):
        self._bot = bot
        self._nav_getter = nav_getter
        self._config_path = Path(config_path)
        self._focus_getter = focus_getter
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread = None
        self._cfg = self._load()
        self._state = {
            "running": False, "phase": "idle", "area_index": 0,
            "area_name": "", "monsters": 0, "empty_s": 0.0,
            "area_elapsed_s": 0.0, "nav_retry": 0, "error": "",
        }
        self._area_started = 0.0
        self._empty_s = 0.0
        self._empty_since = None
        self._nav_started = 0.0
        self._nav_retry = 0
        self._fg_lost_since = None

    def _load(self):
        raw = jsonstore.read_json(self._config_path)
        areas = [_clean_area(a) for a in (raw or {}).get("areas", [])]
        return {"areas": [a for a in areas if a]}

    def _save(self):
        jsonstore.write_json(self._config_path, dict(self._cfg))

    def config(self):
        with self._lock:
            return {"areas": [dict(a) for a in self._cfg["areas"]]}

    def set_config(self, areas, save=True):
        cleaned = [a for a in (_clean_area(x) for x in areas) if a]
        with self._lock:
            if self._state["running"]:
                raise ValueError("请先停止循环再修改区域")
            self._cfg["areas"] = cleaned
            if save:
                self._save()
            return {"areas": [dict(a) for a in self._cfg["areas"]]}

    def state(self):
        with self._lock:
            out = dict(self._state)
            now = time.monotonic()
            if out["phase"] == "farming":
                out["area_elapsed_s"] = max(0.0, now - self._area_started)
                out["empty_s"] = self._empty_s
            elif out["phase"] == "navigating":
                out["nav_elapsed_s"] = max(0.0, now - self._nav_started)
            return out

    def reload_profile(self, config_path=None):
        self.stop(reason="切换角色")
        with self._lock:
            if config_path is not None:
                self._config_path = Path(config_path)
            self._cfg = self._load()
            self._state["area_index"] = 0
            self._state["area_name"] = ""

    def start(self):
        with self._lock:
            if self._state["running"]:
                return False, "循环已经在运行"
            if len(self._cfg["areas"]) < 2:
                return False, "至少需要两个区域（例如下层、上层）"
            self._stop_evt.clear()
            self._state.update({
                "running": True, "phase": "farming", "area_index": 0,
                "area_name": self._cfg["areas"][0]["name"],
                "monsters": 0, "empty_s": 0.0, "area_elapsed_s": 0.0,
                "nav_retry": 0, "error": "",
            })
            self._area_started = time.monotonic()
            self._empty_s = 0.0
            self._empty_since = None
            self._nav_retry = 0
            self._fg_lost_since = None
            try:
                self._enter_farming(0)
            except Exception as e:  # noqa: BLE001
                self._state.update({"running": False, "phase": "idle",
                                    "error": str(e)})
                self._bot.release_all()
                return False, str(e)
            self._thread = threading.Thread(
                target=self._loop, daemon=True, name="farm-cycle")
            self._thread.start()
            return True, ""

    def stop(self, reason="已手动停止循环"):
        self._stop_evt.set()
        thread = self._thread
        if (thread is not None
                and thread.is_alive()
                and threading.current_thread() is not thread):
            thread.join(timeout=2.0)
        with self._lock:
            self._cancel_navigation()
            self._bot.set_on(False, save=False, source=OWNER)
            self._bot.end_input_pause(OWNER)
            self._bot.release_all()
            self._state.update({
                "running": False, "phase": "idle", "area_name": "",
                "empty_s": 0.0, "error": "",
            })
            if reason:
                self._state["message"] = reason
            return dict(self._state)

    def _cancel_navigation(self):
        dbg = self._nav_getter()
        if dbg is None:
            return
        try:
            cancel = getattr(dbg, "_active_cancel", None)
            if cancel is not None and hasattr(cancel, "set"):
                cancel.set()
            if hasattr(dbg, "_release_control_inputs_now"):
                dbg._release_control_inputs_now()
            dbg.auto_run = False
            dbg._auto_next = False
            cfg = getattr(dbg, "cfg", None)
            if isinstance(cfg, dict):
                cfg["nav_enabled"] = False
            if hasattr(dbg, "_halt"):
                dbg._halt("循环停止")
        except Exception:
            pass

    def _pause_bot(self):
        for _ in range(20):
            if self._stop_evt.is_set():
                return False
            if self._bot.begin_input_pause(OWNER):
                return True
            time.sleep(0.05)
        return False

    def _enter_farming(self, index):
        area = self._cfg["areas"][index]
        if not self._pause_bot():
            raise RuntimeError("输入暂时被其他功能占用，无法进入挂机")
        try:
            from vision import detector

            detector.ensure_enabled()
        except Exception:
            pass
        if self._focus_getter is not None:
            try:
                self._focus_getter()
            except Exception:
                pass
        self._bot.update_cfg({
            "bot_mode": "area", "area_style": "smart",
            "mm_zone": list(area["mm_zone"]),
        }, save=False, source=OWNER)
        self._bot.ensure_active()
        self._bot.set_on(True, save=False, source=OWNER)
        self._bot.end_input_pause(OWNER)
        with self._lock:
            self._area_started = time.monotonic()
            self._empty_s = 0.0
            self._empty_since = None
            self._state.update({
                "phase": "farming", "area_index": index,
                "area_name": area["name"], "monsters": 0,
                "empty_s": 0.0, "area_elapsed_s": 0.0, "error": "",
            })

    def _leave_farming(self):
        if not self._pause_bot():
            raise RuntimeError("输入暂时被其他功能占用，无法开始寻路")
        self._bot.set_on(False, save=False, source=OWNER)
        self._bot.release_all()

    def _begin_navigation(self, area):
        dbg = self._nav_getter()
        if dbg is None:
            raise RuntimeError("完整寻路不可用")
        with dbg.lock:
            if not dbg.ensure():
                raise RuntimeError(dbg.err or "寻路定位器尚未就绪")
            dbg.goal = tuple(area["goal"])
            dbg.cfg["nav_enabled"] = True
            cfg_file = getattr(dbg, "_cfg_file", None)
            if cfg_file is not None:
                from navui import debugger as navdebug

                try:
                    navdebug._save_cfg(cfg_file, dbg.cfg)
                except OSError:
                    pass
        ok, msg = dbg.start_auto(refresh=True)
        if not ok:
            raise RuntimeError(msg or "寻路启动失败")
        self._nav_started = time.monotonic()
        self._nav_retry = 0
        with self._lock:
            self._state.update({
                "phase": "navigating", "nav_retry": 0, "error": "",
            })

    def _retry_navigation(self, area):
        if self._nav_retry >= NAV_RETRY_MAX:
            raise RuntimeError("寻路多次失败，已停止循环")
        self._nav_retry += 1
        dbg = self._nav_getter()
        if dbg is not None:
            dbg.auto_run = False
            dbg._auto_next = False
            dbg._halt("循环重规划")
            dbg.cfg["nav_enabled"] = True
        ok, msg = dbg.start_auto(refresh=True) if dbg is not None else (False, "")
        if not ok:
            raise RuntimeError(msg or "寻路重规划失败")
        self._nav_started = time.monotonic()
        with self._lock:
            self._state["nav_retry"] = self._nav_retry

    def _poll_navigation(self, area):
        dbg = self._nav_getter()
        if dbg is None:
            raise RuntimeError("完整寻路不可用")
        with dbg.lock:
            goal = getattr(dbg, "goal", None)
            auto_run = bool(getattr(dbg, "auto_run", False))
            mode = str(getattr(dbg, "mode", ""))
            err = str(getattr(dbg, "err", "") or "")
        if goal is None and not auto_run:
            # _finish_arrival 已经关闭 nav_enabled 和标注。
            return True
        if not auto_run and mode == "idle":
            self._retry_navigation(area)
            return False
        if time.monotonic() - self._nav_started > NAV_TIMEOUT:
            raise RuntimeError(err or "寻路超时")
        return False

    def _loop(self):
        try:
            while not self._stop_evt.is_set():
                phase = self._state["phase"]
                index = self._state["area_index"]
                if index >= len(self._cfg["areas"]):
                    raise RuntimeError("区域配置已清空")
                area = self._cfg["areas"][index]
                if phase == "farming":
                    cfg, status = self._bot.snapshot()
                    if not cfg.get("on"):
                        raise RuntimeError("挂机被手动关闭，循环已停止")
                    monsters = self._bot.area_monster_count()
                    now = time.monotonic()
                    if monsters <= area["monster_threshold"]:
                        if self._empty_since is None:
                            self._empty_since = now
                        self._empty_s = now - self._empty_since
                    else:
                        self._empty_since = None
                        self._empty_s = 0.0
                    with self._lock:
                        self._state["monsters"] = monsters
                        self._state["empty_s"] = self._empty_s
                        self._state["area_elapsed_s"] = now - self._area_started
                        self._state["act"] = str(status.get("act") or "")
                    elapsed = now - self._area_started
                    if (self._empty_s >= area["clear_seconds"]
                            or elapsed >= area["max_seconds"]):
                        self._leave_farming()
                        target_index = (index + 1) % len(self._cfg["areas"])
                        self._begin_navigation(self._cfg["areas"][target_index])
                elif phase == "navigating":
                    if self._poll_navigation(area):
                        self._bot.end_input_pause(OWNER)
                        self._enter_farming((index + 1) % len(self._cfg["areas"]))
                else:
                    raise RuntimeError("循环状态异常")
                self._stop_evt.wait(TICK)
        except Exception as e:  # noqa: BLE001
            if not self._stop_evt.is_set():
                self.stop(reason=f"{type(e).__name__}: {e}")
                with self._lock:
                    self._state["error"] = f"{type(e).__name__}: {e}"


controller = None


def bind(bot, nav_getter, config_path, focus_getter=None):
    """统一装配入口注入依赖，不在导入模块时启动线程或连接设备。"""
    global controller
    controller = FarmCycleController(bot, nav_getter, config_path, focus_getter)
    return controller


def start():
    if controller is None:
        return False, "循环协调器未装配"
    # 服务重启后不自动恢复挂机输入，只让显式 API 启动循环。
    return True, ""


def stop():
    if controller is not None:
        controller.stop(reason="")
