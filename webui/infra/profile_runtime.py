"""Switch the active character and reload profile-scoped runtime state."""
import threading
import time

from infra import paths, profiles

_switch_lock = threading.RLock()


class ProfileSwitchBusy(Exception):
    """Raised when an automation is active and a profile switch is unsafe."""


def ensure_switchable():
    from navui import feature as navfeature
    from runtime import botrun, lie

    cfg, _ = botrun.game_bot.snapshot()
    if cfg.get("on"):
        raise ProfileSwitchBusy("请先停止挂机")
    if navfeature.available:
        dbg = navfeature.navdbg.dbg
        with dbg.lock:
            if dbg.mode != "idle" or dbg.auto_run or dbg.calib["running"]:
                raise ProfileSwitchBusy("请先停止寻路和标定")
    with lie._state_lock:
        if lie._state["running"]:
            raise ProfileSwitchBusy("请先停止测谎接管")
    with lie._movers_lock:
        if any(mover.is_alive() for mover in lie._movers):
            raise ProfileSwitchBusy("测谎跟随尚未完全停止，请稍后再切换")


def prepare_profile_switch():
    """Stop all automation that could still act on the previous profile."""
    from navui import feature as navfeature
    from runtime import botrun, lie

    stopped = []

    lie.stop_tracker("切换角色：自动停止测谎")
    track_thread = lie._track_thread
    if track_thread is not None and track_thread.is_alive():
        deadline = time.monotonic() + 2.0
        while track_thread.is_alive() and time.monotonic() < deadline:
            track_thread.join(0.05)
    lie._stop_all_movers()
    stopped.append("测谎接管")

    if navfeature.available:
        navfeature.navdbg.dbg.force_stop_for_profile_switch()
        stopped.append("寻路和标定")

    botrun.game_bot.set_on(False, save=False)
    botrun.game_bot.set_auto_supplies(False, save=False)
    botrun.game_bot.release_all()
    stopped.append("自动补给")
    stopped.append("挂机")
    return stopped


def _reload_profile_state():
    import bot
    from bot import config as bot_config
    from capture import screen
    from navui import feature as navfeature
    from runtime import botrun, lie, uistate
    from vision import charfinder, detector, explog, masks, statusbars

    bot_config.CONF_FILE = paths.data_file("botconf.json")
    bot.CONF_FILE = bot_config.CONF_FILE
    screen.reload_profile()
    charfinder.reload_profile()
    masks.reload_profile()
    explog.reload_profile()
    statusbars.reload_profile()
    detector.reload_profile()
    uistate.reload_profile()
    lie.reload_profile()
    botrun.game_bot.release_all()
    bot_cfg = bot_config.load_cfg()
    bot_cfg["on"] = False
    botrun.game_bot.update_cfg(bot_cfg, save=False)

    if navfeature.available:
        debugger = navfeature.navdbg
        maptool = navfeature.maptool
        debugger.CFG_FILE = paths.DATA_DIR / "navdbg.json"
        maptool.CFG_FILE = debugger.CFG_FILE
        dbg = debugger.dbg
        with dbg.lock:
            dbg._cfg_file = debugger.CFG_FILE
            dbg.cfg = debugger._merge_saved(
                dict(dbg._default_cfg),
                debugger._load_saved(debugger.CFG_FILE),
            )
            dbg.map_id = dbg.cfg.get("map_id") or debugger.MAP_ID
            dbg.nav = None
            dbg.graph = None
            dbg.ov = None
            dbg.stab = None
            dbg.steps = []
            dbg.ids = []
            dbg.step_i = 0
            dbg.route = None
            dbg.goal = None
            dbg.sender = None
            dbg.release = None
            dbg.pilot = None
            dbg.auto_run = False
            dbg.trail.clear()
            dbg.frame_jpg = b""
            dbg.err = ""
            # 视窗框、黄点和状态文本都来自上一角色。切换时一并清掉，
            # 免得新角色还没出第一帧时 UI 继续画旧的小地图识别区。
            dbg._last_st = None
            dbg._last_pw = None
            dbg._last_feet = None
            dbg._last_localization_at = 0.0
            dbg._dark_frames = 0
            dbg._last_grab_ts = 0.0
            dbg.info = {}


def _ensure_active_profile(data):
    """Repair a stale in-memory profile after its directory was deleted."""
    active = paths.ACTIVE_PROFILE
    if active in data["profiles"] and profiles.directory(paths.DATA_ROOT, active).is_dir():
        return active
    paths.activate_profile("default")
    _reload_profile_state()
    return "default"


def _restore_active_profile(profile_id):
    """Roll back to a profile that still exists, falling back to default."""
    try:
        paths.activate_profile(profile_id)
    except (ValueError, FileNotFoundError):
        paths.activate_profile("default")


def switch_profile(profile_id):
    """Switch in-memory configuration and persist selection, rolling back on failure."""
    with _switch_lock:
        data = profiles.read(paths.DATA_ROOT)
        previous = _ensure_active_profile(data)
        if profile_id not in data["profiles"]:
            raise ValueError("角色不存在")
        if not profiles.directory(paths.DATA_ROOT, profile_id).is_dir():
            raise FileNotFoundError("角色配置目录不存在")
        if profile_id == previous:
            stopped = prepare_profile_switch()
            profiles.select(paths.DATA_ROOT, profile_id)
            return stopped

        paths.set_profile_switching(True)
        try:
            stopped = prepare_profile_switch()
            paths.activate_profile(profile_id)
            _reload_profile_state()
            profiles.select(paths.DATA_ROOT, profile_id)
        except Exception as exc:
            _restore_active_profile(previous)
            try:
                _reload_profile_state()
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"切换角色失败，且恢复原角色配置失败: {rollback_exc}"
                ) from exc
            raise RuntimeError(f"切换角色失败，已恢复原角色: {exc}") from exc
        finally:
            paths.set_profile_switching(False)
        return stopped


def delete_profile(profile_id):
    """Delete a profile after stopping automation, switching away if needed."""
    with _switch_lock:
        data = profiles.read(paths.DATA_ROOT)
        previous = _ensure_active_profile(data)
        if profile_id == "default":
            raise ValueError("默认角色不能删除")
        if profile_id not in data["profiles"]:
            raise ValueError("角色不存在")

        if previous != profile_id:
            stopped = prepare_profile_switch()
            selected_was_deleted = data["selected"] == profile_id
            if selected_was_deleted:
                paths.activate_profile("default")
                _reload_profile_state()
            profiles.delete(paths.DATA_ROOT, profile_id)
            if selected_was_deleted:
                profiles.select(paths.DATA_ROOT, "default")
            return stopped

        paths.set_profile_switching(True)
        try:
            stopped = prepare_profile_switch()
            paths.activate_profile("default")
            _reload_profile_state()
            profiles.delete(paths.DATA_ROOT, profile_id)
            profiles.select(paths.DATA_ROOT, "default")
        except Exception as exc:
            _restore_active_profile(previous)
            try:
                _reload_profile_state()
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"删除角色失败，且恢复原角色配置失败: {rollback_exc}"
                ) from exc
            raise RuntimeError(f"删除角色失败，已恢复原角色: {exc}") from exc
        finally:
            paths.set_profile_switching(False)
        return stopped
