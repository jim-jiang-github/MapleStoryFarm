"""Switch the active character and reload profile-scoped runtime state."""
import threading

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


def switch_profile(profile_id):
    """Switch in-memory configuration and persist selection, rolling back on failure."""
    with _switch_lock:
        ensure_switchable()
        data = profiles.read(paths.DATA_ROOT)
        if profile_id not in data["profiles"]:
            raise ValueError("角色不存在")
        previous = paths.ACTIVE_PROFILE
        if not profiles.directory(paths.DATA_ROOT, profile_id).is_dir():
            raise FileNotFoundError("角色配置目录不存在")
        if profile_id == previous:
            profiles.select(paths.DATA_ROOT, profile_id)
            return

        paths.set_profile_switching(True)
        try:
            paths.activate_profile(profile_id)
            _reload_profile_state()
            profiles.select(paths.DATA_ROOT, profile_id)
        except Exception as exc:
            paths.activate_profile(previous)
            try:
                _reload_profile_state()
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"切换角色失败，且恢复原角色配置失败: {rollback_exc}"
                ) from exc
            raise RuntimeError(f"切换角色失败，已恢复原角色: {exc}") from exc
        finally:
            paths.set_profile_switching(False)
