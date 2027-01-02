"""Explicit assembly of profile services using the existing runtime."""

from infra import paths, profile_runtime, profiles
from infra.profile_service import ProfileService


def _stop_lie():
    from runtime import lie

    lie.stop_for_profile_switch()


def _stop_farm_cycle():
    from runtime import farm_cycle

    if farm_cycle.controller is not None:
        farm_cycle.controller.stop("切换角色")
    return ["循环刷怪"]


def _reload_farm_cycle():
    from infra import paths
    from runtime import farm_cycle

    if farm_cycle.controller is not None:
        farm_cycle.controller.reload_profile(paths.data_file("farm_cycle.json"))


def _stop_navigation():
    from vision import minimap

    # Basic minimap state is independent from the optional navigation module
    # and must be cleared even when full navigation is unavailable.
    minimap.reset_profile_state()
    from navui import feature

    if not feature.available:
        return False
    feature.stop_for_profile_switch()


def _stop_bot():
    from runtime import botrun

    botrun.stop_for_profile_switch()
    return ["自动补给", "挂机"]


def _reload_capture():
    from capture import screen

    screen.reload_profile()


def _prepare_bot_reload():
    from runtime import botrun

    botrun.prepare_profile_reload()


def _reload_character():
    from vision import charfinder

    charfinder.reload_profile()


def _reload_masks():
    from vision import masks

    masks.reload_profile()


def _reload_experience():
    from vision import explog

    explog.reload_profile()


def _reload_status_bars():
    from vision import statusbars

    statusbars.reload_profile()


def _reload_detector():
    from vision import detector

    detector.reload_profile()


def _reload_ui():
    from runtime import uistate

    uistate.reload_profile()


def _reload_lie():
    from runtime import lie

    lie.reload_profile()


def _reload_bot():
    from runtime import botrun

    botrun.reload_profile()


def _reload_navigation():
    from navui import feature
    from vision import minimap

    minimap.reload_profile()
    feature.reload_profile()


def build_profile_runtime():
    return profile_runtime.ProfileRuntime(
        (
            ("循环刷怪", _stop_farm_cycle),
            ("测谎接管", _stop_lie),
            ("寻路和标定", _stop_navigation),
            ("挂机", _stop_bot),
        ),
        (
            _prepare_bot_reload,
            _reload_capture,
            _reload_character,
            _reload_masks,
            _reload_experience,
            _reload_status_bars,
            _reload_detector,
            _reload_ui,
            _reload_lie,
            _reload_bot,
            _reload_navigation,
            _reload_farm_cycle,
        ),
    )


class ProfileRepository:
    def read(self):
        return profiles.read(paths.DATA_ROOT)

    def create(self, name):
        return profiles.create(paths.DATA_ROOT, name)

    def select(self, profile_id):
        profiles.select(paths.DATA_ROOT, profile_id)

    def delete(self, profile_id):
        profiles.delete(paths.DATA_ROOT, profile_id)

    def exists(self, profile_id):
        return profiles.directory(paths.DATA_ROOT, profile_id).is_dir()

    def template_path(self, profile_id):
        return profiles.directory(paths.DATA_ROOT, profile_id) / "chartpl.png"


class ProfileContext:
    @property
    def active(self):
        return paths.ACTIVE_PROFILE

    def activate(self, profile_id):
        paths.activate_profile(profile_id)

    def set_switching(self, value):
        paths.set_profile_switching(value)


def build_profile_service():
    runtime = build_profile_runtime()
    return ProfileService(
        ProfileRepository(),
        ProfileContext(),
        runtime.stop,
        runtime.reload,
        profile_runtime._switch_lock,
    )
