"""Coordinate injected profile stop and reload participants."""

import threading

from infra.profile_service import ProfileSwitchBusy

_switch_lock = threading.RLock()


class ProfileRuntime:
    def __init__(self, stoppers, reloaders):
        self.stoppers = tuple(stoppers)
        self.reloaders = tuple(reloaders)

    def stop(self):
        stopped = []
        failures = []
        for name, stop in self.stoppers:
            try:
                result = stop()
                if isinstance(result, list):
                    stopped.extend(result)
                elif result is not False:
                    stopped.append(name)
            except Exception as exc:
                failures.append((name, exc))
        if failures:
            details = "；".join(f"{name}: {exc}" for name, exc in failures)
            if all(isinstance(exc, ProfileSwitchBusy) for _, exc in failures):
                raise ProfileSwitchBusy(details) from failures[0][1]
            raise RuntimeError(f"停止角色任务失败: {details}") from failures[0][1]
        return stopped

    def reload(self):
        for reload_state in self.reloaders:
            reload_state()


def prepare_profile_switch():
    from infra.profile_wiring import build_profile_runtime

    return build_profile_runtime().stop()


def _reload_profile_state():
    from infra.profile_wiring import build_profile_runtime

    build_profile_runtime().reload()


def switch_profile(profile_id):
    from infra.profile_wiring import build_profile_service

    return build_profile_service().switch(profile_id)


def delete_profile(profile_id):
    from infra.profile_wiring import build_profile_service

    return build_profile_service().delete(profile_id)
