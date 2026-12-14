"""Profile operations independent of HTTP and runtime implementations."""

import threading
from pathlib import Path
from typing import Callable, Protocol


class ProfileRepository(Protocol):
    def read(self) -> dict: ...
    def create(self, name: str) -> str: ...
    def select(self, profile_id: str) -> None: ...
    def delete(self, profile_id: str) -> None: ...
    def exists(self, profile_id: str) -> bool: ...
    def template_path(self, profile_id: str) -> Path: ...


class ProfileContext(Protocol):
    @property
    def active(self) -> str: ...
    def activate(self, profile_id: str) -> None: ...
    def set_switching(self, value: bool) -> None: ...


class ProfileSwitchBusy(Exception):
    """A running operation prevents a profile switch."""


class ProfileService:
    def __init__(
        self,
        repository: ProfileRepository,
        context: ProfileContext,
        stop: Callable[[], list[str]],
        reload_state: Callable[[], None],
        lock=None,
    ):
        self.repository = repository
        self.context = context
        self.stop = stop
        self.reload_state = reload_state
        self.lock = lock or threading.RLock()

    def status(self, instance):
        data = self.repository.read()
        return {
            "active": self.context.active,
            "selected": data["selected"],
            "instance": instance,
            "profiles": [
                {"id": key, "name": name} for key, name in data["profiles"].items()
            ],
        }

    def create(self, name):
        with self.lock:
            profile_id = self.repository.create(name)
            return self.switch(profile_id)

    def _ensure_active(self, data):
        active = self.context.active
        if active in data["profiles"] and self.repository.exists(active):
            return active
        self.context.activate("default")
        self.reload_state()
        return "default"

    def _restore(self, previous, exc, operation):
        try:
            self.context.activate(previous)
        except (ValueError, FileNotFoundError):
            self.context.activate("default")
        try:
            self.reload_state()
        except Exception as rollback_exc:
            raise RuntimeError(
                f"{operation}失败，且恢复原角色配置失败: {rollback_exc}"
            ) from exc
        raise RuntimeError(f"{operation}失败，已恢复原角色: {exc}") from exc

    def switch(self, profile_id):
        with self.lock:
            data = self.repository.read()
            previous = self._ensure_active(data)
            if profile_id not in data["profiles"]:
                raise ValueError("角色不存在")
            if not self.repository.exists(profile_id):
                raise FileNotFoundError("角色配置目录不存在")
            if profile_id == previous:
                self.context.set_switching(True)
                try:
                    stopped = self.stop()
                    self.repository.select(profile_id)
                finally:
                    self.context.set_switching(False)
                return stopped

            self.context.set_switching(True)
            try:
                stopped = self.stop()
                try:
                    self.context.activate(profile_id)
                    self.reload_state()
                    self.repository.select(profile_id)
                except Exception as exc:
                    self._restore(previous, exc, "切换角色")
            finally:
                self.context.set_switching(False)
            return stopped

    def delete(self, profile_id):
        with self.lock:
            data = self.repository.read()
            previous = self._ensure_active(data)
            if profile_id == "default":
                raise ValueError("默认角色不能删除")
            if profile_id not in data["profiles"]:
                raise ValueError("角色不存在")
            if previous != profile_id:
                self.context.set_switching(True)
                try:
                    stopped = self.stop()
                    selected_was_deleted = data["selected"] == profile_id
                    if selected_was_deleted:
                        self.context.activate("default")
                        self.reload_state()
                    self.repository.delete(profile_id)
                    if selected_was_deleted:
                        self.repository.select("default")
                finally:
                    self.context.set_switching(False)
                return stopped

            self.context.set_switching(True)
            try:
                stopped = self.stop()
                try:
                    self.context.activate("default")
                    self.reload_state()
                    self.repository.delete(profile_id)
                    self.repository.select("default")
                except Exception as exc:
                    self._restore(previous, exc, "删除角色")
            finally:
                self.context.set_switching(False)
            return stopped
