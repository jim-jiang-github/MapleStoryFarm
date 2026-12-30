"""Start and stop application resources in a deterministic order."""

import threading


class ApplicationServices:
    def __init__(self, resources):
        self.resources = tuple(resources)
        self._active = []
        self._suspended = []
        self._lock = threading.RLock()

    @property
    def active(self):
        """当前是否有已启动的资源（只读判断，不触发初始化）。"""
        with self._lock:
            return bool(self._active)

    def start(self):
        with self._lock:
            if self._active:
                raise RuntimeError("application services are already active")
            try:
                for name, start, stop in self.resources:
                    self._active.append((name, stop))
                    start()
            except BaseException as exc:
                try:
                    self._stop()
                except Exception as cleanup:
                    raise RuntimeError(f"startup failed: {exc}; cleanup failed: {cleanup}") from exc
                raise

    def ensure_started(self):
        """首次进入功能模式时启动全部资源；重复进入保持幂等。"""
        with self._lock:
            if self._active:
                return False
            self.start()
            return True

    def _stop(self):
        failures = []
        remaining = []
        for name, stop in reversed(self._active):
            try:
                stop()
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                remaining.append((name, stop))
        self._active = list(reversed(remaining))
        if failures:
            raise RuntimeError("service shutdown failed: " + "; ".join(failures))

    def stop(self):
        with self._lock:
            self._stop()

    def suspend(self, exclude=()):
        """Stop active resources in reverse order while keeping shared owners.

        The server excludes ``lie`` (current thread), ``bot`` (shared input
        sender), and ``capture`` (lie tracking consumes its latest frames). The
        stopped resources are remembered so :meth:`resume` restores them in
        their original startup order.
        """
        skipped = set(str(name) for name in exclude)
        with self._lock:
            if self._suspended:
                return [name for name, _start, _stop in self._suspended]
            by_name = {name: (start, stop)
                       for name, start, stop in self.resources}
            stopped_reverse = []
            failures = []
            for name, stop in reversed(self._active):
                if name in skipped:
                    continue
                try:
                    stop()
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{name}: {exc}")
                finally:
                    start, _stop = by_name[name]
                    stopped_reverse.append((name, start, stop))
            self._suspended = list(reversed(stopped_reverse))
            if failures:
                raise RuntimeError("service suspend failed: " + "; ".join(failures))
            return [name for name, _start, _stop in self._suspended]

    def resume(self):
        """Restart resources stopped by :meth:`suspend`."""
        with self._lock:
            pending = list(self._suspended)
            if not pending:
                return []
            started = []
            failures = []
            try:
                for item in pending:
                    name, start, _stop = item
                    try:
                        start()
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"{name}: {exc}")
                        break
                    started.append(item)
            finally:
                # Anything not started remains pending for another retry.
                started_names = {item[0] for item in started}
                self._suspended = [item for item in pending
                                   if item[0] not in started_names]
            if failures:
                raise RuntimeError("service resume failed: " + "; ".join(failures))
            return [item[0] for item in started]
