"""Start and stop application resources in a deterministic order."""

import threading


class ApplicationServices:
    def __init__(self, resources):
        self.resources = tuple(resources)
        self._active = []
        self._lock = threading.RLock()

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
