"""Restartable owner for an application background thread."""

import threading


class Worker:
    def __init__(self, name):
        self.name = name
        self.stopping = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, target):
        with self._lock:
            if self.is_alive():
                if self.stopping.is_set():
                    raise RuntimeError(f"{self.name} is still stopping")
                return
            self.stopping.clear()
            thread = threading.Thread(target=target, name=self.name, daemon=True)
            thread.start()
            self._thread = thread

    def stop(self):
        with self._lock:
            self.stopping.set()
            if self._thread is not None:
                self._thread.join(timeout=10)
                if self._thread.is_alive():
                    raise RuntimeError(f"{self.name} did not stop within 10 seconds")
                self._thread = None
