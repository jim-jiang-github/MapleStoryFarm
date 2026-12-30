"""Short-lived compute ownership for exclusive lie-detector tracking."""
from __future__ import annotations

import threading


_lock = threading.RLock()
_owners = {}


def acquire(owner, priority=100):
    """Record a compute owner. The lie detector currently has unique priority."""
    owner = str(owner or "").strip()
    if not owner:
        raise ValueError("priority owner is required")
    with _lock:
        _owners[owner] = int(priority)
        return priority >= max(_owners.values())


def release(owner):
    with _lock:
        _owners.pop(str(owner or "").strip(), None)


def paused():
    with _lock:
        return any(value >= 100 for value in _owners.values())


def owner():
    with _lock:
        if not _owners:
            return ""
        return max(_owners.items(), key=lambda item: item[1])[0]
