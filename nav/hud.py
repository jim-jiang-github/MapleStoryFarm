"""Small HUD-frame helpers used by the nav debugger."""

from __future__ import annotations

import cv2


def is_dark_transition(frame) -> bool:
    """True when the game frame looks like a scene-change black screen."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < 12.0
