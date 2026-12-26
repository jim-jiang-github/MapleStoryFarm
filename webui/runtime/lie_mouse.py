# -*- coding: utf-8 -*-
"""Human-like cursor response for lie-detector tracking.

The tracker supplies the target position. This module turns that target into
cursor positions with a visual reaction delay, smooth acceleration limits,
slightly under-damped corrections, and small continuous hand drift.
"""
import math
import random
import threading
import time
from collections import deque


DEFAULTS = {
    "sample_hz": 150.0,
    "reaction_delay": (0.08, 0.12),
    "predict_s": 0.11,
    "base_omega": 8.8,
    "distance_omega": 0.052,
    "max_omega": 15.0,
    "damping": 0.76,
    "max_speed": 780.0,
    "max_accel": 5200.0,
    "noise_tau": 0.24,
    "noise_sigma": 240.0,
    "settle_radius": 1.6,
}

# Hardware output over CH9329 runs at 60 Hz. Human-like reaction delay and
# target interpolation add more than 0.2 s of lag on that route, which misses
# a rapidly rotating target. A small 40 ms velocity lead compensates the
# remaining output/capture lag without reintroducing the human delay.
HID_PRESETS = {
    "reaction_delay": (0.0, 0.0),
    "predict_s": 0.04,
    "base_omega": 25.0,
    "distance_omega": 0.0,
    "max_omega": 40.0,
    "damping": 1.0,
    "max_accel": 50000.0,
    "max_speed": 5000.0,
    "noise_tau": 0.24,
    "noise_sigma": 0.0,
    "settle_radius": 0.0,
}


class TargetInterpolator:
    """Spread low-rate detection updates into continuous target positions."""

    MIN_DURATION = 0.04
    MAX_DURATION = 0.25

    def __init__(self, x, y, now=None):
        point = (float(x), float(y))
        self._from = point
        self._to = point
        self._start = time.perf_counter() if now is None else float(now)
        self._last_update = self._start
        self._duration = 0.0
        self._lock = threading.Lock()

    def update(self, x, y, now=None):
        now = time.perf_counter() if now is None else float(now)
        with self._lock:
            current = self._value_locked(now)
            interval = now - self._last_update
            if interval <= 0.0:
                interval = self.MIN_DURATION
            self._from = current
            self._to = (float(x), float(y))
            self._start = now
            self._duration = min(self.MAX_DURATION,
                                 max(self.MIN_DURATION, interval))
            self._last_update = now

    def value(self, now=None):
        now = time.perf_counter() if now is None else float(now)
        with self._lock:
            return self._value_locked(now)

    def _value_locked(self, now):
        if self._duration <= 0.0:
            return self._to
        alpha = (now - self._start) / self._duration
        if alpha <= 0.0:
            return self._from
        if alpha >= 1.0:
            return self._to
        return (self._from[0] + (self._to[0] - self._from[0]) * alpha,
                self._from[1] + (self._to[1] - self._from[1]) * alpha)


class HumanMouseController:
    """Produce cursor coordinates from a target stream at a fixed tick rate."""

    def __init__(self, start_x, start_y, width, height, seed=None,
                 hz=DEFAULTS["sample_hz"], settings=None,
                 initial_target=None, preset=None):
        cfg = dict(DEFAULTS)
        if preset == "hid":
            cfg.update(HID_PRESETS)
        if settings:
            cfg.update(settings)
        self.dt = 1.0 / float(hz)
        self.width = float(width)
        self.height = float(height)
        self.x = float(start_x)
        self.y = float(start_y)
        self.vx = 0.0
        self.vy = 0.0
        self._noise_x = 0.0
        self._noise_y = 0.0
        self._target_vx = 0.0
        self._target_vy = 0.0
        self._rng = random.Random(time.time_ns() if seed is None else seed)

        low, high = cfg["reaction_delay"]
        self.reaction_delay = self._rng.uniform(float(low), float(high))
        self._delay_steps = max(1, int(round(self.reaction_delay / self.dt)))
        # A known start target must be chased on the first tick. The
        # reaction delay is for later target changes, not for the initial
        # acquisition detected before this controller exists.
        if initial_target is None:
            queued_target = (self.x, self.y)
        else:
            queued_target = (self._clamp(initial_target[0], self.width),
                             self._clamp(initial_target[1], self.height))
        self._last_seen = queued_target
        self._targets = deque([queued_target] * self._delay_steps,
                              maxlen=self._delay_steps)
        self._cfg = cfg

    @staticmethod
    def _clamp(value, upper):
        return max(0.0, min(float(upper), float(value)))

    def snap_to(self, x, y):
        """Place the cursor at a known target without reaction delay or smoothing."""
        tx = self._clamp(x, self.width)
        ty = self._clamp(y, self.height)
        self.x = tx
        self.y = ty
        self.vx = 0.0
        self.vy = 0.0
        self._noise_x = 0.0
        self._noise_y = 0.0
        self._target_vx = 0.0
        self._target_vy = 0.0
        self._last_seen = (tx, ty)
        self._targets = deque([(tx, ty)] * self._delay_steps,
                              maxlen=self._delay_steps)
        return tx, ty

    def step(self, target_x, target_y):
        """Advance one tick and return the controlled cursor position."""
        cfg = self._cfg
        tx = self._clamp(target_x, self.width)
        ty = self._clamp(target_y, self.height)
        self._targets.append((tx, ty))
        delayed_x, delayed_y = self._targets[0]

        # Estimate the delayed target velocity, then lead it slightly. This is
        # prediction of smooth motion rather than removing the reaction delay.
        alpha = 1.0 - math.exp(-self.dt / 0.055)
        raw_vx = (delayed_x - self._last_seen[0]) / self.dt
        raw_vy = (delayed_y - self._last_seen[1]) / self.dt
        self._target_vx += (raw_vx - self._target_vx) * alpha
        self._target_vy += (raw_vy - self._target_vy) * alpha
        self._last_seen = (delayed_x, delayed_y)
        aim_x = delayed_x + self._target_vx * float(cfg["predict_s"])
        aim_y = delayed_y + self._target_vy * float(cfg["predict_s"])
        aim_x = self._clamp(aim_x, self.width)
        aim_y = self._clamp(aim_y, self.height)

        ex = aim_x - self.x
        ey = aim_y - self.y
        distance = math.hypot(ex, ey)
        if distance < float(cfg["settle_radius"]):
            # People do not make a fresh maximum-effort correction for every
            # sub-pixel change while settled on a slow target.
            gain_scale = 0.42
        else:
            gain_scale = 1.0

        omega = min(
            float(cfg["max_omega"]),
            float(cfg["base_omega"]) + float(cfg["distance_omega"]) * min(distance, 120.0),
        )
        damping = 2.0 * float(cfg["damping"]) * omega

        # Correlated motor noise gives slow drift and tiny corrective wobble,
        # without adding a random jump to every visible cursor sample.
        noise_tau = float(cfg["noise_tau"])
        noise_decay = math.exp(-self.dt / noise_tau)
        noise_scale = float(cfg["noise_sigma"]) * math.sqrt(max(0.0, 1.0 - noise_decay * noise_decay))
        self._noise_x = self._noise_x * noise_decay + self._rng.gauss(0.0, noise_scale)
        self._noise_y = self._noise_y * noise_decay + self._rng.gauss(0.0, noise_scale)

        ax = omega * omega * ex * gain_scale - damping * self.vx + self._noise_x
        ay = omega * omega * ey * gain_scale - damping * self.vy + self._noise_y
        accel = math.hypot(ax, ay)
        max_accel = float(cfg["max_accel"])
        if accel > max_accel:
            scale = max_accel / accel
            ax *= scale
            ay *= scale

        self.vx += ax * self.dt
        self.vy += ay * self.dt
        speed = math.hypot(self.vx, self.vy)
        max_speed = float(cfg["max_speed"])
        if speed > max_speed:
            scale = max_speed / speed
            self.vx *= scale
            self.vy *= scale

        next_x = self.x + self.vx * self.dt
        next_y = self.y + self.vy * self.dt
        if next_x < 0.0 and (self.x > 0.0 or self.vx < 0.0):
            next_x = 0.0
            self.vx *= -0.18
            self._noise_x *= -0.3
        elif next_x > self.width and (self.x < self.width or self.vx > 0.0):
            next_x = self.width
            self.vx *= -0.18
            self._noise_x *= -0.3
        if next_y < 0.0 and (self.y > 0.0 or self.vy < 0.0):
            next_y = 0.0
            self.vy *= -0.18
            self._noise_y *= -0.3
        elif next_y > self.height and (self.y < self.height or self.vy > 0.0):
            next_y = self.height
            self.vy *= -0.18
            self._noise_y *= -0.3
        self.x, self.y = next_x, next_y
        return self.x, self.y


def simulate_mouse_path(points, fps, width=750.0, height=500.0, seed=0,
                        sample_hz=DEFAULTS["sample_hz"], settings=None):
    """Run the realtime model for one recorded target path and sample by frame."""
    if not points:
        return []
    hz = float(sample_hz)
    steps_per_frame = max(1, int(round(hz / max(float(fps), 1.0))))
    start = points[0]
    model = HumanMouseController(
        start[0], start[1], width, height, seed=seed, hz=hz, settings=settings
    )
    result = []
    for target_x, target_y in points:
        position = (model.x, model.y)
        for _ in range(steps_per_frame):
            position = model.step(target_x, target_y)
        result.append(position)
    return result
