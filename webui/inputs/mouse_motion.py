# -*- coding: utf-8 -*-
"""生成带弧度、抖动和末端修正的拟人鼠标轨迹。"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class CursorSample:
    """一个鼠标采样点，delay_s 表示距离上一个采样点的计划间隔。"""

    x: float
    y: float
    delay_s: float


def _clamp_xy(x, y, bounds):
    if bounds is None:
        return float(x), float(y)
    left, top, right, bottom = bounds
    return (max(float(left), min(float(right) - 1.0, float(x))),
            max(float(top), min(float(bottom) - 1.0, float(y))))


def _bezier(p0, p1, p2, p3, t):
    inv = 1.0 - t
    a = inv * inv * inv
    b = 3.0 * inv * inv * t
    c = 3.0 * inv * t * t
    d = t * t * t
    return (a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
            a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1])


def _rotated_target(target, radius, angle, bounds):
    return _clamp_xy(target[0] + math.cos(angle) * radius,
                     target[1] + math.sin(angle) * radius, bounds)


def plan_human_move(start, target, *, rng=None, bounds=None,
                    sample_hz=60.0):
    """规划从 start 到 target 的随机鼠标路径。

    路径先以随机弧度靠近目标附近，在周边做几次逐渐收敛的小幅修正，
    最后才精确落到 target。返回点的 delay_s 为相对上一点的等待时间。
    """
    rng = rng or random.Random(time.time_ns())
    sx, sy = _clamp_xy(start[0], start[1], bounds)
    tx, ty = _clamp_xy(target[0], target[1], bounds)
    start_pt = (sx, sy)
    target_pt = (tx, ty)
    dx, dy = tx - sx, ty - sy
    distance = math.hypot(dx, dy)
    hz = max(20.0, float(sample_hz))

    approach_radius = rng.uniform(3.0, 8.5)
    if distance > 1.0:
        approach_radius = min(approach_radius, max(1.4, distance * 0.32))
    approach_angle = rng.uniform(0.0, math.tau)
    near_pt = _rotated_target(target_pt, approach_radius,
                              approach_angle, bounds)

    samples = []
    elapsed = rng.uniform(0.045, 0.095)
    ndx, ndy = near_pt[0] - sx, near_pt[1] - sy
    curve_distance = math.hypot(ndx, ndy)

    if curve_distance > 1.0:
        ux, uy = ndx / curve_distance, ndy / curve_distance
        px, py = -uy, ux
        side = -1.0 if rng.random() < 0.5 else 1.0
        bend1 = side * curve_distance * rng.uniform(0.10, 0.21)
        bend2 = side * curve_distance * rng.uniform(0.025, 0.11)
        f1 = rng.uniform(0.24, 0.38)
        f2 = rng.uniform(0.16, 0.30)
        p1 = _clamp_xy(
            sx + ux * curve_distance * f1 + px * bend1,
            sy + uy * curve_distance * f1 + py * bend1,
            bounds,
        )
        p2 = _clamp_xy(
            near_pt[0] - ux * curve_distance * f2 + px * bend2,
            near_pt[1] - uy * curve_distance * f2 + py * bend2,
            bounds,
        )

        speed = rng.uniform(900.0, 1500.0)
        duration = min(0.95, max(0.24,
                                 curve_distance / speed + rng.uniform(0.09, 0.16)))
        count = max(10, min(72, int(round(duration * hz))))
        weights = [rng.uniform(0.78, 1.22) for _ in range(count)]
        weight_total = sum(weights)
        cumulative = 0.0
        phase1 = rng.uniform(0.0, math.tau)
        phase2 = rng.uniform(0.0, math.tau)
        drift_amp = min(5.0, max(0.5, curve_distance * 0.011))
        noise_amp = min(1.8, max(0.16, curve_distance * 0.004))
        noise_x = 0.0
        noise_y = 0.0

        for index, weight in enumerate(weights, start=1):
            cumulative += weight
            t = cumulative / weight_total
            eased = t * t * (3.0 - 2.0 * t)
            x, y = _bezier(start_pt, p1, p2, near_pt, eased)
            envelope = math.sin(math.pi * eased)
            wave = math.sin(math.tau * (0.85 * eased) + phase1)
            wave += 0.45 * math.sin(math.tau * (1.7 * eased) + phase2)
            noise_x = noise_x * 0.78 + rng.gauss(0.0, noise_amp * 0.36)
            noise_y = noise_y * 0.78 + rng.gauss(0.0, noise_amp * 0.36)
            x += px * drift_amp * envelope * wave
            y += py * drift_amp * envelope * wave
            x += noise_x * envelope
            y += noise_y * envelope
            x, y = _clamp_xy(x, y, bounds)
            delay = duration * weight / weight_total
            if index == 1:
                delay += elapsed
            samples.append(CursorSample(x, y, delay))
    else:
        near_pt = (sx, sy)
        samples.append(CursorSample(sx, sy, elapsed))

    # 到达目标附近后不立即点击：绕着小范围再晃动几次，误差逐步收敛。
    angle = approach_angle + rng.choice((-1.0, 1.0)) * rng.uniform(1.0, 2.1)
    radius = approach_radius
    for ratio in (rng.uniform(0.62, 0.90),
                  rng.uniform(0.34, 0.56),
                  rng.uniform(0.13, 0.30)):
        radius = max(0.45, radius * ratio)
        point = _rotated_target(target_pt, radius, angle, bounds)
        samples.append(CursorSample(
            point[0], point[1], rng.uniform(0.035, 0.075)))
        angle += rng.choice((-1.0, 1.0)) * rng.uniform(1.0, 2.0)

    samples.append(CursorSample(tx, ty, rng.uniform(0.025, 0.055)))
    return samples
