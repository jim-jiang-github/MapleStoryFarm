# -*- coding: utf-8 -*-
"""客户端 Camera.cpp 的等价相机模型。

客户端每个 8ms tick 用角色的物理坐标（脚底）更新一次相机：先按 5px 死区
和 12 / 视窗尺寸的比例追赶中心目标，再按地图 VR 边界钳制。跳跃没有单独
的相机分支，只是改变传入的角色 y。

WebUI 通常每 66ms 才拿到一次小地图位置，因此两次采样之间按固定 tick 补算，
并在相邻采样点之间线性插值角色位置，避免把 15Hz 的采样误差当成客户端相机
的平滑延迟。
"""
from __future__ import annotations

import math


class ClientCamera:
    TICK_SECONDS = 1.0 / 125.0
    DEADZONE = 5.0
    SMOOTH = 12.0
    MAX_GAP_SECONDS = 0.5

    def __init__(self):
        self.left = None
        self.top = None
        self.clamped_x = False
        self.clamped_y = False
        self._bounds = None
        self._size = None
        self._previous_player = None
        self._previous_time = None
        self._tick_phase = 0.0

    @staticmethod
    def _clamp_translation(value, lower, upper):
        """把相机左上角夹回合法范围，返回 (值, 是否触发边界)。"""
        if upper <= lower:
            return lower, True
        if value < lower:
            return lower, True
        if value > upper:
            return upper, True
        return value, False

    @staticmethod
    def _round_position(value):
        """与 C++ 的 std::round 一致：0.5 远离 0 取整。"""
        return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)

    def _set_initial(self, player_x, player_y, bounds, width, height):
        minx, miny, maxx, maxy = bounds
        self.left, self.clamped_x = self._clamp_translation(
            player_x - width / 2.0, minx, maxx)
        self.top, self.clamped_y = self._clamp_translation(
            player_y - height / 2.0, miny, maxy)
        self._bounds = tuple(bounds)
        self._size = (float(width), float(height))
        self._previous_player = (float(player_x), float(player_y))
        self._tick_phase = 0.0

    def _step(self, player_x, player_y):
        width, height = self._size
        minx, miny, maxx, maxy = self._bounds
        player_x = self._round_position(player_x)
        player_y = self._round_position(player_y)

        dx = (player_x - width / 2.0) - self.left
        if abs(dx) >= self.DEADZONE:
            self.left += dx * self.SMOOTH / width
        dy = (player_y - height / 2.0) - self.top
        if abs(dy) >= self.DEADZONE:
            self.top += dy * self.SMOOTH / height

        self.left, self.clamped_x = self._clamp_translation(
            self.left, minx, maxx)
        self.top, self.clamped_y = self._clamp_translation(
            self.top, miny, maxy)

    def advance(self, player, bounds, width, height, now, reset=False):
        """推进到 ``now`` 并返回 (left, top, clamped_x, clamped_y)。

        ``player`` 是角色物理坐标；``bounds`` 与 NavPipeline._camera_limits
        一致，表示相机左上角的世界坐标范围。
        """
        player = (float(player[0]), float(player[1]))
        bounds = tuple(float(v) for v in bounds)
        width, height = float(width), float(height)
        changed = (bounds != self._bounds or (width, height) != self._size)
        if (reset or changed or self._previous_time is None
                or now - self._previous_time > self.MAX_GAP_SECONDS):
            self._set_initial(*player, bounds, width, height)
            self._previous_time = now
            return self.snapshot()

        dt = max(0.0, now - self._previous_time)
        elapsed = self._tick_phase + dt
        ticks = int(elapsed / self.TICK_SECONDS + 1e-9)
        phase = self._tick_phase
        old_player = self._previous_player
        for index in range(ticks):
            tick_time = (index + 1) * self.TICK_SECONDS - phase
            alpha = min(1.0, max(0.0, tick_time / dt)) if dt > 0.0 else 1.0
            target = (old_player[0] + (player[0] - old_player[0]) * alpha,
                      old_player[1] + (player[1] - old_player[1]) * alpha)
            self._step(*target)
        self._tick_phase = elapsed - ticks * self.TICK_SECONDS
        self._previous_player = player
        self._previous_time = now
        return self.snapshot()

    def snapshot(self):
        return (float(self.left), float(self.top),
                bool(self.clamped_x), bool(self.clamped_y))
