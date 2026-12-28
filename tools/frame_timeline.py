# -*- coding: utf-8 -*-
"""Shared frame playback timeline derived from saved frames.jsonl metadata.

Used by both the input simulator (live validation) and the manual frame
reviewer so playback timing cannot drift between tools.
"""
from __future__ import annotations

import statistics


def build_frame_timeline(metas, fallback_fps=25.0):
    """Derive frame start times and effective FPS from saved frame metadata.

    Prefers the relative "t" field, then "wall_ts", "t_ms" and cumulative
    "dt_ms". Large recording gaps (paused capture) are compressed to the
    typical frame interval so playback keeps original motion speed.
    Returns (times, duration, timeline_fps, skipped_gaps).
    """
    fallback = min(240.0, max(1.0, float(fallback_fps or 25.0)))
    times = []
    for _, meta in metas:
        meta = meta or {}
        value = meta.get("t")
        if value is None:
            value = meta.get("wall_ts")
        if value is None and meta.get("t_ms") is not None:
            try:
                value = float(meta["t_ms"]) / 1000.0
            except (TypeError, ValueError):
                value = None
        try:
            times.append(float(value))
            continue
        except (TypeError, ValueError):
            pass
        if times and meta.get("dt_ms"):
            try:
                times.append(times[-1] + float(meta["dt_ms"]) / 1000.0)
                continue
            except (TypeError, ValueError):
                pass
        times.append(times[-1] + 1.0 / fallback if times else 0.0)

    skipped_gaps = 0
    if times:
        base = times[0]
        times = [max(0.0, value - base) for value in times]
        raw = list(times)
        normal_gaps = [times[i] - times[i - 1]
                       for i in range(1, len(times))
                       if 0 < times[i] - times[i - 1] <= 1.0]
        typical_gap = (statistics.median(normal_gaps) if normal_gaps
                       else 1.0 / fallback)
        max_gap = max(0.25, typical_gap * 3.0)
        for index in range(1, len(times)):
            gap = raw[index] - raw[index - 1]
            if gap <= 0:
                gap = 0.001
            elif gap > max_gap:
                gap = typical_gap
                skipped_gaps += 1
            times[index] = times[index - 1] + gap
        last_gap = max(0.001, 1.0 / fallback)
        if len(times) >= 2:
            last_gap = max(0.001, times[-1] - times[-2])
        duration = times[-1] + last_gap
    else:
        duration = len(metas) / fallback

    timeline_fps = 0.0
    if len(times) >= 2 and times[-1] > times[0]:
        timeline_fps = (len(times) - 1) / (times[-1] - times[0])
    return times, duration, timeline_fps, skipped_gaps
