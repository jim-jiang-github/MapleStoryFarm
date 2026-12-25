from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

from .global_v2_solver import GridFlowSolver
from .motion_solver import MotionSolver
from .portfolio_analysis import path_diagnostics
from .rotational_probe import AccelSolver, BASE_PARAMS, cluster_boxes


def configs():
    base = {**BASE_PARAMS, **json.load(open(
        str(Path(__file__).with_name("global_v2_best.json")), encoding="utf-8"))["params"]}
    grid = dict(base, wbg=12.0)
    polar = dict(base)
    polar.update(json.load(open(
        str(Path(__file__).with_name("polar_one_best.json")), encoding="utf-8"))["params"])
    return base, grid, polar


def nearest(candidates, point):
    if not candidates:
        return None
    return min(candidates, key=lambda item: math.hypot(
        item[0] - point[0], item[1] - point[1]))


def clamp_correction(first, second, radius=8.0):
    dx, dy = second[0] - first[0], second[1] - first[1]
    distance = math.hypot(dx, dy)
    scale = radius / distance if distance > radius else 1.0
    return (first[0] + scale * dx, first[1] + scale * dy)


def candidate_lists(session, base):
    solver = AccelSolver(base, (375.0, 230.0))
    result = []
    for frame in session["frames"]:
        boxes = cluster_boxes(frame["boxes"], 16.0, 1.0)
        grid = solver._current_grid(boxes)
        result.append(solver._candidates(boxes, grid))
        solver.lv.BackgroundGridBeamSolver._remember_full_sizes(solver, boxes)
    return result


def path_distance(first, second):
    distances = [math.dist(a, b) for a, b in zip(first, second)]
    return (statistics.mean(distances),
            sum(value <= 10.0 for value in distances) / len(distances))


def gate_polar(base_diag, polar_diag, distance_mean, within10):
    return (
        0.65 <= base_diag["obs_conf_mean"] <= 0.78
        and 4.30 <= polar_diag["speed_mean"] <= 4.80
        and polar_diag["speed_std"] <= 1.80
        and polar_diag["turn_mean"] <= 12.5
        and polar_diag["obs_distance_mean"] <= 10.0
        and distance_mean >= 10.0
        and within10 <= 0.55
    )


def rescue_from_grid(session, baseline, grid_path, candidates, base_diag):
    if base_diag["obs_conf_mean"] < 0.84:
        return baseline
    if base_diag["speed_mean"] < 4.5:
        return baseline
    result = []
    for first, second, frame_candidates in zip(baseline, grid_path, candidates):
        adjusted = clamp_correction(first, second, 8.0)
        original_candidate = nearest(frame_candidates, first)
        adjusted_candidate = nearest(frame_candidates, adjusted)
        if original_candidate is None or adjusted_candidate is None:
            result.append(first)
            continue
        original_score = (5.0 * original_candidate[2]
                          - 4.0 * math.exp(-0.5 * (original_candidate[3] / 16.0) ** 2))
        adjusted_score = (5.0 * adjusted_candidate[2]
                          - 4.0 * math.exp(-0.5 * (adjusted_candidate[3] / 16.0) ** 2))
        result.append(adjusted if adjusted_score >= original_score - 0.5 else first)
    return result


def track_session(session, start=(375.0, 230.0)):
    base, grid, polar = configs()
    baseline = GridFlowSolver(base, start).solve(session["frames"])
    base_diag = path_diagnostics(session, baseline)
    grid_path = MotionSolver(grid, start).solve(session["frames"])
    candidates = candidate_lists(session, base)
    rescued = rescue_from_grid(session, baseline, grid_path, candidates, base_diag)
    if 0.65 <= base_diag["obs_conf_mean"] <= 0.78:
        polar_path = MotionSolver(polar, start).solve(session["frames"])
        polar_diag = path_diagnostics(session, polar_path)
        distance_mean, within10 = path_distance(baseline, polar_path)
        if gate_polar(base_diag, polar_diag, distance_mean, within10):
            return polar_path
    return rescued
