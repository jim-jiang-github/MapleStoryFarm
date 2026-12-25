# -*- coding: utf-8 -*-
"""Temporal candidate features shared by native training and validation replay."""
from __future__ import annotations

import math
import re
import sys

from .rotational_probe import AccelSolver, BASE_PARAMS, cluster_boxes  # noqa: E402

FEATURE_NAMES = [
    "conf", "class", "is_class1", "x", "y", "width", "height", "aspect",
    "edge_x", "edge_y", "bg_dist", "n_candidates", "density60", "bg_neighbors",
    "rank", "class_rank", "conf_margin",
    "static_prev", "flow_prev", "static_next", "flow_next",
    "prev_class", "prev_conf", "prev_static", "prev_flow",
    "next_class", "next_conf", "next_static", "next_flow",
    "static_minus_flow_prev", "flow_minus_static_prev",
    "static_minus_flow_next", "flow_minus_static_next",
]


def _frame_number(name):
    match = re.search(r"_f(\d+)\.", name)
    return int(match.group(1)) if match else -1


def split_sequences(frames):
    sequences = []
    current = []
    previous_number = None
    previous_main = None
    for frame in frames:
        mains = frame.get("mains", [])
        number = _frame_number(frame.get("name", ""))
        main = (float(mains[0][1]), float(mains[0][2])) if mains else None
        discontinuity = (
            not mains or not current or previous_number is None or number < 0
            or number - previous_number > 20 or number <= previous_number
            or (previous_main is not None
                and math.dist(main, previous_main) > 90.0))
        if discontinuity and current:
            sequences.append(current)
            current = []
        if mains:
            current.append(frame)
            previous_number = number
            previous_main = main
        else:
            previous_number = None
            previous_main = None
    if current:
        sequences.append(current)
    return [sequence for sequence in sequences if len(sequence) >= 3]


def _nearest(candidate, rows, dx=0.0, dy=0.0):
    best = None
    for row in rows:
        distance = math.hypot(candidate["x"] - row["x"] - dx,
                              candidate["y"] - row["y"] - dy)
        if best is None or distance < best[0]:
            best = (distance, row)
    return best if best is not None else (99.0, None)


def extract_sequence(sequence, params=None):
    solver_params = dict(BASE_PARAMS)
    solver_params.update(params or {
        "alpha": 0.65, "bg_thr": 0.5, "wbg": 4.0, "bg_sigma": 16.0,
        "cluster_radius": 16.0, "cluster_power": 1.0, "min_conf": 0.005,
        "limit": 16, "dedup": 6.0, "W": 750.0, "H": 500.0,
    })
    solver = AccelSolver(solver_params, (375.0, 230.0))
    previous_offset = (0.0, 0.0)
    per_frame = []
    offsets = []
    for frame in sequence:
        radius = float(solver_params.get("cluster_radius", 0.0))
        boxes = frame.get("boxes", [])
        if radius > 0.0:
            boxes = cluster_boxes(boxes, radius, float(solver_params.get("cluster_power", 1.0)))
        grid = solver._current_grid(boxes)
        offset = solver.bg_offset
        raw_candidates = solver._candidates(boxes, grid)
        solver.lv.BackgroundGridBeamSolver._remember_full_sizes(solver, boxes)
        offset_delta = (
            (offset[0] - previous_offset[0] + 375.0) % 750.0 - 375.0,
            (offset[1] - previous_offset[1] + 250.0) % 500.0 - 250.0)
        previous_offset = offset
        offsets.append(offset_delta)
        main_boxes = [box for box in boxes if int(box[0]) in (0, 1)]
        rows = []
        for x, y, conf, bg_dist in raw_candidates:
            nearest_box = min(main_boxes,
                              key=lambda box: math.hypot(
                                  (float(box[2]) + float(box[4])) / 2.0 - x,
                                  (float(box[3]) + float(box[5])) / 2.0 - y),
                              default=None)
            if nearest_box is None:
                continue
            width = float(nearest_box[4]) - float(nearest_box[2])
            height = float(nearest_box[5]) - float(nearest_box[3])
            rows.append({
                "x": float(x), "y": float(y), "conf": float(conf),
                "bg_dist": float(bg_dist), "cls": int(nearest_box[0]),
                "width": width, "height": height,
            })
        per_frame.append(rows)

    output = []
    for frame_index, rows in enumerate(per_frame):
        previous_rows = per_frame[frame_index - 1] if frame_index > 0 else []
        next_rows = per_frame[frame_index + 1] if frame_index + 1 < len(per_frame) else []
        doff_prev = offsets[frame_index]
        doff_next = offsets[frame_index + 1] if frame_index + 1 < len(offsets) else (0.0, 0.0)
        main = sequence[frame_index]["mains"][0]
        gt = (float(main[1]), float(main[2]))
        for candidate in rows:
            nearest_prev = _nearest(candidate, previous_rows)
            flow_prev = _nearest(candidate, previous_rows, doff_prev[0], doff_prev[1])
            nearest_next = _nearest(candidate, next_rows)
            flow_next = _nearest(candidate, next_rows, -doff_next[0], -doff_next[1])
            density = sum(math.hypot(candidate["x"] - row["x"],
                                     candidate["y"] - row["y"]) <= 60.0 for row in rows)
            bg_neighbors = sum(row["bg_dist"] <= 16.0 for row in rows)
            confidence_order = sorted(rows, key=lambda row: -row["conf"])
            rank = confidence_order.index(candidate)
            same_class = [row for row in confidence_order if row["cls"] == candidate["cls"]]
            class_rank = same_class.index(candidate)
            margin = (same_class[0]["conf"] - candidate["conf"]
                      if class_rank > 0 else 0.0)
            nearest_to_gt = min(range(len(rows)),
                                key=lambda index: math.hypot(
                                    rows[index]["x"] - gt[0], rows[index]["y"] - gt[1]))
            label = int(rows.index(candidate) == nearest_to_gt
                        and math.hypot(candidate["x"] - gt[0],
                                       candidate["y"] - gt[1]) <= 30.0)
            width = max(1.0, candidate["width"])
            height = max(1.0, candidate["height"])
            features = [
                candidate["conf"], float(candidate["cls"]),
                float(candidate["cls"] == 1),
                candidate["x"] / 750.0, candidate["y"] / 500.0,
                width / 150.0, height / 150.0, width / height,
                min(candidate["x"], 750.0 - candidate["x"]) / 375.0,
                min(candidate["y"], 500.0 - candidate["y"]) / 250.0,
                min(candidate["bg_dist"], 200.0) / 100.0,
                len(rows) / 20.0, density / 10.0, bg_neighbors / 20.0,
                rank / 10.0, class_rank / 10.0, margin,
                min(nearest_prev[0], 99.0) / 50.0,
                min(flow_prev[0], 99.0) / 50.0,
                min(nearest_next[0], 99.0) / 50.0,
                min(flow_next[0], 99.0) / 50.0,
                float(nearest_prev[1]["cls"]) if nearest_prev[1] else -1.0,
                nearest_prev[1]["conf"] if nearest_prev[1] else 0.0,
                min(nearest_prev[0], 99.0) / 50.0,
                min(flow_prev[0], 99.0) / 50.0,
                float(nearest_next[1]["cls"]) if nearest_next[1] else -1.0,
                nearest_next[1]["conf"] if nearest_next[1] else 0.0,
                min(nearest_next[0], 99.0) / 50.0,
                min(flow_next[0], 99.0) / 50.0,
                (nearest_prev[0] - flow_prev[0]) / 50.0,
                (flow_prev[0] - nearest_prev[0]) / 50.0,
                (nearest_next[0] - flow_next[0]) / 50.0,
                (flow_next[0] - nearest_next[0]) / 50.0,
            ]
            output.append({
                "features": features,
                "label": label,
                "gt_distance": math.hypot(candidate["x"] - gt[0],
                                          candidate["y"] - gt[1]),
                "frame_index": frame_index,
                "sequence_length": len(sequence),
            })
    return output


def extract_payload(payload, params=None):
    rows = []
    sequence_id = 0
    for sequence in split_sequences(payload["frames"]):
        sequence_rows = extract_sequence(sequence, params)
        for row in sequence_rows:
            row["sequence_id"] = sequence_id
        rows.extend(sequence_rows)
        sequence_id += 1
    return rows
