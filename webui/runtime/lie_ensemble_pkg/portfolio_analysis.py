# -*- coding: utf-8 -*-
"""Build tracker portfolio paths and common trajectory-quality diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from .global_v2_solver import GridFlowSolver  # noqa: E402
from .motion_solver import MotionSolver  # noqa: E402
from .rotational_probe import BASE_PARAMS, cluster_boxes  # noqa: E402
from .candidate_features import split_sequences  # noqa: E402


def config_list():
    base = {**BASE_PARAMS, **json.load(open(str(Path(__file__).with_name("global_v2_best.json")), encoding="utf-8"))["params"]}
    grid = dict(base, wbg=12.0)
    polar = dict(base)
    polar.update(json.load(open(str(Path(__file__).with_name("polar_one_best.json")), encoding="utf-8"))["params"])
    return [("baseline", GridFlowSolver, base), ("grid12", MotionSolver, grid),
            ("polar115", MotionSolver, polar)]


def path_diagnostics(session, path):
    distances, confidences, bg_distances, classes = [], [], [], []
    for frame, (px, py) in zip(session["frames"], path):
        boxes = cluster_boxes(frame["boxes"], 16.0, 1.0)
        main_boxes = [box for box in boxes if int(box[0]) in (0, 1)]
        if not main_boxes:
            continue
        nearest = min(main_boxes, key=lambda box: math.hypot(
            (float(box[2]) + float(box[4])) / 2.0 - px,
            (float(box[3]) + float(box[5])) / 2.0 - py))
        nx = (float(nearest[2]) + float(nearest[4])) / 2.0
        ny = (float(nearest[3]) + float(nearest[5])) / 2.0
        distances.append(math.hypot(nx - px, ny - py))
        confidences.append(float(nearest[1]))
        classes.append(int(nearest[0]))
        bg = [math.hypot((float(box[2]) + float(box[4])) / 2.0 - nx,
                         (float(box[3]) + float(box[5])) / 2.0 - ny)
              for box in boxes if int(box[0]) == 2 and float(box[1]) >= 0.5]
        bg_distances.append(min(bg, default=99.0))
    speeds = [math.dist(a, b) for a, b in zip(path, path[1:])]
    turns = []
    for first, second in zip(zip(path, path[1:]), zip(path[1:], path[2:])):
        v1 = (first[1][0] - first[0][0], first[1][1] - first[0][1])
        v2 = (second[1][0] - second[0][0], second[1][1] - second[0][1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 0.1 and n2 > 0.1:
            turns.append(math.degrees(math.acos(max(-1.0, min(1.0,
                (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2))))))
    return {
        "obs_distance_mean": statistics.mean(distances) if distances else 99.0,
        "obs_distance_p90": sorted(distances)[int(0.9 * (len(distances) - 1))] if distances else 99.0,
        "obs_conf_mean": statistics.mean(confidences) if confidences else 0.0,
        "obs_conf_high": sum(value >= 0.5 for value in confidences) / max(1, len(confidences)),
        "nearest_class1": sum(value == 1 for value in classes) / max(1, len(classes)),
        "speed_mean": statistics.mean(speeds) if speeds else 0.0,
        "speed_std": statistics.pstdev(speeds) if speeds else 0.0,
        "turn_mean": statistics.mean(turns) if turns else 0.0,
        "turn_p90": sorted(turns)[int(0.9 * (len(turns) - 1))] if turns else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--split-native", action="store_true")
    args = ap.parse_args()
    payload = json.load(open(args.cache, encoding="utf-8"))
    result = {"sessions": []}
    sessions = payload.get("sessions", [])
    if args.split_native:
        sessions = []
        for index, sequence in enumerate(split_sequences(payload["frames"])):
            frames = []
            for frame in sequence:
                main = frame["mains"][0]
                frames.append({"name": frame["name"], "boxes": frame["boxes"],
                               "gt": [float(main[1]), float(main[2])]})
            sessions.append({"folder": f"{Path(payload.get('source', 'native')).name}#{index}",
                             "frames": frames})
    for session in sessions:
        row = {"folder": session["folder"], "frames": len(session["frames"]), "models": {}}
        paths = {}
        for name, solver_type, params in config_list():
            path = solver_type(params, (375.0, 230.0)).solve(session["frames"])
            paths[name] = path
            truth = [frame["gt"] for frame in session["frames"]]
            accuracy = sum(math.dist(a, b) <= 40.0 for a, b in zip(path, truth)) / len(truth)
            row["models"][name] = {"hit40": accuracy,
                                   "diagnostics": path_diagnostics(session, path)}
        for first, second in (("baseline", "grid12"), ("baseline", "polar115"),
                              ("grid12", "polar115")):
            distances = [math.dist(a, b) for a, b in zip(paths[first], paths[second])]
            row[f"distance_{first}_{second}"] = {
                "mean": statistics.mean(distances),
                "p90": sorted(distances)[int(0.9 * (len(distances) - 1))],
                "within10": sum(value <= 10.0 for value in distances) / len(distances),
                "within20": sum(value <= 20.0 for value in distances) / len(distances),
            }
        row["paths"] = paths
        result["sessions"].append(row)
        print(session["folder"],
              {name: round(data["hit40"] * 100, 2) for name, data in row["models"].items()},
              flush=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                           encoding="utf-8")
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
