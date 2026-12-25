# -*- coding: utf-8 -*-
"""Offline check whether curvature-aware coasting follows hidden rotation."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
from pathlib import Path

CACHE = os.environ.get(
    "TRACK_CACHE",
    r"C:\Users\JimJiang\AppData\Roaming\MapleStoryFarm\lie_validation\detections_bab70875196daff4.json",
)
REPO = str(Path(__file__).resolve().parents[2])
BASE_PARAMS = {"alpha": 0.35, "bg_thr": 0.85, "ws": 0.005, "wv": 0.015,
               "gate": 70.0, "gain": 0.1, "wbg": 20.0, "maxjump": 60.0}


def cluster_boxes(boxes, radius, power=1.0):
    """Cluster near-duplicate class 0/1 boxes by confidence-weighted center."""
    if radius <= 0.0:
        return boxes
    untouched = [box for box in boxes if int(box[0]) not in (0, 1)]
    rows = []
    for box in boxes:
        if int(box[0]) not in (0, 1):
            continue
        x = (float(box[2]) + float(box[4])) / 2.0
        y = (float(box[3]) + float(box[5])) / 2.0
        rows.append((x, y, float(box[1]), int(box[0])))
    rows.sort(key=lambda row: -row[2])
    clusters = []
    for x, y, conf, cls in rows:
        nearest = None
        for cluster in clusters:
            cx = cluster["sx"] / cluster["sw"]
            cy = cluster["sy"] / cluster["sw"]
            dist = math.hypot(x - cx, y - cy)
            if dist <= radius and (nearest is None or dist < nearest[0]):
                nearest = (dist, cluster)
        weight = max(1e-6, conf ** power)
        if nearest is None:
            clusters.append({"sw": weight, "sx": x * weight,
                             "sy": y * weight, "sumconf": conf,
                             "cls": cls})
        else:
            cluster = nearest[1]
            cluster["sw"] += weight
            cluster["sx"] += x * weight
            cluster["sy"] += y * weight
            cluster["sumconf"] += conf
    for cluster in clusters:
        x = cluster["sx"] / cluster["sw"]
        y = cluster["sy"] / cluster["sw"]
        conf = min(1.0, cluster["sumconf"])
        untouched.append([cluster["cls"], conf,
                          x - 1.0, y - 1.0, x + 1.0, y + 1.0])
    return untouched


class AccelSolver:
    def __init__(self, params, start):
        sys.path.insert(0, REPO)
        from runtime import lie_viterbi as lv
        self.lv = lv
        self.p = dict(lv.DEFAULT_PARAMS)
        self.p.update(params)
        self.params = self.p
        self.origin = tuple(float(v) for v in start)
        self.bg_template = None
        self.bg_offset = (0.0, 0.0)
        self.full_sizes = []
        self.states = None
        self.history = []

    def _wrap_delta(self, delta, size):
        return (delta + size / 2.0) % size - size / 2.0

    def _current_grid(self, boxes):
        p = self.p
        w, h = float(p["W"]), float(p["H"])
        points = [((float(box[2]) + float(box[4])) / 2.0,
                   (float(box[3]) + float(box[5])) / 2.0)
                  for box in boxes if int(box[0]) == 2 and float(box[1]) >= float(p["bg_thr"])]
        if self.bg_template is None:
            self.bg_template = list(points)
        elif self.bg_template and points:
            ox, oy = self.bg_offset
            deltas = []
            for x, y in points:
                nearest = None
                for tx, ty in self.bg_template:
                    dx = self._wrap_delta(x - ((tx + ox) % w), w)
                    dy = self._wrap_delta(y - ((ty + oy) % h), h)
                    d = dx * dx + dy * dy
                    if nearest is None or d < nearest[0]:
                        nearest = (d, dx, dy)
                if nearest is not None:
                    deltas.append(nearest[1:])
            if deltas:
                deltas.sort(key=lambda item: item[0] * item[0] + item[1] * item[1])
                used = deltas[:max(1, int(len(deltas) * 0.7))]
                ox = (ox + self.lv.statistics.median(item[0] for item in used)) % w
                oy = (oy + self.lv.statistics.median(item[1] for item in used)) % h
                self.bg_offset = (ox, oy)
        ox, oy = self.bg_offset
        return [((tx + ox) % w, (ty + oy) % h) for tx, ty in (self.bg_template or [])]

    def _grid_distance(self, x, y, grid):
        p = self.p
        w, h = float(p["W"]), float(p["H"])
        return min((math.hypot(self._wrap_delta(x - gx, w), self._wrap_delta(y - gy, h))
                    for gx, gy in grid), default=1e9)

    def _candidates(self, boxes, grid):
        return self.lv.BackgroundGridBeamSolver._candidates(self, boxes, grid)

    def _penalties(self, candidates):
        p = self.p
        values = [float(p["wbg"]) * math.exp(-0.5 * (item[3] / float(p["bg_sigma"])) ** 2)
                  for item in candidates]
        base = min(values, default=0.0)
        return [value - base for value in values]

    def step(self, boxes):
        p = self.p
        cluster_radius = float(p.get("cluster_radius", 0.0))
        if cluster_radius > 0.0:
            boxes = cluster_boxes(boxes, cluster_radius,
                                  float(p.get("cluster_power", 1.0)))
        grid = self._current_grid(boxes)
        candidates = self._candidates(boxes, grid)
        penalties = self._penalties(candidates)
        alpha = float(p["alpha"])
        gain = float(p["gain"])
        beta = float(p["beta"])
        acc = float(p.get("acc", 0.0))
        acc_gain = float(p.get("acc_gain", 0.0))
        acc_decay = float(p.get("acc_decay", 0.9))
        score_decay = float(p.get("score_decay", 1.0))
        agg_penalty = p.get("agg_penalty")
        if self.states is None:
            initial = []
            for (x, y, conf, _), penalty in zip(candidates, penalties):
                if math.hypot(x - self.origin[0], y - self.origin[1]) > float(p["init"]):
                    continue
                initial.append((x, y, 0.0, 0.0, 0.0, 0.0,
                                float(p["wc"]) * conf - float(p["sw"]) * math.hypot(x - self.origin[0], y - self.origin[1]) - penalty, 0))
            if not initial:
                initial = [(self.origin[0], self.origin[1], 0.0, 0.0, 0.0, 0.0, 0.0, 0)]
            initial.sort(key=lambda s: -s[6])
            self.states = initial[:int(p["beam"])]
            self.lv.BackgroundGridBeamSolver._remember_full_sizes(self, boxes)
        else:
            nxt = []
            for x, y, vx, vy, ax, ay, score, age in self.states:
                score = score * score_decay
                px = x + alpha * vx + acc * ax
                py = y + alpha * vy + acc * ay
                valid = []
                for candidate, penalty in zip(candidates, penalties):
                    cx, cy, conf, _ = candidate
                    if (math.hypot(cx - x, cy - y) > float(p["maxjump"])
                            or math.hypot(cx - px, cy - py) > float(p["gate"])):
                        continue
                    valid.append((candidate, penalty))
                min_pen = min((item[1] for item in valid), default=0.0)
                for (cx, cy, conf, _), penalty in valid:
                    nx = px + gain * (cx - px)
                    ny = py + gain * (cy - py)
                    nvx = beta * vx + (1.0 - beta) * (cx - x)
                    nvy = beta * vy + (1.0 - beta) * (cy - y)
                    nax = acc_decay * ax + acc_gain * (nvx - vx)
                    nay = acc_decay * ay + acc_gain * (nvy - vy)
                    vchange = math.hypot(nvx - vx, nvy - vy)
                    nxt.append((nx, ny, nvx, nvy, nax, nay,
                                score + float(p["wc"]) * conf - float(p["wp"]) * math.hypot(cx - px, cy - py)
                                - float(p["ws"]) * math.hypot(cx - x, cy - y) - float(p["wv"]) * vchange
                                - (penalty - min_pen), 0))
                if agg_penalty is not None and len(valid) >= 2:
                    power = float(p.get("agg_power", 1.0))
                    bg_decay = float(p.get("agg_bg_decay", 5.0))
                    weighted = []
                    for (cx, cy, conf, _), penalty in valid:
                        weight = (max(1e-6, conf ** power)
                                  * math.exp(-penalty / bg_decay))
                        weighted.append((weight, cx, cy, conf, penalty))
                    total_weight = sum(item[0] for item in weighted)
                    cx = sum(item[0] * item[1] for item in weighted) / total_weight
                    cy = sum(item[0] * item[2] for item in weighted) / total_weight
                    conf = max(item[3] for item in weighted)
                    penalty = sum(item[0] * item[4] for item in weighted) / total_weight
                    nx = px + gain * (cx - px)
                    ny = py + gain * (cy - py)
                    nvx = beta * vx + (1.0 - beta) * (cx - x)
                    nvy = beta * vy + (1.0 - beta) * (cy - y)
                    nax = acc_decay * ax + acc_gain * (nvx - vx)
                    nay = acc_decay * ay + acc_gain * (nvy - vy)
                    vchange = math.hypot(nvx - vx, nvy - vy)
                    nxt.append((nx, ny, nvx, nvy, nax, nay,
                                score + float(p["wc"]) * conf
                                - float(p["wp"]) * math.hypot(cx - px, cy - py)
                                - float(p["ws"]) * math.hypot(cx - x, cy - y)
                                - float(p["wv"]) * vchange
                                - (penalty - min_pen)
                                - float(agg_penalty), 0))
                nxt.append((px, py, vx * float(p["regap"]), vy * float(p["regap"]),
                            ax * acc_decay, ay * acc_decay,
                            score - float(p["coast"]) - float(p["cross"]) * age, age + 1))
            nxt.sort(key=lambda s: -s[6])
            picked, seen = [], set()
            quantum = float(p["quant"])
            beam = int(p["beam"])
            for state in nxt:
                key = (int(state[0] // quantum), int(state[1] // quantum),
                       int(round(state[2] / 3.0)), int(round(state[3] / 3.0)), state[7] > 2)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(state)
                if len(picked) >= beam:
                    break
            if len(picked) < beam:
                for state in nxt:
                    if state not in picked:
                        picked.append(state)
                        if len(picked) >= beam:
                            break
            self.states = picked
        self.lv.BackgroundGridBeamSolver._remember_full_sizes(self, boxes)
        point = (float(self.states[0][0]), float(self.states[0][1]))
        self.history.append(point)
        return self.history


def evaluate_payload(payload, params):
    sol = AccelSolver(params, (375.0, 230.0))
    path = []
    for frame in payload["frames"]:
        sol.step(frame.get("boxes", []))
        path.append(sol.history[-1])
    gt = [f["gt"] for f in payload["frames"]]
    return sum(math.dist(a, b) <= 40.0 for a, b in zip(path, gt)) / len(gt)


def worker(batch):
    payload = json.load(open(CACHE, encoding="utf-8"))
    out = []
    for name, params in batch:
        hits = [(s["folder"], evaluate_payload(s, params)) for s in payload["sessions"]]
        out.append((name, params, hits))
    return out


def main():
    variants = [("linear", dict(BASE_PARAMS))]
    for acc in (0.5, 1.0, 2.0):
        for acc_gain in (0.05, 0.15, 0.3):
            for acc_decay in (0.75, 0.9, 1.0):
                params = dict(BASE_PARAMS)
                params.update(acc=acc, acc_gain=acc_gain, acc_decay=acc_decay)
                variants.append((f"acc={acc},gain={acc_gain},decay={acc_decay}", params))
    workers = 6
    batches = [variants[i::workers] for i in range(workers)]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(worker, batches):
            results.extend(chunk)
    results.sort(key=lambda item: (sum(h > 0.95 for _, h in item[2]),
                                   sum(h > 0.98 for _, h in item[2]),
                                   sum(h for _, h in item[2]) / len(item[2])), reverse=True)
    for name, params, hits in results[:20]:
        print("%-40s mean=%5.2f min=%5.2f >95=%2d >98=%2d" % (
            name, 100 * sum(h for _, h in hits) / len(hits), 100 * min(h for _, h in hits),
            sum(h > 0.95 for _, h in hits), sum(h > 0.98 for _, h in hits)))
        print("  " + " ".join("%.1f" % (100 * h) for _, h in hits))


if __name__ == "__main__":
    main()
