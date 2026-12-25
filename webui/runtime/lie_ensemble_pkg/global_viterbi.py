# -*- coding: utf-8 -*-
"""Offline beam Viterbi smoother on cached detections, no manual labels used."""
from __future__ import annotations

import math
import sys

from .rotational_probe import AccelSolver, BASE_PARAMS, cluster_boxes  # noqa: E402


class GlobalSolver(AccelSolver):
    def __init__(self, params, start):
        super().__init__(params, start)
        self.layers = []

    def _transitions(self, boxes):
        p = self.p
        radius = float(p.get("cluster_radius", 0.0))
        if radius > 0.0:
            boxes = cluster_boxes(boxes, radius, float(p.get("cluster_power", 1.0)))
        grid = self._current_grid(boxes)
        candidates = self._candidates(boxes, grid)
        penalties = self._penalties(candidates)
        self.lv.BackgroundGridBeamSolver._remember_full_sizes(self, boxes)
        return candidates, penalties

    def solve(self, frames):
        p = self.p
        beam = int(p["beam"])
        quantum = float(p["quant"])
        alpha, gain, beta = float(p["alpha"]), float(p["gain"]), float(p["beta"])
        wc, wp, ws, wv = float(p["wc"]), float(p["wp"]), float(p["ws"]), float(p["wv"])
        coast, cross, regap = float(p["coast"]), float(p["cross"]), float(p["regap"])
        gate, maxjump = float(p["gate"]), float(p["maxjump"])
        sw = float(p["sw"])
        acc = float(p.get("acc", 0.0))
        acc_gain = float(p.get("acc_gain", 0.0))
        acc_decay = float(p.get("acc_decay", 0.9))
        coast_gain = float(p.get("coast_gain", 0.0))
        for frame in frames:
            boxes = frame.get("boxes", [])
            candidates, penalties = self._transitions(boxes)
            if not self.layers:
                layer = []
                for (x, y, conf, _), penalty in zip(candidates, penalties):
                    d0 = math.hypot(x - self.origin[0], y - self.origin[1])
                    if d0 > float(p["init"]):
                        continue
                    layer.append((x, y, 0.0, 0.0, 0.0, 0.0,
                                  -wc * conf + sw * d0 + penalty, -1))
                if not layer:
                    layer = [(self.origin[0], self.origin[1], 0.0, 0.0, 0.0, 0.0, 0.0, -1)]
                layer.sort(key=lambda s: s[6])
                self.layers.append(layer[:beam])
                continue
            prev = self.layers[-1]
            nxt = []
            for idx, (x, y, vx, vy, ax, ay, score, age) in enumerate(prev):
                px = x + alpha * vx + acc * ax
                py = y + alpha * vy + acc * ay
                for (cx, cy, conf, _), penalty in zip(candidates, penalties):
                    if math.hypot(cx - x, cy - y) > maxjump or math.hypot(cx - px, cy - py) > gate:
                        continue
                    nx = px + gain * (cx - px)
                    ny = py + gain * (cy - py)
                    nvx = beta * vx + (1.0 - beta) * (cx - x)
                    nvy = beta * vy + (1.0 - beta) * (cy - y)
                    nax = acc_decay * ax + acc_gain * (nvx - vx)
                    nay = acc_decay * ay + acc_gain * (nvy - vy)
                    vchange = math.hypot(nvx - vx, nvy - vy)
                    ns = (score - wc * conf + wp * math.hypot(cx - px, cy - py)
                          + ws * math.hypot(cx - x, cy - y) + wv * vchange + penalty)
                    nxt.append((nx, ny, nvx, nvy, nax, nay, ns, idx))
                ncx = px + coast_gain * vx
                ncy = py + coast_gain * vy
                nxt.append((px, py, vx * regap, vy * regap, ax * acc_decay, ay * acc_decay,
                            score + coast + cross * age, idx))
            nxt.sort(key=lambda s: s[6])
            picked, seen = [], set()
            for state in nxt:
                key = (int(state[0] // quantum), int(state[1] // quantum),
                       int(round(state[2] / 3.0)), int(round(state[3] / 3.0)), state[7] < 0)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(state)
                if len(picked) >= beam:
                    break
            if len(picked) < beam:
                picked_set = set(id(s) for s in picked)
                for state in nxt:
                    if id(state) not in picked_set:
                        picked.append(state)
                        if len(picked) >= beam:
                            break
            self.layers.append(picked)
        best = min(enumerate(self.layers[-1]), key=lambda item: item[1][6])[0]
        out = []
        for layer in reversed(self.layers):
            state = layer[best]
            out.append((float(state[0]), float(state[1])))
            best = state[7]
        out.reverse()
        self.history = out
        return out


def eval_payload(payload, params):
    hits = []
    for session in payload["sessions"]:
        sol = GlobalSolver(params, (375.0, 230.0))
        path = sol.solve(session["frames"])
        gt = [tuple(f["gt"]) for f in session["frames"]]
        hits.append((session["folder"], sum(math.dist(a, b) <= 40.0 for a, b in zip(path, gt)) / len(gt)))
    return hits
