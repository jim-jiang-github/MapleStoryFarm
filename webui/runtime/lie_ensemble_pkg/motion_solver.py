# -*- coding: utf-8 -*-
"""Offline beam tracker with candidate-level temporal and grid-motion cues."""
from __future__ import annotations

import math
import statistics
import sys

from .global_v2_solver import GridFlowSolver  # noqa: E402
from .rotational_probe import BASE_PARAMS, cluster_boxes  # noqa: E402


class MotionSolver(GridFlowSolver):
    def _candidates_with_class(self, boxes, grid):
        p = self.p
        width, height = float(p["W"]), float(p["H"])
        full_width = full_height = 0.0
        if self.full_sizes:
            full_width = statistics.median(item[0] for item in self.full_sizes)
            full_height = statistics.median(item[1] for item in self.full_sizes)
        rows = []
        for box in boxes:
            cls = int(box[0])
            conf = float(box[1])
            include_class2 = bool(p.get("include_class2", False))
            class2_max = float(p.get("class2_conf_max", 0.5))
            eligible = cls in (0, 1) or (
                include_class2 and cls == 2 and conf < class2_max)
            if not eligible or conf < float(p["min_conf"]):
                continue
            x1, y1, x2, y2 = (float(value) for value in box[2:6])
            box_width, box_height = x2 - x1, y2 - y1
            x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if full_width > 0.0 and box_width < full_width * 0.94:
                if x1 <= 3.0:
                    x -= (full_width - box_width) / 2.0
                elif x2 >= width - 3.0:
                    x += (full_width - box_width) / 2.0
            if full_height > 0.0 and box_height < full_height * 0.94:
                if y1 <= 3.0:
                    y -= (full_height - box_height) / 2.0
                elif y2 >= height - 3.0:
                    y += (full_height - box_height) / 2.0
            rows.append((x, y, conf, self._grid_distance(x, y, grid), cls))
        rows.sort(key=lambda row: -row[2])
        limit = int(p["limit"])
        if include_class2:
            limit = max(limit, int(p.get("class2_limit", 40)))
        if limit > 0:
            rows = rows[:limit]
        dedup = float(p["dedup"])
        picked = []
        for row in rows:
            if any((row[0] - old[0]) ** 2 + (row[1] - old[1]) ** 2
                   < dedup * dedup for old in picked):
                continue
            picked.append(row)
        return picked

    @staticmethod
    def _nearest(candidate, observations, dx=0.0, dy=0.0, default=99.0):
        x, y = candidate[0], candidate[1]
        return min((math.hypot(x - ox - dx, y - oy - dy)
                    for ox, oy, _, _ in observations), default=default)

    @staticmethod
    def _angle_difference(first, second):
        return abs((second - first + math.pi) % (2.0 * math.pi) - math.pi)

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
        w_res = float(p.get("w_res", 0.0))
        res_sigma = float(p.get("res_sigma", 8.0))
        w_speed = float(p.get("w_speed", 0.0))
        speed_target = float(p.get("speed_target", 6.0))

        w_flow = float(p.get("w_flow", 0.0))
        flow_sigma = float(p.get("flow_sigma", 5.0))
        w_static = float(p.get("w_static", 0.0))
        static_sigma = float(p.get("static_sigma", 3.0))
        w_class1 = float(p.get("w_class1", 0.0))
        wc_class1 = float(p.get("wc_class1", wc))
        w_class2 = float(p.get("w_class2", 0.0))
        wc_class2 = float(p.get("wc_class2", wc))
        bg_class2_scale = float(p.get("bg_class2_scale", 1.0))
        w_low_speed = float(p.get("w_low_speed", 0.0))
        w_high_speed = float(p.get("w_high_speed", 0.0))
        min_step = float(p.get("min_step", 4.0))
        max_step = float(p.get("max_step", 14.0))
        w_turn = float(p.get("w_turn", 0.0))
        beta_angle = float(p.get("beta_angle", -1.0))
        conf_power = float(p.get("conf_power", 1.0))
        ambig_decay = float(p.get("ambig_decay", 0.0))
        ambig_ratio = float(p.get("ambig_ratio", 0.7))
        pred_quad = float(p.get("pred_quad", 0.0))
        pred_sigma = float(p.get("pred_sigma", 20.0))
        far_decay = float(p.get("far_decay", 0.0))
        ml_mix = float(p.get("ml_mix", 0.0))

        prev_off = (0.0, 0.0)
        previous_observations = []
        for frame in frames:
            boxes = frame.get("boxes", [])
            radius = float(p.get("cluster_radius", 0.0))
            if radius > 0.0:
                boxes = cluster_boxes(boxes, radius, float(p.get("cluster_power", 1.0)))
            grid = self._current_grid(boxes)
            candidates = self._candidates_with_class(boxes, grid)
            ml_scores = frame.get("ml_scores")
            if ml_scores and ml_mix != 0.0 and len(ml_scores) == len(candidates):
                candidates = [
                    (item[0], item[1], (1.0 - ml_mix) * item[2] + ml_mix * float(ml_score),
                     item[3], item[4])
                    for item, ml_score in zip(candidates, ml_scores)
                ]
            self.lv.BackgroundGridBeamSolver._remember_full_sizes(self, boxes)
            off = self.bg_offset
            doff = ((off[0] - prev_off[0] + 375.0) % 750.0 - 375.0,
                    (off[1] - prev_off[1] + 250.0) % 500.0 - 250.0)
            penalties = []
            bg_values = []
            for candidate in candidates:
                bg_values.append(float(p["wbg"]) * math.exp(
                    -0.5 * (candidate[3] / float(p["bg_sigma"])) ** 2))
            bg_base = min(bg_values, default=0.0)
            for candidate, grid_penalty in zip(candidates, bg_values):
                if candidate[4] == 2:
                    grid_penalty *= bg_class2_scale
                static_match = self._nearest(candidate, previous_observations)
                flow_match = self._nearest(candidate, previous_observations,
                                           doff[0], doff[1])
                flow_like = (math.exp(-0.5 * (flow_match / flow_sigma) ** 2)
                             * (1.0 - math.exp(-0.5 * (static_match / (2.0 * flow_sigma)) ** 2)))
                static_like = math.exp(-0.5 * (static_match / static_sigma) ** 2)
                if candidate[4] == 1:
                    class_cost = w_class1
                elif candidate[4] == 2:
                    class_cost = w_class2
                else:
                    class_cost = 0.0
                penalties.append(grid_penalty - bg_base + class_cost
                                 + w_flow * flow_like + w_static * static_like)
            previous_observations = [(item[0], item[1], item[2], item[4]) for item in candidates]
            prev_off = off
            top_conf = max((item[2] for item in candidates), default=0.0)
            ambiguous_count = sum(item[2] >= ambig_ratio * top_conf for item in candidates)
            ambiguity_weight = 1.0 / (1.0 + ambig_decay * max(0, ambiguous_count - 1))

            if not self.layers:
                layer = []
                for candidate, penalty in zip(candidates, penalties):
                    x, y, conf, _, cls = candidate
                    distance = math.hypot(x - self.origin[0], y - self.origin[1])
                    if distance > float(p["init"]):
                        continue
                    if cls == 1:
                        obs_weight = wc_class1
                    elif cls == 2:
                        obs_weight = wc_class2
                    else:
                        obs_weight = wc
                    layer.append((x, y, 0.0, 0.0, 0.0, 0.0,
                                  -obs_weight * (conf ** conf_power) * ambiguity_weight
                                  + sw * distance + penalty, -1))
                if not layer:
                    layer = [(self.origin[0], self.origin[1], 0.0, 0.0, 0.0, 0.0, 0.0, -1)]
                layer.sort(key=lambda state: state[6])
                self.layers.append(layer[:beam])
                continue

            previous_layer = self.layers[-1]
            next_layer = []
            for index, (x, y, vx, vy, ax, ay, score, age) in enumerate(previous_layer):
                px = x + alpha * vx + acc * ax
                py = y + alpha * vy + acc * ay
                previous_heading = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.5 else None
                for candidate, penalty in zip(candidates, penalties):
                    cx, cy, conf, _, cls = candidate
                    move = math.hypot(cx - x, cy - y)
                    prediction = math.hypot(cx - px, cy - py)
                    if move > maxjump or prediction > gate:
                        continue
                    nx = px + gain * (cx - px)
                    ny = py + gain * (cy - py)
                    previous_speed = math.hypot(vx, vy)
                    if beta_angle >= 0.0 and previous_speed > 0.25 and move > 0.1:
                        old_heading = math.atan2(vy, vx)
                        observed_heading = math.atan2(cy - y, cx - x)
                        new_speed = (beta * previous_speed
                                     + (1.0 - beta) * move)
                        heading_change = (1.0 - beta_angle) * (
                            (observed_heading - old_heading + math.pi)
                            % (2.0 * math.pi) - math.pi)
                        new_heading = old_heading + heading_change
                        nvx = new_speed * math.cos(new_heading)
                        nvy = new_speed * math.sin(new_heading)
                    else:
                        nvx = beta * vx + (1.0 - beta) * (cx - x)
                        nvy = beta * vy + (1.0 - beta) * (cy - y)
                    nax = acc_decay * ax + acc_gain * (nvx - vx)
                    nay = acc_decay * ay + acc_gain * (nvy - vy)
                    vchange = math.hypot(nvx - vx, nvy - vy)
                    residual = math.hypot(cx - x - doff[0], cy - y - doff[1])
                    flow_penalty = w_res * math.exp(-0.5 * (residual / res_sigma) ** 2)
                    speed = math.hypot(nvx, nvy)
                    speed_penalty = w_speed * abs(speed - speed_target)
                    step_penalty = (w_low_speed * max(0.0, min_step - move) ** 2
                                    + w_high_speed * max(0.0, move - max_step) ** 2)
                    turn_penalty = 0.0
                    if w_turn > 0.0 and previous_heading is not None and move > 0.1:
                        turn_penalty = w_turn * self._angle_difference(
                            previous_heading, math.atan2(cy - y, cx - x))
                    if cls == 1:
                        obs_weight = wc_class1
                    elif cls == 2:
                        obs_weight = wc_class2
                    else:
                        obs_weight = wc
                    observed_conf = (obs_weight * (conf ** conf_power) * ambiguity_weight
                                     * math.exp(-0.5 * far_decay
                                                * (prediction / pred_sigma) ** 2))
                    next_score = (score - observed_conf + wp * prediction
                                  + pred_quad * (prediction / pred_sigma) ** 2
                                  + ws * move + wv * vchange + penalty
                                  + flow_penalty + speed_penalty + step_penalty
                                  + turn_penalty)
                    next_layer.append((nx, ny, nvx, nvy, nax, nay,
                                       next_score, index))
                cvx, cvy = vx * regap, vy * regap
                next_layer.append((px, py, cvx, cvy, ax * acc_decay, ay * acc_decay,
                                   score + coast + cross * age
                                   + w_speed * abs(math.hypot(cvx, cvy) - speed_target), index))
            next_layer.sort(key=lambda state: state[6])
            picked, seen = [], set()
            for state in next_layer:
                key = (int(state[0] // quantum), int(state[1] // quantum),
                       int(round(state[2] / 3.0)), int(round(state[3] / 3.0)), state[7] < 0)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(state)
                if len(picked) >= beam:
                    break
            if len(picked) < beam:
                selected = {id(state) for state in picked}
                for state in next_layer:
                    if id(state) not in selected:
                        picked.append(state)
                        if len(picked) >= beam:
                            break
            self.layers.append(picked)

        best = min(enumerate(self.layers[-1]), key=lambda item: item[1][6])[0]
        output = []
        for layer in reversed(self.layers):
            state = layer[best]
            output.append((float(state[0]), float(state[1])))
            best = state[7]
        output.reverse()
        self.history = output
        return output


def eval_payload(payload, params):
    hits = []
    for session in payload["sessions"]:
        solver = MotionSolver(params, (375.0, 230.0))
        path = solver.solve(session["frames"])
        truth = [tuple(frame["gt"]) for frame in session["frames"]]
        accuracy = sum(math.dist(estimate, point) <= 40.0
                       for estimate, point in zip(path, truth)) / len(truth)
        hits.append((session["folder"], accuracy))
    return hits
