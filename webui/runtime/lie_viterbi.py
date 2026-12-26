# -*- coding: utf-8 -*-
"""测谎多候选连续轨迹跟踪器。

运行时和验证回放共用这里的增量求解器。默认算法把类别 2 的背景图形作为
滚动网格参考，在多候选轨迹上惩罚落在背景模板上的候选，再按运动连续性和
检测置信度保留一束最佳轨迹。无检测帧允许按当前速度滑行并衰减，因此不会
把单帧误检或背景闪现当成真实目标瞬间跳转。
"""
import math
import statistics

START = (375.0, 230.0)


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

LEGACY_PARAM_KEYS = {
    "w_conf", "w_dist", "max_jump", "start_w", "carry_k",
    "coast_conf", "w_persist", "persist_radius", "persist_window",
}

DEFAULT_PARAMS = {
    # 背景网格与 beam 跟踪参数。
    "beam": 128,
    "alpha": 0.65,
    "gain": 0.25,
    "beta": 0.95,
    "gate": 70.0,
    "maxjump": 60.0,
    "min_conf": 0.03,
    "limit": 24,
    "dedup": 6.0,
    "coast": 3.5,
    "cross": 1.5,
    "wc": 2.0,
    "wp": 0.005,
    "ws": 0.02,
    "wv": 0.3,
    "sw": 0.003,
    "init": 70.0,
    "regap": 0.98,
    "quant": 8.0,
    "wbg": 8.0,
    "bg_sigma": 20.0,
    "cluster_radius": 22.0,
    "W": 750.0,
    "H": 500.0,
    "bg_thr": 0.5,
    # 只有离连续轨迹足够近的检测才报告为当前帧命中；目标位置本身仍按轨迹更新。
    "selection_gate": 20.0,
    # 旧版 ViterbiSolver 的兼容参数。调用方显式传入这些键时沿用旧求解器。
    "w_conf": 50.0,
    "w_dist": 0.2,
    "max_jump": 35.0,
    "coast_conf": 0.02,
    "start_w": 0.05,
    "carry_k": 12,
    "w_persist": 0.0,
    "persist_radius": 20.0,
    "persist_window": 40,
}


def detections_for_frame(frame, params=None):
    """供旧版求解器使用：只保留主图形类别 0/1。"""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    rows = []
    for box in frame.get("boxes", []):
        cls = int(box[0])
        conf = float(box[1])
        if cls not in (0, 1) or conf < p["min_conf"]:
            continue
        rows.append(((float(box[2]) + float(box[4])) / 2.0,
                     (float(box[3]) + float(box[5])) / 2.0, conf))
    rows.sort(key=lambda row: -row[2])
    rows = rows[:p["limit"]]
    if not rows:
        rows = [(START[0], START[1], 0.0)]
    return rows


class ViterbiSolver:
    """旧版增量 Viterbi 求解器，保留给显式传入旧参数的调用方。"""

    def __init__(self, params=None, start=None):
        self.params = dict(DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.origin = tuple(float(value) for value in (start or START))
        self.layers = []
        self.parents = []
        self.carry = []
        self.history = []
        self.dp = None

    def step(self, frame):
        p = self.params
        dets = detections_for_frame(frame, p)
        recent = [point for entry in self.history[-int(p["persist_window"]):]
                  for point in entry]
        radius = float(p["persist_radius"])
        persist_values = []
        for x, y, _ in dets:
            count = sum(1 for hx, hy in recent
                        if math.hypot(x - hx, y - hy) <= radius)
            persist_values.append(count / max(1, p["persist_window"]))
        states = [(x, y, conf, False, pers)
                  for (x, y, conf), pers in zip(dets, persist_values)]
        states += [(x, y, p["coast_conf"], True, 0.0) for x, y in self.carry]
        self.history.append([(x, y) for x, y, _ in dets])
        self.layers.append(states)
        if len(self.layers) == 1:
            self.dp = [p["w_conf"] * (1.0 - conf)
                       + p["start_w"] * math.hypot(x - self.origin[0],
                                                   y - self.origin[1])
                       + p["w_persist"] * pers
                       for x, y, conf, _, pers in states]
            self.parents.append([])
        else:
            prev = self.layers[-2]
            ndp = []
            par = []
            for x, y, conf, _, pers in states:
                best = 1e18
                best_i = 0
                for i, (px, py, _, _, _) in enumerate(prev):
                    d = math.hypot(x - px, y - py)
                    if d > p["max_jump"]:
                        continue
                    value = self.dp[i] + p["w_dist"] * d
                    if value < best:
                        best = value
                        best_i = i
                ndp.append((best if best < 1e18 else 1e12)
                           + p["w_conf"] * (1.0 - conf)
                           + p["w_persist"] * pers
                           )
                par.append(best_i)
            self.dp = ndp
            self.parents.append(par)
        keep = sorted(range(len(self.dp)), key=lambda i: self.dp[i])[:p["carry_k"]]
        self.carry = [(self.layers[-1][i][0], self.layers[-1][i][1]) for i in keep]
        return self.latest()

    def latest(self):
        if not self.layers:
            return []
        idx = min(range(len(self.dp)), key=lambda i: self.dp[i])
        path = [None] * len(self.layers)
        path[-1] = self.layers[-1][idx]
        for t in range(len(self.layers) - 1, 0, -1):
            idx = self.parents[t][idx]
            path[t - 1] = self.layers[t - 1][idx]
        return [(float(state[0]), float(state[1])) for state in path]


class BackgroundGridBeamSolver:
    """带背景滚动网格抑制的在线 beam 跟踪器。

    背景图形在首帧建立相对模板，后续通过模板平移的中位位移估计整体滚动。
    主目标的状态维护位置、速度以及滑行年龄，每一步保留得分最高的一束状态。
    """

    def __init__(self, params=None, start=None):
        self.params = dict(DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.origin = tuple(float(value) for value in (start or START))
        self.bg_template = None
        self.bg_offset = (0.0, 0.0)
        self.full_sizes = []
        self.states = None
        self.frame_index = 0
        self.history = []
        self.prev_bg_offset = (0.0, 0.0)

    @staticmethod
    def _wrap_delta(delta, size):
        return (delta + size / 2.0) % size - size / 2.0

    def _current_grid(self, boxes):
        p = self.params
        width, height = float(p["W"]), float(p["H"])
        points = [((float(box[2]) + float(box[4])) / 2.0,
                   (float(box[3]) + float(box[5])) / 2.0)
                  for box in boxes
                  if int(box[0]) == 2 and float(box[1]) >= float(p["bg_thr"])]
        if self.bg_template is None and points:
            self.bg_template = list(points)
        elif self.bg_template and points:
            ox, oy = self.bg_offset
            deltas = []
            for x, y in points:
                nearest = None
                for tx, ty in self.bg_template:
                    dx = self._wrap_delta(x - ((tx + ox) % width), width)
                    dy = self._wrap_delta(y - ((ty + oy) % height), height)
                    distance = dx * dx + dy * dy
                    if nearest is None or distance < nearest[0]:
                        nearest = (distance, dx, dy)
                if nearest is not None:
                    deltas.append(nearest[1:])
            if deltas:
                deltas.sort(key=lambda item: item[0] * item[0] + item[1] * item[1])
                used = deltas[:max(1, int(len(deltas) * 0.7))]
                ox = (ox + statistics.median(item[0] for item in used)) % width
                oy = (oy + statistics.median(item[1] for item in used)) % height
                self.bg_offset = (ox, oy)
        ox, oy = self.bg_offset
        return [((tx + ox) % width, (ty + oy) % height)
                for tx, ty in (self.bg_template or [])]

    def _grid_distance(self, x, y, grid):
        p = self.params
        width, height = float(p["W"]), float(p["H"])
        return min((math.hypot(self._wrap_delta(x - gx, width),
                               self._wrap_delta(y - gy, height))
                    for gx, gy in grid), default=1e9)

    def _candidates(self, boxes, grid):
        p = self.params
        width, height = float(p["W"]), float(p["H"])
        full_width = full_height = 0.0
        if self.full_sizes:
            full_width = statistics.median(item[0] for item in self.full_sizes)
            full_height = statistics.median(item[1] for item in self.full_sizes)
        rows = []
        for box in boxes:
            cls = int(box[0])
            conf = float(box[1])
            if cls not in (0, 1) or conf < float(p["min_conf"]):
                continue
            x1, y1, x2, y2 = (float(value) for value in box[2:6])
            box_width, box_height = x2 - x1, y2 - y1
            x, y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            # 边缘截断框的中心会向内偏移，用最近完整主图形框补偿半框尺寸。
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
            rows.append((x, y, conf, self._grid_distance(x, y, grid)))
        rows.sort(key=lambda row: -row[2])
        limit = int(p["limit"])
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

    def _penalties(self, candidates):
        p = self.params
        values = [float(p["wbg"])
                  * math.exp(-0.5 * (item[3] / float(p["bg_sigma"])) ** 2)
                  for item in candidates]
        baseline = min(values, default=0.0)
        return [value - baseline for value in values]

    def _remember_full_sizes(self, boxes):
        p = self.params
        width, height = float(p["W"]), float(p["H"])
        for box in boxes:
            if (int(box[0]) in (0, 1)
                    and float(box[2]) > 3.0 and float(box[3]) > 3.0
                    and float(box[4]) < width - 3.0
                    and float(box[5]) < height - 3.0):
                self.full_sizes.append((float(box[4]) - float(box[2]),
                                        float(box[5]) - float(box[3])))
        self.full_sizes = self.full_sizes[-120:]

    def step(self, boxes):
        p = self.params
        boxes = cluster_boxes(boxes, float(p.get("cluster_radius", 0.0)),
                              1.0)
        grid = self._current_grid(boxes)
        candidates = self._candidates(boxes, grid)
        penalties = self._penalties(candidates)
        bg_off = self.bg_offset
        doff = ((bg_off[0] - self.prev_bg_offset[0] + 375.0) % 750.0 - 375.0,
                (bg_off[1] - self.prev_bg_offset[1] + 250.0) % 500.0 - 250.0)
        self.prev_bg_offset = bg_off
        w_res = float(p.get("w_res", 0.0))
        res_sigma = float(p.get("res_sigma", 12.0))
        if self.states is None:
            initial = []
            for (x, y, conf, _bg_dist), penalty in zip(candidates, penalties):
                distance = math.hypot(x - self.origin[0], y - self.origin[1])
                if distance > float(p["init"]):
                    continue
                initial.append((x, y, 0.0, 0.0,
                                float(p["wc"]) * conf
                                - float(p["sw"]) * distance - penalty, 0))
            if not initial:
                initial = [(self.origin[0], self.origin[1], 0.0, 0.0, 0.0, 0)]
            initial.sort(key=lambda state: -state[4])
            self.states = initial[:int(p["beam"])]
            # 与已通过完整验证的原型回放保持同样的首帧框尺寸缓存。
            self._remember_full_sizes(boxes)
        else:
            next_states = []
            for x, y, vx, vy, score, age in self.states:
                predicted_x = x + float(p["alpha"]) * vx
                predicted_y = y + float(p["alpha"]) * vy
                coasting = age > 0
                state_gate = float(p.get("coast_gate", p["gate"])) if coasting else float(p["gate"])
                state_maxjump = float(p.get("coast_maxjump", p["maxjump"])) if coasting else float(p["maxjump"])
                conf_cap = float(p.get("coast_conf_cap", 1.0)) if coasting else 1.0
                valid = []
                for candidate, penalty in zip(candidates, penalties):
                    cx, cy, conf, _bg_dist = candidate
                    if coasting and conf < float(p.get("coast_min_conf", 0.0)):
                        continue
                    conf = min(conf, conf_cap)
                    move_distance = math.hypot(cx - x, cy - y)
                    prediction_distance = math.hypot(cx - predicted_x,
                                                     cy - predicted_y)
                    if (move_distance > state_maxjump
                            or prediction_distance > state_gate):
                        continue
                    valid.append((candidate, penalty, move_distance,
                                  prediction_distance))
                min_penalty = min((item[1] for item in valid), default=0.0)
                for candidate, penalty, move_distance, prediction_distance in valid:
                    cx, cy, conf, _bg_dist = candidate
                    nx = predicted_x + float(p["gain"]) * (cx - predicted_x)
                    ny = predicted_y + float(p["gain"]) * (cy - predicted_y)
                    nvx = (float(p["beta"]) * vx
                           + (1.0 - float(p["beta"])) * (cx - x))
                    nvy = (float(p["beta"]) * vy
                           + (1.0 - float(p["beta"])) * (cy - y))
                    velocity_change = math.hypot(nvx - vx, nvy - vy)
                    residual = (math.hypot(cx - x - doff[0], cy - y - doff[1])
                                if w_res > 0.0 else 0.0)
                    flow_pen = (w_res * math.exp(-0.5 * (residual / res_sigma) ** 2)
                                if w_res > 0.0 else 0.0)
                    next_states.append((
                        nx, ny, nvx, nvy,
                        score + float(p["wc"]) * conf
                        - float(p["wp"]) * prediction_distance
                        - float(p["ws"]) * move_distance
                        - float(p["wv"]) * velocity_change
                        - (penalty - min_penalty) - flow_pen,
                        0,
                    ))
                next_states.append((
                    predicted_x, predicted_y,
                    vx * float(p["regap"]), vy * float(p["regap"]),
                    score - float(p["coast"]) - float(p["cross"]) * age,
                    age + 1,
                ))
            next_states.sort(key=lambda state: -state[4])
            picked = []
            seen = set()
            quantum = float(p["quant"])
            beam = int(p["beam"])
            for state in next_states:
                key = (int(state[0] // quantum), int(state[1] // quantum),
                       int(round(state[2] / 3.0)), int(round(state[3] / 3.0)),
                       state[5] > 2)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(state)
                if len(picked) >= beam:
                    break
            if len(picked) < beam:
                for state in next_states:
                    if state not in picked:
                        picked.append(state)
                    if len(picked) >= beam:
                        break
            self.states = picked
        self._remember_full_sizes(boxes)
        self.frame_index += 1
        best = self.states[0]
        point = (float(best[0]), float(best[1]))
        self.history.append(point)
        return self.history

    def latest(self):
        return list(self.history)


def solve_session(session, params=None, start=None):
    """旧版批量接口，保留给依赖显式 Viterbi 参数的现有测试/工具。"""
    solver = ViterbiSolver(params, start)
    for frame in session.get("frames", []):
        solver.step(frame)
    return solver.latest()


class StreamViterbiSelector:
    """在线选择连续目标；默认使用背景网格辅助的 beam 跟踪器。"""

    def __init__(self, start=None, params=None):
        self.params = dict(params or {})
        self.start = tuple(float(value) for value in (start or START))
        self.target = self.start
        self.frames = []
        self._legacy = bool(LEGACY_PARAM_KEYS.intersection(self.params))
        if self._legacy:
            merged = dict(DEFAULT_PARAMS)
            merged.update(self.params)
            self.solver = ViterbiSolver(merged, self.start)
            self._beam = None
        else:
            merged = dict(DEFAULT_PARAMS)
            merged.update(self.params)
            self.solver = None
            self._beam = BackgroundGridBeamSolver(merged, self.start)

    @staticmethod
    def _box(det):
        x, y, width, height, conf, cls = det[:6]
        return [int(cls), max(0.0, min(1.0, float(conf))),
                float(x) - float(width) / 2.0,
                float(y) - float(height) / 2.0,
                float(x) + float(width) / 2.0,
                float(y) + float(height) / 2.0]

    def update(self, dets):
        boxes = [self._box(det) for det in dets
                 if int(det[5]) in (0, 1, 2)]
        if self._legacy:
            main_boxes = [box for box in boxes if int(box[0]) in (0, 1)]
            if not main_boxes:
                x, y = self.target
                main_boxes = [[0, 0.011, x - 1.0, y - 1.0,
                               x + 1.0, y + 1.0]]
            frame = {"boxes": main_boxes}
            self.frames.append(frame)
            path = self.solver.step(frame)
        else:
            frame = {"boxes": boxes}
            self.frames.append(frame)
            path = self._beam.step(boxes)
        if not path:
            return None
        self.target = (float(path[-1][0]), float(path[-1][1]))
        candidates = [det for det in dets if int(det[5]) in (0, 1)]
        if not candidates:
            return None
        selected = min(candidates,
                       key=lambda det: (math.hypot(
                           float(det[0]) - self.target[0],
                           float(det[1]) - self.target[1]),
                           -float(det[4])))
        gate = float(self.params.get("selection_gate",
                                     DEFAULT_PARAMS["selection_gate"]))
        if math.hypot(float(selected[0]) - self.target[0],
                      float(selected[1]) - self.target[1]) > gate:
            return None
        return selected


def boxes_to_dets(boxes):
    """Convert cached validation boxes to the live detector tuple format."""
    dets = []
    for index, box in enumerate(boxes):
        cls, conf = int(box[0]), float(box[1])
        x1, y1, x2, y2 = (float(value) for value in box[2:6])
        dets.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                     x2 - x1, y2 - y1, conf, cls, 0.0, 0.0, index))
    return dets


def track_session(session, start=None, params=None):
    """用与实时流程相同的增量跟踪器回放验证集，返回每帧跟踪目标。"""
    if session.get("use_ensemble_tracker") and params is None:
        from runtime.lie_ensemble_pkg import track_session as track_ensemble

        origin = tuple(float(value) for value in (start or START))
        return track_ensemble(session, origin)
    selector = StreamViterbiSelector(start=start, params=params)
    path = []
    for frame in session.get("frames", []):
        selector.update(boxes_to_dets(frame.get("boxes", [])))
        path.append((float(selector.target[0]), float(selector.target[1])))
    return path
