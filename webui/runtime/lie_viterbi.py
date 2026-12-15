# -*- coding: utf-8 -*-
"""多候选连续轨迹跟踪器。

每帧保留多个 YOLO 候选，并用动态规划选择最连续路径。无检测帧使用低置信
滑行候选，单帧位移受限，因此比逐帧选择最高置信候选更稳定。离线回放和实时
跟踪使用同一套增量求解器：实时模式保留整局历史，每帧只新增一层并回溯当前
最优路径，不再用固定窗口截断早期轨迹。
"""
import math

START = (375.0, 230.0)

DEFAULT_PARAMS = {
    "min_conf": 0.01,
    "limit": 8,
    "w_conf": 50.0,
    "w_dist": 0.2,
    "max_jump": 35.0,
    "coast_conf": 0.02,
    "start_w": 0.05,
    "carry_k": 12,
}


def detections_for_frame(frame, params=None):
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
    """增量式多候选轨迹求解器，保留从开局到当前帧的完整历史。"""

    def __init__(self, params=None, start=None):
        self.params = dict(DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.origin = tuple(float(value) for value in (start or START))
        self.layers = []
        self.parents = []
        self.carry = []
        self.dp = None

    def step(self, frame):
        p = self.params
        states = [(x, y, conf, False)
                  for x, y, conf in detections_for_frame(frame, p)]
        states += [(x, y, p["coast_conf"], True) for x, y in self.carry]
        self.layers.append(states)
        if len(self.layers) == 1:
            self.dp = [p["w_conf"] * (1.0 - conf)
                       + p["start_w"] * math.hypot(x - self.origin[0],
                                                   y - self.origin[1])
                       for x, y, conf, _ in states]
            self.parents.append([])
        else:
            prev = self.layers[-2]
            ndp = []
            par = []
            for x, y, conf, _ in states:
                best = 1e18
                best_i = 0
                for i, (px, py, _, _) in enumerate(prev):
                    d = math.hypot(x - px, y - py)
                    if d > p["max_jump"]:
                        continue
                    value = self.dp[i] + p["w_dist"] * d
                    if value < best:
                        best = value
                        best_i = i
                ndp.append((best if best < 1e18 else 1e12)
                           + p["w_conf"] * (1.0 - conf))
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


def solve_session(session, params=None, start=None):
    solver = ViterbiSolver(params, start)
    for frame in session.get("frames", []):
        solver.step(frame)
    return solver.latest()


class StreamViterbiSelector:
    """Select the live detection that belongs to the continuous target path."""

    def __init__(self, start=None, params=None):
        self.params = dict(params or {})
        self.start = tuple(float(value) for value in (start or START))
        self.target = self.start
        self.frames = []
        self.solver = ViterbiSolver(self.params, self.start)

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
                 if int(det[5]) in (0, 1)]
        if not boxes:
            x, y = self.target
            boxes = [[0, 0.011, x - 1.0, y - 1.0, x + 1.0, y + 1.0]]
        frame = {"boxes": boxes}
        self.frames.append(frame)
        path = self.solver.step(frame)
        if not path:
            return None
        self.target = path[-1]
        candidates = [det for det in dets if int(det[5]) in (0, 1)]
        if not candidates:
            return None
        return min(candidates,
                   key=lambda det: (math.hypot(
                       float(det[0]) - self.target[0],
                       float(det[1]) - self.target[1]),
                       -float(det[4])))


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
    """Replay a validation session through the exact live target selector."""
    selector = StreamViterbiSelector(start=start, params=params)
    path = []
    for frame in session.get("frames", []):
        selected = selector.update(boxes_to_dets(frame.get("boxes", [])))
        if selected is None:
            path.append((float(selector.target[0]), float(selector.target[1])))
        else:
            path.append((float(selected[0]), float(selected[1])))
    return path