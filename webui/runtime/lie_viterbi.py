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
        bw = max(1.0, float(box[4]) - float(box[2]))
        bh = max(1.0, float(box[5]) - float(box[3]))
        rows.append((x, y, float(box[1]), int(box[0]), bw, bh))
    rows.sort(key=lambda row: -row[2])
    clusters = []
    for x, y, conf, cls, bw, bh in rows:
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
                             "sww": bw * weight, "swh": bh * weight,
                             "cls": cls})
        else:
            cluster = nearest[1]
            cluster["sw"] += weight
            cluster["sx"] += x * weight
            cluster["sy"] += y * weight
            cluster["sumconf"] += conf
            cluster["sww"] += bw * weight
            cluster["swh"] += bh * weight
    for cluster in clusters:
        x = cluster["sx"] / cluster["sw"]
        y = cluster["sy"] / cluster["sw"]
        conf = min(1.0, cluster["sumconf"])
        bw = cluster["sww"] / cluster["sw"]
        bh = cluster["swh"] / cluster["sw"]
        untouched.append([cluster["cls"], conf,
                          x - bw / 2.0, y - bh / 2.0,
                          x + bw / 2.0, y + bh / 2.0])
    return untouched


def _fit_rigid(prev_points, cur_points, prior=(1.0, 0.0, 0.0, 0.0),
               radius=25.0, iterations=3):
    """Fit the small frame-to-frame rigid background motion.

    Background shapes keep their relative positions while the whole canvas
    rotates and translates. The returned ``(c, s, tx, ty)`` maps points from
    the previous frame to the current frame. Nearest-neighbour matching is
    seeded by the previous transform, which avoids correspondence jumps.
    """
    if len(prev_points) < 4 or len(cur_points) < 4:
        return None
    c0, s0, tx0, ty0 = prior
    for _ in range(max(1, int(iterations))):
        pairs = []
        for x, y in prev_points:
            px = c0 * x - s0 * y + tx0
            py = s0 * x + c0 * y + ty0
            q = min(cur_points,
                    key=lambda z: (px - z[0]) ** 2 + (py - z[1]) ** 2)
            if math.hypot(px - q[0], py - q[1]) <= float(radius):
                pairs.append(((x, y), q))
        if len(pairs) < 4:
            return None
        ma_x = sum(p[0] for p, _ in pairs) / len(pairs)
        ma_y = sum(p[1] for p, _ in pairs) / len(pairs)
        mb_x = sum(q[0] for _, q in pairs) / len(pairs)
        mb_y = sum(q[1] for _, q in pairs) / len(pairs)
        num = sum((p[0] - ma_x) * (q[1] - mb_y)
                  - (p[1] - ma_y) * (q[0] - mb_x) for p, q in pairs)
        den = sum((p[0] - ma_x) * (q[0] - mb_x)
                  + (p[1] - ma_y) * (q[1] - mb_y) for p, q in pairs)
        angle = math.atan2(num, den)
        c0, s0 = math.cos(angle), math.sin(angle)
        tx0 = mb_x - (c0 * ma_x - s0 * ma_y)
        ty0 = mb_y - (s0 * ma_x + c0 * ma_y)
    return c0, s0, tx0, ty0

LEGACY_PARAM_KEYS = {
    "w_conf", "w_dist", "max_jump", "start_w", "carry_k",
    "coast_conf", "w_persist", "persist_radius", "persist_window",
}

DEFAULT_PARAMS = {
    # 背景网格与 beam 跟踪参数。
    "beam": 128,
    "alpha": 0.65,
    "gain": 0.15,
    # On a confident detection that is far from the prediction (for example
    # when a constant-speed target turns), converge faster without changing
    # the smoothing of normal frame-to-frame movement.
    "adaptive_gain": 0.0,
    "adaptive_gain_start": 5.0,
    "adaptive_gain_ramp": 20.0,
    "adaptive_gain_max": 0.65,
    "beta": 0.85,
    "gate": 70.0,
    "maxjump": 60.0,
    "min_conf": 0.005,
    "limit": 24,
    "dedup": 10.0,
    "coast": 1.6,
    "cross": 0.7,
    "wc": 2.0,
    "wp": 0.005,
    "ws": 0.02,
    "wv": 0.3,
    # Optional extra penalty for far association jumps. Kept at zero unless
    # explicitly tuned; the live/validation profile enables it with tuned values.
    "w_jump": 0.0,
    "w_jump_coast": 1.0,
    "w_jump_move": 0.0,
    # A sustained, confident detection should be able to correct a stale
    # coasting track after a turn; weak false detections keep the full jump
    # penalty so they cannot pull the trajectory off course.
    "jump_conf_relief": 0.0,
    "jump_free": 3.0,
    "coast_gate_step": 0.0,
    "coast_move_step": 0.0,
    "rigid_mix": 0.0,
    "rigid_radius": 25.0,
    "birth_penalty": 0.0,
    "birth_conf": 0.4,
    "birth_sep": 10.0,
    "low_conf_thr": 0.0,
    "low_conf_radius": 0.0,
    "low_conf_move": 0.0,
    "commit_gate": 100.0,
    "commit_gate_step": 0.0,
    "commit_gate_max": 101.0,
    # A measured global-best state may release an unsupported committed
    # trajectory after the committed output has coasted for several frames.
    # Requiring a fresh measurement on the challenger keeps no-detection
    # ambiguity on the committed path.
    "commit_release_age": 0,
    "commit_release_gap": 0.0,
    # Independently confirmed candidate trajectories. A single distant box is
    # never enough to replace the online track: it must form a motion-consistent
    # track over several frames before it is promoted into the beam.
    "tentative_min_hits": 0,
    "tentative_max_misses": 3,
    "tentative_max_age": 14,
    "tentative_gate": 42.0,
    "tentative_sep": 45.0,
    "tentative_conf": 0.005,
    "tentative_min_conf_sum": 0.0,
    "tentative_min_bg": 0.0,
    "tentative_max_mean_resid": 30.0,
    "tentative_bonus": 5.0,
    "tentative_pool": 24,
    "tentative_main_radius": 24.0,
    "tentative_main_conf": 0.2,
    "tentative_clear_conf": 0.5,
    "tentative_weak_support_conf": 0.15,
    "tentative_unsupported_frames": 5,
    "tentative_unsupported_max": 20,
    "tentative_strong_unsupported_frames": 3,
    "tentative_strong_conf_sum": 1.0,
    "tentative_strong_mean_conf": 0.0,
    "tentative_strong_min_bg": 60.0,
    "tentative_early_conf_sum": 4.0,
    "tentative_early_mean_conf": 0.6,
    "tentative_early_min_bg": 65.0,
    "tentative_early_margin": 0.1,
    "tentative_urgent_conf_sum": 2.5,
    "tentative_urgent_mean_conf": 0.6,
    "tentative_urgent_min_bg": 80.0,
    "tentative_fast_hits": 0,
    "tentative_fast_conf_sum": 1.0,
    "tentative_fast_mean_conf": 0.5,
    "tentative_fast_min_bg": 30.0,
    "tentative_fast_top_age": 2,
    "tentative_fast_support_conf": 0.6,
    "tentative_fast_support_bg": 20.0,
    "tentative_fast_bg_gap": 15.0,
    "tentative_reset_commit": True,
    "sw": 0.003,
    "init": 70.0,
    "regap": 0.92,
    "quant": 8.0,
    "wbg": 8.0,
    "bg_sigma": 10.0,
    "cluster_radius": 16.0,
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
        self.prev_bg_points = []
        self.rigid_tf = (1.0, 0.0, 0.0, 0.0)
        self.rigid_valid = False
        self._last_sizes = []
        self.commit_state = None
        self.commit_miss = 0
        self.tentative_tracks = []
        self.main_unsupported_frames = 0

    def _update_tentative_tracks(self, candidates, penalties):
        """Grow independent candidate tracks and return confirmed ones.

        Candidates near the committed output belong to the main association
        problem and are intentionally excluded here. The tentative pool only
        answers whether a genuinely separate, temporally stable trajectory has
        appeared, which is the online equivalent of a cautious recapture.
        """
        p = self.params
        min_hits = int(p.get("tentative_min_hits", 0))
        if min_hits <= 0 or not candidates:
            self.tentative_tracks = []
            return []
        main = self.commit_state if self.commit_state is not None else self.states[0]
        main_x, main_y = float(main[0]), float(main[1])
        main_radius = float(p.get("tentative_main_radius", 24.0))
        support_rows = [
            (conf, bg_dist) for cx, cy, conf, bg_dist in candidates
            if math.hypot(cx - main_x, cy - main_y) <= main_radius
        ]
        support_conf, support_bg = max(support_rows, default=(0.0, 0.0),
                                       key=lambda row: row[0])
        keep_background_anchor = (
            int(p.get("tentative_fast_hits", 0)) > 0
            and support_conf >= float(p.get("tentative_fast_support_conf", 0.6))
            and support_bg <= float(p.get("tentative_fast_support_bg", 20.0))
        )
        if (support_conf >= float(p.get("tentative_clear_conf", 0.5))
                and not keep_background_anchor):
            self.tentative_tracks = []
            self.main_unsupported_frames = 0
            return []
        if support_conf < float(p.get("tentative_weak_support_conf", 0.15)):
            self.main_unsupported_frames += 1
        else:
            self.main_unsupported_frames = 0
        separation = float(p.get("tentative_sep", 45.0))
        min_conf = float(p.get("tentative_conf", 0.005))
        gate = float(p.get("tentative_gate", 42.0))

        eligible = []
        for index, (candidate, penalty) in enumerate(
                zip(candidates, penalties)):
            cx, cy, conf, bg_dist = candidate
            if conf < min_conf:
                continue
            item = (index, cx, cy, conf, bg_dist, penalty)
            eligible.append(item)

        pairs = []
        for track_index, track in enumerate(self.tentative_tracks):
            pred_x = track["x"] + track["vx"]
            pred_y = track["y"] + track["vy"]
            for item_index, (_, cx, cy, conf, bg_dist, penalty) in enumerate(eligible):
                residual = math.hypot(cx - pred_x, cy - pred_y)
                if residual <= gate:
                    pairs.append((residual - 2.0 * conf + 0.15 * penalty,
                                  track_index, item_index,
                                  residual, cx, cy, conf, bg_dist))
        pairs.sort(key=lambda row: row[0])
        used_tracks = set()
        used_items = set()
        for _, track_index, item_index, residual, cx, cy, conf, bg_dist in pairs:
            if track_index in used_tracks or item_index in used_items:
                continue
            used_tracks.add(track_index)
            used_items.add(item_index)
            track = self.tentative_tracks[track_index]
            dx, dy = cx - track["x"], cy - track["y"]
            track["vx"] = 0.65 * track["vx"] + 0.35 * dx
            track["vy"] = 0.65 * track["vy"] + 0.35 * dy
            track["x"], track["y"] = cx, cy
            track["hits"] += 1
            track["age"] += 1
            track["misses"] = 0
            track["fresh"] = True
            track["conf_sum"] += conf
            track["bg_sum"] += bg_dist
            track["resid_sum"] += residual

        max_misses = int(p.get("tentative_max_misses", 3))
        max_age = int(p.get("tentative_max_age", 14))
        kept = []
        for index, track in enumerate(self.tentative_tracks):
            if index not in used_tracks:
                track["age"] += 1
                track["misses"] += 1
                track["fresh"] = False
                track["vx"] *= 0.85
                track["vy"] *= 0.85
                track["x"] += track["vx"]
                track["y"] += track["vy"]
            if track["misses"] <= max_misses and track["age"] <= max_age:
                kept.append(track)

        for item_index, (_, cx, cy, conf, bg_dist, penalty) in enumerate(eligible):
            if item_index in used_items:
                continue
            kept.append({
                "x": cx, "y": cy, "vx": 0.0, "vy": 0.0,
                "hits": 1, "age": 0, "misses": 0, "fresh": True,
                "conf_sum": conf, "bg_sum": bg_dist,
                "resid_sum": 0.0,
            })
        pool = int(p.get("tentative_pool", 24))
        kept.sort(key=lambda track: (
            -track["fresh"], -track["hits"], -track["conf_sum"],
            track["misses"], -track["x"]), reverse=False)
        self.tentative_tracks = kept[:max(1, pool)]

        min_conf_sum = float(p.get("tentative_min_conf_sum", 0.0))
        min_bg = float(p.get("tentative_min_bg", 0.0))
        max_resid = float(p.get("tentative_max_mean_resid", 30.0))
        strong_conf_sum = float(p.get("tentative_strong_conf_sum", 1.0))
        strong_mean_conf = float(p.get("tentative_strong_mean_conf", 0.0))
        strong_min_bg = float(p.get("tentative_strong_min_bg", 60.0))
        early_conf_sum = float(p.get("tentative_early_conf_sum", 4.0))
        early_mean_conf = float(p.get("tentative_early_mean_conf", 0.6))
        early_min_bg = float(p.get("tentative_early_min_bg", 65.0))
        early_margin = float(p.get("tentative_early_margin", 0.1))
        urgent_conf_sum = float(p.get("tentative_urgent_conf_sum", 2.5))
        urgent_mean_conf = float(p.get("tentative_urgent_mean_conf", 0.6))
        urgent_min_bg = float(p.get("tentative_urgent_min_bg", 80.0))
        fast_hits = int(p.get("tentative_fast_hits", 0))
        fast_conf_sum = float(p.get("tentative_fast_conf_sum", 1.0))
        fast_mean_conf = float(p.get("tentative_fast_mean_conf", 0.5))
        fast_min_bg = float(p.get("tentative_fast_min_bg", 30.0))
        fast_top_age = int(p.get("tentative_fast_top_age", 2))
        fast_support_conf = float(p.get("tentative_fast_support_conf", 0.6))
        fast_support_bg = float(p.get("tentative_fast_support_bg", 20.0))
        fast_bg_gap = float(p.get("tentative_fast_bg_gap", 15.0))
        unsupported_frames = int(p.get("tentative_unsupported_frames", 5))
        unsupported_max = int(p.get("tentative_unsupported_max", 20))
        strong_unsupported = int(p.get(
            "tentative_strong_unsupported_frames", 3))
        confirmed = []
        for track in self.tentative_tracks:
            fast_eligible = fast_hits > 0 and track["hits"] >= fast_hits
            if (not track["fresh"]
                    or (track["hits"] < min_hits and not fast_eligible)
                    or track["conf_sum"] < min_conf_sum):
                continue
            mean_bg = track["bg_sum"] / track["hits"]
            min_allowed_bg = min(min_bg, strong_min_bg)
            if fast_hits > 0:
                min_allowed_bg = min(min_allowed_bg, fast_min_bg)
            if mean_bg < min_allowed_bg:
                continue
            mean_resid = track["resid_sum"] / max(1, track["hits"] - 1)
            if mean_resid > max_resid:
                continue
            if math.hypot(track["x"] - main_x,
                          track["y"] - main_y) < separation:
                continue
            frames = self.main_unsupported_frames
            mean_conf = track["conf_sum"] / track["hits"]
            strong = (frames >= strong_unsupported
                      and track["conf_sum"] >= strong_conf_sum
                      and mean_conf >= strong_mean_conf
                      and mean_bg >= strong_min_bg)
            early = (track["conf_sum"] >= early_conf_sum
                     and mean_conf >= early_mean_conf
                     and mean_bg >= early_min_bg
                     and mean_conf >= support_conf + early_margin)
            urgent = (frames >= 1
                      and track["conf_sum"] >= urgent_conf_sum
                      and mean_conf >= urgent_mean_conf
                      and mean_bg >= urgent_min_bg)
            fast = (fast_eligible
                    and track["conf_sum"] >= fast_conf_sum
                    and mean_conf >= fast_mean_conf
                    and mean_bg >= fast_min_bg
                    and self.states[0][5] >= fast_top_age
                    and support_conf >= fast_support_conf
                    and support_bg <= fast_support_bg
                    and mean_bg >= support_bg + fast_bg_gap)
            unsupported = (unsupported_frames <= frames <= unsupported_max
                           and mean_bg >= min_bg
                           and self.states[0][5] > 0)
            if track["hits"] < min_hits:
                if not fast:
                    continue
            elif not (strong or early or urgent or fast or unsupported):
                continue
            confirmed.append(track)
        confirmed.sort(key=lambda track: (
            track["hits"], track["conf_sum"], track["bg_sum"]), reverse=True)
        return confirmed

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
        size_by_row = {}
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
            row = (x, y, conf, self._grid_distance(x, y, grid))
            rows.append(row)
            size_by_row[row] = (box_width, box_height)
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
        self._last_sizes = [size_by_row.get(row, (2.0, 2.0))
                            for row in picked]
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
        cur_bg_points = [((float(box[2]) + float(box[4])) / 2.0,
                          (float(box[3]) + float(box[5])) / 2.0)
                         for box in boxes
                         if int(box[0]) == 2
                         and float(box[1]) >= float(p["bg_thr"])]
        if self.prev_bg_points and cur_bg_points:
            rigid = _fit_rigid(self.prev_bg_points, cur_bg_points,
                               prior=self.rigid_tf,
                               radius=float(p.get("rigid_radius", 25.0)))
            if rigid is not None:
                self.rigid_tf = rigid
                self.rigid_valid = True
        grid = self._current_grid(boxes)
        candidates = self._candidates(boxes, grid)
        penalties = self._penalties(candidates)
        size_profile = p.get("size_profile")
        w_size = float(p.get("w_size", 0.0))
        if size_profile and w_size > 0.0 and self._last_sizes:
            table = size_profile.get("table") or []
            if table:
                degree = int(round((float(size_profile.get("theta0", 0.0))
                                    + float(size_profile.get("omega", 0.0))
                                    * self.frame_index) % 360.0)) % 360
                expected_w, expected_h = table[degree][:2]
                penalties = [
                    penalty + w_size * (
                        abs(size[0] - expected_w) + abs(size[1] - expected_h))
                    for penalty, size in zip(penalties, self._last_sizes)
                ]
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
            rigid_mix = float(p.get("rigid_mix", 0.0))
            rc, rs, rtx, rty = self.rigid_tf
            use_rigid = self.rigid_valid and rigid_mix > 0.0
            for x, y, vx, vy, score, age in self.states:
                velocity_x = x + float(p["alpha"]) * vx
                velocity_y = y + float(p["alpha"]) * vy
                if use_rigid:
                    rigid_x = rc * x - rs * y + rtx
                    rigid_y = rs * x + rc * y + rty
                    predicted_x = (rigid_mix * rigid_x
                                   + (1.0 - rigid_mix) * velocity_x)
                    predicted_y = (rigid_mix * rigid_y
                                   + (1.0 - rigid_mix) * velocity_y)
                else:
                    predicted_x, predicted_y = velocity_x, velocity_y
                coasting = age > 0
                if coasting:
                    growth = max(0, int(age) - 1)
                    state_gate = min(float(p["gate"]),
                                     float(p.get("coast_gate", p["gate"]))
                                     + float(p.get("coast_gate_step", 0.0)) * growth)
                    state_maxjump = min(float(p["maxjump"]),
                                        float(p.get("coast_maxjump", p["maxjump"]))
                                        + float(p.get("coast_move_step", 0.0)) * growth)
                else:
                    state_gate = float(p["gate"])
                    state_maxjump = float(p["maxjump"])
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
                    low_conf_thr = float(p.get("low_conf_thr", 0.0))
                    if (low_conf_thr > 0.0 and conf < low_conf_thr
                            and (prediction_distance > float(p.get("low_conf_radius", 0.0))
                                 or move_distance > float(p.get("low_conf_move", 0.0)))):
                        continue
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
                    state_gain = float(p["gain"])
                    adaptive_gain = float(p.get("adaptive_gain", 0.0))
                    if adaptive_gain > 0.0:
                        excess = max(
                            0.0, prediction_distance
                            - float(p.get("adaptive_gain_start", 5.0)))
                        ramp = max(1e-6, float(p.get("adaptive_gain_ramp", 20.0)))
                        state_gain = min(
                            float(p.get("adaptive_gain_max", 0.65)),
                            state_gain + adaptive_gain * conf * min(1.0, excess / ramp),
                        )
                    nx = predicted_x + state_gain * (cx - predicted_x)
                    ny = predicted_y + state_gain * (cy - predicted_y)
                    velocity_change = math.hypot(nvx - vx, nvy - vy)
                    jump_free = float(p.get("jump_free", 0.0))
                    jump_weight = float(p.get("w_jump", 0.0))
                    if coasting:
                        jump_weight *= float(p.get("w_jump_coast", 1.0))
                    jump_penalty = jump_weight * max(
                        0.0, prediction_distance - jump_free) ** 2
                    relief = float(p.get("jump_conf_relief", 0.0))
                    if relief > 0.0:
                        jump_penalty *= max(0.0, 1.0 - relief * conf)
                    jump_move_penalty = float(p.get("w_jump_move", 0.0)) * max(
                        0.0, move_distance - jump_free) ** 2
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
                        - jump_penalty - jump_move_penalty
                        - (penalty - min_penalty) - flow_pen,
                        0,
                    ))
                next_states.append((
                    predicted_x, predicted_y,
                    vx * float(p["regap"]), vy * float(p["regap"]),
                    score - float(p["coast"]) - float(p["cross"]) * age,
                    age + 1,
                ))
            birth_penalty = float(p.get("birth_penalty", 0.0))
            if birth_penalty > 0.0 and candidates and next_states:
                best_score = max(state[4] for state in next_states)
                birth_conf = float(p.get("birth_conf", 0.4))
                birth_sep = float(p.get("birth_sep", 10.0))
                base_penalty = min(penalties) if penalties else 0.0
                for (cx, cy, conf, _bg), penalty in zip(candidates, penalties):
                    if conf < birth_conf:
                        continue
                    if any(math.hypot(cx - state[0], cy - state[1]) < birth_sep
                           for state in next_states[:int(p["beam"])]):
                        continue
                    next_states.append((
                        cx, cy, 0.0, 0.0,
                        best_score - birth_penalty
                        + float(p["wc"]) * conf - (penalty - base_penalty),
                        0,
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
        confirmed = self._update_tentative_tracks(candidates, penalties)
        if confirmed:
            chosen = confirmed[0]
            max_score = max(state[4] for state in self.states)
            promoted = (
                float(chosen["x"]), float(chosen["y"]),
                float(chosen["vx"]), float(chosen["vy"]),
                max_score + float(p.get("tentative_bonus", 5.0))
                + float(p["wc"]) * min(
                    1.0, chosen["conf_sum"] / max(1, chosen["hits"])),
                0,
            )
            self.states.insert(0, promoted)
            self.states = self.states[:max(1, int(p["beam"]))]
            self.tentative_tracks = [
                track for track in self.tentative_tracks if track is not chosen
            ]
            if bool(p.get("tentative_reset_commit", True)):
                # Promotion is based on multiple observed frames, so it starts a
                # fresh committed trajectory instead of being vetoed by the old lock.
                self.commit_state = None
                self.commit_miss = 0
        self._remember_full_sizes(boxes)
        self.prev_bg_points = cur_bg_points
        self.frame_index += 1
        best = self.states[0]
        commit_gate = float(p.get("commit_gate", 0.0))
        if commit_gate > 0.0 and self.commit_state is not None:
            previous = self.commit_state
            predicted_x = previous[0] + float(p["alpha"]) * previous[2]
            predicted_y = previous[1] + float(p["alpha"]) * previous[3]
            gate = min(
                float(p.get("commit_gate_max", 100.0)),
                commit_gate + float(p.get("commit_gate_step", 0.0)) * self.commit_miss,
            )
            in_gate = [state for state in self.states
                       if math.hypot(state[0] - predicted_x,
                                     state[1] - predicted_y) <= gate]
            if in_gate:
                best = in_gate[0]
                self.commit_miss = 0
            else:
                best = min(self.states, key=lambda state: math.hypot(
                    state[0] - predicted_x, state[1] - predicted_y))
                self.commit_miss += 1
            release_age = int(p.get("commit_release_age", 0))
            top = self.states[0]
            if (release_age > 0 and top[5] == 0
                    and int(best[5]) >= release_age
                    and top[4] - best[4] >= float(
                        p.get("commit_release_gap", 0.0))):
                best = top
                self.commit_miss = 0
        self.commit_state = best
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
    selector = StreamViterbiSelector(start=start, params=params)
    path = []
    for frame in session.get("frames", []):
        selector.update(boxes_to_dets(frame.get("boxes", [])))
        path.append((float(selector.target[0]), float(selector.target[1])))
    return path
