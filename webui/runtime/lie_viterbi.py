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
        rotation = (box[6] if len(box) > 6
                    and isinstance(box[6], (tuple, list)) else None)
        diff_feature = (box[7] if len(box) > 7
                        and isinstance(box[7], (tuple, list)) else None)
        rows.append((x, y, float(box[1]), int(box[0]), bw, bh,
                     rotation, diff_feature))
    rows.sort(key=lambda row: -row[2])
    clusters = []
    for x, y, conf, cls, bw, bh, rotation, diff_feature in rows:
        nearest = None
        for cluster in clusters:
            cx = cluster["sx"] / cluster["sw"]
            cy = cluster["sy"] / cluster["sw"]
            dist = math.hypot(x - cx, y - cy)
            if dist <= radius and (nearest is None or dist < nearest[0]):
                nearest = (dist, cluster)
        weight = max(1e-6, conf ** power)
        if nearest is None:
            cluster = {
                "sw": weight, "sx": x * weight, "sy": y * weight,
                "sumconf": conf, "sww": bw * weight, "swh": bh * weight,
                "cls": cls, "rotw": 0.0, "swrot": [0.0, 0.0, 0.0],
                "diffw": 0.0, "swdiff": [0.0, 0.0, 0.0, 0.0],
            }
            clusters.append(cluster)
        else:
            cluster = nearest[1]
            cluster["sw"] += weight
            cluster["sx"] += x * weight
            cluster["sy"] += y * weight
            cluster["sumconf"] += conf
            cluster["sww"] += bw * weight
            cluster["swh"] += bh * weight
        if rotation is not None:
            cluster["rotw"] += weight
            for axis in range(3):
                cluster["swrot"][axis] += rotation[axis] * weight
        if diff_feature is not None:
            cluster["diffw"] += weight
            for axis in range(min(4, len(diff_feature))):
                cluster["swdiff"][axis] += (
                    float(diff_feature[axis]) * weight)
    for cluster in clusters:
        x = cluster["sx"] / cluster["sw"]
        y = cluster["sy"] / cluster["sw"]
        conf = min(1.0, cluster["sumconf"])
        bw = cluster["sww"] / cluster["sw"]
        bh = cluster["swh"] / cluster["sw"]
        row = [cluster["cls"], conf,
               x - bw / 2.0, y - bh / 2.0,
               x + bw / 2.0, y + bh / 2.0]
        if cluster["rotw"] > 0.0 or cluster["diffw"] > 0.0:
            row.append(
                tuple(value / cluster["rotw"] for value in cluster["swrot"])
                if cluster["rotw"] > 0.0 else None)
        if cluster["diffw"] > 0.0:
            row.append(tuple(value / cluster["diffw"]
                             for value in cluster["swdiff"][:4]))
        untouched.append(row)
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
    # Cap the association jump penalty only for confident detections that are
    # clearly away from the rotating background grid.
    "jump_conf_bg_cap": 0.0,
    "jump_conf_bg_thr": 0.5,
    "jump_conf_bg_min": 45.0,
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
        self._last_rotations = []
        self._last_diffs = []
        self._last_classes = []
        self.frames_since_visible0 = 999
        self.commit_state = None
        self.commit_miss = 0
        self.tentative_tracks = []
        self.main_unsupported_frames = 0

    def _update_tentative_tracks(self, candidates, penalties, bg_shift=(0.0, 0.0),
                                 diffs=None):
        """Grow independent candidate tracks and return confirmed ones.

        Candidates near the committed output belong to the main association
        problem and are intentionally excluded here. The tentative pool only
        answers whether a genuinely separate, temporally stable trajectory has
        appeared, which is the online equivalent of a cautious recapture.
        """
        p = self.params
        min_hits = int(p.get("tentative_min_hits", 0))
        override_hits = int(p.get("tentative_override_hits", 0))
        recent_limit = max(4, override_hits,
                           int(p.get("tentative_quick_hits", 0)))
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
        support_diff = 0.0
        if diffs is not None:
            for candidate, feature in zip(candidates, diffs):
                if feature is None or len(feature) < 1:
                    continue
                if math.hypot(float(candidate[0]) - main_x,
                              float(candidate[1]) - main_y) <= main_radius:
                    support_diff = max(support_diff, float(feature[0]))
        keep_background_anchor = (
            int(p.get("tentative_fast_hits", 0)) > 0
            and support_conf >= float(p.get("tentative_fast_support_conf", 0.6))
            and support_bg <= float(p.get("tentative_fast_support_bg", 20.0))
        )
        if (override_hits <= 0
                and support_conf >= float(p.get("tentative_clear_conf", 0.5))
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
            feature = (diffs[index] if diffs is not None
                       and index < len(diffs) else None)
            diff_value = (float(feature[0]) if feature is not None
                          and len(feature) >= 1 else 0.0)
            item = (index, cx, cy, conf, bg_dist, penalty, diff_value)
            eligible.append(item)

        pairs = []
        for track_index, track in enumerate(self.tentative_tracks):
            pred_x = track["x"] + track["vx"]
            pred_y = track["y"] + track["vy"]
            for item_index, (_, cx, cy, conf, bg_dist, penalty,
                             diff_value) in enumerate(eligible):
                residual = math.hypot(cx - pred_x, cy - pred_y)
                if residual <= gate:
                    pairs.append((residual - 2.0 * conf + 0.15 * penalty,
                                  track_index, item_index,
                                  residual, cx, cy, conf, bg_dist,
                                  diff_value))
        pairs.sort(key=lambda row: row[0])
        used_tracks = set()
        used_items = set()
        for (_, track_index, item_index, residual, cx, cy, conf, bg_dist,
             diff_value) in pairs:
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
            track["diff_sum"] = track.get("diff_sum", 0.0) + diff_value
            track["diff_count"] = track.get("diff_count", 0) + 1
            track["last_diff"] = diff_value
            if track.get("was_fresh"):
                track.setdefault("recent_conf", []).append(conf)
                track.setdefault("recent_diff", []).append(diff_value)
            else:
                track["recent_conf"] = [conf]
                track["recent_diff"] = [diff_value]
            track["recent_conf"] = track["recent_conf"][-recent_limit:]
            track["recent_diff"] = track["recent_diff"][-recent_limit:]
            if track.get("was_fresh"):
                dx_bg = cx - track.get("prev_x", cx) - bg_shift[0]
                dy_bg = cy - track.get("prev_y", cy) - bg_shift[1]
                track["bg_resid_sum"] = (
                    track.get("bg_resid_sum", 0.0)
                    + math.hypot(dx_bg, dy_bg))
                track["bg_resid_count"] = track.get("bg_resid_count", 0) + 1
            track["prev_x"], track["prev_y"] = cx, cy
            track["was_fresh"] = True

        max_misses = int(p.get("tentative_max_misses", 3))
        max_age = int(p.get("tentative_max_age", 14))
        kept = []
        for index, track in enumerate(self.tentative_tracks):
            if index not in used_tracks:
                track["age"] += 1
                track["misses"] += 1
                track["fresh"] = False
                track["was_fresh"] = False
                track["recent_conf"] = []
                track["recent_diff"] = []
                track["vx"] *= 0.85
                track["vy"] *= 0.85
                track["x"] += track["vx"]
                track["y"] += track["vy"]
            if track["misses"] <= max_misses and track["age"] <= max_age:
                kept.append(track)

        for item_index, (_, cx, cy, conf, bg_dist, penalty,
                         diff_value) in enumerate(eligible):
            if item_index in used_items:
                continue
            kept.append({
                "x": cx, "y": cy, "vx": 0.0, "vy": 0.0,
                "hits": 1, "age": 0, "misses": 0, "fresh": True,
                "conf_sum": conf, "bg_sum": bg_dist,
                "resid_sum": 0.0,
                "prev_x": cx, "prev_y": cy, "was_fresh": True,
                "bg_resid_sum": 0.0, "bg_resid_count": 0,
                "diff_sum": diff_value, "diff_count": 1,
                "last_diff": diff_value,
                "recent_conf": [conf], "recent_diff": [diff_value],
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
        quick_hits = int(p.get("tentative_quick_hits", 0))
        quick_conf_sum = float(p.get("tentative_quick_conf_sum", 1.0))
        quick_mean_conf = float(p.get("tentative_quick_mean_conf", 0.5))
        quick_bg_resid = float(p.get("tentative_quick_bg_resid", 3.0))
        quick_margin = float(p.get("tentative_quick_margin", 0.2))
        override_mean_conf = float(
            p.get("tentative_override_mean_conf", 0.55))
        override_support_conf = float(
            p.get("tentative_override_support_conf", 0.15))
        override_diff_min = float(
            p.get("tentative_override_diff_min", 8.0))
        override_diff_gap = float(
            p.get("tentative_override_diff_gap", 4.0))
        unsupported_frames = int(p.get("tentative_unsupported_frames", 5))
        unsupported_max = int(p.get("tentative_unsupported_max", 20))
        strong_unsupported = int(p.get(
            "tentative_strong_unsupported_frames", 3))
        confirmed = []
        for track in self.tentative_tracks:
            fast_eligible = fast_hits > 0 and track["hits"] >= fast_hits
            override_eligible = (override_hits > 0
                                 and track["hits"] >= override_hits
                                 and track["misses"] == 0)
            if (not track["fresh"]
                    or (track["hits"] < min_hits
                        and not (fast_eligible or override_eligible))
                    or track["conf_sum"] < min_conf_sum):
                continue
            mean_bg = track["bg_sum"] / track["hits"]
            min_allowed_bg = min(min_bg, strong_min_bg)
            if fast_hits > 0:
                min_allowed_bg = min(min_allowed_bg, fast_min_bg)
            if mean_bg < min_allowed_bg and not override_eligible:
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
            bg_resid_count = track.get("bg_resid_count", 0)
            diff_count = track.get("diff_count", 0)
            mean_diff = track.get("diff_sum", 0.0) / max(1, diff_count)
            recent_conf = track.get("recent_conf", [])[-override_hits:] \
                if override_hits > 0 else []
            recent_diff = track.get("recent_diff", [])[-override_hits:] \
                if override_hits > 0 else []
            recent_mean_conf = (sum(recent_conf) / len(recent_conf)
                                if recent_conf else 0.0)
            recent_mean_diff = (sum(recent_diff) / len(recent_diff)
                                if recent_diff else 0.0)
            quick = (
                quick_hits > 0
                and track["hits"] >= quick_hits
                and track["misses"] == 0
                and track["conf_sum"] >= quick_conf_sum
                and mean_conf >= quick_mean_conf
                and bg_resid_count > 0
                and track.get("bg_resid_sum", 0.0) / bg_resid_count
                >= quick_bg_resid
                and mean_conf >= support_conf + quick_margin
            )
            override = (
                override_hits > 0
                and track["hits"] >= override_hits
                and track["misses"] == 0
                and len(recent_conf) >= override_hits
                and recent_mean_conf >= override_mean_conf
                and (support_conf <= override_support_conf
                     or (len(recent_diff) >= override_hits
                         and recent_mean_diff >= override_diff_min
                         and recent_mean_diff
                         >= support_diff + override_diff_gap))
            )
            unsupported = (unsupported_frames <= frames <= unsupported_max
                           and mean_bg >= min_bg
                           and self.states[0][5] > 0)
            if track["hits"] < min_hits:
                if not (fast or override):
                    continue
            elif not (strong or early or urgent or fast or quick
                      or override or unsupported):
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
            rotation = (tuple(box[6]) if len(box) > 6
                        and isinstance(box[6], (tuple, list)) else None)
            diff_feature = (tuple(box[7]) if len(box) > 7
                            and isinstance(box[7], (tuple, list)) else None)
            rows.append((row, (box_width, box_height), rotation,
                         diff_feature, cls))
        rows.sort(key=lambda item: -item[0][2])
        limit = int(p["limit"])
        if limit > 0:
            rows = rows[:limit]
        dedup = float(p["dedup"])
        picked = []
        picked_sizes = []
        picked_rotations = []
        picked_diffs = []
        picked_classes = []
        for row in rows:
            if any((row[0][0] - old[0]) ** 2
                   + (row[0][1] - old[1]) ** 2
                   < dedup * dedup for old in picked):
                continue
            picked.append(row[0])
            picked_sizes.append(row[1])
            picked_rotations.append(row[2])
            picked_diffs.append(row[3])
            picked_classes.append(int(row[4]))
        self._last_sizes = picked_sizes
        self._last_rotations = picked_rotations
        self._last_diffs = picked_diffs
        self._last_classes = picked_classes
        return picked

    def _penalties(self, candidates):
        p = self.params
        values = [float(p["wbg"])
                  * math.exp(-0.5 * (item[3] / float(p["bg_sigma"])) ** 2)
                  for item in candidates]
        baseline = min(values, default=0.0)
        return [value - baseline for value in values]

    def _rotation_rewards(self, rotations, classes=None):
        p = self.params
        w_zero = float(p.get("w_rot_zero", 0.0))
        w_angle = float(p.get("w_rot_angle", 0.0))
        w_gain = float(p.get("w_rot_gain", 0.0))
        w_static = float(p.get("w_rot_static", 0.0))
        w_missing = float(p.get("w_rot_missing", 0.0))
        cls0_scale = float(p.get("rot_cls0_scale", 1.0))
        cls1_scale = float(p.get("rot_cls1_scale", 1.0))
        max_angle = max(1.0, float(p.get("rot_max_angle", 20.0)))
        min_angle = float(p.get("rot_angle_min", 0.0))
        rewards = []
        for index, feature in enumerate(rotations):
            scale = (cls0_scale if classes is not None
                     and int(classes[index]) == 0 else cls1_scale)
            if feature is None:
                rewards.append(w_missing * scale)
                continue
            zero, best, angle = (float(value) for value in feature)
            zero_reward = max(0.0, 1.0 - max(-1.0, min(1.0, zero)))
            angle_span = max(1e-6, max_angle - min_angle)
            angle_reward = max(0.0, min(1.0, (angle - min_angle) / angle_span))
            gain_reward = max(0.0, min(2.0, best - zero))
            static_high = max(0.0, min(1.0,
                                       (zero - float(p.get("rot_static_min", 0.45)))
                                       / max(1e-6, 1.0
                                             - float(p.get("rot_static_min", 0.45)))))
            static_gain = max(0.0, min(1.0,
                                       1.0 - gain_reward
                                       / max(1e-6, float(p.get("rot_static_gain", 0.08)))))
            static_angle = max(0.0, min(1.0,
                                        1.0 - angle
                                        / max(1e-6, float(p.get("rot_static_angle", 5.0)))))
            value = (w_zero * zero_reward + w_angle * angle_reward
                     + w_gain * gain_reward
                     - w_static * static_high * static_gain * static_angle)
            rewards.append(scale * value)
        return rewards

    def _class_rewards(self, classes, fade_penalty=0.0):
        p = self.params
        w_cls1 = float(p.get("w_cls1", 0.0))
        w_cls0 = float(p.get("w_cls0", 0.0))
        return [w_cls0 if int(cls) == 0 else -w_cls1 - fade_penalty
                for cls in classes]

    def _bgdiff_rewards(self, features, classes, candidates=None, main=None):
        p = self.params
        w_narrow = float(p.get("w_bgdiff", 0.0))
        w_wide = float(p.get("w_bgdiff_wide", 0.0))
        w_clf = float(p.get("w_clf", 0.0))
        cap = max(1e-6, float(p.get("bgdiff_cap", 80.0)))
        relative = bool(p.get("bgdiff_relative", False))
        support_narrow = 0.0
        support_wide = 0.0
        if relative and candidates is not None and main is not None:
            radius = float(p.get("bgdiff_main_radius", 24.0))
            for candidate, feature, cls in zip(candidates, features, classes):
                if feature is None or len(feature) < 2:
                    continue
                if (math.hypot(float(candidate[0]) - float(main[0]),
                               float(candidate[1]) - float(main[1]))
                        <= radius):
                    support_narrow = max(support_narrow, float(feature[0]))
                    support_wide = max(support_wide, float(feature[1]))
        rewards = []
        for feature, cls in zip(features, classes):
            if not isinstance(feature, (tuple, list)) or len(feature) < 2:
                rewards.append(0.0)
                continue
            clf_value = (float(feature[3]) if len(feature) >= 4
                         and feature[3] is not None else 0.0)
            mean32 = max(0.0, min(cap, float(feature[0])))
            mean48 = max(0.0, min(cap, float(feature[1])))
            if relative:
                mean32 = max(0.0, mean32 - support_narrow)
                mean48 = max(0.0, mean48 - support_wide)
            scale = (float(p.get("bgdiff_cls0_scale", 1.0))
                     if int(cls) == 0
                     else float(p.get("bgdiff_cls1_scale", 1.0)))
            rewards.append(scale
                           * (w_narrow * mean32 + w_wide * mean48
                              + w_clf * clf_value))
        return rewards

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
        cluster_radius = float(p.get("cluster_radius", 0.0))
        bg_thr = float(p["bg_thr"])
        rigid_radius = float(p.get("rigid_radius", 25.0))
        boxes = cluster_boxes(boxes, cluster_radius, 1.0)
        cur_bg_points = [((float(box[2]) + float(box[4])) / 2.0,
                          (float(box[3]) + float(box[5])) / 2.0)
                         for box in boxes
                         if int(box[0]) == 2
                         and float(box[1]) >= bg_thr]
        if self.prev_bg_points and cur_bg_points:
            rigid = _fit_rigid(self.prev_bg_points, cur_bg_points,
                               prior=self.rigid_tf,
                               radius=rigid_radius)
            if rigid is not None:
                self.rigid_tf = rigid
                self.rigid_valid = True
        grid = self._current_grid(boxes)
        candidates = self._candidates(boxes, grid)
        penalties = self._penalties(candidates)
        main = self.commit_state if self.commit_state is not None else (
            self.states[0] if self.states else None)
        visible0_conf = float(p.get("cls0_vis_conf", 0.10))
        visible0_radius = float(p.get("cls0_vis_radius", 80.0))
        visible0 = (main is not None and any(
            int(box[0]) == 0 and float(box[1]) >= visible0_conf
            and math.hypot((float(box[2]) + float(box[4])) / 2.0 - main[0],
                           (float(box[3]) + float(box[5])) / 2.0 - main[1])
            <= visible0_radius for box in boxes))
        self.frames_since_visible0 = (0 if visible0
                                      else self.frames_since_visible0 + 1)
        fade_frames = int(p.get("fade_frames", 0))
        w_fade_cls1 = float(p.get("w_fade_cls1", 0.0))
        w_hidden_cls1 = float(p.get("w_hidden_cls1", 0.0))
        fade_penalty = w_fade_cls1 if (
            1 <= self.frames_since_visible0
            <= fade_frames) else 0.0
        if not visible0:
            fade_penalty += w_hidden_cls1
        evidence_rewards = [
            rotation + cls + diff
            for rotation, cls, diff in zip(
                self._rotation_rewards(self._last_rotations, self._last_classes),
                self._class_rewards(self._last_classes, fade_penalty),
                self._bgdiff_rewards(self._last_diffs, self._last_classes,
                                     candidates, main),
            )
        ]
        cls1_cap = float(p.get("cls1_conf_cap", 1.0))
        static_drop = float(p.get("cls1_static_conf_drop", 0.0))
        rotation_boost = float(p.get("cls1_rotation_conf_boost", 1.0))
        rot_static_min = float(p.get("rot_static_min", 0.45))
        rot_static_gain = float(p.get("rot_static_gain", 0.08))
        rot_static_angle = float(p.get("rot_static_angle", 5.0))
        rot_target_zero_max = float(p.get("rot_target_zero_max", 0.50))
        rot_target_angle_min = float(p.get("rot_target_angle_min", 6.0))
        score_confs = []
        for candidate, cls, feature in zip(
                candidates, self._last_classes, self._last_rotations):
            score_conf = (min(candidate[2], cls1_cap)
                          if int(cls) == 1 else candidate[2])
            if int(cls) == 1 and feature is not None:
                zero, best, angle = (float(value) for value in feature)
                gain = max(0.0, best - zero)
                static_high = max(0.0, min(1.0,
                                           (zero - rot_static_min)
                                           / max(1e-6, 1.0
                                                 - rot_static_min)))
                static_gain = max(0.0, min(
                    1.0, 1.0 - gain / max(
                        1e-6, rot_static_gain)))
                static_angle = max(0.0, min(
                    1.0, 1.0 - angle / max(
                        1e-6, rot_static_angle)))
                score_conf *= (1.0 - static_drop * static_high
                               * static_gain * static_angle)
                if (zero <= rot_target_zero_max
                        and angle >= rot_target_angle_min):
                    score_conf *= rotation_boost
            score_confs.append(score_conf)
        cls1_motion_mult = float(p.get("cls1_motion_mult", 1.0))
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
            for (x, y, _conf, _bg_dist), penalty, evidence_reward, score_conf in zip(
                    candidates, penalties, evidence_rewards, score_confs):
                distance = math.hypot(x - self.origin[0], y - self.origin[1])
                if distance > float(p["init"]):
                    continue
                initial.append((x, y, 0.0, 0.0,
                                float(p["wc"]) * score_conf
                                - float(p["sw"]) * distance - penalty
                                + evidence_reward, 0))
            if not initial:
                initial = [(self.origin[0], self.origin[1], 0.0, 0.0, 0.0, 0)]
            initial.sort(key=lambda state: -state[4])
            self.states = initial[:int(p["beam"])]
            # 与已通过完整验证的原型回放保持同样的首帧框尺寸缓存。
            self._remember_full_sizes(boxes)
        else:
            next_states = []
            alpha = float(p["alpha"])
            beta = float(p["beta"])
            gain = float(p["gain"])
            wc = float(p["wc"])
            wp = float(p["wp"])
            ws = float(p["ws"])
            wv = float(p["wv"])
            regap = float(p["regap"])
            coast = float(p["coast"])
            cross = float(p["cross"])
            gate = float(p["gate"])
            maxjump = float(p["maxjump"])
            coast_gate = float(p.get("coast_gate", p["gate"]))
            coast_gate_step = float(p.get("coast_gate_step", 0.0))
            coast_maxjump = float(p.get("coast_maxjump", p["maxjump"]))
            coast_move_step = float(p.get("coast_move_step", 0.0))
            coast_conf_cap = float(p.get("coast_conf_cap", 1.0))
            coast_min_conf = float(p.get("coast_min_conf", 0.0))
            low_conf_thr = float(p.get("low_conf_thr", 0.0))
            low_conf_radius = float(p.get("low_conf_radius", 0.0))
            low_conf_move = float(p.get("low_conf_move", 0.0))
            jump_free = float(p.get("jump_free", 0.0))
            jump_weight_base = float(p.get("w_jump", 0.0))
            jump_weight_coast = float(p.get("w_jump_coast", 1.0))
            jump_cap = float(p.get("jump_conf_bg_cap", 0.0))
            jump_thr = float(p.get("jump_conf_bg_thr", 0.5))
            jump_min = float(p.get("jump_conf_bg_min", 45.0))
            w_jump_move = float(p.get("w_jump_move", 0.0))
            rigid_mix = float(p.get("rigid_mix", 0.0))
            rc, rs, rtx, rty = self.rigid_tf
            use_rigid = self.rigid_valid and rigid_mix > 0.0
            turn_deg = float(p.get("turn_branch_deg", 0.0))
            if turn_deg > 0.0 and self.states:
                source_count = max(1, int(p.get("turn_branch_sources", 8)))
                fan = max(2, int(p.get("turn_branch_fan", 2)))
                turn_speed = float(p.get("turn_branch_speed", 1.0))
                turn_penalty = float(p.get("turn_branch_penalty", 0.5))
                angles = []
                for step_index in range(1, fan // 2 + 1):
                    value = math.radians(turn_deg * step_index)
                    angles.extend((-value, value))
                for source in self.states[:source_count]:
                    sx, sy, svx, svy, source_score, _source_age = source
                    if math.hypot(svx, svy) < 1.0:
                        continue
                    for angle in angles[:fan]:
                        cosine = math.cos(angle)
                        sine = math.sin(angle)
                        branch_vx = (cosine * svx - sine * svy) * turn_speed
                        branch_vy = (sine * svx + cosine * svy) * turn_speed
                        next_states.append((
                            sx + alpha * branch_vx,
                            sy + alpha * branch_vy,
                            branch_vx,
                            branch_vy,
                            source_score - turn_penalty,
                            0,
                        ))
            for x, y, vx, vy, score, age in self.states:
                velocity_x = x + alpha * vx
                velocity_y = y + alpha * vy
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
                    state_gate = min(gate,
                                     coast_gate + coast_gate_step * growth)
                    state_maxjump = min(maxjump,
                                        coast_maxjump + coast_move_step * growth)
                else:
                    state_gate = gate
                    state_maxjump = maxjump
                conf_cap = coast_conf_cap if coasting else 1.0
                valid = []
                min_penalty = None
                for (candidate, penalty, evidence_reward, score_conf,
                     cls) in zip(candidates, penalties, evidence_rewards,
                                 score_confs, self._last_classes):
                    cx, cy, raw_conf, _bg_dist = candidate
                    if coasting and raw_conf < coast_min_conf:
                        continue
                    conf = raw_conf if raw_conf < conf_cap else conf_cap
                    move_distance = math.hypot(cx - x, cy - y)
                    prediction_distance = math.hypot(cx - predicted_x,
                                                     cy - predicted_y)
                    if (low_conf_thr > 0.0 and raw_conf < low_conf_thr
                            and (prediction_distance > low_conf_radius
                                 or move_distance > low_conf_move)):
                        continue
                    if (move_distance > state_maxjump
                            or prediction_distance > state_gate):
                        continue
                    capped_score_conf = (score_conf if score_conf < conf_cap
                                         else conf_cap)
                    valid.append((candidate, penalty, evidence_reward,
                                  capped_score_conf,
                                  move_distance, prediction_distance,
                                  int(cls)))
                    if min_penalty is None or penalty < min_penalty:
                        min_penalty = penalty
                if min_penalty is None:
                    min_penalty = 0.0
                for (candidate, penalty, evidence_reward,
                     score_conf, move_distance, prediction_distance, cls) in valid:
                    cx, cy, raw_conf, bg_dist = candidate
                    conf = raw_conf if raw_conf < conf_cap else conf_cap
                    motion_mult = (cls1_motion_mult if cls == 1 else 1.0)
                    nvx = beta * vx + (1.0 - beta) * (cx - x)
                    nvy = beta * vy + (1.0 - beta) * (cy - y)
                    nx = predicted_x + gain * (cx - predicted_x)
                    ny = predicted_y + gain * (cy - predicted_y)
                    velocity_change = math.hypot(nvx - vx, nvy - vy)
                    jump_weight = jump_weight_base
                    if coasting:
                        jump_weight *= jump_weight_coast
                    jump_penalty = jump_weight * max(
                        0.0, prediction_distance - jump_free) ** 2
                    if (jump_cap > 0.0
                            and conf >= jump_thr
                            and bg_dist >= jump_min):
                        jump_penalty = min(jump_penalty, jump_cap)
                    jump_move_penalty = w_jump_move * max(
                        0.0, move_distance - jump_free) ** 2
                    residual = (math.hypot(cx - x - doff[0], cy - y - doff[1])
                                if w_res > 0.0 else 0.0)
                    flow_pen = (w_res * math.exp(-0.5 * (residual / res_sigma) ** 2)
                                if w_res > 0.0 else 0.0)
                    next_states.append((
                        nx, ny, nvx, nvy,
                        score + wc * score_conf
                        - motion_mult * (
                            wp * prediction_distance
                            + ws * move_distance
                            + wv * velocity_change
                            + jump_penalty + jump_move_penalty)
                        - (penalty - min_penalty) - flow_pen
                        + evidence_reward,
                        0,
                    ))
                next_states.append((
                    predicted_x, predicted_y,
                    vx * regap, vy * regap,
                    score - coast - cross * age,
                    age + 1,
                ))
            birth_penalty = float(p.get("birth_penalty", 0.0))
            if birth_penalty > 0.0 and candidates and next_states:
                best_score = max(state[4] for state in next_states)
                birth_conf = float(p.get("birth_conf", 0.4))
                birth_sep = float(p.get("birth_sep", 10.0))
                base_penalty = min(penalties) if penalties else 0.0
                for (cx, cy, conf, _bg), penalty, evidence_reward, score_conf in zip(
                        candidates, penalties, evidence_rewards, score_confs):
                    if conf < birth_conf:
                        continue
                    if any(math.hypot(cx - state[0], cy - state[1]) < birth_sep
                           for state in next_states[:int(p["beam"])]):
                        continue
                    next_states.append((
                        cx, cy, 0.0, 0.0,
                        best_score - birth_penalty
                        + float(p["wc"]) * score_conf - (penalty - base_penalty)
                        + evidence_reward,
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
        confirmed = self._update_tentative_tracks(
            candidates, penalties, doff, self._last_diffs)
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
        self._prev_rotation_frame = None
        self._prev_rotation_dets = []
        self._prev_diff_frame = None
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

    def predicted_target(self):
        """Return the committed track's next-frame position for preprocessing."""
        beam = getattr(self, "_beam", None)
        if beam is None:
            return self.target
        main = beam.commit_state if beam.commit_state is not None else (
            beam.states[0] if beam.states else None
        )
        if main is None:
            return self.target
        alpha = float(self.params.get("alpha", DEFAULT_PARAMS["alpha"]))
        return (float(main[0]) + alpha * float(main[2]),
                float(main[1]) + alpha * float(main[3]))

    @staticmethod
    def _box(det):
        x, y, width, height, conf, cls = det[:6]
        row = [int(cls), max(0.0, min(1.0, float(conf))),
               float(x) - float(width) / 2.0,
               float(y) - float(height) / 2.0,
               float(x) + float(width) / 2.0,
               float(y) + float(height) / 2.0]
        if len(det) > 9:
            extra = det[9]
            row.append(tuple(extra) if isinstance(extra, (tuple, list))
                       else extra)
        if len(det) > 10:
            extra = det[10]
            row.append(tuple(extra) if isinstance(extra, (tuple, list))
                       else extra)
        return row

    def _rotation_enabled(self):
        if self._beam is None:
            return False
        p = self._beam.params
        return any(float(p.get(key, 0.0)) != 0.0 for key in
                   ("w_rot_zero", "w_rot_angle", "w_rot_gain",
                    "w_rot_static", "w_rot_missing"))

    def _bgdiff_enabled(self):
        if self._beam is None:
            return False
        p = self._beam.params
        return (float(p.get("w_bgdiff", 0.0)) != 0.0
                or float(p.get("w_bgdiff_wide", 0.0)) != 0.0)

    def update(self, dets, frame=None):
        dets = list(dets)
        raw_dets = dets
        rotation_enabled = self._rotation_enabled()
        bgdiff_enabled = self._bgdiff_enabled()
        if (frame is not None and not self._legacy
                and (rotation_enabled or bgdiff_enabled)):
            rotation_features = [None] * len(dets)
            diff_features = [None] * len(dets)
            if rotation_enabled:
                try:
                    from runtime import lie_rotation
                except ImportError:  # 兼容把 webui/runtime 直接加入 sys.path 的旧调用
                    import lie_rotation
                rotation_features = lie_rotation.score_detections(
                    frame, self._prev_rotation_frame, dets,
                    self._prev_rotation_dets, self._beam.params,
                )
            if bgdiff_enabled:
                try:
                    from runtime import lie_bgdiff
                except ImportError:
                    import lie_bgdiff
                diff_features = lie_bgdiff.score_detections(
                    self._prev_diff_frame, frame, dets)
            enriched = []
            for det, rotation_feature, diff_feature in zip(
                    dets, rotation_features, diff_features):
                row = list(det[:9])
                while len(row) < 9:
                    row.append(0.0)
                row.append(rotation_feature)
                row.append(diff_feature)
                enriched.append(row)
            dets = enriched
        if rotation_enabled:
            self._prev_rotation_frame = frame
            self._prev_rotation_dets = [tuple(det) for det in raw_dets]
        if bgdiff_enabled:
            self._prev_diff_frame = frame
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
