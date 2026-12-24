# -*- coding: utf-8 -*-
"""真机动作标定用的小样本拟合。

只处理已经采集好的轨迹，不抓屏也不发按键，方便用合成轨迹做单元测试。
坐标沿用导航层的约定：x 向右、y 向下，轨迹点格式为 ``(t, x, y)``。
"""
from __future__ import annotations

import math

import numpy as np


class TrajectoryFitError(ValueError):
    """轨迹样本不足或不符合一次完整起跳。"""


class JumpLandingDetector:
    """要求「先离地、再回到原高度并保持稳定」的落地判定。"""

    def __init__(self, ground_y, *, min_height=6.0, ground_tol=5.0,
                 settle=0.16):
        self.ground_y = float(ground_y)
        self.min_height = float(min_height)
        self.ground_tol = float(ground_tol)
        self.settle = float(settle)
        self.seen_air = False
        self._ground_since = None

    def update(self, t, y):
        t, y = float(t), float(y)
        if self.ground_y - y >= self.min_height:
            self.seen_air = True
        if not self.seen_air:
            return False
        if y >= self.ground_y - self.ground_tol:
            if self._ground_since is None:
                self._ground_since = t
            return t - self._ground_since >= self.settle
        if y < self.ground_y - self.ground_tol:
            self._ground_since = None
        return False


def _fit_line(ts, xs):
    t = np.asarray(ts, dtype=float)
    x = np.asarray(xs, dtype=float)
    t_mean = float(t.mean())
    x_mean = float(x.mean())
    den = float(np.sum((t - t_mean) ** 2))
    if den <= 1e-12:
        raise TrajectoryFitError("时间跨度不足，无法拟合水平速度")
    slope = float(np.sum((t - t_mean) * (x - x_mean)) / den)
    return x_mean - slope * t_mean, slope


def fit_jump_trajectory(samples, ground_y, *, min_height=6.0):
    """拟合一次同高度起落的跳跃轨迹。

    返回实测峰值、离地时间、空中水平速度与抛物线的重力/初速。函数要求
    轨迹同时包含明显离地、上升段和下降段，避免把尚未起跳的静止帧当成
    一次成功标定。
    """
    pts = sorted((float(t), float(x), float(y)) for t, x, y in samples)
    if len(pts) < 5:
        raise TrajectoryFitError("轨迹点不足 5 个")
    ground_y = float(ground_y)
    air = [p for p in pts if ground_y - p[2] >= float(min_height)]
    if len(air) < 4:
        raise TrajectoryFitError("没有采到完整的腾空轨迹")

    # 只保留第一段连续腾空过程，防止落地后的定位抖动把另一段拼进来。
    first_idx = pts.index(air[0])
    segment = [pts[first_idx]]
    for p in pts[first_idx + 1:]:
        segment.append(p)
        if len(segment) >= 4 and ground_y - p[2] < float(min_height) * 0.5:
            break
    air = [p for p in segment if ground_y - p[2] >= float(min_height)]
    if len(air) < 4:
        raise TrajectoryFitError("腾空样本不足 4 帧")

    t_ref = air[0][0]
    ts = np.asarray([p[0] - t_ref for p in air], dtype=float)
    xs = np.asarray([p[1] for p in air], dtype=float)
    ys = np.asarray([p[2] - ground_y for p in air], dtype=float)

    # y(t) = c2*t^2 + c1*t + c0，向下为正，所以真正起跳的 c2 > 0。
    c2, c1, c0 = (float(v) for v in np.polyfit(ts, ys, 2))
    if c2 <= 10.0:
        raise TrajectoryFitError("跳跃弧线曲率不足，可能没有真正起跳")
    disc = c1 * c1 - 4.0 * c2 * c0
    if disc <= 0.0:
        raise TrajectoryFitError("拟合抛物线没有落回地面")
    root = math.sqrt(disc)
    t_up, t_down = sorted(((-c1 - root) / (2.0 * c2),
                           (-c1 + root) / (2.0 * c2)))
    t_peak = -c1 / (2.0 * c2)
    airtime = t_down - t_up
    if not (0.15 <= airtime <= 2.0):
        raise TrajectoryFitError(f"拟合滞空时间异常：{airtime:.2f}s")
    if (t_peak < float(ts[0]) or t_peak > float(ts[-1]) - 0.015
            or int(np.sum(ts > t_peak)) < 2
            # 最后一次“仍在空中”的采样可能离落地还差一个抓屏周期。
            or t_down > float(ts[-1]) + 0.18):
        raise TrajectoryFitError("样本没有覆盖起跳和下降两段")

    y_peak = float(np.polyval((c2, c1, c0), t_peak))
    peak_height = -y_peak
    if not (float(min_height) <= peak_height <= 500.0):
        raise TrajectoryFitError(f"拟合顶点异常：{peak_height:.1f}px")
    observed_peak = max(ground_y - p[2] for p in air)
    if abs(observed_peak - peak_height) > max(18.0, peak_height * 0.35):
        raise TrajectoryFitError(
            f"拟合峰值 {peak_height:.1f}px 与实测 {observed_peak:.1f}px 偏差过大")

    # 水平位移用一次线性拟合，再按拟合出的起跳/落地时刻取值，避免只拿
    # 相邻两帧相减而受定位抖动影响。
    x0, vx = _fit_line(ts, xs)
    dx = abs(vx * airtime)
    observed_airtime = air[-1][0] - air[0][0]
    vy_up = -(c1 + 2.0 * c2 * t_up)
    pred = c2 * ts * ts + c1 * ts + c0
    rmse = float(math.sqrt(np.mean((pred - ys) ** 2)))
    return {
        "peak_height": round(peak_height, 2),
        "observed_peak": round(observed_peak, 2),
        "airtime": round(airtime, 3),
        "observed_airtime": round(observed_airtime, 3),
        "horizontal_dx": round(dx, 2),
        "observed_dx": round(abs(air[-1][1] - air[0][1]), 2),
        "horizontal_speed": round(abs(vx), 2),
        "takeoff_vy_up": round(vy_up, 2),
        "gravity": round(2.0 * c2, 2),
        "rmse": round(rmse, 2),
        "samples_used": len(air),
    }


def summarize_jump_trials(trials):
    """对多次独立标定取中位数，返回配置值和物理拟合摘要。"""
    trials = [t for t in trials if t]
    if not trials:
        raise TrajectoryFitError("没有有效的跳跃标定")

    def median(key):
        vals = [float(t[key]) for t in trials if t.get(key) is not None]
        if not vals:
            raise TrajectoryFitError(f"缺少统计项 {key}")
        return float(np.median(vals))

    # 顶点速度接近 0，即使抓屏缺一帧，观测到的最高点仍比二次拟合外推的
    # 顶点稳。峰值取观测值，其余物理量再用等高度起落的 h/T 关系统一求。
    peak_key = ("observed_peak" if all(t.get("observed_peak") is not None
                                       for t in trials) else "peak_height")
    peaks = [float(t[peak_key]) for t in trials]
    peak_height = float(np.median(peaks))
    flight = _fit_joint_flight(trials)
    if flight is not None:
        # 单次抛物线在顶点附近的点很少，逐次反推时定位量化会把重力拉出
        # 1400~2400 的大跨度。把所有试跳放在同一组物理参数下联合拟合，
        # 每次只保留自己的起跳响应延迟，峰值和滞空时间会稳定得多。
        takeoff_vy = flight["takeoff_vy_up"]
        gravity = flight["gravity"]
        airtime = 2.0 * takeoff_vy / max(gravity, 1e-6)
    else:
        # 兼容旧调用：没有原始轨迹的摘要仍按峰值/滞空关系计算。
        airtime = median("airtime")
        gravity = 8.0 * peak_height / max(airtime * airtime, 1e-6)
        takeoff_vy = 4.0 * peak_height / max(airtime, 1e-6)
    horizontal_speed = median("horizontal_speed")
    horizontal_dx = horizontal_speed * airtime
    result = {
        "peak_height": round(peak_height, 1),
        "airtime": round(airtime, 3),
        "horizontal_dx": round(horizontal_dx, 1),
        "horizontal_speed": round(horizontal_speed, 1),
        "gravity": round(gravity, 1),
        "takeoff_vy_up": round(takeoff_vy, 1),
        "trials": len(trials),
    }
    result["peak_spread"] = round(max(peaks) - min(peaks), 1)
    return result


def _fit_joint_flight(trials, *, min_height=6.0):
    """把多次起跳合并成一套 ``g / v0``，同时估计每次的起跳延迟。

    逐次拟合时，顶点附近通常只有 1~2 帧，离地附近又会被角色动画量化为
    15px 台阶，单独的滞空时间很容易偏 30~80ms。每次试跳共享同一套重力
    和起跳速度后，样本数足够用并且每次仍保留独立延迟，不需要改记录格式。
    """
    traces = []
    for trial in trials:
        raw = trial.get("trajectory") if isinstance(trial, dict) else None
        if not raw or len(raw) < 5:
            continue
        try:
            ground_y = float(
                trial.get("ground_y")
                if trial.get("ground_y") is not None
                else trial["from"][1]
            )
            points = sorted(
                (float(p[0]), float(p[2])) for p in raw
            )
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        # 只用明确离地的点。接地附近 0~6px 是脚底动画/平台量化误差，
        # 把这些点塞进抛物线会把重力明显拉低，实际实测会从 1800 掉到
        # 1200 并错误地宣称角色能滞空 0.68 秒。
        segment = [(t, ground_y - y) for t, y in points
                   if ground_y - y >= float(min_height)]
        if len(segment) >= 4:
            traces.append(np.asarray(segment, dtype=float))
    if not traces:
        return None

    try:
        from scipy.optimize import least_squares
    except ImportError:                                       # pragma: no cover
        return None

    v_init = float(np.median([
        float(t.get("takeoff_vy_up"))
        for t in trials if t.get("takeoff_vy_up") is not None
    ] or [520.0]))
    g_init = float(np.median([
        float(t.get("gravity"))
        for t in trials if t.get("gravity") is not None
    ] or [1800.0]))
    t_init = np.asarray([trace[0, 0] - 0.08 for trace in traces],
                        dtype=float)
    lower = np.concatenate(([80.0, 300.0], t_init - 0.35))
    upper = np.concatenate(([2000.0, 10000.0], t_init + 0.25))

    def residual(params):
        takeoff, gravity = float(params[0]), float(params[1])
        rows = []
        for index, trace in enumerate(traces):
            elapsed = trace[:, 0] - float(params[index + 2])
            predicted = takeoff * elapsed - 0.5 * gravity * elapsed * elapsed
            rows.extend(predicted - trace[:, 1])
        return np.asarray(rows, dtype=float)

    # 联合优化对起跳延迟是非凸的，单个初值可能落到“大滞空 + 小重力”的
    # 假解（实测会把重力压到 1230 且顶点比观测低 5px）。用几组物理初值
    # 取残差最小者，并以观测峰值做一致性校验。
    observed_peak = float(np.median([
        float(t.get("observed_peak") or t.get("peak_height"))
        for t in trials
        if t.get("observed_peak") is not None
        or t.get("peak_height") is not None
    ] or [0.0]))
    fits = []
    for v_try in sorted({round(v_init, 1), 500.0, 540.0, 580.0}):
        for g_try in sorted({round(g_init, 1), 1600.0, 1900.0, 2200.0}):
            x0 = np.concatenate(([v_try, g_try], t_init))
            fit = least_squares(
                residual, x0, bounds=(lower, upper),
                loss="soft_l1", f_scale=4.0, max_nfev=2000,
            )
            if not fit.success or fit.x[0] <= 0.0 or fit.x[1] <= 0.0:
                continue
            predicted_peak = fit.x[0] * fit.x[0] / (2.0 * fit.x[1])
            if observed_peak and abs(predicted_peak - observed_peak) > max(
                    12.0, observed_peak * 0.12):
                continue
            fits.append(fit)
    if not fits:
        return None
    fit = min(fits, key=lambda item: item.cost)
    return {
        "takeoff_vy_up": float(fit.x[0]),
        "gravity": float(fit.x[1]),
        "rmse": float(np.sqrt(np.mean(np.square(residual(fit.x))))),
        "trials_used": len(traces),
    }


def analyze_walk_samples(samples, hold_end, coast_end=None):
    """从按方向键到松键后的轨迹估算稳态速度和松键后可见滑行距离。

    ``samples`` 是 ``(t, x)`` 序列，``hold_end`` 是松开方向键的时刻。
    稳态速度只取位移中段拟合，避免把起步响应时间算慢。刹车量则从松键
    时刻画面里仍显示的位置算到最终停点；控制器读的也是这份延迟画面，
    所以这段包含了按键响应和松键惯性，正是执行层应该提前的位移。
    """
    pts = sorted((float(t), float(x)) for t, x in samples)
    if len(pts) < 4:
        raise TrajectoryFitError("走路轨迹点不足")
    hold_end = float(hold_end)
    start_t, start_x = pts[0]
    if hold_end - start_t < 0.20:
        raise TrajectoryFitError("按住阶段样本不足")
    final_x = pts[-1][1]
    total = final_x - start_x
    if abs(total) < 12.0:
        raise TrajectoryFitError("没有测到有效行走位移")
    direction = 1.0 if total > 0.0 else -1.0
    progress = [(p[1] - start_x) * direction for p in pts]
    max_progress = max(progress)
    if max_progress <= 0.0:
        raise TrajectoryFitError("行走位移方向不一致")

    # 去掉启动和减速两端，避免把画面/输入延迟算成稳态速度。
    lo, hi = 0.15 * max_progress, 0.85 * max_progress
    moving = [p for p in pts if lo <= (p[1] - start_x) * direction <= hi]
    if len(moving) < 3:
        lo, hi = 0.08 * max_progress, 0.92 * max_progress
        moving = [p for p in pts if lo <= (p[1] - start_x) * direction <= hi]
    if len(moving) < 3:
        raise TrajectoryFitError("稳态行走样本不足")
    x0, vx = _fit_line([p[0] for p in moving], [p[1] for p in moving])
    speed = abs(vx)
    if speed < 10.0:
        raise TrajectoryFitError("没有测到有效行走速度")
    at_release = [p for p in pts if p[0] <= hold_end]
    if not at_release:
        raise TrajectoryFitError("缺少松键前的轨迹样本")
    visible_progress = (at_release[-1][1] - start_x) * direction
    coast = max(0.0, max_progress - visible_progress)
    brake = coast / speed
    effective_span = max_progress / speed
    command_span = hold_end - start_t
    return {
        "speed": round(speed, 1),
        "coast": round(coast, 1),
        "brake": round(brake, 3),
        "command_span": round(command_span, 3),
        "effective_span": round(effective_span, 3),
    }
