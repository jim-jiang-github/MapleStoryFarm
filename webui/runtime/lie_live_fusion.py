# -*- coding: utf-8 -*-
"""Shared causal fusion used by live lie tracking and both validators.

The primary 640 detector supplies the online candidate boxes.  One compact
temporal segmentation model operates on the causal difference between the
current 750x500 frame and the previous one.  Six causal beam selectors are
updated from the primary boxes and temporal proposals, their current positions
are recentered using the opposing class-0/1 boxes in the current frame, and
the returned target is their fixed convex combination.
"""
from __future__ import annotations

import functools
import gc
import hashlib
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from infra import paths as apppaths
from infra import yolo_compat
from runtime import lie_bgdiff
from runtime.lie_viterbi import START as VITERBI_START
from runtime.lie_viterbi import StreamViterbiSelector


TRACK_W = 750
TRACK_H = 500
LIVE_CPU_THREADS = max(1, min(3, (os.cpu_count() or 1) // 2))
_DIFF_LUT = np.array([min(255, value * 3) for value in range(256)],
                     dtype=np.uint8)
_DARK_BASE_LUT = np.array([int(value * 0.12) for value in range(256)],
                          dtype=np.uint8)

TEMPORAL_WEIGHT_PATHS = {
    "v2style": "lie_detector/temporal/v2style.pt",
}

# Branch order is fixed for reporting and cache-independent replay.
BRANCH_ORDER = (
    "area_fast",
    "area_wide",
    "area_deep",
    "primary",
    "area_inject4",
    "area_inject8",
)
FUSION_WEIGHTS = (0.25, 0.15, 0.10, 0.25, 0.20, 0.05)

RECENTER_CONFIG = {
    "cmin": 0.15,
    "smin": 30.0,
    "smax": 55.0,
    "ratio": 0.5,
    "arad": 30.0,
    "lam": 0.3,
    "max_candidates": 12,
}

AREA_FAST_PARAMS = {"w_clf": 8.0, "bgdiff_cls0_scale": 0.0}
AREA_FAST_SIGMA = 10.0
AREA_FAST_MIN_CONF = 0.05

AREA_WIDE_PARAMS = {"w_clf": 20.0, "bgdiff_cls0_scale": 0.0}
AREA_WIDE_SIGMA = 20.0
AREA_WIDE_MIN_CONF = 0.05

AREA_DEEP_PARAMS = {"w_clf": 40.0, "bgdiff_cls0_scale": 0.0}
AREA_DEEP_SIGMA = 20.0
AREA_DEEP_MIN_CONF = 0.05

AREA_INJECT4_PARAMS = {"w_clf": 4.0, "bgdiff_cls0_scale": 0.0}
AREA_INJECT8_PARAMS = {"w_clf": 8.0, "bgdiff_cls0_scale": 0.0}
AREA_INJECT_SIGMA = 20.0
AREA_INJECT_MIN_CONF = 0.05
AREA_INJECT_RADIUS = 80.0
AREA_INJECT_EXISTING_RADIUS = 10.0
AREA_INJECT_MAX = 1

TEMPORAL_IMGSZ = 384
TEMPORAL_CONF = 0.005
TEMPORAL_IOU = 0.5
TEMPORAL_MAX_DET = 40
TEMPORAL_OUTPUT_VERSION = "timesaver-live-temporal-outputs/1"


def weight_paths() -> dict[str, Path]:
    """Return resolved auxiliary weight paths in the active resource root."""
    return {
        name: Path(apppaths.model_dir(relative)).expanduser().resolve()
        for name, relative in TEMPORAL_WEIGHT_PATHS.items()
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weight_info() -> dict[str, dict[str, object]]:
    """Describe the deployed auxiliary files for reports and cache keys."""
    result = {}
    for name, path in weight_paths().items():
        if not path.is_file():
            raise FileNotFoundError(f"测谎时序权重不存在：{path}")
        stat = path.stat()
        result[name] = {
            "path": str(path),
            "sha256": _sha256(path),
            "size": int(stat.st_size),
        }
    return result


def describe() -> dict[str, object]:
    """Machine-readable configuration shared by runtime and reports."""
    return {
        "branch_order": list(BRANCH_ORDER),
        "fusion_weights": list(FUSION_WEIGHTS),
        "recenter": dict(RECENTER_CONFIG),
        "area_fast": {
            "params": dict(AREA_FAST_PARAMS),
            "sigma": AREA_FAST_SIGMA,
            "min_proposal_conf": AREA_FAST_MIN_CONF,
        },
        "area_wide": {
            "params": dict(AREA_WIDE_PARAMS),
            "sigma": AREA_WIDE_SIGMA,
            "min_proposal_conf": AREA_WIDE_MIN_CONF,
        },
        "area_deep": {
            "params": dict(AREA_DEEP_PARAMS),
            "sigma": AREA_DEEP_SIGMA,
            "min_proposal_conf": AREA_DEEP_MIN_CONF,
        },
        "area_inject4": {
            "params": dict(AREA_INJECT4_PARAMS),
            "sigma": AREA_INJECT_SIGMA,
            "min_proposal_conf": AREA_INJECT_MIN_CONF,
            "radius": AREA_INJECT_RADIUS,
            "max_inject": AREA_INJECT_MAX,
        },
        "area_inject8": {
            "params": dict(AREA_INJECT8_PARAMS),
            "sigma": AREA_INJECT_SIGMA,
            "min_proposal_conf": AREA_INJECT_MIN_CONF,
            "radius": AREA_INJECT_RADIUS,
            "max_inject": AREA_INJECT_MAX,
        },
        "primary": {"recenter_passes": 1},
        "cpu_threads_per_model": LIVE_CPU_THREADS,
        "temporal_model": {
            "imgsz": TEMPORAL_IMGSZ,
            "conf": TEMPORAL_CONF,
            "iou": TEMPORAL_IOU,
            "max_det": TEMPORAL_MAX_DET,
            "device": "cpu",
            "retina_masks": True,
        },
    }


def model_config() -> dict[str, object]:
    """Only model inputs/outputs that affect headless detection cache keys."""
    return {
        "version": TEMPORAL_OUTPUT_VERSION,
        "target_size": [TRACK_W, TRACK_H],
        "v2style_preprocess": {
            "input": "raw_bgr_to_gray",
            "alignment": "phase_correlate_2x_best_sign",
            "composite": ["gray*0.12", "negative_delta*3", "positive_delta*3"],
            "center": "polygon_area_centroid",
        },
        "predict": {
            "imgsz": TEMPORAL_IMGSZ,
            "conf": TEMPORAL_CONF,
            "iou": TEMPORAL_IOU,
            "max_det": TEMPORAL_MAX_DET,
            "retina_masks": True,
            "device": "cpu",
        },
    }


def _normalise_track_frame(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] == TRACK_W and frame.shape[0] == TRACK_H:
        return frame
    return cv2.resize(frame, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)


def _aligned_previous(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    small_previous = cv2.resize(
        previous, (TRACK_W // 2, TRACK_H // 2), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    small_current = cv2.resize(
        current, (TRACK_W // 2, TRACK_H // 2), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(small_previous, small_current)
    shift_x *= 2.0
    shift_y *= 2.0
    # phaseCorrelate reports the translation that maps the first image onto
    # the second. Apply that positive translation to align previous to current.
    matrix = np.array(
        [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        previous,
        matrix,
        (TRACK_W, TRACK_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _make_composite(
    previous: np.ndarray, current: np.ndarray, *, dark_base: bool
) -> np.ndarray:
    aligned = _aligned_previous(previous, current)
    positive = cv2.LUT(cv2.subtract(current, aligned), _DIFF_LUT)
    negative = cv2.LUT(cv2.subtract(aligned, current), _DIFF_LUT)
    if dark_base:
        base = cv2.LUT(current, _DARK_BASE_LUT)
    else:
        base = current.astype(np.uint8)
    return cv2.merge([base, negative, positive])


class _TemporalCompositeBuilder:
    def __init__(self, *, clean_reticle: bool, dark_base: bool):
        self.clean_reticle = clean_reticle
        self.dark_base = dark_base
        self.previous: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> np.ndarray | None:
        frame = _normalise_track_frame(frame)
        if self.clean_reticle:
            frame, _ = lie_bgdiff._clean_reticle(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous = self.previous
        self.previous = gray
        if previous is None:
            return None
        return _make_composite(previous, gray, dark_base=self.dark_base)


def _area_centroid(polygon: np.ndarray) -> tuple[float, float]:
    points = np.asarray(polygon, dtype=np.float64)
    if len(points) < 3:
        center = points.mean(axis=0)
        return float(center[0]), float(center[1])
    x = points[:, 0]
    y = points[:, 1]
    next_x = np.roll(x, -1)
    next_y = np.roll(y, -1)
    cross = x * next_y - next_x * y
    denominator = cross.sum()
    if abs(denominator) < 1e-9:
        center = points.mean(axis=0)
        return float(center[0]), float(center[1])
    value_x = float(((x + next_x) * cross).sum() / (3.0 * denominator))
    value_y = float(((y + next_y) * cross).sum() / (3.0 * denominator))
    return value_x, value_y


def _result_proposals(
    result, *, center_mode: str
) -> list[tuple[float, float, float]]:
    masks = getattr(result, "masks", None)
    if masks is None or not len(masks.xy):
        return []
    confidences = result.boxes.conf.detach().cpu().numpy()
    proposals = []
    for polygon, confidence in zip(masks.xy, confidences):
        polygon = np.asarray(polygon, dtype=np.float32)
        if len(polygon) < 3:
            continue
        if center_mode == "area":
            center_x, center_y = _area_centroid(polygon)
        else:
            center = polygon.mean(axis=0)
            center_x, center_y = float(center[0]), float(center[1])
        proposals.append((center_x, center_y, float(confidence)))
    return proposals


class _TemporalModels:
    def __init__(self, v2style):
        self.v2style = v2style
        self.lock = threading.Lock()

    def _predict_one(self, model, composite: np.ndarray, center_mode: str):
        result = model.predict(
            composite,
            imgsz=TEMPORAL_IMGSZ,
            conf=TEMPORAL_CONF,
            iou=TEMPORAL_IOU,
            max_det=TEMPORAL_MAX_DET,
            retina_masks=True,
            device="cpu",
            verbose=False,
        )[0]
        return _result_proposals(result, center_mode=center_mode)

    def predict(
        self, v2_composite: np.ndarray | None
    ) -> list[tuple[float, float, float]]:
        with self.lock:
            return (
                self._predict_one(self.v2style, v2_composite, "area")
                if v2_composite is not None else []
            )

    def warm(self):
        blank = np.zeros((TRACK_H, TRACK_W, 3), dtype=np.uint8)
        self.predict(blank)


_MODEL_CACHE: dict[tuple, _TemporalModels] = {}
_MODEL_LOCK = threading.Lock()
_WARMED: set[tuple] = set()
_INFERENCE_POOL: ThreadPoolExecutor | None = None
_INFERENCE_POOL_LOCK = threading.Lock()
_CPU_INFERENCE_LOCK = threading.Lock()
_CPU_INFERENCE_CONFIGURED = False
_CPU_INFERENCE_PREVIOUS = None
_GC_GUARD_LOCK = threading.Lock()
_GC_GUARD_DEPTH = 0
_GC_GUARD_RESTORE = False


def pause_gc_collection(func):
    """Pause cyclic GC for one tracking session and restore it on exit."""
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        global _GC_GUARD_DEPTH, _GC_GUARD_RESTORE
        with _GC_GUARD_LOCK:
            if _GC_GUARD_DEPTH == 0:
                _GC_GUARD_RESTORE = gc.isenabled()
                if _GC_GUARD_RESTORE:
                    gc.disable()
            _GC_GUARD_DEPTH += 1
        try:
            return func(*args, **kwargs)
        finally:
            with _GC_GUARD_LOCK:
                _GC_GUARD_DEPTH -= 1
                if _GC_GUARD_DEPTH == 0 and _GC_GUARD_RESTORE:
                    gc.enable()
                    _GC_GUARD_RESTORE = False
    return wrapped


def _configure_cpu_inference() -> None:
    """Temporarily keep lie inference from oversubscribing the CPU.

    The YOLO detector remains loaded in this process and resumes right after a
    lie session.  Changing ``torch``'s thread count globally without restoring
    it makes that resumed detector several times slower, so capture the
    process defaults here and put them back when tracking exits.
    """
    global _CPU_INFERENCE_CONFIGURED, _CPU_INFERENCE_PREVIOUS
    if _CPU_INFERENCE_CONFIGURED:
        return
    with _CPU_INFERENCE_LOCK:
        if _CPU_INFERENCE_CONFIGURED:
            return
        try:
            import torch
            from ultralytics.utils import torch_utils

            _CPU_INFERENCE_PREVIOUS = (
                torch.get_num_threads(),
                "NUM_THREADS" in vars(torch_utils),
                getattr(torch_utils, "NUM_THREADS", None),
            )
            torch_utils.NUM_THREADS = LIVE_CPU_THREADS
            torch.set_num_threads(LIVE_CPU_THREADS)
        except Exception:  # noqa: BLE001 - inference still works at defaults
            return
        _CPU_INFERENCE_CONFIGURED = True


def restore_cpu_inference() -> None:
    """Restore the process-wide PyTorch settings changed for lie tracking."""
    global _CPU_INFERENCE_CONFIGURED, _CPU_INFERENCE_PREVIOUS
    with _CPU_INFERENCE_LOCK:
        if not _CPU_INFERENCE_CONFIGURED:
            return
        previous = _CPU_INFERENCE_PREVIOUS
        try:
            import torch
            from ultralytics.utils import torch_utils

            if previous is not None:
                threads, had_attr, previous_num_threads = previous
                torch.set_num_threads(int(threads))
                if had_attr:
                    torch_utils.NUM_THREADS = previous_num_threads
                elif hasattr(torch_utils, "NUM_THREADS"):
                    delattr(torch_utils, "NUM_THREADS")
        finally:
            _CPU_INFERENCE_CONFIGURED = False
            _CPU_INFERENCE_PREVIOUS = None


def _inference_pool() -> ThreadPoolExecutor:
    global _INFERENCE_POOL
    with _INFERENCE_POOL_LOCK:
        if _INFERENCE_POOL is None:
            _INFERENCE_POOL = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="lie-frame-infer"
            )
        return _INFERENCE_POOL


def _cache_key(path: Path) -> tuple[str, int, int]:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return str(resolved), int(stat.st_mtime_ns), int(stat.st_size)


def _load_models() -> tuple[_TemporalModels, tuple]:
    paths = weight_paths()
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"测谎时序权重不存在（{name}）：{path}")
    key = (_cache_key(paths["v2style"]),)
    with _MODEL_LOCK:
        models = _MODEL_CACHE.get(key)
        if models is None:
            yolo_compat.enable_xml_openvino_support()
            from ultralytics import YOLO

            v2style = YOLO(str(paths["v2style"]), task="segment")
            models = _TemporalModels(v2style)
            _MODEL_CACHE[key] = models
    return models, key


def preload_models(*, configure_cpu: bool = True) -> None:
    """Load the temporal model without running an inference pass."""
    if configure_cpu:
        _configure_cpu_inference()
    _load_models()


def warm_up_models() -> None:
    """Pay model and allocator startup cost before live tracking begins."""
    models, key = _load_models()
    with _MODEL_LOCK:
        if key in _WARMED:
            return
    models.warm()
    with _MODEL_LOCK:
        _WARMED.add(key)


def _reward(
    det: Sequence[float],
    proposals: Sequence[tuple[float, float, float]],
    sigma: float,
) -> float:
    if not proposals:
        return 0.0
    x, y = float(det[0]), float(det[1])
    denominator = sigma * sigma
    return max(
        confidence * math.exp(
            -0.5 * ((x - tx) ** 2 + (y - ty) ** 2) / denominator
        )
        for tx, ty, confidence in proposals
    )


def _enrich(
    detections: Iterable[Sequence[object]],
    proposals: Sequence[tuple[float, float, float]],
    *,
    sigma: float,
    min_confidence: float,
) -> list[list[object]]:
    proposals = list(proposals)
    filtered = [row for row in proposals if row[2] >= min_confidence]
    rows = []
    for det in detections:
        feature = None
        if int(det[5]) in (0, 1) and proposals:
            feature = (0.0, 0.0, 0.0, _reward(det, filtered, sigma))
        rows.append(list(det) + [None, feature])
    return rows


def _inject_one(
    selector: StreamViterbiSelector,
    enriched: list[list[object]],
    proposals: Sequence[tuple[float, float, float]],
) -> list[list[object]]:
    if not proposals:
        return enriched
    predicted_x, predicted_y = selector.predicted_target()
    pool = [
        row for row in proposals
        if row[2] >= AREA_INJECT_MIN_CONF
        and math.hypot(
            row[0] - predicted_x, row[1] - predicted_y
        ) <= AREA_INJECT_RADIUS
    ]
    pool.sort(key=lambda row: -row[2])
    existing = [(float(row[0]), float(row[1])) for row in enriched]
    added = 0
    for x, y, _confidence in pool:
        if any(
            math.hypot(x - ox, y - oy) <= AREA_INJECT_EXISTING_RADIUS
            for ox, oy in existing
        ):
            continue
        existing.append((x, y))
        enriched.append([
            x, y, 0.0, 0.0, 1.0, 1,
            0.0, 0.0, 0.0, None, (0.0, 0.0, 0.0, 1.0),
        ])
        added += 1
        if added >= AREA_INJECT_MAX:
            break
    return enriched


def _primary_candidates(
    detections: Iterable[Sequence[object]],
) -> list[tuple[float, float, float]]:
    rows = [
        (float(det[0]), float(det[1]), float(det[4]))
        for det in detections
        if int(det[5]) in (0, 1)
    ]
    rows.sort(key=lambda row: -row[2])
    return rows[:int(RECENTER_CONFIG["max_candidates"])]


def recenter_point(
    point: Sequence[float],
    candidates: Sequence[tuple[float, float, float]],
) -> tuple[float, float]:
    """Move a causal track point toward the midpoint of an opposing box pair."""
    px, py = float(point[0]), float(point[1])
    anchor = None
    anchor_index = -1
    anchor_distance = 1e9
    for index, candidate in enumerate(candidates):
        if candidate[2] < RECENTER_CONFIG["cmin"]:
            continue
        distance = math.hypot(candidate[0] - px, candidate[1] - py)
        if (distance <= RECENTER_CONFIG["arad"]
                and distance < anchor_distance):
            anchor = candidate
            anchor_index = index
            anchor_distance = distance
    if anchor is None:
        return px, py

    best = None
    for index, candidate in enumerate(candidates):
        if (index == anchor_index
                or candidate[2] < RECENTER_CONFIG["cmin"]):
            continue
        separation = math.hypot(
            anchor[0] - candidate[0], anchor[1] - candidate[1]
        )
        if not (RECENTER_CONFIG["smin"] <= separation
                <= RECENTER_CONFIG["smax"]):
            continue
        ratio = min(anchor[2], candidate[2]) / max(anchor[2], candidate[2])
        if ratio < RECENTER_CONFIG["ratio"]:
            continue
        candidate_distance = math.hypot(
            candidate[0] - px, candidate[1] - py
        )
        if candidate_distance < anchor_distance:
            continue
        midpoint = (
            (anchor[0] + candidate[0]) / 2.0,
            (anchor[1] + candidate[1]) / 2.0,
        )
        midpoint_distance = math.hypot(midpoint[0] - px, midpoint[1] - py)
        if midpoint_distance >= candidate_distance:
            continue
        midpoint_target = (RECENTER_CONFIG["smin"]
                           + RECENTER_CONFIG["smax"]) / 2.0
        key = (ratio, -abs(separation - midpoint_target))
        if best is None or key > best[0]:
            best = (key, midpoint)
    if best is None:
        return px, py
    midpoint_x, midpoint_y = best[1]
    lam = float(RECENTER_CONFIG["lam"])
    return (
        px + lam * (midpoint_x - px),
        py + lam * (midpoint_y - py),
    )


@dataclass(frozen=True)
class LiveFusionResult:
    target: tuple[float, float]
    selected: object
    branches: dict[str, tuple[float, float]]


class LiveLieFusion:
    """Stateful online fusion for one lie-detector run."""

    def __init__(self, start=None, params=None):
        _configure_cpu_inference()
        self.start = tuple(float(value) for value in (start or VITERBI_START))
        self.params = dict(params or {})
        self._primary = StreamViterbiSelector(self.start, self.params)
        self._area_fast = StreamViterbiSelector(
            self.start, {**self.params, **AREA_FAST_PARAMS}
        )
        self._area_wide = StreamViterbiSelector(
            self.start, {**self.params, **AREA_WIDE_PARAMS}
        )
        self._area_deep = StreamViterbiSelector(
            self.start, {**self.params, **AREA_DEEP_PARAMS}
        )
        self._area_inject4 = StreamViterbiSelector(
            self.start, {**self.params, **AREA_INJECT4_PARAMS}
        )
        self._area_inject8 = StreamViterbiSelector(
            self.start, {**self.params, **AREA_INJECT8_PARAMS}
        )
        self._v2style_builder = _TemporalCompositeBuilder(
            clean_reticle=False, dark_base=True
        )

    def predicted_target(self) -> tuple[float, float]:
        """Primary causal prediction used by conditional reticle repair."""
        return self._primary.predicted_target()

    def prepare_temporal(self, raw_frame: np.ndarray) -> np.ndarray | None:
        return self._v2style_builder.update(raw_frame)

    @staticmethod
    def predict_temporal(
        composite: np.ndarray | None
    ) -> list[tuple[float, float, float]]:
        if composite is None:
            return []
        models, _ = _load_models()
        return models.predict(composite)

    def update(
        self,
        primary_detections: Iterable[Sequence[object]],
        v2style_proposals: Sequence[Sequence[float]],
    ) -> LiveFusionResult:
        primary = list(primary_detections)
        v2style = [tuple(float(v) for v in row) for row in v2style_proposals]

        selected = self._primary.update(primary)
        candidates = _primary_candidates(primary)

        fast_rows = _enrich(
            primary,
            v2style,
            sigma=AREA_FAST_SIGMA,
            min_confidence=AREA_FAST_MIN_CONF,
        )
        self._area_fast.update(fast_rows)

        standard_rows = _enrich(
            primary,
            v2style,
            sigma=AREA_WIDE_SIGMA,
            min_confidence=AREA_WIDE_MIN_CONF,
        )
        self._area_wide.update(standard_rows)
        self._area_deep.update(standard_rows)

        inject4_rows = _enrich(
            primary,
            v2style,
            sigma=AREA_INJECT_SIGMA,
            min_confidence=0.0,
        )
        inject4_rows = _inject_one(
            self._area_inject4, inject4_rows, v2style
        )
        self._area_inject4.update(inject4_rows)

        inject8_rows = _enrich(
            primary,
            v2style,
            sigma=AREA_INJECT_SIGMA,
            min_confidence=0.0,
        )
        inject8_rows = _inject_one(
            self._area_inject8, inject8_rows, v2style
        )
        self._area_inject8.update(inject8_rows)

        branches = {
            "area_fast": recenter_point(
                self._area_fast.target, candidates
            ),
            "area_wide": recenter_point(
                self._area_wide.target, candidates
            ),
            "area_deep": recenter_point(
                self._area_deep.target, candidates
            ),
            "area_inject4": recenter_point(
                self._area_inject4.target, candidates
            ),
            "area_inject8": recenter_point(
                self._area_inject8.target, candidates
            ),
            "primary": recenter_point(
                self._primary.target, candidates
            ),
        }
        target = tuple(
            sum(
                weight * branches[name][axis]
                for weight, name in zip(FUSION_WEIGHTS, BRANCH_ORDER)
            )
            for axis in (0, 1)
        )
        return LiveFusionResult(
            target=(float(target[0]), float(target[1])),
            selected=selected,
            branches=branches,
        )

    def update_frame(
        self, raw_frame: np.ndarray, primary_detections: Iterable[Sequence[object]]
    ) -> LiveFusionResult:
        """Run all causal branches for one new raw 750x500 tracking frame."""
        composite = self.prepare_temporal(raw_frame)
        v2style = self.predict_temporal(composite)
        return self.update(primary_detections, v2style)

    def _predict_temporal_for_frame(
        self, raw_frame: np.ndarray
    ) -> list[tuple[float, float, float]]:
        composite = self.prepare_temporal(raw_frame)
        return self.predict_temporal(composite)

    def predict_primary_and_temporal(self, raw_frame: np.ndarray, primary_callable):
        """Run the current frame's two independent CPU models concurrently.

        The temporal builder consumes frames in order on its own worker while
        the primary detector evaluates the already prepared current frame.
        Both results are joined before ``update`` mutates either selector.
        """
        pool = _inference_pool()
        primary_future = pool.submit(primary_callable)
        temporal_future = pool.submit(self._predict_temporal_for_frame, raw_frame)
        primary_result = primary_future.result()
        proposals = temporal_future.result()
        return primary_result, proposals
