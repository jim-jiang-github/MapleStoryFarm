# -*- coding: utf-8 -*-
"""地图候选怪物识别：根据当前地图，只在候选怪物原型里做最近邻匹配。

第一版使用 WzToolkit 导出的 HOG + 颜色直方图特征，不启动额外模型或线程。
识别结果只写进轨迹的 species 字段，供显示和统计使用；现有 name 仍是
mob / boss，挂机目标筛选和攻击逻辑不受影响。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from infra import jsonstore
from infra import paths as apppaths

MOB_CLASS_NAMES = frozenset({"mob", "boss"})
INDEX_NAME = "monster_species"
OVERRIDES_NAME = "map_overrides.json"
CONF_FILE = apppaths.data_file("speciesconf.json")
CONFIG_VERSION = 2
DEFAULT_MIN_SCORE = 0.42
DEFAULT_MIN_MARGIN = 0.005
LEGACY_MIN_MARGIN = 0.04
_HOG = None
_INDEX = None
_INDEX_ERROR = ""
_LOCK = threading.Lock()


def _clamp_score(value, default: float = 0.42) -> float:
    try:
        return min(0.95, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


def _clamp_int(value, low: int, high: int) -> int:
    try:
        return min(high, max(low, int(value)))
    except (TypeError, ValueError):
        return low


def _load_conf() -> dict:
    data = jsonstore.read_json(CONF_FILE, default={}) or {}
    try:
        version = int(data.get("version", 1) or 1)
    except (TypeError, ValueError):
        version = 1
    legacy_margin = version < 2
    margin_default = LEGACY_MIN_MARGIN if legacy_margin else DEFAULT_MIN_MARGIN
    margin = data.get("min_margin", margin_default)
    if legacy_margin:
        try:
            if abs(float(margin) - LEGACY_MIN_MARGIN) < 1e-9:
                margin = DEFAULT_MIN_MARGIN
        except (TypeError, ValueError):
            margin = DEFAULT_MIN_MARGIN
    return {
        "version": CONFIG_VERSION,
        "enabled": bool(data.get("enabled", False)),
        "min_score": _clamp_score(data.get("min_score"), DEFAULT_MIN_SCORE),
        "min_margin": _clamp_score(margin, DEFAULT_MIN_MARGIN),
        "vote_window": _clamp_int(data.get("vote_window", 5), 1, 12),
        "min_votes": _clamp_int(data.get("min_votes", 2), 1, 6),
        "interval_s": _clamp_score(data.get("interval_s"), 0.35),
    }


def set_enabled(enabled: bool) -> bool:
    """保存用户开关；检测线程每帧读取配置，无需重启或重载模型。"""
    conf = _load_conf()
    conf["enabled"] = bool(enabled)
    jsonstore.write_json(CONF_FILE, conf)
    return conf["enabled"]


def normalize_map_id(value) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.zfill(9) if text.isdigit() else text


def current_map_id() -> str:
    """Read the map already identified by navui, without starting anything."""
    try:
        from navui import feature as navfeature
    except Exception:                        # noqa: BLE001 - nav feature is optional
        return ""
    dbg = getattr(getattr(navfeature, "navdbg", None), "dbg", None)
    if dbg is None:
        return ""
    try:
        with dbg.lock:
            value = getattr(dbg, "map_id", "") or (getattr(dbg, "cfg", {}) or {}).get("map_id")
            return normalize_map_id(value)
    except Exception:                        # noqa: BLE001 - nav may be reloading
        return ""


class _FallbackHOG:
    """NumPy implementation of OpenCV 4's default 64x64 HOG descriptor.

    OpenCV 5 removed ``cv2.HOGDescriptor`` from some Python builds. The index
    prototypes were extracted with that descriptor, so this fallback follows
    its block layout, Gaussian weighting, L2-Hys normalization and cell
    interpolation closely enough to produce the same 1764-dim vector.
    """
    BINS = 9
    CELL = 8
    BLOCK = 16
    STRIDE = 8
    SIGMA = 4.0
    SIZE = 64
    BLOCKS = (SIZE - BLOCK) // STRIDE + 1

    def __init__(self):
        (self._block_index, self._pixel_index,
         self._cell_offsets, self._weights) = self._build_tables()

    @classmethod
    def _build_tables(cls):
        g = np.arange(cls.BLOCK, dtype=np.float32) - cls.BLOCK * 0.5
        weights = np.exp(-(g[:, None] ** 2 + g[None, :] ** 2)
                         / (2 * cls.SIGMA ** 2)).astype(np.float32)
        block_index = []
        pixel_index = []
        cell_offsets = []
        cell_weights = []
        for bx in range(cls.BLOCKS):
            for by in range(cls.BLOCKS):
                for x in range(cls.BLOCK):
                    for y in range(cls.BLOCK):
                        cell_x = (x + 0.5) / cls.CELL - 0.5
                        cell_y = (y + 0.5) / cls.CELL - 0.5
                        x0, y0 = int(np.floor(cell_x)), int(np.floor(cell_y))
                        x1, y1 = x0 + 1, y0 + 1
                        fx, fy = cell_x - x0, cell_y - y0

                        if 0 <= x0 < 2 and 0 <= x1 < 2:
                            if 0 <= y0 < 2 and 0 <= y1 < 2:
                                pairs = ((x0, y0, (1 - fx) * (1 - fy)),
                                         (x1, y0, fx * (1 - fy)),
                                         (x0, y1, (1 - fx) * fy),
                                         (x1, y1, fx * fy))
                            elif 0 <= y0 < 2:
                                pairs = ((x0, y0, (1 - fx) * (1 - fy)),
                                         (x1, y0, fx * (1 - fy)))
                            else:
                                pairs = ((x0, y1, (1 - fx) * fy),
                                         (x1, y1, fx * fy))
                        else:
                            if 0 <= x0 < 2:
                                fx, x1 = 1 - fx, x0
                            if 0 <= y0 < 2 and 0 <= y1 < 2:
                                pairs = ((x1, y0, fx * (1 - fy)),
                                         (x1, y1, fx * fy))
                            elif 0 <= y0 < 2:
                                pairs = ((x1, y0, fx * (1 - fy)),)
                            else:
                                pairs = ((x1, y1, fx * fy),)

                        offsets = [0] * 4
                        hist_weights = [0.0] * 4
                        for slot, (cx, cy, share) in enumerate(pairs):
                            offsets[slot] = (cx * 2 + cy) * cls.BINS
                            hist_weights[slot] = float(weights[y, x]) * share
                        block_index.append(bx * cls.BLOCKS + by)
                        pixel_index.append((by * cls.STRIDE + y) * cls.SIZE
                                           + bx * cls.STRIDE + x)
                        cell_offsets.append(offsets)
                        cell_weights.append(hist_weights)
        return (np.asarray(block_index),
                np.asarray(pixel_index),
                np.asarray(cell_offsets, dtype=np.int64),
                np.asarray(cell_weights, dtype=np.float32))

    def compute(self, image):
        gray = np.asarray(image, dtype=np.uint8)
        padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
        dx = padded[1:-1, 2:].astype(np.float32) - padded[1:-1, :-2].astype(np.float32)
        dy = padded[2:, 1:-1].astype(np.float32) - padded[:-2, 1:-1].astype(np.float32)
        magnitude = np.empty_like(dx)
        angle = np.empty_like(dx)
        cv2.cartToPolar(dx, dy, magnitude, angle, angleInDegrees=False)

        scaled = angle.astype(np.float32) * np.float32(self.BINS / np.pi) - np.float32(0.5)
        bin_index = np.floor(scaled).astype(np.int32)
        fraction = (scaled - bin_index).astype(np.float32)
        grad_a = (magnitude * (1 - fraction)).reshape(-1)
        grad_b = (magnitude * fraction).reshape(-1)
        bin_a = (bin_index % self.BINS).reshape(-1)
        bin_b = ((bin_index + 1) % self.BINS).reshape(-1)

        targets = np.empty((len(self._pixel_index), 4, 2), dtype=np.int64)
        targets[:, :, 0] = self._cell_offsets + bin_a[self._pixel_index][:, None]
        targets[:, :, 1] = self._cell_offsets + bin_b[self._pixel_index][:, None]
        values = np.empty((len(self._pixel_index), 4, 2), dtype=np.float32)
        values[:, :, 0] = grad_a[self._pixel_index][:, None] * self._weights
        values[:, :, 1] = grad_b[self._pixel_index][:, None] * self._weights

        histograms = np.zeros((self.BLOCKS * self.BLOCKS, 4 * self.BINS),
                              dtype=np.float32)
        blocks = np.broadcast_to(self._block_index[:, None, None], targets.shape)
        np.add.at(histograms, (blocks, targets), values)

        out = []
        for histogram in histograms:
            scale = 1.0 / (np.sqrt(np.sum(histogram * histogram)) + histogram.size * 0.1)
            clipped = np.minimum(histogram * scale, 0.2)
            scale = 1.0 / (np.sqrt(np.sum(clipped * clipped)) + 1e-3)
            out.append(clipped * scale)
        return np.concatenate(out).astype(np.float32)


def _hog():
    global _HOG
    if _HOG is None:
        if hasattr(cv2, "HOGDescriptor"):
            _HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        else:
            _HOG = _FallbackHOG()
    return _HOG


def feature_vector(image_bgr) -> "np.ndarray | None":
    """Extract the same 1828-dim descriptor used by WzToolkit mob_features."""
    from PIL import Image

    if image_bgr is None or not hasattr(image_bgr, "shape"):
        return None
    height, width = image_bgr.shape[:2]
    if height <= 0 or width <= 0:
        return None
    if image_bgr.ndim == 2:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image_bgr[:, :, :3], cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb).convert("RGBA")

    size = 64
    scale = min(size / im.width, size / im.height)
    nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((nw, nh))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(im, ((size - nw) // 2, (size - nh) // 2))
    arr = np.asarray(canvas)
    alpha = arr[:, :, 3]
    bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    bgr[alpha < 16] = 0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    shape = _hog().compute(gray).reshape(-1).astype(np.float32)
    mask = (alpha >= 16).astype(np.uint8)
    color = cv2.calcHist([bgr], [0, 1, 2], mask, [4, 4, 4],
                         [0, 256, 0, 256, 0, 256]).reshape(-1).astype(np.float32)
    color_sum = float(color.sum())
    if color_sum > 0:
        color /= color_sum
    vec = np.concatenate([shape, color])
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.astype(np.float32)


class _Index:
    def __init__(self):
        base = Path(apppaths.model_dir(INDEX_NAME))
        catalog_path = base / "catalog.json"
        prototype_path = base / "prototypes.npy"
        with catalog_path.open("r", encoding="utf-8-sig") as fh:
            self.catalog = json.load(fh)
        self.prototypes = np.load(prototype_path, mmap_mode="r")
        self.order = [str(v) for v in self.catalog.get("mob_order", [])]
        self.mobs = self.catalog.get("mobs") or {}
        self.aliases = self.catalog.get("aliases") or {}
        self.maps = dict(self.catalog.get("maps") or {})
        overrides_path = base / OVERRIDES_NAME
        self.overrides = self._load_overrides(overrides_path)
        self.min_margins = {
            str(mob_id): _clamp_score(value, 0.0)
            for mob_id, value in (self.catalog.get("min_margins") or {}).items()
        }
        self.min_margins.update(self._load_min_margins(overrides_path))
        for map_id, mob_ids in self.overrides.items():
            if mob_ids:
                self.maps[map_id] = mob_ids
            else:
                self.maps.pop(map_id, None)
        self.rows = {mob_id: i for i, mob_id in enumerate(self.order)}
        self.map_id = ""
        self.candidate_ids = []
        self.candidate_matrix = None
        self.votes = {}
        self.last_run = {}
        self.last_result = {}

    @staticmethod
    def _load_overrides(path: Path) -> dict:
        """Curated map candidates that supersede stale exported data."""
        if not path.is_file():
            return {}
        try:
            with path.open("r", encoding="utf-8-sig") as fh:
                doc = json.load(fh)
        except Exception:                    # noqa: BLE001 - optional override
            return {}
        raw_maps = doc.get("maps") if isinstance(doc, dict) else doc
        if not isinstance(raw_maps, dict):
            return {}
        out = {}
        for raw_map_id, raw_ids in raw_maps.items():
            map_id = normalize_map_id(raw_map_id)
            if not map_id or not isinstance(raw_ids, list):
                continue
            mob_ids = []
            for value in raw_ids:
                if isinstance(value, dict):
                    value = value.get("id") or value.get("mob_id")
                mob_id = str(value or "").strip()
                if mob_id and mob_id not in mob_ids:
                    mob_ids.append(mob_id)
            out[map_id] = mob_ids
        return out

    @staticmethod
    def _load_min_margins(path: Path) -> dict:
        """Per-mob margin guards for classes that are easy to confuse."""
        if not path.is_file():
            return {}
        try:
            with path.open("r", encoding="utf-8-sig") as fh:
                doc = json.load(fh)
        except Exception:                    # noqa: BLE001 - optional override
            return {}
        if not isinstance(doc, dict):
            return {}
        out = {}
        for raw_id, value in (doc.get("min_margins") or {}).items():
            mob_id = str(raw_id or "").strip()
            if mob_id:
                out[mob_id] = _clamp_score(value, 0.0)
        return out

    @staticmethod
    def _local_map_candidates(map_id: str) -> list:
        """Read monster spawns from the imported map annotations."""
        if not map_id:
            return []
        doc = None
        for root in (apppaths.navdata_dir(), apppaths.mapdata_dir()):
            path = Path(root) / map_id / "annotations.json"
            try:
                with path.open("r", encoding="utf-8-sig") as fh:
                    doc = json.load(fh)
                break
            except Exception:                # noqa: BLE001 - map data is optional
                continue
        if doc is None:
            return []
        out = []
        for life in doc.get("life_points") or []:
            if str(life.get("type") or "").lower() not in {"m", "monster"}:
                continue
            mob_id = str(life.get("id") or "").strip()
            if mob_id and mob_id not in out:
                out.append(mob_id)
        return out

    def set_map(self, map_id: str) -> None:
        map_id = normalize_map_id(map_id)
        if map_id == self.map_id:
            return
        self.map_id = map_id
        self.votes.clear()
        self.last_run.clear()
        self.last_result.clear()
        self.candidate_ids = []
        self.candidate_matrix = None
        if map_id in self.overrides:
            raw = self.overrides[map_id]
        else:
            raw = self._local_map_candidates(map_id) or self.maps.get(map_id) or []
        for mob_id in raw:
            visual = str(self.aliases.get(mob_id, mob_id))
            row = self.rows.get(visual, self.rows.get(str(mob_id)))
            if row is None or row in self.candidate_ids:
                continue
            self.candidate_ids.append(row)
        if self.candidate_ids:
            self.candidate_matrix = np.asarray(
                self.prototypes[self.candidate_ids], dtype=np.float32)

    def forget_missing(self, active_tids) -> None:
        active = set(active_tids)
        for tid in list(self.votes):
            if tid not in active:
                self.votes.pop(tid, None)
                self.last_run.pop(tid, None)
                self.last_result.pop(tid, None)

    def classify(self, tid, crop, conf):
        if self.candidate_matrix is None or not len(self.candidate_ids):
            return None
        now = time.monotonic()
        interval = float(conf.get("interval_s", 0.35))
        cached = self.last_result.get(tid)
        if cached is not None and now - self.last_run.get(tid, 0.0) < interval:
            return cached
        self.last_run[tid] = now
        vec = feature_vector(crop)
        if vec is None:
            return None
        scores = self.candidate_matrix @ vec
        order = np.argsort(-scores)
        top = int(order[0])
        score = float(scores[top])
        margin = (score - float(scores[int(order[1])])) if len(order) > 1 else 1.0
        raw_id = self.order[self.candidate_ids[top]]
        required_margin = max(conf["min_margin"], self.min_margins.get(raw_id, 0.0))
        accepted = score >= conf["min_score"] and margin >= required_margin
        raw = raw_id if accepted else None

        history = self.votes.setdefault(tid, deque(maxlen=conf["vote_window"]))
        history.append(raw)
        counts = Counter(v for v in history if v)
        best, best_count = (counts.most_common(1) or [(None, 0)])[0]
        state = "ok"
        if best_count < conf["min_votes"]:
            best, state = None, "voting"
        elif not accepted:
            state = "low_conf"

        info = self.mobs.get(best or raw_id) or {}
        result = {
            "id": best or raw_id,
            "name": str(info.get("name") or ""),
            "score": round(score, 3),
            "margin": round(margin, 3),
            "state": state,
            "raw_id": raw_id,
            "raw_accepted": bool(accepted),
            "required_margin": round(required_margin, 3),
        }
        self.last_result[tid] = result
        return result


def _index():
    global _INDEX, _INDEX_ERROR
    with _LOCK:
        if _INDEX is None and not _INDEX_ERROR:
            try:
                _INDEX = _Index()
            except Exception as exc:            # noqa: BLE001 - missing index is normal
                _INDEX_ERROR = f"{type(exc).__name__}: {exc}"
        return _INDEX


def status() -> dict:
    conf = _load_conf()
    idx = _index()
    data = {
        "enabled": conf["enabled"] and idx is not None,
        "configured": conf["enabled"],
        "available": idx is not None,
        "map_id": normalize_map_id(current_map_id()),
        "candidates": len(idx.candidate_ids) if idx else 0,
        "overrides": len(getattr(idx, "overrides", {})) if idx else 0,
        "min_score": conf["min_score"],
        "min_margin": conf["min_margin"],
    }
    if _INDEX_ERROR:
        data["reason"] = _INDEX_ERROR
    elif not conf["enabled"]:
        data["reason"] = "disabled"
    elif idx is None:
        data["reason"] = "index unavailable"
    elif not data["candidates"]:
        data["reason"] = "no candidates for current map"
    return data


def _crop_mob(frame, box):
    x1, y1, x2, y2 = [float(v) for v in box]
    if not (x2 > x1 and y2 > y1):
        return None
    height, width = frame.shape[:2]
    margin = 0.08 * max(x2 - x1, y2 - y1)
    x1 = max(0, int(math.floor(x1 - margin)))
    y1 = max(0, int(math.floor(y1 - margin)))
    x2 = min(width, int(math.ceil(x2 + margin)))
    y2 = min(height, int(math.ceil(y2 + margin)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame[y1:y2, x1:x2]


def classify_tracks(frame, tracks, map_id=None):
    """Attach species fields to tracks. Returns a compact status summary."""
    conf = _load_conf()
    idx = _index()
    if not conf["enabled"] or idx is None:
        for tr in tracks:
            tr["species_id"] = None
            tr["species_name"] = ""
            tr["species_conf"] = None
            tr["species_state"] = "disabled"
        return status()

    idx.set_map(map_id if map_id is not None else current_map_id())
    active = []
    for tr in tracks:
        if tr.get("name") not in MOB_CLASS_NAMES:
            continue
        active.append(tr.get("tid"))
        crop = _crop_mob(frame, tr.get("box") or [0, 0, 0, 0])
        result = idx.classify(tr.get("tid"), crop, conf)
        if result is None:
            tr["species_id"] = None
            tr["species_name"] = ""
            tr["species_conf"] = None
            tr["species_state"] = "no_candidate"
            continue
        tr["species_id"] = result["id"]
        tr["species_name"] = result["name"]
        tr["species_conf"] = result["score"]
        tr["species_state"] = result["state"]
        tr["species_margin"] = result["margin"]
    idx.forget_missing(active)
    return status()
