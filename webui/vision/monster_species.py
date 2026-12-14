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
CONF_FILE = apppaths.data_file("speciesconf.json")
_HOG = None
_INDEX = None
_INDEX_ERROR = ""
_LOCK = threading.Lock()


def _load_conf() -> dict:
    data = jsonstore.read_json(CONF_FILE, default={}) or {}
    return {
        "enabled": bool(data.get("enabled", True)),
        "min_score": _clamp_score(data.get("min_score", 0.42)),
        "min_margin": _clamp_score(data.get("min_margin", 0.04)),
        "vote_window": _clamp_int(data.get("vote_window", 5), 1, 12),
        "min_votes": _clamp_int(data.get("min_votes", 2), 1, 6),
        "interval_s": _clamp_score(data.get("interval_s", 0.35)),
    }


def _clamp_score(value) -> float:
    try:
        return min(0.95, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.42


def _clamp_int(value, low: int, high: int) -> int:
    try:
        return min(high, max(low, int(value)))
    except (TypeError, ValueError):
        return low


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


def _hog():
    global _HOG
    if _HOG is None:
        _HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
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
        self.maps = self.catalog.get("maps") or {}
        self.rows = {mob_id: i for i, mob_id in enumerate(self.order)}
        self.map_id = ""
        self.candidate_ids = []
        self.candidate_matrix = None
        self.votes = {}
        self.last_run = {}
        self.last_result = {}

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
        raw = self.maps.get(map_id) or []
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
        accepted = score >= conf["min_score"] and margin >= conf["min_margin"]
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
        "available": idx is not None,
        "map_id": normalize_map_id(current_map_id()),
        "candidates": len(idx.candidate_ids) if idx else 0,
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
