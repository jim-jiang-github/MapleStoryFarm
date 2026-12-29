"""Lazy map identification helpers used by the annotation tool.

参考 WzToolkit 的怀旧服「截图找图」：先用 64x64 归一化签名粗筛，
再用 x/y 独立多尺度 NCC 精排。查询图允许是整窗截图或小地图局部，
库图透明区按客户端 UI 底色填充，动态 UI 标记先做掩膜修复。
"""

from __future__ import annotations

import base64
import hashlib
import os
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from .minidata import (iter_minimap_dirs, load_minimap, load_minimap_meta,  # noqa: E402
                       minimap_dir, minimap_root)
THUMB_PX = 64
CLS_BG = 63
VIEWPORTS = 3
HUD_VIEW_WIDTH = 210     # 1366x768 客户端里小地图内容区的最大可见宽度
SCALES_COARSE = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)
SCALES_FINE = (0.7, 0.74, 0.78, 0.82, 0.86, 0.88, 0.9, 0.92, 0.94,
               0.95, 0.96, 0.965, 0.98, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5)
SCALES_SORTED = tuple(sorted(set(SCALES_FINE) | set(SCALES_COARSE)))
_CACHE_VERSION = "minimap-fingerprints-v4"
_INDEX_CACHE = {}
_FINGERPRINT_CACHE = {}
_INDEX_CACHE_LOCK = threading.RLock()


def _fingerprint_cache_signature():
    """Signature of the map resource root and its map directory names.

    Root and subdirectory timestamps are unstable: reading images or writing
    the index file itself changes them.  The directory name list still changes
    when maps are imported, removed, or renamed, while staying stable across
    index writes.
    """
    root = minimap_root()
    digest = hashlib.sha1()
    digest.update(str(root).lower().encode("utf-8", "replace"))
    digest.update(b"|" + _CACHE_VERSION.encode("ascii"))
    try:
        children = sorted(os.scandir(root), key=lambda entry: entry.name)
    except OSError:
        return digest.hexdigest()
    for entry in children:
        if not entry.is_dir():
            continue
        digest.update(entry.name.encode("utf-8", "replace"))
    return digest.hexdigest()


def _fingerprint_cache_dir():
    env = os.environ.get("TIMESAVER_DATA_DIR", "").strip()
    if env:
        base = Path(env)
    else:
        for key in ("APPDATA", "LOCALAPPDATA"):
            value = os.environ.get(key, "").strip()
            if value:
                base = Path(value) / "TimeSaver"
                break
        else:
            base = Path.home() / ".timesaver"
    return base / "cache"


def _fingerprint_cache_path(signature):
    return _fingerprint_cache_dir() / f"{_CACHE_VERSION}_{signature[:16]}.txt"


def _save_fingerprint_cache(signature, mids, names, thumbs):
    """Write the portable plain-text index used by WzToolkit exports."""
    path = _fingerprint_cache_path(signature)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"# {_CACHE_VERSION}\t{signature}\t{len(mids)}\n")
            quantized = np.clip(thumbs, -127, 127).astype(np.int8)
            for idx, mid in enumerate(mids):
                name = str(names[idx]).replace("\t", " ").replace("\r", " ").replace("\n", " ")
                encoded = base64.b64encode(quantized[idx].tobytes()).decode("ascii")
                handle.write(f"{mid}\t{name}\t{encoded}\n")
        os.replace(tmp, path)
    except (OSError, ValueError):
        try:
            tmp.unlink()
        except OSError:
            pass


def _read_fingerprint_text(path, signature):
    """Load a plain-text minimap fingerprint index into memory once.

    WzToolkit writes this file at the end of a batch pathdata export with a
    `-` signature so it stays portable across machines.  Locally generated
    caches store the exact directory signature for invalidation.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            header = handle.readline().rstrip("\r\n").split("\t")
            if len(header) != 3 or header[0] != f"# {_CACHE_VERSION}":
                return None
            stored_sig, count_text = header[1], header[2]
            if stored_sig != "-" and stored_sig != signature:
                return None
            count = int(count_text)
            mids, names, arrays = [], [], []
            expected = VIEWPORTS * THUMB_PX * THUMB_PX
            for line in handle:
                parts = line.rstrip("\r\n").split("\t", 2)
                if len(parts) != 3:
                    return None
                raw = base64.b64decode(parts[2], validate=True)
                if len(raw) != expected:
                    return None
                mids.append(parts[0])
                names.append(parts[1])
                arrays.append(np.frombuffer(
                    raw, dtype=np.int8).reshape(
                        VIEWPORTS, THUMB_PX, THUMB_PX).astype(np.float32))
            if len(mids) != count:
                return None
            thumbs = (np.stack(arrays) if arrays else np.zeros(
                (0, VIEWPORTS, THUMB_PX, THUMB_PX), np.float32))
            return mids, names, thumbs
    except (OSError, ValueError, TypeError):
        return None


def _load_fingerprint_cache(signature):
    exported = _read_fingerprint_text(minimap_root() / "minimap_fingerprints.txt",
                                      signature)
    if exported is not None:
        return exported
    return _read_fingerprint_text(_fingerprint_cache_path(signature), signature)


class MapIdentifier:
    """Scan known minimap canvases and match a HUD crop against them."""

    def __init__(self, quiet=False, fingerprint_only=False):
        self.quiet = bool(quiet)
        self._fingerprint_only = bool(fingerprint_only)
        self.entries = []
        self.mids = []
        self.names = []
        self.canvases = []
        self.thumbs = np.zeros((0, VIEWPORTS, THUMB_PX, THUMB_PX), np.float32)
        self._load_lock = threading.Lock()
        self._loaded = False
        self._subset_cache = {}
        self.current = None

    @staticmethod
    def _norm64(gray):
        thumb = cv2.resize(gray, (THUMB_PX, THUMB_PX),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb -= thumb.mean()
        std = float(thumb.std())
        return thumb / std if std > 1e-3 else thumb

    @staticmethod
    def _views(canvas):
        height, width = canvas.shape
        # 游戏里的小地图只显示完整 canvas 中的一个固定宽度窗口，
        # 宽地图会随人物水平滚动。旧实现只裁高地图，把 340x123 这类
        # 宽地图整张压进 64x64，和画面上 210px 的局部窗口对不上，
        # 很容易误命中其他地图。这里为宽地图预存左/中/右三个窗口。
        if width > HUD_VIEW_WIDTH:
            view_w = HUD_VIEW_WIDTH
            lefts = (0, max(0, (width - view_w) // 2), max(0, width - view_w))
            return [canvas[:, left:left + view_w] for left in lefts]
        view_h = min(height, max(40, int(round(width / 2))))
        if height <= view_h:
            return [canvas] * VIEWPORTS
        tops = (0, (height - view_h) // 2, height - view_h)
        return [canvas[top:top + view_h, :] for top in tops]

    @classmethod
    def _thumbs(cls, canvas):
        return np.stack([np.clip(cls._norm64(view) * 127.0, -127, 127).astype(np.float32)
                         for view in cls._views(canvas)])

    def _ensure_entries(self):
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            signature = _fingerprint_cache_signature()
            with _INDEX_CACHE_LOCK:
                cached = _INDEX_CACHE.get(signature)
                if cached is not None:
                    (self.entries, self.mids, self.names,
                     self.canvases, self.thumbs) = cached
                    self._loaded = True
                    return
                cached_fp = _FINGERPRINT_CACHE.get(signature)
                if cached_fp is None:
                    cached_fp = _load_fingerprint_cache(signature)
                    if cached_fp is not None:
                        _FINGERPRINT_CACHE[signature] = cached_fp
                if self._fingerprint_only and cached_fp is not None:
                    self.mids, self.names, self.thumbs = cached_fp
                    self.entries = []
                    self.canvases = []
                    self._loaded = True
                    return
                self._build_entries()
                cached = (self.entries, self.mids, self.names,
                          self.canvases, self.thumbs)
                _INDEX_CACHE[signature] = cached
                while len(_INDEX_CACHE) > 4:
                    _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
                cached_fp = (list(self.mids), list(self.names), self.thumbs)
                _FINGERPRINT_CACHE[signature] = cached_fp
                while len(_FINGERPRINT_CACHE) > 4:
                    _FINGERPRINT_CACHE.pop(next(iter(_FINGERPRINT_CACHE)))
                _save_fingerprint_cache(signature, *cached_fp)
                if self._fingerprint_only:
                    self.entries = []
                    self.canvases = []

    @staticmethod
    def _build_entry(directory, minimap):
        bgr, alpha = load_minimap(directory, minimap)
        if bgr is None:
            return None
        bgr = bgr.copy()
        bgr[alpha < 128] = CLS_BG
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        cw = max(1, round(minimap["w"] / minimap["sx"]))
        ch = max(1, round(minimap["h"] / minimap["sy"]))
        canvas = cv2.resize(gray, (cw, ch), interpolation=cv2.INTER_AREA)
        return {"map_id": directory.name, "name": minimap.get("name", ""),
                "canvas": canvas, "cw": cw, "ch": ch}

    def _build_entries(self):
        directories = list(iter_minimap_dirs())

        def load_one(directory):
            minimap = load_minimap_meta(directory)
            if minimap is None:
                return None
            return self._build_entry(directory, minimap)

        workers = min(8, max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            loaded = list(pool.map(load_one, directories))
        entries = []
        thumbs = []
        for entry in loaded:
            if entry is None:
                continue
            entries.append(entry)
            thumbs.append(self._thumbs(entry["canvas"]))
        self.entries = entries
        self.mids = [entry["map_id"] for entry in entries]
        self.names = [entry["name"] for entry in entries]
        self.canvases = [entry["canvas"] for entry in entries]
        self.thumbs = np.stack(thumbs) if thumbs else np.zeros(
            (0, VIEWPORTS, THUMB_PX, THUMB_PX), np.float32)
        self._loaded = True

    def _subset_entries(self, map_ids):
        """Load only the requested maps without triggering a full library scan."""
        entries = []
        for mid in dict.fromkeys(str(v or "").strip() for v in map_ids):
            if not mid:
                continue
            cached = self._subset_cache.get(mid)
            if cached is not None:
                entries.append(cached)
                continue
            directory = minimap_dir(mid)
            minimap = load_minimap_meta(directory, map_id=mid) if directory.is_dir() else None
            if minimap is None:
                continue
            entry = self._build_entry(directory, minimap)
            if entry is None:
                continue
            entry["thumb"] = self._thumbs(entry["canvas"])
            self._subset_cache[mid] = entry
            entries.append(entry)
        return entries

    def hud_crop(self, frame, box=None, normalize=True):
        """Return (crop, box) from a manual HUD box or the default window."""
        if box is None:
            box = [9, 104, 217, 214]
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = [max(0, int(value)) for value in box]
        x1, y1 = min(x1, width), min(y1, height)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None, list(box)
        crop = frame[y0:y1, x0:x1]
        return crop, list(box)

    @staticmethod
    def _preprocess(hud):
        query = np.asarray(hud).copy()
        if query.ndim == 3 and query.shape[2] == 4:
            query = cv2.cvtColor(query, cv2.COLOR_BGRA2BGR)
        if query.ndim == 3 and query.shape[2] >= 3:
            blue, green, red = query[:, :, 0], query[:, :, 1], query[:, :, 2]
            marker = (((blue.astype(np.int16) - red.astype(np.int16)) > 90) & (blue > 150)) \
                   | ((red > 225) & (green > 210) & (blue < 70))
            count = int(marker.sum())
            if 0 < count < query.shape[0] * query.shape[1] * 0.05:
                query = cv2.inpaint(query, marker.astype(np.uint8) * 255, 3,
                                    cv2.INPAINT_TELEA)
            gray = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
        else:
            gray = query.copy()
        corners = np.concatenate((gray[:6, :6].ravel(), gray[:6, -6:].ravel(),
                                  gray[-6:, :6].ravel(), gray[-6:, -6:].ravel()))
        background = float(np.median(corners))
        if abs(background - CLS_BG) > 20:
            near = np.abs(gray.astype(np.int16) - background) < 14
            gray = gray.copy()
            gray[near] = np.clip(gray[near].astype(np.int16) + (CLS_BG - background),
                                 0, 255).astype(np.uint8)
        return gray, query

    def fingerprint_matches(self, hud, limit=5, map_ids=None):
        """Rank minimaps using only the precomputed 64x64 fingerprints.

        This is the lightweight map-identification path.  It computes one
        normalized fingerprint for each useful crop shape and performs a
        matrix dot product against the cached map fingerprints.  No scaled
        canvas or template matching is used here.
        """
        out = {"ok": False, "matches": [], "ms": 0.0}
        t0 = time.perf_counter()
        if map_ids is None:
            self._ensure_entries()
            entries = self.entries
            mids = self.mids
            names = self.names
            thumbs = self.thumbs
        else:
            entries = self._subset_entries(map_ids or [])
            mids = [entry["map_id"] for entry in entries]
            names = [entry["name"] for entry in entries]
            thumbs = (np.stack([entry["thumb"] for entry in entries])
                      if entries else np.zeros(
                          (0, VIEWPORTS, THUMB_PX, THUMB_PX), np.float32))
        if hud is None or not mids or (map_ids is not None and not entries):
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        gray, query = self._preprocess(hud)
        crops = self._qcrops(gray, query)
        query_sigs = np.stack([self._norm64(crop).reshape(-1)
                               for crop in crops])
        if float(np.abs(query_sigs[0]).max()) < 1e-3:
            out["msg"] = "截图几乎是纯色（没有可识别的地形）"
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        mat = np.max([
            thumbs[:, view_idx].reshape(len(mids), -1) @ query_sigs.T
            for view_idx in range(VIEWPORTS)
        ], axis=0)
        coarse = mat.max(axis=1)
        order = np.argsort(coarse)[::-1][:max(1, int(limit))]
        for idx in order:
            idx = int(idx)
            crop_idx = int(np.argmax(mat[idx]))
            raw_score = float(coarse[idx])
            out["matches"].append({
                "index": idx,
                "map_id": mids[idx],
                "name": names[idx],
                "score": round(raw_score / (127.0 * THUMB_PX * THUMB_PX), 4),
                "crop_index": crop_idx,
            })
        out["ok"] = bool(out["matches"])
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    @staticmethod
    def _qcrops(gray, query=None):
        height, width = gray.shape
        if width / height > 1.4:
            crops = []
            for top_margin in (0, max(1, round(height * 0.04)),
                               max(1, round(height * 0.08)),
                               max(1, round(height * 0.10)),
                               max(1, round(height * 0.12))):
                for bottom_margin in (0, max(1, round(height * 0.04)),
                                      max(1, round(height * 0.08))):
                    for side_margin in (0, max(1, round(width * 0.01)),
                                        max(1, round(width * 0.02))):
                        y1 = height - bottom_margin if bottom_margin else height
                        x1 = width - side_margin if side_margin else width
                        crop = gray[top_margin:y1, side_margin:x1]
                        if crop.shape[0] >= 8 and crop.shape[1] >= 16:
                            crops.append(crop)
            return crops or [gray]
        crops = [gray]
        if query is not None and query.ndim == 3:
            frame_color = np.array([153, 119, 85])
            distance = np.max(np.abs(query.astype(np.int16) - frame_color), axis=2)
            mask = distance < 18
            rows = np.where(mask.sum(1) >= width * 0.45)[0]
            cols = np.where(mask.sum(0) >= height * 0.25)[0]
            if len(rows) >= 4 and len(cols) >= 2:
                gaps = np.diff(rows)
                gap_idx = int(np.argmax(gaps))
                if gaps[gap_idx] >= 40:
                    y0, y1 = int(rows[gap_idx]) + 1, int(rows[gap_idx + 1])
                    x0, x1 = int(cols[0]) + 1, int(cols[-1])
                    inner_h, inner_w = y1 - y0, x1 - x0
                    if inner_h >= 60 and inner_w >= 120:
                        seen = set()
                        for xm in (0, round(inner_w * 0.03), round(inner_w * 0.05)):
                            for xr in (0, round(inner_w * 0.03)):
                                for ym in (0, round(inner_h * 0.07), round(inner_h * 0.09)):
                                    for yr in (0, round(inner_h * 0.06), round(inner_h * 0.09)):
                                        key = (y0 + ym, y1 - yr, x0 + xm, x1 - xr)
                                        if key in seen:
                                            continue
                                        seen.add(key)
                                        crop = gray[key[0]:key[1], key[2]:key[3]]
                                        if crop.shape[0] >= 60 and crop.shape[1] >= 120:
                                            crops.append(crop)
        if len(crops) > 1:
            return crops
        for frac in (0.35, 0.45, 0.55, 0.65):
            window_h = int(height * frac)
            if window_h < 8:
                continue
            step = max(8, window_h // 6)
            for top in range(0, height - window_h + 1, step):
                crops.append(gray[top:top + window_h, :])
        return crops

    @staticmethod
    def _match_at(query_gray, canvas_gray, scale_x, scale_y):
        query_h, query_w = query_gray.shape
        canvas_h, canvas_w = canvas_gray.shape
        new_w = max(8, int(round(canvas_w * scale_x)))
        new_h = max(8, int(round(canvas_h * scale_y)))
        if new_w < query_w or new_h < query_h:
            return -1.0
        interp = cv2.INTER_AREA if scale_x < 1 and scale_y < 1 else cv2.INTER_LINEAR
        try:
            scaled = cv2.resize(canvas_gray, (new_w, new_h), interpolation=interp)
            return float(cv2.matchTemplate(scaled, query_gray,
                                           cv2.TM_CCOEFF_NORMED).max())
        except cv2.error:
            return -1.0

    @classmethod
    def _score_one(cls, query_gray, canvas_gray, scales, crops=None):
        if query_gray.shape[0] < 8 or query_gray.shape[1] < 8 \
                or canvas_gray.shape[0] < 8 or canvas_gray.shape[1] < 8:
            return None
        if float(canvas_gray.std()) < 8:
            return None
        crops = crops or [query_gray]
        best = -1.0
        for crop in crops:
            for scale_x in scales:
                for scale_y in scales:
                    score = cls._match_at(crop, canvas_gray, scale_x, scale_y)
                    if score > best:
                        best = score
        return best if best > 0 else None

    @staticmethod
    def _nearby_scales(center, radius=2):
        """Return a small fine-scale window around a coarse match result."""
        index = min(range(len(SCALES_SORTED)),
                    key=lambda i: abs(SCALES_SORTED[i] - float(center)))
        return SCALES_SORTED[max(0, index - radius):index + radius + 1]

    @classmethod
    def _score_adaptive(cls, query_gray, canvas_gray):
        """Coarse scale grid followed by one local fine-grid refinement.

        The old full refinement evaluated all 19x19 fine scale pairs for every
        candidate crop.  Most pairs are far away from the coarse result and
        add no useful ranking.  Keeping the same scale ranges while refining
        only the local window cuts that work by roughly six times.
        """
        if query_gray.shape[0] < 8 or query_gray.shape[1] < 8 \
                or canvas_gray.shape[0] < 8 or canvas_gray.shape[1] < 8:
            return None
        if float(canvas_gray.std()) < 8:
            return None
        best = -1.0
        best_x = best_y = 1.0
        for scale_x in SCALES_COARSE:
            for scale_y in SCALES_COARSE:
                score = cls._match_at(query_gray, canvas_gray, scale_x, scale_y)
                if score > best:
                    best = score
                    best_x, best_y = scale_x, scale_y
        fine_x = cls._nearby_scales(best_x)
        fine_y = cls._nearby_scales(best_y)
        for scale_x in fine_x:
            for scale_y in fine_y:
                score = cls._match_at(query_gray, canvas_gray, scale_x, scale_y)
                if score > best:
                    best = score
        return best if best > 0 else None

    def identify(self, hud=None, top_k=5):
        """Best-effort template match against known minimap canvases."""
        t0 = time.perf_counter()
        self._ensure_entries()
        out = {"ok": False, "maps": [], "candidates": [], "ms": 0.0}
        if hud is None or not self.entries:
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        gray, query = self._preprocess(hud)
        crops = self._qcrops(gray, query)
        query_sigs = np.stack([self._norm64(crop).reshape(-1) for crop in crops])
        if float(np.abs(query_sigs[0]).max()) < 1e-3:
            out["msg"] = "截图几乎是纯色（没有可识别的地形）"
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        mat = np.max([self.thumbs[:, view_idx].reshape(len(self.mids), -1) @ query_sigs.T
                      for view_idx in range(VIEWPORTS)], axis=0)
        coarse = mat.max(axis=1)
        top60 = np.argsort(coarse)[::-1][:60]
        crop_indices = {
            self.mids[idx]: [int(pos) for pos in np.argsort(mat[idx])[::-1][:3]]
            for idx in top60
        }

        def rough(idx):
            mid = self.mids[idx]
            crop = crops[crop_indices[mid][0]]
            score = self._score_one(crop, self.canvases[idx], SCALES_COARSE)
            return None if score is None else (score, mid)

        with ThreadPoolExecutor(max_workers=8) as pool:
            rough_results = [item for item in pool.map(rough, top60) if item]
        rough_results.sort(reverse=True)
        top15 = [mid for _, mid in rough_results[:15]]
        top15_set = set(top15)
        rough_by_mid = {mid: score for score, mid in rough_results}
        index_by_mid = {mid: idx for idx, mid in enumerate(self.mids)}

        def refine(mid):
            idx = index_by_mid[mid]
            best = None
            for crop_idx in crop_indices[mid]:
                score = self._score_adaptive(crops[crop_idx], self.canvases[idx])
                if score is not None and (best is None or score > best):
                    best = score
            if best is None:
                return None
            return max(best, rough_by_mid[mid]), mid

        with ThreadPoolExecutor(max_workers=8) as pool:
            refined = [item for item in pool.map(refine, top15) if item]
        for score, mid in rough_results:
            if mid not in top15_set:
                refined.append((score, mid))
        refined.sort(reverse=True)
        for score, mid in refined[:top_k]:
            idx = index_by_mid[mid]
            out["candidates"].append({"map_id": mid, "name": self.names[idx],
                                      "conf": round(float(score), 3)})
        out["maps"] = [item["map_id"] for item in out["candidates"]]
        out["ok"] = bool(out["candidates"])
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    def identify_fast(self, hud, map_ids, top_k=3, stop_at=0.88):
        """Match against a small candidate set without loading all maps."""
        t0 = time.perf_counter()
        entries = self._subset_entries(map_ids or [])
        out = {"ok": False, "maps": [], "candidates": [], "ms": 0.0, "fast": True}
        if hud is None or not entries:
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        gray, query = self._preprocess(hud)
        crops = self._qcrops(gray, query)
        query_sigs = np.stack([self._norm64(crop).reshape(-1) for crop in crops])
        if float(np.abs(query_sigs[0]).max()) < 1e-3:
            out["msg"] = "截图几乎是纯色（没有可识别的地形）"
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return out
        thumbs = np.stack([entry["thumb"] for entry in entries])
        mat = np.max([thumbs[:, view_idx].reshape(len(entries), -1) @ query_sigs.T
                      for view_idx in range(VIEWPORTS)], axis=0)
        coarse = mat.max(axis=1)
        best_maps = np.argsort(coarse)[::-1][:min(6, len(entries))]
        crop_indices = {
            int(idx): [int(pos) for pos in np.argsort(mat[idx])[::-1][:2]]
            for idx in best_maps
        }

        def rough(idx):
            idx = int(idx)
            crop = crops[crop_indices[idx][0]]
            score = self._score_one(crop, entries[idx]["canvas"], SCALES_COARSE)
            return None if score is None else (score, idx)

        rough_results = [item for item in (rough(idx) for idx in best_maps) if item]
        rough_results.sort(reverse=True)
        refined = []
        for score, idx in rough_results[:3]:
            best = score
            for crop_idx in crop_indices[idx][:2]:
                fine = self._score_adaptive(crops[crop_idx], entries[idx]["canvas"])
                if fine is not None and fine > best:
                    best = fine
            refined.append((best, idx))
            if best >= stop_at:
                break
        for item in rough_results[3:]:
            if item[1] not in {idx for _, idx in refined}:
                refined.append(item)
        refined.sort(reverse=True)
        for score, idx in refined[:top_k]:
            entry = entries[int(idx)]
            out["candidates"].append({"map_id": entry["map_id"],
                                      "name": entry["name"],
                                      "conf": round(float(score), 3)})
        out["maps"] = [item["map_id"] for item in out["candidates"]]
        out["ok"] = bool(out["candidates"])
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    def verify(self, frame, hud=None):
        r = self.identify(hud=(hud if hud is not None else frame))
        hit = self.current in r.get("maps", [])
        conf = 0.0
        if hit:
            conf = next((candidate["conf"] for candidate in r["candidates"]
                         if candidate["map_id"] == self.current), 0.0)
        return {"ok": bool(hit), "conf": conf, "maps": r.get("maps", []),
                "ms": r.get("ms", 0.0)}
