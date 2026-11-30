# -*- coding: utf-8 -*-
"""Dump the frame patches and panorama patches used by FlowLocator._verify."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.locator import _ui_mask
from nav.mapdata import MapData, fullmap_path


BASE = "http://127.0.0.1:8765"


def get_json(path: str):
    with urllib.request.urlopen(BASE + path, timeout=3) as res:
        return json.loads(res.read().decode("utf-8"))


def get_image(path: str):
    with urllib.request.urlopen(BASE + path, timeout=3) as res:
        data = res.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    state = get_json("/api/navdbg/state")
    info = state.get("info") or {}
    cam_m = info.get("cam_M")
    map_id = info.get("map_id") or state.get("cfg", {}).get("map_id")
    if not cam_m or not map_id:
        print("no cam_M / map_id")
        return 2
    frame = get_image("/api/snapshot?bars=0&fresh=1")
    if frame is None:
        print("snapshot failed")
        return 2

    md = MapData(map_id)
    pano_path = md.dir / "panorama.jpg"
    if not pano_path.is_file():
        pano_path = fullmap_path(md.dir)
    pano = cv2.imread(str(pano_path), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(md.dir / "valid_mask.png"), cv2.IMREAD_GRAYSCALE)
    if pano is None or valid is None:
        print(f"pano/valid missing: {md.dir}")
        return 2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    H, W = pano.shape[:2]
    tx, ty = float(cam_m[0][2]), float(cam_m[1][2])
    px0, py0 = tx - md.minx, ty - md.miny
    grid = []
    for gy in (0.24, 0.55, 0.82):
        for gx in (0.24, 0.50, 0.76):
            pw, ph = 140, 92
            bx, by = int(gx * w - pw / 2), int(gy * h - ph / 2)
            if bx < 0 or by < 0 or bx + pw > w or by + ph > h:
                continue
            if _ui_mask(gray.shape)[by:by + ph, bx:bx + pw].mean() < 220:
                continue
            grid.append((bx, by, pw, ph))
    grid = grid[:6]

    frame_patches = []
    pano_patches = []
    for bx, by, bw, bh in grid:
        vx, vy = int(round(px0 + bx)), int(round(py0 + by))
        if vx < 0 or vy < 0 or vx + bw > W or vy + bh > H:
            continue
        if valid[vy:vy + bh, vx:vx + bw].mean() < 180:
            continue
        tpl = gray[by:by + bh, bx:bx + bw].copy()
        roi = pano[vy:vy + bh, vx:vx + bw].copy()
        frame_patches.append(tpl)
        pano_patches.append(roi)
        if len(frame_patches) >= 4:
            break
    if not frame_patches:
        print("no valid patches at current camera M")
        return 2

    def stack(images, vertical=False):
        border = [cv2.copyMakeBorder(img, 1, 1, 1, 1,
                                     cv2.BORDER_CONSTANT, (0, 255, 0))
                  for img in images]
        if vertical:
            return np.vstack(border)
        return np.hstack(border)

    out_dir = ROOT / "webui"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fpath = out_dir / f"flow_debug_frame_{stamp}.png"
    ppath = out_dir / f"flow_debug_pano_{stamp}.png"
    cv2.imwrite(str(fpath), stack(frame_patches))
    cv2.imwrite(str(ppath), stack(pano_patches))
    print(f"frame_patches={fpath}")
    print(f"pano_patches={ppath}")
    print(f"cam_M=({tx:.1f}, {ty:.1f}) pano_origin=({md.minx:g}, {md.miny:g}) patches={len(frame_patches)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
