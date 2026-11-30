# -*- coding: utf-8 -*-
"""Generate terrain-annotation-based locator masks for visual review."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.mapdata import MapData, fullmap_path


HEIGHTS = (60, 100, 140, 180)
OUT_DIR = ROOT / "tools" / "terrain_mask_candidates"


def _pano_path(md: MapData) -> Path:
    pano = md.dir / "panorama.jpg"
    return pano if pano.is_file() else fullmap_path(md.dir)


def build_mask(md: MapData, shape: tuple[int, int], below: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for seg in md.footholds:
        x1, y1 = md.w2p(seg["x1"], seg["y1"])
        x2, y2 = md.w2p(seg["x2"], seg["y2"])
        poly = np.array([
            [x1, y1],
            [x2, y2],
            [x2, y2 + below],
            [x1, y1 + below],
        ], np.int32)
        cv2.fillPoly(mask, [poly], 255)
    for item in md.ropes + md.ladders:
        center_x, upper_y = md.w2p(item["x"], item["y1"])
        _, lower_y = md.w2p(item["x"], item["y2"])
        left = int(center_x - 14)
        right = int(center_x + 14)
        top = int(min(upper_y, lower_y))
        bottom = int(max(upper_y, lower_y) + below)
        cv2.rectangle(mask, (left, top), (right, bottom), 255, -1)
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return mask


def main() -> None:
    md = MapData(102000000)
    pano = cv2.imread(str(_pano_path(md)), cv2.IMREAD_GRAYSCALE)
    if pano is None:
        raise FileNotFoundError(_pano_path(md))
    real_terrain = cv2.threshold(pano, 8, 255, cv2.THRESH_BINARY)[1]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_width = 840
    preview_height = int(pano.shape[0] * preview_width / pano.shape[1])
    preview_tiles = []
    for below in HEIGHTS:
        mask = cv2.bitwise_and(build_mask(md, pano.shape, below), real_terrain)
        cv2.imwrite(str(OUT_DIR / f"valid_mask_h{below}.png"), mask)
        overlay = cv2.cvtColor(pano, cv2.COLOR_GRAY2BGR)
        overlay[mask > 0] = (
            overlay[mask > 0] * 0.45 + np.array([0, 160, 255]) * 0.55
        ).astype(np.uint8)
        cv2.imwrite(str(OUT_DIR / f"preview_h{below}.png"), overlay)
        tile = cv2.resize(overlay, (preview_width, preview_height),
                          interpolation=cv2.INTER_AREA)
        label = np.full((42, preview_width, 3), 28, np.uint8)
        cv2.putText(label, f"terrain + {below}px", (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        preview_tiles.append(np.vstack((label, tile)))
    row1 = np.hstack(preview_tiles[:2])
    row2 = np.hstack(preview_tiles[2:])
    cv2.imwrite(str(OUT_DIR / "contact_sheet.png"), np.vstack((row1, row2)))
    print(OUT_DIR)


if __name__ == "__main__":
    main()
