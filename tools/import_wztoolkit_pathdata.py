# -*- coding: utf-8 -*-
"""把 wztoolkit-pathdata v1 导出目录转换成 nav/data_wzt/<map_id> 试验数据。

用法：
    python tools/import_wztoolkit_pathdata.py C:\\path\\to\\export [map_id]

生成：map.json / minimap.json / minimap_canvas.png / panorama.jpg / valid_mask.png
不改运行时 nav/data/<map_id>；已有目录不会被覆盖。
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


CANVAS_W, CANVAS_H = 211, 196
CANVAS_OFFSET = (10, 25)
BG = 45  # 与旧 HUD 合成底色 #2d2d2d 一致


def main():
    src = Path(sys.argv[1]).resolve()
    ann = json.loads((src / "annotations.json").read_text(encoding="utf-8"))
    map_id = sys.argv[2] if len(sys.argv) > 2 else ann["map_id"]
    dst = Path(__file__).resolve().parents[1] / "nav" / "data_wzt" / map_id
    if dst.exists():
        raise SystemExit(f"{dst} 已存在，先手动备份/删除")

    fm = ann["fullmap"]
    mm = ann["minimap"]

    foothold = [
        {
            "id": f["id"],
            "x1": f["world"][0], "y1": f["world"][1],
            "x2": f["world"][2], "y2": f["world"][3],
            "prev": f["prev"], "next": f["next"], "layer": f["layer"],
        }
        for f in ann["footholds"]
    ]
    rope, ladder = [], []
    for r in ann["ladders_ropes"]:
        x, y1, y2 = r["world"]
        item = {"x": x, "y1": y1, "y2": y2, "l": 0}
        (rope if r["type"] == "rope" else ladder).append(item)

    map_json = {
        "map_id": int(map_id),
        "map_name": ann.get("name", ""),
        "street_name": ann.get("street_name", ""),
        "minx": fm["minx"], "miny": fm["miny"], "scale": fm["s"],
        "size": [fm["w"], fm["h"]],
        "foothold": foothold, "rope": rope, "ladder": ladder,
    }

    # 小地图：原始 minimap.png 是 (world+offset)/scale*(sx,sy)。
    # 先还原到 scale=16 的 1:1 尺寸，再贴到 HUD 可滑窗的 211x196 底图上。
    mini = cv2.imread(str(src / mm["file"]), cv2.IMREAD_UNCHANGED)
    if mini is None:
        raise SystemExit(f"读不到 {src / mm['file']}")
    w = round(mm["w"] / mm["sx"])
    h = round(mm["h"] / mm["sy"])
    if mini.shape[2] == 4:
        alpha = mini[:, :, 3:4] / 255.0
        mini = (mini[:, :, :3] * alpha + BG * (1 - alpha)).astype(np.uint8)
    mini = cv2.resize(mini, (w, h), interpolation=cv2.INTER_AREA)
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, np.uint8)
    ox, oy = CANVAS_OFFSET
    dst.mkdir(parents=True, exist_ok=True)
    canvas[oy:oy + h, ox:ox + w] = mini
    cv2.imwrite(str(dst / "minimap_canvas.png"), canvas)

    minimap_json = {
        "map_id": int(map_id),
        "source": "wztoolkit-pathdata v1 (minimap.png 还原到 scale=16)",
        "canvas_size": [CANVAS_W, CANVAS_H],
        "cx": mm["center_x"] + ox * mm["scale"],
        "cy": mm["center_y"] + oy * mm["scale"],
        "scale": mm["scale"],
        "hud_box": [9, 104, 217, 214],
        "hud_ref_size": [1368, 800],
        "player_rgb": {"r_min": 230, "g_min": 200, "b_max": 110, "area_min": 6},
        "player_screen_frac": [0.485, 0.505],
    }

    full = cv2.imread(str(src / "fullmap_nobg.png"), cv2.IMREAD_COLOR)
    if full is None:
        raise SystemExit("读不到 fullmap_nobg.png")
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(dst / "panorama.jpg"), gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    valid = np.where(gray > 8, 255, 0).astype(np.uint8)
    cv2.imwrite(str(dst / "valid_mask.png"), valid)

    (dst / "map.json").write_text(
        json.dumps(map_json, ensure_ascii=False, indent=1), encoding="utf-8")
    (dst / "minimap.json").write_text(
        json.dumps(minimap_json, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成：{dst}  foothold={len(foothold)} rope={len(rope)} ladder={len(ladder)}")
    print(f"minimap: {mm['w']}x{mm['h']} -> {w}x{h} @({ox},{oy}) cx={minimap_json['cx']} cy={minimap_json['cy']}")


if __name__ == "__main__":
    main()
