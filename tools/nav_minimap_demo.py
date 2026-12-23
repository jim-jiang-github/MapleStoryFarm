# -*- coding: utf-8 -*-
"""小地图两级定位可视化验收。

    python tools/nav_minimap_demo.py [截图路径] x0,y0,x1,y1 [地图号]

小地图内容区必须由手动框选给出，不再自动探测。在真实截图上画出：
  - 黄圈：小地图里识别到的玩家黄点
  - 蓝框：蓝色称号牌（名牌精定位）
  - 红十字：名牌换算出的精确人物世界坐标（反投到屏幕）
  - 绿线 / 青线 / 橙线：投影到画面的可站立地面 / 绳索 / 梯子
产物写到 .tmp/image/nav/ 下，不依赖游戏窗口、模型、硬件。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nav import NavPipeline, Overlay  # noqa: E402

OUT = ROOT / ".tmp/image" / "nav"
OUT.mkdir(parents=True, exist_ok=True)
DEFAULT_SHOT = OUT / "shot.jpg"


def main():
    shot_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SHOT
    if not shot_path.exists():
        print(f"找不到截图 {shot_path}")
        return 1
    if len(sys.argv) <= 2:
        print("用法：python tools/nav_minimap_demo.py <截图> x0,y0,x1,y1 [地图号]")
        return 1
    try:
        box = [int(v) for v in sys.argv[2].split(",")]
    except ValueError:
        print("框选格式应为 x0,y0,x1,y1")
        return 1
    frame = cv2.imread(str(shot_path))
    print(f"截图 {frame.shape[1]}x{frame.shape[0]}  <- {shot_path}")

    map_id = (sys.argv[3] if len(sys.argv) > 3
              else os.environ.get("NAV_MAP_ID", "102000000"))
    nav = NavPipeline(map_id)
    ok, why = nav.set_hud_box(box)
    if not ok:
        print(f"手动框选无效：{why}")
        return 2
    t0 = time.perf_counter()
    st = nav.update(frame)
    print(f"首帧 {st['ms']:.1f}ms  mode={st['mode']}")
    print(f"  小地图: ok={st['mini']['ok']} conf={st['mini']['conf']} "
          f"hud={st['mini']['hud']} win={st['mini']['win']} "
          f"dot={st['mini']['dot']} canvas={st['mini']['canvas']} "
          f"world={st['mini']['world']}")
    print(f"  相机:   ok={st['cam']['ok']} conf={st['cam']['conf']} "
          f"M={st['cam']['M']} view={tuple(round(v) for v in st['cam']['view']) if st['cam']['view'] else None}")
    print(f"  名牌:   ok={st['plate']['ok']} box={st['plate']['box']} "
          f"screen={st['plate']['screen']}")
    print(f"  人物:   world={st['player_world']} source={st['player_source']} "
          f"consistent={st['consistent']}")
    if not st["ok"]:
        print("相机定位失败，终止")
        return 2

    # 稳态耗时
    results = [nav.update(frame) for _ in range(10)]
    ts = [item["ms"] for item in results]
    print(f"稳态 10 帧平均 {np.mean(ts):.1f}ms / 最大 {max(ts):.1f}ms  "
          f"(matches={results[-1]['cam'].get('matches', 0)})")

    vis = frame.copy()
    mini, plate, cam = st["mini"], st["plate"], st["cam"]

    # 1) 玩家黄点（在手动框选的 HUD 内容区里的位置）
    if mini["hud"] and mini["dot"]:
        x0, y0 = mini["hud"][0], mini["hud"][1]
        u, v = mini["dot"]
        # hud 框可能被归一化过，按参考尺寸映射回去
        bw, bh = mini["hud"][2] - x0, mini["hud"][3] - y0
        sx, sy = bw / nav.mini.ref_cw, bh / nav.mini.ref_ch
        px, py = int(x0 + u * sx), int(y0 + v * sy)
        cv2.circle(vis, (px, py), 9, (0, 235, 255), 2)
        cv2.putText(vis, "player dot", (px + 12, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 235, 255), 1, cv2.LINE_AA)
    # 2) 名牌框（蓝）
    if plate["box"]:
        bx, by, bw, bh = plate["box"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 160, 0), 2)
        cv2.putText(vis, "name plate", (bx, max(12, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1, cv2.LINE_AA)
    # 3) 精确人物世界坐标反投到屏幕（红十字）
    if st["player_world"]:
        p = nav.to_screen(*st["player_world"])
        if p:
            px, py = int(round(p[0])), int(round(p[1]))
            cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(vis, f"world({st['player_world'][0]:.0f},{st['player_world'][1]:.0f})",
                        (px + 14, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 255), 1, cv2.LINE_AA)

    # 4) 地形投影
    ov = Overlay(nav.loc)
    vis = ov.draw(vis, geo=st.get("visible"), alpha=0.85)
    cv2.putText(vis, "green=foothold  cyan=rope  orange=ladder",
                (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    p = OUT / "minimap_pipeline.png"
    cv2.imwrite(str(p), vis)
    print(f"叠加图 -> {p}")

    # 小地图窗口与 canvas 对应关系单独存一张，便于核对
    if mini["ok"]:
        canvas = cv2.cvtColor(nav.mini.canvas, cv2.COLOR_GRAY2BGR)
        ox, oy = (int(round(v)) for v in mini["win"])
        cx, cy = mini["canvas"]
        cv2.rectangle(canvas, (ox, oy),
                      (ox + nav.mini.ref_cw - 1, oy + nav.mini.ref_ch - 1),
                      (200, 100, 255), 1)
        cv2.drawMarker(canvas, (int(round(cx)), int(round(cy))),
                       (0, 235, 255), cv2.MARKER_CROSS, 12, 1)
        p2 = OUT / "minimap_canvas_match.png"
        cv2.imwrite(str(p2), canvas)
        print(f"小地图匹配图 -> {p2}  (紫框=HUD 窗口, 黄十字=玩家)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
