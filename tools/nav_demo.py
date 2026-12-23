# -*- coding: utf-8 -*-
"""离线验收：用一张真实游戏截图跑通 定位 -> 地形投影 -> 导航图 -> A* 寻路。

用法：
    python tools/nav_demo.py [截图路径] [tx,ty]
  tx,ty 是小地图粗定位给出的全景搜索中心；完整两级验收优先用
  tools/nav_minimap_demo.py。
不依赖游戏窗口、不依赖服务、不加载模型。产物写到 .tmp/image/nav/ 下。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nav import Locator, NavGraph, Overlay  # noqa: E402

OUT = ROOT / ".tmp/image" / "nav"
OUT.mkdir(parents=True, exist_ok=True)
DEFAULT_SHOT = ROOT / ".tmp/image" / "nav" / "shot.jpg"


def main():
    shot_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SHOT
    if not shot_path.exists():
        print(f"找不到截图 {shot_path}，请把游戏截图放到该路径或作为第 1 个参数传入")
        return 1
    frame = cv2.imread(str(shot_path))
    print(f"截图 {frame.shape[1]}x{frame.shape[0]}  <- {shot_path}")

    # 1) 定位。纯局部配准必须有小地图粗坐标作为搜索中心。
    t0 = time.perf_counter()
    loc = Locator(102000000)
    print(f"建库 {(time.perf_counter() - t0) * 1000:.0f}ms")
    hint = None
    if len(sys.argv) > 2:
        try:
            tx, ty = [float(v) for v in sys.argv[2].split(",")]
        except ValueError:
            print("定位提示格式应为 tx,ty")
            return 2
        hint = {
            "ok": True,
            "camera_M": [[1.0, 0.0, tx], [0.0, 1.0, ty]],
        }
    # 连续定位 20 帧（模拟 20fps 稳态），统计耗时
    times = []
    for i in range(20):
        r = loc.locate(frame, hint=hint)
        times.append(r["ms"])
    r = loc.locate(frame, hint=hint)
    print(f"定位 21 帧: 首帧 {times[0]:.1f}ms / 稳态平均 {np.mean(times[1:]):.2f}ms "
          f"/ 最大 {max(times):.1f}ms / 模板一致 {r['matches']} 块")
    if not r["ok"]:
        print("定位失败：需要传入小地图粗相机位置 tx,ty 作为局部搜索中心")
        return 2
    print(f"  M={r['M']}  conf={r['conf']}  view={tuple(round(v) for v in r['view'])}")

    c = loc.to_world(frame.shape[1] / 2, frame.shape[0] / 2)
    print(f"  画面中心 -> world ({c[0]:.0f}, {c[1]:.0f})")

    # 2) 可见几何
    geo = loc.md.visible(r["view"])
    print(f"可见几何: 地面 {len(geo['foothold'])} 段 / 绳索 {len(geo['rope'])} 条 "
          f"/ 梯子 {len(geo['ladder'])} 条")

    # 3) 导航图
    t0 = time.perf_counter()
    g = NavGraph(loc.md)
    print(f"导航图 {g.stats}  构图 {(time.perf_counter()-t0)*1000:.0f}ms")

    # 4) A*: 从画面中心地面 走到 地图另一端（验证跨绳梯/跨层）
    st = g.nearest(c[0], c[1])
    sx, sy, _ = g.nodes[st]
    print(f"起点节点 #{st} @ ({sx:.0f},{sy:.0f})")
    targets = [
        ("同层向右 600px", (sx + 600, sy)),
        ("地图左侧 (-100, 1500)", (-100, 1500)),
        ("地图高处 (1500, 200)", (1500, 200)),
    ]
    for name, goal in targets:
        t0 = time.perf_counter()
        ids, acts, cost = g.path((sx, sy), goal)
        dt = (time.perf_counter() - t0) * 1000
        if ids is None:
            print(f"  [{name}] 不可达")
            continue
        counts = {a: acts.count(a) for a in set(acts)}
        print(f"  [{name}] {len(ids)} 步 / {dt:.1f}ms / cost={cost:.0f} / {counts}")

    # 5) 画一张总览：可见地形 + 一条跨层路径
    ids, acts, cost = g.path((sx, sy), (1500, 200))
    ov = Overlay(loc)
    vis = ov.draw(frame.copy(), geo=geo,
                  path_ids=ids, graph=g, show_path=True, alpha=1.0)
    ov.world_marker(vis, sx, sy, "START", (0, 0, 255))
    if ids:
        gx, gy, _ = g.nodes[g.nearest(1500, 200)]
        ov.world_marker(vis, gx, gy, "GOAL", (0, 200, 0))
    cv2.putText(vis, f"nav: {r['mode']} conf={r['conf']} {np.mean(times[1:]):.1f}ms/frame",
                (250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    p = OUT / "demo_overlay.png"
    cv2.imwrite(str(p), vis)
    print(f"叠加图 -> {p}")

    # 6) 整图导航图缩略：把全部节点和绳梯画到全景缩略图上，检查拓扑
    small = cv2.resize(loc.pano, (1000, int(loc.pano.shape[0] * 1000 / loc.pano.shape[1])))
    small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    sc = 1000 / loc.pano.shape[1]
    def sp(nid):
        x, y, _ = g.nodes[nid]
        return (int((x - loc.md.minx) * sc), int((y - loc.md.miny) * sc))
    for i, e in enumerate(g.edges):
        for j, (cst, act) in e.items():
            if j <= i or act == "walk":
                continue
            col = {"jump": (255, 0, 255), "drop": (0, 165, 255),
                   "climb": (0, 0, 255)}.get(act, (128, 128, 128))
            cv2.line(small, sp(i), sp(j), col, 1, cv2.LINE_AA)
    for x, y, _ in g.nodes[::3]:
        cv2.circle(small, (int((x-loc.md.minx)*sc), int((y-loc.md.miny)*sc)), 1, (60, 235, 95), -1)
    p2 = OUT / "demo_graph.png"
    cv2.imwrite(str(p2), small)
    print(f"拓扑图 -> {p2}  (绿=地面节点 红=绳梯 紫=跳 橙=落)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
