"""谎言探测仪素材巡检：摸清每条录像里星形出现/淡出/移动的规律。

用法：
    python tools/lie_survey.py --n 20            # 巡检前 20 条
    python tools/lie_survey.py --n 531 --json out.json
    python tools/lie_survey.py --root .tmp/videos # 指定录像目录

输出：每条 cycle 的可见段起止帧、星形面积/中心轨迹、淡完后残余亮斑情况。
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent / ".tmp" / "videos"
# 倒计时数字在顶部，星形在中间区域；整块 ROI 高 500
CROP_TOP = 60     # 跳过顶部倒计时数字
BRIGHT = 190      # 星形是接近纯白
MIN_AREA = 800


def track(video):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rec = []
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g[:CROP_TOP] = 0
        mask = (g > BRIGHT).astype(np.uint8)
        nn, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        if nn <= 1:
            rec.append((i, 0, -1, -1))
            continue
        k = 1 + int(np.argmax(stats[1:, 4]))
        area = int(stats[k, 4])
        if area < MIN_AREA:
            rec.append((i, area, -1, -1))
            continue
        rec.append((i, area, float(cent[k][0]), float(cent[k][1])))
    cap.release()
    return n, rec


def analyze(rec):
    vis = [(i, a, x, y) for i, a, x, y in rec if x >= 0]
    if not vis:
        return None
    areas = np.array([v[1] for v in vis], dtype=np.float32)
    peak = float(np.percentile(areas, 95))
    strong = [v for v in vis if v[1] > peak * 0.6]
    first = strong[0][0]
    last = strong[-1][0]
    # 淡出：最后一个强帧之后面积跌到峰值 5% 以下的第一个帧
    fade_end = None
    for v in vis:
        if v[0] > last and v[1] < peak * 0.05:
            fade_end = v[0]
            break
    if fade_end is None:
        fade_end = min(last + 60, rec[-1][0])
    pts = [(v[2], v[3]) for v in strong]
    p0, p1 = pts[0], pts[-1]
    dur_s = (last - first) / 60.0
    speed = np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / max(dur_s, 1e-3)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return dict(
        first=first, last=last, fade_end=int(fade_end),
        peak_area=peak, visible_s=round(dur_s, 2),
        start=(round(p0[0]), round(p0[1])), end=(round(p1[0]), round(p1[1])),
        speed_px_s=round(float(speed), 2),
        x_range=round(max(xs) - min(xs), 1), y_range=round(max(ys) - min(ys), 1),
        total_frames=len(rec),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="Input videos directory (default: project .tmp/videos/).")
    a = ap.parse_args()

    if not a.root.is_dir():
        ap.error(f"Video directory does not exist: {a.root}")

    dirs = sorted(path.name for path in a.root.iterdir())[a.offset:a.offset + a.n]
    out = []
    for d in dirs:
        v = a.root / d / f"{d}.avi"
        if not v.exists():
            print(f"{d}: 缺视频", flush=True)
            continue
        n, rec = track(v)
        r = analyze(rec)
        r = r or {}
        r["cycle"] = d
        r["frames"] = n
        out.append(r)
        print(f"{d}: 可见 {r.get('visible_s')}s 帧{r.get('first')}-{r.get('last')} "
              f"淡完@{r.get('fade_end')} 面积{r.get('peak_area')} "
              f"起点{r.get('start')}→{r.get('end')} 速度{r.get('speed_px_s')}px/s "
              f"range({r.get('x_range')},{r.get('y_range')})", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print("saved", a.json)


if __name__ == "__main__":
    sys.exit(main())
