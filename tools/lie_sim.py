"""谎言探测仪模拟器：生成与真实录屏同规格的合成素材 + YOLO 标注。

真实素材规格（见 recording.txt）：750x500, 60fps, 15s, MJPG。
机制还原要点（来自对 zhaopian/ 531 条录像的分析）：
  1. 背景是持续变形的暖棕色皱纸/迷彩纹理（不是滚动，是逐帧扭曲）；
  2. 形状是随机多边形，倒计时期间为纯白实心；
  3. 淡出不是"消失"——而是白色填充淡掉后，图形区域把背景纹理**压平**
     （局部对比度下降），这才是隐形阶段唯一可跟踪的信号；
  4. 图形移动极慢（实测 2~5 px/s），并可轻微旋转。

输出：
  out/cycle_XXXXX/cycle_XXXXX.avi      视频（MJPG）
  out/cycle_XXXXX/labels/00000.txt     YOLO 标注（0 cx cy w h，归一化）
  out/cycle_XXXXX/meta.json            逐帧真值（中心/多边形/相位/alpha）

用法：
  python tools/lie_sim.py --cycles 20 --out data_sim
  python tools/lie_sim.py --cycles 1 --preview        # 同时出对比图
"""
import argparse
import json
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

W, H = 750, 500
FPS = 60
SECONDS = 15.0
CLASS_ID = 0


# ----------------------------------------------------------------- 背景纹理
def _fbm(rng, h, w, octaves=5, base=4.0, gain=0.5):
    acc = np.zeros((h, w), np.float32)
    amp = 1.0
    total = 0.0
    for o in range(octaves):
        cells = max(2, int(base * (2 ** o)))
        gh = max(2, int(cells * h / max(w, 1)))
        gw = cells
        grid = rng.random((gh + 1, gw + 1)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * amp
        total += amp
        amp *= gain
    return acc / max(total, 1e-6)


def make_texture(seed, h=int(H * 1.6), w=int(W * 1.6)):
    """做一张暖棕色皱纸纹理（比画布大，便于扭曲采样时不出边）。

    目标基准（实测真实素材）：B/G/R 均值 ~66/125/156，各通道 std ~40，
    21px 窗口局部灰度 std 均值 ~31。
    """
    rng = np.random.default_rng(seed)
    # 高频 value-noise 叠加，形成细密褶皱
    base = _fbm(rng, h, w, octaves=6, base=5.5, gain=0.55)
    warp_x = (_fbm(rng, h, w, octaves=3, base=4.0) - 0.5) * 70
    warp_y = (_fbm(rng, h, w, octaves=3, base=4.0) - 0.5) * 70
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(base, gx + warp_x, gy + warp_y,
                       interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # 脊状化（ridged）：模拟纸面折痕的硬棱
    ridged = 1.0 - np.abs(2.0 * warped - 1.0)
    ridged = ridged ** 1.3
    height = 0.5 * warped + 0.5 * ridged
    # 方向光照 → 明暗浮雕（对比拉足）
    sx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=5)
    sy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=5)
    shade = 0.5 + 1.6 * (-0.75 * sx - 0.55 * sy)
    shade = np.clip(shade, 0, 1)
    shade = cv2.GaussianBlur(shade, (0, 0), 1.2)
    # 暖棕色映射（B,G,R）：亮部米黄，暗部深褐 —— 对齐真实均值
    dark = np.array([18, 60, 92], np.float32)
    light = np.array([122, 190, 214], np.float32)
    img = dark[None, None, :] + (light - dark)[None, None, :] * shade[:, :, None]
    img += rng.normal(0, 4.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- 逐帧扭曲
def warp_bg(tex, t, seed, out_size=(W, H)):
    """让纹理像真实素材那样"呼吸式"变形：多组正弦位移场。

    目标基准：相邻帧 BGR 绝对差均值 ~12.6（真实素材实测）。
    """
    rng = np.random.default_rng(seed)
    w, h = out_size
    t1, t2, t3 = rng.uniform(0, 2 * math.pi, 3)
    A = 55.0 * math.sin(1.35 * t + t1)
    B = 45.0 * math.sin(1.05 * t + t2)
    lam = 150.0
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx = A * np.sin(2 * math.pi * gy / lam + 2.1 * t)
    dy = B * np.sin(2 * math.pi * gx / (lam * 1.35) + 1.65 * t)
    # 高频细碎抖动层（小尺度扭动，让纹理"沸腾"）
    dx += 17.0 * np.sin(2 * math.pi * gy / 62.0 - 4.6 * t + t3)
    dy += 17.0 * np.cos(2 * math.pi * gx / 54.0 + 4.0 * t + t2)
    dx += 11.0 * np.sin(2 * math.pi * gy / 34.0 + 6.4 * t)
    dy += 11.0 * np.cos(2 * math.pi * gx / 30.0 - 5.8 * t)
    # 全局缓慢漂移
    ox = (tex.shape[1] - w) / 2 + 14 * math.sin(0.3 * t + t1)
    oy = (tex.shape[0] - h) / 2 + 12 * math.sin(0.23 * t + t2)
    mx = (gx + dx + ox).astype(np.float32)
    my = (gy + dy + oy).astype(np.float32)
    return cv2.remap(tex, mx, my, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


# ----------------------------------------------------------------- 形状
def random_shape(rng, radius):
    """随机星形/多边形：半径随机扰动 + 顶点数随机。"""
    k = int(rng.integers(5, 13))
    angs = np.sort(rng.uniform(0, 2 * math.pi, k))
    # 避免顶点过近
    angs = np.array([a for i, a in enumerate(angs)
                     if i == 0 or a - angs[i - 1] > 0.16])
    if len(angs) < 4:
        angs = np.linspace(0, 2 * math.pi, 7)[:-1] + rng.uniform(0, 0.3)
    rad = radius * rng.uniform(0.55, 1.0, len(angs))
    rad[0] = radius
    pts = np.stack([np.cos(angs) * rad, np.sin(angs) * rad], axis=1)
    return pts.astype(np.float32)


def render_mask(pts, cx, cy, angle, size):
    """把多边形画到全画布尺寸的软边 mask 上，返回 float32 [0,1]。"""
    canvas = np.zeros((size[1], size[0]), np.uint8)
    rot = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
    moved = pts @ rot[:, :2].T + np.array([cx, cy], np.float32)
    cv2.fillPoly(canvas, [np.round(moved).astype(np.int32)], 255,
                 lineType=cv2.LINE_AA)
    m = canvas.astype(np.float32) / 255.0
    return cv2.GaussianBlur(m, (0, 0), 1.6)


def draw_countdown(img, text, center=(None, None)):
    """画倒计时数字（白色 + 冷色辉光），模拟真实界面里顶部的 2/1。"""
    cx, cy = center
    scale, thick = 8.0, 22
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int(cx - tw / 2), int(cy + th / 2))
    layer = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(layer, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                thick, cv2.LINE_AA)
    g = layer.astype(np.float32) / 255.0
    glow = cv2.GaussianBlur(g, (0, 0), 16) * 0.85
    tint = np.array([255, 235, 205], np.float32)      # 冷白辉光 (BGR)
    out = img.astype(np.float32)
    out = out * (1 - glow[:, :, None]) + tint[None, None, :] * glow[:, :, None]
    out = out * (1 - g[:, :, None]) + np.array([250, 252, 255], np.float32) * g[:, :, None]
    return out


# ----------------------------------------------------------------- 单条生成
@dataclass
class CycleCfg:
    seconds: float = SECONDS
    fps: int = FPS
    seed: int = 0
    countdown_start: float = 0.8     # 倒计时开始
    fade_start: float = 2.6          # 白色开始淡出
    fade_len: float = 1.0            # 淡出时长
    end_pad: float = 0.4             # 结尾留白
    flat_strength: float = 0.9       # 压平纹理的强度（1=完全抹平）
    flat_blur: float = 9.0
    speed: float = 4.0               # 初始速度 px/s


def simulate(cfg: CycleCfg, out_dir: str, preview: bool = False,
             jpeg_quality: int = 90):
    rng = np.random.default_rng(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    lab_dir = os.path.join(out_dir, "labels")
    os.makedirs(lab_dir, exist_ok=True)

    tex = make_texture(cfg.seed)
    total = int(cfg.seconds * cfg.fps)

    cx = float(rng.uniform(W * 0.3, W * 0.7))
    cy = float(rng.uniform(H * 0.28, H * 0.62))
    ang = float(rng.uniform(0, 360))
    radius = float(rng.uniform(52, 76))
    pts = random_shape(rng, radius)
    # 运动：速度很小 + 缓慢转向
    heading = rng.uniform(0, 2 * math.pi)
    speed = cfg.speed * rng.uniform(0.7, 1.3)
    turn = 0.0
    spin = rng.uniform(-4, 4)        # 度/秒

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(os.path.join(out_dir, f"{os.path.basename(out_dir)}.avi"),
                         fourcc, cfg.fps, (W, H))
    meta = dict(seed=cfg.seed, fps=cfg.fps, frames=total, shape_radius=radius,
                flatten=dict(strength=cfg.flat_strength, blur=cfg.flat_blur),
                frames_gt=[])

    shots = []
    for i in range(total):
        t = i / cfg.fps
        bg = warp_bg(tex, t, cfg.seed + 1)
        bgf = bg.astype(np.float32)

        # 运动积分
        turn += rng.normal(0, 0.35) / cfg.fps
        heading += turn / cfg.fps
        cx += math.cos(heading) * speed / cfg.fps
        cy += math.sin(heading) * speed / cfg.fps
        # 边界反弹，别撞墙
        if not (W * 0.14 < cx < W * 0.86):
            heading = math.pi - heading
            cx = float(np.clip(cx, W * 0.14, W * 0.86))
        if not (H * 0.16 < cy < H * 0.80):
            heading = -heading
            cy = float(np.clip(cy, H * 0.16, H * 0.80))
        ang += spin / cfg.fps

        # 相位
        if t < cfg.countdown_start:
            fill_a, flat_a = 0.0, 0.0
            phase = "idle"
        elif t < cfg.fade_start:
            fill_a, flat_a = 1.0, 1.0
            phase = "solid"
        elif t < cfg.fade_start + cfg.fade_len:
            u = (t - cfg.fade_start) / cfg.fade_len
            fill_a, flat_a = 1.0 - u, 1.0
            phase = "fade"
        elif t > cfg.seconds - cfg.end_pad:
            fill_a, flat_a = 0.0, 0.0
            phase = "end"
        else:
            fill_a, flat_a = 0.0, 1.0
            phase = "hidden"

        frame = bgf
        box = None
        if flat_a > 0:
            mask = render_mask(pts, cx, cy, ang, (W, H))
            if mask.max() > 0.02:
                m3 = mask[:, :, None]
                # 1) 压平背景纹理：低对比度的模糊层
                flat = cv2.GaussianBlur(bgf, (0, 0), cfg.flat_blur)
                mix = cfg.flat_strength * flat_a
                frame = bgf * (1 - m3 * mix) + flat * (m3 * mix)
                # 2) 白色实心填充
                if fill_a > 0.001:
                    white = np.array([248, 250, 252], np.float32)
                    wa = np.clip(fill_a, 0, 1) ** 0.85
                    frame = frame * (1 - m3 * wa) + white[None, None, :] * (m3 * wa)
                ys, xs = np.where(mask > 0.5)
                if len(xs) > 40:
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                        box = (x0, y0, x1, y1)

        out = np.clip(frame, 0, 255).astype(np.uint8)
        # 顶部倒计时数字（真实界面是白色数字+冷色辉光）
        if cfg.countdown_start <= t < cfg.fade_start:
            u = (t - cfg.countdown_start) / max(cfg.fade_start - cfg.countdown_start, 1e-3)
            digit = "2" if u < 0.5 else "1"
            out = np.clip(draw_countdown(out.astype(np.float32), digit,
                                         (W * 0.5, H * 0.22)), 0, 255).astype(np.uint8)
        vw.write(out)
        if preview and i % 60 == 0:
            shots.append(out.copy())

        # 标注（只在形状真实存在的相位）
        if box is not None:
            x0, y0, x1, y1 = box
            bw, bh = (x1 - x0), (y1 - y0)
            cxN = (x0 + bw / 2) / W
            cyN = (y0 + bh / 2) / H
            with open(os.path.join(lab_dir, f"{i:05d}.txt"), "w") as fh:
                fh.write(f"{CLASS_ID} {cxN:.6f} {cyN:.6f} {bw / W:.6f} {bh / H:.6f}\n")
        meta["frames_gt"].append(dict(
            i=i, t=round(t, 3), phase=phase,
            center=[round(cx, 1), round(cy, 1)], angle=round(ang % 360, 1),
            fill_alpha=round(fill_a, 3), flat=round(flat_a * cfg.flat_strength, 3),
            box=box))

    vw.release()
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    if preview and shots:
        sheet = np.vstack([np.hstack(shots[k:k + 3]) for k in range(0, len(shots), 3)])
        cv2.imwrite(os.path.join(out_dir, "preview.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--out", default="data_sim")
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--flat", type=float, default=0.9)
    ap.add_argument("--speed", type=float, default=4.0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    for k in range(a.cycles):
        name = f"cycle_{k + 1:05d}"
        cfg = CycleCfg(seed=a.seed0 + k, flat_strength=a.flat, speed=a.speed)
        m = simulate(cfg, os.path.join(a.out, name), preview=a.preview)
        n_box = sum(1 for f in m["frames_gt"] if f["box"])
        print(f"{name}: {m['frames']} 帧, 有标注 {n_box}", flush=True)


if __name__ == "__main__":
    main()
