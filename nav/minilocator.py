# -*- coding: utf-8 -*-
"""小地图粗定位：从 HUD 左上角的小地图，算出玩家在世界坐标里的位置。

原理（实测选型，见 tools/nav_bench.md）：
  1. 游戏 HUD 的小地图，是 WZ miniMap canvas（211x196）的一个「滚动窗口」，
     窗口尺寸 208x110，位置随玩家移动并会被地图边界钳制。
  2. 把这块窗口当模板，在完整 canvas 上做 matchTemplate -> 窗口偏移 (ox,oy)。
     这是纯 1:1 像素比对，0.27ms、置信 0.95，比 ORB 全局重定位（~45ms）快两个数量级。
  3. 在窗口里找玩家黄点（唯一的高亮黄圆点）-> (u,v)。
  4. canvas 绝对像素 = (ox+u, oy+v)，再按 minimap.json 的线性换算成世界坐标：
         world = canvas_px * scale - (cx, cy)
     实测与 ORB 全局重定位的真值只差 3px（1/5 个小地图像素）。
  5. 由「玩家大致在画面中心」反推出相机 M 的初值，交给 Locator 做局部精确跟踪。

HUD 小地图内容区只使用页面手动框选的区域；没有框选时不做定位。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).with_name("data")
DATA_DIR_WZ = Path(__file__).with_name("data")
# 窗口偏移先验搜索半径（canvas px）。窗口移动速度 = 人物速度/小地图缩放，
# 24px 半径 ≈ 384 世界像素/帧，正常移动/跳跃足够；超出就退回全图搜。
MINI_PRIOR_PAD = 24


class MinimapLocator:
    """输入 BGR 帧，输出玩家世界坐标与相机 M 粗初值。"""

    def __init__(self, map_id=102000000, quiet=False):
        d = DATA_DIR / str(map_id)
        dw = DATA_DIR_WZ / str(map_id)
        ann_path = dw / "annotations.json"
        if ann_path.is_file():
            ann = json.loads(ann_path.read_text(encoding="utf-8"))
            mm = ann["minimap"]
            cw = round(mm["w"] / mm["sx"])
            ch = round(mm["h"] / mm["sy"])
            src = cv2.imread(str(dw / mm["file"]), cv2.IMREAD_UNCHANGED)
            if src is None:
                raise FileNotFoundError(f"缺少小地图数据：{dw / mm['file']}")
            if src.ndim == 3 and src.shape[2] == 4:
                alpha = src[:, :, 3:4] / 255.0
                src = (src[:, :, :3] * alpha + 45 * (1 - alpha)).astype(np.uint8)
            canvas = cv2.cvtColor(cv2.resize(src, (cw, ch),
                                             interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2GRAY)
            cfg = {"cx": float(mm["center_x"]), "cy": float(mm["center_y"]),
                   "scale": float(mm["scale"]), "hud_box": [9, 104, 217, 214],
                   "hud_ref_size": [1368, 800],
                   "player_rgb": {"r_min": 230, "g_min": 200, "b_max": 110,
                                  "area_min": 6},
                   "player_screen_frac": [0.485, 0.505]}
        else:
            cfg = json.loads((d / "minimap.json").read_text(encoding="utf-8"))
            canvas = cv2.imread(str(d / "minimap_canvas.png"), cv2.IMREAD_GRAYSCALE)
        if canvas is None:
            raise FileNotFoundError(f"缺少小地图数据：{d}")
        self.canvas = canvas
        self.ch, self.cw = canvas.shape[:2]
        self.cx, self.cy = float(cfg["cx"]), float(cfg["cy"])
        self.scale = float(cfg["scale"])
        self.hud_box = list(cfg["hud_box"])              # [x0,y0,x1,y1]
        self.ref_w, self.ref_h = cfg["hud_ref_size"]
        self.ref_cw = self.hud_box[2] - self.hud_box[0]  # 208
        self.ref_ch = self.hud_box[3] - self.hud_box[1]  # 110
        p = cfg["player_rgb"]
        self.dot_thr = (p["r_min"], p["g_min"], p["b_max"], p["area_min"])
        self.player_frac = tuple(cfg["player_screen_frac"])
        self.map_id = int(map_id)
        self.last = {}
        self._canvas_b = None         # canvas 模糊缓存（canvas 永不变化）
        self._last_win = None         # 上一帧窗口偏移（先验）
        self._manual_box = None      # 用户手动框选的 HUD 内容区
        if not quiet:
            print(f"[nav] 小地图 canvas {self.cw}x{self.ch}，scale={self.scale:g}")

    def set_hud_box(self, box):
        """设置手动框选的小地图内容区。"""
        try:
            x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        except (TypeError, ValueError):
            return False, "框选坐标无效"
        if x1 - x0 < 40 or y1 - y0 < 30:
            return False, "框选区域太小（至少 40x30）"
        self._manual_box = [x0, y0, x1, y1]
        return True, ""

    def clear_hud_box(self):
        """清除手动框选；之后不再定位小地图。"""
        self._manual_box = None

    def _target_size(self, crop):
        """HUD 归一化尺寸：至少参考窗口大小，但任何一维都不能超过 canvas。

        UI 换肤/缩放后红框可能比旧参考框大；若硬拉回 208x110 会把本来
        1:1 的小地图像素压扁，置信骤降。反之 canvas 比参考窗口还小时，
        必须按 canvas 上限裁剪/缩放，否则 matchTemplate 模板比搜索图大。
        """
        return (min(max(crop.shape[1], self.ref_cw), self.cw),
                min(max(crop.shape[0], self.ref_ch), self.ch))

    def _prepare_hud(self, crop):
        """按 canvas 上限裁掉多出的边框，必要时再缩放到参考窗口大小。"""
        tw, th = self._target_size(crop)
        oh, ow = crop.shape[:2]
        ox, oy = max(0, (ow - tw) // 2), max(0, (oh - th) // 2)
        c = crop[oy:oy + th, ox:ox + tw]
        if c.shape[1] != tw or c.shape[0] != th:
            c = cv2.resize(c, (tw, th), interpolation=cv2.INTER_AREA)
        sx = 1.0 if ow >= tw else ow / tw
        sy = 1.0 if oh >= th else oh / th
        return c, sx, sy

    @staticmethod
    def _blur(img):
        k = min(7, min(img.shape[:2]))
        if k % 2 == 0:
            k -= 1
        return cv2.GaussianBlur(img, (k, k), 0) if k >= 3 else img

    def _match_window(self, hud_b):
        """窗口匹配：优先用上一帧偏移做先验在小邻域搜，失败退回全图。

        返回 (conf, (ox, oy))。窗口在大地图上连续滑动，相邻帧位移远小于
        先验半径，命中时搜索面积缩小一个数量级；黄点检测每帧照跑，世界
        坐标精度与独立一致性校验都不受影响。
        """
        if self._canvas_b is None:
            self._canvas_b = self._blur(self.canvas)
        canvas_b, hud_blur = self._canvas_b, self._blur(hud_b)
        th, tw = hud_blur.shape[:2]
        res = base = None
        if self._last_win is not None:
            px, py = self._last_win
            x0, y0 = max(0, px - MINI_PRIOR_PAD), max(0, py - MINI_PRIOR_PAD)
            x1 = min(self.cw, px + tw + MINI_PRIOR_PAD)
            y1 = min(self.ch, py + th + MINI_PRIOR_PAD)
            if x1 - x0 >= tw and y1 - y0 >= th \
                    and (x1 - x0) * (y1 - y0) < self.cw * self.ch * 0.6:
                res = cv2.matchTemplate(canvas_b[y0:y1, x0:x1], hud_blur,
                                        cv2.TM_CCOEFF_NORMED)
                base = (x0, y0)
        if res is None:
            _, conf, _, loc = cv2.minMaxLoc(
                cv2.matchTemplate(canvas_b, hud_blur, cv2.TM_CCOEFF_NORMED))
            return conf, (int(loc[0]), int(loc[1]))
        _, conf, _, loc = cv2.minMaxLoc(res)
        win = (int(loc[0] + base[0]), int(loc[1] + base[1]))
        if conf < 0.55:                       # 先验搜飞了（大位移/遮挡）
            _, conf, _, loc = cv2.minMaxLoc(
                cv2.matchTemplate(canvas_b, hud_blur, cv2.TM_CCOEFF_NORMED))
            win = (int(loc[0]), int(loc[1]))
        return conf, win

    def _hud_crop(self, frame, normalize=True):
        """按手动框选裁出小地图内容区；normalize=True 时归一化到参考尺寸。

        返回 (crop, box, sx, sy)。没有手动框选时不猜测位置，直接返回空裁剪。
        """
        if self._manual_box is None:
            return None, None, 1.0, 1.0
        h, w = frame.shape[:2]
        box = list(self._manual_box)
        x0, y0, x1, y1 = [max(0, v) for v in box]
        x1, y1 = min(x1, w), min(y1, h)
        if x1 - x0 < 40 or y1 - y0 < 30:
            return None, box, 1.0, 1.0
        crop = frame[y0:y1, x0:x1]
        if normalize:
            crop, rsx, rsy = self._prepare_hud(crop)
        else:
            rsx = rsy = 1.0
        return crop, box, rsx, rsy

    # ---- 玩家黄点 -------------------------------------------------------
    def _player_dot(self, hud):
        """找玩家黄点（唯一高亮黄圆点），返回 (u,v,area)；找不到返回 None。"""
        rmin, gmin, bmax, amin = self.dot_thr
        b, g, r = cv2.split(hud.astype(np.int16))
        m = ((r > rmin) & (g > gmin) & (b < bmax)).astype(np.uint8) * 255
        n, lab, st, ct = cv2.connectedComponentsWithStats(m, 8)
        cands = [(float(ct[i, 0]), float(ct[i, 1]), int(st[i, 4]),
                  int(st[i, 2]), int(st[i, 3]))
                 for i in range(1, n)
                 if amin <= st[i, 4] <= 120 and st[i, 2] <= 20 and st[i, 3] <= 20]
        if not cands:
            return None
        # 多点时取面积最大（玩家点最实心）；必要时可由上一帧位置做时序筛选
        cands.sort(key=lambda t: -t[2])
        u, v, area, _, _ = cands[0]
        return u, v, area

    # ---- 主入口 ---------------------------------------------------------
    def locate(self, frame):
        """返回 dict(ok, conf, ms, world, camera_M, hud, win, dot, canvas)。"""
        t0 = time.perf_counter()
        out = {"ok": False, "conf": 0.0, "ms": 0.0, "world": None,
               "camera_M": None, "hud": None, "win": None, "dot": None,
               "canvas": None, "source": "minimap"}
        hud, box, sx, sy = self._hud_crop(frame)
        out["hud"] = box
        if hud is None:
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        hg = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
        if hg.shape[1] > self.cw or hg.shape[0] > self.ch:
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        conf, win = self._match_window(hg)
        out["conf"] = round(float(conf), 3)
        out["win"] = list(win)
        if conf < 0.55:                       # 窗口被遮挡 / 小地图收起
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        self._last_win = win
        dot = self._player_dot(hud)
        if dot is None:
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        u, v, area = dot
        out["dot"] = [round(u, 1), round(v, 1)]
        # u/v 是归一化 HUD 里的黄点坐标；sx/sy 把它还原回 canvas 像素。
        px, py = win[0] + u * sx, win[1] + v * sy
        out["canvas"] = [round(px, 1), round(py, 1)]
        wx = px * self.scale - self.cx
        wy = py * self.scale - self.cy
        out["world"] = [round(wx, 1), round(wy, 1)]

        # 相机粗初值：玩家大致在画面 frac 处（实测 0.485/0.505）
        h, w = frame.shape[:2]
        fx, fy = self.player_frac
        out["camera_M"] = [[1.0, 0.0, round(wx - fx * w, 2)],
                           [0.0, 1.0, round(wy - fy * h, 2)]]
        out["ok"] = True
        out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.last = out
        return out

    # ---- 坐标工具 -------------------------------------------------------
    def world_to_canvas(self, wx, wy):
        return (wx + self.cx) / self.scale, (wy + self.cy) / self.scale

    def canvas_to_world(self, px, py):
        return px * self.scale - self.cx, py * self.scale - self.cy
