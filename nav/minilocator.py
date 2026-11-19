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

HUD 小地图面板位置不写死：优先用 UI 自带的那圈粉红边框自适应探测，
探测不到才回退到 minimap.json 里的参考坐标（按分辨率比例缩放）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).with_name("data")


class MinimapLocator:
    """输入 BGR 帧，输出玩家世界坐标与相机 M 粗初值。"""

    def __init__(self, map_id=102000000, quiet=False):
        d = DATA_DIR / str(map_id)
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
        self._hud_cache = None        # HUD 面板位置固定，探测一次后复用
        self._hud_miss = 0
        self._auto_fail_until = 0.0  # 自适应滑窗失败后的冷却时间戳
        if not quiet:
            print(f"[nav] 小地图 canvas {self.cw}x{self.ch}，scale={self.scale:g}")

    # 自适应滑窗命中的最低置信：明显高于主逻辑的 0.55，避免采纳错位框
    AUTO_HUD_CONF = 0.60
    # 面板相对参考框的漂移搜索范围（窗口高度/UI 换肤会让 HUD 上下移动几十像素）
    AUTO_DY_UP, AUTO_DY_DOWN, AUTO_DX = 40, 12, 6

    def _match_conf(self, crop):
        """给定 HUD 内容区裁剪，返回它与 canvas 的 1:1 匹配置信（归一化到参考尺寸）。"""
        c = crop
        if c.shape[1] != self.ref_cw or c.shape[0] != self.ref_ch:
            c = cv2.resize(c, (self.ref_cw, self.ref_ch),
                           interpolation=cv2.INTER_AREA)
        hg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        if hg.shape[1] > self.cw or hg.shape[0] > self.ch:
            return -1.0
        res = cv2.matchTemplate(self.canvas, hg, cv2.TM_CCOEFF_NORMED)
        return float(cv2.minMaxLoc(res)[1])

    def _box_conf(self, frame, box):
        """复核一个已缓存的内容区框在当前帧里是否仍然对（一次 matchTemplate）。"""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = [max(0, v) for v in box]
        x1, y1 = min(x1, w), min(y1, h)
        if x1 - x0 < 40 or y1 - y0 < 30:
            return -1.0
        return self._match_conf(frame[y0:y1, x0:x1])

    def _auto_hud(self, frame, approx):
        """粉红边框探测失败时的第二级：在参考框附近滑窗，用「小地图内容 1:1
        matchTemplate 置信」反推真正的内容区位置。

        为什么需要：窗口客户区高度变化、或 UI 换肤（粉红边框→蓝白边框）时，
        HUD 面板会在窗口里整体上移/下移几十像素。写死参考框会框到游戏主画面，
        matchTemplate 置信从 0.95 掉到 0.16，`mini_ok` 直接变 False，流水线只能
        退化到 ORB 全局重定位。这里以固定内容区尺寸 (ref_cw×ref_ch) 在
        ±40px 内扫一遍、再局部细化到 1px，取置信最高的位置；只有拿到高置信
        才采纳并缓存，失败则进入短冷却，避免每帧全扫。
        """
        h, w = frame.shape[:2]
        cw, ch = self.ref_cw, self.ref_ch
        bx, by = approx[0], approx[1]

        def score(x0, y0):
            if x0 < 0 or y0 < 0 or x0 + cw > w or y0 + ch > h:
                return -1.0
            return self._match_conf(frame[y0:y0 + ch, x0:x0 + cw])

        # 阶段 1：粗扫（步长 3），覆盖面板上下漂移
        best_conf, best = -1.0, (bx, by)
        for y0 in range(max(0, by - self.AUTO_DY_UP),
                        min(h - ch, by + self.AUTO_DY_DOWN) + 1, 3):
            for x0 in range(max(0, bx - self.AUTO_DX),
                            min(w - cw, bx + self.AUTO_DX + 2) + 1, 3):
                c = score(x0, y0)
                if c > best_conf:
                    best_conf, best = c, (x0, y0)
        # 阶段 2：最优点周围 ±3 细化到 1px
        cx0, cy0 = best
        for y0 in range(max(0, cy0 - 3), min(h - ch, cy0 + 3) + 1):
            for x0 in range(max(0, cx0 - 3), min(w - cw, cx0 + 3) + 1):
                c = score(x0, y0)
                if c > best_conf:
                    best_conf, best = c, (x0, y0)
        if best_conf >= self.AUTO_HUD_CONF:
            x0, y0 = best
            return [x0, y0, x0 + cw, y0 + ch]
        return None

    # ---- HUD 面板定位 ---------------------------------------------------
    def _find_hud(self, frame):
        """找小地图 UI 的粉红边框，返回内容区 [x0,y0,x1,y1]；失败返回 None。"""
        h, w = frame.shape[:2]
        # 只在左上角找，避免血条 / 技能特效干扰
        roi = frame[:int(h * 0.55), :int(w * 0.42)]
        b, g, r = cv2.split(roi.astype(np.int16))
        red = ((r > 150) & ((r - g) > 60) & ((r - b) > 40)).astype(np.uint8) * 255

        def long_runs(vec, minlen):
            idx = np.flatnonzero(vec)
            if idx.size == 0:
                return []
            out, s, p = [], idx[0], idx[0]
            for q in idx[1:]:
                if q > p + 2:
                    if p - s + 1 >= minlen:
                        out.append((int(s), int(p)))
                    s = q
                p = q
            if p - s + 1 >= minlen:
                out.append((int(s), int(p)))
            return out

        # 水平长线（上下边框），长度阈值取内容区宽度的 70%
        hl = cv2.morphologyEx(red, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
        vl = cv2.morphologyEx(red, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)))
        minw = int(self.ref_cw * 0.70)
        hlines = [(y, rr) for y, row in enumerate(hl)
                  if (rr := long_runs(row, minw))]
        vlines = [(x, rr) for x, col in enumerate(vl.T)
                  if (rr := long_runs(col, int(self.ref_ch * 0.6)))]
        if len(hlines) < 2 or len(vlines) < 2:
            return None
        ys = sorted(y for y, _ in hlines)
        xs = sorted(x for x, _ in vlines)
        # 取最上/最下两条水平线、最左/最右两条垂直线，要求跨度合理
        y0, y1 = ys[0], ys[-1]
        x0, x1 = xs[0], xs[-1]
        if not (60 <= y1 - y0 <= 260 and 120 <= x1 - x0 <= 400):
            return None
        # 边框有 3~4px 厚度，内缩到内容区
        pad = 4
        return [x0 + pad, y0 + pad + 1, x1 - pad, y1 - pad]

    def _hud_crop(self, frame, reprobe=False):
        """裁出 HUD 小地图内容区，并归一化到参考尺寸。返回 (crop, box, sx, sy)。

        HUD 面板位置在一局游戏里固定，首次探测后缓存；只有模板匹配置信掉下去
        （说明窗口被拖动/折叠/换分辨率）才重新探测，省掉每帧的形态学开销。
        """
        h, w = frame.shape[:2]
        if self._hud_cache is not None and not reprobe:
            box = self._hud_cache
            sx = sy = 1.0
        elif (self._hud_cache is not None and reprobe
              and self._box_conf(frame, self._hud_cache) >= self.AUTO_HUD_CONF):
            # reprobe 常由「黄点被短暂遮挡」触发，并不代表 HUD 面板移动了。
            # 先花一次 matchTemplate 复核缓存框：仍高置信就沿用，别每帧全量滑窗。
            box = self._hud_cache
            sx = sy = 1.0
        else:
            box = self._find_hud(frame)
            if box is None:
                # 回退 1：参考坐标按分辨率比例缩放（HUD 未漂移时的快路径）
                sx, sy = w / self.ref_w, h / self.ref_h
                approx = [int(self.hud_box[0] * sx), int(self.hud_box[1] * sy),
                          int(self.hud_box[2] * sx), int(self.hud_box[3] * sy)]
                box = approx
                # 回退 2：粉红边框没探到 → 用「小地图像素 1:1 匹配」滑窗自适应。
                # 命中就缓存复用；失败设 1s 冷却，避免窗口最小化时每帧全扫。
                if time.time() >= self._auto_fail_until:
                    hit = self._auto_hud(frame, approx)
                    if hit is not None:
                        box = hit
                        self._hud_cache = box
                    else:
                        self._auto_fail_until = time.time() + 1.0
            else:
                sx = sy = 1.0
                self._hud_cache = box
        x0, y0, x1, y1 = [max(0, v) for v in box]
        x1, y1 = min(x1, w), min(y1, h)
        if x1 - x0 < 40 or y1 - y0 < 30:
            return None, box, 1.0, 1.0
        crop = frame[y0:y1, x0:x1]
        # 无条件归一化到参考尺寸：红框探测有 ±4px 厚度偏差、或 UI 被 DPI 缩放时，
        # 都必须还原成 208x110 才能和 1:1 的 canvas 对齐（也保证模板不比搜索图大）。
        if crop.shape[1] != self.ref_cw or crop.shape[0] != self.ref_ch:
            crop = cv2.resize(crop, (self.ref_cw, self.ref_ch),
                              interpolation=cv2.INTER_AREA)
        rsx = (x1 - x0) / self.ref_cw
        rsy = (y1 - y0) / self.ref_ch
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
        hud, box, sx, sy = self._hud_crop(frame, reprobe=(self._hud_miss >= 2))
        out["hud"] = box
        if hud is None:
            self._hud_miss += 1
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        hg = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
        if hg.shape[1] > self.cw or hg.shape[0] > self.ch:
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        res = cv2.matchTemplate(self.canvas, hg, cv2.TM_CCOEFF_NORMED)
        _, conf, _, loc = cv2.minMaxLoc(res)
        out["conf"] = round(float(conf), 3)
        out["win"] = [int(loc[0]), int(loc[1])]
        if conf < 0.55:                       # 窗口被遮挡 / 小地图收起
            self._hud_miss += 1
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        dot = self._player_dot(hud)
        if dot is None:
            self._hud_miss += 1
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last = out
            return out
        self._hud_miss = 0
        u, v, area = dot
        out["dot"] = [round(u, 1), round(v, 1)]
        px, py = loc[0] + u, loc[1] + v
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
