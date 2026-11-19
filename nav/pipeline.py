# -*- coding: utf-8 -*-
"""两级定位流水线：小地图粗定位 -> 全景图精定位 -> 名牌精定位。

    from nav import NavPipeline
    nav = NavPipeline(102000000)
    st = nav.update(frame)          # 每帧一次
    st["player_world"]              # 人物精确世界坐标
    st["cam"]["M"]                  # 相机 screen->world 变换
    st["visible"]                   # 视口内的地面/绳梯几何

流程设计（用户拍板）：
  1. MinimapLocator 读 HUD 小地图，0.3ms 得到玩家世界坐标（粗，±16px 量化）。
  2. 用粗 M 作为 Locator 的 seed：冷启动跳过 ORB 全局搜索，一次局部模板匹配
     （~3ms）就收敛到 0 误差；稳态每帧只做多模板投票（2~4ms）。
  3. CharPlate 找蓝色称号牌，给出人物屏幕坐标；配合精确定位后的 M 换算成
     精确世界坐标（小地图黄点的 1/16 量化误差被消掉）。
  4. 每帧用小地图世界坐标与名牌换算的世界坐标做一致性检查，偏差过大说明
     某一级跟丢了，下一帧自动重新 seed。

不依赖游戏窗口 / 模型 / 硬件，输入就是一张 BGR 帧。
"""
from __future__ import annotations

import math
import time

import numpy as np

from .charplate import CharPlate
from .locator import Locator
from .minilocator import MinimapLocator

# 名牌世界坐标与小地图粗坐标的容许偏差（超过则判定某一级跟丢）
CONSISTENCY_TOL = 90.0
# 连续多少帧不一致才重新 seed（避免抖动）
RESEED_AFTER = 3


class NavPipeline:
    def __init__(self, map_id=102000000, quiet=False):
        self.mini = MinimapLocator(map_id, quiet=quiet)
        self.loc = Locator(map_id, quiet=quiet)
        self.plate = CharPlate()
        self.md = self.loc.md
        self.frames = 0
        self._bad = 0
        self.last = {}

    def update(self, frame):
        """跑一帧，返回完整状态 dict。"""
        t0 = time.perf_counter()
        # 1) 小地图粗定位
        mini = self.mini.locate(frame)
        # 2) 全景图精定位（把粗结果当 hint）
        cam = self.loc.locate(frame, hint=mini if mini["ok"] else None)
        # 3) 名牌精定位：用小地图粗世界坐标换算出的预期屏幕位置来挑牌子
        expect = None
        if mini["ok"] and cam["M"] is not None:
            M = np.array(cam["M"], float)
            # 粗世界坐标 -> 屏幕（M 的逆）
            import cv2
            Minv = cv2.invertAffineTransform(M)
            wx, wy = mini["world"]
            expect = (Minv[0, 0] * wx + Minv[0, 1] * wy + Minv[0, 2],
                      Minv[1, 0] * wx + Minv[1, 1] * wy + Minv[1, 2])
        plate = self.plate.locate(frame, expect_screen=expect)

        # 人物世界坐标：名牌屏幕坐标 + 精确 M（优先），否则退回小地图粗坐标
        player_world = None
        source = "none"
        if plate["ok"] and cam["M"] is not None:
            M = np.array(cam["M"], float)
            sx, sy = plate["screen"]
            player_world = [round(float(M[0, 0] * sx + M[0, 1] * sy + M[0, 2]), 1),
                            round(float(M[1, 0] * sx + M[1, 1] * sy + M[1, 2]), 1)]
            source = "plate"
        elif mini["ok"]:
            player_world = list(mini["world"])
            source = "minimap"

        # 一致性检查
        consistent = None
        if player_world and mini["ok"] and source == "plate":
            d = math.hypot(player_world[0] - mini["world"][0],
                           player_world[1] - mini["world"][1])
            consistent = d <= CONSISTENCY_TOL
            if not consistent:
                self._bad += 1
                if self._bad >= RESEED_AFTER and mini["ok"]:
                    self.loc.seed(mini["camera_M"])
                    self._bad = 0
            else:
                self._bad = 0

        self.frames += 1
        st = {
            "ok": cam["ok"],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
            "mini": mini,
            "cam": cam,
            "plate": plate,
            "player_world": player_world,
            "player_source": source,
            "consistent": consistent,
            "mode": cam["mode"],
        }
        if cam["ok"]:
            st["visible"] = self.md.visible(cam["view"])
        self.last = st
        return st

    # 便捷代理
    def to_world(self, sx, sy):
        return self.loc.to_world(sx, sy)

    def to_screen(self, wx, wy):
        return self.loc.to_screen(wx, wy)
