# -*- coding: utf-8 -*-
"""自动寻路「单步调试器」后端：抓屏 → 定位 → A* → 一步一确认 → 按键。

为什么独立成模块：寻路调试和挂机识别是两条线。这里只由 server.py 经
navui/feature.py 注入 grabber / encode 两个现成能力，绝不反向 import
server（避免循环导入），也不自己再开一条抓屏线程。

交互模型（用户要的「我先看清下一步，点一下再走」）：
  - 后台线程 20Hz 抓帧 + NavPipeline 定位 + 生成带标注的 JPEG 缓存。
  - 页面上列出 A* 拆出来的全部 steps，当前步高亮，并在画面上用黄线/黄圈
    标出这一步的线路和目的点（后续线路仍是红色，已走完的是绿点）。
  - 「下一步」会先把游戏窗口抬到前台，然后只把**一个** step 喂给 Pilot；
    跑完 / stuck / 超时立刻松键回到 idle 等下一次点击，绝不自动连跑。
  - 「重新规划」从角色当前实际位置重新 A*，方便看跳偏之后规划器怎么改主意。

安全（比全自动更严，因为是人在页面上一帧帧盯着）：
  - 默认跟随启动页选定的全局键鼠出口；全局尚未启动时保持只读；
  - 只在游戏窗口前台发键，失焦立刻松键停机；
  - 页面 2.5s 没轮询（关了标签页/断网）立刻松键停机，不让角色一直跑；
  - 急停按钮 / 服务退出都补一次 release_all + HID 全零帧。
"""
from __future__ import annotations

import collections
import asyncio
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_WEBUI = Path(__file__).resolve().parents[1]
if str(_WEBUI) not in sys.path:
    sys.path.insert(0, str(_WEBUI))
from infra import jsonstore                                      # noqa: E402
from infra import paths as apppaths                                          # noqa: E402

from nav import (NavPipeline, NavGraph, Overlay, Pilot, wincap,    # noqa: E402
                 NAME_DX, NAME_DY)
from nav.minilocator import minimap_view_norm  # noqa: E402
from nav.minidata import navigation_root  # noqa: E402
from nav.navgraph import (double_jump_dx_limit, jump_dx_limit,       # noqa: E402
                          jump_up_for, jump_shape,
                          JUMP_MIN_UP, LAND_INSET, SAMPLE, CLIMB_COST)
from nav.pipeline import MINI_JUMP_MAX                               # noqa: E402
from nav.locator import normalize_patch_count                        # noqa: E402
from nav.pilot import VERTICAL_JUMP_DX, JUMP_ARRIVE_X               # noqa: E402
from nav.stabilizer import (ViewStabilizer, StableLocator,          # noqa: E402
                            MAX_PLAYER_JUMP, MAX_CAM_JUMP,
                            SWITCH_FRAMES, CAND_TOL, EMA,
                            CAM_DEAD_ZONE)
from nav.hud import is_dark_transition                             # noqa: E402
from nav.calibration import (TrajectoryFitError,                   # noqa: E402
                             JumpLandingDetector,
                             analyze_walk_samples,
                             fit_jump_trajectory,
                             summarize_jump_trials)

MAP_ID = 102000000
TICK = 0.033                 # 30Hz：抓屏/定位/控制
# WebUI 轮询只用于刷新调试面板，不参与寻路执行状态和停机判断。
TRAIL_MAX = 240
SETTLE_EPS = 6.0            # 步间校对：脚底坐标连续帧位移 < 这个才算站稳
SETTLE_FRAMES = 3           # 需要连续几帧稳定
SETTLE_MAX_WAIT = 2.5       # 步间校对最长等待（超出强制续跑，防卡死）
GROUND_X_TOL = 8.0          # 踩地判定的脚底横向误差（定位/平台边缘）
GOAL_SNAP_X_TOL = 48.0      # 小地图选点的横向纠错（约 3 个世界像素）
GOAL_SNAP_Y_TOL = 18.0      # 小地图约 1 像素高度的视觉误差
WALK_CHAIN_DEV = 14.0       # 走路链快续：实际位置离下一步起点 ≤ 这个就不停顿
WALK_CHAIN_Y_DEV = 60.0     # 快续/沿用的 y 容差：feet 与图节点的纵向差多半是
                            # 定位系统偏差（名字牌/锚定校准几十 px），不算走偏
WALK_REUSE_X = 45.0         # 步间校对后沿用旧路线的 x 距离（=walk 越过判定上限）
REUSE_X_OTHER = 20.0        # 下一步是跳/爬/落时沿用旧路线的 x 距离（动作起点要贴得近些）
CHAIN_ANY_DEV = 12.0        # 微步快续：离下一步起点 ≤ 此值时任意动作都不校对直接续
                            # （含 jump：贴极限垂直跳的 8px 站位偏差就该直接
                            # 交给跳本身容掉；曾收紧到 4px，结果补位 walk
                            # Δ8px < 到达阈值 24px 永远走不动 → 重规划死循环）
JUMP_RISE_NOISE = 6.0       # jump 可及性判据的纵向噪声容忍：规划边 rise ≤
                            # cfg jump_up 由连边判据保证，实测 rise 超出 cfg
                            # 只可能是 feet 纵向定位噪声（真机单步内 y 摆
                            # 1675~1683 共 8px，76.7px 的跳余量只剩 0.3px）。
                            # 垂直跳据此钳回 VERTICAL_JUMP_DX 的横向容差，
                            # 而不是钳到 0 —— lim=0 会让 8px 横偏判「超出
                            # 裕量」，物理上却跳得上去（真机 2026-11-21）
SAME_REPLAN_LIMIT = 3       # 连续这么多次重规划都生成同一步 → 判卡死停机（微步活锁）
OSC_NET_DX = 150.0          # 连续方向交替且净位移 < 此值 → 判「来回振荡」停机
STUCK_RECOVER_MAX = 8       # 卡住/大幅跑偏后自动纠错的重试上限（原地无推进才累计）
STUCK_PROGRESS_DX = 40.0    # 距上次纠错起点位移超过此值 = 有推进，纠错计数清零
STEP_DEVIATION_MAX = 70.0   # 跳/爬/落实际落点偏离预期终点超过此值记一次纠错
FALL_OFF_ROUTE_DY = 55.0    # 比预期落点低这么多 px = 跳掉/滑落到下层，必须重规划
JUMP_REDO_MARGIN = 6.0      # jump 步执行前可及性复核裕量：超出 LIM 这么多才
                            # 强制重规划（贴线跳留给 Pilot 去试，别误杀）
TRAIL_BREAK = 55.0          # 世界 px：轨迹相邻点超过此距离就断开，别画成放射状长线
# BGR（cv2 口径）：整条路线按步骤分色，当前步一眼可辨
COLOR_DONE = (45, 150, 70)      # 暗绿：已走完的步
COLOR_NEXT = (0, 235, 255)      # 亮黄：下一步线路 / 目的点
COLOR_REACHABLE = (60, 235, 95) # 亮绿：规划器确认可达的路线
COLOR_REST = (0, 60, 255)       # 红：不可达区间 / 旧版后续线路
COLOR_NODE = (200, 0, 200)      # 淡紫：后续步节点
PAGE = _WEBUI / "navdbg.html"
HEADLESS = os.environ.get("TIMESAVER_HEADLESS") == "1"
NO_ADMIN = os.environ.get("TIMESAVER_NO_ADMIN") == "1"


def _noise_vert_lim(lim, ddx, ddy, up_eff):
    """贴极限垂直跳的纵向噪声钳位（执行闸门/页面诊断/画面标注同一份）。

    rise 略超 cfg jump_up 只可能是 feet 纵向定位噪声（规划边 rise ≤
    jump_up 由连边判据保证）；此时椭圆包络算出 lim<0，若钳到 0，带几
    像素横偏的垂直跳就被判「超出裕量」——真机实测 8.7px 横偏照样跳得
    上去（用户手测），却会触发无限重规划。故钳回宽判据 vert 上限
    VERTICAL_JUMP_DX 的横向容差：与 jump_shape 的 vert 判定天然一致；
    斜跳（|dx|>12、shape=None）不钳，保持 lim=-1 由 bad_shape 拦下。
    """
    if (lim < 0 and ddy < 0 and (-ddy) - up_eff <= JUMP_RISE_NOISE
            and abs(ddx) <= VERTICAL_JUMP_DX):
        return VERTICAL_JUMP_DX
    return lim

# ---- 参数持久化 ----------------------------------------------------------
# 页面调好的参数存进数据目录的 navdbg.json（源码运行 = webui/navdbg.json，
# 打包 exe = data/navdbg.json），每次「应用参数」原子落盘，服务启动自动恢复。
# 故意不走 paths.data_file()：那会把仓库内置默认复制进自测的临时数据目录，
# 文件里一旦带非只读出口，「默认只读」这条安全断言就废了。这里只认
# DATA_DIR 下实际存在的那份，没有就用代码里的默认值（自测零回归）。
CFG_FILE = apppaths.DATA_DIR / "navdbg.json"
CFG_FLOATS = ("anchor_dy", "mini_anchor_dy",
              "jump_up", "jump_up_dx", "jump_dx", "double_jump_dx",
              "jump_air_speed", "jump_airtime", "jump_lead_trim",
              "jump_gravity",
              "jump_takeoff_vy", "walk_speed", "jump_min_up",
              "land_inset", "step_len", "walk_lead", "jump_lead",
              "climb_cost", "step_gap", "name_dx", "name_dy",
              "rope_jump_dx", "speed_brake", "drop_dx", "jump_safety",
              "jump_align", "edge_slow", "takeoff_inset",
              "mini_jump", "mini_edge", "stab_player_jump", "stab_cam_jump",
              "stab_switch_frames", "stab_cand_tol", "stab_ema",
              "cam_dead_zone", "cam_dx", "cam_dy", "locate_patches")
CFG_BOOLS = ("stab_on", "name_on", "show_frame", "show_annot",
             "rope_anchor", "cruise", "drop_through", "jump_shape",
             "double_jump",
             "mini_edge_on",
             "stab_limits_on", "terrain_log_on", "nav_enabled",
             "input_choice_v2")
CFG_STRS = ("input", "port", "map_id")
GOAL_ARRIVE_X = 20.0     # 点击终点只要求到达附近，避免最后几像素来回微调
GOAL_ARRIVE_Y = 20.0
GOAL_SETTLE_FRAMES = 1   # 到达即停，不再等多帧静止
SETTLE_MOVE_EPS = 1.5       # 单帧位移 ≤1.5px 才算「没有在滑行」


def snap_goal_downward(md, wx, wy, climb_tol=18.0, ground_x_tol=0.0,
                       fallback_x_tol=0.0, ground_y_tol=0.0):
    """从点击点向下找第一个可到达表面：地面、绳或梯。

    返回 (x, y, kind)。优先选择点击点下方的表面，绝不把半空点击原样
    当成终点。绳/梯是竖线，水平误差在 climb_tol 内时视为点在绳梯上。

    小地图原始分辨率较低，一个像素就可能对应十几个世界坐标。严格射线
    找不到时，可用 fallback_x_tol 在当前像素附近纠错，并用 ground_y_tol
    修正点击落在平台线下方一点点的视觉误差。
    """
    x, y0 = float(wx), float(wy)
    best = None
    near_above = None
    footholds = getattr(md, "footholds", ()) or ()
    ropes = getattr(md, "ropes", ()) or ()
    ladders = getattr(md, "ladders", ()) or ()
    if not footholds and not ropes and not ladders:
        # 兼容旧测试/适配器：它们只提供 ground_at，没有原始几何。
        ground = getattr(md, "ground_at", None)
        if callable(ground):
            hit = ground(x, y0, tol=60.0, x_tol=ground_x_tol)
            if hit is not None:
                seg, gy = hit
                gx = x
                try:
                    lo, hi = sorted((float(seg["x1"]), float(seg["x2"])))
                    gx = min(hi, max(lo, x))
                except (KeyError, TypeError, ValueError):
                    pass
                return float(gx), float(gy), "ground"
        return (x, y0, "ground")
    for seg in footholds:
        gy = md.seg_y_at(seg, x) if hasattr(md, "seg_y_at") else None
        gx = x
        if gy is None and float(ground_x_tol or 0.0) > 0.0:
            lo, hi = sorted((float(seg.get("x1", 0.0)),
                             float(seg.get("x2", 0.0))))
            if lo - ground_x_tol <= x <= hi + ground_x_tol:
                gx = min(hi, max(lo, x))
                gy = (md.seg_y_at(seg, gx)
                      if hasattr(md, "seg_y_at") else None)
        if gy is not None:
            gy = float(gy)
            if y0 > gy >= y0 - float(ground_y_tol or 0.0):
                cand = (gy, float(gx), "ground")
                if (near_above is None
                        or abs(cand[0] - y0) < abs(near_above[0] - y0)):
                    near_above = cand
            elif gy >= y0:
                cand = (gy, float(gx), "ground")
                if best is None or cand[0] < best[0]:
                    best = cand
    for kind, rows in (("rope", ropes), ("ladder", ladders)):
        for r in rows:
            rx = float(r.get("x", 0.0))
            ya, yb = sorted((float(r.get("y1", 0.0)),
                             float(r.get("y2", 0.0))))
            if abs(x - rx) > float(climb_tol) or y0 > yb:
                continue
            cy = max(ya, y0)
            cand = (float(cy), rx, kind)
            if best is None or cand[0] < best[0]:
                best = cand
    chosen = near_above or best
    if chosen is None and float(fallback_x_tol or 0.0) > 0.0:
        fallback = None
        for seg in footholds:
            lo, hi = sorted((float(seg.get("x1", 0.0)),
                             float(seg.get("x2", 0.0))))
            gx = min(hi, max(lo, x))
            xdist = abs(x - gx)
            if xdist > float(fallback_x_tol):
                continue
            gy = md.seg_y_at(seg, gx) if hasattr(md, "seg_y_at") else None
            if gy is None:
                continue
            gy = float(gy)
            if gy < y0 - float(ground_y_tol or 0.0):
                continue
            cand = (xdist, abs(gy - y0), gy, gx, "ground")
            if fallback is None or cand[:2] < fallback[:2]:
                fallback = cand
        for kind, rows in (("rope", ropes), ("ladder", ladders)):
            for r in rows:
                rx = float(r.get("x", 0.0))
                ya, yb = sorted((float(r.get("y1", 0.0)),
                                 float(r.get("y2", 0.0))))
                xdist = abs(x - rx)
                if xdist > float(fallback_x_tol) or y0 > yb:
                    continue
                cy = max(ya, y0)
                cand = (xdist, abs(cy - y0), cy, rx, kind)
                if fallback is None or cand[:2] < fallback[:2]:
                    fallback = cand
        if fallback is not None:
            chosen = (fallback[2], fallback[3], fallback[4])
    return (float(chosen[1]), float(chosen[0]), chosen[2]) if chosen else None


def _goal_world_from_minimap(dbg, nx, ny):
    """把完整游戏帧上的归一化小地图点换算成世界坐标。

    使用后端当前帧的 HUD 裁切框、locator 画布和黄点作为锚点。这样选点
    不依赖浏览器缓存的世界坐标、视野框或相机矩阵。
    """
    nav = getattr(dbg, "nav", None)
    locator = getattr(nav, "mini", None)
    grabber = getattr(dbg, "grabber", None)
    if nav is None or locator is None or grabber is None:
        return None
    frame = grabber.snapshot()
    if frame is None or not hasattr(frame, "shape"):
        return None
    try:
        hud, box, _, _ = locator._hud_crop(frame, normalize=True)
        mini = getattr(locator, "last", {}) or {}
        dot_canvas = mini.get("canvas")
        dot_world = mini.get("world")
        win = mini.get("win") or (0.0, 0.0)
        if (hud is None or not box or len(box) < 4
                or not dot_canvas or len(dot_canvas) < 2
                or not dot_world or len(dot_world) < 2):
            return None
        fh, fw = frame.shape[:2]
        abs_x = float(nx) * float(fw)
        abs_y = float(ny) * float(fh)
        x0, y0, x1, y1 = [float(v) for v in box[:4]]
        if x1 <= x0 or y1 <= y0:
            return None
        u = (abs_x - x0) / (x1 - x0)
        v = (abs_y - y0) / (y1 - y0)
        click_px = (float(win[0]) + u * float(locator.cw),
                    float(win[1]) + v * float(locator.ch))
        click_w = locator.canvas_to_world(*click_px)
        dot_px_w = locator.canvas_to_world(
            float(dot_canvas[0]), float(dot_canvas[1]))
        wx = float(dot_world[0]) + float(click_w[0]) - float(dot_px_w[0])
        wy = float(dot_world[1]) + float(click_w[1]) - float(dot_px_w[1])
        return (wx, wy) if math.isfinite(wx) and math.isfinite(wy) else None
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


def _clamp_cfg(cfg):
    """误输入（0 / 负数 / 9999）会把图建成不可达，统一夹进合理区间。

    config 下发与从 json 恢复共用这一份，手改文件写崩也不会把图建死。
    """
    for k in ("jump_up", "jump_up_dx", "jump_dx"):
        cfg[k] = min(400.0, max(10.0, float(cfg[k])))
    cfg["anchor_dy"] = min(300.0, max(0.0, float(cfg.get("anchor_dy", 96.0))))
    cfg["mini_anchor_dy"] = min(300.0, max(0.0, float(
        cfg.get("mini_anchor_dy", cfg["anchor_dy"]))))
    cfg["jump_air_speed"] = min(400.0, max(
        0.0, float(cfg.get("jump_air_speed", 0.0) or 0.0)))
    cfg["double_jump_dx"] = min(400.0, max(
        cfg["jump_dx"], float(cfg.get("double_jump_dx", 190.0) or 190.0)))
    cfg["jump_airtime"] = min(2.0, max(
        0.0, float(cfg.get("jump_airtime", 0.0) or 0.0)))
    cfg["jump_gravity"] = min(10000.0, max(
        0.0, float(cfg.get("jump_gravity", 0.0) or 0.0)))
    cfg["jump_takeoff_vy"] = min(2000.0, max(
        0.0, float(cfg.get("jump_takeoff_vy", 0.0) or 0.0)))
    cfg["walk_speed"] = min(1000.0, max(
        0.0, float(cfg.get("walk_speed", 0.0) or 0.0)))
    cfg["mini_edge"] = min(500.0, max(-500.0, float(cfg.get("mini_edge", 0.0))))
    for k in ("jump_min_up", "land_inset"):
        cfg[k] = min(200.0, max(0.0, float(cfg[k])))
    # 格长太大会让绳梯吸附/落点内缩找不到节点、太小会炸出几万节点；
    # 提前量不允许为负（负的等于延后松键，只会更过冲）。
    cfg["step_len"] = min(200.0, max(10.0, float(cfg["step_len"])))
    cfg["walk_lead"] = min(60.0, max(0.0, float(cfg["walk_lead"])))
    # 原地跳与带方向跳分别由真机标定保存。两者相差几像素来自定位采样，
    # 不能先验地把方向跳夹回原地跳上限以下。
    # 斜跳上绳距离：离绳水平距离 ≤ 此值直接朝绳斜跳抓绳，不再走到绳子
    # 正下方对齐。0 = 旧行为（必须精确对齐）；太大（>跳距）会连出抓不到
    # 的边，夹到 160。
    cfg["rope_jump_dx"] = min(160.0, max(0.0,
                              float(cfg.get("rope_jump_dx", 100.0))))
    # 下落漂移（斜落）：drop_dx = 下落 120px 高度时按住方向键能漂移的水平
    # 距离（真机标定），上限随高度 sqrt 增长。0 = 旧行为（恒定 90px）。
    cfg["drop_dx"] = min(400.0, max(0.0, float(cfg.get("drop_dx", 90.0))))
    # 松键响应延迟：在线实测速度 v(px/s) × 该值(秒) = 自动提前松键量，
    # 抵消松键惯性过冲，不用再标 walk_lead。0 = 关闭；上限 0.50s。
    cfg["speed_brake"] = min(0.50, max(0.0,
                            float(cfg.get("speed_brake", 0.10))))
    # 跳跃空中提前松方向量：0 = 贴着目标才松（最容易冲过头），80 再大就
    # 基本没空中修正了。默认 JUMP_ARRIVE_X。
    cfg["jump_lead"] = min(80.0, max(0.0, float(cfg.get("jump_lead",
                                                        JUMP_ARRIVE_X))))
    cfg["jump_lead_trim"] = min(80.0, max(
        -20.0, float(cfg.get("jump_lead_trim", 0.0) or 0.0)))
    # 起跳前预对齐容差：jump 步按下 Alt 前先核对实际站位与规划起跳点的
    # 偏差，超过就先微调走过去、停住再跳（起跳点贴平台边缘，走过头=掉落）。
    # 0 = 旧行为（到 jump 步立即起跳）；太大（>40）会在 jump 步里走太久。
    # 默认 10。
    cfg["jump_align"] = min(60.0, max(0.0, float(cfg.get("jump_align", 10.0))))
    # 边缘降速微调区半径：跳板接近步里，人离行走方向侧平台边缘 ≤ 该值时
    # 改用短脉冲点按（低速微调），松键惯性小，不会全速冲出边缘掉落。
    # 0 = 关闭（旧行为）；太大（>200）会让整段平台都慢吞吞。默认 60。
    cfg["edge_slow"] = min(200.0, max(0.0,
                           float(cfg.get("edge_slow", 60.0))))
    # 定位调试面板可调的黄点/防抖阈值。mini_jump 是小黄点单帧最大位移；
    # stab_* 依次是人物/相机单帧跳变、传送候选容差和 EMA 平滑系数。
    cfg["mini_jump"] = min(800.0, max(10.0,
                           float(cfg.get("mini_jump", MINI_JUMP_MAX))))
    cfg["stab_player_jump"] = min(800.0, max(10.0,
                                  float(cfg.get("stab_player_jump", MAX_PLAYER_JUMP))))
    cfg["stab_cam_jump"] = min(800.0, max(10.0,
                                float(cfg.get("stab_cam_jump", MAX_CAM_JUMP))))
    cfg["stab_switch_frames"] = min(60, max(0, int(float(
                                    cfg.get("stab_switch_frames", SWITCH_FRAMES)))))
    cfg["stab_cand_tol"] = min(200.0, max(0.0,
                                float(cfg.get("stab_cand_tol", CAND_TOL))))
    cfg["stab_ema"] = min(1.0, max(0.0, float(cfg.get("stab_ema", EMA))))
    cfg["cam_dead_zone"] = min(20.0, max(0.0,
                              float(cfg.get("cam_dead_zone", CAM_DEAD_ZONE))))
    cfg["cam_dx"] = min(200.0, max(-200.0, float(cfg.get("cam_dx", 0.0))))
    cfg["cam_dy"] = min(200.0, max(-200.0, float(cfg.get("cam_dy", 0.0))))
    cfg["locate_patches"] = float(normalize_patch_count(
        cfg.get("locate_patches", 4)))
    # 起跳安全余量：起跳点离所在平台端点 < 该值 = 「危险贴边跳」。规划层给它
    # 加软代价（A* 能避就避）、执行层禁止快续强制松键站稳再跳。**只加代价，
    # 不硬禁**：离线实测硬禁「离端点 ≥8px」会把 13~23px 窄台的爬升链整条
    # 切断、全图不可达。0 = 旧行为；太大(>60)惩罚过重会逼 A* 绕远路。默认 12。
    cfg["takeoff_inset"] = min(60.0, max(0.0,
                              float(cfg.get("takeoff_inset", 12.0))))
    # 规划层跳跃安全余量：连边时要求 |dx| <= LIM - 该值，从源头不把
    # 「余量 1~3px 的贴线跳」选进最短路。0 = 旧行为；太大（>60）会
    # 把楼梯跳边全砍掉、逼 A* 绕远路甚至不可达。默认 12。
    cfg["jump_safety"] = min(60.0, max(0.0,
                            float(cfg.get("jump_safety", 12.0))))
    # 爬绳每像素代价：调小（如 0.5）A* 就爱走绳梯直达，不会绕平路一大圈。
    cfg["climb_cost"] = min(4.0, max(0.1, float(cfg.get("climb_cost",
                                                        CLIMB_COST))))
    # 步间校对：每步完成后松键、等坐标站稳这么久再重规划下一步（0 = 立即续跑）
    cfg["step_gap"] = min(3.0, max(0.0, float(cfg.get("step_gap", 0.45))))
    return cfg


def _sync_stab(stab, cfg):
    """跳变阈值可整体关掉，但 EMA / 死区始终跟随画面防抖开关。"""
    if stab is None:
        return
    limits_on = bool(cfg["stab_limits_on"])
    stab.limits_on = limits_on
    stab.player_jump = float(cfg["stab_player_jump"]
                             if limits_on else MAX_PLAYER_JUMP)
    stab.cam_jump = float(cfg["stab_cam_jump"]
                          if limits_on else MAX_CAM_JUMP)
    stab.switch_frames = int(cfg["stab_switch_frames"]
                             if limits_on else SWITCH_FRAMES)
    stab.cand_tol = float(cfg["stab_cand_tol"]
                          if limits_on else CAND_TOL)
    stab.ema = float(cfg["stab_ema"])
    stab.cam_dead_zone = float(cfg["cam_dead_zone"])


def _merge_saved(cfg, raw):
    """把保存的 json 合并回默认 cfg：只认已知键、按默认值校正类型，坏值忽略。"""
    if not isinstance(raw, dict):
        return cfg
    # 老配置只有一份 anchor_dy（历史上由名字牌标定）；迁移时把它作为
    # 名字牌基准并复制给小地图，之后小地图自动校正只改后者。
    if "mini_anchor_dy" not in raw and "anchor_dy" in raw:
        cfg["mini_anchor_dy"] = cfg.get("anchor_dy", 96.0)
    for k in CFG_FLOATS:
        if k in raw:
            try:
                cfg[k] = float(raw[k])
            except (TypeError, ValueError):
                pass
    for k in CFG_BOOLS:
        if k in raw:
            cfg[k] = bool(raw[k])
    for k in CFG_STRS:
        if k in raw:
            cfg[k] = str(raw[k])
    box = raw.get("hud_box_manual")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            vals = [int(float(v)) for v in box]
            x0, y0, x1, y1 = vals
            if x1 - x0 >= 40 and y1 - y0 >= 30 and x0 >= 0 and y0 >= 0:
                cfg["hud_box_manual"] = vals
        except (TypeError, ValueError):
            pass
    # 旧版默认值是 none；那时全局已经选定 CH9329/软件注入，寻路却仍然只读。
    # 没有 v2 选择标记的旧文件迁移为跟随全局出口；新版用户显式选“只读”会
    # 同时写入 input_choice_v2，之后不会被再次迁移。
    raw_input = raw.get("input")
    if raw_input == "none" and not raw.get("input_choice_v2"):
        cfg["input"] = "global"
    if cfg.get("input") not in ("global", "none", "hid", "soft", "auto"):
        cfg["input"] = "none"
    return _clamp_cfg(cfg)


class _GlobalInput:
    """寻路使用全局 Sender 时，只释放自己按过的键。

    全局 Sender 还同时服务挂机、测谎和自动解锁。直接调用它的 release_all()
    会把挂机正在按的方向键一起松开，所以这里记录寻路自己按下的键，停机时
    逐项抬起；CH9329 全量键盘帧由 Sender.__call__ 自己处理。
    """

    def __init__(self, sender):
        self.sender = sender
        self._held = set()

    @property
    def err(self):
        return str(getattr(self.sender, "err", "") or "")

    def __call__(self, name, down, force=False):
        try:
            result = self.sender(name, bool(down), force=force)
        except TypeError:
            # 测试替身或旧自定义 Sender 可能只实现两个参数。
            result = self.sender(name, bool(down))
        ok = result[0] if isinstance(result, tuple) and result else result
        if ok is not False:
            if down:
                self._held.add(name)
            else:
                self._held.discard(name)
        return result

    def release_all(self):
        for name in tuple(self._held):
            try:
                result = self.sender(name, False, force=True)
            except TypeError:
                result = self.sender(name, False)
            if not (isinstance(result, tuple) and result
                    and result[0] is False):
                self._held.discard(name)

    def pulse(self, name, ms=20):
        """把短按下沉到输入出口；兼容没有 pulse 的旧 Sender。"""
        if hasattr(self.sender, "pulse"):
            return self.sender.pulse(name, ms)
        self(name, True)
        try:
            time.sleep(max(0.005, float(ms) / 1000.0))
        finally:
            self(name, False, force=True)
        return True


def _load_saved(path):
    """读保存的参数；文件不存在 / 坏 json 一律当作没有（别让标定文件炸服务）。"""
    raw = jsonstore.read_json(path)
    return raw if isinstance(raw, dict) else {}


def _save_cfg(path, cfg):
    """原子写（见 infra/jsonstore.py），断电/并发也不会留半截 json。"""
    jsonstore.write_json(path, dict(cfg))


router = APIRouter()


def _jump_limit_detail(dbg, ddx, ddy, st):
    """按本步是一段跳还是二段跳，返回共用的可及上限。"""
    if int(st.get("air_jumps", 1) or 1) > 1 and dbg.graph is not None:
        return (float(dbg.graph.jump_up),
                double_jump_dx_limit(
                    ddy, dbg.graph.jump_up, dbg.graph.double_jump_dx),
                None, False)
    up_eff = (dbg.graph.jump_up_for_link(ddx) if dbg.graph is not None
              else jump_up_for(ddx, dbg.cfg["jump_up"],
                               dbg.cfg.get("jump_up_dx",
                                           dbg.cfg["jump_up"])))
    shp = jump_shape(ddx, ddy)
    shape_eff = bool(dbg.cfg.get("jump_shape", True) and shp is not None)
    min_up = (dbg.graph.jump_min_up if dbg.graph is not None
              else dbg.cfg.get("jump_min_up", 0.0))
    lim = jump_dx_limit(ddy, up_eff, dbg.cfg["jump_dx"],
                        min_up, dx=ddx,
                        shape=shape_eff,
                        air_speed=dbg.cfg.get("jump_air_speed"),
                        airtime=dbg.cfg.get("jump_airtime"))
    lim = _noise_vert_lim(lim, ddx, ddy, up_eff)
    bad_shape = (bool(dbg.cfg.get("jump_shape", True))
                 and shp is None)
    return up_eff, lim, shp, bad_shape


class NavDebugger:
    def __init__(self):
        self.lock = threading.RLock()
        self.grabber = None
        self._encode = None
        self._bring = None
        self.nav = None
        self.graph = None
        self.ov = None
        self.goal = None
        self.hwnd = None
        # jump_up / jump_dx 是**真机标定值**（离线默认 120 / 165）。真机轨迹里
        # 单跳峰值只有 ~78px、从未成功跨过 >105px 的水平跳；两者必须独立可校准，
        # 否则只收紧 jump_up 时 dy≈0 的平跳仍放行 165px，会连出根本跳不到的边。
        # jump_min_up：跳跃有最小腾空高度，rise 太小的一格矮台阶跳不上去。
        # land_inset：落点要离平台端点有内缩，不然容易没站稳就掉下去。
        # name_*：用玩家自己的名字牌模板做人物精定位，偏移可在页面校准。
        # step_len：A* 的**内部网格密度**（默认 SAMPLE=40），只决定图节点
        # 疏密，不是「真机走一格多长」的标定项 —— 执行层已改成连续巡航 +
        # 在线测速，走路步长与它解耦，一般不用调。
        # walk_lead：额外人工提前松键量，正常留 0 让 speed_brake 自动算。
        # jump_lead：跳跃空中提前松方向量，落点总冲过头就调大（默认 22）。
        # jump_align：起跳前预对齐容差（默认 10）——jump 步按下 Alt 前先核对
        #   实际站位与规划起跳点的偏差，超过就先微调走过去、停住再跳；
        #   已越过起跳点（朝边缘侧）立刻原地起跳绝不继续走。0 = 旧行为。
        #   配套：跳板接近步（下一步是 jump 的 walk）自动收紧到达容差并
        #   取消越线捷径，冲过起跳点会反向走回，不会走出平台边缘。
        #   标记写在 step 里（规划器生成完整路线时标注），不受巡航分段影响。
        # edge_slow：边缘降速微调区半径（默认 60px）——跳板接近步里人贴到
        #   平台边缘该范围内就改用短脉冲点按、低速挪到起跳点，松键惯性
        #   自然小（用户 2026-11-22 要求「到地形边缘自动把速度降下来微调」）；
        #   0 = 旧行为（一路全速）。edge_lo/edge_hi 由规划器写进 step。
        # climb_cost：爬绳每像素代价，调小（0.5）路线就优先爬绳不绕圈（默认 1.9）。
        # step_gap：决策点（跳/爬/落/终点）前的精定位停顿（默认 0.45s）。
        # rope_jump_dx：斜跳上绳距离（默认 100）——离绳水平距离 ≤ 此值直接朝绳
        #   斜跳抓绳（默认方式，空中按住方向键自带对齐修正，不要求先像素级
        #   对齐到绳底）；超过此值才走过去，0 = 旧行为。改了会重建导航图。
        # cruise：自动寻路连续巡航（默认开）——连续同向 walk 一口气跑完，
        #   只在决策点停下精定位；关掉 = 旧行为（每步停 + 校对）。
        # speed_brake：松键响应延迟（默认 0.10s），在线速度 × 它 = 自动
        #   提前松键量；0 = 关闭自动刹车。
        # drop_dx：下落漂移（斜落）——下落 120px 高度时按住方向键能漂移的
        #   水平距离（真机标定），高度越高上限越大（sqrt 增长）；
        #   0 = 旧行为（恒定 90px）。改了会重建导航图。
        # drop_through：下穿软平台（默认开）——站平台中间按住 下+跳 直接
        #   落到正下方，不必走到平台端点。改了会重建导航图。
        self.cfg = {"anchor_dy": 96.0, "mini_anchor_dy": 96.0,
                    "jump_up": 78.0, "jump_up_dx": 58.0,
                    "jump_dx": 105.0, "double_jump_dx": 190.0,
                    "double_jump": False, "jump_air_speed": 0.0,
                    "jump_airtime": 0.0, "jump_gravity": 0.0,
                    "jump_takeoff_vy": 0.0, "walk_speed": 0.0,
                    "jump_min_up": JUMP_MIN_UP if JUMP_MIN_UP > 0 else 30.0,
                    "land_inset": LAND_INSET if LAND_INSET > 0 else 20.0,
                    "step_len": SAMPLE, "walk_lead": 0.0,
                    "jump_lead": JUMP_ARRIVE_X, "jump_align": 10.0,
                    "edge_slow": 60.0, "takeoff_inset": 12.0,
                    "climb_cost": CLIMB_COST, "step_gap": 0.45,
                    "rope_jump_dx": 100.0, "speed_brake": 0.10,
                    "cruise": True, "drop_dx": 90.0, "drop_through": True,
                    "jump_safety": 12.0, "jump_shape": True,
                    "jump_lead_trim": 0.0,
                    "name_dx": NAME_DX, "name_dy": NAME_DY, "name_on": True,
                    "input": "global", "port": "", "stab_on": True,
                    "input_choice_v2": False,
                    "stab_limits_on": True,
                    "terrain_log_on": False,
                    "nav_enabled": False,
                    "mini_jump": MINI_JUMP_MAX,
                    "mini_edge_on": True,
                    "mini_edge": 0.0,
                    "stab_player_jump": MAX_PLAYER_JUMP,
                    "stab_cam_jump": MAX_CAM_JUMP,
                    "stab_switch_frames": SWITCH_FRAMES,
                    "stab_cand_tol": CAND_TOL,
                    "stab_ema": EMA,
                    "cam_dead_zone": CAM_DEAD_ZONE,
                    "cam_dx": 0.0, "cam_dy": 0.0,
                    "locate_patches": 4.0,
                    "show_frame": True, "show_annot": True,
                    "rope_anchor": True,
                    "hud_box_manual": None,  # manual minimap region [x0,y0,x1,y1]
                    "map_id": ""}
        self._default_cfg = dict(self.cfg)
        # 页面调好的参数重启不再丢：从数据目录的 navdbg.json 恢复（出口也记住，
        # 想回只读就在页面切「只读」；删掉这个文件 = 全部回默认）。
        self.cfg = _merge_saved(dict(self._default_cfg), _load_saved(CFG_FILE))
        self._cfg_file = CFG_FILE
        self.stab = None
        self.steps = []
        self.ids = []
        self.step_i = 0
        self.cost = None
        self.route = None            # 路线代价构成（解释为什么绕路）
        self.route_preview = False   # true = 右键规划出的静态预览路线
        self.route_reachable = None  # None 未规划 / True 全程可达 / False 部分不可达
        self.route_blocked = None    # 不可达区间 {"from": [...], "to": [...]}
        self._force_replan = False   # 跳掉/滑落到下层后，下次站稳必须重规划
        self.mode = "idle"           # idle / running / settling / error
        self.err = ""
        self.sender = None
        self._owned_senders = []
        self.release = None
        self.sender_desc = "只读（不发真键）"
        self.pilot = None
        self.auto_run = False        # 自动寻路：步完成后自动续下一步直到目标
        self._auto_next = False      # 本 tick 刚完成一步、待进入步间校对的标记
        # 自动寻路的重规划历史 (人物x, 新计划第0步方向)：振荡防护用。
        # 每步都整条 A* 时，起点吸附在相邻节点间摆动会让 A* 在两条代价
        # 接近的路线间来回翻转 —— 第0步方向 + - + -、人物原地左右踏步。
        self._replan_hist = collections.deque(maxlen=8)
        # 卡死防护：连续 N 次自动重规划的第 0 步都是「人物已站在其终点上」
        # 的零作用微步 → 重规划在原地打转（典型：微型桥接 walk 一帧完成、
        # 重规划又吸附回同一节点再生成同一微步，后面的 DROP 永远排不到），
        # 到 SAME_REPLAN_LIMIT 停机提示，别空转一天。
        self._same_replans = 0
        # 自动纠错预算：卡住 / 跳抓绳失败掉回原位时不再死等人工 —— 从实际
        # 位置重规划续跑；只有相对上次纠错起点没有净推进、连续失败超过
        # STUCK_RECOVER_MAX 次才真正停机（防原地无限重试）。
        self._stuck_streak = 0
        self._stuck_anchor = None
        # 连续巡航段：_continue_auto 一次把 N 个同向 walk 步交给 Pilot，
        # 段内换步不松键、不停顿；段末（跳/爬/落/拐弯/终点）才 settle 精定位。
        self._cruise_active = False       # 本次 running 是否处于巡航段
        self._cruise_start = 0            # 巡航段在 steps 里的起始索引
        self._cruise_n = 1                # 巡航段步数
        # 步间校对状态：松键等定位收敛，期间坐标持续刷新
        self.settle_until = 0.0
        self.settle_deadline = 0.0
        self.settle_stable = 0
        self.settle_jitter = 0.0     # 最近窗口内脚底坐标的最大抖动（显示用）
        self._settle_hist = collections.deque(maxlen=SETTLE_FRAMES)
        self._still_n = 0           # 连续静止帧数（跨 running/settling，判断真停稳）
        self.frame_jpg = b""
        self._navdbg_page_t = 0.0     # 最近一次有 /navdbg 页面在看的时刻
        self._stream_nav_t = 0.0      # 最近一次 /stream 带 nav=1 来取标注的时刻
        self._force_refresh_t = 0.0   # 用户点寻路时强制定位管线刷新几帧
        self._last_grab_ts = 0.0      # 上次处理的抓屏帧时间戳（去重用）
        self.frame_no = 0
        self._frame_w = 1100.0       # 标注画布全分辨率宽（点图选目标的换算用）
        self.info = {}
        self.log = collections.deque(maxlen=600)
        self.trail = collections.deque(maxlen=TRAIL_MAX)
        self.last_beat = time.monotonic()
        self.thread = None
        self.stop_evt = threading.Event()
        # 当前寻路执行代的取消信号。停止接口先置位并直接松键，不等待
        # self.lock；旧 Pilot 因此不会在后台 tick 尾部把键重新按下去。
        self._active_cancel = None
        self._active_stop_reason = ""
        self.calib_thread = None
        self.calib_stop_evt = threading.Event()
        self._prev_t = None
        self._auto_plan_done = False     # 首次定位成功时自动出一次计划
        self._last_move_dir = 0
        self._last_move_x = None
        self._dir_flip_count = 0
        self._last_edge_note_log = 0.0
        self._last_edge_t = 0.0
        self._edge_recovery_active = False
        self._settle_step = None
        self.map_id = MAP_ID             # 当前流水线用的地图
        self._last_anchor_replan = 0.0
        self._dark_frames = 0            # 换图黑屏过渡帧数
        self._last_render_t = 0.0        # 标注渲染节流（浏览器 200ms 拉一次）
        self._last_pilot_tick = 0.0      # 上一帧真正进入 Pilot 的时刻
        self._last_st = None             # 最近一次 nav.update 的状态，主页复用同一套标注逻辑
        self._last_pw = None             # 最近一次平滑后的玩家世界坐标
        self._last_pw_source = None
        self._last_feet = None
        self._mini_view_stable = None    # 紫框显示值；范围线仍用未平滑的视窗
        self._last_localization_at = 0.0
        self._last_frame_at = 0.0
        self._cam_lost_since = 0.0
        self._climb_done_t = 0.0
        self._action_done_t = 0.0
        self._action_done_kind = ""
        self._last_loc_log = 0.0
        self._last_ground_fallback_log = 0.0
        self._anchor_hist = []           # 静止窗口，用于自动校正 anchor_dy
        self._anchor_hist_source = None
        self.calib = {"running": False, "stage": "", "progress": "",
                      "results": {}, "metrics": {}, "trials": [],
                      "failed_trials": [], "walk": {}}

    # ---- 由 server.py 注入，避免循环导入 ---------------------------------
    def bind(self, grabber, encode_fn, bring_fn=None, char_provider=None):
        self.grabber = grabber
        self._encode = encode_fn
        self._bring = bring_fn
        self.char_provider = char_provider
        self.teleport_callback = None

    def _feet_for(self, pw, source):
        """定位器的中心坐标 → 脚底；名字牌与小地图使用各自的纵向偏移。"""
        if not pw:
            return None
        cfg = getattr(self, "cfg", {}) or {}
        key = ("mini_anchor_dy" if source == "minimap"
               else "anchor_dy")
        dy = float(cfg.get(key, cfg.get("anchor_dy", 0.0)) or 0.0)
        return (float(pw[0]), float(pw[1]) + dy)

    def _feet_grounded(self, feet, tol=12.0):
        """脚底是否真的踩在当前地图的 foothold 上。"""
        if feet is None or self.nav is None:
            return False
        try:
            return self.nav.md.ground_at(
                float(feet[0]), float(feet[1]), tol=tol,
                x_tol=GROUND_X_TOL) is not None
        except Exception:                                  # noqa: BLE001
            return False

    def _pilot_action(self):
        """返回当前真实执行的子动作；连续路线外层本身不表示物理状态。"""
        step = getattr(getattr(self, "pilot", None), "step", None) or {}
        action = step.get("action")
        if action == "continuous_route":
            state = (getattr(self.pilot, "_continuous_route_state", None)
                     or {})
            return state.get("current_action") or action
        return action

    def _repair_grounded_source(self, st, active_action=None):
        """名牌脚底悬空而小地图黄点落地时，回退到小地图坐标。

        真机在顶层平台向左走时遇到过名牌锚点向下漂约 12px：它恰好落在
        “名牌世界坐标/黄点世界坐标”原有的一致性容差内，但经过各自的
        脚底偏移后，名牌脚底已经落到平台下方，稳定器又会把连续几帧的同一
        错误候选当成传送。地图 foothold 是独立证据：小地图换算的脚底确实
        踩地、名牌换算的脚底悬空，且当前不是主动跳跃/下落/爬绳，就应使用
        小地图落地点，避免把错误锚点带进稳定器和控制闭环。
        """
        if not st or self.nav is None:
            return st, False
        source = st.get("player_source")
        mini = st.get("mini") or {}
        raw_pw = st.get("player_world")
        mini_world = mini.get("world")
        if (source not in ("nameplate", "plate") or raw_pw is None
                or not mini.get("ok") or mini_world is None
                or active_action in ("jump", "drop", "climb")):
            return st, False
        raw_feet = self._feet_for(raw_pw, source)
        mini_feet = self._feet_for(mini_world, "minimap")
        if (self._feet_grounded(raw_feet)
                or not self._feet_grounded(mini_feet)):
            return st, False
        try:
            hit = self.nav.md.ground_at(
                float(mini_feet[0]), float(mini_feet[1]), tol=12.0,
                x_tol=GROUND_X_TOL)
        except Exception:                                  # noqa: BLE001
            hit = None
        snapped = list(mini_world)
        if hit is not None:
            mini_dy = float(self.cfg.get(
                "mini_anchor_dy", self.cfg.get("anchor_dy", 0.0)) or 0.0)
            snapped[1] = float(hit[1]) - mini_dy
        repaired = dict(st)
        repaired["player_world"] = snapped
        repaired["player_source"] = "minimap"
        repaired["ground_fallback"] = True
        return repaired, True

    # ---- 初始化（懒加载：第一次访问页面才建定位器/图/找窗口） ------------
    def _build_nav(self):
        self._last_localization_at = 0.0
        self.info.pop("localization", None)
        data_dir = navigation_root() / str(self.map_id)
        if not (data_dir / "annotations.json").exists():
            self._log(f"地图 {self.map_id} 没有导航数据（{data_dir}），"
                      f"回退默认 {MAP_ID}；可用 /navdbg 页面继续导航")
            self.map_id = MAP_ID
        self.nav = NavPipeline(self.map_id, quiet=True,
                               name_dx=self.cfg["name_dx"],
                               name_dy=self.cfg["name_dy"],
                               use_nameplate=self.cfg["name_on"],
                               anchor_dy=self.cfg.get(
                                   "mini_anchor_dy", self.cfg["anchor_dy"]),
                               char_provider=getattr(self, "char_provider", None),
                               teleport_callback=getattr(self, "teleport_callback", None),
                               patch_count=self.cfg["locate_patches"])
        self.nav.mini_jump_max = (self.cfg["mini_jump"]
                                  if self.cfg["stab_limits_on"]
                                  else float("inf"))
        self.nav.mini_edge_on = bool(self.cfg["mini_edge_on"])
        self.nav.mini_edge = float(self.cfg["mini_edge"])
        self.nav.cam_dx = float(self.cfg["cam_dx"])
        self.nav.cam_dy = float(self.cfg["cam_dy"])
        self.graph = NavGraph(self.nav.md,
                              jump_up=self.cfg["jump_up"],
                              jump_up_dx=self.cfg["jump_up_dx"],
                              jump_dx=self.cfg["jump_dx"],
                              jump_air_speed=self.cfg["jump_air_speed"],
                              jump_airtime=self.cfg["jump_airtime"],
                              double_jump=self.cfg["double_jump"],
                              double_jump_dx=self.cfg["double_jump_dx"],
                              jump_min_up=self.cfg["jump_min_up"],
                              land_inset=self.cfg["land_inset"],
                              step_len=self.cfg["step_len"],
                              climb_cost=self.cfg["climb_cost"],
                              rope_anchor=self.cfg["rope_anchor"],
                              rope_jump_dx=self.cfg["rope_jump_dx"],
                              drop_dx=(self.cfg["drop_dx"] or None),
                              drop_through=self.cfg["drop_through"],
                              jump_safety=self.cfg["jump_safety"],
                              takeoff_inset=self.cfg["takeoff_inset"],
                              jump_shape=self.cfg["jump_shape"])
        self.stab = ViewStabilizer()
        _sync_stab(self.stab, self.cfg)
        self.ov = Overlay(StableLocator(self.nav.loc))
        self.goal = self.graph.top_goal()

    def _apply_manual_hud_box(self):
        """建图后套用手动框选的小地图区域，不再自动探测 HUD。"""
        box = self.cfg.get("hud_box_manual")
        if box and self.nav is not None:
            self.nav.set_hud_box(box)

    def clear_hud_box(self):
        """删除小地图框选和地图匹配，等待黑屏恢复后重新识别。"""
        with self.lock:
            for key in ("hud_box_manual", "hud_box_frame",
                        "hud_seed_point", "hud_seed_frame",
                        "hud_box_refined"):
                self.cfg[key] = None
            self.cfg["map_id"] = ""
            for key in ("mini_hud", "mini_dot_px", "mini_dot_norm",
                        "mini_view_norm", "mini_world", "player_world", "feet"):
                self.info[key] = None
            self.info["mini_ok"] = False
            self.info["mini_conf"] = None
            self.info["loc_ok"] = False
            self.info["loc_conf"] = None
            self.info["source"] = None
            self.info["cam_mode"] = None
            self.map_id = ""
            self._halt("删除小地图区域，等待刷新")
            self._last_st = None
            self._last_pw = None
            self._last_pw_source = None
            self._last_feet = None
            self._mini_view_stable = None
            self._last_localization_at = 0.0
            self.nav = None
            self.graph = None
            self.ov = None
            self.stab = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.route = None
            self.trail.clear()
            self._auto_plan_done = False
            self.goal = None
            self.err = "已删除小地图区域，请点击刷新小地图"
            msg = "已删除小地图区域，请点击刷新小地图"
        err = ""
        try:
            _save_cfg(self._cfg_file, self.cfg)
        except OSError as e:                                  # noqa: BLE001
            err = f"小地图区域保存失败：{e}"
        return not err, err or msg

    def sync_hud_box(self, box, frame_size=None, map_id=None):
        """同步基础小地图刷新出来的框，已知地图号时直接应用，避免清空匹配。"""
        try:
            vals = [int(round(float(v))) for v in box]
            if len(vals) != 4 or vals[2] - vals[0] < 40 or vals[3] - vals[1] < 30:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            return False, "框选坐标无效"
        with self.lock:
            self.cfg["hud_box_manual"] = vals
            if frame_size is not None:
                self.cfg["hud_box_frame"] = [int(v) for v in frame_size]
            matched = str(map_id or "").strip()
            if matched:
                self.set_map(matched)
                return True, ""
            self.cfg["map_id"] = ""
            self.map_id = ""
            self._halt("小地图已刷新，等待重新匹配")
            self.nav = None
            self.graph = None
            self.ov = None
            self.stab = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.route = None
            self.trail.clear()
            self._auto_plan_done = False
            self.goal = None
            for key in ("mini_hud", "mini_dot_px", "mini_dot_norm",
                        "mini_view_norm", "mini_world"):
                self.info[key] = None
            self.info["mini_ok"] = False
            self.err = "小地图已刷新，等待重新匹配"
        return True, ""

    def set_map(self, map_id):
        """手动切换地图：用户在页面选好图号后调用，跳过 HUD 自动识别。"""
        map_id = str(map_id or "").strip()
        if not map_id:
            return False, "map_id 不能为空"
        data_dir = navigation_root() / map_id
        if not (data_dir / "annotations.json").is_file():
            return False, f"地图 {map_id} 没有导航数据（{data_dir}）；先把小地图数据复制进 mapdata"
        if self.mode == "running":
            return False, "自动寻路运行中，先停止再切图"
        if map_id == self.map_id and self.nav is not None:
            return True, f"已经在 {map_id}"
        self._halt(f"手动切换地图 {map_id}")
        self.map_id = map_id
        self.cfg["map_id"] = map_id
        try:
            _save_cfg(self._cfg_file, self.cfg)
        except OSError as e:                                  # noqa: BLE001
            self._log(f"地图选择保存失败：{e}")
        ready, why = self.setup_ready()
        if not ready:
            self._halt("手动地图已保存，定位未激活")
            self.nav = None
            self.graph = None
            self.ov = None
            self.stab = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.route = None
            self.trail.clear()
            self._auto_plan_done = False
            self.err = why
            self._log(f"地图 {map_id} 已保存，但定位未激活：{why}")
            return True, f"已保存；{why}，激活后再启动寻路"
        self._build_nav()
        self._apply_manual_hud_box()
        self.steps = []
        self.ids = []
        self.step_i = 0
        self.route = None
        self.trail.clear()
        self._auto_plan_done = False
        self._log(f"手动切换地图 map={map_id}（{self.nav.md.name or ''}）")
        return True, ""

    def setup_ready(self):
        """Require a manual HUD box and a selected map before startup."""
        map_id = str(self.cfg.get("map_id") or "").strip()
        box = self.cfg.get("hud_box_manual")
        if not map_id:
            return False, "请先刷新小地图并匹配地图"
        if not (navigation_root() / map_id / "annotations.json").is_file():
            return False, f"地图 {map_id} 缺少 mapdata 导航数据"
        try:
            x0, y0, x1, y1 = [int(v) for v in box]
            ready = x1 > x0 and y1 > y0
        except (TypeError, ValueError):
            ready = False
        if not ready:
            return False, "请先刷新小地图区域"
        return True, ""

    def ensure(self):
        with self.lock:
            # The router is registered before the navigation service starts.
            # Do not initialize navigation or call snapshot() until bind().
            if self.grabber is None:
                return False
            ready, msg = self.setup_ready()
            if not ready:
                self.err = msg
                return False
            if self.nav is None:
                # 手动模式：用上次记住的图号 + 手动框选区域直接建定位器。
                if self.cfg.get("map_id"):
                    self.map_id = self.cfg["map_id"]
                self._build_nav()
                self._apply_manual_hud_box()
                self._log(f"定位器/导航图就绪 map={self.map_id} jump_up={self.cfg['jump_up']} "
                          f"jump_dx={self.cfg['jump_dx']} "
                          f"min_up={self.cfg['jump_min_up']} "
                          f"inset={self.cfg['land_inset']} "
                          f"名字牌={'开' if self.cfg['name_on'] else '关'} 画面防抖=开")
            if self.hwnd is None:
                self.hwnd = wincap.find_window()
                self._log(f"游戏窗口 hwnd={self.hwnd}")
            if ((not HEADLESS or NO_ADMIN)
                    and (self.thread is None or not self.thread.is_alive())):
                self.stop_evt.clear()
                self.thread = threading.Thread(target=self._loop, daemon=True,
                                               name="navdbg")
                self.thread.start()
            return self.nav is not None

    def reset(self):
        with self.lock:
            self._halt("重新初始化")
            self.stop_evt.set()
            self.nav = None
            self.graph = None
            self.ov = None
            self.stab = None
            self.hwnd = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.frame_jpg = b""
            self.trail.clear()
            self.err = ""
            self.mode = "idle"
            self._auto_plan_done = False
            self._last_anchor_replan = 0.0
        return self.ensure()

    # ---- 日志 / 停机 -----------------------------------------------------
    def _log(self, msg):
        log = getattr(self, "log", None)
        if log is not None:
            log.append(f"{time.strftime('%H:%M:%S')} {msg}")

    def _halt(self, why=""):
        """松掉所有键并回到 idle。任何异常路径都必须走这里。"""
        try:
            if self.pilot is not None:
                self.pilot.release_all()
        except Exception:                                   # noqa: BLE001
            pass
        try:
            if self.release is not None:
                self.release()
        except Exception:                                   # noqa: BLE001
            pass
        self.mode = "idle"
        self._force_replan = False
        self.route_preview = False
        self.route_reachable = None
        self.route_blocked = None
        if why:
            self._log(f"停机：{why}")
        self.info["last_halt"] = why
        # 若本次由取消信号触发，旧 Pilot 自己仍持有已经置位的 Event；这里只
        # 清掉当前代引用，下一次启动会创建全新的 Event，不会误取消新路线。
        self._active_cancel = None

    def _current_run_cancelled(self):
        event = getattr(self, "_active_cancel", None)
        return bool(event is not None and event.is_set())

    def _release_control_inputs_now(self):
        """停止请求入口使用：不等 debugger 总锁，立即释放寻路按过的键。"""
        pilot = getattr(self, "pilot", None)
        if pilot is not None:
            try:
                pilot.release_all()
            except Exception:                               # noqa: BLE001
                pass
        release = getattr(self, "release", None)
        if release is not None:
            try:
                release()
            except Exception:                               # noqa: BLE001
                pass
        # 全局出口包了一层“只释放寻路自己按过的键”；急停再补一次底层
        # 全零帧，覆盖极窄并发窗口里 CH9329 残留的按下状态。
        base = getattr(getattr(self, "sender", None), "sender", None)
        base_release = getattr(base, "release_all", None)
        if callable(base_release):
            try:
                base_release()
            except Exception:                               # noqa: BLE001
                pass

    def _finish_arrival(self, msg="自动寻路：到达目标，停机 ✅"):
        """到达后释放按键、停止标注，并清掉本轮路线/目标/轨迹。"""
        self.auto_run = False
        self._auto_next = False
        self._halt("")
        # 寻路已经完成，地形标注随本轮任务一起结束。先关运行开关再清状态，
        # /stream 的下一帧就会直接返回原画面，不再叠加缓存的地形和路线。
        cfg = getattr(self, "cfg", None)
        if isinstance(cfg, dict):
            cfg["nav_enabled"] = False
            cfg_file = getattr(self, "_cfg_file", None)
            if cfg_file is not None:
                try:
                    _save_cfg(cfg_file, cfg)
                except OSError as e:
                    self._log(f"寻路完成后关闭标注开关保存失败：{e}")
        self.err = ""
        self.steps = []
        self.ids = []
        self.step_i = 0
        self.cost = None
        self.route = None
        self.route_preview = False
        self.route_reachable = None
        self.route_blocked = None
        self.goal = None
        self.trail.clear()
        self._cruise_active = False
        self._cruise_n = 0
        self.settle_until = 0.0
        self.settle_deadline = 0.0
        self._settle_hist.clear()
        self._auto_plan_done = True
        self._settle_step = None
        self._force_replan = False
        self._last_pilot_tick = 0.0
        self._still_n = 0
        self._pilot_trace_prev = []
        self.pilot = None
        self._log(msg)

    def touch(self):
        self.last_beat = time.monotonic()

    def refresh_localization(self, timeout=0.8):
        """Refresh positioning only when the current result is not usable."""
        self.touch()
        if not self.ensure():
            return False, self.err or "定位器还没起来"
        now = time.monotonic()
        with self.lock:
            age = now - float(self._last_localization_at or 0.0)
            if (0.0 <= age <= 0.25 and self._localization_safe()
                    and self.ov is not None and self.ov.loc.M is not None):
                return True, ""
            mini = self.info or {}
            mini_conf = mini.get("mini_conf")
            need_cache_reset = (
                mini.get("mini_ok") is False
                and (mini_conf is None or float(mini_conf) < 0.45)
            )
            if need_cache_reset and self.nav is not None and self.nav.mini is not None:
                self.nav.mini.reset_match_cache()
            started_at = float(self._last_localization_at or 0.0)
            self._force_refresh_t = now
        deadline = now + max(0.1, float(timeout))
        safe = False
        while time.monotonic() < deadline:
            with self.lock:
                safe = (self._last_localization_at > started_at
                        and self._localization_safe()
                        and self.ov is not None
                        and self.ov.loc.M is not None)
            if safe:
                break
            time.sleep(TICK)
        with self.lock:
            self._force_refresh_t = 0.0
            if safe:
                return True, ""
            mini_conf = self.info.get("mini_conf")
            if self.info.get("mini_ok") is False and mini_conf is not None:
                reason = f"小地图匹配未恢复（置信度 {float(mini_conf):.2f}）"
            elif self.info.get("dark"):
                reason = "当前处于换图或黑屏画面"
            else:
                reason = "刷新画面后仍未定位到人物，请确认人物和小地图可见"
            self.err = reason
            return False, reason

    def mark_page(self):
        """只有真正打开 /navdbg 页或拉它的帧时才标记；主页 /stream 的
        状态轮询不算。后台循环据此决定要不要持续渲染 frame_jpg。"""
        self._navdbg_page_t = time.monotonic()

    def mark_stream(self):
        """/stream 带 nav=1 每帧都会调用；后台循环据此知道有人在看地形标注。"""
        self._stream_nav_t = time.monotonic()

    # ---- 一键标定：真机测走路速度 / 跳高 / 跳远 ---------------------------
    # 主动让角色动几下（右走一段 → 原地跳 → 平跳），从定位轨迹反算
    # speed_brake / jump_up / jump_dx 并写回 cfg。anchor_dy、jump_up_dx
    # 这类依赖"绝对地面基准"或"斜跳姿态"的参数测不了，仍由页面手填。
    def calibrate(self):
        with self.lock:
            if self.calib["running"]:
                return False, "标定已经在跑了，等它结束"
            if self.calib_thread is not None and self.calib_thread.is_alive():
                return False, "标定正在停止，请稍后再试"
            if self.mode == "running":
                return False, "正在执行路线，先「停止」再标定"
            if not self._has_real_input():
                return False, ("当前出口是「只读」，标定要真实按键："
                               "先进入 CH9329/软件注入模式，或在页面改按键出口")
            if not self.ensure():
                return False, self.err or "初始化失败"
            if not self._localization_safe():
                return False, "定位不可靠，不能开始标定"
            if self.cfg["input"] == "soft" and wincap.is_admin() is not True:
                return False, ("软件注入需要管理员权限（UIPI 会拦普通进程的"
                               "SendInput），请在 WebUI 启动页选择「软件模拟键鼠」重启服务")
            if not wincap.is_foreground(self.hwnd):
                if self._bring is not None:
                    try:
                        self._bring()
                    except Exception:                        # noqa: BLE001
                        pass
                    for _ in range(12):
                        if wincap.is_foreground(self.hwnd):
                            break
                        time.sleep(0.05)
                if not wincap.is_foreground(self.hwnd):
                    return False, ("游戏窗口前置失败，手动点一下任务栏里的"
                                   "游戏窗口再点标定")
            try:
                sender, release, desc, _ = self._make_sender()
            except Exception as e:                           # noqa: BLE001
                return False, f"按键出口起不来：{e}"
            self.calib.update({"running": True, "stage": "准备",
                               "progress": "", "results": {},
                               "metrics": {}, "trials": [],
                               "failed_trials": [], "walk": {}})
            self.calib_stop_evt.clear()
            # 暂停后台 _loop：标定线程自己抓帧喂 nav.update，两条线程同时
            # 跑会互相污染稳定器和定位结果。
            self.stop_evt.set()
            if self.thread is not None:
                self.thread.join(timeout=0.5)
            self.sender_desc = desc
            self.calib_thread = threading.Thread(
                target=self._calibrate_run,
                args=(sender, release, desc),
                daemon=True, name="navdbg-calib",
            )
            self.calib_thread.start()
            self._log(f"一键标定开始（{desc}）：角色会向右走一段并原地/平跳各一次")
            return True, f"标定开始（{desc}），请别动鼠标键盘、别切窗口"

    def _calib_set(self, stage, progress=""):
        with self.lock:
            self.calib["stage"] = stage
            if progress:
                self.calib["progress"] = progress
            self._log(f"[标定] {stage}" + (f"：{progress}" if progress else ""))

    def _check_calib_stop(self):
        if self.calib_stop_evt.is_set():
            raise RuntimeError("标定已取消")

    def _calibrate_run(self, sender, release, desc):
        try:
            last_stamp = None
            last_frame_time = time.monotonic()

            def snap_feet():
                nonlocal last_stamp, last_frame_time
                self._check_calib_stop()
                stamp = getattr(self.grabber, "stamp", None)
                if callable(stamp):
                    current_stamp = stamp()
                    if last_stamp is None or current_stamp > last_stamp:
                        last_stamp = current_stamp
                        last_frame_time = time.monotonic()
                    elif time.monotonic() - last_frame_time > 0.5:
                        raise RuntimeError("画面已过期，标定已停止")
                frame = self.grabber.snapshot()
                if frame is None:
                    raise RuntimeError("抓屏失败，标定已停止")
                st = self.nav.update(frame)
                if not st.get("ok"):
                    raise RuntimeError("全景定位失败，标定已停止")
                pw = st.get("player_world")
                if not pw:
                    return None
                return self._feet_for(pw, st.get("player_source"))

            def snap_point():
                feet = snap_feet()
                return (None if feet is None
                        else (time.monotonic(), feet[0], feet[1]))

            def wait_still(sec=0.35):
                """等到 x/y 连续 sec 秒都稳定，返回稳定窗口的中位坐标。"""
                recent = collections.deque()
                t0 = time.monotonic()
                while time.monotonic() - t0 < sec + 3.0:
                    point = snap_point()
                    if point is not None:
                        recent.append(point)
                    keep_for = max(sec, 0.30) + 0.15
                    while recent and recent[0][0] < time.monotonic() - keep_for:
                        recent.popleft()
                    if len(recent) >= 4 and recent[-1][0] - recent[0][0] >= sec:
                        xs = [p[1] for p in recent]
                        ys = [p[2] for p in recent]
                        if max(xs) - min(xs) <= 8.0 and max(ys) - min(ys) <= 8.0:
                            return (float(np.median(xs)), float(np.median(ys)))
                    time.sleep(0.003)
                if recent:
                    xs = [p[1] for p in recent]
                    ys = [p[2] for p in recent]
                    detail = (f"x 幅 {max(xs) - min(xs):.1f}px，"
                              f"y 幅 {max(ys) - min(ys):.1f}px，{len(recent)} 帧")
                else:
                    detail = "期间没有拿到定位结果"
                raise RuntimeError(f"角色位置一直不稳定：{detail}")

            def ground_info(x, y):
                hit = self.nav.md.ground_at(x, y, tol=75.0)
                if hit is None:
                    return None, None
                seg, gy = hit
                return seg, float(gy)

            def safe_rooms(x, y):
                """当前平台左右还能安全走/跳多远（已扣碰撞半宽和端点余量）。"""
                seg, gy = ground_info(x, y)
                if seg is None:
                    return None
                bounds = (self.graph.platform_bounds.get(int(seg["id"]))
                          if self.graph is not None else None)
                lo, hi = (bounds if bounds is not None else
                          sorted((float(seg["x1"]), float(seg["x2"]))))
                half = float(getattr(self.nav.md, "body_half_w", 0.0) or 0.0)
                margin = 45.0 + half
                left = max(0.0, x - lo - margin)
                right = max(0.0, hi - x - margin)
                layer = seg.get("layer")
                if half > 0:
                    for wall in self.nav.md.footholds:
                        if (abs(float(wall["x2"]) - float(wall["x1"])) >= 1.0
                                or int(wall.get("layer") or 0) != int(layer or 0)):
                            continue
                        wx = float(wall["x1"])
                        wlo, whi = sorted((float(wall["y1"]), float(wall["y2"])))
                        if not (wlo < y - 3.0 and y <= whi + 5.0):
                            continue
                        if wx > x:
                            right = min(right, max(0.0, wx - x - half - margin))
                        elif wx < x:
                            left = min(left, max(0.0, x - wx - half - margin))
                return (left, right, seg, gy)

            def release_direction(direction):
                if direction:
                    try:
                        sender("right" if direction > 0 else "left", False)
                    except Exception:                            # noqa: BLE001
                        pass

            def walk_trial(direction, available):
                f_start = wait_still()
                _, gy = ground_info(*f_start)
                if gy is None or abs(gy - f_start[1]) > 20.0:
                    raise RuntimeError("起步时脚下没有匹配地面")
                key = "right" if direction > 0 else "left"
                # 以约 130px/s 的保守速度预留制动距离，避免测试本身冲出平台。
                hold_sec = min(0.75, max(0.35, (available - 55.0) / 150.0))
                t_start = time.monotonic()
                sender(key, True)
                samples = [(t_start, f_start[0])]
                try:
                    while time.monotonic() - t_start < hold_sec:
                        point = snap_point()
                        if point is not None:
                            samples.append((point[0], point[1]))
                    release_at = time.monotonic()
                    sender(key, False)
                    stable_n = 0
                    while time.monotonic() - release_at < 0.70:
                        point = snap_point()
                        if point is not None:
                            samples.append((point[0], point[1]))
                            if len(samples) >= 4:
                                recent = samples[-4:]
                                if (recent[-1][0] - recent[0][0] >= 0.12
                                        and max(p[1] for p in recent)
                                        - min(p[1] for p in recent) <= 2.5):
                                    stable_n += 1
                                    if stable_n >= 2:
                                        break
                                else:
                                    stable_n = 0
                finally:
                    sender(key, False)
                f_end = snap_point()
                if f_end is None:
                    raise RuntimeError("走路结束后定位丢失")
                _, gy_end = ground_info(f_end[1], f_end[2])
                if gy_end is None or abs(gy_end - f_start[1]) > 20.0:
                    raise RuntimeError("走路测试离开了起始平台")
                fit = analyze_walk_samples(
                    samples, release_at,
                    coast_end=release_at + 0.55)
                fit.update({"dir": direction, "hold_sec": round(hold_sec, 2),
                            "command_sec": round(release_at - t_start, 3),
                            "from": [round(f_start[0], 1), round(f_start[1], 1)],
                            "to": [round(f_end[1], 1), round(f_end[2], 1)],
                            "samples": len(samples),
                            "trajectory": [[round(t - t_start, 3),
                                            round(x, 1)]
                                           for t, x in samples]})
                return fit, f_start

            def jump_trial(kind, direction=0):
                f0 = wait_still()
                y0, x0 = f0[1], f0[0]
                if direction:
                    sender("right" if direction > 0 else "left", True)
                    time.sleep(0.04)
                t_jump = time.monotonic()
                samples = [(0.0, x0, y0)]
                sender("jump", True)
                time.sleep(0.06)
                sender("jump", False)
                landing = JumpLandingDetector(y0)
                try:
                    while time.monotonic() - t_jump < 2.8:
                        point = snap_point()
                        if point is not None:
                            rel_t = point[0] - t_jump
                            samples.append((rel_t,
                                            point[1], point[2]))
                            if landing.update(rel_t, point[2]):
                                break
                            if landing.seen_air and point[2] > y0 + 70.0:
                                raise RuntimeError("跳跃测试掉到了下层平台")
                        time.sleep(0.002)
                finally:
                    release_direction(direction)
                try:
                    fit = fit_jump_trajectory(samples, y0, min_height=6.0)
                except TrajectoryFitError as e:
                    self._calib_failed_trials.append({
                        "kind": kind, "error": str(e),
                        "ground_y": round(y0, 1),
                        "samples": [[round(t, 3), round(x, 1), round(y, 1)]
                                    for t, x, y in samples],
                    })
                    raise
                fit.update({"kind": kind, "dir": int(direction),
                            "ground_y": round(y0, 1),
                            "from": [round(x0, 1), round(y0, 1)],
                            "samples": len(samples),
                            "trajectory": [[round(t, 3), round(x, 1),
                                            round(y, 1)]
                                           for t, x, y in samples]})
                return fit

            def log_fit(label, fit):
                if fit.get("kind") == "diagonal":
                    self._calib_set(
                        label,
                        f"峰 {fit['peak_height']:.1f}px 滞空 {fit['airtime']:.3f}s "
                        f"横移 {fit['horizontal_dx']:.1f}px "
                        f"速度 {fit['horizontal_speed']:.1f}px/s")
                else:
                    self._calib_set(
                        label,
                        f"峰 {fit['peak_height']:.1f}px 滞空 {fit['airtime']:.3f}s "
                        f"重力 {fit['gravity']:.0f}px/s²")

            self._calib_set("站稳检测", "等角色静止…")
            self._calib_failed_trials = []
            f0 = wait_still()
            results = {}
            anchor_residuals = []

            # 0) anchor_dy：多次在真实落脚点比较脚底与地面线，取残差中位数。
            try:
                hit = self.nav.md.ground_at(f0[0], f0[1], tol=60.0)
                if hit is not None:
                    anchor_residuals.append(float(hit[1]) - f0[1])
                else:
                    self._calib_set("anchor_dy",
                                    "脚下 60px 内没找到地面线，跳过")
            except Exception as e:                           # noqa: BLE001
                self._calib_set("anchor_dy", f"测量失败跳过：{e}")

            # 1) 走路速度 + 松键滑行：做两次，方向优先选当前空间更大的那侧。
            walk_trials = []
            self._calib_set("走路测速", "按住方向键，测稳态速度和松键惯性…")
            for attempt in range(3):
                if len(walk_trials) >= 2:
                    break
                f_now = wait_still()
                rooms = safe_rooms(f_now[0], f_now[1])
                if rooms is None or max(rooms[0], rooms[1]) < 70.0:
                    self._calib_set("走路测速", "附近平台空间不足，跳过")
                    break
                direction = -1 if rooms[0] >= rooms[1] else 1
                try:
                    fit, f_anchor = walk_trial(direction, max(rooms[0], rooms[1]))
                    walk_trials.append(fit)
                    hit = self.nav.md.ground_at(f_anchor[0], f_anchor[1], tol=60.0)
                    if hit is not None:
                        anchor_residuals.append(float(hit[1]) - f_anchor[1])
                    self._calib_set(
                        "走路测速",
                        f"{len(walk_trials)}/2：{fit['speed']:.1f}px/s，"
                        f"松键滑行 {fit['coast']:.1f}px（{fit['brake']:.3f}s）")
                except (TrajectoryFitError, RuntimeError) as e:  # noqa: PERF203
                    self._calib_set("走路测速",
                                    f"第 {attempt + 1} 次无效，重试：{e}")
            walk_metrics = None
            if walk_trials:
                speeds = [x["speed"] for x in walk_trials]
                coasts = [x["coast"] for x in walk_trials]
                v_walk = round(float(np.median(speeds)), 1)
                coast_px = round(float(np.median(coasts)), 1)
                brake_raw = coast_px / max(v_walk, 1.0)
                brake = round(min(0.50, max(0.0, brake_raw)), 3)
                results["speed"] = v_walk
                results["walk_speed"] = v_walk
                results["walk_coast"] = coast_px
                results["speed_brake"] = brake
                walk_metrics = {
                    "speed": v_walk, "coast": coast_px,
                    "brake_raw": round(brake_raw, 3), "brake": brake,
                    "spread_speed": round(max(speeds) - min(speeds), 1),
                    "spread_coast": round(max(coasts) - min(coasts), 1),
                    "trials": walk_trials,
                }

            # 2) 原地跳三次：完整记录上升/下降，拟合峰值、滞空时间和重力。
            vertical_trials = []
            for n in range(1, 6):
                self._calib_set(f"原地跳 {n}/5", "起跳并采完整弧线…")
                try:
                    fit = jump_trial("vertical")
                    vertical_trials.append(fit)
                    log_fit(f"原地跳 {n}/5", fit)
                except (TrajectoryFitError, RuntimeError) as e:  # noqa: PERF203
                    self._calib_set(f"原地跳 {n}/5", f"样本无效：{e}")
            vertical_metrics = None
            if vertical_trials:
                vertical_metrics = summarize_jump_trials(vertical_trials)
                results["jump_up"] = round(min(200.0, max(20.0,
                                                         vertical_metrics["peak_height"])), 1)
                results["jump_airtime"] = vertical_metrics["airtime"]
                results["jump_gravity"] = vertical_metrics["gravity"]
                results["jump_takeoff_vy"] = vertical_metrics["takeoff_vy_up"]

            # 3) 按住方向跳三次：每次重新挑空间更大的方向，避免连续同向飞出平台。
            diagonal_trials = []
            for n in range(1, 5):
                f_now = wait_still()
                rooms = safe_rooms(f_now[0], f_now[1])
                if rooms is None or max(rooms[0], rooms[1]) < 150.0:
                    self._calib_set(f"方向跳 {n}/4",
                                    "左右空间不足 150px，跳过以保安全")
                    break
                direction = -1 if rooms[0] >= rooms[1] else 1
                self._calib_set(f"方向跳 {n}/4",
                                f"朝{'右' if direction > 0 else '左'}起跳并采弧线…")
                try:
                    fit = jump_trial("diagonal", direction)
                    diagonal_trials.append(fit)
                    log_fit(f"方向跳 {n}/4", fit)
                except (TrajectoryFitError, RuntimeError) as e:  # noqa: PERF203
                    self._calib_set(f"方向跳 {n}/4", f"样本无效：{e}")
            diagonal_metrics = None
            if diagonal_trials:
                diagonal_metrics = summarize_jump_trials(diagonal_trials)
                results["jump_up_dx"] = round(
                    min(200.0, max(10.0, diagonal_metrics["peak_height"])), 1)
                results["jump_dx"] = round(
                    min(250.0, max(30.0, diagonal_metrics["horizontal_dx"])), 1)
                results["jump_air_speed"] = diagonal_metrics["horizontal_speed"]
                results["jump_airtime"] = diagonal_metrics["airtime"]
                # 方向跳用于测水平速度和跳跃距离。重力与起跳初速优先
                # 保留原地跳的拟合值，避免侧向位移/定位噪声污染同一份
                # 物理参数；原地方向跳完全失败时才用方向跳兜底。
                if "jump_gravity" not in results:
                    results["jump_gravity"] = diagonal_metrics["gravity"]
                    results["jump_takeoff_vy"] = diagonal_metrics["takeoff_vy_up"]

            # 原地跳和方向跳受同一套重力和起跳初速控制。分别取中位数再混用
            # 会把两个统计口径拼在一起（例如重力取原地跳、滞空取方向跳）。
            # 合并全部轨迹联合拟合，再按方向跳的水平速度计算最大跳距。
            combined_metrics = None
            if vertical_trials and diagonal_trials:
                combined_metrics = summarize_jump_trials(
                    vertical_trials + diagonal_trials)
                results["jump_gravity"] = combined_metrics["gravity"]
                results["jump_takeoff_vy"] = combined_metrics["takeoff_vy_up"]
                results["jump_airtime"] = combined_metrics["airtime"]
                results["jump_dx"] = round(min(
                    250.0, max(30.0, diagonal_metrics["horizontal_speed"]
                                      * combined_metrics["airtime"])), 1)
            if diagonal_trials:
                # 新标定的空中横速会改变提前松方向的物理基准；旧 trim 是
                # 上一组速度下累加出来的补偿，继续沿用会把落点往反方向推。
                results["jump_lead_trim"] = 0.0

            if len(anchor_residuals) >= 2:
                resid = float(np.median(anchor_residuals))
                if abs(resid) > 2.0 and max(anchor_residuals) - min(anchor_residuals) <= 12.0:
                    results["anchor_dy"] = round(min(
                        300.0, max(0.0, self.cfg["anchor_dy"] + resid)), 1)
                self._calib_set(
                    "anchor_dy",
                    f"{len(anchor_residuals)} 个落脚点中位残差 {resid:+.1f}px"
                    + (f" → {results['anchor_dy']}" if "anchor_dy" in results else "，保留原值"))

            with self.lock:
                self._check_calib_stop()
                next_cfg = dict(self.cfg)
                for key in ("speed_brake", "anchor_dy", "jump_up",
                            "jump_up_dx", "jump_dx", "jump_air_speed",
                            "jump_airtime", "jump_gravity",
                            "jump_takeoff_vy", "walk_speed",
                            "jump_lead_trim"):
                    if key in results:
                        next_cfg[key] = results[key]
                try:
                    if next_cfg != self.cfg:
                        _save_cfg(self._cfg_file, next_cfg)
                        self.cfg = next_cfg
                except OSError as e:                         # noqa: BLE001
                    self._log(f"标定结果保存失败：{e}")
                    results = {k: v for k, v in results.items()
                               if k in ("speed", "walk_coast")}
                # jump_up / jump_dx 变了要重建导航图（与 /config 同一套参数）
                if self.nav is not None:
                    self.graph = NavGraph(self.nav.md,
                                          jump_up=self.cfg["jump_up"],
                                          jump_up_dx=self.cfg["jump_up_dx"],
                                          jump_dx=self.cfg["jump_dx"],
                                          jump_air_speed=self.cfg["jump_air_speed"],
                                          jump_airtime=self.cfg["jump_airtime"],
                                          double_jump=self.cfg["double_jump"],
                                          double_jump_dx=self.cfg["double_jump_dx"],
                                          jump_min_up=self.cfg["jump_min_up"],
                                          land_inset=self.cfg["land_inset"],
                                          step_len=self.cfg["step_len"],
                                          climb_cost=self.cfg["climb_cost"],
                                          rope_anchor=self.cfg["rope_anchor"],
                                          rope_jump_dx=self.cfg["rope_jump_dx"],
                                          drop_dx=(self.cfg["drop_dx"] or None),
                                          drop_through=self.cfg["drop_through"],
                                          jump_safety=self.cfg["jump_safety"],
                                          takeoff_inset=self.cfg["takeoff_inset"],
                                          jump_shape=self.cfg["jump_shape"])
                    self.replan()
            self.calib["results"] = results
            self.calib["walk"] = walk_metrics or {}
            self.calib["metrics"] = {
                "walk": walk_metrics,
                "vertical": vertical_metrics,
                "diagonal": diagonal_metrics,
                "combined": combined_metrics,
            }
            self.calib["trials"] = vertical_trials + diagonal_trials
            self.calib["failed_trials"] = list(self._calib_failed_trials)
            self.calib["stage"] = "完成"
            shown = ("anchor_dy", "speed", "speed_brake", "jump_up",
                     "jump_up_dx", "jump_dx", "jump_airtime",
                     "jump_gravity", "jump_air_speed")
            self.calib["progress"] = "、".join(
                f"{k}={results[k]}" for k in shown
                if k in results) or "无有效结果"
            self._log(f"一键标定完成：{self.calib['progress']}（已写入参数）")
            if vertical_metrics:
                self._log(
                    f"[标定统计] 原地跳 {vertical_metrics['trials']} 次，"
                    f"峰值 {vertical_metrics['peak_height']}±{vertical_metrics['peak_spread'] / 2:.1f}px，"
                    f"滞空 {vertical_metrics['airtime']:.3f}s，"
                    f"拟合重力 {vertical_metrics['gravity']:.0f}px/s²")
            if diagonal_metrics:
                self._log(
                    f"[标定统计] 方向跳 {diagonal_metrics['trials']} 次，"
                    f"空中横速 {diagonal_metrics['horizontal_speed']:.1f}px/s，"
                    f"横移 {diagonal_metrics['horizontal_dx']:.1f}px，"
                    f"峰值 {diagonal_metrics['peak_height']:.1f}px")
        except Exception as e:                               # noqa: BLE001
            with self.lock:
                if self.calib_stop_evt.is_set():
                    self.calib["stage"] = "已取消"
                    self.calib["progress"] = "切换角色时已自动停止"
                else:
                    self.calib["stage"] = "失败"
                    self.calib["progress"] = f"{type(e).__name__}: {e}"
                    self._log(f"[标定] 失败：{type(e).__name__}: {e}")
        finally:
            try:
                sender("right", False)
                sender("jump", False)
            except Exception:                                # noqa: BLE001
                pass
            release()
            with self.lock:
                self.calib["running"] = False
                self.stop_evt.clear()
            self.ensure()  # 恢复后台取帧循环

    def force_stop_for_profile_switch(self):
        """切换角色前的同步停机：寻路、自动跑、标定全部停掉。"""
        with self.lock:
            self._halt("切换角色：自动停止寻路")
            self.auto_run = False
            self._auto_next = False
            self.settle_deadline = 0.0
            self.settle_until = 0.0
            self.calib_stop_evt.set()
            if self.calib["running"]:
                self.calib["running"] = False
                self.calib["stage"] = "已取消"
                self.calib["progress"] = "切换角色时已自动停止"
            calib_thread = self.calib_thread
        if calib_thread and calib_thread.is_alive():
            calib_thread.join(timeout=2.0)
            if calib_thread.is_alive():
                from infra.profile_service import ProfileSwitchBusy

                raise ProfileSwitchBusy("寻路标定尚未完全停止，请稍后再切换")

    def reload_profile(self, cfg_file):
        with self.lock:
            self._cfg_file = cfg_file
            self.cfg = _merge_saved(dict(self._default_cfg), _load_saved(cfg_file))
            self.map_id = self.cfg.get("map_id") or MAP_ID
            self.nav = None
            self.graph = None
            self.ov = None
            self.stab = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.route = None
            self.route_preview = False
            self.route_reachable = None
            self.route_blocked = None
            self._force_replan = False
            self.goal = None
            self.sender = None
            self.release = None
            self.pilot = None
            self.auto_run = False
            self.trail.clear()
            self.frame_jpg = b""
            self.err = ""
            self._last_st = None
            self._last_pw = None
            self._last_feet = None
            self._mini_view_stable = None
            self._last_localization_at = 0.0
            self._last_frame_at = 0.0
            self._cam_lost_since = 0.0
            self._anchor_hist.clear()
            self._last_move_dir = 0
            self._last_move_x = None
            self._dir_flip_count = 0
            self._last_edge_note_log = 0.0
            self._last_edge_t = 0.0
            self._settle_step = None
            self._dark_frames = 0
            self._last_grab_ts = 0.0
            self.info = {}

    def shutdown(self):
        self.force_stop_for_profile_switch()
        with self.lock:
            self.stop_evt.set()
            thread = self.thread
            senders = list(self._owned_senders)
        if thread is not None:
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("navigation thread did not stop")
        failures = []
        for sender in senders:
            try:
                sender.close()
            except Exception as exc:
                failures.append(str(exc))
            else:
                self._owned_senders.remove(sender)
        if failures:
            raise RuntimeError("navigation input cleanup failed: " + "; ".join(failures))

    # ---- 帧间稳定（防抖） ------------------------------------------------
    def _stabilize(self, st):
        """把这一帧的原始定位喂给稳定器，并把平滑后的 M 装进 Overlay 代理。

        返回 (稳定人物世界坐标 or None, 本帧是否被判坏帧, 是否发生真传送)。
        之后 feet / trail / ME / 地形 / 路径全都基于同一套稳定坐标，
        单帧识别再飘也不会抖画面、不会把坏点连进轨迹。
        """
        if self.stab is None:
            pw = st.get("player_world")
            return (tuple(pw) if pw else None), False, False
        pw, M = self.stab.update(st, bool(self.cfg.get("stab_on", True)))
        self.ov.loc.set_M(M)
        return pw, self.stab.last_rejected, self.stab.teleport

    # ---- 规划 -----------------------------------------------------------
    def _localization_safe(self):
        if (
            bool(self.info.get("loc_ok"))
            and not self.info.get("stab_bad")
            and self._last_localization_at > 0
            and time.monotonic() - self._last_localization_at <= 0.5
        ):
            return True
        # 名字牌消失不等于人物位置未知。人物贴在地图边界、已经走出画面时，
        # 小地图黄点仍能给出世界坐标；只要本帧新鲜且稳定器接受了黄点，就允许
        # 规划回程，不能因为全景配准/名牌缺失一帧就把角色永久停在边缘。
        s = getattr(self, "_last_st", None) or {}
        mini = s.get("mini") or {}
        source = self.info.get("source") or s.get("player_source")
        fresh = (0.0 < float(getattr(self, "_last_frame_at", 0.0) or 0.0)
                 and time.monotonic() - self._last_frame_at <= 0.5)
        return bool(
            fresh
            and source == "minimap"
            and self.info.get("feet") is not None
            and mini.get("ok")
            and not self.info.get("stab_bad")
            and not self.info.get("dark")
        )

    def _localization_safe_for_run(self):
        """运行期定位闸门：允许跳跃瞬间全景配准短暂丢失。

        跳跃时画面运动/遮挡会让局部全景匹配偶尔失败 1~2 帧，这时小地图
        和稳定器仍握着上一次可信坐标。旧逻辑一帧 cam_ok=False 就立刻
        auto_run=False + _halt，下一轮从半空旧坐标重规划，表现为走到台阶
        前突然折返、来回走动。这里只给 0.35s 宽限，超时仍严格停机。
        """
        if self._localization_safe():
            self._cam_lost_since = 0.0
            return True
        now = time.monotonic()
        # 跳、下落或绳顶自动翻上平台时，角色中心/名字牌锚点会在 0.3~0.8s
        # 内跨几十像素换姿势，稳定器会把真实位移当传送拒绝。动作完成后的
        # settling 不再发新键，给定位 2.5s 恢复窗口；否则会出现刚落稳就报
        # 「步间校对期间闸门不满足」。
        action_t = max(float(getattr(self, "_climb_done_t", 0.0) or 0.0),
                       float(getattr(self, "_action_done_t", 0.0) or 0.0))
        active_action = NavDebugger._pilot_action(self)
        in_physical_action = active_action in ("jump", "drop", "climb")
        frame_at = float(getattr(self, "_last_frame_at", 0.0) or 0.0)
        if in_physical_action or now - action_t <= 2.5:
            s = getattr(self, "_last_st", None) or {}
            mini = s.get("mini") or {}
            fresh = 0.0 < frame_at and now - frame_at <= 0.5
            if fresh and bool(mini.get("ok")) and not self.info.get("dark"):
                return True
        s = getattr(self, "_last_st", None) or {}
        cam = s.get("cam") or {}
        mini = s.get("mini") or {}
        fresh = 0.0 < frame_at and now - frame_at <= 0.5
        stab_bad = bool(self.info.get("stab_bad"))
        cam_lost = cam.get("ok") is False
        cam_lost_since = float(getattr(self, "_cam_lost_since", 0.0) or 0.0)
        usable = (
            fresh
            and (cam_lost or stab_bad)
            and bool(mini.get("ok"))
            and self.info.get("feet") is not None
            and self.stab is not None
            and self.stab.pw is not None
            and not self.stab.teleport
        )
        if usable:
            if cam_lost_since <= 0.0:
                cam_lost_since = now
                self._cam_lost_since = now
                self._log_loc_state(
                    "稳定器短暂拒绝，沿用稳定坐标继续" if stab_bad
                    else "全景短暂丢失，沿用稳定坐标继续", s)
            limit = 2.0 if (stab_bad and not cam_lost) else 0.35
            if now - cam_lost_since <= limit:
                return True
        self._cam_lost_since = 0.0
        return False

    def _log_loc_state(self, why, st=None, throttle=0.5):
        """定位失效时打印一次完整诊断，避免只看到「定位不可靠」一句话。"""
        now = time.monotonic()
        if now - float(getattr(self, "_last_loc_log", 0.0)) < throttle:
            return
        self._last_loc_log = now
        s = st or getattr(self, "_last_st", None) or {}
        cam = s.get("cam") or {}
        mini = s.get("mini") or {}
        localized_at = float(getattr(self, "_last_localization_at", 0.0) or 0.0)
        age = now - localized_at if localized_at > 0 else -1.0
        step_i = int(getattr(self, "step_i", 0) or 0)
        steps = getattr(self, "steps", []) or []
        self._log(
            f"[loc] {why} cam_ok={cam.get('ok')} "
            f"cam_conf={cam.get('conf')} cam_mode={cam.get('mode')} "
            f"mini_ok={mini.get('ok')} mini_conf={mini.get('conf')} "
            f"loc_ok={self.info.get('loc_ok')} "
            f"stab_bad={self.info.get('stab_bad')} "
            f"stab_tele={self.info.get('stab_tele')} "
            f"stab_hold={self.info.get('stab_hold')} "
            f"ground_fallback={self.info.get('ground_fallback')} "
            f"source={self.info.get('source')} "
            f"consistent={self.info.get('consistent')} "
            f"mini_world={mini.get('world')} "
            f"fg={self.info.get('fg')} "
            f"age={age:.2f}s step={step_i + 1}/{len(steps)} "
            f"feet={self.info.get('feet')} pw={self.info.get('player_world')}")

    def _auto_correct_anchor(self, st, pw, feet):
        """人物静止时，按实际地面校准当前定位来源的脚底偏移。

        不同地图、角色和分辨率的黄点/名字牌到脚底距离并不相同。站立帧的
        foothold 残差就是对应定位来源的真值：小地图写 mini_anchor_dy，
        名字牌写 anchor_dy。两者分开保存，避免切换来源后把另一份偏移改坏。
        """
        if (pw is None or feet is None or self.nav is None
                or self.graph is None or self.calib["running"]):
            return None
        # 自动导航过程中（尤其下落/爬绳/重规划间隙）不做锚点校正：
        # 半空帧会把脚底吸到错误地面，反而把 anchor_dy 改坏。
        if self.auto_run or self.mode in ("running", "settling"):
            return None
        mini = st.get("mini") or {}
        if not st.get("ok") or not mini.get("ok"):
            return None
        if float(mini.get("conf") or 0.0) < 0.80:
            return None
        source = st.get("player_source")
        name = st.get("nameplate") or {}
        if source == "minimap" and not name.get("ok"):
            key, fallback, label = "mini_anchor_dy", "anchor_dy", "黄点"
        elif source in ("nameplate", "plate"):
            key, fallback, label = "anchor_dy", None, "名字牌"
        else:
            return None
        mode = st.get("mode") or (st.get("cam") or {}).get("mode")
        if mode != "panorama" and float(st.get("loc_conf") or 0.0) < 0.8:
            return None
        now = time.monotonic()
        hist = self._anchor_hist
        hist_source = getattr(self, "_anchor_hist_source", None)
        if hist_source is not None and hist_source != key:
            hist.clear()
        self._anchor_hist_source = key
        hist.append((now, float(pw[0]), float(pw[1])))
        while hist and now - hist[0][0] > 0.6:
            hist.pop(0)
        if len(hist) < 6 or now - hist[0][0] < 0.18:
            return None
        xs = [q[1] for q in hist]
        ys = [q[2] for q in hist]
        if max(xs) - min(xs) > 3.0 or max(ys) - min(ys) > 3.0:
            return None
        try:
            hit = self.nav.md.ground_at(feet[0], feet[1], tol=70.0)
        except Exception:                                   # noqa: BLE001
            return None
        if hit is None:
            return None
        resid = float(hit[1]) - float(feet[1])
        # 残差过大通常是小地图相机/黄点定位漂移，不能硬吸地面
        if abs(resid) < 12.0 or abs(resid) > 50.0:
            return None
        old_anchor = float(self.cfg.get(
            key, self.cfg.get(fallback, 0.0) if fallback else 0.0))
        new_anchor = round(min(140.0, max(20.0,
                                          old_anchor + resid)), 1)
        if (abs(new_anchor - old_anchor) < 6.0
                or abs(float(hit[1]) - (float(pw[1]) + new_anchor)) > 5.0):
            return None
        self.cfg[key] = new_anchor
        if (key == "mini_anchor_dy"
                and getattr(self.nav, "anchor_dy", None) is not None):
            self.nav.anchor_dy = new_anchor
        hist.clear()
        self._log(f"自动校准 {key}：地面残差 {resid:+.0f}px → "
                  f"{new_anchor}（{label}→脚底）")
        try:
            _save_cfg(self._cfg_file, self.cfg)
        except OSError as e:                                # noqa: BLE001
            self._log(f"{key} 自动校准保存失败：{e}")
        return (float(pw[0]), float(pw[1]) + new_anchor)

    def replan(self, pos=None, preview=False):
        with self.lock:
            return self._replan_locked(pos, preview=preview)

    def start_auto(self, refresh=True):
        """按当前目标重新规划并立即开始连续自动寻路。"""
        self.touch()
        if refresh:
            ok, msg = self.refresh_localization()
            if not ok:
                return False, msg
        with self.lock:
            feet_now = (self.info.get("feet")
                        if isinstance(self.info, dict) else None)
            if feet_now and self._at_goal(feet_now):
                self._finish_arrival(
                    "自动寻路：当前位置已在目标范围内，无需移动")
                return True, ""
            self.auto_run = True
            self._replan_hist.clear()
            self._same_replans = 0
            self._last_move_dir = 0
            self._last_move_x = None
            self._dir_flip_count = 0
            self._last_edge_note_log = 0.0
            self._last_edge_t = 0.0
            self._settle_step = None
            self._recover_reset()
        if not self.replan():
            with self.lock:
                self.auto_run = False
            return False, self.err
        ok, msg = self.step()
        if not ok:
            with self.lock:
                self.auto_run = False
        return ok, msg

    def _replan_locked(self, pos=None, preview=False):
        """replan 的锁内版本：_tick / 自动连跑里已经持有锁时调用。"""
        self.ensure()
        # 自动寻路正在执行跳/落后的纠错时，全景配准会短暂被稳定器拒绝；
        # `_localization_safe_for_run` 已核对画面新鲜且小地图可用。手动
        # 规划/预览仍走严格闸门。
        loc_safe = (self._localization_safe_for_run()
                    if getattr(self, "auto_run", False)
                    else self._localization_safe())
        if not loc_safe:
            self.err = "定位尚不可靠或画面已过期，暂不能规划"
            self._log_loc_state("重规划前定位不安全")
            return False
        p = pos or self.info.get("feet") or self.info.get("player_world")
        if p is None:
            self.err = "还没定位到人物，等画面出来再点重新规划"
            self._log(self.err)
            return False
        p_xy = (float(p[0]), float(p[1]))
        plan_goal = self.goal
        recovery = getattr(self.graph, "edge_recovery", None)
        edge = recovery(p_xy) if callable(recovery) else None
        if edge is not None:
            direction, safe_point = edge
            inward = (float(plan_goal[0]) - float(p_xy[0])) * direction
            edge = ((direction, safe_point) if inward > 120.0 else None)
        if edge is not None:
            _direction, plan_goal = edge
            self._log(
                f"已到地图边缘，先从 ({p_xy[0]:.0f},{p_xy[1]:.0f}) "
                f"走回安全节点 ({plan_goal[0]:.0f},{plan_goal[1]:.0f})")
        ids, acts, cost = self.graph.path(p_xy, plan_goal)
        if ids is None:
            self.err = self._diagnose((float(p[0]), float(p[1])))
            # 失败的新目标不能继续显示或执行上一个目标留下的旧路线。
            self.ids = []
            self.steps = []
            self.step_i = 0
            self.cost = None
            self.route = None
            self.route_preview = bool(preview)
            self.route_reachable = False
            self.route_blocked = None
            if preview and self.graph is not None:
                ids, acts, cost, blocked = self.graph.partial_path(
                    (float(p[0]), float(p[1])), plan_goal)
                if ids is not None:
                    self.ids = list(ids)
                    self.steps = (self.graph.steps(
                        ids, acts, start_xy=(float(p[0]), float(p[1])),
                        goal_xy=plan_goal, continuous=True)
                        if acts else [])
                    self.cost = round(float(cost), 1)
                    self.route = self._route_breakdown(ids, acts or [])
                    self.route_blocked = blocked
            self._auto_plan_done = True
            self._cruise_active = False
            self._cruise_n = 0
            self._force_replan = False
            self._log(self.err.split("\n")[0])
            if self.route_blocked:
                self._log(
                    f"路线预览：绿色可达 {len(self.steps)} 步；"
                    f"红色不可达区间 {self.route_blocked['from']} -> "
                    f"{self.route_blocked['to']}")
            return False
        self.ids = list(ids)
        self.steps = self.graph.steps(
            ids, acts, start_xy=(float(p[0]), float(p[1])),
            goal_xy=plan_goal, continuous=True)
        self.cost = round(float(cost), 1)
        self.route = self._route_breakdown(ids, acts)
        self.route_preview = bool(preview)
        self.route_reachable = True
        self.route_blocked = None
        self._force_replan = False
        self.step_i = 0
        self.err = ""
        self.trail.clear()
        self._auto_plan_done = True
        if self.auto_run and self.steps:
            # 卡死检测：新计划第 0 步是「人物已经站在它终点上」的零作用微步
            # （|dx| ≤ CHAIN_ANY_DEV 且 feet 已在 to 附近）。重规划反复生成它
            # 说明起点吸附在两个近邻节点间打转 —— 真机 2026-11-21 实测：微型
            # 桥接 walk(Δ2,1) 一帧就「完成」→ 校对 → 重规划又吸附回原节点
            # 生成同一微步 → 后面的 DROP 永远排不进来，REJ 空转。
            # 必须看合并后的首个执行段：连续同向网格点会交给 Pilot 一口气
            # 巡航，前几个网格只有 8~12px 并不代表整个首步没有推进。真机
            # 2026-12-18 实测把 53px 巡航段误当微步累计三次，人物正常走了
            # 很远仍被“微步活锁”停机。
            st1 = self._first_execution_step()
            noop = (st1["action"] == "walk"
                    and abs(st1["dx"]) <= CHAIN_ANY_DEV
                    and abs(float(p[0]) - st1["to"][0]) <= CHAIN_ANY_DEV + 6.0
                    and abs(float(p[1]) - st1["to"][1]) <= WALK_CHAIN_Y_DEV)
            self._same_replans = self._same_replans + 1 if noop else 0
            # 只记录自动寻路里的重规划（手动按钮不算）：振荡防护的数据源
            d0 = self.steps[0].get("dx", 0.0)
            self._replan_hist.append(
                (float(p[0]), float(p[1]),
                 1 if d0 > 0.5 else (-1 if d0 < -0.5 else 0)))
        elif not self.auto_run:
            self._same_replans = 0
        self._log(f"重新规划：{len(self.steps)} 步，代价 {self.cost}，"
                  f"起点 ({p[0]:.0f},{p[1]:.0f})")
        if self.steps:
            s0 = self.steps[0]
            dx0 = float(s0["to"][0]) - float(s0["from"][0])
            dy0 = float(s0["to"][1]) - float(s0["from"][1])
            if s0["action"] == "fast_route":
                self._log(
                    f"  ├ 首步 fast_route（连续执行：跑绳→抓绳→爬绳→站台→左跳） "
                    f"{s0['from']}->{s0['to']}")
            else:
                self._log(
                    f"  ├ 首步 {s0['action']} {s0['from']}->{s0['to']} "
                    f"dx={dx0:.1f} dy={dy0:.1f} "
                    f"shape={jump_shape(dx0, dy0) or 'None'} "
                    f"可跳={s0.get('feasible')} 落点安全={s0.get('land_safe')}")
            d0 = 1 if dx0 > 0.5 else (-1 if dx0 < -0.5 else 0)
            if (self.auto_run and d0 and self._last_move_dir
                    and d0 != self._last_move_dir
                    and time.monotonic() - self._last_edge_t < 1.0):
                self._log(f"[边缘折返] 重规划首步反向 "
                          f"{'右→左' if self._last_move_dir > 0 else '左→右'} "
                          f"{s0['from']}->{s0['to']} "
                          f"起点 ({p[0]:.0f},{p[1]:.0f})")
        return True

    def _oscillating(self):
        """最近 4 次自动重规划第 0 步方向严格交替且位置没净推进 → 来回振荡。

        触发即停机（auto_run=False + err 提示），防人物在两个目的点之间
        原地踏步一整天。正常推进即使偶有折返也不会命中：方向交替 4 次
        且 x/y 净位移都 < OSC_NET_DX 同时成立非常罕见。垂直上跳明明
        向上推进了 80px，不能因为 x 在附近摆动就误判停机。
        """
        h = list(self._replan_hist)
        if len(h) < 4:
            return False
        signs = [s for _, _, s in h[-4:]]
        if 0 in signs or any(signs[i] == signs[i + 1] for i in range(3)):
            return False
        return max(abs(h[-1][0] - h[-4][0]),
                   abs(h[-1][1] - h[-4][1])) < OSC_NET_DX

    def _stuck_recover_ok(self, feet):
        """自动纠错守门：有净推进就允许继续试，原地反复失败才停机。

        「掉下来之后就不动了」的根治：卡住、跳抓绳失败掉回原地都不再是
        死局 —— 只要人物相对上次纠错起点挪动超过 STUCK_PROGRESS_DX，
        就算有进展、计数清零；连续 STUCK_RECOVER_MAX 次困在原地才真正
        停机并给出排查提示（False 时会置 err 并关掉 auto_run）。
        """
        p = (float(feet[0]), float(feet[1]))
        if self._stuck_anchor is None:
            self._stuck_anchor = p
            self._stuck_streak = 1
            return True
        moved = max(abs(p[0] - self._stuck_anchor[0]),
                    abs(p[1] - self._stuck_anchor[1]))
        if moved > STUCK_PROGRESS_DX:
            self._stuck_anchor = p
            self._stuck_streak = 1
            return True
        self._stuck_streak += 1
        if self._stuck_streak > STUCK_RECOVER_MAX:
            self._recover_reset()
            self.auto_run = False
            self.err = (f"自动纠错连续 {STUCK_RECOVER_MAX} 次失败且没有净推进，"
                        f"已停机。看「执行轨迹」定位原因：爬绳卡住（keys 只有 "
                        f"up）多半是绳底悬空够不到，先重启服务更新修复；"
                        f"跳不上去就调大 rope_jump_dx / jump_up_dx，"
                        f"被墙挡住就点图换个目标")
            self._log(self.err)
            return False
        return True

    @staticmethod
    def _left_planned_route(action, feet, step):
        """跳/爬/落结束后，人物是否已落到原路线之外。

        仅看“动作完成”不够：跳台阶失手掉到下层后，Pilot 仍可能因为
        落地稳定而把本步判完成。实际 y 比计划落点低一层，或横向偏离
        超过 STEP_DEVIATION_MAX，都应丢弃剩余旧步骤并从实际位置重算。
        """
        if action not in ("jump", "climb", "drop") or not step:
            return False
        exp = step.get("to") or ()
        if len(exp) < 2:
            return False
        dx = abs(float(feet[0]) - float(exp[0]))
        dy = abs(float(feet[1]) - float(exp[1]))
        fell = float(feet[1]) - float(exp[1])
        return (max(dx, dy) > STEP_DEVIATION_MAX
                or fell >= FALL_OFF_ROUTE_DY)

    @staticmethod
    def _auto_roll_continue(prev, nxt, feet, force_replan=False):
        """不需要精确坐标的动作衔接：落地续平路、直接下跳、直接上绳。

        向上跳前的起跳点、绳梯起跳点和最终目标仍由 Pilot 精确到像素；
        这里只免掉决策点外层的 0.45s 停顿。
        """
        if force_replan or not prev or not nxt or not feet:
            return False
        # 跳板/绳梯前的最后一段 walk 是精确决策点。即使两步同为向右走，
        # 也不能省掉松键站稳：角色松键后还会惯性滑行一段，带着这段速度
        # 进入起跳点会把规划站位整体推过几十像素。
        if (nxt.get("action") == "walk"
                and (nxt.get("to_jump") or nxt.get("takeoff_edge"))):
            return False
        pa, na = prev.get("action"), nxt.get("action")
        fx, fy = float(feet[0]), float(feet[1])
        nf = nxt.get("from") or ()
        if len(nf) < 2 or abs(fy - float(nf[1])) > WALK_CHAIN_Y_DEV:
            return False

        # 跳跃落地时可能仍带着水平惯性。落地后先松键站稳，再从实际
        # 坐标续走；直接接入同向巡航会把残余速度带进下一段，冲过目标。
        if na == "walk" and pa in ("drop", "climb"):
            direction = int(nxt.get("dir") or 0)
            nt = nxt.get("to") or ()
            if not direction and len(nt) >= 1:
                delta = float(nt[0]) - float(nf[0])
                direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
            prev_delta = (float(prev["to"][0]) - float(prev["from"][0])
                          if len(prev.get("to") or ()) >= 1
                          and len(prev.get("from") or ()) >= 1 else 0.0)
            prev_direction = (int(prev.get("dir") or 0)
                              or (1 if prev_delta > 0.5 else
                                  -1 if prev_delta < -0.5 else 0))
            # 跳/落结束时方向反转时，角色仍带着上一段横向惯性；同一帧
            # 从左键切到右键会让 40ms 精调脉冲被惯性放大，直接冲出平台。
            # 先松键站稳，再从实际落点开始下一段。
            if direction and prev_direction and direction != prev_direction:
                return False
            # 动作落到与原路线不同的位置时，必须先重规划。只看“目标在
            # 人物前方”会从落后 30px 的位置直接续跑，控制器虽朝正确方向
            # 走，却会按旧的短 walk 步长和刹车点冲过平台边缘。
            if (direction and len(nt) >= 1
                    and abs(fx - float(nf[0])) <= WALK_CHAIN_DEV):
                return ((float(nt[0]) - fx) * direction
                        > GOAL_ARRIVE_X)
            return False
        if na == "drop" and pa == "walk":
            # 下穿点常贴着窄平台边缘。前一段若还差几十像素就抢跑，
            # 角色会在还没进入目标平台横向范围时开始下落，并且带速度
            # 穿过目标层。必须先走到规划下穿点附近；同向普通边缘下落
            # 仍可在贴近起点时直接续跑。
            return abs(fx - float(nf[0])) <= WALK_CHAIN_DEV
        if na == "drop" and pa == "drop":
            return True
        if na == "climb" and pa == "walk":
            return True
        if na == "walk" and pa == "walk":
            direction = int(nxt.get("dir") or 0)
            nt = nxt.get("to") or ()
            if not direction:
                direction = int(prev.get("dir") or 0)
            if (direction and int(prev.get("dir") or direction) == direction
                    and len(nt) >= 1):
                # 高速误判、画面延迟或定位跳动都会让上一段提前结束。
                # 此时如果人还没到下一段起点就硬续跑，Pilot 会拿旧锚点
                # 当起点，轻则多停一次，重则从几十像素外提前进入点按微调。
                # 离开下一段起点较远时先进入步间校对/重规划。
                near_next = abs(fx - float(nf[0])) <= WALK_CHAIN_DEV
                return (near_next
                        and (float(nt[0]) - fx) * direction > GOAL_ARRIVE_X)
        return False

    def _recover_reset(self):
        """回到正轨（落点符合预期 / 新一次自动寻路）：清空纠错计数。"""
        self._stuck_streak = 0
        self._stuck_anchor = None
        self._force_replan = False

    def _plan_reusable(self, feet, nxt):
        """feet 贴近当前待执行步的起点 → 沿用旧计划不重规划。

        **任意动作**都适用（旧版只认 walk→walk，真机 2026-11-21 踩坑：
        微型桥接 walk(Δ2,1) + DROP 的组合，微步一帧「完成」→ 校对 →
        重规划吸附回同一节点又生成同一微步 → DROP 永远排不进来，活锁）。
        x 容差：walk 宽（WALK_REUSE_X，=越过判定上限）；跳/爬/落紧
        （REUSE_X_OTHER，动作起点要贴得近些）。y 统一 WALK_CHAIN_Y_DEV
        ——feet 与图节点的纵向差是定位系统偏差，不算走偏。
        """
        if nxt is None:
            return False
        # 跳跃决策点：只要从当前实际站位仍满足执行闸门，就直接沿用原计划
        # 的起跳点，不再整条 A* 重规划。A* 的起点吸附会在相邻节点间摆动，
        # 把「本来能跳上去」的步改成先回头再跳，是台阶前折返的主要来源。
        if nxt["action"] == "jump":
            return (abs(feet[0] - float(nxt["from"][0])) <= REUSE_X_OTHER
                    and self._jump_reach(feet, nxt) is None)
        if nxt["action"] == "climb":
            # 绳梯的起点节点只负责给爬绳提供入口。人物已经在同一层、
            # 离绳心不超过斜跳窗口时，直接交给 climb 低速对齐，
            # 不要在绳心左右反复重规划。
            rx = float(nxt.get("rope_x") or nxt["from"][0])
            win = max(REUSE_X_OTHER,
                      float(self.cfg.get("rope_jump_dx", 0.0) or 0.0))
            return (abs(feet[0] - rx) <= win
                    and abs(feet[1] - nxt["from"][1]) <= WALK_CHAIN_Y_DEV)
        if nxt["action"] == "walk" and (nxt.get("to_jump")
                                         or nxt.get("takeoff_edge")):
            # 精确对齐步不能沿用旧锚点让 Pilot“以为已经到位”；偏差超过
            # 小容差就从停稳后的真实位置重新规划，不再追一个已经越过的点。
            xlim = REUSE_X_OTHER
        else:
            xlim = (WALK_REUSE_X if nxt["action"] == "walk"
                    else REUSE_X_OTHER)
        # 跳/落/爬结束后接平路，只有真正落在下一段起点附近才能沿用
        # 旧计划。普通 walk→walk 链可宽一些，动作后的落点偏差过大会让
        # Pilot 用旧步长和刹车锚点冲出平台。
        steps = getattr(self, "steps", None) or []
        index = int(getattr(self, "step_i", 0) or 0)
        previous = steps[index - 1] if 0 < index <= len(steps) else None
        if (nxt["action"] == "walk" and previous
                and previous.get("action") in ("jump", "drop", "climb")):
            xlim = WALK_CHAIN_DEV
        if nxt["action"] == "drop":
            # 下穿/走边起点离窄平台端点很近，13px 的偏差就可能让角色
            # 带着横速从目标层外侧穿过。落点稍有偏差就从实际位置重算。
            xlim = min(xlim, 10.0)
        return (abs(feet[0] - nxt["from"][0]) <= xlim
                and abs(feet[1] - nxt["from"][1]) <= WALK_CHAIN_Y_DEV)

    def _learn_walk_brake(self, feet):
        """根据 walk 步停下后的实际过冲，在线修正速度预测刹车量。

        松键后角色还会按实际延迟滑行一小段。speed_brake 太小会导致每步
        都冲过目标，在绳梯/拐点附近形成「向左过冲→向右过冲」的来回走。
        用实际落点偏差 / 实测速度修正 brake，下一次生成 Pilot 时生效。
        """
        prev = getattr(self, "_settle_step", None)
        if not prev or prev.get("action") != "walk":
            return
        dx = float(prev.get("dx") or 0.0)
        # 只有足够长的巡航步才适合在线反推：十几像素的微调步本身带
        # 起步/定位延迟，拿它改 brake 会把刚标定好的值越改越错。
        if abs(dx) < 60.0:
            return
        speed = float(getattr(self.pilot, "speed", 0.0) or 0.0)
        if speed < 50.0:
            return
        direction = 1.0 if dx > 0 else -1.0
        target = prev.get("to") or (0.0, 0.0)
        over = (float(feet[0]) - float(target[0])) * direction
        if abs(float(feet[1]) - float(target[1])) > 40.0:
            return
        if abs(over) < 5.0 or abs(over) > 120.0:
            return
        old = float(self.cfg.get("speed_brake", 0.10))
        new = max(0.0, min(0.50, old + (over / speed) * 0.25))
        if abs(new - old) < 0.015:
            return
        self.cfg["speed_brake"] = round(new, 3)
        try:
            _save_cfg(self._cfg_file, self.cfg)
        except OSError:
            pass
        self._log(
            f"[walk-brake] {prev.get('from')}->{prev.get('to')} "
            f"pos=({feet[0]:.0f},{feet[1]:.0f}) 过冲={over:+.0f}px "
            f"v={speed:.0f}px/s → speed_brake {old:.2f}->{new:.2f}")

    def _jump_reach(self, feet, st, margin=None):
        """jump 步从**实际站位**复核可及性（执行前闸门的判据）。

        规划器连边是从规划起点判可行的；人物走完上一步有落点偏差，
        贴着极限的跳（如 LIM=71 vs 实际需要 dx=-75）站偏几像素就必失败，
        照计划硬跳只会浪费一次尝试。与画面 OUT OF REACH 同一份判据，
        但留 margin 裕量：超线一点点仍交给 Pilot 去试，超出裕量才拦。
        可及返回 None；不可及返回 (dx, dy, lim) 供日志与停机提示。
        """
        d = self._jump_gate_detail(feet, st, margin=margin)
        if not d["ok"]:
            return (d["dx"], d["dy"], d["lim"])
        return None

    def _jump_gate_detail(self, feet, st, margin=None):
        """执行前跳跃闸门的完整诊断（日志/画面/state 共用一份数字）。"""
        margin = JUMP_REDO_MARGIN if margin is None else margin
        ddx = float(st["to"][0]) - float(feet[0])
        ddy = float(st["to"][1]) - float(feet[1])
        up_eff, lim, shp, bad_shape = _jump_limit_detail(self, ddx, ddy, st)
        # 执行闸门用宽容差 jump_shape()；严格两档只约束规划连边。
        # 实际站位有 2~4px 抖动，拿严格 45°/小漂移去复核会把能跳的步拦死。
        over = abs(ddx) > lim + margin
        if bad_shape:
            why = "shape"
        elif lim < 0:
            why = "lim<0"
        elif over:
            why = "over_margin"
        else:
            why = "ok"
        return {
            "plan_from": st.get("from"), "plan_to": st.get("to"),
            "feet": [round(float(feet[0]), 1), round(float(feet[1]), 1)],
            "dx": ddx, "dy": ddy, "up": up_eff, "lim": lim,
            "shape": shp, "bad_shape": bad_shape,
            "margin": float(margin),
            "ok": bool(lim >= 0 and not bad_shape and not over),
            "why": why,
        }

    def _cur_reach(self):
        """当前步 JUMP 从**实际站位**的可及性诊断（state.reach，页面常驻）。

        与画面标注 / 执行前闸门同一份判据，把「为什么标红」翻译成数字
        （需要 dx 多少、上限多少、余量多少），不用再去截图里辨认小字。
        beyond=True = 超过闸门裕量（执行前会自动重规划找可行起跳点）；
        tight=True = 贴线跳（仍会尝试，失败由自动纠错兜底）。
        非 jump 步、还没有定位、或没有计划时返回 None。
        """
        if self.step_i >= len(self.steps) or self.steps[self.step_i][
                "action"] != "jump":
            return None
        feet = self.info.get("feet")
        if not feet:
            return None
        st = self.steps[self.step_i]
        ddx = st["to"][0] - float(feet[0])
        ddy = st["to"][1] - float(feet[1])
        up_eff, lim, shp, bad_shape = _jump_limit_detail(self, ddx, ddy, st)
        beyond = self._jump_reach(feet, st) is not None
        tight = (not beyond) and lim >= 0 and abs(ddx) > lim
        return {"dx": round(ddx, 1), "dy": round(ddy, 1),
                "lim": round(lim, 1) if lim >= 0 else None,
                "margin": round(lim - abs(ddx), 1) if lim >= 0 else None,
                "shape": shp,
                "bad_shape": bad_shape,
                "beyond": bool(beyond), "tight": bool(tight)}

    def _route_breakdown(self, ids, acts):
        """把 A* 结果按动作拆成代价构成 —— 用户问「为什么绕一大圈」的答案。

        A* 走的是**代价**最短路，不是画面上的直线：爬绳每像素 climb_cost
        （默认 1.9）比走路（1.0）贵、往下落（0.3~0.5）又极便宜，所以它经常
        宁可「绕一大圈走平路再落下来」也不直接爬眼前的绳梯。把各动作的
        步数/像素/代价摆出来，就知道该调哪个旋钮。
        """
        counts = collections.Counter(acts)
        px = collections.Counter()
        spend = collections.Counter()
        for a, b in zip(ids, ids[1:]):
            hit = self.graph.edges[a].get(b)
            if not hit:
                continue
            c, act = hit
            spend[act] += c
            x1, y1, _ = self.graph.nodes[a]
            x2, y2, _ = self.graph.nodes[b]
            px[act] += math.hypot(x2 - x1, y2 - y1)
        return {"counts": dict(counts),
                "px": {k: round(v) for k, v in px.items()},
                "cost": {k: round(v) for k, v in spend.items()},
                "climb_cost": self.graph.climb_cost}

    def _diagnose(self, p):
        """A* 返回 None 时定位原因，而不是只甩一句「不可达」。

        两步：1) graph.reach() 洪泛 —— 起点有没有吸附到节点、可达占比、
        最高爬到哪差目标多少；2) 重建一批「放宽单项参数」的图现场重试 A*
        （建图实测 ~0.05s/次），哪个改动能通就直接告诉用户改哪个。
        """
        base = {"jump_up": self.graph.jump_up,
                "jump_up_dx": self.graph.jump_up_dx,
                "jump_dx": self.graph.jump_dx,
                "jump_min_up": self.graph.jump_min_up_raw,
                "land_inset": self.graph.land_inset,
                "step_len": self.graph.step_len,
                "jump_safety": self.graph.jump_safety,
                "double_jump": self.graph.double_jump,
                "double_jump_dx": self.graph.double_jump_dx,
                "takeoff_inset": self.graph.takeoff_inset}
        d = self.graph.reach(p, self.goal)
        lines = [f"不可达：可达 {d['reachable']}/{d['total']} 节点"]
        if d["snap"] > base["step_len"]:
            lines.append(f"起点吸附偏大（{d['snap']:.0f}px > 一格 "
                         f"{base['step_len']:.0f}）——人物可能不在台阶节点上，"
                         f"先检查 anchor_dy / 名字牌偏移")
        if not d["goal_reachable"]:
            gap = d["best_y"] - d["goal_y"]
            lines.append(f"可达区最高爬到 y={d['best_y']:.0f}，目标 "
                         f"y={d['goal_y']:.0f}（还差 {gap:.0f}px），"
                         f"卡点约在 ({d['frontier'][0]:.0f},{d['frontier'][1]:.0f})")
        # 逐个放宽单项参数重试（在「从当前参数出发」的基础上）
        up, udx, dx, mu, ins, ln = (base["jump_up"], base["jump_up_dx"],
                                    base["jump_dx"], base["jump_min_up"],
                                    base["land_inset"], base["step_len"])
        singles = [
            ({"step_len": min(40.0, ln)}, f"step_len {ln:.0f}→{min(40.0, ln):.0f}（格长变短、节点变密）"),
            ({"step_len": 30.0}, "step_len→30"),
            ({"jump_up_dx": up}, f"jump_up_dx {udx:.0f}→{up:.0f}（斜跳放开到垂直上限）"),
            ({"jump_up": up + 20}, f"jump_up {up:.0f}→{up + 20:.0f}"),
            ({"jump_up": up + 40}, f"jump_up {up:.0f}→{up + 40:.0f}"),
            ({"jump_dx": dx + 30}, f"jump_dx {dx:.0f}→{dx + 30:.0f}"),
            ({"jump_dx": dx + 60}, f"jump_dx {dx:.0f}→{dx + 60:.0f}"),
            ({"jump_min_up": 0.0}, "min_up→0"),
            ({"land_inset": 0.0}, "land_inset→0"),
            ({"jump_safety": 0.0},
             f"jump_safety {base['jump_safety']:.0f}→0（放开规划层安全余量）"),
            ({"jump_shape": False},
             "关闭「垂直或45°」姿态约束（允许任意斜率跳边）"),
        ]
        if not base["double_jump"]:
            singles.append(({"double_jump": True},
                            "启用二段跳（空中再点一次跳跃）"))
        combos = [
            ({"jump_min_up": 0.0, "land_inset": 0.0}, "min_up→0 + land_inset→0"),
            ({"jump_up": up + 40, "jump_dx": dx + 60},
             f"jump_up→{up + 40:.0f} + jump_dx→{dx + 60:.0f}"),
            ({"step_len": 30.0, "jump_up": up + 20},
             f"step_len→30 + jump_up→{up + 20:.0f}"),
        ]
        fixes = []
        for kw, desc in singles + combos:
            try:
                g2 = NavGraph(self.graph.md,
                              jump_up=kw.get("jump_up", up),
                              jump_up_dx=kw.get("jump_up_dx", udx),
                              jump_dx=kw.get("jump_dx", dx),
                              jump_air_speed=self.graph.jump_air_speed,
                              jump_airtime=self.graph.jump_airtime,
                              double_jump=kw.get("double_jump",
                                                 base["double_jump"]),
                              double_jump_dx=kw.get("double_jump_dx",
                                                    base["double_jump_dx"]),
                              jump_min_up=kw.get("jump_min_up", mu),
                              land_inset=kw.get("land_inset", ins),
                              step_len=kw.get("step_len", ln),
                              climb_cost=kw.get("climb_cost",
                                                self.graph.climb_cost),
                              rope_anchor=self.graph.rope_anchor,
                              rope_jump_dx=self.graph.rope_jump_dx,
                              drop_dx=self.graph.drop_dx,
                              drop_through=self.graph.drop_through,
                              jump_safety=kw.get("jump_safety",
                                                 base["jump_safety"]),
                              jump_shape=kw.get("jump_shape",
                                                self.graph.jump_shape),
                              takeoff_inset=self.graph.takeoff_inset)
                if g2.path(p, self.goal)[0] is not None:
                    fixes.append(desc)
                    if len(fixes) >= 3:
                        break
            except Exception:                                # noqa: BLE001
                pass
        if d["goal_reachable"]:
            lines.append("洪泛显示图上其实可达但 A* 没找到 —— 多半是起点/终点"
                         "吸附到同一个节点附近，点「按当前位置重新规划」再试")
        elif fixes:
            lines.append("试试改：「" + "」或「".join(fixes) + "」（改完自动重建图重规划）")
        else:
            lines.append("放宽任何单项参数都不够 —— 试试组合调整，或点「重新初始化」"
                         "确认地图数据完整")
        return "\n".join(lines)

    # ---- 按键出口（只在用户点「下一步」时才实例化） -----------------------
    @staticmethod
    def _global_sender():
        """读取正在运行的全局键鼠出口。

        寻路不再自己扫串口/新建 Sender：启动页选定的 CH9329 或软件注入已经
        由 runtime.botrun 的 Sender 持有，重复打开同一个 COM 口会抢设备。
        HEADLESS、尚未启动生命周期或旧自测里没有全局 Sender 时继续只读，
        防止测试/初始化阶段意外发真键。
        """
        try:
            from runtime import botrun
            sender = getattr(botrun.game_bot, "sender", None)
        except Exception:                                  # noqa: BLE001
            return None
        if sender is None or not getattr(sender, "_started", True):
            return None
        if not (callable(sender) or hasattr(sender, "__call__")):
            return None
        return sender

    def _global_route(self, sender):
        route = (sender.active_route()
                 if hasattr(sender, "active_route") else
                 getattr(sender, "mode", ""))
        if route not in ("hid", "soft"):
            raise RuntimeError("全局输入模式尚未就绪")
        if route == "hid":
            hid = getattr(sender, "hid", None)
            alive = getattr(hid, "alive", False) if hid is not None else False
            try:
                alive = bool(alive() if callable(alive) else alive)
            except Exception:                              # noqa: BLE001
                alive = False
            if hid is None or not alive:
                raise RuntimeError(
                    getattr(sender, "err", "")
                    or "全局已选择 CH9329 硬件输入，但当前没有可用硬件")
        if route == "soft" and wincap.is_admin() is not True:
            raise RuntimeError(
                "全局输入当前是软件注入，但服务不是管理员：SendInput 会被 "
                "UIPI 丢弃。请在 WebUI 启动页选择「CH9329F 硬件输入」，"
                "或选择「软件模拟键鼠」（UAC 点「是」）")
        return route

    def _has_real_input(self):
        kind = self.cfg.get("input")
        if kind == "global":
            return self._global_sender() is not None
        return kind in ("hid", "soft", "auto")

    def _make_sender(self):
        kind = self.cfg["input"]
        wb = str(Path(__file__).resolve().parent)
        if wb not in sys.path:
            sys.path.insert(0, wb)
        if kind == "global":
            sender = self._global_sender()
            if sender is None:
                return (lambda n, d: None, lambda: None,
                        "只读（全局输入尚未启动）", [])
            try:
                from runtime import botrun
                bot_cfg, _ = botrun.game_bot.snapshot()
            except Exception:                              # noqa: BLE001
                bot_cfg = {}
            if bot_cfg.get("on"):
                raise RuntimeError("挂机正在运行，请先关闭挂机再执行寻路，"
                                   "避免两套自动输入同时控制角色")
            route = self._global_route(sender)
            desc = (str(sender.describe())
                    if hasattr(sender, "describe") else route)
            wrapped = _GlobalInput(sender)
            return wrapped, wrapped.release_all, "全局 " + desc, None
        if kind == "none":
            rec = []
            return (lambda n, d: rec.append((n, bool(d))), lambda: None,
                    "只读（不发真键）", rec)
        if kind == "hid":
            from inputs import hid as hidinput
            p = self.cfg["port"] or hidinput.find_port()
            if not p:
                raise RuntimeError("没找到应答 CH9329 的串口（小板没插/被别的进程占了？）")
            k = hidinput.HidKeyboard(p)
            self._owned_senders.append(k)
            return k, k.release_all, f"硬件 HID {p}", None
        if kind == "soft":
            import bot
            if wincap.is_admin() is not True:
                raise RuntimeError(
                    "服务不是管理员：SendInput 会被 UIPI 丢弃，按键等于没按。"
                    "请在 WebUI 启动页选择「软件模拟键鼠」（UAC 点「是」）重启服务")
            # Sender("soft") 不会扫串口/起 hid-retry，且会检查 SendInput 返回值
            # （被系统拒时把原因写进 .err），比裸 send_key 好。
            s = bot.Sender("soft")
            self._owned_senders.append(s)
            return s, s.release_all, "软件注入 SendInput（管理员）", None
        # auto：优先硬件 HID，扫不到才回落软件注入
        import bot
        s = bot.Sender("auto", self.cfg["port"] or None)
        got = getattr(s, "hid", None) is not None
        desc = (f"auto → 硬件 HID {s.hid.port}" if got
                else "auto → 软件注入回落（需管理员）")
        if not got and wincap.is_admin() is not True:
            s.close()
            raise RuntimeError(
                "没连上 CH9329，auto 回落到软件注入，但服务不是管理员："
                "SendInput 会被 UIPI 丢弃。请在 WebUI 启动页选择「软件模拟键鼠」重启服务")
        self._owned_senders.append(s)
        return s, s.release_all, desc, None

    # ---- 单步 -----------------------------------------------------------
    def step(self):
        with self.lock:
            if not self.cfg.get("nav_enabled", False):
                return False, "寻路已关闭"
            if self.mode == "running":
                return False, "上一步还在执行，等它跑完"
            self.ensure()
            if not self._localization_safe():
                return False, "定位不可靠或画面已过期，不能发键"
            # 软件注入必须服务本身也是管理员（UIPI 会丢掉低完整性进程的按键）。
            # 提前拦，别让人白点一次还以为角色没动是规划器的问题。
            if self.cfg["input"] == "soft" and wincap.is_admin() is not True:
                return False, ("服务不是管理员：软件注入会被 UIPI 丢弃，按键等于没按。"
                               "请在 WebUI 启动页选择「软件模拟键鼠」（UAC 点「是」）重启服务")
            if not self.steps or self.step_i >= len(self.steps):
                if not self.replan():
                    return False, self.err
            if not self.steps or self.step_i >= len(self.steps):
                self.err = "规划完成但没有可执行步骤"
                self._log(self.err)
                return False, self.err
            feet = self.info.get("feet")
            if feet is None:
                return False, "没定位到人物，不能发键"
            if not wincap.is_foreground(self.hwnd):
                # 用户要「点下一步就自己把游戏抬起来接着走」，不再让人先点一次
                # 「窗口前置」。bring_to_front 内部会模拟 ALT 解前台锁；游戏若以
                # 管理员运行、服务是普通权限时 UIPI 会拦下，此时只能手动点任务栏。
                if self._bring is not None:
                    try:
                        bok, bmsg = self._bring()
                        self._log(f"下一步前自动前置：{bok} {bmsg}")
                    except Exception as e:                   # noqa: BLE001
                        self._log(f"下一步前自动前置异常：{e}")
                    # 前台切换是异步的，给一点时间再查；否则刚进 running 的
                    # 第一帧就会被 _tick 的失焦闸门立刻松键，白跑一趟。
                    for _ in range(12):
                        if wincap.is_foreground(self.hwnd):
                            break
                        time.sleep(0.05)
                if not wincap.is_foreground(self.hwnd):
                    return False, ("窗口前置失败（游戏若以管理员运行，普通权限服务抬不动），"
                                   "请手动点一下任务栏里的游戏窗口，或点「窗口前置」后再执行")
            try:
                self.sender, self.release, self.sender_desc, _ = self._make_sender()
            except Exception as e:                           # noqa: BLE001
                self.err = f"按键出口起不来：{e}"
                self._log(self.err)
                return False, self.err
            st = self.steps[self.step_i]
            if st["action"] == "jump" and feet:
                need = self._jump_reach(feet, st, margin=0.0)
                if need is not None:
                    self._log(f"提醒：这步 JUMP 从实际站位不可及（NEED "
                              f"dx={need[0]:.0f} dy={need[1]:.0f} "
                              f"LIM={need[2]:.0f}），多半跳不到——"
                              f"建议先「按当前位置重新规划」。仍按你的要求执行")
            # walk_lead / jump_lead / speed_brake 是执行层参数：下一步即时生效
            # （单步调试不巡航，cruise 不传 = 每步松键停下）
            cancel = threading.Event()
            self._active_cancel = cancel
            self._active_stop_reason = ""
            self.pilot = Pilot(self.sender,
                               tol={"walk_lead": self.cfg["walk_lead"],
                                    "walk_speed": self.cfg.get("walk_speed", 0.0),
                                    "jump_lead": self.cfg["jump_lead"],
                                    "jump_lead_trim":
                                        self.cfg.get("jump_lead_trim", 0.0),
                                    "jump_air_speed":
                                        self.cfg.get("jump_air_speed", 0.0),
                                    "jump_settle_frames": 6,
                                    "jump_align": self.cfg["jump_align"],
                                    "edge_slow": self.cfg["edge_slow"],
                                    "rope_jump_dx": self.cfg["rope_jump_dx"],
                                    "speed_brake": self.cfg["speed_brake"],
                                    "goal_eps": GOAL_ARRIVE_X},
                               cancel=cancel)
            self.pilot.set_plan([st])
            self.pilot.begin(feet)
            self._last_pilot_tick = 0.0
            self._still_n = 0
            self.mode = "running"
            self.err = ""
            self.info["last_res"] = None
            self.touch()
            hint = (" · 只读预览：没发真键，角色不会动；先进入 CH9329/软件注入模式"
                    if self.sender_desc.startswith("只读") else "")
            self._log(f"执行 #{self.step_i + 1}/{len(self.steps)} "
                      f"{st['action'].upper()} {st['from']} -> {st['to']} "
                      f"[{self.sender_desc}]{hint}")
            return True, "开始执行"

    def skip(self):
        with self.lock:
            self._halt("跳过当前步")
            if self.step_i < len(self.steps):
                self.step_i = min(self.step_i + 1, len(self.steps))
            self._log(f"跳过 → 当前 #{self.step_i + 1}")
            return True

    # ---- 后台循环 -------------------------------------------------------
    def _loop(self):
        while not self.stop_evt.is_set():
            t0 = time.perf_counter()
            dt = TICK if self._prev_t is None else min(0.2, max(TICK, t0 - self._prev_t))
            self._prev_t = t0
            try:
                self._tick(dt)
            except Exception as e:                           # noqa: BLE001
                with self.lock:
                    self.err = f"{type(e).__name__}: {e}"
                    import traceback
                    self._log(f"[err] {self.err}\n"
                              + traceback.format_exc())
                    self._halt("后台异常")
                    self.mode = "error"
            # 定位管线比推流贵得多：没有消费者时 10Hz，只有主页 /stream?nav=1
            # 看标注时 10Hz 就够；真在跑寻路或打开 /navdbg 页才保持 30Hz。
            with self.lock:
                now0 = time.monotonic()
                force = now0 - self._force_refresh_t < 2.0
                stream_only = (self.mode == "idle" and not self.auto_run
                               and not force
                               and now0 - self._stream_nav_t < 2.0
                               and now0 - self._navdbg_page_t >= 2.0)
                idle = (self.mode == "idle" and not self.auto_run
                        and not force
                        and now0 - self._stream_nav_t >= 2.0
                        and now0 - self._navdbg_page_t >= 2.0)
            tick = TICK * 3 if idle or stream_only else TICK
            time.sleep(max(0.0, tick - (time.perf_counter() - t0)))

    def _tick(self, dt):
        # 按需驱动：没有消费者（/stream 标注层、/navdbg 页、寻路执行）
        # 就完全不碰抓屏缓存和定位管线；帧也没更新的话同样跳过。
        now = time.monotonic()
        with self.lock:
            if self._current_run_cancelled():
                why = (getattr(self, "_active_stop_reason", "")
                       or "寻路已停止")
                self.auto_run = False
                self._auto_next = False
                self._halt(why)
                return
            busy = (self.mode in ("running", "settling")
                    or self.auto_run
                    or now - self._force_refresh_t < 2.0
                    or now - self._stream_nav_t < 2.0
                    or now - self._navdbg_page_t < 2.0)
        if not busy:
            return
        stamp = getattr(self.grabber, "stamp", None)
        if callable(stamp):
            ts = stamp()
            if ts <= self._last_grab_ts:
                with self.lock:
                    if (self.mode in ("running", "settling")
                            and not self._localization_safe_for_run()):
                        self.auto_run = False
                        self._auto_next = False
                        self._halt("画面或定位已过期")
                        self._log_loc_state("抓屏帧未更新")
                return                # 没有新帧，别重复跑定位/渲染
            self._last_grab_ts = ts
        frame = self.grabber.snapshot()
        if frame is None:
            with self.lock:
                if (self.mode in ("running", "settling")
                        and not self._localization_safe()):
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("抓屏失败或定位已过期")
                    self._log_loc_state("抓屏为空")
            return
        with self.lock:
            now = time.monotonic()
            if self._current_run_cancelled():
                why = (getattr(self, "_active_stop_reason", "")
                       or "寻路已停止")
                self.auto_run = False
                self._auto_next = False
                self._halt(why)
                return
            if is_dark_transition(frame):
                self._dark_frames += 1
                self.info["dark"] = True
                self.info["mini_ok"] = False
                self.info["mini_conf"] = None
                self.info["player_world"] = None
                self.info["feet"] = None
                self.info["source"] = "dark"
                self.info["cam_mode"] = "dark"
                self.info["loc_ok"] = False
                self.info["loc_conf"] = None
                self.nav.loc.M = None
                self._last_localization_at = 0.0
                if self.mode in ("running", "settling"):
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("换图黑屏，定位不可用")
                if self._dark_frames == 1:
                    self._log("检测到换图黑屏，暂停定位")
                return
            if self._dark_frames > 0:
                self._log(f"黑屏结束（{self._dark_frames} 帧），重置定位缓存")
                self._dark_frames = 0

            # 角色切换会在别的线程把 nav 置空重建。这里刚好拿到旧帧时直接
            # 跳过，等新角色的配置建好再跑，避免 None.update 把后台循环打挂。
            if self.nav is None:
                ready, why = self.setup_ready()
                if not ready:
                    self.err = why
                    return
                self._build_nav()
                self._apply_manual_hud_box()
                return
            st = self.nav.update(frame)
            if st.get("ok"):
                self._last_localization_at = time.monotonic()
            self._last_frame_at = time.monotonic()
            if not st.get("ok") and self.mode == "running":
                self._log_loc_state("全景配准失败", st)

            active_action = NavDebugger._pilot_action(self)
            st, grounded_fallback = self._repair_grounded_source(
                st, active_action)
            if grounded_fallback and now - self._last_ground_fallback_log >= 0.4:
                self._last_ground_fallback_log = now
                self._log(
                    "[loc] 名牌脚底悬空，改用小地图黄点的落地坐标继续 "
                    f"pos=({st['player_world'][0]:.1f},"
                    f"{st['player_world'][1]:.1f}) action={active_action or '-'}")
            pw, rej, tele = self._stabilize(st)
            raw_pw = st.get("player_world")
            # 跳/落/爬绳本来就是大幅真实位移；稳定器会把它误当“单帧传送”
            # 锁在上一个平台坐标。主动动作期间直接采信本轮全景/名字牌
            # 坐标，否则 Pilot 看不到自己正在上升，最终被假 STUCK 打断。
            if (rej and active_action in ("jump", "drop", "climb")
                    and st.get("ok") and raw_pw):
                pw = (float(raw_pw[0]), float(raw_pw[1]))
                rej = False
                tele = False
            source_now = st.get("player_source")
            # 稳定器拒绝且保留旧基准时，pw 仍是旧坐标，必须继续用旧来源的
            # 脚底偏移；若本帧已接受连续候选（teleport=True），pw 已切到
            # 新候选，必须用本帧来源，否则小地图世界点会错加名牌偏移。
            if rej and not tele and self._last_pw_source:
                source_now = self._last_pw_source
            elif source_now:
                self._last_pw_source = source_now
            feet = self._feet_for(pw, source_now)
            fixed = self._auto_correct_anchor(st, pw, feet)
            if fixed is not None:
                feet = fixed
            self._last_st = st
            self._last_pw = pw
            prev_feet = self._last_feet
            self._last_feet = feet
            if feet is None or prev_feet is None:
                self._still_n = 0
            elif max(abs(float(feet[0]) - float(prev_feet[0])),
                     abs(float(feet[1]) - float(prev_feet[1]))) <= SETTLE_MOVE_EPS:
                self._still_n = min(SETTLE_FRAMES + 1, self._still_n + 1)
            else:
                self._still_n = 0
            fg = wincap.is_foreground(self.hwnd)

            mini = st.get("mini") or {}
            if (bool(self.cfg.get("name_on", True)) and mini.get("ok")
                    and mini.get("world") is not None and feet is not None):
                try:
                    from vision import charfinder
                    wx = float(mini["world"][0])
                    wy = float(mini["world"][1]) + float(
                        self.cfg.get("mini_anchor_dy",
                                    self.cfg.get("anchor_dy", 0.0)) or 0.0)
                    hx, hy = self.ov.loc.to_screen(wx, wy)
                    charfinder.set_nav_hint(hx, hy, ttl=0.8)
                except Exception:                           # noqa: BLE001
                    pass
            plate = st.get("plate") or {}
            name = st.get("nameplate") or {}
            cam = st.get("cam") or {}
            prev_res = self.info.get("last_res")
            prev_halt = self.info.get("last_halt")
            mini_dot = _mini_dot_px(frame, st)
            fh, fw = frame.shape[:2]
            self.info = {
                "player_world": list(pw) if pw else None,
                "feet": list(feet) if feet else None,
                "source": st.get("player_source"),
                "loc_ok": bool(st.get("ok")),
                "loc_conf": cam.get("conf"),
                "loc_patch_boxes": cam.get("patch_boxes") or [],
                "mini_ok": bool(mini.get("ok")),
                "mini_conf": mini.get("conf"),
                "mini_hud": mini.get("hud"),
                "mini_dot_px": list(mini_dot) if mini_dot else None,
                "mini_dot_norm": ([round(mini_dot[0] / fw, 4),
                                   round(mini_dot[1] / fh, 4)]
                                  if mini_dot else None),
                # 范围虚线投回游戏画面时要用同一帧的实测相机；view_M 是
                # 平滑视窗相机，在跟随/钳制交界处会滞后。
                "mini_view_norm": _mini_view_norm(frame, cam.get("M") or st.get("view_M"), mini),
                "cam_mode": st.get("mode") or cam.get("mode"),
                "cam_M": cam.get("M"),
                "name_screen": name.get("screen"),
                "mini_world": mini.get("world"),
                "mini_bias": st.get("mini_bias"),
                "mini_bias_n": st.get("mini_bias_n"),
                "cam_view_M": st.get("view_M"),
                "cam_view_before_M": st.get("view_before_M"),
                "mini_camera_M": mini.get("camera_M"),
                "cam_locked": bool(cam.get("locked")),
                "render_offset": cam.get("render_offset"),
                "plate_ok": bool(plate.get("ok")),
                "name_ok": bool(name.get("ok")),
                "name_conf": name.get("conf"),
                "name_ms": name.get("ms"),
                "consistent": st.get("consistent"),
                "ms": st.get("ms"),
                "fg": bool(fg),
                "hwnd": self.hwnd,
                "map_id": self.map_id,
                "map_name": (self.nav.md.name or "") if self.nav else "",
                "map_street": (self.nav.md.street or "") if self.nav else "",
                "on_rope": bool(self.graph.on_rope(*feet)) if feet else False,
                "stab_on": bool(self.cfg.get("stab_on", True)),
                "stab_bad": bool(rej),
                "stab_tele": bool(tele),
                "ground_fallback": bool(grounded_fallback),
                "stab_hold": self.stab.hold if self.stab else 0,
                "stab_rej": self.stab.rejected if self.stab else 0,
                "last_res": prev_res,       # 一步结束后状态栏仍要显示上一步结果
                "last_halt": prev_halt,
                "dark": False,
            }
            if feet:
                # 坏帧不追加轨迹；真传送则把旧轨迹清空，避免新旧位置连成一片乱线。
                if tele:
                    self.trail.clear()
                    if (self.steps and self.mode == "idle"
                            and not self.auto_run
                            and not self._at_goal(feet)
                            and now - self._last_anchor_replan >= 1.0):
                        self._last_anchor_replan = now
                        self._replan_locked(feet)
                if not rej:
                    self.trail.append((round(feet[0], 1), round(feet[1], 1)))
                # 页面刚打开时定位是异步出来的：一拿到脚底就自动规划一次，
                # 用户不必先点「重新规划」就能看到步骤列表和红圈目的点。
                if not self.steps and not self._auto_plan_done and self.mode != "running":
                    self._auto_plan_done = True
                    self.replan(feet)

            # 执行中：前台 / 定位两道闸门，任一不满足立刻松键。
            # WebUI 只是观察器，页面关闭、切后台或短暂断开不能终止服务端任务。
            if self.mode == "running":
                if not fg:
                    self._halt("游戏窗口失焦")
                elif feet is None:
                    self._halt("人物定位丢失")
                elif not self._localization_safe_for_run():
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("定位不可靠或画面已过期")
                    self._log_loc_state("运行期安全闸门不满足")
                else:
                    recovery = getattr(self.graph, "edge_recovery", None)
                    edge = recovery(feet) if callable(recovery) else None
                    if edge is None:
                        self._edge_recovery_active = False
                    elif not self._edge_recovery_active:
                        self.pilot.release_all()
                        if not self._replan_locked(feet):
                            self._halt(self.err or "地图边缘回程规划失败")
                        else:
                            # 先让 A* 走到图网内部的安全节点；本轮立即续跑，
                            # 不在边缘等待用户再点一次。到内部后正常重规划回原目标。
                            self._edge_recovery_active = True
                            self._continue_auto(feet)
                            return
                        return
                    tick_action = NavDebugger._pilot_action(self)
                    # Pilot 的速度辨识与预测刹车必须用真实帧间隔。抓屏未更新
                    # 时后台循环会提前 return，循环 dt 每次都被重置；直接传
                    # dt 会把 0.12s 的画面位移算成 0.03s，速度飙到三四百，
                    # 巡航在离终点一百多像素时就被「预测刹车」误判完成。
                    tick_now = time.monotonic()
                    last_tick = float(getattr(self, "_last_pilot_tick", 0.0))
                    pilot_dt = (dt if last_tick <= 0.0
                                else max(0.01,
                                         min(0.2, tick_now - last_tick)))
                    self._last_pilot_tick = tick_now
                    res = self.pilot.tick(feet, pilot_dt)
                    if (res.get("state") == "cancelled"
                            or self._current_run_cancelled()):
                        why = (getattr(self, "_active_stop_reason", "")
                               or "寻路已停止")
                        self.auto_run = False
                        self._auto_next = False
                        self._halt(why)
                        return
                    self.info["last_res"] = res
                    note = getattr(self.pilot, "note", "") or ""
                    if ("prewalk-back" in note or "backoff" in note) and (
                            now - self._last_edge_note_log >= 0.4):
                        self._last_edge_note_log = now
                        pst = getattr(self.pilot, "step", None) or {}
                        self._log(
                            f"[边缘回退] #{self.step_i + 1} {note} "
                            f"pos=({feet[0]:.0f},{feet[1]:.0f}) "
                            f"计划 {pst.get('from')}->{pst.get('to')} "
                            f"takeoff_edge={pst.get('takeoff_edge')} "
                            f"inset={pst.get('takeoff_inset')}")
                    state = res["state"]
                    if state == "step_done" and self._cruise_active:
                        # 巡航段内部换步：Pilot 仍按住方向键继续走，这里只
                        # 同步页面显示的当前步索引 + 实测速度，不松键、
                        # 不停顿、不重规划。一路走到决策点才停。
                        self.step_i = min(self._cruise_start
                                          + getattr(self.pilot, "i", 0),
                                          len(self.steps))
                        self.info["speed"] = round(
                            getattr(self.pilot, "speed", 0.0), 1)
                    elif state in ("step_done", "plan_done", "stuck"):
                        self._halt("")   # 先松键，再记结果
                        done_action = res.get("action") or tick_action
                        if done_action == "climb":
                            self._climb_done_t = time.monotonic()
                        if done_action in ("jump", "drop", "climb"):
                            self._action_done_t = time.monotonic()
                            self._action_done_kind = done_action
                        was_cruise = self._cruise_active
                        self._cruise_active = False
                        if state != "stuck":
                            if was_cruise:
                                # 巡航段跑完：合并执行时 Pilot 的 plan 只有
                                # 一个逻辑终点，不能再用 pilot.i 推进页面步骤，
                                # 要按进入巡航前记录的真实网格步数推进。
                                self.step_i = min(
                                    self._cruise_start + self._cruise_n,
                                    len(self.steps))
                            else:
                                self.step_i = min(self.step_i + 1,
                                                  len(self.steps))
                        self._log(f"步骤结束：{state} "
                                  f"pos=({feet[0]:.0f},{feet[1]:.0f}) → "
                                  f"下一步 #{self.step_i + 1}/{len(self.steps)}")
                        if state == "stuck":
                            # 卡住是「为什么停住」的头号嫌疑：光记一句 stuck
                            # 没法定位。把 Pilot 每帧记的执行轨迹最后几行
                            # （时间/位置/按住的键/动作进度）与卡住原因一起
                            # 写进日志，页面「执行轨迹」面板也有完整窗口。
                            why = res.get("why") or "?"
                            act_s = res.get("action") or "?"
                            tr = list(getattr(self.pilot, "trace", []))[-8:]
                            was_auto = self.auto_run
                            recover = was_auto and self._stuck_recover_ok(feet)
                            if recover:
                                # 自动纠错：位置已经和计划对不上了（典型：
                                # 跳抓绳失败掉回原地）。不死等人工 —— 进校对，
                                # 坐标站稳后沿用/重规划续跑；原地反复失败由
                                # _stuck_recover_ok 兜底停机。
                                gap = float(self.cfg.get("step_gap", 0.45))
                                now = time.monotonic()
                                self.settle_until = now + gap
                                self.settle_deadline = (now + gap
                                                        + SETTLE_MAX_WAIT)
                                self.settle_stable = 0
                                self.settle_jitter = 0.0
                                self._settle_hist.clear()
                                self._force_replan = True
                                self._settle_step = (
                                    self.steps[self.step_i - 1]
                                    if self.step_i > 0 else None)
                                self.mode = "settling"
                                self.err = ""
                                self._log(f"#{self.step_i + 1} {act_s.upper()} "
                                          f"卡住（{why}）→ 自动纠错：等坐标"
                                          f"站稳后从 ({feet[0]:.0f},"
                                          f"{feet[1]:.0f}) 重规划续跑")
                            elif was_auto:
                                # 纠错放弃（原地连续失败）：守门里已停机+写 err
                                pass
                            else:
                                self.err = (f"#{self.step_i + 1} {act_s.upper()} "
                                            f"卡住（{why}），已自动停机；"
                                            f"看「执行轨迹」最后几帧定位原因")
                                self._log(self.err)
                            if tr:
                                self._log("轨迹最后 8 帧：\n" + "\n".join(tr))
                        elif self.auto_run:
                            # 跳/爬/落的落点大幅偏离预期终点（典型：跳抓绳
                            # 失败、人掉回地面）不算 stuck，但同样是「实际
                            # 位置和预期不一样」——强制丢弃旧路线，落地后
                            # 从实际位置重新 A*；原地反复跑偏由守门兜底。
                            act_s = res.get("action") or "?"
                            done_step = self.steps[max(self.step_i - 1, 0)]
                            exp = done_step["to"]
                            dev = max(abs(feet[0] - exp[0]),
                                      abs(feet[1] - exp[1]))
                            fell = float(feet[1]) - float(exp[1])
                            if self._left_planned_route(
                                    act_s, feet, done_step):
                                self._force_replan = True
                                self._log(f"{act_s.upper()} 落点偏差 "
                                          f"{dev:.0f}px（预期 "
                                          f"({exp[0]:.0f},{exp[1]:.0f})，实际 "
                                          f"({feet[0]:.0f},{feet[1]:.0f})）"
                                          f" 向下偏差 {fell:.0f}px"
                                          f"→ 已离开原路线，落地后重新规划")
                                self._stuck_recover_ok(feet)
                            else:
                                self._recover_reset()
                        # 跳跃落点诊断。提前量由启动标定的空中横速、滞空和
                        # 制动常量直接给出；不再用每次落点在线“学习” trim。
                        # 旧在线学习会在一次偏短后继续加长按键、下一次过冲，
                        # 令 20~40px 的短跳逐步变成完整长跳，破坏已标定参数。
                        jump_done = res.get("action") == "jump"
                        if (not jump_done and self.step_i > 0
                                and res.get("state") in ("step_done",
                                                         "plan_done")):
                            done_step = self.steps[max(self.step_i - 1, 0)]
                            jump_done = done_step.get("action") == "jump"
                        if (self.auto_run and jump_done
                                and getattr(self.pilot, "jump_dev", None)
                                is not None):
                            dev = float(self.pilot.jump_dev)
                            self._log(f"跳跃落点偏差 {dev:+.0f}px"
                                      "（保留已标定提前量）")
                        # 自动寻路模式：直线段由 cruise 合并成一次连续执行，
                        # 只有走到决策点（跳/爬/落/拐弯/贴边/终点）才松键
                        # 停顿一下，用稳定坐标确认是否到位再续跑。快续只留给
                        # cruise 关闭时的同向 walk 链，跳/拐点一律进 settling。
                        self._auto_next = (self.auto_run
                                           and res["state"] != "stuck")
                        if self._auto_next:
                            prev = self.steps[self.step_i - 1]
                            nxt = (self.steps[self.step_i]
                                   if self.step_i < len(self.steps) else None)
                            roll = self._auto_roll_continue(
                                prev, nxt, feet, self._force_replan)
                            decision_point = bool(
                                nxt is None
                                or prev["action"] != "walk"
                                or nxt["action"] != "walk"
                                or nxt.get("dir") != prev.get("dir")
                                or nxt.get("to_jump")
                                or nxt.get("takeoff_edge"))
                            if nxt and (nxt.get("takeoff_edge")
                                        or nxt.get("takeoff_wall")):
                                self._last_edge_t = time.monotonic()
                            # walk 是水平动作：快续距离只看 x。y 上 feet 与
                            # 图节点常有几十 px 的定位系统偏差（真机实测 30px
                            # 恒差曾让欧氏 dev 永远 >14 → 快续死活不触发，
                            # 每步都进校对 + 整条重规划）。
                            dev = (abs(feet[0] - nxt["from"][0])
                                   if nxt else 1e9)
                            ydev = (abs(feet[1] - nxt["from"][1])
                                    if nxt else 1e9)
                            # 快续两种：① 走路链（walk→walk 同向，离
                            # 下一步起点 ≤14px）；② 微步衔接 —— 离下一
                            # 步起点 ≤12px 时不管下一步是什么都直接续。
                            # 后者是活锁根治点：微型桥接 walk(Δ2,1) 完成后
                            # 若仍进校对+整条重规划，起点吸附回原节点又生成
                            # 同一微步，DROP 永远排不到（真机 2026-11-21）。
                            # jump 也走 ②：贴极限垂直跳的站位偏差本就由
                            # 垂直跳横向容差（_noise_vert_lim）兜住，别为
                            # 精确锚点把微步逼成「走不到又不许续」的死循环。
                            # **例外：危险贴边跳绝不快续**。真机 2026-11-22
                            # live 日志「快续 2px 不停顿 → 直接进 JUMP → 滑出
                            # 端点掉到底层」：人带着 walk 残余速度进 jump 步，
                            # 脚下 0px 余量时必然滑出去。强制松键 + 等站稳
                            # 校对，速度归零、坐标收敛后再由 Pilot 预对齐起跳。
                            danger_jump = bool(
                                nxt and nxt["action"] == "jump"
                                and nxt.get("takeoff_edge"))
                            if roll:
                                self._auto_next = False
                                self._log(
                                    f"直接续跑：{prev['action']} → "
                                    f"{nxt['action']}，不停顿 "
                                    f"pos=({feet[0]:.0f},{feet[1]:.0f})")
                                self._continue_auto(feet)
                            elif (nxt and not decision_point
                                    and ydev <= WALK_CHAIN_Y_DEV
                                    and not danger_jump
                                    and (dev <= CHAIN_ANY_DEV
                                         or (prev["action"] == "walk"
                                             and nxt["action"] == "walk"
                                             and dev <= WALK_CHAIN_DEV))):
                                self._auto_next = False
                                self._log(f"快续：离下一步起点 {dev:.0f}px，"
                                          f"不停顿")
                                self._continue_auto(feet)
                            else:
                                gap = float(self.cfg.get("step_gap", 0.45))
                                now = time.monotonic()
                                self.settle_until = now + gap
                                self.settle_deadline = now + gap + SETTLE_MAX_WAIT
                                self.settle_stable = 0
                                self.settle_jitter = 0.0
                                self._settle_hist.clear()
                                # 巡航段结束要按合并后的整段位移学习刹车；
                                # 最后一个原始网格步常只有 8~15px，旧逻辑
                                # 因 dx<60 直接跳过，speed_brake 永远学不到
                                # 真实滑行量，终点前总要多补一条微调步。
                                if was_cruise:
                                    c0 = self._cruise_start
                                    c1 = min(c0 + self._cruise_n,
                                             len(self.steps))
                                    seg_done = self._merge_cruise_steps(
                                        self.steps[c0:c1])
                                    self._settle_step = (seg_done[0]
                                                         if seg_done else prev)
                                else:
                                    self._settle_step = prev
                                self.mode = "settling"
                                self._log(
                                    f"决策点贴边（edge={nxt.get('takeoff_edge')} "
                                    f"wall={nxt.get('takeoff_wall')}）："
                                    f"松键等 {gap:.2f}s + 站稳再续"
                                    f"（起跳点余量 "
                                    f"{nxt.get('takeoff_inset', 0):.0f}px）"
                                    if danger_jump else
                                    f"决策点停顿：松键等 {gap:.2f}s "
                                    f"+ 坐标站稳（≤{SETTLE_EPS:.0f}px）"
                                    + (f" [贴边 inset="
                                       f"{nxt.get('takeoff_inset', 0):.0f}px]"
                                       if nxt and (nxt.get("takeoff_edge")
                                                   or nxt.get("takeoff_wall"))
                                       else ""))

            # 步间校对：坐标持续刷新，站稳且过了停顿才用**最新** feet 重规划续跑。
            # 不再用步完成那一帧的旧坐标，这正是延迟累积的根治点。
            if self.mode == "settling":
                # 先判到达，再检查前台/定位闸门：已经走到点击目标附近时，
                # 短暂失焦不能把它改写成「步间校对失败」。
                # 到达时脚底必须踩在地面上，避免下落途中擦过目标圈就停机。
                if self._settled_at_goal(feet):
                    self._finish_arrival()
                    return
                if (not fg or feet is None
                        or not self._localization_safe_for_run()):
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("步间校对期间闸门不满足")
                    self._log_loc_state("步间校对准入失败")
                else:
                    now = time.monotonic()
                    # 滑动窗口稳定判定：最近 SETTLE_FRAMES 帧互相都在
                    # SETTLE_EPS 内才算站稳。单帧毛刺会被窗口自然挤出，
                    # 不再像「上一帧差值」那样一帧抖动就把计数清零。
                    self._settle_hist.append(feet)
                    xs = [q[0] for q in self._settle_hist]
                    ys = [q[1] for q in self._settle_hist]
                    self.settle_jitter = (max(max(xs) - min(xs),
                                              max(ys) - min(ys))
                                          if len(self._settle_hist) >= 2
                                          else 0.0)
                    self.settle_stable = (len(self._settle_hist)
                                          if self.settle_jitter < SETTLE_EPS
                                          else 0)
                    if self.settle_stable == 0:
                        self._settle_hist.clear()
                    # 落地闸门：脚底必须真的踩在某条地面线上（±40px）才允许
                    # 重规划。跳失败下落途中定位偶尔会"冻"在半空（瀑布/前景
                    # 遮挡），稳定 3 帧 0px 抖动但根本不在地上 —— 用那个位置
                    # 规划出幽灵路线（原地 walk dy=-15 / dy=-254 的
                    # OUT OF REACH 死循环）。没踩地就一直等到落地。
                    grounded = False
                    try:
                        grounded = self.nav.md.ground_at(
                            feet[0], feet[1], tol=40.0,
                            x_tol=GROUND_X_TOL) is not None
                        # 人在绳/梯上本来就不踩地：这是合法校对起点。
                        # 没有这个例外，CLIMB 超时卡住后会一直等落地，
                        # 最后被「下落中定位悬空」停机。
                        if (not grounded and self.graph is not None
                                and self.graph.on_rope(feet[0], feet[1])):
                            grounded = True
                    except Exception:                        # noqa: BLE001
                        grounded = True      # 地面数据不可用时保持旧行为
                    if not grounded:
                        if now >= self.settle_deadline:
                            self.mode = "idle"
                            self._auto_next = False
                            self._halt("下落中定位悬空，等不到落地，停机")
                        return   # 本帧不推进，下一帧继续等落地
                    ready = (now >= self.settle_until
                             and self.settle_stable >= SETTLE_FRAMES)
                    if ready or now >= self.settle_deadline:
                        force_replan = bool(self._force_replan)
                        if ready:
                            self._learn_walk_brake(feet)
                        self.mode = "idle"       # 先退出 settling，续跑/停机都干净
                        self._auto_next = False
                        if not ready:
                            self._log(f"坐标 {SETTLE_MAX_WAIT:.1f}s 一直没稳"
                                      f"（抖动 ~{self.settle_jitter:.0f}px），"
                                      f"强制续跑")
                        # 走路链没断 / feet 贴近当前步起点就沿用旧计划
                        # （AutoRunner 滚动时域同款语义：walk 是确定性的）。
                        # 每步都从实际位置整条 A* 时，起点吸附会随几十 px 的
                        # 定位偏差在相邻节点间摆动，A* 跟着在两条代价接近的
                        # 路线间来回翻转 —— 每步方向反转，人物原地踏步
                        # （真机 2026-11-21 实测）。只有真走偏 / 没有下一步
                        # 才重规划。
                        if self._at_goal(feet):
                            self._finish_arrival()
                            return
                        nxt = (self.steps[self.step_i]
                               if self.step_i < len(self.steps) else None)
                        if not force_replan and self._plan_reusable(feet, nxt):
                            self._log(f"校对完成：稳定 {self.settle_stable}/"
                                      f"{SETTLE_FRAMES} 帧 "
                                      f"抖动 {self.settle_jitter:.0f}px "
                                      f"pos=({feet[0]:.0f},{feet[1]:.0f})，"
                                      f"路线沿用（离当前步起点 dx "
                                      f"{abs(feet[0] - nxt['from'][0]):.0f}px）")
                            self._continue_auto(feet)
                        elif not self._replan_locked(feet):
                            self.auto_run = False
                        elif self._same_replans >= SAME_REPLAN_LIMIT:
                            self.auto_run = False
                            self.err = ("重规划反复生成同一步但人物没有净推进"
                                        "（微步活锁，起点吸附在近邻节点间打转），"
                                        "已自动停机。点图重选目标，或把内部网格"
                                        "密度 step_len 调大消除近邻节点")
                            self._log(self.err)
                        elif self._oscillating():
                            self.auto_run = False
                            self.err = ("路线来回翻转（每步方向交替且位置没有"
                                        "净推进），已自动停机防原地踏步。"
                                        "点图选一个明确目标，或调 climb_cost / "
                                        "step_len 改变路线代价再试")
                            self._log(self.err)
                        else:
                            why = ("已离开原路线" if force_replan
                                   else "原路线不适用")
                            self._log(f"校对完成：稳定 {self.settle_stable}/"
                                      f"{SETTLE_FRAMES} 帧 "
                                      f"抖动 {self.settle_jitter:.0f}px "
                                      f"pos=({feet[0]:.0f},{feet[1]:.0f})，"
                                      f"{why}，从实际位置重规划")
                            self._continue_auto(feet)

            # 显示开关：画面+标注 / 黑底纯标注 / 都不画（省 CPU）。
            # 「不显示画面但显示标注」：定位/控制照常，只是画布换成全黑，
            # 地形/绳梯/路线/标尺/轨迹全都在，游戏截图不占眼也不编码进去。
            # 浏览器每 200ms 才拉一次缓存图，渲染节流到 5Hz 就够，
            # 省掉每帧画标注 + JPEG 编码的几十毫秒。
            if now - self._last_render_t >= 0.2:
                self._last_render_t = now
                if now - self._navdbg_page_t < 3.0:
                    self.frame_jpg = self._render(frame, st, feet)
                elif self.frame_jpg:
                    self.frame_jpg = b""
            self.frame_no += 1

    def _render(self, frame, st, feet, encode=True):
        """按两个显示开关挑画布：画面+标注 / 黑底纯标注 / 都不画。

        encode=False 时返回 BGR 帧而不是 JPEG，供主页 /stream 在同一张画面上复用。
        """
        if self.cfg.get("show_frame", True):
            return self._annotate(frame, st, feet, encode=encode)
        if self.cfg.get("show_annot", True):
            return self._annotate(np.zeros_like(frame), st, feet,
                                  encode=encode)
        return b"" if encode else frame

    def _cruise_span(self, i):
        """连续巡航段：从 steps[i] 起，连续同方向 walk 能一口气跑多少步。

        段末天然就是「决策点」—— 动作切换（jump/climb/drop）、方向反转、
        或路线终点；这些点前才值得停下来做精确定位。段内 Pilot 一直按住
        方向键、每帧读位置闭环推进，不松键、不重规划、不校对。
        step_len 因此只是 A* 的内部网格密度，不再是「走多远停一次」。
        **跳板前最后一个 walk 单独成段**：它紧接 jump、起跳点又常贴平台
        边缘，若并进全速巡航段，段内不松键 + 松键惯性 15~20px 会直接把人
        送出边缘（真机 2026-11-22 掉落实测）。单独成段后段末先松键 +
        步间校对（等坐标站稳），速度归零再由 Pilot 边缘降速微调挪到起跳点。
        """
        if i >= len(self.steps) or self.steps[i]["action"] != "walk":
            return i + 1
        d0 = self.steps[i]["dir"]
        if not d0:                      # 零水平位移的接缝单独走，不合并
            return i + 1
        j = i
        while j < len(self.steps):
            s = self.steps[j]
            if s["action"] != "walk" or s["dir"] != d0:
                break
            j += 1
        if (j < len(self.steps)
                and self.steps[j]["action"] == "jump"
                and j - 1 > i):
            return j - 1
        return max(i + 1, j)

    def _first_execution_step(self):
        """下发给 Pilot 的首个实际执行步（启用巡航时按合并后的段判断）。"""
        if not self.steps:
            return None
        if not self.cfg.get("cruise", True):
            return self.steps[0]
        end = self._cruise_span(0)
        return self._merge_cruise_steps(self.steps[:end])[0]

    @staticmethod
    def _merge_cruise_steps(seg):
        """把同方向连续 walk 网格点合成一个执行目标。

        定位跨过某个内部节点时，逐点执行会让 Pilot 试图反向走回已经越过
        的中间点。巡航只关心整段直路的真正终点；中间节点仍保留在页面路线
        数据里用于展示和重规划，但不交给控制闭环当折返目标。
        """
        if len(seg) <= 1:
            return seg
        first, last = seg[0], seg[-1]
        if (first.get("action") != "walk"
                or any(s.get("action") != "walk" for s in seg)
                or len({s.get("dir") for s in seg}) != 1):
            return seg
        fx, fy = (float(v) for v in first["from"])
        tx, ty = (float(v) for v in last["to"])
        merged = dict(last)
        merged["from"] = [fx, fy]
        merged["to"] = [tx, ty]
        merged["dx"] = tx - fx
        merged["dy"] = ty - fy
        merged["merged_walk"] = len(seg)
        return [merged]

    def _continue_auto(self, feet):
        """自动寻路续跑（必须在 _tick 的锁里调）：滚动重规划 + 开下一段。

        cruise 开时把连续同向 walk 合成一个巡航段一次交给 Pilot（Pilot 段内
        换步不松键、每帧读位置闭环，边走边测速）；段末即决策点（跳/爬/落/
        拐弯/终点），才松键进 settling 精定位。cruise 关时退化为一次一步
        （旧行为，可一键回退）。stuck 也不死等人工：进校对等坐标站稳后
        自动纠错续跑（原地连续失败超限才真正停机）。
        """
        try:
            if self._current_run_cancelled():
                why = (getattr(self, "_active_stop_reason", "")
                       or "寻路已停止")
                self.auto_run = False
                self._auto_next = False
                self._halt(why)
                return
            if self._at_goal(feet):
                self._finish_arrival()
                return
            # 规划器从接近网格节点的实际位置起步时，偶尔会生成一个只有
            # 1~12px 的“走回节点”步骤；人物其实已经在它的到达带里。
            # 这类步骤交给 Pilot 会立即完成，外层随后又按同一坐标重规划，
            # 形成同一步无限重复。直接跳到后续真正需要执行的动作。
            while self.step_i + 1 < len(self.steps):
                head = self.steps[self.step_i]
                if (head.get("action") != "walk"
                        or abs(float(head.get("dx") or 0.0))
                        > CHAIN_ANY_DEV):
                    break
                hx, hy = head.get("to") or (None, None)
                if (hx is None or feet is None
                        or abs(float(feet[0]) - float(hx))
                        > CHAIN_ANY_DEV + 6.0
                        or abs(float(feet[1]) - float(hy))
                        > WALK_CHAIN_Y_DEV):
                    break
                self.step_i += 1
            if not self.steps or self.step_i >= len(self.steps):
                if not self._replan_locked(feet):
                    self.auto_run = False
                    return
            if not self.steps or self.step_i >= len(self.steps):
                self.auto_run = False
                self._log("自动寻路：到达目标，停机 ✅")
                return
            cruise_on = bool(self.cfg.get("cruise", True)) and self.auto_run
            seg_end = (self._cruise_span(self.step_i) if cruise_on
                       else self.step_i + 1)
            raw_seg = self.steps[self.step_i:seg_end]
            seg = (self._merge_cruise_steps(raw_seg)
                   if cruise_on else raw_seg)
            if (cruise_on and seg and raw_seg
                    and seg[0].get("action") == "walk"
                    and seg_end < len(self.steps)):
                # 巡航停在最后一个跳板对齐步之前时，保留“下一目标是跳板”
                # 的意图，避免终点只差十几像素就按普通 14px 容差直接结束。
                follow = self.steps[seg_end]
                if follow.get("to_jump"):
                    seg = [dict(seg[0], to_jump=True,
                                to_jump_up=bool(follow.get("to_jump_up")))]
            self._cruise_start = self.step_i
            self._cruise_n = len(raw_seg)
            self._cruise_active = self._cruise_n > 1
            st = seg[0]
            if st["action"] == "walk":
                mdx = float(st["to"][0]) - float(st["from"][0])
                mdir = 1 if mdx > 0.5 else (-1 if mdx < -0.5 else 0)
                if mdir:
                    last_dir = getattr(self, "_last_move_dir", 0)
                    flips = getattr(self, "_dir_flip_count", 0)
                    if last_dir and mdir != last_dir:
                        flips += 1
                        setattr(self, "_dir_flip_count", flips)
                        if flips <= 20:
                            self._log(
                                f"[osc] 方向翻转#{flips} "
                                f"step#{self.step_i + 1} "
                                f"{'右' if last_dir > 0 else '左'}→"
                                f"{'右' if mdir > 0 else '左'} "
                                f"{st['from']}->{st['to']} feet={feet}")
                    else:
                        setattr(self, "_dir_flip_count", flips)
                    setattr(self, "_last_move_dir", mdir)
                    setattr(self, "_last_move_x", float(st["from"][0]))
            # 执行前闸门：jump 步从**实际站位**复核可及性。规划器是从规划
            # 起点判可行的，人物落点有偏差时贴线跳会必失败——不可及就从
            # 当前位置重规划（多半能找到先走两步再跳的可行起跳点），原地
            # 反复不可及由纠错守门停机，别无限空转。
            if st["action"] == "jump" and feet:
                detail = self._jump_gate_detail(feet, st)
                pdx = float(st["to"][0]) - float(st["from"][0])
                pdy = float(st["to"][1]) - float(st["from"][1])
                self._log(
                    f"[jump-gate] #{self.step_i + 1} "
                    f"计划 {st['from']}->{st['to']} "
                    f"plan_dx={pdx:.1f} plan_dy={pdy:.1f} "
                    f"plan_shape={jump_shape(pdx, pdy) or 'None'} "
                    f"实际 feet=({detail['feet'][0]:.1f},{detail['feet'][1]:.1f}) "
                    f"实际dx={detail['dx']:.1f} dy={detail['dy']:.1f} "
                    f"up={detail['up']:.1f} lim={detail['lim']:.1f} "
                    f"margin={detail['margin']:.0f} "
                    f"shape={detail['shape'] or 'None'} "
                    f"bad_shape={detail['bad_shape']} "
                    f"通过={detail['ok']} 原因={detail['why']}")
                need = (None if detail["ok"] else
                        (detail["dx"], detail["dy"], detail["lim"]))
                if need is not None:
                    ddx, ddy, lim = need
                    self._log(f"当前步 JUMP 从实际站位不可及："
                              f"NEED dx={ddx:.0f} dy={ddy:.0f} "
                              f"LIM={lim:.0f} 原因={detail['why']} "
                              f"→ 从当前位置重新规划")
                    if not self._stuck_recover_ok(feet):
                        self.err = (f"跳不上去：目的点要 dx={ddx:.0f}/"
                                    f"dy={ddy:.0f}，当前参数最多 LIM={lim:.0f}"
                                    f"（重规划也找不到可行起跳点）。"
                                    f"把 jump_dx 调大（真机校准 ~105）或"
                                    f"jump_up_dx 调大后再试")
                        self._log(self.err)
                        self.auto_run = False
                        self._halt("jump 不可及")
                        return
                    if self._replan_locked(feet):
                        return self._continue_auto(feet)
                    self.auto_run = False
                    return
            # 执行层参数：每步重建 Pilot 时都取最新值（cruise 决定段内是否
            # 保持按住方向键，speed_brake 决定自动提前松键量）
            self._pilot_trace_prev = list(getattr(self.pilot, "trace", [])
                                          if self.pilot else [])
            cancel = threading.Event()
            self._active_cancel = cancel
            self._active_stop_reason = ""
            self.pilot = Pilot(self.sender,
                               tol={"walk_lead": self.cfg["walk_lead"],
                                    "walk_speed": self.cfg.get("walk_speed", 0.0),
                                    "jump_lead": self.cfg["jump_lead"],
                                    "jump_lead_trim":
                                        self.cfg.get("jump_lead_trim", 0.0),
                                    "jump_air_speed":
                                        self.cfg.get("jump_air_speed", 0.0),
                                    "jump_settle_frames": 6,
                                    "jump_align": self.cfg["jump_align"],
                                    "edge_slow": self.cfg["edge_slow"],
                                    "rope_jump_dx": self.cfg["rope_jump_dx"],
                                    "speed_brake": self.cfg["speed_brake"],
                                    "goal_eps": GOAL_ARRIVE_X,
                                    "cruise": self._cruise_active},
                               cancel=cancel)
            self.pilot.set_plan(seg)
            self.pilot.begin(feet)
            self._last_pilot_tick = 0.0
            self.mode = "running"
            self.err = ""
            self.touch()
            extra = (f" 连续巡航 {self._cruise_n} 步（只在决策点停）"
                     if self._cruise_active else "")
            self._log(f"自动 #{self.step_i + 1}/{len(self.steps)} "
                      f"{st['action'].upper()} {st['from']} -> {st['to']}"
                      f"{extra}")
        except Exception as e:                               # noqa: BLE001
            self.auto_run = False
            self._halt(f"自动寻路异常：{e}")

    def _at_goal(self, feet):
        """点击目标附近即算到达：20px 横向/纵向，且脚底必须踩在地面上。"""
        if not self.goal or not feet:
            return False
        try:
            grounded = self.nav.md.ground_at(
                float(feet[0]), float(feet[1]), tol=GOAL_ARRIVE_Y,
                x_tol=GROUND_X_TOL) is not None
        except Exception:                         # noqa: BLE001
            grounded = False
        return (grounded
                and abs(float(feet[0]) - float(self.goal[0]))
                <= GOAL_ARRIVE_X
                and abs(float(feet[1]) - float(self.goal[1]))
                <= GOAL_ARRIVE_Y)

    def _settled_at_goal(self, feet):
        """坐标在目标圈内且连续多帧静止，才允许直接判到达。

        下落或滑行末尾可能从目标圈内穿过；只看位置就停机，松键后的惯性
        会把人物带出圈外（真机 2026-12-24 实测又滑了 40px）。单看一帧
        位移也会在减速的随机静止帧误判，必须连续 SETTLE_FRAMES 帧都稳。
        """
        return bool(feet is not None and self._at_goal(feet)
                    and self._still_n >= GOAL_SETTLE_FRAMES)

    # ---- 跳跃标尺线 -------------------------------------------------------
    def _draw_reach(self, out, feet, w, h):
        """跳跃能力的两根标尺线（替代旧的大包络框：挤在画面里根本看不清参数）。

        竖线 = jump_up：原地**垂直跳**（不按方向键）能升到的最高线；
        横线 = jump_dx：**按住方向键的斜跳**最远能跨的水平距离（左右对称）。
        两种跳共用同一物理判据 jump_dx_limit()（dx=0 时正好升到 jump_up，
        水平越远升得越矮），规划器连边 / steps 的 dx_max / 这两根线同一份，
        绝不会「线里看着能跳、规划器却连了跳不到的边」。目的点比竖线高或
        水平超出横线 → 当前步标红 OUT OF REACH。
        """
        up = float(self.cfg["jump_up"])
        up_dx = float(self.cfg.get("jump_up_dx", up))
        dxmax = float(self.cfg["jump_dx"])
        min_up = self.graph.jump_min_up
        col = (255, 190, 60)                # BGR 青蓝
        fx, fy = float(feet[0]), float(feet[1])

        def pr(wx, wy):
            q = self.ov._p(wx, wy)
            if not q:
                return None
            x, y = int(q[0]), int(q[1])
            # cv2 自己会裁剪出屏点；异常相机矩阵可能给出天文数字，先夹住
            return (x, y) if abs(x) < 20 * w and abs(y) < 20 * h else None

        # 竖直标尺：脚底 -> 跳跃上限，顶端小横杠 + 数值（垂直跳的天花板）
        base, top = pr(fx, fy), pr(fx, fy - up)
        if base and top:
            cv2.line(out, base, top, col, 3, cv2.LINE_AA)
            a, b = pr(fx - 12, fy - up), pr(fx + 12, fy - up)
            if a and b:
                cv2.line(out, a, b, col, 3, cv2.LINE_AA)
            cv2.putText(out, f"UP<={up:.0f}", (top[0] + 8, max(30, top[1] + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            # min_up 死区刻度：只拦「按住方向键的斜跳」（矮台阶斜跳会整只
            # 越过去落不稳）。垂直跳豁免——平台可从下方跳穿落上去，矮台阶
            # 直接原地跳上去就行（红色短横杠，DIAG = 仅斜跳受限）。
            if 0 < min_up < up:
                m, a, b = pr(fx, fy - min_up), pr(fx - 14, fy - min_up), \
                    pr(fx + 14, fy - min_up)
                if m and a and b:
                    cv2.line(out, a, b, (0, 0, 230), 2, cv2.LINE_AA)
                    cv2.putText(out, f"MIN {min_up:.0f} DIAG",
                                (b[0] + 5, m[1] + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230),
                                1, cv2.LINE_AA)
            # 斜跳天花板：按住方向键的跳峰值必然低于垂直跳（橙短横杠）。
            # 目的点高于这条线时必须正着跳（垂直跳）才够得到。
            if up_dx < up:
                d2, a, b = pr(fx, fy - up_dx), pr(fx - 14, fy - up_dx), \
                    pr(fx + 14, fy - up_dx)
                if d2 and a and b:
                    cv2.line(out, a, b, (60, 130, 255), 2, cv2.LINE_AA)
                    cv2.putText(out, f"DXUP {up_dx:.0f}",
                                (b[0] + 5, d2[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 130, 255),
                                1, cv2.LINE_AA)
        # 水平标尺：脚底向左/右各 jump_dx（斜跳最远能跨的距离）
        lft, rgt = pr(fx - dxmax, fy), pr(fx + dxmax, fy)
        if lft and rgt:
            cv2.line(out, lft, rgt, col, 2, cv2.LINE_AA)
            for q in (lft, rgt):
                cv2.line(out, (q[0], q[1] - 6), (q[0], q[1] + 6), col, 2,
                         cv2.LINE_AA)
            cv2.putText(out, f"DX<={dxmax:.0f}", (rgt[0] + 6, rgt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    # ---- 标注 -----------------------------------------------------------
    @staticmethod
    def _act_txt(s):
        """步骤的动作缩写；垂直跳标 JUMP^（原地上跳，不按方向键）。"""
        t = s["action"].upper()
        if s["action"] == "jump" and int(s.get("air_jumps", 1) or 1) > 1:
            return "JUMP2"
        if s["action"] == "jump" and abs(s.get("dx", 0.0)) < VERTICAL_JUMP_DX:
            t += "^"
        return t

    def _annotate(self, frame, st, feet, encode=True):
        out = frame.copy()
        try:
            # 地形/绳梯交给 Overlay；路径不再由它整条画成红色，改由下面按
            # step 逐段着色（当前步黄、后续红、已完成绿）。
            out = self.ov.draw(out, geo=None, show_path=False, alpha=0.85)
        except Exception:                                    # noqa: BLE001
            pass
        _draw_patch_boxes(out, st.get("cam") or {})
        h, w = out.shape[:2]
        self._frame_w = float(w)     # 点图选目标时换算回全分辨率坐标用

        def p(wx, wy):
            q = self.ov._p(wx, wy)
            return q if q and -w < q[0] < 2 * w and -h < q[1] < 2 * h else None

        # 判断框先画（背景层），别盖住后面的人物/路径线条
        if feet:
            self._draw_reach(out, feet, w, h)

        # 已走过的轨迹（黄）：相邻点跨度过大就断开，绝不让识别跳变留下
        # 横跨整张画面的长斜线（截图里那些放射状黄线就是这么来的）。
        tw = list(self.trail)
        for wa, wb in zip(tw, tw[1:]):
            if math.hypot(wb[0] - wa[0], wb[1] - wa[1]) > TRAIL_BREAK:
                continue
            a, b = p(*wa), p(*wb)
            if a and b:
                cv2.line(out, a, b, (0, 220, 255), 2, cv2.LINE_AA)

        # 人物：名字牌框（首选识别基准）+ 称号牌框 + 中心 + 脚底
        name = st.get("nameplate") or {}
        if name.get("ok") and name.get("box"):
            bx, by, bw, bh = name["box"]
            cv2.rectangle(out, (int(bx), int(by)),
                          (int(bx + bw), int(by + bh)), (0, 255, 120), 2)
            cv2.putText(out, f"NAME {name.get('conf', 0):.2f}",
                        (int(bx), max(30, int(by) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1,
                        cv2.LINE_AA)
            # 名字牌中心 -> 推算的人物中心，画一条引导线方便校准 name_dx/dy
            if name.get("center") and name.get("screen"):
                c = (int(name["center"][0]), int(name["center"][1]))
                m = (int(name["screen"][0]), int(name["screen"][1]))
                cv2.line(out, c, m, (0, 255, 120), 1, cv2.LINE_AA)
                cv2.drawMarker(out, m, (0, 255, 120), cv2.MARKER_TILTED_CROSS,
                               12, 1)
        plate = st.get("plate") or {}
        if plate.get("ok") and plate.get("box"):
            bx, by, bw, bh = plate["box"]
            cv2.rectangle(out, (int(bx), int(by)),
                          (int(bx + bw), int(by + bh)), (255, 255, 0), 1)
        _draw_mini_dot(out, st, frame)

        # 用户点图选的目标点（橙色十字）：和顶端默认目标区分开
        if self.goal:
            q = p(*self.goal)
            if q:
                cv2.drawMarker(out, q, (60, 130, 255), cv2.MARKER_TILTED_CROSS,
                               26, 2)
                cv2.putText(out, "GOAL", (q[0] + 12, q[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 130, 255), 2,
                            cv2.LINE_AA)

        # 连续路线在执行层是一步，展示层要展开成真实动作。连续同向 walk
        # 再合并成整段；A* 的内部网格节点不把画面涂满。
        display_steps, display_i = _route_display_plan(
            self.steps, self.step_i, _active_continuous_child(self))
        for k, _end, first, last, done in _route_display_spans(
                display_steps, display_i):
            route_points = (_fast_route_display_points(first)
                            if first.get("action") == "fast_route"
                            else [first["from"], last["to"]])
            screen_points = _map_route_points(route_points, p)
            if len(screen_points) < 2:
                continue
            b = screen_points[-1]
            col, thick = ((COLOR_DONE, 2) if done
                          else (COLOR_REACHABLE, 3))
            _draw_route_segments(out, screen_points, col, thick)
            if done:
                cv2.circle(out, b, 4, (60, 235, 95), -1)
            elif k > display_i:
                cv2.circle(out, b, 3, COLOR_NODE, -1)

        blocked = getattr(self, "route_blocked", None)
        if isinstance(blocked, dict):
            a, b = p(*blocked["from"]), p(*blocked["to"])
            if a and b:
                cv2.line(out, a, b, (15, 15, 15), 8, cv2.LINE_AA)
                cv2.line(out, a, b, COLOR_REST, 4, cv2.LINE_AA)
                cv2.drawMarker(out, b, COLOR_REST, cv2.MARKER_TILTED_CROSS,
                               20, 3, cv2.LINE_AA)
                cv2.putText(out, "不可达", (b[0] + 12, b[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            COLOR_REST, 2, cv2.LINE_AA)

        # 当前步：黄色粗线 + 箭头 + 醒目黄圈。目的点超出「跳跃可及范围」
        # 分两档：橙色 TIGHT = 只超线但在闸门裕量内（仍会尝试，失败自动
        # 纠错）；红色 OUT OF REACH = 连裕量也超出（执行前闸门会自动从
        # 当前位置重规划）。一眼区分「危险」和「必然失败」。
        if display_i < len(display_steps):
            s = display_steps[display_i]
            a, b = p(*s["from"]), p(*s["to"])
            col = COLOR_NEXT
            out_reach, need = False, None
            tight = False
            if feet and s["action"] == "jump":
                # 用「人物当前脚底 -> 目的点」的真实位移判断，而不是规划时的
                # from：人物可能已经偏离规划起点上百 px，那才是最真实的距离。
                # 峰值上限按跳法分：|dx|≤12 垂直跳用 jump_up，斜跳用
                # jump_up_dx（必然更低，贴着垂直上限的斜跳真机跳不上去）。
                ddx = s["to"][0] - feet[0]
                ddy = s["to"][1] - feet[1]
                # 与规划器同一份判据（含垂直跳豁免 min_up + 45° 姿态约束），
                # 判据不一致就会出现「规划器连了边、画面却标红跳不到」的错位。
                _, lim, _, bad_shape = _jump_limit_detail(self, ddx, ddy, s)
                out_reach = (lim < 0 or bad_shape
                             or abs(ddx) > lim + JUMP_REDO_MARGIN)
                tight = not out_reach and abs(ddx) > lim
                need = (ddx, ddy, lim, bad_shape)
                if out_reach:
                    col = (0, 0, 255)      # BGR 红
                elif tight:
                    col = (0, 150, 255)    # BGR 橙
            if a and b:
                route_points = _fast_route_display_points(s)
                screen_points = _map_route_points(route_points, p)
                if len(screen_points) >= 2:
                    _draw_route_segments(
                        out, screen_points, (0, 0, 0), 9, arrowed=True)
                    _draw_route_segments(
                        out, screen_points, col, 4, arrowed=True)
                    b = screen_points[-1]
            if b:
                cv2.circle(out, b, 15, col, 3)
                cv2.circle(out, b, 3, col, -1)
                label = ("OUT OF REACH " if out_reach
                         else ("TIGHT " if tight else "NEXT ")) \
                        + f"#{display_i + 1} {self._act_txt(s)}"
                cv2.putText(out, label, (b[0] + 18, b[1] - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
                cv2.putText(out, f"({s['to'][0]:.0f},{s['to'][1]:.0f})",
                            (b[0] + 18, b[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)
                if need:
                    # 余量 = 上限 - 需要的水平距离；负数就是差多少 px 才跳得到
                    mtxt = (f"  M={need[2] - abs(need[0]):+.0f}"
                            if need[2] >= 0 else "  IMPOSSIBLE")
                    if need[3]:
                        mtxt += "  SHAPE!"       # 陡斜跳：包络内但姿态做不出来
                    cv2.putText(out,
                                f"NEED dx={need[0]:.0f} dy={need[1]:.0f} "
                                f"LIM={need[2]:.0f}{mtxt}",
                                (b[0] + 18, b[1] + 21),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                                cv2.LINE_AA)
                # 落点离平台端点多远：规划器已按 land_inset 过滤，这里把
                # 「这一步落在平台内侧多少」显式标出来，方便核对稳不稳。
                li = s.get("land_inset")
                if li is not None and s["action"] in ("jump", "drop"):
                    edge = not s.get("land_safe", True)
                    cv2.putText(out,
                                f"LAND INSET {li:.0f}px"
                                + ("  EDGE!" if edge else "  OK"),
                                (b[0] + 18, b[1] + 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (0, 0, 255) if edge else (90, 235, 120), 1,
                                cv2.LINE_AA)

        if not encode:
            _draw_mini_dot(out, st, frame)
            return out
        return self._encode(out, width=1100, quality=82)

    # ---- 对外状态 -------------------------------------------------------
    def state(self, log_limit=40):
        try:
            log_limit = max(1, min(len(self.log), int(log_limit)))
        except (TypeError, ValueError):
            log_limit = 40
        with self.lock:
            route_steps, route_step_i = _route_display_plan(
                self.steps, self.step_i, _active_continuous_child(self))
            return {
                "available": True,
                "ok": self.nav is not None,
                "setup": dict(zip(("ready", "msg"), self.setup_ready())),
                "headless": HEADLESS,
                "mode": self.mode, "err": self.err,
                "sender": self.sender_desc,
                "admin": wincap.is_admin(),
                "calib": dict(self.calib),
                "sender_err": (getattr(self.sender, "err", "")
                               if self.sender is not None else ""),
                "cfg": ({**dict(self.cfg),
                         "hud_box_refined": (list(self.nav.mini._refined_box)
                                             if self.nav is not None
                                             and self.nav.mini._refined_box
                                             else None)}),
                "stab": {"on": bool(self.cfg.get("stab_on", True)),
                         "bad": bool(self.info.get("stab_bad")),
                         "hold": int(self.info.get("stab_hold", 0)),
                         "rejected": int(self.info.get("stab_rej", 0))},
                "nameplate": {"on": bool(self.cfg.get("name_on", True)),
                              "ok": bool(self.info.get("name_ok")),
                              "conf": self.info.get("name_conf"),
                              "ms": self.info.get("name_ms"),
                              "provider": bool(getattr(self, "char_provider", None))},
                "goal": list(self.goal) if self.goal else None,
                "auto_run": self.auto_run,
                "cruise": bool(self._cruise_active),
                "cruise_n": self._cruise_n,
                "speed": round(getattr(self.pilot, "speed", 0.0), 1),
                "cost": self.cost,
                "route": self.route,
                "route_preview": bool(getattr(self, "route_preview", False)),
                "route_reachable": getattr(self, "route_reachable", None),
                "route_blocked": getattr(self, "route_blocked", None),
                "settle": {"on": self.mode == "settling",
                           "remain": max(0.0, self.settle_until - time.monotonic()),
                           "stable": self.settle_stable,
                           "need": SETTLE_FRAMES,
                           "jitter": round(self.settle_jitter, 1),
                           "gap": self.cfg.get("step_gap", 0.45)},
                "steps": self.steps,
                "step_i": self.step_i,
                "route_steps": route_steps,
                "route_step_i": route_step_i,
                "reach": self._cur_reach(),
                "pilot_trace": list(getattr(self.pilot, "trace", [])),
                "pilot_trace_prev": list(getattr(self, "_pilot_trace_prev", [])),
                "frame_no": self.frame_no,
                "info": dict(self.info),
                "log": list(self.log)[-log_limit:],
                "trail": list(self.trail)[-60:],
            }


dbg = NavDebugger()


def reload_profile(cfg_file):
    global CFG_FILE
    CFG_FILE = cfg_file
    dbg.reload_profile(cfg_file)
_nav_stream_ensure_t = 0.0
_terrain_log_prev = None


def _hud_clean_region(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    pad = max(4, int(round(min(w, h) * 0.008)))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1), frame[y0:y1, x0:x1].copy()


def _detect_mini_dot_px(frame, st=None, hud_box=None):
    """在当前帧上直接找小地图黄点，返回全分辨率屏幕像素。

    这里不能复用 st["mini"]["dot"]：/stream 叠层拿到的 frame 可能比导航线程
    的 st 新一帧，直接画旧坐标会让紫圈落后黄点。也不能调用 nav.mini._player_dot，
    它会改 _prev_dot，影响真实定位。这里只做一次纯检测，不改任何定位状态。
    """
    nav = getattr(dbg, "nav", None)
    if frame is None or nav is None or nav.mini is None:
        return None
    if hud_box is not None:
        hud, box = hud_box
    else:
        hud, box, _, _ = nav.mini._hud_crop(frame, normalize=True)
    if hud is None or box is None:
        return None
    rmin, gmin, bmax, amin = getattr(nav.mini, "dot_thr", (230, 200, 110, 6))
    b, g, r = cv2.split(hud.astype(np.int16))

    def collect(mask, min_area, max_area, max_side):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        found = []
        for index in range(1, n):
            x, y, cw, ch, area = [int(v) for v in stats[index]]
            if (area < min_area or area > max_area
                    or cw > max_side or ch > max_side):
                continue
            ys, xs = np.nonzero(
                labels[y:y + ch, x:x + cw] == index)
            if not len(xs):
                continue
            gy, gx = ys + y, xs + x
            weights = np.maximum(
                np.minimum(r[gy, gx], g[gy, gx]) - b[gy, gx], 1)
            u = float(np.average(gx, weights=weights))
            v = float(np.average(gy, weights=weights))
            # 候选强度同时看黄色纯度和紧凑程度。地图里的米黄色石块面积
            # 可能更大，但 g-b 明显更低，不能只按面积选。
            color = float(np.average(weights))
            compact = float(area) / max(1, cw * ch)
            quality = (color * (1.0 + math.sqrt(area))
                       * (0.5 + 0.5 * compact))
            found.append((u, v, area, quality))
        return found

    # 正常玩家点先走定位线程同款的严格阈值。宽松阈值只作为兜底：
    # 否则黄点边缘容易和旁边的米黄色岩石连成一个连通域，质心被拉偏。
    strict = (
        (r > rmin) & (g > gmin) & (b < bmax)
    ).astype(np.uint8)
    cands = collect(strict, amin, 120, 20)
    if not cands:
        relaxed = (
            (r > max(120, rmin - 60))
            & (g > max(120, gmin - 60))
            & (b < min(170, bmax + 60))
            & ((g - b) > 55)
            & ((r - b) > 45)
        ).astype(np.uint8)
        cands = collect(relaxed, max(2, amin // 2), 400, 28)
    if not cands:
        return None
    prior = None
    if st is not None:
        dot = (st.get("mini") or {}).get("dot")
        if dot and len(dot) >= 2:
            # st.mini.dot 是归一化到 0..1 的坐标，而候选这里是 HUD 像素；
            # 之前直接混用单位，会拿 0..1 的旧点去和几十像素的候选比，
            # 导致紫圈经常锁到左上角的错误黄块。
            prior = (float(dot[0]) * hud.shape[1],
                     float(dot[1]) * hud.shape[0])
    if prior is not None:
        local = [c for c in cands
                 if math.hypot(c[0] - prior[0], c[1] - prior[1]) <= 32.0]
        if local:
            # 连续性作为评分项而不是硬锁：近处的小黄装饰可以暂时竞争，
            # 但附近出现明显更纯、更完整的玩家黄点时会立即恢复。
            best = max(local, key=lambda c: c[3] - 8.0 * math.hypot(
                c[0] - prior[0], c[1] - prior[1]))
        else:
            best = max(cands, key=lambda c: c[3])
    else:
        best = max(cands, key=lambda c: c[3])
    u, v = best[0], best[1]
    x0, y0, x1, y1 = [float(v) for v in box]
    fh, fw = frame.shape[:2]
    cx = x0 + u * (x1 - x0) / float(hud.shape[1])
    cy = y0 + v * (y1 - y0) / float(hud.shape[0])
    if not (0 <= cx < fw and 0 <= cy < fh):
        return None
    return (cx, cy)


def _mini_dot_px(frame, st):
    """兼容旧调用：在当前帧上直接找黄点，不依赖可能过期的 st 坐标。"""
    return _detect_mini_dot_px(frame, st)


def _mini_view_norm(frame, cam_M=None, mini=None, clip=True):
    nav = getattr(dbg, "nav", None)
    if nav is None:
        return None
    if mini is None:
        mini = getattr(nav.mini, "last", {}) or {}
    if cam_M is None:
        last_st = getattr(dbg, "_last_st", None) or {}
        # 实测相机优先：范围线必须和游戏画面同一套相机，不能用平滑视窗相机。
        cam_M = (dbg.info.get("cam_M") or last_st.get("view_M")
                 or mini.get("camera_M"))
    return minimap_view_norm(frame, nav.mini, mini, cam_M, clip=clip)


MINI_VIEW_STABLE_ALPHA = 0.35
MINI_VIEW_STABLE_HOLD = 0.00018
MINI_VIEW_STABLE_SNAP = 0.0030


def _stabilize_mini_view(previous, current):
    """稳定小地图上的紫色视窗框，不改动用于范围线的原始视窗数据。

    静止时相机模板仍会有亚像素级噪声；小于约 0.25 个客户区像素的
    波动直接保持。正常行走用自适应低通跟随，明显移动则立即贴合，
    避免为了去抖而让视窗框明显拖尾。
    """
    if (not isinstance(current, (list, tuple)) or len(current) != 4
            or not all(math.isfinite(float(v)) for v in current)):
        return None
    now = [float(v) for v in current]
    if (not isinstance(previous, (list, tuple)) or len(previous) != 4
            or not all(math.isfinite(float(v)) for v in previous)):
        return now
    old = [float(v) for v in previous]
    delta = max(abs(a - b) for a, b in zip(now, old))
    if delta <= MINI_VIEW_STABLE_HOLD:
        return old
    if delta >= MINI_VIEW_STABLE_SNAP:
        return now
    return [a + (b - a) * MINI_VIEW_STABLE_ALPHA
            for a, b in zip(old, now)]


def _draw_mini_dot(out, st, frame):
    """在小地图黄点外画紫色圈：可视化黄点检测的原始位置/精度。"""
    pos = _mini_dot_px(frame, st)
    if pos is None:
        return out
    cx, cy = pos
    cv2.circle(out, (int(round(cx)), int(round(cy))), 6, (255, 0, 255),
               2, cv2.LINE_AA)
    return out


def _draw_patch_boxes(out, cam):
    """把本帧全景配准实际使用的地形块画成小方框。

    矩形是定位器在当前帧里的屏幕坐标，不经过世界变换：定位失败时 M 为
    None，也要能直接看到这一帧选了哪些区域。绿框=参与最终共识，红框=
    匹配到但没被采纳，灰框=纹理不足或没出有效匹配。
    """
    boxes = cam.get("patch_boxes") or []
    for box in boxes:
        try:
            x, y, w, h = (int(round(float(v)))
                          for v in box.get("rect", ()))
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(out.shape[1] - 1, x + w), min(out.shape[0] - 1, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        conf = float(box.get("conf") or 0.0)
        color = ((0, 220, 100) if box.get("used")
                 else ((0, 90, 255) if conf > 0 else (130, 130, 130)))
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        label = f"P{box.get('id', '?')} {conf:.2f}"
        label_y = max(11, y0)
        cv2.rectangle(out, (x0, label_y - 11),
                      (min(x1, x0 + 54), label_y), color, -1)
        cv2.putText(out, label, (x0 + 2, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1,
                    cv2.LINE_AA)
    return out


def _draw_goal_arrow(out, q):
    """长按定位后，在主预览上画一个指向目标点的橙色箭头标记。"""
    x, y = int(q[0]), int(q[1])
    tip = (x, y - 5)
    tail = (x, y - 56)
    cv2.arrowedLine(out, tail, tip, (0, 0, 0), 9, cv2.LINE_AA,
                    tipLength=0.28)
    cv2.arrowedLine(out, tail, tip, (60, 130, 255), 5, cv2.LINE_AA,
                    tipLength=0.28)
    cv2.circle(out, (x, y), 8, (60, 130, 255), 2, cv2.LINE_AA)


def _active_continuous_child(owner):
    """返回 continuous_route 当前执行到第几个子动作；其他计划返回 None。"""
    pilot = getattr(owner, "pilot", None)
    step = getattr(pilot, "step", None) or {}
    if step.get("action") != "continuous_route":
        return None
    state = getattr(pilot, "_continuous_route_state", None) or {}
    try:
        return max(0, int(state.get("index", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _fast_route_display_points(step):
    """把连续快速路线展开成可读的地面、抓绳、爬绳和跨台路线。"""
    if str(step.get("action") or "") != "fast_route":
        return [step["from"], step["to"]]
    route = step.get("route") or {}
    try:
        ground_y = float(route["ground_y"])
        platform_y = float(route["platform_y"])
        approach_x = float(route["approach_x"])
        rope_x = float(route["rope_x"])
        start = [float(step["from"][0]), float(step["from"][1])]
        goal = [float(step["to"][0]), float(step["to"][1])]
    except (KeyError, TypeError, ValueError, IndexError):
        return [step["from"], step["to"]]

    # 抓绳时人物先从地面斜跳约 90px；之后沿同一根绳子爬到平台高度，
    # 最后从这里向左跨台到目标。画成这四段，避免把组合动作显示成瞬移。
    rope_attach_y = max(platform_y, ground_y - 90.0)
    points = [
        start,
        [approach_x, ground_y],
        [rope_x, rope_attach_y],
        [rope_x, platform_y],
        goal,
    ]
    compact = [points[0]]
    for point in points[1:]:
        if (abs(point[0] - compact[-1][0]) > 0.5
                or abs(point[1] - compact[-1][1]) > 0.5):
            compact.append(point)
    return compact


def _draw_route_segments(out, points, color, thickness, *, arrowed=False):
    """按给定颜色画一条显示路线；短到看不见的重复点直接跳过。"""
    for start, end in zip(points, points[1:]):
        a = (int(round(start[0])), int(round(start[1])))
        b = (int(round(end[0])), int(round(end[1])))
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 2:
            continue
        if arrowed:
            cv2.arrowedLine(out, a, b, color, thickness, cv2.LINE_AA,
                            tipLength=0.18)
        else:
            cv2.line(out, a, b, color, thickness, cv2.LINE_AA)


def _map_route_points(points, mapper):
    """把世界坐标路线映射成可直接交给 OpenCV 的整数屏幕坐标。"""
    mapped = []
    for point in points:
        q = mapper(point[0], point[1])
        if q:
            mapped.append((int(round(q[0])), int(round(q[1]))))
    return mapped


def _route_display_plan(steps, step_i=0, active_child=None):
    """把执行用 continuous_route 展开成给玩家看的逐动作路线。

    执行层仍保留一个外层动作，保证步间不松键。展示层必须展开子步骤，
    否则只画外层起终点会得到一条横穿整张地图的假直线，步骤列表也只剩
    一个 continuous_route。返回值中的 step_i 是展开后的当前动作下标。
    """
    source = list(steps or ())
    leaves = []
    active = None
    for outer_i, step in enumerate(source):
        action = step.get("action")
        children = (list(step.get("steps") or ())
                    if action == "continuous_route" else [step])
        if not children:
            children = [step]
        start = len(leaves)
        leaves.extend(children)
        if outer_i < int(step_i or 0):
            continue
        if outer_i == int(step_i or 0) and active is None:
            child_i = 0 if active_child is None else int(active_child)
            active = start + max(0, min(child_i, len(children)))
    if active is None:
        active = len(leaves)
    return leaves, active


def _route_display_spans(steps, step_i=0, active_child=None):
    """把视觉上连续的 walk 微步合并成一条线段。

    A* 仍保留 40px 左右的小步，执行时也靠这些节点逐帧闭环；但预览不应
    把每个内部网格节点都画成一段。相邻 walk 只要方向一致、首尾相接、
    斜率一致且完成状态相同，就合并成一条展示线。
    """
    steps, step_i = _route_display_plan(
        steps, step_i=step_i, active_child=active_child)
    i = 0
    n = len(steps)
    while i < n:
        first = steps[i]
        done = i < step_i
        if first.get("action") != "walk":
            yield i, i, first, first, done
            i += 1
            continue
        j = i
        base_dy = float(first["to"][1]) - float(first["from"][1])
        while j + 1 < n:
            cur = steps[j]
            nxt = steps[j + 1]
            if nxt.get("action") != "walk":
                break
            if (j + 1 < step_i) != done:
                break
            if int(cur.get("dir") or 0) != int(nxt.get("dir") or 0):
                break
            gap = math.hypot(
                float(nxt["from"][0]) - float(cur["to"][0]),
                float(nxt["from"][1]) - float(cur["to"][1]))
            if gap > 2.5:
                break
            next_dy = float(nxt["to"][1]) - float(nxt["from"][1])
            if abs(next_dy - base_dy) > 1.5:
                break
            j += 1
        yield i, j, first, steps[j], done
        i = j + 1


def _draw_route_preview(out, nav_dbg, overlay):
    """在主页预览上标出预规划路线和不可达区间。

    可达步骤用绿色，已经走完的步骤用暗绿；目标不可达时，从最远可达
    节点到点击目标的剩余区间用红色强调。
    """
    steps = list(getattr(nav_dbg, "steps", ()) or ())
    blocked = getattr(nav_dbg, "route_blocked", None)
    if (not steps and not blocked) or overlay is None:
        return out
    step_i = int(getattr(nav_dbg, "step_i", 0) or 0)
    active_child = _active_continuous_child(nav_dbg)
    for k, _end, first, last, done in _route_display_spans(
            steps, step_i, active_child):
        route_points = (_fast_route_display_points(first)
                        if first.get("action") == "fast_route"
                        else [first["from"], last["to"]])
        screen_points = _map_route_points(route_points, overlay._p)
        if len(screen_points) < 2:
            continue
        b = screen_points[-1]
        color = COLOR_DONE if done else COLOR_REACHABLE
        thick = 2 if done else 3
        _draw_route_segments(out, screen_points, (15, 15, 15), thick + 3)
        _draw_route_segments(out, screen_points, color, thick)
        if not done:
            cv2.circle(out, b, 3, COLOR_NODE, -1, cv2.LINE_AA)
            action = str(first.get("action") or "")
            if action and action != "walk":
                cv2.circle(out, b, 8, color, 2, cv2.LINE_AA)
                text = f"{action.upper()} #{k + 1}"
                cv2.putText(out, text, (b[0] + 11, b[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(out, text, (b[0] + 11, b[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            color, 1, cv2.LINE_AA)
    if isinstance(blocked, dict):
        a = overlay._p(blocked["from"][0], blocked["from"][1])
        b = overlay._p(blocked["to"][0], blocked["to"][1])
        if a and b:
            a = (int(round(a[0])), int(round(a[1])))
            b = (int(round(b[0])), int(round(b[1])))
            cv2.line(out, a, b, (15, 15, 15), 8, cv2.LINE_AA)
            cv2.line(out, a, b, COLOR_REST, 4, cv2.LINE_AA)
            cv2.drawMarker(out, b, COLOR_REST, cv2.MARKER_TILTED_CROSS,
                           20, 3, cv2.LINE_AA)
            cv2.putText(out, "不可达", (b[0] + 12, b[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, "不可达", (b[0] + 12, b[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        COLOR_REST, 2, cv2.LINE_AA)
    return out


def _draw_cam_view(out, locator=None):
    """把小地图推算的视窗（紫色框）映射到大地图画面上。"""
    ov = getattr(dbg, "ov", None)
    loc = locator or (ov.loc if ov is not None else None)
    if loc is None:
        return out
    try:
        matrix = loc.M
        if matrix is None:
            return out
        matrix = np.asarray(matrix, float)
        if matrix.size != 6:
            return out
        matrix = matrix.reshape(2, 3)
    except (TypeError, ValueError):
        return out
    M = matrix
    h, w = out.shape[:2]
    corners = ((0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h)))
    world = [(M[0, 0] * sx + M[0, 1] * sy + M[0, 2],
              M[1, 0] * sx + M[1, 1] * sy + M[1, 2]) for sx, sy in corners]
    pts = [loc.to_screen(wx, wy) for wx, wy in world]
    pts = [(int(round(p[0])), int(round(p[1])))
           for p in pts if p is not None]
    if len(pts) < 2:
        return out
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if x1 > x0 and y1 > y0:
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 2, cv2.LINE_AA)
    return out


def _draw_edge_zone(out, shape):
    """在地形层上画出地图边界 / 相机钳制边界，方便看边缘交界区。"""
    md = dbg.nav.md
    edge = float(dbg.cfg.get("mini_edge", 0.0)) if dbg.cfg.get("mini_edge_on") else 0.0
    p1 = dbg.ov._p(md.minx, md.miny)
    p2 = dbg.ov._p(md.minx + md.size[0], md.miny + md.size[1])
    if p1 and p2:
        cv2.rectangle(out, p1, p2, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(out, "MAP", (p1[0] + 4, p1[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1,
                    cv2.LINE_AA)
    h, w = shape[:2]
    p1 = dbg.ov._p(md.minx + edge, md.miny + edge)
    p2 = dbg.ov._p(md.minx + md.size[0] - edge,
                   md.miny + md.size[1] - edge)
    if p1 and p2:
        cv2.rectangle(out, p1, p2, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "EDGE", (p1[0] + 4, p1[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1,
                    cv2.LINE_AA)
    p1 = dbg.ov._p(md.minx + edge + w / 2.0,
                   md.miny + edge + h / 2.0)
    p2 = dbg.ov._p(md.minx + md.size[0] - edge - w / 2.0,
                   md.miny + md.size[1] - edge - h / 2.0)
    if p1 and p2:
        cv2.rectangle(out, p1, p2, (230, 60, 190), 2, cv2.LINE_AA)
        cv2.putText(out, "CENTER", (p1[0] + 4, p1[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 60, 190), 1,
                    cv2.LINE_AA)
    return out


def _nav_terrain_overlay_full(frame):
    """主页 /stream 用：只画地形/绳梯 + 人物标记，直接叠在调用方给的帧上。

    与 /navdbg 页那套 _render/_annotate（含路线箭头、跳跃标尺、轨迹）是
    两回事：主页的底层帧来自 YOLO 检测管线，寻路调试元素不进这一层。
    地形优先使用稳定定位矩阵；全景定位暂时丢失、但小地图已给出
    view_M 时，用视窗相机兜底投影，避免“地图已识别但整层消失”。
    有预规划路线时画出完整路线，并用亮黄箭头强调下一动作。
    """
    global _nav_stream_ensure_t, _terrain_log_prev
    try:
        dbg.mark_stream()
        if dbg._last_st is None:
            now = time.monotonic()
            if now - _nav_stream_ensure_t > 1.0:
                _nav_stream_ensure_t = now
                dbg.touch()
                dbg.ensure()
        with dbg.lock:
            st, feet = dbg._last_st, dbg._last_feet
            if st is None or dbg.ov is None:
                return frame
            mini = st.get("mini") or {}
            cam = st.get("cam") or {}
            pw = dbg._last_pw or st.get("player_world")
            if dbg.cfg.get("terrain_log_on"):
                screen_pw = (dbg.ov._p(pw[0], pw[1]) if pw else None)
                key = (cam.get("M"), mini.get("world"), pw, screen_pw,
                       cam.get("mode"), mini.get("ok"))
                log_this = key != _terrain_log_prev
                _terrain_log_prev = key
                if log_this:
                    dbg._log(
                    "[terrain] "
                    f"mode={cam.get('mode')} "
                    f"locked={cam.get('locked')} "
                    f"mini_ok={mini.get('ok')} "
                    f"conf={mini.get('conf')} "
                    f"dot={mini.get('dot')} "
                    f"mini_world={mini.get('world')} "
                    f"miniM={mini.get('camera_M')} "
                    f"ground={st.get('ground')} air={st.get('air')} "
                    f"M={cam.get('M')} "
                    f"locM={None if dbg.ov.loc.M is None else np.round(dbg.ov.loc.M, 3).tolist()} "
                    f"view={cam.get('view')} "
                    f"pw={pw} "
                    f"screen_pw={screen_pw} "
                    f"source={st.get('player_source')}")
            clean = None
            box = dbg.cfg.get("hud_box_manual")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                clean = _hud_clean_region(frame, box)
            overlay = dbg.ov
            if dbg.cfg.get("nav_enabled", False):
                if overlay.loc.M is None:
                    view_m = st.get("view_M")
                    if isinstance(view_m, (list, tuple)) and len(view_m) >= 2:
                        fallback_m = np.array(
                            [[1.0, 0.0, float(view_m[0])],
                             [0.0, 1.0, float(view_m[1])]], dtype=float)
                        fallback_loc = StableLocator(dbg.nav.loc)
                        fallback_loc.set_M(fallback_m)
                        overlay = Overlay(fallback_loc)
                out = overlay.draw(frame, geo=None, show_path=False,
                                   alpha=1.0)
            else:
                out = frame.copy()
            _draw_cam_view(out, overlay.loc)
            if clean:
                (x0, y0, x1, y1), pixels = clean
                out[y0:y1, x0:x1] = pixels
            _draw_route_preview(out, dbg, overlay)
            active = bool(dbg.auto_run or dbg.mode in ("running", "settling"))
            display_steps, display_i = _route_display_plan(
                dbg.steps, dbg.step_i, _active_continuous_child(dbg))
            if active and 0 <= display_i < len(display_steps):
                step = display_steps[display_i]
                a = overlay._p(step["from"][0], step["from"][1])
                b = overlay._p(step["to"][0], step["to"][1])
                if a and b:
                    color = (0, 210, 255)
                    route_points = _fast_route_display_points(step)
                    screen_points = _map_route_points(
                        route_points, overlay._p)
                    if len(screen_points) >= 2:
                        _draw_route_segments(
                            out, screen_points, (0, 0, 0), 8, arrowed=True)
                        _draw_route_segments(
                            out, screen_points, color, 3, arrowed=True)
                        b = screen_points[-1]
                    cv2.circle(out, b, 12, color, 2, cv2.LINE_AA)
                    label = (f"NEXT #{display_i + 1} "
                             f"{NavDebugger._act_txt(step)}")
                    cv2.putText(out, label, (b[0] + 16, b[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(out, label, (b[0] + 16, b[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                color, 2, cv2.LINE_AA)
            _draw_mini_dot(out, st, frame)
            goal = getattr(dbg, "goal", None)
            if goal:
                q = overlay._p(goal[0], goal[1])
                if q:
                    _draw_goal_arrow(out, q)
            return out
    except Exception as e:                                   # noqa: BLE001
        try:
            dbg._log(f"[terrain overlay] {type(e).__name__}: {e}")
        except Exception:                                    # noqa: BLE001
            pass
        return frame


# /stream 每帧都要叠地形层；完整重画会随导航状态 30Hz 重算地图可见段、坐标变换
# 和所有标注。这里把「画出来的像素」缓存 100ms，期间只把缓存图层贴到新帧上。
_NAV_OVERLAY_REFRESH = 0.10
_nav_overlay_cache = {}


def nav_terrain_overlay(frame):
    cfg = dbg.cfg
    # 寻路开关关掉时，/stream?nav=1 不应该继续走完整标注管线。
    if not cfg.get("nav_enabled", False):
        return frame
    dbg.mark_stream()
    box = cfg.get("hud_box_manual")
    with dbg.lock:
        active = bool(dbg.auto_run or dbg.mode in ("running", "settling"))
        step_i = int(dbg.step_i)
        route_child = _active_continuous_child(dbg)
        goal = getattr(dbg, "goal", None)
        steps = list(getattr(dbg, "steps", ()) or ())
        route_key = tuple(
            (s.get("action"), round(float(s["from"][0]), 1),
             round(float(s["from"][1]), 1), round(float(s["to"][0]), 1),
             round(float(s["to"][1]), 1)) for s in steps)
        blocked = getattr(dbg, "route_blocked", None)
        blocked_key = None
        if isinstance(blocked, dict):
            blocked_key = (
                round(float(blocked["from"][0]), 1),
                round(float(blocked["from"][1]), 1),
                round(float(blocked["to"][0]), 1),
                round(float(blocked["to"][1]), 1),
            )
        route_state = (bool(getattr(dbg, "route_preview", False)),
                       getattr(dbg, "route_reachable", None), blocked_key)
        loc_m = dbg.ov.loc.M if dbg.ov is not None else None
        if loc_m is not None:
            loc_m_key = (round(float(loc_m[0, 2]), 1),
                         round(float(loc_m[1, 2]), 1))
        else:
            st = dbg._last_st or {}
            view_m = st.get("view_M")
            loc_m_key = (tuple(round(float(v), 1) for v in view_m[:2])
                         if isinstance(view_m, (list, tuple))
                         and len(view_m) >= 2 else None)
    key = (frame.shape, id(dbg.ov), id(getattr(dbg, "nav", None)),
           bool(cfg.get("nav_enabled", False)),
           active, step_i, route_child, route_key, route_state, loc_m_key,
           (round(float(goal[0]), 1), round(float(goal[1]), 1))
           if goal else None,
           tuple(box) if isinstance(box, (list, tuple)) else None)
    now = time.monotonic()
    cached = _nav_overlay_cache.get(key)
    if cached is None or now - cached["t"] >= _NAV_OVERLAY_REFRESH:
        layer = _nav_terrain_overlay_full(np.zeros_like(frame))
        mask = np.any(layer != 0, axis=2)
        cached = {"layer": layer.copy(), "mask": mask, "t": now}
        _nav_overlay_cache.clear()
        _nav_overlay_cache[key] = cached
    out = frame.copy()
    out[cached["mask"]] = cached["layer"][cached["mask"]]
    return out



async def _body(request):
    try:
        return await request.json()
    except Exception:                                        # noqa: BLE001
        return {}


def _state_camera_matrix(st):
    """Prefer the stable camera, then minimap-derived view/rough cameras."""
    if not isinstance(st, dict):
        return None
    cam = st.get("cam") or {}
    mini = st.get("mini") or {}
    raw = cam.get("M") or st.get("view_M") or mini.get("camera_M")
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.size == 2:
        return np.array([[1.0, 0.0, float(arr.ravel()[0])],
                         [0.0, 1.0, float(arr.ravel()[1])]], dtype=float)
    if arr.size == 6:
        return arr.reshape(2, 3)
    return None


def _state_screen_to_world(st, sx, sy):
    matrix = _state_camera_matrix(st)
    if matrix is None:
        return None
    return (matrix[0, 0] * sx + matrix[0, 1] * sy + matrix[0, 2],
            matrix[1, 0] * sx + matrix[1, 1] * sy + matrix[1, 2])


@router.get("/navdbg", response_class=HTMLResponse)
async def page():
    dbg.touch()
    dbg.mark_page()
    try:
        html = PAGE.read_text(encoding="utf-8")
    except OSError:
        return HTMLResponse("<h1>navdbg.html 不见了</h1>", status_code=500)
    return HTMLResponse(html, headers={"Cache-Control": "no-store, max-age=0"})


@router.get("/api/navdbg/state")
async def state(log_limit: int = 40):
    dbg.touch()
    if dbg.cfg.get("nav_enabled", False):
        dbg.mark_page()
        dbg.ensure()
    return JSONResponse(dbg.state(log_limit=log_limit))


@router.get("/api/navdbg/frame")
async def frame(request: Request):
    dbg.touch()
    dbg.mark_page()
    if not dbg.ensure():
        return Response(b"", media_type="image/jpeg")
    if request.query_params.get("raw") == "1":
        with dbg.lock:
            frame = dbg.grabber.snapshot()
        if frame is None:
            return Response(b"", media_type="image/jpeg")
        jpg = dbg._encode(frame, width=None, quality=82)
        return Response(content=jpg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store, max-age=0"})
    with dbg.lock:
        jpg = dbg.frame_jpg
    if not jpg:
        if not dbg.cfg.get("show_frame", True) \
                and not dbg.cfg.get("show_annot", True):
            # 画面和标注都关了：不给帧（前端此时也不该再拉），204 直接结束
            # 请求，绝不在这里偷偷画（那会把省下的 CPU 又吃回去）
            return Response(status_code=204,
                            headers={"Cache-Control": "no-store"})
        # 后台线程还没画第一帧（或 headless）：同步画一张，别让页面一直空着。
        # 与后台线程共用 nav/ov，必须在同一把锁里跑。
        with dbg.lock:
            try:
                raw = dbg.grabber.snapshot()
                if raw is not None:
                    st = dbg.nav.update(raw)
                    pw, _, _ = dbg._stabilize(st)
                    feet = dbg._feet_for(pw, st.get("player_source"))
                    jpg = dbg._render(raw, st, feet)
            except Exception:                                # noqa: BLE001
                jpg = b""
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store, max-age=0",
                             "X-Frame-No": str(dbg.frame_no)})


@router.get("/api/navdbg/hud_mini")
async def hud_mini():
    """当前帧里手动框选区域的 HUD 裁剪（192px，前端实时预览用）。

    只读最新帧缓存、复用 nav.mini 已有的手动框选，不额外跑检测：
    这里是调试可视化，不能反过来抢主循环的 CPU。
    """
    dbg.touch()
    if not dbg.ensure():
        return Response(b"", media_type="image/jpeg")
    with dbg.lock:
        frame = dbg.grabber.snapshot()
        if frame is None:
            return Response(b"", media_type="image/jpeg")
        try:
            crop, _, _, _ = dbg.nav.mini._hud_crop(frame, normalize=False)
        except Exception:                                    # noqa: BLE001
            return Response(b"", media_type="image/jpeg")
    if crop is None:
        return Response(b"", media_type="image/jpeg")
    dot = dbg.nav.mini._player_dot(crop)
    if dot:
        cx, cy, _ = dot
        if 0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]:
            cv2.circle(crop, (int(round(cx)), int(round(cy))), 12,
                       (255, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(crop, (int(round(cx)), int(round(cy))), 2,
                       (255, 0, 255), -1, cv2.LINE_AA)
    thumb = crop
    h, w = thumb.shape[:2]
    if w > 192:
        thumb = cv2.resize(thumb, (192, int(h * 192 / w)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb,
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    jpg = buf.tobytes() if ok else b""
    if not jpg:
        return Response(b"", media_type="image/jpeg")
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store, max-age=0"})


@router.get("/api/navdbg/mini_dot")
async def mini_dot():
    """主页绿色框遮罩层用：实时返回小地图黄点归一化坐标。"""
    dbg.touch()
    dbg.mark_page()
    if not dbg.ensure():
        return JSONResponse({"ok": False})
    with dbg.lock:
        frame = dbg.grabber.snapshot()
        if frame is None:
            return JSONResponse({"ok": False})
        fh, fw = frame.shape[:2]
        frame_size = [int(fw), int(fh)]
        view = view_full = view_prev = None
        try:
            hud, box, _, _ = dbg.nav.mini._hud_crop(frame, normalize=True)
            pos = _detect_mini_dot_px(
                frame, getattr(dbg, "_last_st", None),
                hud_box=(hud, box))
            raw_view = _mini_view_norm(frame)
            previous = getattr(dbg, "_mini_view_stable", None)
            view = _stabilize_mini_view(previous, raw_view)
            dbg._mini_view_stable = view
            view_prev = previous
            # 范围线必须继续用实测相机，不能跟着紫框一起做显示平滑。
            view_full = _mini_view_norm(frame, clip=False)
            if view_full is None and pos:
                # 导航定位暂不可用时，仍用当前帧黄点和人物屏幕 X 推视野。
                # 不能把上次坏掉的 match_hud 或“人物永远在 48.5%”的粗模型
                # 暴露给主页，否则右侧范围线会投影到人物身上。
                anchor_x = None
                provider = getattr(dbg, "char_provider", None)
                if provider is not None:
                    try:
                        person = provider() or {}
                        if person.get("fresh") and person.get("screen"):
                            anchor_x = float(person["screen"][0])
                    except (TypeError, ValueError, IndexError):
                        anchor_x = None
                from nav.minilocator import minimap_view_from_dot_px

                fallback = minimap_view_from_dot_px(
                    frame, getattr(dbg.nav, "mini", None), pos,
                    anchor_x=anchor_x)
                if fallback:
                    view_full = [float(v) for v in fallback]
                    if view is None:
                        view = view_full
        except Exception:
            return JSONResponse({"ok": False, "view": view,
                                 "view_full": view_full,
                                 "frame_size": frame_size})
    if not pos:
        nav = dbg.nav
        age = (time.perf_counter() - nav._view_t) if nav._view_t else 0.0
        return JSONResponse({"ok": False, "view": view, "view_prev": view_prev,
                             "view_full": view_full,
                             "frame_size": frame_size,
                             "view_age": round(age, 4), "view_dt": round(nav._view_dt, 4)})
    nav = dbg.nav
    age = (time.perf_counter() - nav._view_t) if nav._view_t else 0.0
    # 黄叉和范围虚线都必须用同一帧的「黄点世界坐标」和「实测相机」。
    # view_full 因此保留原始视窗投影；view 只给小地图紫框显示，
    # 已单独做过轻微去抖，不影响定位、范围线或黄叉。
    info = dbg.info or {}
    world = info.get("mini_world")
    cam_M = info.get("cam_M")
    if not (world and cam_M):
        last_st = getattr(dbg, "_last_st", None) or {}
        st_mini = last_st.get("mini") or {}
        world = st_mini.get("world")
        cam_M = last_st.get("view_M")
    mini = (nav.last or {}).get("mini") or {}
    if not (world and cam_M):
        world = mini.get("world")
        cam_M = mini.get("camera_M")
    return JSONResponse({"ok": True,
                         "dot": [round(pos[0] / fw, 4), round(pos[1] / fh, 4)],
                         "world": world,
                         "cam_M": cam_M,
                        "win": mini.get("win"),
                        "canvas": [nav.mini.cw, nav.mini.ch],
                        "hud_box": box,
                        "view": view,
                        "view_full": view_full,
                        "frame_size": frame_size,
                        "view_prev": view_prev,
                        "view_age": round(age, 4),
                        "view_dt": round(nav._view_dt, 4)})


@router.post("/api/navdbg/config")
async def config(request: Request):
    dbg.touch()
    d = await _body(request)
    with dbg.lock:
        # step_len / climb_cost 改了要重建图；walk_lead/step_gap 是执行层，下一步即生效
        keys = ("jump_up", "jump_up_dx", "jump_dx", "double_jump_dx",
                "double_jump", "jump_air_speed",
                "jump_airtime", "jump_min_up",
                "land_inset", "step_len", "climb_cost", "jump_safety",
                "rope_jump_dx", "rope_anchor", "drop_dx", "drop_through",
                "jump_shape", "takeoff_inset")
        old = {k: dbg.cfg[k] for k in keys}
        floats = ("anchor_dy", "mini_anchor_dy",
                  "jump_up", "jump_up_dx", "jump_dx", "double_jump_dx",
                  "jump_air_speed", "jump_airtime", "jump_lead_trim",
                  "jump_gravity", "jump_takeoff_vy", "walk_speed",
                  "jump_min_up",
                  "land_inset", "step_len", "walk_lead", "jump_lead",
                  "climb_cost", "step_gap", "name_dx", "name_dy",
                  "rope_jump_dx", "speed_brake", "drop_dx", "jump_safety",
                  "jump_align", "edge_slow", "takeoff_inset",
                  "mini_jump", "mini_edge", "stab_player_jump", "stab_cam_jump",
                  "stab_switch_frames", "stab_cand_tol", "stab_ema",
              "cam_dead_zone", "cam_dx", "cam_dy")
        floats = floats + ("locate_patches",)
        for k in floats + CFG_STRS + CFG_BOOLS:
            if k in d:
                if k in floats:
                    dbg.cfg[k] = float(d[k])
                elif k in CFG_BOOLS:
                    new = bool(d[k])
                    if k == "stab_on" and new != dbg.cfg.get(k, True) \
                            and dbg.stab is not None:
                        dbg.stab.reset()   # 开关切换才重建基准，别沿用旧平滑值
                    dbg.cfg[k] = new
                else:
                    dbg.cfg[k] = str(d[k])
        if "input" in d:
            # 从此以后 none 是用户显式选择，不再被旧版默认值迁移覆盖。
            dbg.cfg["input_choice_v2"] = True
        if not dbg.cfg.get("nav_enabled", False):
            if dbg.mode in ("running", "settling"):
                dbg._halt("寻路开关关闭")
            dbg.auto_run = False
        if dbg.cfg["input"] not in ("global", "none", "hid", "soft", "auto"):
            dbg.cfg["input"] = "none"
        # 误输入（0 / 负数 / 9999）会把图建成不可达，夹到合理区间再重建
        _clamp_cfg(dbg.cfg)
        # 名字牌偏移/开关实时生效，不必重建定位器
        if dbg.nav is not None:
            dbg.nav.use_nameplate = bool(dbg.cfg["name_on"])
            dbg.nav.set_name_offset(dbg.cfg["name_dx"], dbg.cfg["name_dy"])
            dbg.nav.anchor_dy = float(dbg.cfg.get(
                "mini_anchor_dy", dbg.cfg["anchor_dy"]))
            dbg.nav.mini_jump_max = (dbg.cfg["mini_jump"]
                                     if dbg.cfg["stab_limits_on"]
                                     else float("inf"))
            dbg.nav.mini_edge_on = bool(dbg.cfg["mini_edge_on"])
            dbg.nav.mini_edge = float(dbg.cfg["mini_edge"])
            dbg.nav.cam_dx = float(dbg.cfg["cam_dx"])
            dbg.nav.cam_dy = float(dbg.cfg["cam_dy"])
            dbg.nav.set_patch_count(dbg.cfg["locate_patches"])
        if dbg.stab is not None:
            _sync_stab(dbg.stab, dbg.cfg)
        rebuild = any(abs(dbg.cfg[k] - old[k]) > 1e-6 for k in keys)
        if rebuild and dbg.nav is not None:
            dbg.graph = NavGraph(dbg.nav.md,
                                 jump_up=dbg.cfg["jump_up"],
                                 jump_up_dx=dbg.cfg["jump_up_dx"],
                                 jump_dx=dbg.cfg["jump_dx"],
                                 jump_air_speed=dbg.cfg["jump_air_speed"],
                                 jump_airtime=dbg.cfg["jump_airtime"],
                                 double_jump=dbg.cfg["double_jump"],
                                 double_jump_dx=dbg.cfg["double_jump_dx"],
                                 jump_min_up=dbg.cfg["jump_min_up"],
                                 land_inset=dbg.cfg["land_inset"],
                                 step_len=dbg.cfg["step_len"],
                                 climb_cost=dbg.cfg["climb_cost"],
                                 rope_jump_dx=dbg.cfg["rope_jump_dx"],
                                 rope_anchor=dbg.cfg["rope_anchor"],
                                 drop_dx=(dbg.cfg["drop_dx"] or None),
                                 drop_through=dbg.cfg["drop_through"],
                                 jump_safety=dbg.cfg["jump_safety"],
                                 takeoff_inset=dbg.cfg["takeoff_inset"],
                                 jump_shape=dbg.cfg["jump_shape"])
            dbg._log(f"跳跃/落点/格长/绳价改为 up={dbg.cfg['jump_up']} "
                     f"up_dx={dbg.cfg['jump_up_dx']} "
                     f"dx={dbg.cfg['jump_dx']} min_up={dbg.cfg['jump_min_up']} "
                     f"inset={dbg.cfg['land_inset']} "
                     f"len={dbg.cfg['step_len']} "
                     f"climb={dbg.cfg['climb_cost']} "
                     f"rjump={dbg.cfg['rope_jump_dx']} "
                     f"drop_dx={dbg.cfg['drop_dx']} "
                     f"thru={'开' if dbg.cfg['drop_through'] else '关'} "
                     f"tinset={dbg.cfg['takeoff_inset']:g} "
                     f"45°={'开' if dbg.cfg['jump_shape'] else '关'}，重建导航图")
            dbg.replan()   # 立刻重规划：旧路径是按旧约束连的边，留着会骗人
        dbg._log(f"参数已应用：出口={dbg.cfg['input']} "
                 f"anchor={dbg.cfg['anchor_dy']} up={dbg.cfg['jump_up']} "
                 f"dx={dbg.cfg['jump_dx']} minup={dbg.cfg['jump_min_up']} "
                 f"inset={dbg.cfg['land_inset']} len={dbg.cfg['step_len']} "
                 f"lead={dbg.cfg['walk_lead']} "
                 f"jlead={dbg.cfg['jump_lead']} "
                 f"jalign={dbg.cfg.get('jump_align', 0):g} "
                 f"eslow={dbg.cfg.get('edge_slow', 0):g} "
                 f"tinset={dbg.cfg.get('takeoff_inset', 0):g} "
                 f"配准={int(dbg.cfg['locate_patches'])}块 "
                 f"名字牌={'开' if dbg.cfg['name_on'] else '关'} "
                 f"防抖={'开' if dbg.cfg.get('stab_on', True) else '关'}")
        # 每次应用参数都落盘：服务重启 / 电脑重启都不用重调（原子写）
        try:
            _save_cfg(dbg._cfg_file, dbg.cfg)
        except OSError as e:                              # noqa: BLE001
            dbg._log(f"参数保存失败（下次重启会回到默认值）：{e}")
    return JSONResponse({"ok": True, "cfg": dict(dbg.cfg)})


@router.post("/api/navdbg/replan")
async def replan():
    dbg.touch()
    ok = dbg.replan()
    return JSONResponse({"ok": ok, "err": dbg.err, "state": dbg.state()})


@router.post("/api/navdbg/goal")
async def set_goal(request: Request):
    """点图选目标：页面传来预览图坐标和 image_width，换算成世界坐标。

    y 会尽量吸附到脚下最近的地面上（找不到就用点击原值，A* 的 nearest
    还会再吸附一次）。auto=true 时设置成功立刻开始自动寻路；返回 err 带不可达诊断。
    """
    dbg.touch()
    d = await _body(request)
    want_auto = bool(d.get("auto"))
    # 新目标先抢占旧路线：即使后续定位刷新失败或目标坐标无效，也不能让
    # 旧路线继续按键跑下去。状态修改和释放输入都在同一把锁内完成；新目标
    # 验证通过后再从人物实际位置启动，整个服务同一时刻只执行一条路线。
    with dbg.lock:
        dbg.auto_run = False
        dbg._auto_next = False
        dbg.settle_until = 0.0
        dbg.settle_deadline = 0.0
        dbg._settle_step = None
        dbg._still_n = 0
        dbg._halt("")
    if want_auto:
        fresh, msg = await asyncio.to_thread(dbg.refresh_localization)
        if not fresh:
            return JSONResponse({"ok": False, "err": msg,
                                 "state": dbg.state()})
    with dbg.lock:
        if not dbg.ensure():
            return JSONResponse({"ok": False, "err": "定位器没起来"})
        try:
            source_w = float(d.get("image_width") or 1100)
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "err": "预览图宽度不是数字"})
        if source_w <= 0:
            return JSONResponse({"ok": False, "err": "预览图宽度无效"})
        if d.get("mini_x") is not None and d.get("mini_y") is not None:
            try:
                mini_x, mini_y = float(d["mini_x"]), float(d["mini_y"])
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "err": "小地图坐标不是数字"})
            wpt = _goal_world_from_minimap(dbg, mini_x, mini_y)
            if wpt is None:
                return JSONResponse({
                    "ok": False, "err": "小地图定位尚未就绪，请刷新后重试",
                    "state": dbg.state(),
                })
            wx, wy = float(wpt[0]), float(wpt[1])
        elif d.get("world_x") is not None and d.get("world_y") is not None:
            try:
                wx, wy = float(d["world_x"]), float(d["world_y"])
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "err": "世界坐标不是数字"})
        else:
            try:
                x = float(d.get("x"))
                y = float(d.get("y"))
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "err": "坐标不是数字"})
            # 预览图可能按显示宽度缩放，等比换算回全分辨率帧坐标（x/y 同一系数）
            k = dbg._frame_w / source_w
            wpt = (dbg.ov.loc.to_world(x * k, y * k)
                   if dbg.ov is not None else None)
            if wpt is None:
                wpt = _state_screen_to_world(dbg._last_st, x * k, y * k)
            if wpt is None:
                return JSONResponse({"ok": False,
                                     "err": "相机还没就绪（定位丢失），先等画面出现再点"})
            wx, wy = float(wpt[0]), float(wpt[1])
        snapped = snap_goal_downward(dbg.nav.md, wx, wy,
                                     climb_tol=24.0,
                                     ground_x_tol=GROUND_X_TOL,
                                     fallback_x_tol=GOAL_SNAP_X_TOL,
                                     ground_y_tol=GOAL_SNAP_Y_TOL)
        if snapped is None:
            dbg._log(
                f"目标点击未命中：世界坐标 ({wx:.1f},{wy:.1f})，"
                + (f"小地图 ({float(d['mini_x']):.4f},{float(d['mini_y']):.4f})"
                   if d.get("mini_x") is not None
                   and d.get("mini_y") is not None else "使用世界坐标")
            )
            return JSONResponse({"ok": False,
                                 "err": "点击位置下方没有地面、绳子或梯子",
                                 "click_world": [round(wx, 1), round(wy, 1)],
                                 "state": dbg.state()})
        wx, wy, goal_kind = snapped
        dbg.goal = (wx, wy)
        dbg._goal_snap_kind = goal_kind
        dbg._log(f"目标设为 ({dbg.goal[0]:.0f},{dbg.goal[1]:.0f})"
                 + f"（向下吸附到{ {'ground':'地面','rope':'绳子','ladder':'梯子'}[goal_kind] }）")
        cfg = getattr(dbg, "cfg", None)
        if want_auto and isinstance(cfg, dict) and not cfg.get("nav_enabled", False):
            # 显式提交自动寻路目标就应开始执行；手机导航页没有桌面开关，
            # 不能因为开关默认关闭而只留下目标却提示“寻路已关闭”。
            cfg["nav_enabled"] = True
            dbg._log("自动寻路：已开启寻路开关")
            cfg_file = getattr(dbg, "_cfg_file", None)
            if cfg_file is not None:
                try:
                    _save_cfg(cfg_file, cfg)
                except OSError as e:                       # noqa: BLE001
                    dbg._log(f"寻路开关保存失败：{e}")
    if want_auto:
        ok, msg = await asyncio.to_thread(dbg.start_auto, refresh=False)
    else:
        ok = dbg.replan(preview=True)
        msg = dbg.err
    return JSONResponse({"ok": ok, "err": "" if ok else msg,
                         "reachable": bool(ok),
                         "msg": msg, "goal": list(dbg.goal),
                         "goal_kind": getattr(dbg, "_goal_snap_kind", ""),
                         "state": dbg.state()})


@router.post("/api/navdbg/goal_top")
async def goal_top():
    """目标恢复为默认的地图顶端。"""
    dbg.touch()
    with dbg.lock:
        if not dbg.ensure():
            return JSONResponse({"ok": False, "err": "定位器没起来"})
        dbg.auto_run = False
        dbg._auto_next = False
        dbg.settle_until = 0.0
        dbg.settle_deadline = 0.0
        dbg._settle_step = None
        dbg._still_n = 0
        dbg._halt("")
        dbg.goal = dbg.graph.top_goal()
        dbg._log(f"目标恢复顶端 ({dbg.goal[0]:.0f},{dbg.goal[1]:.0f})")
    ok = dbg.replan()
    return JSONResponse({"ok": ok, "err": dbg.err, "goal": list(dbg.goal),
                         "state": dbg.state()})


@router.post("/api/navdbg/step")
async def step():
    dbg.auto_run = False     # 手动单步：取消自动模式
    ok, msg = dbg.step()
    return JSONResponse({"ok": ok, "msg": msg, "state": dbg.state()})


@router.post("/api/navdbg/auto")
async def auto():
    """自动寻路到目标：从当前步开始连续执行（失焦/卡住/换目标即停）。"""
    ok, msg = await asyncio.to_thread(dbg.start_auto)
    return JSONResponse({"ok": ok, "msg": msg, "state": dbg.state()})


@router.post("/api/navdbg/skip")
async def skip():
    dbg.touch()
    dbg.skip()
    return JSONResponse({"ok": True, "state": dbg.state()})


@router.post("/api/navdbg/stop")
async def stop():
    target_dbg = dbg
    target_dbg.touch()
    reason = "页面上点了急停"
    # 先走无锁快路径：置取消信号并立刻发全键释放。后台 tick 可能正拿着
    # debugger 总锁做导航等待/规划，停止响应不能排在它后面。
    target_dbg._active_stop_reason = reason
    cancel = getattr(target_dbg, "_active_cancel", None)
    running = (getattr(target_dbg, "mode", "") in ("running", "settling")
               or bool(getattr(target_dbg, "auto_run", False)))
    if cancel is not None:
        cancel.set()
    elif running:
        cancel = threading.Event()
        cancel.set()
        target_dbg._active_cancel = cancel
        pilot = getattr(target_dbg, "pilot", None)
        if pilot is not None:
            pilot._cancel = cancel
    target_dbg._release_control_inputs_now()
    cfg = getattr(target_dbg, "cfg", None)
    # 急停后同时关闭「寻路 / 地形标注」总开关；不抢总锁，保持急停立即响应。
    if isinstance(cfg, dict):
        cfg["nav_enabled"] = False

    def finalize():
        with target_dbg.lock:
            target_dbg._halt(reason)
            target_dbg.auto_run = False
            target_dbg._auto_next = False
            target_dbg.settle_deadline = 0.0
            target_dbg.settle_until = 0.0
            target_dbg.err = ""
            info = getattr(target_dbg, "info", None)
            if isinstance(info, dict):
                previous = info.get("last_res")
                cancelled = (dict(previous)
                             if isinstance(previous, dict) else {})
                cancelled.update({"state": "cancelled",
                                  "why": "用户急停"})
                info["last_res"] = cancelled
            if isinstance(cfg, dict):
                cfg["nav_enabled"] = False
                cfg_file = getattr(target_dbg, "_cfg_file", None)
                if cfg_file is not None:
                    try:
                        _save_cfg(cfg_file, cfg)
                    except OSError as e:  # noqa: BLE001 急停状态不能被配置落盘失败挡住
                        log = getattr(target_dbg, "_log", None)
                        if callable(log):
                            log(f"急停后关闭寻路开关保存失败：{e}")

    threading.Thread(target=finalize, daemon=True,
                     name="navdbg-stop").start()
    # 取消信号和全键释放已经同步完成。状态清理不再阻塞 HTTP 响应，
    # 即使后台恰好在规划或定位，页面也不会卡在“停止中”。
    return JSONResponse({"ok": True, "pending": True})


@router.post("/api/navdbg/init")
async def init():
    dbg.touch()
    ready, msg = dbg.setup_ready()
    if not ready:
        return JSONResponse({"ok": False, "msg": msg, "state": dbg.state()})
    dbg.reset()
    return JSONResponse({"ok": True, "state": dbg.state()})


@router.get("/api/navdbg/maps")
async def navdbg_maps():
    """列出 mapdata 下已有导航数据的地图，供手动切换下拉框使用。"""
    maps = []
    root = navigation_root()
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not d.is_dir() or not (d / "annotations.json").is_file():
                continue
            name = ""
            try:
                name = json.loads(
                    (d / "annotations.json").read_text(encoding="utf-8")
                ).get("name", "")
            except Exception:                                 # noqa: BLE001
                pass
            maps.append({"id": d.name, "name": name})
    with dbg.lock:
        current = dbg.map_id
    return JSONResponse({"ok": True, "maps": maps, "current": current})


@router.post("/api/navdbg/map")
async def navdbg_set_map(request: Request):
    """手动指定当前地图：跳过 HUD 自动识别，直接重建定位器/标注。"""
    dbg.touch()
    d = await _body(request)
    with dbg.lock:
        ok, msg = dbg.set_map(d.get("map_id") or "")
    state = dbg.state() if ok else None
    return JSONResponse({"ok": bool(ok), "msg": msg, "state": state})


@router.post("/api/navdbg/clear_map")
async def navdbg_clear_map():
    """只清除当前地图匹配结果，保留手动框选以便直接重新匹配。"""
    dbg.touch()
    with dbg.lock:
        dbg.cfg["map_id"] = ""
        dbg.map_id = ""
        dbg._halt("删除地图匹配，等待重新匹配")
        dbg.nav = None
        dbg.graph = None
        dbg.ov = None
        dbg.stab = None
        dbg.steps = []
        dbg.ids = []
        dbg.step_i = 0
        dbg.route = None
        dbg.trail.clear()
        dbg._auto_plan_done = False
        dbg.goal = None
        dbg.err = "已删除地图匹配，请重新匹配"
        try:
            _save_cfg(dbg._cfg_file, dbg.cfg)
            msg = "已删除地图匹配；小地图区域保留，刷新后会重新匹配"
        except OSError as e:                                  # noqa: BLE001
            msg = f"已删除内存中的地图匹配，但保存失败：{e}"
    state = dbg.state()
    return JSONResponse({"ok": True, "msg": msg, "cfg": state.get("cfg")})



@router.post("/api/navdbg/hud_box")
async def navdbg_set_hud_box(request: Request):
    """手动写入小地图框选区域；box 为空表示清除。"""
    dbg.touch()
    d = await _body(request)
    box = d.get("box")
    src_frame = d.get("frame")
    frame = None
    frame_size = None
    if box is not None and dbg.grabber is not None:
        try:
            frame = dbg.grabber.snapshot()
            if frame is not None:
                frame_size = [frame.shape[1], frame.shape[0]]
        except Exception:                                  # noqa: BLE001
            frame = None
    if (box is not None and frame_size is not None
            and isinstance(src_frame, (list, tuple)) and len(src_frame) == 2):
        try:
            rw, rh = float(src_frame[0]), float(src_frame[1])
            w, h = frame_size
            if rw > 0 and rh > 0 and (abs(rw - w) >= 1 or abs(rh - h) >= 1):
                box = [int(round(float(v) * w / rw)) if i % 2 == 0
                       else int(round(float(v) * h / rh))
                       for i, v in enumerate(box)]
        except (TypeError, ValueError):
            pass
    msg = ""
    err = ""
    with dbg.lock:
        if box is None:
            ok, msg = dbg.clear_hud_box()
            state = dbg.state()
            return JSONResponse({"ok": ok, "msg": msg,
                                 "cfg": state.get("cfg")})
        else:
            try:
                x0, y0, x1, y1 = [int(v) for v in box]
                if x1 <= x0 or y1 <= y0:
                    raise ValueError
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "msg": "box 需要 [x0,y0,x1,y1]"})
            box = [x0, y0, x1, y1]
            dbg.cfg["hud_box_manual"] = box
            dbg.cfg["hud_box_frame"] = frame_size
            dbg.cfg["map_id"] = ""
            dbg.map_id = ""
            dbg._halt("刷新小地图，等待重新匹配")
            dbg.nav = None
            dbg.graph = None
            dbg.ov = None
            dbg.stab = None
            dbg.steps = []
            dbg.ids = []
            dbg.step_i = 0
            dbg.route = None
            dbg.trail.clear()
            dbg._auto_plan_done = False
            dbg.goal = None
            dbg.err = "已保存小地图区域，请重新匹配地图"
            msg = "已保存小地图区域，请重新匹配地图"
        try:
            _save_cfg(dbg._cfg_file, dbg.cfg)
        except OSError as e:
            err = f"小地图区域保存失败：{e}"
    state = dbg.state()
    return JSONResponse({"ok": not err, "msg": err or msg,
                         "cfg": state.get("cfg")})

@router.post("/api/navdbg/focus")
async def focus():
    dbg.touch()
    ok, msg = (dbg._bring() if dbg._bring else (False, "服务没注入窗口前置函数"))
    return JSONResponse({"ok": bool(ok), "msg": msg})


@router.post("/api/navdbg/calibrate")
async def calibrate():
    dbg.touch()
    ok, msg = dbg.calibrate()
    return JSONResponse({"ok": bool(ok), "msg": msg,
                         "calib": dict(dbg.calib)})
