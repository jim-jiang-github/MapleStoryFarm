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
  - 默认只读出口，页面里选了 hid/auto/soft 才发真键；
  - 只在游戏窗口前台发键，失焦立刻松键停机；
  - 页面 2.5s 没轮询（关了标签页/断网）立刻松键停机，不让角色一直跑；
  - 急停按钮 / 服务退出都补一次 release_all + HID 全零帧。
"""
from __future__ import annotations

import collections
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
from nav.navgraph import (jump_dx_limit, jump_up_for, jump_shape,    # noqa: E402
                          JUMP_MIN_UP, LAND_INSET, SAMPLE, CLIMB_COST)
from nav.pipeline import MINI_JUMP_MAX                               # noqa: E402
from nav.pilot import VERTICAL_JUMP_DX, JUMP_ARRIVE_X               # noqa: E402
from nav.stabilizer import (ViewStabilizer, StableLocator,          # noqa: E402
                            MAX_PLAYER_JUMP, MAX_CAM_JUMP,
                            SWITCH_FRAMES, CAND_TOL, EMA,
                            CAM_DEAD_ZONE)
from nav.hud import is_dark_transition                             # noqa: E402

MAP_ID = 102000000
TICK = 0.033                 # 30Hz：抓屏/定位/控制
HEARTBEAT_SEC = 2.5         # 页面多久没轮询就松键停机
TRAIL_MAX = 240
SETTLE_EPS = 6.0            # 步间校对：脚底坐标连续帧位移 < 这个才算站稳
SETTLE_FRAMES = 3           # 需要连续几帧稳定
SETTLE_MAX_WAIT = 2.5       # 步间校对最长等待（超出强制续跑，防卡死）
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
STUCK_RECOVER_MAX = 3       # 卡住/大幅跑偏后自动纠错的重试上限（原地无推进才累计）
STUCK_PROGRESS_DX = 40.0    # 距上次纠错起点位移超过此值 = 有推进，纠错计数清零
STEP_DEVIATION_MAX = 70.0   # 跳/爬/落实际落点偏离预期终点超过此值记一次纠错
JUMP_REDO_MARGIN = 6.0      # jump 步执行前可及性复核裕量：超出 LIM 这么多才
                            # 强制重规划（贴线跳留给 Pilot 去试，别误杀）
TRAIL_BREAK = 55.0          # 世界 px：轨迹相邻点超过此距离就断开，别画成放射状长线
# BGR（cv2 口径）：整条路线按步骤分色，当前步一眼可辨
COLOR_DONE = (45, 150, 70)      # 暗绿：已走完的步
COLOR_NEXT = (0, 235, 255)      # 亮黄：下一步线路 / 目的点
COLOR_REST = (0, 60, 255)       # 红：后续线路（与 Overlay.COLOR_PATH 一致）
COLOR_NODE = (200, 0, 200)      # 淡紫：后续步节点
PAGE = _WEBUI / "navdbg.html"
HEADLESS = os.environ.get("MAPLE_HEADLESS") == "1"
NO_ADMIN = os.environ.get("MAPLE_NO_ADMIN") == "1"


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
CFG_FLOATS = ("anchor_dy", "jump_up", "jump_up_dx", "jump_dx", "jump_min_up",
              "land_inset", "step_len", "walk_lead", "jump_lead",
              "climb_cost", "step_gap", "name_dx", "name_dy",
              "rope_jump_dx", "speed_brake", "drop_dx", "jump_safety",
              "jump_align", "edge_slow", "takeoff_inset",
              "mini_jump", "mini_edge", "stab_player_jump", "stab_cam_jump",
              "stab_switch_frames", "stab_cand_tol", "stab_ema",
              "cam_dead_zone", "cam_dx", "cam_dy")
CFG_BOOLS = ("stab_on", "name_on", "show_frame", "show_annot",
             "rope_anchor", "cruise", "drop_through", "jump_shape",
             "mini_edge_on",
             "stab_limits_on", "terrain_log_on", "nav_enabled")
CFG_BOOLS = CFG_BOOLS + ("use_mini_camera",)
CFG_BOOLS = CFG_BOOLS + ("model_cam",)
CFG_BOOLS = CFG_BOOLS + ("use_flow",)
CFG_BOOLS = CFG_BOOLS + ("fusion_enabled",)
CFG_STRS = ("input", "port", "map_id")


def _clamp_cfg(cfg):
    """误输入（0 / 负数 / 9999）会把图建成不可达，统一夹进合理区间。

    config 下发与从 json 恢复共用这一份，手改文件写崩也不会把图建死。
    """
    for k in ("jump_up", "jump_dx"):
        cfg[k] = min(400.0, max(10.0, float(cfg[k])))
    cfg["mini_edge"] = min(500.0, max(-500.0, float(cfg.get("mini_edge", 0.0))))
    for k in ("jump_min_up", "land_inset"):
        cfg[k] = min(200.0, max(0.0, float(cfg[k])))
    # 格长太大会让绳梯吸附/落点内缩找不到节点、太小会炸出几万节点；
    # 提前量不允许为负（负的等于延后松键，只会更过冲）。
    cfg["step_len"] = min(200.0, max(10.0, float(cfg["step_len"])))
    cfg["walk_lead"] = min(60.0, max(0.0, float(cfg["walk_lead"])))
    # 斜跳峰值上限：按住方向键的跳必然低于垂直跳（真机垂直 ~76px）。
    # 默认 58（≈0.75×垂直上限）：斜跳总落不上去就调小；明明能斜跳上去
    # 的台阶却提示不可达/绕路就调大。不许超过垂直上限。
    cfg["jump_up_dx"] = min(cfg["jump_up"],
                            max(10.0, float(cfg.get("jump_up_dx", 58.0))))
    # 斜跳上绳距离：离绳水平距离 ≤ 此值直接朝绳斜跳抓绳，不再走到绳子
    # 正下方对齐。0 = 旧行为（必须精确对齐）；太大（>跳距）会连出抓不到
    # 的边，夹到 160。
    cfg["rope_jump_dx"] = min(160.0, max(0.0,
                              float(cfg.get("rope_jump_dx", 100.0))))
    # 下落漂移（斜落）：drop_dx = 下落 120px 高度时按住方向键能漂移的水平
    # 距离（真机标定），上限随高度 sqrt 增长。0 = 旧行为（恒定 90px）。
    cfg["drop_dx"] = min(400.0, max(0.0, float(cfg.get("drop_dx", 90.0))))
    # 松键响应延迟：在线实测速度 v(px/s) × 该值(秒) = 自动提前松键量，
    # 抵消松键惯性过冲，不用再标 walk_lead。0 = 关闭；上限 0.30s。
    cfg["speed_brake"] = min(0.30, max(0.0,
                            float(cfg.get("speed_brake", 0.10))))
    # 跳跃空中提前松方向量：0 = 贴着目标才松（最容易冲过头），80 再大就
    # 基本没空中修正了。默认 JUMP_ARRIVE_X。
    cfg["jump_lead"] = min(80.0, max(0.0, float(cfg.get("jump_lead",
                                                        JUMP_ARRIVE_X))))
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
    if cfg.get("input") not in ("none", "hid", "soft", "vm", "auto"):
        cfg["input"] = "none"
    return _clamp_cfg(cfg)


def _load_saved(path):
    """读保存的参数；文件不存在 / 坏 json 一律当作没有（别让标定文件炸服务）。"""
    raw = jsonstore.read_json(path)
    return raw if isinstance(raw, dict) else {}


def _save_cfg(path, cfg):
    """原子写（见 infra/jsonstore.py），断电/并发也不会留半截 json。"""
    jsonstore.write_json(path, dict(cfg))


router = APIRouter()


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
        self.cfg = {"anchor_dy": 96.0, "jump_up": 78.0, "jump_up_dx": 58.0,
                    "jump_dx": 105.0,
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
                    "input": "none", "port": "", "stab_on": True,
                    "stab_limits_on": True,
                    "terrain_log_on": False,
                    "nav_enabled": True,
                    "use_mini_camera": False,
                    "model_cam": False,
                    "use_flow": True,
                    "fusion_enabled": False,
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
        self.frame_jpg = b""
        self._navdbg_page_t = 0.0     # 最近一次有 /navdbg 页面在看的时刻
        self._stream_nav_t = 0.0      # 最近一次 /stream 带 nav=1 来取标注的时刻
        self._last_grab_ts = 0.0      # 上次处理的抓屏帧时间戳（去重用）
        self.frame_no = 0
        self._frame_w = 1100.0       # 标注画布全分辨率宽（点图选目标的换算用）
        self.info = {}
        self.log = collections.deque(maxlen=600)
        self.trail = collections.deque(maxlen=TRAIL_MAX)
        self.last_beat = time.monotonic()
        self.thread = None
        self.stop_evt = threading.Event()
        self.calib_thread = None
        self.calib_stop_evt = threading.Event()
        self._prev_t = None
        self._auto_plan_done = False     # 首次定位成功时自动出一次计划
        self.map_id = MAP_ID             # 当前流水线用的地图
        self._last_anchor_replan = 0.0
        self._dark_frames = 0            # 换图黑屏过渡帧数
        self._last_render_t = 0.0        # 标注渲染节流（浏览器 200ms 拉一次）
        self._last_st = None             # 最近一次 nav.update 的状态，主页复用同一套标注逻辑
        self._last_pw = None             # 最近一次平滑后的玩家世界坐标
        self._last_feet = None
        self._last_localization_at = 0.0
        self.calib = {"running": False, "stage": "", "progress": "",
                      "results": {}}

    # ---- 由 server.py 注入，避免循环导入 ---------------------------------
    def bind(self, grabber, encode_fn, bring_fn=None, char_provider=None):
        self.grabber = grabber
        self._encode = encode_fn
        self._bring = bring_fn
        self.char_provider = char_provider
        self.teleport_callback = None

    # ---- 初始化（懒加载：第一次访问页面才建定位器/图/找窗口） ------------
    def _build_nav(self):
        self._last_localization_at = 0.0
        self.info.pop("localization", None)
        data_dir = ROOT / "mapdata" / str(self.map_id)
        if not (data_dir / "annotations.json").exists():
            self._log(f"地图 {self.map_id} 没有导航数据（{data_dir}），"
                      f"回退默认 {MAP_ID}；可用 /navdbg 页面继续导航")
            self.map_id = MAP_ID
        self.nav = NavPipeline(self.map_id, quiet=True,
                               name_dx=self.cfg["name_dx"],
                               name_dy=self.cfg["name_dy"],
                               use_nameplate=self.cfg["name_on"],
                               anchor_dy=self.cfg["anchor_dy"],
                               char_provider=getattr(self, "char_provider", None),
                               teleport_callback=getattr(self, "teleport_callback", None))
        self.nav.mini_jump_max = (self.cfg["mini_jump"]
                                  if self.cfg["stab_limits_on"]
                                  else float("inf"))
        self.nav.mini_edge_on = bool(self.cfg["mini_edge_on"])
        self.nav.mini_edge = float(self.cfg["mini_edge"])
        self.nav.use_mini_camera = bool(self.cfg["use_mini_camera"])
        self.nav.model_cam = bool(self.cfg["model_cam"])
        self.nav.use_flow = bool(self.cfg.get("use_flow", True))
        self.nav.fusion_enabled = bool(self.cfg.get("fusion_enabled", False))
        self.nav.cam_dx = float(self.cfg["cam_dx"])
        self.nav.cam_dy = float(self.cfg["cam_dy"])
        self.graph = NavGraph(self.nav.md,
                              jump_up=self.cfg["jump_up"],
                              jump_up_dx=self.cfg["jump_up_dx"],
                              jump_dx=self.cfg["jump_dx"],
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

    def set_map(self, map_id):
        """手动切换地图：用户在页面选好图号后调用，跳过 HUD 自动识别。"""
        map_id = str(map_id or "").strip()
        if not map_id:
            return False, "map_id 不能为空"
        data_dir = ROOT / "mapdata" / map_id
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
            return False, "请先用标注工具框选小地图并匹配地图"
        if not (ROOT / "mapdata" / map_id / "annotations.json").is_file():
            return False, f"地图 {map_id} 缺少 mapdata 导航数据"
        try:
            x0, y0, x1, y1 = [int(v) for v in box]
            ready = x1 > x0 and y1 > y0
        except (TypeError, ValueError):
            ready = False
        if not ready:
            return False, "请先用标注工具保存小地图框选区域"
        return True, ""

    def ensure(self):
        with self.lock:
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
        self.log.append(f"{time.strftime('%H:%M:%S')} {msg}")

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
        if why:
            self._log(f"停机：{why}")
        self.info["last_halt"] = why

    def touch(self):
        self.last_beat = time.monotonic()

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
            if self.cfg["input"] == "none":
                return False, ("当前出口是「只读」，标定要真实按键："
                               "切到软件注入（或 HID）再试")
            if not self.ensure():
                return False, self.err or "初始化失败"
            if not self._localization_safe():
                return False, "融合定位不可靠，不能开始标定"
            if self.cfg["input"] == "soft" and wincap.is_admin() is not True:
                return False, ("软件注入需要管理员权限（UIPI 会拦普通进程的"
                               "SendInput），请用 启动.bat 选 2「管理员启动」重启服务")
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
                               "progress": "", "results": {}})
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
                if self.cfg.get("fusion_enabled", False) and callable(stamp):
                    current_stamp = stamp()
                    if last_stamp is None or current_stamp > last_stamp:
                        last_stamp = current_stamp
                        last_frame_time = time.monotonic()
                    elif time.monotonic() - last_frame_time > 0.5:
                        raise RuntimeError("画面已过期，标定已停止")
                frame = self.grabber.snapshot()
                if frame is None:
                    if self.cfg.get("fusion_enabled", False):
                        raise RuntimeError("抓屏失败，标定已停止")
                    return None
                st = self.nav.update(frame)
                if (
                    self.cfg.get("fusion_enabled", False)
                    and not st["localization"]["safe"]
                ):
                    raise RuntimeError("融合定位不可靠，标定已停止")
                pw = st.get("player_world")
                if not pw:
                    return None
                return (float(pw[0]), float(pw[1]) + self.cfg["anchor_dy"])

            def wait_still(sec=0.8):
                """等到 y 连续 sec 秒变化 <3px（角色站稳、画面不抖）。"""
                last_y, t_ok = None, None
                t0 = time.monotonic()
                while time.monotonic() - t0 < sec + 3.0:
                    f = snap_feet()
                    if f is not None:
                        now = time.monotonic()
                        if last_y is not None and abs(f[1] - last_y) < 3.0:
                            if t_ok is None:
                                t_ok = now
                            elif now - t_ok >= sec:
                                return f
                        else:
                            t_ok = None
                        last_y = f[1]
                    time.sleep(TICK)
                raise RuntimeError("角色位置一直不稳定（画面没认到人 / 地面在动）")

            def land_track(y0, hold_right=False):
                """跟踪一次跳跃，直到 y 回到起点高度并站稳。返回 (峰值y, 落地x)。"""
                ymin, stable = y0, 0
                t0 = time.monotonic()
                xland = None
                while time.monotonic() - t0 < 2.6:
                    f = snap_feet()
                    if f is not None:
                        ymin = min(ymin, f[1])
                        xland = f[0]
                        if f[1] >= y0 - 4.0:
                            stable += TICK
                            if stable >= 0.3:
                                return ymin, xland
                        else:
                            stable = 0
                    time.sleep(TICK)
                return ymin, xland

            self._calib_set("站稳检测", "等角色静止…")
            f0 = wait_still()
            results = {}

            # 0) anchor_dy：脚底 = pw + anchor_dy，站平地时应正好落在
            #    foothold 地面线上；差多少就把 anchor_dy 补多少。
            try:
                hit = self.nav.md.ground_at(f0[0], f0[1], tol=60.0)
                if hit is not None:
                    resid = hit[1] - f0[1]
                    if abs(resid) > 2.0:
                        new_anchor = round(min(300.0, max(
                            0.0, self.cfg["anchor_dy"] + resid)), 1)
                        results["anchor_dy"] = new_anchor
                        self._calib_set("anchor_dy",
                                        f"地面残差 {resid:+.0f}px → "
                                        f"anchor_dy={new_anchor}")
                    else:
                        self._calib_set("anchor_dy",
                                        f"残差 {resid:+.0f}px，不用改")
                else:
                    self._calib_set("anchor_dy",
                                    "脚下 60px 内没找到地面线，跳过")
            except Exception as e:                           # noqa: BLE001
                self._calib_set("anchor_dy", f"测量失败跳过：{e}")

            # 1) 走路速度 + 松键惯性：按住右 0.9s → 松开，看还能滑多远。
            self._calib_set("走路测速", "按住 → 右 …")
            x0, _ = f0
            sender("right", True)
            samples = []
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.9:
                f = snap_feet()
                if f is not None:
                    samples.append((time.perf_counter(), f[0]))
                time.sleep(TICK)
            sender("right", False)
            if len(samples) >= 2 and samples[-1][0] - samples[0][0] > 0.3:
                dt = samples[-1][0] - samples[0][0]
                v = abs(samples[-1][1] - samples[0][1]) / max(dt, 1e-3)
                # 松键后的惯性滑行：继续跟踪 0.5s 里的最大额外位移
                x_end, over, t0 = samples[-1][1], 0.0, time.monotonic()
                while time.monotonic() - t0 < 0.5:
                    f = snap_feet()
                    if f is not None:
                        over = max(over, abs(f[0] - x_end))
                    time.sleep(TICK)
                brake = round(min(0.30, max(0.0, over / max(v, 1.0))), 3)
                results["speed"] = round(v, 1)
                results["speed_brake"] = brake
                self._calib_set("走路测速", f"v={v:.0f}px/s 惯性={over:.0f}px"
                                f" → speed_brake={brake}")
            else:
                self._calib_set("走路测速", "没采到足够位移（按键没生效？），跳过")

            # 2) 原地跳：峰值高度 = jump_up
            self._calib_set("原地跳", "点一下跳…")
            f0 = wait_still()
            sender("jump", True)
            time.sleep(0.06)
            sender("jump", False)
            ymin, _ = land_track(f0[1])
            jump_up = round(min(200.0, max(20.0, f0[1] - ymin)), 1)
            results["jump_up"] = jump_up
            # 点一下跳的峰值就是「最小腾空高度」：低于它的落差斜跳必过冲。
            results["min_up"] = round(min(120.0, max(0.0, jump_up)), 1)
            self._calib_set("原地跳", f"峰值 {jump_up}px → jump_up={jump_up}")

            # 3) 平跳：按住右起跳，落回同一高度，水平位移 = jump_dx
            self._calib_set("平跳", "按住 → 起跳…")
            f0 = wait_still()
            x0, y0 = f0
            sender("right", True)
            time.sleep(0.08)
            sender("jump", True)
            time.sleep(0.06)
            sender("jump", False)
            ymin_h, xland = land_track(y0)
            sender("right", False)
            if xland is None:
                self._calib_set("平跳", "没跟踪到落地，保留原 jump_dx")
            else:
                jump_dx = round(min(250.0, max(30.0, abs(xland - x0))), 1)
                results["jump_dx"] = jump_dx
                # 按住方向的斜跳峰值必然低于原地跳 → jump_up_dx 的物理实测。
                if ymin_h is not None:
                    results["jump_up_dx"] = round(
                        min(200.0, max(10.0, y0 - ymin_h)), 1)
                self._calib_set("平跳", f"位移 {abs(xland - x0):.0f}px → "
                                f"jump_dx={jump_dx}" +
                                (f"，斜跳峰值 → jump_up_dx={results['jump_up_dx']}"
                                 if "jump_up_dx" in results else ""))

            with self.lock:
                self._check_calib_stop()
                if "speed_brake" in results:
                    self.cfg["speed_brake"] = results["speed_brake"]
                if "anchor_dy" in results:
                    self.cfg["anchor_dy"] = results["anchor_dy"]
                if "jump_up" in results:
                    self.cfg["jump_up"] = results["jump_up"]
                if "min_up" in results:
                    self.cfg["jump_min_up"] = results["min_up"]
                if "jump_up_dx" in results:
                    self.cfg["jump_up_dx"] = results["jump_up_dx"]
                if "jump_dx" in results:
                    self.cfg["jump_dx"] = results["jump_dx"]
                try:
                    _save_cfg(self._cfg_file, self.cfg)
                except OSError as e:                         # noqa: BLE001
                    self._log(f"标定结果保存失败：{e}")
                # jump_up / jump_dx 变了要重建导航图（与 /config 同一套参数）
                if self.nav is not None:
                    self.graph = NavGraph(self.nav.md,
                                          jump_up=self.cfg["jump_up"],
                                          jump_up_dx=self.cfg["jump_up_dx"],
                                          jump_dx=self.cfg["jump_dx"],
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
            self.calib["stage"] = "完成"
            self.calib["progress"] = "、".join(
                f"{k}={v}" for k, v in results.items()) or "无有效结果"
            self._log(f"一键标定完成：{self.calib['progress']}（已写入参数）")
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
            self._last_localization_at = 0.0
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
        if not self.cfg.get("fusion_enabled", False):
            return True
        state = self.info.get("localization") or {}
        return (
            bool(state.get("safe"))
            and not self.info.get("stab_bad")
            and self._last_localization_at > 0
            and time.monotonic() - self._last_localization_at <= 0.5
        )

    def replan(self, pos=None):
        with self.lock:
            return self._replan_locked(pos)

    def _replan_locked(self, pos=None):
        """replan 的锁内版本：_tick / 自动连跑里已经持有锁时调用。"""
        self.ensure()
        if not self._localization_safe():
            self.err = "融合定位尚不可靠，暂不能规划"
            return False
        p = pos or self.info.get("feet") or self.info.get("player_world")
        if p is None:
            self.err = "还没定位到人物，等画面出来再点重新规划"
            self._log(self.err)
            return False
        ids, acts, cost = self.graph.path((float(p[0]), float(p[1])), self.goal)
        if ids is None:
            self.err = self._diagnose((float(p[0]), float(p[1])))
            self._log(self.err.split("\n")[0])
            return False
        self.ids = list(ids)
        self.steps = self.graph.steps(ids, acts, start_xy=(float(p[0]), float(p[1])))
        self.cost = round(float(cost), 1)
        self.route = self._route_breakdown(ids, acts)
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
            st1 = self.steps[0]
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

    def _recover_reset(self):
        """回到正轨（落点符合预期 / 新一次自动寻路）：清空纠错计数。"""
        self._stuck_streak = 0
        self._stuck_anchor = None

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
        xlim = (WALK_REUSE_X if nxt["action"] == "walk" else REUSE_X_OTHER)
        return (abs(feet[0] - nxt["from"][0]) <= xlim
                and abs(feet[1] - nxt["from"][1]) <= WALK_CHAIN_Y_DEV)

    def _jump_reach(self, feet, st, margin=None):
        """jump 步从**实际站位**复核可及性（执行前闸门的判据）。

        规划器连边是从规划起点判可行的；人物走完上一步有落点偏差，
        贴着极限的跳（如 LIM=71 vs 实际需要 dx=-75）站偏几像素就必失败，
        照计划硬跳只会浪费一次尝试。与画面 OUT OF REACH 同一份判据，
        但留 margin 裕量：超线一点点仍交给 Pilot 去试，超出裕量才拦。
        可及返回 None；不可及返回 (dx, dy, lim) 供日志与停机提示。
        """
        margin = JUMP_REDO_MARGIN if margin is None else margin
        ddx = st["to"][0] - float(feet[0])
        ddy = st["to"][1] - float(feet[1])
        up_eff = jump_up_for(ddx, self.cfg["jump_up"],
                             self.cfg.get("jump_up_dx", self.cfg["jump_up"]))
        lim = jump_dx_limit(ddy, up_eff, self.cfg["jump_dx"],
                            self.graph.jump_min_up, dx=ddx,
                            shape=bool(self.cfg.get("jump_shape", True)))
        lim = _noise_vert_lim(lim, ddx, ddy, up_eff)
        # 姿态约束（垂直 或 45° 斜跳）：包络内但形状做不出来的跳（如
        # dx=-24/dy=-99 的 76° 陡斜跳）同样判不可及，闸门直接重规划。
        bad_shape = (bool(self.cfg.get("jump_shape", True))
                     and jump_shape(ddx, ddy) is None)
        if lim < 0 or bad_shape or abs(ddx) > lim + margin:
            return (ddx, ddy, lim)
        return None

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
        up_eff = jump_up_for(ddx, self.cfg["jump_up"],
                             self.cfg.get("jump_up_dx", self.cfg["jump_up"]))
        lim = jump_dx_limit(ddy, up_eff, self.cfg["jump_dx"],
                            self.graph.jump_min_up, dx=ddx,
                            shape=bool(self.cfg.get("jump_shape", True)))
        lim = _noise_vert_lim(lim, ddx, ddy, up_eff)
        shp = jump_shape(ddx, ddy)
        beyond = self._jump_reach(feet, st) is not None
        tight = (not beyond) and lim >= 0 and abs(ddx) > lim
        return {"dx": round(ddx, 1), "dy": round(ddy, 1),
                "lim": round(lim, 1) if lim >= 0 else None,
                "margin": round(lim - abs(ddx), 1) if lim >= 0 else None,
                "shape": shp,
                "bad_shape": (bool(self.cfg.get("jump_shape", True))
                              and shp is None),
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
                "takeoff_inset": self.graph.takeoff_inset}
        d = self.graph.reach(p)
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
    def _make_sender(self):
        kind = self.cfg["input"]
        wb = str(Path(__file__).resolve().parent)
        if wb not in sys.path:
            sys.path.insert(0, wb)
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
                    "请用 启动.bat 选 2「管理员启动」（UAC 点「是」）重启服务")
            # Sender("soft") 不会扫串口/起 hid-retry，且会检查 SendInput 返回值
            # （被系统拒时把原因写进 .err），比裸 send_key 好。
            s = bot.Sender("soft")
            self._owned_senders.append(s)
            return s, s.release_all, "软件注入 SendInput（管理员）", None
        if kind == "vm":
            import bot
            s = bot.Sender("vm")
            if s.vm is None or s.vm.admin is None:
                s.close()
                raise RuntimeError(
                    "VM 输入代理没应答：虚拟机里先跑 python tools/vm_input_agent.py，"
                    "并保证画面 UDP 推流在跑（否则不知道 VM 的地址）")
            warn = "" if s.vm.admin else "（代理不是管理员，按键可能被 UIPI 拦）"
            if s.vm.backend == "sendinput":
                warn += ("（代理走 SendInput，带注入标记；在 VM 里装 Interception "
                         "驱动可消除，见 tools/vm_input_agent.py 头部注释）")
            self._owned_senders.append(s)
            return s, s.release_all, f"VM 输入代理{warn}", None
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
                "SendInput 会被 UIPI 丢弃。请用 启动.bat 选 2「管理员启动」重启服务")
        self._owned_senders.append(s)
        return s, s.release_all, desc, None

    # ---- 单步 -----------------------------------------------------------
    def step(self):
        with self.lock:
            if not self.cfg.get("nav_enabled", True):
                return False, "寻路已关闭"
            if self.mode == "running":
                return False, "上一步还在执行，等它跑完"
            self.ensure()
            if not self._localization_safe():
                return False, "融合定位不可靠或画面已过期，不能发键"
            # 软件注入必须服务本身也是管理员（UIPI 会丢掉低完整性进程的按键）。
            # 提前拦，别让人白点一次还以为角色没动是规划器的问题。
            if self.cfg["input"] == "soft" and wincap.is_admin() is not True:
                return False, ("服务不是管理员：软件注入会被 UIPI 丢弃，按键等于没按。"
                               "请用 启动.bat 选 2「管理员启动」（UAC 点「是」）重启服务")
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
            self.pilot = Pilot(self.sender,
                               tol={"walk_lead": self.cfg["walk_lead"],
                                    "jump_lead": self.cfg["jump_lead"],
                                    "jump_lead_trim":
                                        self.cfg.get("jump_lead_trim", 0.0),
                                    "jump_align": self.cfg["jump_align"],
                                    "edge_slow": self.cfg["edge_slow"],
                                    "rope_jump_dx": self.cfg["rope_jump_dx"],
                                    "speed_brake": self.cfg["speed_brake"]})
            self.pilot.set_plan([st])
            self.pilot.begin(feet)
            self.mode = "running"
            self.err = ""
            self.info["last_res"] = None
            self.touch()
            hint = (" · 只读预览：没发真键，角色不会动，要真动请切到软件注入"
                    if self.cfg["input"] == "none" else "")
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
                stream_only = (self.mode == "idle" and not self.auto_run
                               and now0 - self._stream_nav_t < 2.0
                               and now0 - self._navdbg_page_t >= 2.0)
                idle = (self.mode == "idle" and not self.auto_run
                        and now0 - self._stream_nav_t >= 2.0
                        and now0 - self._navdbg_page_t >= 2.0)
            tick = TICK * 3 if idle or stream_only else TICK
            time.sleep(max(0.0, tick - (time.perf_counter() - t0)))

    def _tick(self, dt):
        # 按需驱动：没有消费者（/stream 标注层、/navdbg 页、寻路执行）
        # 就完全不碰抓屏缓存和定位管线；帧也没更新的话同样跳过。
        now = time.monotonic()
        with self.lock:
            busy = (self.mode in ("running", "settling")
                    or self.auto_run
                    or now - self._stream_nav_t < 2.0
                    or now - self._navdbg_page_t < 2.0)
        if not busy:
            return
        stamp = getattr(self.grabber, "stamp", None)
        if callable(stamp):
            ts = stamp()
            if ts <= self._last_grab_ts:
                with self.lock:
                    if (self.cfg.get("fusion_enabled", False)
                            and self.mode in ("running", "settling")
                            and not self._localization_safe()):
                        self.auto_run = False
                        self._auto_next = False
                        self._halt("画面或定位已过期")
                return                # 没有新帧，别重复跑定位/渲染
            self._last_grab_ts = ts
        frame = self.grabber.snapshot()
        if frame is None:
            with self.lock:
                if (self.cfg.get("fusion_enabled", False)
                        and self.mode in ("running", "settling")
                        and not self._localization_safe()):
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("抓屏失败或定位已过期")
            return
        with self.lock:
            now = time.monotonic()
            if is_dark_transition(frame):
                self._dark_frames += 1
                self.info["dark"] = True
                self.info["mini_ok"] = False
                self.info["mini_conf"] = None
                self.info["player_world"] = None
                self.info["feet"] = None
                self.info["source"] = "dark"
                self.info["cam_mode"] = "dark"
                if self.cfg.get("fusion_enabled", False):
                    self.nav.reset_fusion()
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
            self._last_localization_at = time.monotonic()

            pw, rej, tele = self._stabilize(st)
            feet = ((float(pw[0]), float(pw[1]) + self.cfg["anchor_dy"])
                    if pw else None)
            self._last_st = st
            self._last_pw = pw
            self._last_feet = feet
            fg = wincap.is_foreground(self.hwnd)

            mini = st.get("mini") or {}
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
                "localization": st.get("localization"),
                "mini_ok": bool(mini.get("ok")),
                "mini_conf": mini.get("conf"),
                "mini_hud": mini.get("hud"),
                "mini_dot_px": list(mini_dot) if mini_dot else None,
                "mini_dot_norm": ([round(mini_dot[0] / fw, 4),
                                   round(mini_dot[1] / fh, 4)]
                                  if mini_dot else None),
                "mini_view_norm": _mini_view_norm(frame, st.get("view_M") or cam.get("M"), mini),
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

            # 执行中：前台 / 心跳 / 定位 三道闸门，任一不满足立刻松键
            if self.mode == "running":
                if not fg:
                    self._halt("游戏窗口失焦")
                elif time.monotonic() - self.last_beat > HEARTBEAT_SEC:
                    self._halt("页面 2.5s 没轮询")
                elif feet is None:
                    self._halt("人物定位丢失")
                elif not self._localization_safe():
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("融合定位不可靠")
                else:
                    res = self.pilot.tick(feet, dt)
                    self.info["last_res"] = res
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
                        was_cruise = self._cruise_active
                        self._cruise_active = False
                        if state != "stuck":
                            if was_cruise:
                                # 巡航段跑完：一次推进整段步数（pilot.i 此刻
                                # = 段长），别只 +1 让后面的步骤错位。
                                self.step_i = min(
                                    self._cruise_start
                                    + getattr(self.pilot, "i", 0),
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
                            # 位置和预期不一样」——记一次纠错并照常滚动
                            # 重规划；原地反复跑偏由守门兜底，别无限跳。
                            act_s = res.get("action") or "?"
                            exp = self.steps[max(self.step_i - 1, 0)]["to"]
                            dev = max(abs(feet[0] - exp[0]),
                                      abs(feet[1] - exp[1]))
                            if (act_s in ("jump", "climb", "drop")
                                    and dev > STEP_DEVIATION_MAX):
                                self._log(f"{act_s.upper()} 落点偏差 "
                                          f"{dev:.0f}px（预期 "
                                          f"({exp[0]:.0f},{exp[1]:.0f})，实际 "
                                          f"({feet[0]:.0f},{feet[1]:.0f})）"
                                          f"→ 记一次自动纠错")
                                self._stuck_recover_ok(feet)
                            else:
                                self._recover_reset()
                        # 跳跃落点自学习：斜跳冲过头 → 加大提前松方向量，
                        # 落不到 → 减小。每次 ±6px、总范围 [-20, 60]，只在
                        # 自动寻路里收敛（单步调试不污染参数）。
                        if (self.auto_run and res.get("action") == "jump"
                                and getattr(self.pilot, "jump_dev", None)
                                is not None):
                            dev = float(self.pilot.jump_dev)
                            trim = (float(self.cfg.get("jump_lead_trim", 0.0))
                                    + max(-6.0, min(6.0, dev * 0.6)))
                            trim = max(-20.0, min(60.0, trim))
                            if abs(trim - self.cfg.get("jump_lead_trim", 0.0)) > 0.5:
                                self._log(f"跳跃落点偏差 {dev:+.0f}px → "
                                          f"提前松方向修正量 "
                                          f"{self.cfg.get('jump_lead_trim', 0):.0f}"
                                          f"→{trim:.0f}px")
                            self.cfg["jump_lead_trim"] = trim
                            try:
                                _save_cfg(self._cfg_file, self.cfg)
                            except OSError:                  # noqa: BLE001
                                pass
                        # 自动寻路模式：完成一步**不立刻续跑**（那一帧坐标往往
                        # 还在惯性/空中/定位滞后里）。但也不是一刀切：平地
                        # walk→walk 同向且没走偏时直接续下一步，否则 52 步
                        # 的路线会有近 30 秒耗在每步 0.45s 的校对上。
                        # cruise 开的巡航段末一定是决策点（跳/爬/落/拐弯/
                        # 终点），下面的快续条件天然不成立 → 进 settling。
                        self._auto_next = (self.auto_run
                                           and res["state"] != "stuck")
                        if self._auto_next:
                            prev = self.steps[self.step_i - 1]
                            nxt = (self.steps[self.step_i]
                                   if self.step_i < len(self.steps) else None)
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
                            if (nxt and ydev <= WALK_CHAIN_Y_DEV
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
                                self.mode = "settling"
                                self._log(
                                    f"贴边起跳：松键等 {gap:.2f}s + 站稳再跳"
                                    f"（起跳点余量 "
                                    f"{nxt.get('takeoff_inset', 0):.0f}px）"
                                    if danger_jump else
                                    f"步间校对：松键等 {gap:.2f}s "
                                    f"+ 坐标站稳（≤{SETTLE_EPS:.0f}px）")

            # 步间校对：坐标持续刷新，站稳且过了停顿才用**最新** feet 重规划续跑。
            # 不再用步完成那一帧的旧坐标，这正是延迟累积的根治点。
            if self.mode == "settling":
                if (not fg or feet is None or not self._localization_safe()
                        or time.monotonic() - self.last_beat > HEARTBEAT_SEC):
                    self.auto_run = False
                    self._auto_next = False
                    self._halt("步间校对期间闸门不满足")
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
                            feet[0], feet[1], tol=40.0) is not None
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
                        nxt = (self.steps[self.step_i]
                               if self.step_i < len(self.steps) else None)
                        if self._plan_reusable(feet, nxt):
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
                            self._log(f"校对完成：稳定 {self.settle_stable}/"
                                      f"{SETTLE_FRAMES} 帧 "
                                      f"抖动 {self.settle_jitter:.0f}px "
                                      f"pos=({feet[0]:.0f},{feet[1]:.0f})，"
                                      f"从实际位置重规划")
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
        if (j < len(self.steps) and self.steps[j]["action"] == "jump"
                and j - 1 > i):
            return j - 1
        return max(i + 1, j)

    def _continue_auto(self, feet):
        """自动寻路续跑（必须在 _tick 的锁里调）：滚动重规划 + 开下一段。

        cruise 开时把连续同向 walk 合成一个巡航段一次交给 Pilot（Pilot 段内
        换步不松键、每帧读位置闭环，边走边测速）；段末即决策点（跳/爬/落/
        拐弯/终点），才松键进 settling 精定位。cruise 关时退化为一次一步
        （旧行为，可一键回退）。stuck 也不死等人工：进校对等坐标站稳后
        自动纠错续跑（原地连续失败超限才真正停机）。
        """
        try:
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
            seg = self.steps[self.step_i:seg_end]
            self._cruise_start = self.step_i
            self._cruise_n = len(seg)
            self._cruise_active = self._cruise_n > 1
            st = seg[0]
            # 执行前闸门：jump 步从**实际站位**复核可及性。规划器是从规划
            # 起点判可行的，人物落点有偏差时贴线跳会必失败——不可及就从
            # 当前位置重规划（多半能找到先走两步再跳的可行起跳点），原地
            # 反复不可及由纠错守门停机，别无限空转。
            if st["action"] == "jump" and feet:
                need = self._jump_reach(feet, st)
                if need is not None:
                    ddx, ddy, lim = need
                    self._log(f"当前步 JUMP 从实际站位不可及："
                              f"NEED dx={ddx:.0f} dy={ddy:.0f} "
                              f"LIM={lim:.0f} → 从当前位置重新规划")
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
            self.pilot = Pilot(self.sender,
                               tol={"walk_lead": self.cfg["walk_lead"],
                                    "jump_lead": self.cfg["jump_lead"],
                                    "jump_lead_trim":
                                        self.cfg.get("jump_lead_trim", 0.0),
                                    "jump_align": self.cfg["jump_align"],
                                    "edge_slow": self.cfg["edge_slow"],
                                    "rope_jump_dx": self.cfg["rope_jump_dx"],
                                    "speed_brake": self.cfg["speed_brake"],
                                    "cruise": self._cruise_active})
            self.pilot.set_plan(seg)
            self.pilot.begin(feet)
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
        mini = st.get("mini") or {}
        name = st.get("nameplate") or {}
        if getattr(self, "char_provider", None):
            try:
                name = self.char_provider() or name
            except Exception:
                pass
        # 脚底十字只信名字牌识别：识别失败就不画，避免小地图粗坐标误导
        q = None
        if name.get("ok") and name.get("screen"):
            q = (int(name["screen"][0]), int(name["screen"][1]))
        if q:
            cv2.drawMarker(out, q, (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(out, "FEET", (q[0] + 11, q[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
        # 小地图黄点推导的人物大概位置：与蓝十字同一定义（锚点），直接投影
        if mini.get("ok") and mini.get("world"):
            mq = p(mini["world"][0], mini["world"][1])
            if mq:
                cv2.drawMarker(out, mq, (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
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

        # 路线按步骤分色：先画「已完成(绿) / 后续(红)」，当前步最后画保证在最上层。
        # steps[k]["from"/"to"] 就是相邻图节点的世界坐标，连起来与原来 Overlay
        # 画的节点折线完全重合，不会留下没被覆盖的红色残段。
        for k, s in enumerate(self.steps):
            if k == self.step_i:
                continue
            a, b = p(*s["from"]), p(*s["to"])
            if not (a and b):
                continue
            col, thick = ((COLOR_DONE, 2) if k < self.step_i
                          else (COLOR_REST, 3))
            cv2.line(out, a, b, col, thick, cv2.LINE_AA)
            if k > self.step_i:
                cv2.circle(out, b, 3, COLOR_NODE, -1)

        # 已完成的步：绿色小点
        for k in range(min(self.step_i, len(self.steps))):
            q = p(*self.steps[k]["to"])
            if q:
                cv2.circle(out, q, 4, (60, 235, 95), -1)

        # 当前步：黄色粗线 + 箭头 + 醒目黄圈。目的点超出「跳跃可及范围」
        # 分两档：橙色 TIGHT = 只超线但在闸门裕量内（仍会尝试，失败自动
        # 纠错）；红色 OUT OF REACH = 连裕量也超出（执行前闸门会自动从
        # 当前位置重规划）。一眼区分「危险」和「必然失败」。
        if self.step_i < len(self.steps):
            s = self.steps[self.step_i]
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
                up_eff = jump_up_for(ddx, self.cfg["jump_up"],
                                     self.cfg.get("jump_up_dx",
                                                  self.cfg["jump_up"]))
                # 与规划器同一份判据（含垂直跳豁免 min_up + 45° 姿态约束），
                # 判据不一致就会出现「规划器连了边、画面却标红跳不到」的错位。
                lim = jump_dx_limit(ddy, up_eff, self.cfg["jump_dx"],
                                    self.graph.jump_min_up, dx=ddx,
                                    shape=bool(self.cfg.get("jump_shape",
                                                            True)))
                lim = _noise_vert_lim(lim, ddx, ddy, up_eff)
                bad_shape = (bool(self.cfg.get("jump_shape", True))
                             and jump_shape(ddx, ddy) is None)
                out_reach = (lim < 0 or bad_shape
                             or abs(ddx) > lim + JUMP_REDO_MARGIN)
                tight = not out_reach and abs(ddx) > lim
                need = (ddx, ddy, lim, bad_shape)
                if out_reach:
                    col = (0, 0, 255)      # BGR 红
                elif tight:
                    col = (0, 150, 255)    # BGR 橙
            if a and b:
                cv2.arrowedLine(out, a, b, (0, 0, 0), 9, cv2.LINE_AA,
                                tipLength=0.18)
                cv2.arrowedLine(out, a, b, col, 4, cv2.LINE_AA,
                                tipLength=0.18)
            if b:
                cv2.circle(out, b, 15, col, 3)
                cv2.circle(out, b, 3, col, -1)
                label = ("OUT OF REACH " if out_reach
                         else ("TIGHT " if tight else "NEXT ")) \
                        + f"#{self.step_i + 1} {self._act_txt(s)}"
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
    def state(self):
        with self.lock:
            return {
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
                              "tpl": (self.nav.nameplate.tpl is not None
                                      if self.nav else False)},
                "goal": list(self.goal) if self.goal else None,
                "auto_run": self.auto_run,
                "cruise": bool(self._cruise_active),
                "cruise_n": self._cruise_n,
                "speed": round(getattr(self.pilot, "speed", 0.0), 1),
                "cost": self.cost,
                "route": self.route,
                "settle": {"on": self.mode == "settling",
                           "remain": max(0.0, self.settle_until - time.monotonic()),
                           "stable": self.settle_stable,
                           "need": SETTLE_FRAMES,
                           "jitter": round(self.settle_jitter, 1),
                           "gap": self.cfg.get("step_gap", 0.45)},
                "steps": self.steps,
                "step_i": self.step_i,
                "reach": self._cur_reach(),
                "pilot_trace": list(getattr(self.pilot, "trace", [])),
                "pilot_trace_prev": list(getattr(self, "_pilot_trace_prev", [])),
                "frame_no": self.frame_no,
                "info": dict(self.info),
                "log": list(self.log)[-40:],
                "trail": list(self.trail)[-60:],
            }


dbg = NavDebugger()


def reload_profile(cfg_file):
    global CFG_FILE
    CFG_FILE = cfg_file
    dbg.reload_profile(cfg_file)
_nav_stream_ensure_t = 0.0
_terrain_log_prev = None
_cross_log_prev_t = 0.0


def _log_cross_mismatch(q, mq, name, mini):
    """蓝十字/黄十字明显不重合时记一条，用来定位是哪个链路在飘。"""
    global _cross_log_prev_t
    if not q or not mq:
        return
    dx, dy = float(mq[0] - q[0]), float(mq[1] - q[1])
    d = math.hypot(dx, dy)
    if d < 5.0:
        return
    now = time.monotonic()
    if now - _cross_log_prev_t < 1.0:
        return
    _cross_log_prev_t = now
    try:
        bw = dbg.ov.loc.to_world(*q)
    except Exception:
        bw = None
    yw = mini.get("world")
    m = dbg.nav.mini
    msg = (f"[cross] d={d:.1f}px dxy=({dx:.1f},{dy:.1f}) "
           f"blue_screen={tuple(int(v) for v in q)} "
           f"yellow_screen={tuple(round(float(v), 1) for v in mq)} "
           f"blue_world={tuple(round(float(v), 1) for v in bw) if bw is not None else None} "
           f"yellow_world={tuple(round(float(v), 1) for v in yw) if yw else None} "
           f"mini_dot={mini.get('dot')} mini_canvas={mini.get('canvas')} "
           f"mini_conf={mini.get('conf')} name_conf={name.get('conf')} "
           f"scale={m.scale:g} cx={m.cx:g} cy={m.cy:g} bias={m._bias} "
           f"locM={None if dbg.ov.loc.M is None else np.round(dbg.ov.loc.M, 2).tolist()}")
    dbg._log(msg)
    print(msg, flush=True)


def _hud_clean_region(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    pad = max(4, int(round(min(w, h) * 0.008)))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1), frame[y0:y1, x0:x1].copy()


def _mini_dot_px(frame, st):
    """换算小地图黄点在全分辨率画面里的像素坐标。

    st["mini"]["dot"] 是归一化 HUD 内的坐标；这里按与 minilocator 相同的
    裁剪+缩放规则换回全分辨率屏幕像素，供遮罩层/标注层共用。
    """
    mini = st.get("mini") or {}
    box, dot = mini.get("hud"), mini.get("dot")
    if not (mini.get("ok") and box and dot):
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    x1, y1 = min(x1, w), min(y1, h)
    crop = frame[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return out
    nav = dbg.nav
    tw, th = nav.mini._target_size(crop)
    oh, ow = crop.shape[:2]
    ox, oy = max(0, (ow - tw) // 2), max(0, (oh - th) // 2)
    sx = 1.0 if ow >= tw else ow / tw
    sy = 1.0 if oh >= th else oh / th
    u, v = float(dot[0]), float(dot[1])
    cx = x0 + ox + u * sx
    cy = y0 + oy + v * sy
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    return (cx, cy)


def _mini_view_norm(frame, cam_M=None, mini=None):
    nav = getattr(dbg, "nav", None)
    if nav is None:
        return None
    if mini is None:
        mini = getattr(nav.mini, "last", {}) or {}
    if cam_M is None:
        last_st = getattr(dbg, "_last_st", None) or {}
        cam_M = (last_st.get("view_M") or dbg.info.get("cam_M")
                 or mini.get("camera_M"))
    box, win = mini.get("hud"), mini.get("win")
    if not (box and win and cam_M):
        return None
    try:
        arr = np.asarray(cam_M, float)
        if arr.size == 2:
            M = np.array([[1.0, 0.0, arr[0]],
                          [0.0, 1.0, arr[1]]], float)
        else:
            M = arr.reshape(2, 3)
    except (TypeError, ValueError):
        return None
    h, w = frame.shape[:2]
    corners = ((0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h)))
    world = [(M[0, 0] * sx + M[0, 1] * sy + M[0, 2],
              M[1, 0] * sx + M[1, 1] * sy + M[1, 2]) for sx, sy in corners]
    wx0, wx1 = min(p[0] for p in world), max(p[0] for p in world)
    wy0, wy1 = min(p[1] for p in world), max(p[1] for p in world)
    cx0, cy0 = nav.mini.world_to_canvas(wx0, wy0)
    cx1, cy1 = nav.mini.world_to_canvas(wx1, wy1)
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    tw, th = nav.mini._target_size(crop)
    oh, ow = crop.shape[:2]
    ox, oy = max(0, (ow - tw) // 2), max(0, (oh - th) // 2)
    left = x0 + ox + (cx0 - float(win[0]))
    right = x0 + ox + (cx1 - float(win[0]))
    top = y0 + oy + (cy0 - float(win[1]))
    bottom = y0 + oy + (cy1 - float(win[1]))
    raw_l, raw_r = sorted((left, right))
    raw_t, raw_b = sorted((top, bottom))
    left, right = max(x0, raw_l), min(x1, raw_r)
    top, bottom = max(y0, raw_t), min(y1, raw_b)
    if right <= left or bottom <= top:
        return None
    return [round(left / w, 4), round(top / h, 4),
            round(right / w, 4), round(bottom / h, 4)]


def _draw_mini_dot(out, st, frame):
    """在小地图黄点外画紫色圈：可视化黄点检测的原始位置/精度。"""
    pos = _mini_dot_px(frame, st)
    if pos is None:
        return out
    cx, cy = pos
    cv2.circle(out, (int(round(cx)), int(round(cy))), 6, (255, 0, 255),
               2, cv2.LINE_AA)
    return out


def _draw_cam_view(out, cam_M=None):
    """把小地图推算的视窗（紫色框）映射到大地图画面上。"""
    nav = getattr(dbg, "nav", None)
    if nav is None:
        return out
    if cam_M is None:
        last_st = getattr(dbg, "_last_st", None) or {}
        mini = last_st.get("mini") or {}
        cam_M = (last_st.get("view_M") or dbg.info.get("cam_M")
                 or mini.get("camera_M"))
    if not cam_M:
        return out
    ov = getattr(dbg, "ov", None)
    if ov is None or ov.loc is None:
        return out
    try:
        cam_M = np.asarray(ov.loc.M, float)
    except (TypeError, ValueError):
        cam_M = None
    if cam_M is None:
        return out
    M = cam_M.reshape(2, 3)
    h, w = out.shape[:2]
    corners = ((0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h)))
    world = [(M[0, 0] * sx + M[0, 1] * sy + M[0, 2],
              M[1, 0] * sx + M[1, 1] * sy + M[1, 2]) for sx, sy in corners]
    pts = [ov.loc.to_screen(wx, wy) for wx, wy in world]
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
    寻路的可视化先屏蔽掉，等寻路系统重做时再单独接。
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
            if dbg.cfg.get("nav_enabled", True):
                out = dbg.ov.draw(frame, geo=None, show_path=False, alpha=1.0)
            else:
                out = frame.copy()
            _draw_cam_view(out, st.get("view_M"))
            h, w = out.shape[:2]
            pw = dbg._last_pw or st.get("player_world")
            name = st.get("nameplate") or {}
            mini = st.get("mini") or {}
            if getattr(dbg, "char_provider", None):
                try:
                    name = dbg.char_provider() or name
                except Exception:
                    pass
            q = None
            if name.get("ok") and name.get("screen"):
                q = (int(name["screen"][0]), int(name["screen"][1]))
            if q and -w < q[0] < 2 * w and -h < q[1] < 2 * h:
                cv2.drawMarker(out, q, (255, 0, 0),
                               cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
            # 小地图黄点推导的人物大概位置（锚点定义，与蓝十字可比）
            if mini.get("ok") and mini.get("world"):
                mini_w = mini["world"]
                bw = None
                if q:
                    try:
                        bw = dbg.ov.loc.to_world(*q)
                    except Exception:
                        bw = None
                # 名牌可信时用它的 x 做横向亚像素修正（黄点按小地图像素
                # 量化，一格约 18 世界 px）；偏差过大说明名牌认错，退回黄点。
                if bw is not None and abs(bw[0] - mini_w[0]) < 150.0:
                    corrected_w = (float(bw[0]), float(mini_w[1]))
                else:
                    corrected_w = (float(mini_w[0]), float(mini_w[1]))
                # 名牌丢失时黄叉完全独立：只用小地图，不复用蓝叉位置。
                # 被障碍物挡住人物时，黄叉仍作为辅助定位持续存在。
                if not q:
                    corrected_w = (float(mini_w[0]), float(mini_w[1]))
                mq = dbg.ov._p(*corrected_w)
                if mq and -w < mq[0] < 2 * w and -h < mq[1] < 2 * h:
                    cv2.drawMarker(out, mq, (0, 255, 255),
                                   cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
                _log_cross_mismatch(q, mq, name, mini)
            if clean:
                (x0, y0, x1, y1), pixels = clean
                out[y0:y1, x0:x1] = pixels
            _draw_mini_dot(out, st, frame)
            return out
    except Exception as e:                                   # noqa: BLE001
        try:
            dbg._log(f"[terrain overlay] {type(e).__name__}: {e}")
        except Exception:                                    # noqa: BLE001
            pass
        return frame


# /stream 每帧都要叠地形层；完整重画会随导航状态 30Hz 重算地图可见段、坐标变换
# 和所有标注。这里把「画出来的像素」缓存 100ms，期间只把缓存图层贴到新帧上。
_NAV_OVERLAY_REFRESH = 0.20
_nav_overlay_cache = {}


def nav_terrain_overlay(frame):
    dbg.mark_stream()
    cfg = dbg.cfg
    # 寻路开关关掉时，/stream?nav=1 不应该继续走完整标注管线。
    if not cfg.get("nav_enabled", True):
        return frame
    box = cfg.get("hud_box_manual")
    key = (frame.shape, id(dbg.ov), id(getattr(dbg, "nav", None)),
           bool(cfg.get("nav_enabled", True)),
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
async def state():
    dbg.touch()
    dbg.ensure()
    return JSONResponse(dbg.state())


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
                    feet = ((float(pw[0]), float(pw[1]) + dbg.cfg["anchor_dy"])
                            if pw else None)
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
        try:
            crop, box, _, _ = dbg.nav.mini._hud_crop(frame, normalize=False)
            dot = dbg.nav.mini._player_dot(crop) if crop is not None else None
            pos = (box[0] + dot[0], box[1] + dot[1]) if dot else None
            view = _mini_view_norm(frame)
            prev_m = (getattr(dbg, "_last_st", None) or {}).get("view_before_M")
            view_prev = _mini_view_norm(frame, cam_M=prev_m) if prev_m else None
        except Exception:
            return JSONResponse({"ok": False, "view": view})
    if not pos:
        nav = dbg.nav
        age = (time.perf_counter() - nav._view_t) if nav._view_t else 0.0
        return JSONResponse({"ok": False, "view": view, "view_prev": view_prev,
                             "view_age": round(age, 4), "view_dt": round(nav._view_dt, 4)})
    fh, fw = frame.shape[:2]
    nav = dbg.nav
    age = (time.perf_counter() - nav._view_t) if nav._view_t else 0.0
    mini = (nav.last or {}).get("mini") or {}
    return JSONResponse({"ok": True,
                         "dot": [round(pos[0] / fw, 4), round(pos[1] / fh, 4)],
                        "win": mini.get("win"),
                        "canvas": [nav.mini.cw, nav.mini.ch],
                        "hud_box": box,
                        "view": view,
                        "view_prev": view_prev,
                        "view_age": round(age, 4),
                        "view_dt": round(nav._view_dt, 4)})


@router.post("/api/navdbg/config")
async def config(request: Request):
    dbg.touch()
    d = await _body(request)
    with dbg.lock:
        # step_len / climb_cost 改了要重建图；walk_lead/step_gap 是执行层，下一步即生效
        keys = ("jump_up", "jump_up_dx", "jump_dx", "jump_min_up",
                "land_inset", "step_len", "climb_cost", "jump_safety",
                "rope_jump_dx", "rope_anchor", "drop_dx", "drop_through",
                "jump_shape", "takeoff_inset")
        old = {k: dbg.cfg[k] for k in keys}
        floats = ("anchor_dy", "jump_up", "jump_up_dx", "jump_dx", "jump_min_up",
                  "land_inset", "step_len", "walk_lead", "jump_lead",
                  "climb_cost", "step_gap", "name_dx", "name_dy",
                  "rope_jump_dx", "speed_brake", "drop_dx", "jump_safety",
                  "jump_align", "edge_slow", "takeoff_inset",
                  "mini_jump", "mini_edge", "stab_player_jump", "stab_cam_jump",
                  "stab_switch_frames", "stab_cand_tol", "stab_ema",
              "cam_dead_zone", "cam_dx", "cam_dy")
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
        if not dbg.cfg.get("nav_enabled", True):
            if dbg.mode in ("running", "settling"):
                dbg._halt("寻路开关关闭")
            dbg.auto_run = False
        if dbg.cfg["input"] not in ("none", "hid", "soft", "auto"):
            dbg.cfg["input"] = "none"
        # 误输入（0 / 负数 / 9999）会把图建成不可达，夹到合理区间再重建
        _clamp_cfg(dbg.cfg)
        # 名字牌偏移/开关实时生效，不必重建定位器
        if dbg.nav is not None:
            dbg.nav.use_nameplate = bool(dbg.cfg["name_on"])
            dbg.nav.set_name_offset(dbg.cfg["name_dx"], dbg.cfg["name_dy"])
            dbg.nav.mini_jump_max = (dbg.cfg["mini_jump"]
                                     if dbg.cfg["stab_limits_on"]
                                     else float("inf"))
            dbg.nav.mini_edge_on = bool(dbg.cfg["mini_edge_on"])
            dbg.nav.mini_edge = float(dbg.cfg["mini_edge"])
            dbg.nav.use_mini_camera = bool(dbg.cfg["use_mini_camera"])
            dbg.nav.model_cam = bool(dbg.cfg["model_cam"])
            dbg.nav.use_flow = bool(dbg.cfg.get("use_flow", True))
            if dbg.nav.fusion_enabled != bool(dbg.cfg.get("fusion_enabled", False)):
                dbg.nav.reset_fusion()
                dbg.nav.fusion_enabled = bool(dbg.cfg.get("fusion_enabled", False))
                dbg._last_localization_at = 0.0
                if dbg.mode in ("running", "settling"):
                    dbg.auto_run = False
                    dbg._auto_next = False
                    dbg._halt("定位模式已切换")
            dbg.nav.cam_dx = float(dbg.cfg["cam_dx"])
            dbg.nav.cam_dy = float(dbg.cfg["cam_dy"])
        if dbg.stab is not None:
            _sync_stab(dbg.stab, dbg.cfg)
        rebuild = any(abs(dbg.cfg[k] - old[k]) > 1e-6 for k in keys)
        if rebuild and dbg.nav is not None:
            dbg.graph = NavGraph(dbg.nav.md,
                                 jump_up=dbg.cfg["jump_up"],
                                 jump_up_dx=dbg.cfg["jump_up_dx"],
                                 jump_dx=dbg.cfg["jump_dx"],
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
    """点图选目标：页面传来 1100 宽编码图上的像素坐标，换算成世界坐标。

    y 会尽量吸附到脚下最近的地面上（找不到就用点击原值，A* 的 nearest
    还会再吸附一次）。设置成功立刻重规划；返回 err 带不可达诊断。
    """
    dbg.touch()
    d = await _body(request)
    with dbg.lock:
        if not dbg.ensure():
            return JSONResponse({"ok": False, "err": "定位器没起来"})
        try:
            x = float(d.get("x"))
            y = float(d.get("y"))
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "err": "坐标不是数字"})
        # 编码图宽固定 1100，等比缩放回全分辨率帧坐标（x/y 同一系数）
        k = dbg._frame_w / 1100.0
        wpt = (dbg.ov.loc.to_world(x * k, y * k)
               if dbg.ov is not None else None)
        if wpt is None:
            return JSONResponse({"ok": False,
                                 "err": "相机还没就绪（定位丢失），先等画面出现再点"})
        wx, wy = float(wpt[0]), float(wpt[1])
        hit = dbg.nav.md.ground_at(wx, wy, tol=60.0)
        dbg.goal = (wx, float(hit[1]) if hit else wy)
        dbg.auto_run = False     # 换目标：自动寻路停掉，重新规划后再按
        dbg._log(f"目标设为 ({dbg.goal[0]:.0f},{dbg.goal[1]:.0f})"
                 + ("（已吸附地面）" if hit else "（未吸附地面，A* 会就近吸附）"))
    ok = dbg.replan()
    return JSONResponse({"ok": ok, "err": dbg.err, "goal": list(dbg.goal),
                         "state": dbg.state()})


@router.post("/api/navdbg/goal_top")
async def goal_top():
    """目标恢复为默认的地图顶端。"""
    dbg.touch()
    with dbg.lock:
        if not dbg.ensure():
            return JSONResponse({"ok": False, "err": "定位器没起来"})
        dbg.goal = dbg.graph.top_goal()
        dbg.auto_run = False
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
    dbg.touch()
    dbg.auto_run = True
    dbg._replan_hist.clear()   # 新一次自动寻路：振荡检测从头计数
    dbg._same_replans = 0      # 卡死检测同样从头计数
    dbg._recover_reset()       # 自动纠错计数同样从头计数
    # 每次点「自动寻路」都从当前人物位置重规划：旧计划可能是站在地面时
    # 算的，人后来爬到绳上再点就只会继续执行够不着的 WALK 步。
    if not dbg.replan():
        dbg.auto_run = False
        return JSONResponse({"ok": False, "msg": dbg.err, "state": dbg.state()})
    ok, msg = dbg.step()
    if not ok:
        dbg.auto_run = False
    return JSONResponse({"ok": ok, "msg": msg, "state": dbg.state()})


@router.post("/api/navdbg/skip")
async def skip():
    dbg.touch()
    dbg.skip()
    return JSONResponse({"ok": True, "state": dbg.state()})


@router.post("/api/navdbg/stop")
async def stop():
    dbg.touch()
    with dbg.lock:
        dbg._halt("页面上点了急停")
        dbg.auto_run = False
        dbg._auto_next = False
        dbg.settle_deadline = 0.0
        dbg.settle_until = 0.0
    return JSONResponse({"ok": True, "state": dbg.state()})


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
    root = ROOT / "mapdata"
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
            msg = "已删除地图匹配；框选区域保留，重新框选后会自动匹配"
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
            dbg.cfg["hud_box_manual"] = None
            dbg.cfg["hud_box_frame"] = None
            dbg.cfg["map_id"] = ""
            dbg.map_id = ""
            dbg._halt("删除小地图框选，等待重新匹配")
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
            dbg.err = "已删除小地图框选，请重新框选并匹配地图"
            msg = "已删除小地图框选，请重新框选并匹配地图"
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
            dbg._halt("重新框选小地图，等待重新匹配")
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
            dbg.err = "已保存框选，请重新匹配地图"
            msg = "已保存框选，请重新匹配地图"
        try:
            _save_cfg(dbg._cfg_file, dbg.cfg)
        except OSError as e:
            err = f"框选保存失败：{e}"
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
