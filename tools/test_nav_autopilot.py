# -*- coding: utf-8 -*-
"""自动寻路固化自测：把离线闭环 / 鲁棒性 / 按键时序 / 安全闸门 / 真机入口冒烟跑全。

不依赖：游戏窗口、YOLO 模型、CH9329 硬件、管理员权限，也**绝不往系统发真键**。
任何时候都能跑（包括游戏开着的时候）。提交前跑一遍，全绿才可提交：

    python tools/test_nav_autopilot.py

分段：
  [N1] 导航图拓扑：15/15 绳梯连通、顶端可达、path_ok、无不可行跳、steps 结构
  [N2] 物理模型独立性：模拟器(抛物线) 与 规划器(椭圆包络) 互为独立校验
  [N3] 按键时序：起跳点按 Alt、爬绳按上、down/up 配对、结束全松
  [N4] 安全闸门：失焦/定位丢失不发键、release_all 无残留、到达判定
  [N5] 7 组闭环鲁棒性：中心偏移/噪声/不同起点都要 reached（爬到顶端带）
  [N6] 真机入口冒烟：--dry-run / --once --shot 子进程 + wincap 导入安全
  [N7] observe 返回值拆分（消除裸坐标 tuple 歧义）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav import (MapData, NavGraph, jump_feasible, SimWorld,     # noqa: E402
                 sim_reachable, Pilot, AutoRunner, wincap)
from nav import driver as drv                                    # noqa: E402

MAP_ID = 102000000
DT = 0.033
START = (2265.0, 1935.0)

ok = 0
fail = 0


def check(title, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
    else:
        fail += 1
        print(f"  FAIL  {title}" + (f"  :: {detail}" if detail else ""))


def loads_json(stdout):
    """子进程 stdout 可能夹着库级打印行，从第一个 '{' 起截出 JSON。"""
    i = stdout.find("{")
    return json.loads(stdout[i:] if i >= 0 else stdout)


def run_case(graph, start=START, anchor_dy=0.0, noise=0.0, frames=4000):
    """用共享 NavGraph 跑一个离线闭环，返回 (res, world, runner)。"""
    md = graph.md
    world = SimWorld(md, start=tuple(start), noise=noise, anchor_dy=anchor_dy)

    def clock():
        world.advance(DT)
        return world.player_world(), None

    runner = AutoRunner(graph,
                        observe=lambda: world.player_world(),
                        send=world,
                        goal=graph.top_goal(),
                        fg=lambda: True,
                        focus=lambda: True,
                        tick=DT,
                        max_seconds=0,          # 离线用帧数兜底
                        anchor_dy=anchor_dy)
    res = runner.run(clock=clock, max_frames=frames)
    runner.pilot.release_all()
    return res, world, runner


# ---------------------------------------------------------------- [N1]
print("[N1] 导航图拓扑")
md = MapData(MAP_ID)
g = NavGraph(md)
check("15/15 绳梯全部连通上下层", g.stats["climb"] == g.stats["ropes"] == 15, g.stats)
check("节点/边数量合理", g.stats["nodes"] > 1000 and g.stats["edges"] > 10000, g.stats)
goal = g.top_goal()
check("top_goal 落在地图最顶端带", goal[1] < -500, goal)
ids, acts, cost = g.path((2264, 1839), goal)
check("从右下角到最顶端 A* 可达", ids is not None)
check("路径总代价有限", cost < float("inf") and cost > 0, cost)
check("path_ok 认可所有 jump", ids is not None and g.path_ok(ids, acts))
steps = g.steps(ids, acts) if ids else []
need = {"action", "from", "to", "dx", "dy"}
check("steps 结构字段齐全", all(need <= set(s) for s in steps), steps[:1])
check("规划器不含物理不可行的 jump",
      all(s.get("feasible", True) for s in steps if s["action"] == "jump"))
climbs = [s for s in steps if s["action"] == "climb"]
check("路径确实用到了爬绳/梯子", len(climbs) >= 3, len(climbs))
check("climb step 带 rope_x/rope/climb_dir",
      all({"rope_x", "rope", "climb_dir"} <= set(s) for s in climbs))
check("结构化 steps 数 < raw（接缝 walk 被合并）", len(steps) < len(acts),
      (len(steps), len(acts)))

# ---------------------------------------------------------------- [N2]
print("[N2] 物理模型独立性")
check("抛物线拒绝超过最大高度的跳", not sim_reachable(0, -400))
check("抛物线接受平地短跳", sim_reachable(80, 0))
check("椭圆包络拒绝又高又远的跳", not jump_feasible(160, -115))
check("两模型不是同一份代码（存在规划拒绝/模拟允许的跳）",
      any(not jump_feasible(dx, dy) and sim_reachable(dx, dy)
          for dx in (0, 40, 80, 120) for dy in (-20, -60, -100, -140)),
      "若全一致说明两者耦合了")
check("规划器认可的跳，模拟器都能落（否则闭环会卡死）",
      all(sim_reachable(dx, dy) for dx in (0, 40, 80, 120, 160)
          for dy in (-120, -90, -60, -30, 0, 40, 90)
          if jump_feasible(dx, dy)))

# ---------------------------------------------------------------- [N3]
print("[N3] 按键时序")
res0, world0, _ = run_case(g)
ev = world0.events                       # [(t, name, down)]
names_down = [n for (_t, n, d) in ev if d]
names_up = [n for (_t, n, d) in ev if not d]
check("闭环跑到了顶端带", res0["state"] == "reached", res0.get("state"))
check("起跳点按过 Alt(jump)", "jump" in names_down)
check("爬绳按过 上(up)", "up" in names_down)
check("左右方向键都用过", "left" in names_down and "right" in names_down)
check("用到的每个键最终都抬起了",
      all(n in names_up for n in set(names_down)),
      sorted(set(names_down) - set(names_up)))
check("结束时无键残留", not world0.held, world0.held)
# jump 是脉冲：按下后短时间内必有一次抬起
jt = [t for (t, n, d) in ev if n == "jump" and d]
ju = [t for (t, n, d) in ev if n == "jump" and not d]
check("Alt 是短脉冲而非长按",
      bool(jt) and all(any(0 <= u - d <= 0.15 for u in ju) for d in jt),
      (jt[:3], ju[:3]))

# ---------------------------------------------------------------- [N4]
print("[N4] 安全闸门")
class Rec:
    def __init__(self):
        self.ev = []

    def __call__(self, name, down):
        self.ev.append((name, bool(down)))

# 失焦：不发任何按下，先松键
rec = Rec()
r = AutoRunner(g, observe=lambda: [2264.0, 1839.0], send=rec,
               fg=lambda: False, focus=lambda: True, max_seconds=0)
st = r.step_once(dt=DT)
check("失焦返回 no_focus", st["state"] == "no_focus", st)
check("失焦时没有任何按下事件", not any(d for _n, d in rec.ev), rec.ev)

# 定位丢失：连续多帧都松键、不盲按
rec2 = Rec()
r2 = AutoRunner(g, observe=lambda: None, send=rec2,
                fg=lambda: True, focus=lambda: True, max_seconds=0)
r2.pilot._apply({"right"})                # 先按住一个键，模拟上一帧在走
rec2.ev.clear()
st2 = r2.step_once(pw=None, dt=DT)
check("定位丢失返回 lost", st2["state"] == "lost", st2)
check("定位丢失时松键（只有抬起没有按下）",
      bool(rec2.ev) and not any(d for _n, d in rec2.ev), rec2.ev)
check("lost 计数递增", r2.step_once(pw=None, dt=DT).get("lost", 0) == 2)

# Pilot.release_all 独立验证
rec3 = Rec()
p = Pilot(rec3)
p._apply({"left", "up", "jump"})
p.release_all()
check("release_all 后 _held 清空", not p._held)
check("release_all 每个键都发了抬起",
      sorted(n for n, d in rec3.ev if not d) == ["jump", "left", "up"], rec3.ev)

# 到达判定
check("进入顶端带算 reached",
      r._reached([goal[0] + 100, goal[1] + 40]))
check("离顶端还远不算 reached",
      not r._reached([goal[0], goal[1] + 500]))
check("x 偏太远不算 reached",
      not r._reached([goal[0] + 400, goal[1]]))

# ---------------------------------------------------------------- [N5]
print("[N5] 7 组闭环鲁棒性（每组都要爬到顶端带）")
CASES = [
    ("baseline",              START,        0.0,  0.0),
    ("anchor=96",             START,       96.0,  0.0),
    ("anchor + noise2",       START,       96.0,  2.0),
    ("anchor + noise5",       START,       96.0,  5.0),
    ("noise3 (无偏移)",       START,        0.0,  3.0),
    ("起点 x=2800",          (2800.0, 1935.0), 96.0, 2.0),
    ("起点 x=2100",          (2100.0, 1935.0), 96.0, 2.0),
]
for name, start, anch, noise in CASES:
    res, w, rr = run_case(g, start=start, anchor_dy=anch, noise=noise)
    check(f"[{name}] reached", res["state"] == "reached",
          f"state={res.get('state')} pos={res.get('pos')} min_y={res.get('min_y')}")
    check(f"[{name}] min_y 进入顶端带",
          res.get("min_y") is not None and res["min_y"] <= goal[1] + drv.GOAL_Y_TOL + 1,
          res.get("min_y"))
    check(f"[{name}] 重规划次数未耗尽",
          res.get("replans", 999) < drv.MAX_REPLAN, res.get("replans"))
    check(f"[{name}] 结束后无键残留", not w.held, w.held)

# ---------------------------------------------------------------- [N6]
print("[N6] 真机入口冒烟")
env = dict(os.environ, PYTHONIOENCODING="utf-8")
script = str(ROOT / "tools" / "nav_autorun.py")

# --dry-run 子进程：不发真键、不碰窗口
p = subprocess.run([sys.executable, script, "--dry-run", "--frames", "4000"],
                   cwd=str(ROOT), capture_output=True, text=True,
                   encoding="utf-8", errors="replace", env=env, timeout=180)
check("nav_autorun --dry-run 退出码 0", p.returncode == 0,
      (p.stdout or "")[-300:] + (p.stderr or "")[-300:])
try:
    d = loads_json(p.stdout)
    check("--dry-run 结果为 reached", d.get("state") == "reached", d.get("state"))
    check("--dry-run 记录了 final_feet / events",
          "final_feet" in d and "events" in d, list(d))
except Exception as e:                                   # noqa: BLE001
    check("--dry-run 输出是合法 JSON", False, str(e))

# --once --shot：用真实截图验证 抓屏(替身)->定位->规划->叠图 全链路，不发键
shot = ROOT / ".image" / "nav" / "shot.jpg"
if shot.exists():
    with tempfile.TemporaryDirectory(prefix="maple-nav-once-") as td:
        out = str(Path(td) / "once.png")
        p2 = subprocess.run([sys.executable, script, "--once", "--shot", str(shot),
                             "--overlay-out", out],
                            cwd=str(ROOT), capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env, timeout=120)
        check("--once --shot 退出码 0", p2.returncode == 0,
              (p2.stdout or "")[-300:] + (p2.stderr or "")[-300:])
        try:
            d2 = loads_json(p2.stdout)
            check("真实截图定位出人物世界坐标",
                  d2.get("player_world_center") is not None, d2.get("player_world_center"))
            check("真实截图能规划到顶端", d2.get("reachable") is True, d2.get("reachable"))
            check("path_ok 认可真实截图规划出的路", d2.get("path_ok") is True)
            check("overlay 叠加图已写出", Path(out).exists() and Path(out).stat().st_size > 0)
            check("anchor 校准：脚底落在地面容差内",
                  d2.get("feet_nearest_ground_y") is not None
                  and abs(d2.get("feet_ground_gap", 999)) <= 90,
                  d2.get("feet_ground_gap"))
        except Exception as e:                               # noqa: BLE001
            check("--once 输出是合法 JSON", False, str(e))
else:
    print("  (跳过 --once --shot：真实截图 .image/nav/shot.jpg 不在本机)")

# wincap 平台模块导入安全 + 探测函数不抛异常
check("wincap 可安全导入（非 Windows/无 pywin32 也不炸）", hasattr(wincap, "WIN32_OK"))
try:
    a = wincap.is_admin()
    h = wincap.find_window()
    check("wincap.is_admin() 返回 bool/None", a is None or isinstance(a, bool), a)
    check("wincap.find_window() 不抛异常", True)
except Exception as e:                                       # noqa: BLE001
    check("wincap 探测函数不抛异常", False, str(e))

# ---------------------------------------------------------------- [N7]
print("[N7] observe 返回值拆分")
S = AutoRunner._split_observe
check("(player_world, frame) 二元组", S(([1.0, 2.0], "F")) == ([1.0, 2.0], "F"))
check("(None, frame) 定位丢失", S((None, "F")) == (None, "F"))
check("直接返回 list 坐标", S([1.0, 2.0]) == ([1.0, 2.0], None))
check("直接返回裸 tuple 坐标不被误拆", S((1.0, 2.0)) == ((1.0, 2.0), None))
check("直接返回 None", S(None) == (None, None))
check("((x,y), None) 二元组", S(((10.0, 20.0), None)) == ((10.0, 20.0), None))

# ---------------------------------------------------------------- [N8]
print("[N8] 小地图 HUD 自适应（窗口高度/UI 换肤使面板漂移）")
# 用入库的 canvas 合成一张 HUD 面板上移 31px 的帧：不依赖 .image 里的截图，
# 复现真机 1366x768 窗口「粉红边框探测失败 → 参考框框到主画面」的场景。
import cv2                                                     # noqa: E402
import numpy as np                                             # noqa: E402
from nav.minilocator import MinimapLocator                      # noqa: E402
mini = MinimapLocator(MAP_ID, quiet=True)
shift = 31
fake = np.full((768, 1366, 3), 128, np.uint8)
# 从 canvas 取一块 208x110 真内容贴到上移后的位置，模拟 HUD 面板整体漂移
win = cv2.cvtColor(mini.canvas[86:86 + 110, 2:2 + 208], cv2.COLOR_GRAY2BGR)
# 贴一个玩家黄点（BGR 黄：r>230 g>200 b<110），否则 _player_dot 找不到 → ok=False
cv2.circle(win, (100, 60), 3, (0, 255, 255), -1)
y0 = 104 - shift
fake[y0:y0 + 110, 9:9 + 208] = win
check("合成帧里粉红边框探测确实失败（触发回退）", mini._find_hud(fake) is None)
approx = [9, 104, 217, 214]
hit = mini._auto_hud(fake, approx)
check("自适应滑窗找回上移后的 HUD 内容区",
      hit is not None and abs(hit[1] - y0) <= 3, hit)
o = mini.locate(fake)
check("漂移帧 mini_ok 恢复为 True", o["ok"] is True, o["conf"])
check("漂移帧置信高于 0.6", o["conf"] >= 0.60, o["conf"])
check("漂移帧仍解出世界坐标/相机初值",
      o["world"] is not None and o["camera_M"] is not None)
# 稳态缓存：第 2 帧起不再重扫，耗时应与常规量级相当
t0 = __import__("time").perf_counter()
for _ in range(10):
    mini.locate(fake)
dt_ms = (__import__("time").perf_counter() - t0) * 1000 / 10
check("命中后缓存生效，稳态 < 5ms/帧", dt_ms < 5.0, f"{dt_ms:.2f}ms")

# ---------------------------------------------------------------- 汇总
print(f"\n{'=' * 52}\n自动寻路自测：{ok} ok / {fail} fail"
      + ("" if fail == 0 else f"  ← 有 {fail} 项没过！"))
sys.exit(1 if fail else 0)
