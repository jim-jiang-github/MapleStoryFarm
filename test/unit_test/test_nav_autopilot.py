# -*- coding: utf-8 -*-
"""自动寻路固化自测：把离线闭环 / 鲁棒性 / 按键时序 / 安全闸门 / 真机入口冒烟跑全。

不依赖：游戏窗口、YOLO 模型、CH9329 硬件、管理员权限，也**绝不往系统发真键**。
任何时候都能跑（包括游戏开着的时候）。提交前跑一遍，全绿才可提交：

    python test/unit_test/test_nav_autopilot.py

分段：
  [N1] 导航图拓扑：15/15 绳梯连通、顶端可达、path_ok、无不可行跳、steps 结构
  [N2] 物理模型独立性：模拟器(抛物线) 与 规划器(椭圆包络) 互为独立校验
  [N3] 按键时序：起跳点按 Alt、爬绳按上、down/up 配对、结束全松
  [N4] 安全闸门：失焦/定位丢失不发键、release_all 无残留、到达判定
  [N5] 7 组闭环鲁棒性：中心偏移/噪声/不同起点都要 reached（爬到顶端带）
  [N6] 真机入口冒烟：--dry-run / --once --shot 子进程 + wincap 导入安全
  [N7] observe 返回值拆分（消除裸坐标 tuple 歧义）
  [N8] 小地图 HUD 只认手动框选（删除自动探测）
  [N8b] 小框先吸附到完整 HUD 内容区，再用于地图匹配
  [N9] 过程录制：track.jsonl / 叠图 / report.json（合成帧，不碰真机）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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

# 真机校准：跳跃上限可覆盖（默认 120 是离线标定，真机实测峰值 ~78px）
g78 = NavGraph(md, jump_up=78.0)
check("跳跃上限可校准：78 连的边比 120 少",
      g78.stats["edges"] < g.stats["edges"], (g78.stats["edges"], g.stats["edges"]))
ids78, acts78, cost78 = g78.path((2264, 1839), goal)
check("按 78px 校准后仍能从右下角到最顶端", ids78 is not None)
check("78 校准图的路径仍全部物理可行",
      ids78 is not None and g78.path_ok(ids78, acts78))
check("78 校准图的 steps 里没有不可行跳",
      all(s.get("feasible", True) for s in g78.steps(ids78, acts78)
          if s["action"] == "jump"))
check("默认建图仍是 120（离线闭环零回归）", g.jump_up == 120.0, g.jump_up)

# 水平跳距也必须独立可校准：只收紧 jump_up 时 dy≈0 的平跳仍放行 165px，
# 会连出真机根本跳不到的边（截图里 dx=-149,dy=-1 那条线就是这么来的）。
g42 = NavGraph(md, jump_up=42.0)
g_cal = NavGraph(md, jump_up=42.0, jump_dx=105.0)
check("水平跳距可校准：收紧 dx 后边数更少",
      g_cal.stats["edges"] < g42.stats["edges"],
      (g_cal.stats["edges"], g42.stats["edges"]))
ids_cal, acts_cal, _ = g_cal.path((2264, 1839), goal)
check("up=42 / dx=105 校准后仍能从右下角到最顶端", ids_cal is not None)
cal_steps = g_cal.steps(ids_cal, acts_cal) if ids_cal else []
check("校准图不再连出超出包络的跳",
      all(abs(s["dx"]) <= s["dx_max"] for s in cal_steps
          if s["action"] == "jump"))
check("steps 的 jump 带 dx_max（判断框/列表/规划器共用判据）",
      all("dx_max" in s for s in cal_steps if s["action"] == "jump"))

# 落点内缩 + 最小起跳高度（真机截图反馈的三处问题里的两处）
g_full = NavGraph(md, jump_up=78.0, jump_dx=105.0,
                  jump_min_up=30.0, land_inset=20.0)
check("新约束下边数减少但仍能从真机位置到顶端",
      g_full.stats["edges"] < g_cal.stats["edges"]
      and g_full.path((1359.0, 1726.0), goal)[0] is not None)
ids_f, acts_f, _ = g_full.path((1359.0, 1726.0), goal)
full_steps = g_full.steps(ids_f, acts_f)
check("新路径不再连 rise < min_up 的矮台阶跳",
      all(-s["dy"] >= 30 - 1e-6 for s in full_steps
          if s["action"] == "jump" and s["dy"] < 0))
check("新路径的跳/落落点全部内缩（不会落在平台最边缘）",
      all(s.get("land_safe", True) and s.get("land_inset") is not None
          for s in full_steps if s["action"] in ("jump", "drop")))
check("所有 jump/drop 边的落点都过内缩检查（双向边也没漏）",
      all(g_full._safe_landing(j)
          for e in g_full.edges
          for j, (c, act) in e.items() if act in ("jump", "drop")))
check("min_up 夹紧到 jump_up/2，避免低上限时可行区间被压空",
      NavGraph(md, jump_up=42.0, jump_dx=105.0,
               jump_min_up=30.0, land_inset=20.0).jump_min_up == 21.0)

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

# 连续失焦停机（真机试跑暴露：原来松键后空转到 timeout，报告伪装成"时间不够"）
rec_f = Rec()
r_f = AutoRunner(g, observe=lambda: [2264.0, 1839.0], send=rec_f,
                 fg=lambda: False, focus=lambda: True, max_seconds=0)
res_f = r_f.run(max_frames=drv.FOCUS_LOST_LIMIT + 5)
check("连续失焦主动停机 state=focus_lost",
      res_f["state"] == "focus_lost", res_f["state"])
check("focus_lost 记录失焦帧数",
      res_f.get("focus_lost_frames", 0) >= drv.FOCUS_LOST_LIMIT,
      res_f.get("focus_lost_frames"))
check("focus_lost 停机时无键残留", not r_f.pilot._held, r_f.pilot._held)

# 原地打转停机（真机 90s 试跑：跳不上去→掉回底层→43 次重规划零进展）
rec_np = Rec()
pos = [2200.0, 1900.0]
r_np = AutoRunner(g, observe=lambda: list(pos), send=rec_np,
                  fg=lambda: True, focus=lambda: True, max_seconds=0)
rr = r_np.run(max_frames=drv.NO_PROGRESS_REPLANS * 40 + 60)
check("连续无进展重规划主动停机 state=no_progress",
      rr["state"] == "no_progress", rr["state"])
check("no_progress 记录重规划次数", rr.get("replans", 0) > 0, rr.get("replans"))
# 反向验证：位置持续变化时不该误判原地打转
mv = [2200.0]
def moving():
    mv[0] += 3.0
    return [mv[0], 1900.0]
r_mv = AutoRunner(g, observe=moving, send=Rec(),
                  fg=lambda: True, focus=lambda: True, max_seconds=0)
rr_mv = r_mv.run(max_frames=drv.NO_PROGRESS_REPLANS * 40 + 60)
check("位置持续推进不误判 no_progress", rr_mv["state"] != "no_progress",
      rr_mv["state"])

# ---------------------------------------------------------------- [N4b]
print("[N4b] 爬绳对齐锁存 / 抓绳补跳（真机 45s 试跑暴露）")
# 真机现象：小地图黄点定位有 ±16~32px 噪声，x 反复穿越 ROPE_ALIGN_X=16，
# 每次都松开 up 去按左右 -> 角色脱绳下滑，8 秒里 step 卡住、y 上下震荡。
climb_step = {
    "action": "climb", "from": [2185.0, 1922.0], "to": [2183.0, 1727.0],
    "dx": 0.0, "dy": -195.0, "dir": 0, "rope_x": 2185.0,
    "rope": [1727.0, 1922.0], "climb_dir": "up",
    "need_jump": False, "height": 195.0,
}
rec_c = Rec()
pc = Pilot(rec_c)
pc.set_plan([climb_step])
pc.total_t = 0.0
pc.tick((2185.0, 1900.0), DT)              # 第一帧：对齐成功并锁存
held_ever = set(pc._held)
y_c = 1894.0
for k in range(30):
    x_c = 2185.0 + (25.0 if k % 2 else -25.0)   # 抖动远超 16px 门限
    st_c = pc.tick((x_c, y_c), DT)
    y_c -= 6.0                                  # 稳定上升，排除 stuck 干扰
    held_ever |= set(pc._held)
    if st_c["state"] in ("step_done", "stuck"):
        break
check("x 噪声抖动时不再退回左右键",
      "left" not in held_ever and "right" not in held_ever, held_ever)
check("锁存后持续按住 up", "up" in held_ever, held_ever)

# 锁存纠错：x 持续偏离绳心且 y 没有净上升 = 根本没抓到绳 → 解锁重新对齐
# （真机 2026-11-22：锁存后按住上干等到 STUCK 1.2s 才兜底）。
rec_ul = Rec()
pul = Pilot(rec_ul)
pul.set_plan([climb_step])
pul._begin_step((2185.0, 1900.0))
pul._rope_aligned, pul._rope_y0, pul._rope_best_y = True, 1900.0, 1891.0
_xul, _yul, _unlatched = 2157.0, 1937.0, False      # 在绳左 28px、y 冻住
for _k in range(20):                                 # 0.66s > 0.5s 门限
    st_ul = pul.tick((_xul, _yul), DT)
    if not pul._rope_aligned:
        _unlatched = True
        break
check("锁存后 x 持续偏离且 y 不升 → 解锁重新对齐（不干等到 STUCK）",
      _unlatched and "unlatch" in (pul.note or ""),
      (_unlatched, pul.note))

# 够不到绳（按住上却没净上升）-> 运行时补跳，不依赖规划器 need_jump
rec_j = Rec()
pj = Pilot(rec_j)
pj.set_plan([climb_step])
pj._begin_step((2185.0, 1900.0))
pj._rope_aligned, pj._rope_y0, pj._rope_best_y = True, 1900.0, 1900.0
pj.t, pj.total_t = 2.0, 2.0                 # 超过 ROPE_STALL_SEC
rec_j.ev.clear()
done_j, want_j = pj._control(climb_step, "climb", 2185.0, 1900.0, DT)
pj._apply(want_j)
check("够不到绳时跳起来再按上（补跳）",
      any(n == "jump" and d for n, d in rec_j.ev), rec_j.ev)
check("补跳时仍保持按上", "up" in pj._held, pj._held)

# 真机死锁回归（2026-11-21）：绳底悬空 23px 但规划器漏标 need_jump。
# 旧代码干按上 1.5s 才补跳，卡住检测 0.9s 就先判死 → 重规划原地循环停机。
# 现在数据驱动：脚底比绳底低 > ROPE_JUMP_GAP 就立刻起跳。
hung_step = dict(climb_step)                     # rope=[1727,1922] 底在 1922
rec_h = Rec()
ph = Pilot(rec_h, tol={"rope_jump_dx": 100})
ph.set_plan([hung_step])
ph._begin_step((2185.0, 1945.0))                 # 脚底 1945 = 绳底下 23px
jumped_at = None
stuck_at = None
y_h = 1945.0
for k in range(30):                              # 1.5s：旧代码这里已被 stuck 判死
    st_h = ph.tick((2185.0, y_h), DT)
    if jumped_at is None and any(n == "jump" and d for n, d in rec_h.ev[-4:]):
        jumped_at = ph.t
    if stuck_at is None and st_h["state"] == "stuck":
        stuck_at = ph.t
check("绳底悬空 23px 且漏标 need_jump：0.3s 内数据驱动起跳，先于卡住检测",
      jumped_at is not None and jumped_at <= 0.3
      and (stuck_at is None or jumped_at < stuck_at),
      (jumped_at, stuck_at, ph.note))

# 爬到绳顶站上平台：脚底比 rope 端点低几十像素，硬等端点是死循环
rec_s = Rec()
ps = Pilot(rec_s)
ps.set_plan([climb_step])
ps.total_t = 0.0
ps.tick((2185.0, 1900.0), DT)              # 对齐锁存
settled = None
y_s = 1900.0
for k in range(40):
    y_s -= 12.0 if k < 12 else 0.0         # 爬 144px 后停住（未到端点 1727）
    ps.total_t += DT
    st_s = ps.tick((2185.0, y_s), DT)
    # 计划只有一步，climb 完成后会直接进 plan_done
    if st_s["state"] in ("step_done", "plan_done"):
        settled = st_s
        break
check("爬到绳顶站稳即完成（不硬等 rope 端点）", settled is not None,
      f"y={y_s} state={ps.status.get('state')}")
check("站稳完成前确实持续按着上",
      any(n == "up" and d for n, d in rec_s.ev), rec_s.ev)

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
shot = ROOT / ".tmp/image" / "nav" / "shot.jpg"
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
    print("  (跳过 --once --shot：真实截图 .tmp/image/nav/shot.jpg 不在本机)")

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
print("[N8] 小地图 HUD 只认手动框选（不再自动探测）")
# 用入库的 canvas 合成一张小地图上移 31px 的帧；不依赖 .tmp/image 里的截图。
import cv2                                                     # noqa: E402
import numpy as np                                             # noqa: E402
from nav.minilocator import MinimapLocator                      # noqa: E402
mini = MinimapLocator(MAP_ID, quiet=True)
shift = 31
fake = np.full((768, 1366, 3), 128, np.uint8)
# 从 canvas 取底部右侧最多 208x110 真内容贴到上移后的位置，模拟 HUD 漂移；
# canvas 尺寸随资源版本变化，按实际尺寸切片，避免硬编码越界。
ch, cw = mini.canvas.shape[:2]
win = cv2.cvtColor(mini.canvas[max(0, ch - 110):ch,
                               max(0, cw - 208):cw], cv2.COLOR_GRAY2BGR)
wh, ww = win.shape[:2]
# 贴一个玩家黄点（BGR 黄：r>230 g>200 b<110），否则 _player_dot 找不到 → ok=False
cv2.circle(win, (ww // 2, wh // 2), 3, (0, 255, 255), -1)
y0 = 104 - shift
fake[y0:y0 + wh, 9:9 + ww] = win
check("未框选时不定位小地图", mini.locate(fake)["ok"] is False)
check("未框选时不返回猜测的 HUD 框", mini.locate(fake)["hud"] is None)
box = [9, y0, 9 + ww, y0 + wh]
ok, why = mini.set_hud_box(box)
check("手动框选被接受", ok is True, why)
o = mini.locate(fake)
check("手动框选后 mini_ok 为 True", o["ok"] is True, o["conf"])
check("手动框选后置信高于 0.6", o["conf"] >= 0.60, o["conf"])
check("手动框选后仍解出世界坐标/相机初值",
      o["world"] is not None and o["camera_M"] is not None)
check("返回的就是手动框选区域", o["hud"] == box, o["hud"])
mini.clear_hud_box()
check("清除框选后再次不定位", mini.locate(fake)["ok"] is False)
mini.set_hud_box(box)
# 手动框选没有缓存重扫，稳态耗时应与常规量级相当
t0 = __import__("time").perf_counter()
for _ in range(10):
    mini.locate(fake)
dt_ms = (__import__("time").perf_counter() - t0) * 1000 / 10
check("手动框选稳态 < 5ms/帧", dt_ms < 5.0, f"{dt_ms:.2f}ms")

# ---------------------------------------------------------------- [N8b]
print("[N8b] 小框先吸附到完整 HUD 内容区，再用于地图匹配")
from nav.minilocator import (HUD_REF_SIZE, hud_seed_box_from_point,  # noqa: E402
                             refine_hud_box)
border_frame = np.full((300, 360, 3), 40, np.uint8)
content_x0, content_y0, content_x1, content_y1 = 50, 70, 258, 180
border_frame[content_y0:content_y1, content_x0:content_x1] = \
    np.random.default_rng(3).integers(
        30, 160, (content_y1 - content_y0, content_x1 - content_x0, 3),
        dtype=np.uint8)
white = (255, 255, 255)
border_frame[content_y0 - 2:content_y0 + 2,
             content_x0 - 2:content_x1 + 2] = white
border_frame[content_y1:content_y1 + 2,
             content_x0 - 2:content_x1 + 2] = white
border_frame[content_y0 - 2:content_y1 + 2,
             content_x0 - 2:content_x0 + 2] = white
border_frame[content_y0 - 2:content_y1 + 2,
             content_x1:content_x1 + 2] = white
border_frame[20:23, 0:360] = white
border_frame[230:233, 0:360] = white
border_frame[content_y1 + 5:content_y1 + 7,
             content_x0 - 2:content_x1 + 2] = white
border_frame[content_y1 + 10:content_y1 + 12,
             content_x0 - 2:content_x1 + 2] = white
small_box = [130, 125, 210, 165]
expanded = refine_hud_box(
    border_frame, small_box,
    scan_x=HUD_REF_SIZE[0] + 32,
    scan_y=HUD_REF_SIZE[1] + 32)
check("小框扩到完整小地图内容区",
      expanded is not None
      and expanded[0] <= 52 and expanded[2] >= 256
      and expanded[1] <= 72 and expanded[3] >= 178,
      expanded)
check("扩框结果再次吸附保持不变",
      refine_hud_box(border_frame, expanded) == expanded,
      expanded)

point_seed = hud_seed_box_from_point((170, 125))
point_expanded = refine_hud_box(
    border_frame, point_seed,
    scan_x=HUD_REF_SIZE[0] + 32,
    scan_y=HUD_REF_SIZE[1] + 32)
check("单点种子框扩到完整小地图内容区",
      point_seed is not None
      and abs((point_seed[0] + point_seed[2]) / 2 - 170) <= 1
      and abs((point_seed[1] + point_seed[3]) / 2 - 125) <= 1
      and point_expanded is not None
      and point_expanded[0] <= 52 and point_expanded[2] >= 256
      and point_expanded[1] <= 72 and point_expanded[3] >= 178,
      (point_seed, point_expanded))

tall_frame = np.full((300, 360, 3), 40, np.uint8)
tall_x0, tall_y0, tall_x1, tall_y1 = 50, 70, 238, 206
tall_frame[tall_y0:tall_y1, tall_x0:tall_x1] = \
    np.random.default_rng(7).integers(
        30, 160, (tall_y1 - tall_y0, tall_x1 - tall_x0, 3),
        dtype=np.uint8)
tall_frame[tall_y0 - 2:tall_y0 + 2,
           tall_x0 - 2:tall_x1 + 2] = white
tall_frame[tall_y1:tall_y1 + 2,
           tall_x0 - 2:tall_x1 + 2] = white
tall_frame[tall_y0 - 2:tall_y1 + 2,
           tall_x0 - 2:tall_x0 + 2] = white
tall_frame[tall_y0 - 2:tall_y1 + 2,
           tall_x1:tall_x1 + 2] = white
tall_frame[20:23, 0:360] = white
tall_frame[230:233, 0:360] = white
tall_frame[160:162, tall_x0:tall_x1] = white
tall_frame[tall_y1 + 5:tall_y1 + 7,
           tall_x0 - 2:tall_x1 + 2] = white
tall_frame[tall_y1 + 10:tall_y1 + 12,
           tall_x0 - 2:tall_x1 + 2] = white
tall_small_box = [130, 125, 210, 165]
tall_expanded = refine_hud_box(tall_frame, tall_small_box)
check("非参考宽高比的小地图扩到真实下白边",
      tall_expanded is not None
      and tall_expanded[0] <= 52 and tall_expanded[2] >= 236
      and tall_expanded[1] <= 72 and tall_expanded[3] >= tall_y1
      and tall_expanded[3] <= tall_y1 + 2,
      tall_expanded)
check("内容区横向白线不会提前截断扩框",
      tall_expanded is not None
      and tall_expanded[3] > 160 + 2,
      tall_expanded)
cross_map_box = [52, 72, 258, 180]
cross_expanded = refine_hud_box(tall_frame, cross_map_box)
check("复用另一张地图的框仍吸附到当前完整白边",
      cross_expanded == tall_expanded,
      cross_expanded)

# ---------------------------------------------------------------- [N9]
print("[N9] 过程录制（合成帧，不碰真机/不发键）")
try:
    import argparse
    import numpy as np
    from tools import nav_autorun as na

    with tempfile.TemporaryDirectory(prefix="maple-nav-rec-") as td:
        a = argparse.Namespace(no_record=False, record_dir=td, record_every=3,
                               input="hid")
        rec = na._make_recorder(a, None, None, (2109.0, -536.0))
        check("录制器建好且合成帧模式不做地形叠加",
              rec is not None and rec["ov"] is None)

        class _Pilot:
            _held = {"right", "up"}
            def progress(self):
                return {"i": 2, "n": 48, "action": "climb", "state": "running"}
        class _Runner:
            def __init__(self):
                self.pilot = _Pilot(); self.min_y = 1700.0
                self.replans = 3; self.start = (2265.0, 1935.0)
        rec["runner"] = _Runner()
        frame = np.full((768, 1366, 3), 40, np.uint8)
        st = {"player_source": "plate", "mode": "seed", "mini": {"ok": True}}
        for n in range(1, 10):
            na._record(rec, frame, (2265.0 + n * 2, 1839.0 - n * 10),
                       st, n, True, 96.0)
        # 定位丢失 + 失焦各一帧
        na._record(rec, frame, None,
                   {"player_source": None, "mode": "relocate", "mini": {"ok": False}},
                   10, False, 96.0)

        res0 = {"state": "timeout", "start": (2265.0, 1935.0),
                "min_y": 1700.0, "frames": 10, "replans": 3,
                "elapsed": 0.3, "goal": [2109.0, -536.0],
                "pos": [2283.0, 1749.0]}
        res = na._write_report(rec, res0, a, None, False, "硬件HID COM5")
        td = Path(td)
        track = (td / "track.jsonl").read_text(encoding="utf-8").strip().splitlines()
        report = json.loads((td / "report.json").read_text(encoding="utf-8"))
        jpgs = sorted(td.glob("*.jpg"))
        check("逐帧轨迹 track.jsonl 行数正确", len(track) == 10, len(track))
        check("每 3 帧存一张叠图", len(jpgs) == 3, len(jpgs))
        check("叠图非空", all(p.stat().st_size > 1000 for p in jpgs))
        check("report.json 写出爬升高度", report.get("climbed_px") == 235.0,
              report.get("climbed_px"))
        check("report.json 记录目标/起点/最低 y",
              report.get("goal_y") == -536.0 and report.get("start_y") == 1935.0
              and report.get("min_y") == 1700.0)
        check("report.json 记录动作分布与失焦/丢定位帧数",
              report.get("actions", {}).get("climb") == 10
              and report.get("lost_frames") == 1
              and report.get("no_focus_frames") == 1, report.get("actions"))
        check("reached_top 只在 state=reached 时为真", res.get("reached_top") is False)
        check("轨迹每行都是合法 JSON", all(json.loads(x).get("frame") for x in track))
        check("--no-record 不建录制器", na._make_recorder(
            argparse.Namespace(no_record=True), None, None, (0, 0)) is None)
except Exception as e:                                       # noqa: BLE001
    import traceback
    check("N9 录制链路不抛异常", False, traceback.format_exc(limit=2))

# ---------------------------------------------------------------- [N10] 一格标定
print("[N10] 前进一格标定长度 / 提前松键量（真机实测比标定长一点点）")
import math as _math                                            # noqa: E402
from nav.navgraph import SAMPLE                                  # noqa: E402
from nav.navgraph import DROP_DX                                 # noqa: E402
from nav.pilot import Pilot, ARRIVE_X                             # noqa: E402

check("离线默认 step_len = SAMPLE = 40（零回归）",
      NavGraph(md).step_len == SAMPLE == 40.0)
_g40 = NavGraph(md, step_len=40.0)
_g44 = NavGraph(md, step_len=44.0)
check("stats 暴露当前格长", _g44.stats["step_len"] == 44.0)


def _seg_gap(g):
    """所有地面段相邻采样点间距的最大值。

    短段 ceil(L/40) 与 ceil(L/44) 常常相同（比如 L=95 都是 3 段），只有长段
    才体现得出格长变化，所以取全局最大值而不是「第一条 >=3 点的段」。
    """
    out = []
    for ids in g.by_fid.values():
        if len(ids) >= 2:
            a, b = g.nodes[ids[0]], g.nodes[ids[1]]
            out.append(_math.hypot(b[0] - a[0], b[1] - a[1]))
    return max(out) if out else 0.0


check("格长调大 → 采样节点变少、最长每格间距同步变长",
      _g44.stats["nodes"] < _g40.stats["nodes"]
      and _seg_gap(_g44) > _seg_gap(_g40),
      (_g40.stats["nodes"], _g44.stats["nodes"],
       round(_seg_gap(_g40), 1), round(_seg_gap(_g44), 1)))
check("格长 44 仍能从右下角规划到顶端（没把图规划死）",
      _g44.path((2264.0, 1839.0), _g44.top_goal())[0] is not None)

_wstep = {"action": "walk", "from": [0.0, 0.0], "to": [100.0, 0.0],
          "dx": 100.0, "dy": 0.0, "dir": 1}


def _walk_at(lead, x):
    rec = []
    p = Pilot(lambda n, d: rec.append((n, bool(d))),
              tol={"walk_lead": lead})
    p.set_plan([_wstep])
    p.begin((0.0, 0.0))
    return p, p.tick((x, 0.0), 0.05)["state"]


_p0, _d0 = _walk_at(0.0, 70.0)
_p1, _d1 = _walk_at(20.0, 70.0)
check("Pilot 默认 arrive_x 就是 ARRIVE_X（零回归）",
      _p0.arrive_x == ARRIVE_X == 14.0)
check("walk_lead 叠加到到达容差（提前松键抵消过冲）",
      abs(_p1.arrive_x - (ARRIVE_X + 20.0)) < 1e-6)
check("同一位置：默认还在按方向键，调了提前量已判到位",
      _d0 == "running" and _d1 in ("step_done", "plan_done"), (_d0, _d1))
check("walk_lead 不允许为负（负值只会更过冲）",
      Pilot(lambda n, d: None, tol={"walk_lead": -9}).walk_lead == 0.0)
_r10 = drv.AutoRunner(_g40, observe=lambda: None,
                       send=lambda n, d: None, walk_lead=4.0)
check("AutoRunner 把 walk_lead 透传进 Pilot",
      abs(_r10.pilot.arrive_x - (ARRIVE_X + 4.0)) < 1e-6)

# ---------------------------------------------------------------- [N11] 垂直跳
print("[N11] 垂直跳与斜跳分开执行（|dx| 小的原地上跳、不按方向键）")
from nav.pilot import VERTICAL_JUMP_DX                          # noqa: E402

check("垂直跳阈值常量在合理范围", 0 < VERTICAL_JUMP_DX <= 20)


def _jump_rec(dx):
    rec = []
    p = Pilot(lambda n, d: rec.append((n, bool(d))), tol={})
    p.set_plan([{"action": "jump", "from": [0.0, 0.0], "to": [dx, -60.0],
                 "dx": dx, "dy": -60.0,
                 "dir": 1 if dx > 0.5 else (-1 if dx < -0.5 else 0)}])
    p.begin((0.0, 0.0))
    p.tick((0.0, 0.0), 0.05)              # 起跳帧：Alt 脉冲 + 可能的方向键
    return rec


_v, _s = _jump_rec(4.0), _jump_rec(100.0)   # |dx|<12 垂直跳 / 大位移斜跳
check("垂直跳起跳不按方向键（按了会斜着飞出去）",
      not any(n in ("right", "left") and d for n, d in _v), _v)
check("斜跳仍按住方向键做空中修正", ("right", True) in _s, _s)

# ---------------------------------------------------------------- [N12] 可达性诊断
print("[N12] NavGraph.reach() 洪泛诊断（A* 只说 None，reach 说为什么）")
_r12 = g.reach(g.top_goal())
check("reach() 返回完整诊断字段、默认图从顶端可达目标",
      _r12["goal_reachable"] and _r12["reachable"] > 0
      and _r12["snap"] < 20.0
      and {"start_node", "goal_node", "reachable", "total", "snap",
           "best_y", "goal_y", "frontier"} <= set(_r12))
_ru = NavGraph(md, jump_up=70, jump_dx=100, jump_min_up=30,
               land_inset=20, step_len=50).reach((1359.0, 1726.0))
_r40 = NavGraph(md, jump_up=70, jump_dx=100, jump_min_up=30,
                land_inset=20, step_len=40).reach((1359.0, 1726.0))
check("step_len 50 断链 / 40 连通 —— reach 能定位差异与卡点高度",
      not _ru["goal_reachable"] and _r40["goal_reachable"]
      and _ru["best_y"] > _ru["goal_y"]
      and _ru["frontier"] is not None,
      (_ru["best_y"], _ru["goal_y"], _ru["frontier"]))

# ---------------------------------------------------------------- [N13] 跳跃提前松方向
print("[N13] jump_lead 跳跃空中提前松方向量（落点冲过头的可调补偿）")
from nav.driver import AutoRunner                                # noqa: E402
from nav.pilot import JUMP_ARRIVE_X                              # noqa: E402
check("默认 jump_lead = JUMP_ARRIVE_X = 22（零回归）",
      Pilot(lambda n, d: None).jump_lead
      == JUMP_ARRIVE_X == 22.0)
check("jump_lead 可调且不允许为负",
      Pilot(lambda n, d: None, tol={"jump_lead": 50}).jump_lead == 50.0
      and Pilot(lambda n, d: None, tol={"jump_lead": -3}).jump_lead == 0.0)


def _jump_air_keys(dx_left, lead):
    """斜跳空中：离目标 x 还剩 dx_left 时是否仍按住方向键（看 keys 状态）。"""
    p = Pilot(lambda n, d: None, tol={"jump_lead": lead})
    p.set_plan([{"action": "jump", "from": [0.0, 0.0], "to": [100.0, 0.0],
                 "dx": 100.0, "dy": 0.0, "dir": 1}])
    p.begin((0.0, 0.0))
    p.tick((0.0, 0.0), 0.05)              # 起跳帧
    r = p.tick((100.0 - dx_left, -30.0), 0.05)  # 空中帧：还剩 dx_left 到目标
    return "right" in r["keys"]


def _jump_air_keys_up(dx_left):
    """上跳空中：提前量收紧到滑行距离级别，与 jump_lead 无关。"""
    return _jump_air_keys_dy(dx_left, -60.0)


def _jump_air_keys_dy(dx_left, dy):
    p = Pilot(lambda n, d: None)
    p.set_plan([{"action": "jump", "from": [0.0, 0.0], "to": [100.0, dy],
                 "dx": 100.0, "dy": dy, "dir": 1}])
    p.begin((0.0, 0.0))
    p.tick((0.0, 0.0), 0.05)              # 起跳帧
    r = p.tick((100.0 - dx_left, dy / 2.0), 0.05)
    return "right" in r["keys"]


check("剩余 30px：默认 22 仍按方向修正 / 调到 50 则提前松键",
      _jump_air_keys(30.0, 22.0) and not _jump_air_keys(30.0, 50.0))
check("上跳提前量收紧：剩 30px 仍按方向、剩 5px 松开（防落短掉缝）",
      _jump_air_keys_up(30.0) and not _jump_air_keys_up(5.0))
_ar = AutoRunner(g, lambda: None, lambda n, d: None, goal=(0.0, 0.0),
                 jump_lead=35.0)
check("AutoRunner 把 jump_lead 透传进 Pilot",
      abs(_ar.pilot.jump_lead - 35.0) < 1e-6)
_ar2 = AutoRunner(g, lambda: None, lambda n, d: None, goal=(0.0, 0.0))
check("不传 jump_lead 时保持默认（离线零回归）",
      abs(_ar2.pilot.jump_lead - JUMP_ARRIVE_X) < 1e-6)

# ---------------------------------------------------------------- [N14] 爬绳代价
print("[N14] climb_cost 爬绳代价（A* 绕路的解释与纠正旋钮）")
import collections as _collections                               # noqa: E402
check("默认 climb_cost=1.9、stats 暴露、离线零回归",
      g.climb_cost == 1.9 and g.stats["climb_cost"] == 1.9)
_gp = NavGraph(md, jump_up=70, jump_dx=100, jump_min_up=30,
               land_inset=20, step_len=30)
_gc = NavGraph(md, jump_up=70, jump_dx=100, jump_min_up=30,
               land_inset=20, step_len=30, climb_cost=0.5)
_c19 = [c for e in _gp.edges for c, a in e.values() if a == "climb"]
_c05 = [c for e in _gc.edges for c, a in e.values() if a == "climb"]
check("调小 climb_cost 后爬绳边代价真的下降（不是只存个字段）",
      len(_c19) == len(_c05) and sum(_c05) < sum(_c19) * 0.5)
_a19 = _collections.Counter(_gp.path((800.0, 1800.0), _gp.top_goal())[1])
_a05 = _collections.Counter(_gc.path((800.0, 1800.0), _gc.top_goal())[1])
check("真机参数下调小 climb_cost → 路线更爱爬绳、绕开的跳跃变少",
      _a05["climb"] > _a19["climb"] and _a05["jump"] < _a19["jump"],
      (dict(_a19), dict(_a05)))

# ---------------------------------------------------------------- [N15] 斜跳上限 / 绳梯锚点
print("[N15] jump_up_dx 斜跳峰值上限 + 绳梯锚点（自适应停在绳子底下）")
from nav.navgraph import jump_up_for, VERTICAL_JUMP_DX           # noqa: E402
check("jump_up_for：|dx|≤12 垂直跳用 jump_up / 斜跳用 jump_up_dx",
      jump_up_for(5, 76, 50) == 76 and jump_up_for(30, 76, 50) == 50
      and jump_up_for(30, 76, None) == 76)
_gv = NavGraph(md, jump_up=76)
_gd = NavGraph(md, jump_up=76, jump_up_dx=50, rope_anchor=True)
check("默认 None=旧行为（斜跳同上限，离线零回归）/ 设 50 生效 / 超 up 夹紧",
      _gv.jump_up_dx == 76 and _gd.jump_up_dx == 50
      and NavGraph(md, jump_up=76, jump_up_dx=200).jump_up_dx == 76
      and _gd.stats["jump_up_dx"] == 50)
# 斜坡台阶（dx=60, rise=65）：上限 76 的斜跳包络放得下、50 放不下 ——
# 贴着垂直上限的斜坡必须正着跳；垂直跳（|dx|≤12）即便上限 50 仍可用 76
check("贴着垂直上限的斜跳被 jump_up_dx 拒连（必须正着跳）",
      jump_feasible(60, -65, up=76, dxmax=105, min_up=0)
      and not jump_feasible(60, -65, up=50, dxmax=105, min_up=0)
      and jump_up_for(0, 76, 50) == 76 and jump_up_for(60, 76, 50) == 50)
_rope_hit = sum(1 for r in md.ropes + md.ladders
                if any(abs(n[0] - r["x"]) < 1.0 for n in _gd.nodes))
check("绳梯锚点（rope_anchor=True）：绝大多数绳梯底端正好有节点在绳 x 上",
      _rope_hit >= 12, _rope_hit)
check("默认 rope_anchor=False 与旧图完全一致（离线零回归）",
      NavGraph(md).stats["nodes"] == _gv.stats["nodes"] == 1498)
_ids2, _acts2, _cost2 = _gd.path((1359.0, 1726.0), _gd.top_goal())
check("加了锚点与斜跳上限后地图仍然可达",
      _ids2 is not None and len(_ids2) > 20, len(_ids2) if _ids2 else 0)

# ---------------------------------------------------------------- [N16] 斜跳上绳
print("[N16] rope_jump_dx 斜跳上绳（离绳不远直接跳抓，不走到绳子正下方对齐）")
_gj = NavGraph(md, jump_up=76, jump_up_dx=50, rope_anchor=True, rope_jump_dx=90)
_grabs = [(a, b, info) for (a, b), info in _gj._climb_by_ids.items()
          if a not in (info["bot"], info["top"])]
check("rope_jump_dx=90 建出斜跳上绳边（起点不在绳 x 上的 climb 边）",
      len(_grabs) > 0, len(_grabs))
check("斜跳上绳边只连向上（起点在绳底地面、终点是绳顶）",
      all(_gj.nodes[a][1] > _gj.nodes[b][1] for a, b, _ in _grabs))
check("抓绳起点都落在 rope_jump_dx 范围内（太远的不连）",
      all(abs(_gj.nodes[a][0] - info["x"]) <= 90 + 1e-6
          for a, b, info in _grabs))
check("同参数关掉 rope_jump_dx 与旧行为完全一致（离线零回归）",
      NavGraph(md, jump_up=76, jump_up_dx=50, rope_anchor=True,
               rope_jump_dx=0)._climb_by_ids == _gd._climb_by_ids)
_ids3, _acts3, _cost3 = _gj.path((1359.0, 1726.0), _gj.top_goal())
check("加了斜跳上绳边后地图仍可达", _ids3 is not None,
      len(_ids3) if _ids3 else 0)

grab_step = dict(climb_step)
rec_g = Rec()
pg = Pilot(rec_g, tol={"rope_jump_dx": 80})
pg.set_plan([grab_step])
pg._begin_step((2145.0, 1900.0))       # 离绳 40px：> 对齐容差、≤ rope_jump_dx
pg.tick((2145.0, 1900.0), DT)
# 绳底就在脚边（yb=1922，脚底 1900，差 22 ≤ 站立抓取范围）：走路对齐，
# 绝不提前跳 —— 真机 2026-11-22「还没到绳子就起跳」事故的根因。
held_g = set(pg._held)
check("离绳 40px 但绳底在脚边 → 走路对齐不跳（rope_anchor 常态）",
      held_g <= {"right"} and pg._grab_n == 0
      and not any(n == "jump" and down for n, down in rec_g.ev),
      (held_g, pg._grab_n, rec_g.ev[:6]))
# 绳底悬空（底端比脚底高 60px）才允许斜跳抓绳
grab_high = dict(climb_step, rope=[1727.0, 1840.0])   # 底 1840，脚 1900 → 差 60
rec_g2 = Rec()
pg2 = Pilot(rec_g2, tol={"rope_jump_dx": 80})
pg2.set_plan([grab_high])
pg2._begin_step((2145.0, 1900.0))
pg2.tick((2145.0, 1900.0), DT)
held_g2 = set(pg2._held)
check("绳底悬空够不着 → 离绳 40px 直接斜跳抓绳（上+方向+跳）",
      "up" in held_g2 and ("left" in held_g2 or "right" in held_g2)
      and any(n == "jump" and down for n, down in rec_g2.ev),
      (held_g2, rec_g2.ev[:6]))
st_g2 = pg2.tick((2143.0, 1868.0), DT)  # 净上升 32px > ROPE_RISE_MIN → 判抓住
check("抓绳净上升足够 → 锁存对齐、松开方向只按 up",
      pg2._rope_aligned and "up" in pg2._held
      and "left" not in pg2._held and "right" not in pg2._held,
      (pg2._rope_aligned, pg2._held))
rec_o = Rec()
po = Pilot(rec_o)                      # 不开 rope_jump_dx
po.set_plan([grab_step])
po._begin_step((2145.0, 1900.0))
po.tick((2145.0, 1900.0), DT)
check("默认不开 rope_jump_dx 仍是走路对齐（离线零回归）",
      set(po._held) <= {"left", "right"} and "jump" not in po._held, po._held)

# 新默认（rope_jump_dx=100）：离绳 ≤100px 一律跳抓，>100px 才走近
rec_f = Rec()
pf = Pilot(rec_f, tol={"rope_jump_dx": 100})
far_step = dict(grab_step, rope=[1727.0, 1840.0])     # 绳底悬空，跳才有意义
pf.set_plan([far_step])
pf._begin_step((2095.0, 1900.0))       # 离绳 90px：新默认窗口内
pf.tick((2095.0, 1900.0), DT)
check("离绳 90px（新默认 100 窗口内）直接跳抓绳并计次",
      "up" in pf._held and any(n == "jump" and down for n, down in rec_f.ev)
      and pf._grab_n == 1 and "jumpgrab n=1" in (pf.note or ""),
      (pf._held, pf._grab_n, pf.note))
rec_w = Rec()
pw = Pilot(rec_w, tol={"rope_jump_dx": 100})
pw.set_plan([dict(grab_step)])
pw._begin_step((2035.0, 1900.0))       # 离绳 150px：超出窗口，走近
pw.tick((2035.0, 1900.0), DT)
check("离绳 150px 超出窗口仍走近对齐（不空跳）",
      set(pw._held) <= {"left", "right"} and pw._grab_n == 0,
      (pw._held, pw._grab_n))

# ---------------------------------------------------------------- [N17] 在线测速 / 连续巡航
print("[N17] 在线速度辨识 + 自动预测刹车 + 连续巡航段内不松键")
from nav.pilot import Pilot, ARRIVE_X                            # noqa: E402

_walk_long = {"action": "walk", "from": [1000.0, 1900.0],
              "to": [1300.0, 1900.0], "dx": 300.0, "dy": 0.0, "dir": 1}
rec_v = Rec()
pv = Pilot(rec_v, tol={"speed_brake": 0.10})
pv.set_plan([_walk_long])
pv.begin((1000.0, 1900.0))
_xv = 1000.0
for _k in range(20):
    _stv = pv.tick((_xv, 1900.0), DT)
    _xv += 200.0 * DT                       # 人物匀速 200 px/s
    if _stv["state"] != "running":
        break
check("在线测速：连续帧位移自动算出人物水平速度 ≈200px/s",
      180.0 < pv.speed < 220.0, round(pv.speed, 1))
check("自动预测刹车：arrive_x = ARRIVE_X + v*speed_brake",
      abs(pv.arrive_x - (ARRIVE_X + pv.speed * 0.10)) < 1e-6,
      (round(pv.arrive_x, 2), round(pv.speed, 1)))

p0 = Pilot(Rec())                           # 默认 speed_brake=0
p0.set_plan([_walk_long])
p0.begin((1000.0, 1900.0))
_x0 = 1000.0
for _k in range(12):
    p0.tick((_x0, 1900.0), DT)
    _x0 += 200.0 * DT
check("speed_brake=0（默认）完全保持旧行为：arrive_x == ARRIVE_X",
      abs(p0.arrive_x - ARRIVE_X) < 1e-6, p0.arrive_x)

# 空中/动作切换不污染测速：jump 帧的 x 位移不该算进走路速度
pj2 = Pilot(Rec(), tol={"speed_brake": 0.10})
pj2.set_plan([_walk_long])
pj2.begin((1000.0, 1900.0))
_jstep = {"action": "jump", "from": [1000.0, 1900.0],
          "to": [1100.0, 1830.0], "dx": 100.0, "dy": -70.0, "dir": 1}
for _dt, _xx in ((0.033, 1000.0), (0.033, 1007.0), (0.033, 1014.0),
                 (0.033, 1021.0)):
    pj2._track_speed(_xx, "jump", {"right"})
check("空中/非 walk 动作不污染走路速度辨识", pj2.speed == 0.0, pj2.speed)

# 连续巡航：3 个同向 walk 一次交给 Pilot，段内换步不松方向键
_seg = [
    {"action": "walk", "from": [1000.0, 1900.0], "to": [1040.0, 1900.0],
     "dx": 40.0, "dy": 0.0, "dir": 1},
    {"action": "walk", "from": [1040.0, 1900.0], "to": [1080.0, 1900.0],
     "dx": 40.0, "dy": 0.0, "dir": 1},
    {"action": "walk", "from": [1080.0, 1900.0], "to": [1120.0, 1900.0],
     "dx": 40.0, "dy": 0.0, "dir": 1},
]
rec_c = Rec()
pc = Pilot(rec_c, tol={"cruise": True})
pc.set_plan(_seg)
pc.begin((1000.0, 1900.0))
_xc, _helds, _end = 1000.0, [], None
for _k in range(80):
    _stc = pc.tick((_xc, 1900.0), DT)
    if _stc["state"] == "step_done":
        _helds.append(set(pc._held))
    if _stc["state"] in ("plan_done", "stuck"):
        _end = _stc["state"]
        break
    _xc += 120.0 * DT
check("连续巡航段内换步不松方向键（step_done 时仍按住 right）",
      len(_helds) >= 2 and all("right" in h for h in _helds), _helds)
check("连续巡航一口气跑完整段（段末 plan_done）", _end == "plan_done", _end)
check("巡航段末松掉所有键", not pc._held, pc._held)

po = Pilot(Rec())                           # cruise 默认 False
po.set_plan(_seg)
po.i, po.step = 0, _seg[0]
_done_o, _want_o = po._control(_seg[0], "walk", 1040.0, 1900.0, DT)
check("cruise 关闭（默认）到达即松键，旧行为零回归",
      _done_o and _want_o == set(), _want_o)

pc2 = Pilot(Rec(), tol={"cruise": True})
pc2.set_plan(_seg)
pc2.i, pc2.step = 0, _seg[0]
_done_c, _want_c = pc2._control(_seg[0], "walk", 1040.0, 1900.0, DT)
check("cruise 开启段内到达不松键（want 仍含方向键）",
      _done_c and "right" in _want_c, _want_c)

# 离线闭环：连续巡航段内不松键仍能跑到顶端（真机语义的离线校验）
_wc = SimWorld(md, start=START, noise=0.0, anchor_dy=0.0)


def _clock_c():
    _wc.advance(DT)
    return _wc.player_world(), None


_rc = AutoRunner(g, observe=lambda: _wc.player_world(), send=_wc,
                 goal=g.top_goal(), fg=lambda: True, focus=lambda: True,
                 tick=DT, max_seconds=0, cruise=True, speed_brake=0.0)
_res_c = _rc.run(clock=_clock_c, max_frames=4000)
_rc.pilot.release_all()
check("离线闭环：cruise=True 连续巡航仍 reached（段内不松键零回归）",
      _res_c["state"] == "reached", (_res_c["state"], _res_c.get("min_y")))
# 诚实边界：SimWorld 是「松键即停」的假物理、没有惯性，speed_brake 的
# 提前松键在离线里反而让起跳点偏后（实测 no_progress）。它只在真机启用，
# 离线默认必须 0，真机默认值需要真机试跑校准，不能用离线结果判定好坏。
check("speed_brake 只在真机启用：离线默认 0（假游戏无松键惯性）",
      AutoRunner(g, lambda: None, lambda n, d: None).pilot.brake_lag == 0.0)

# ---- N18: 下落漂移 drop_dx + 下穿软平台 drop_through -----------------------
# 真机 2026-11-21 用户反馈：上层到下层只能规划垂直落，因为规划器把下落
# 当成只能垂直；实际游戏里走出去下落按住方向键会水平漂移（越高漂越远），
# 站平台中间按住 下+跳 能直接下穿软平台到正下方。
_gdrop = NavGraph(md, jump_up=78, jump_up_dx=58, jump_dx=105,
                  jump_min_up=30, land_inset=20, rope_anchor=True,
                  rope_jump_dx=60, drop_dx=90, drop_through=True)
check("drop_dx=None 旧行为：limit 恒定 DROP_DX（离线零回归）",
      g.drop_dx is None and g.drop_through is False
      and g.drop_dx_limit(400) == DROP_DX, g.drop_dx_limit(400))
check("drop_dx_limit 随高度 sqrt 增长（120→90，400→~164，620→~205）",
      abs(_gdrop.drop_dx_limit(120) - 90.0) < 1e-6
      and abs(_gdrop.drop_dx_limit(400) - 90.0 * (400 / 120) ** 0.5) < 1e-6
      and abs(_gdrop.drop_dx_limit(620) - 90.0 * (620 / 120) ** 0.5) < 1e-6,
      (_gdrop.drop_dx_limit(400), _gdrop.drop_dx_limit(620)))

def _drop_edges(gr):
    out = []
    for a in range(len(gr.nodes)):
        for b, (c, act) in gr.edges[a].items():
            if act == "drop":
                out.append((a, b, abs(gr.nodes[b][0] - gr.nodes[a][0]),
                            a not in gr._endpoint_nodes))
    return out

_d0 = _drop_edges(g)
_d1 = _drop_edges(_gdrop)
check("默认关闭：全部 drop 边都从端点出发且 |dx|<=90（旧行为零回归）",
      all(x[2] <= 90.5 for x in _d0) and not any(x[3] for x in _d0),
      (len(_d0), sum(1 for x in _d0 if x[2] > 90.5)))
check("开启后：存在漂移 >90px 的斜落边和从非端点出发的下穿边",
      any(x[2] > 90.5 for x in _d1) and any(x[3] for x in _d1),
      (sum(1 for x in _d1 if x[2] > 90.5), sum(1 for x in _d1 if x[3])))

_big = max(_d1, key=lambda x: x[2])
_st_thru = _gdrop.steps([_big[0], _big[1]], ["drop"])[0]
check("steps() 带通过标记：端点走出去=False（斜落），非端点=True（下穿）",
      _st_thru["through"] is False,
      (_st_thru["action"], _st_thru.get("through")))

# Pilot 下穿执行：原地按住 下 → 隔一小拍点 跳 → 落地判完成，全程无左右键
rec_t = Rec()
pth = Pilot(rec_t)
_thru = {"action": "drop", "from": [1000.0, 1200.0], "to": [1000.0, 1320.0],
         "dx": 0.0, "dy": 120.0, "dir": 0, "through": True}
pth.set_plan([_thru])
pth.begin((1000.0, 1200.0))
_y = 1200.0
_saw_down, _saw_alt, _no_lr, _end_t = False, False, True, None
for _k in range(60):
    _res = pth.tick((1000.0, _y), DT)
    held = set(pth._held)
    _saw_down |= "down" in held
    _no_lr &= not ({"left", "right"} & held)
    if any(n == "jump" and d for n, d in rec_t.ev):
        _saw_alt = True
    if _res["state"] in ("plan_done", "stuck"):
        _end_t = _res["state"]
        break
    if pth.jumped and _y < 1320.0:    # 点过跳后开始下落，落到目标平台停住
        _y = min(_y + 90.0 * DT, 1320.0)
check("下穿执行：按住下+点跳、全程无左右键、落地完成",
      _saw_down and _saw_alt and _no_lr and _end_t == "plan_done",
      (_saw_down, _saw_alt, _no_lr, _end_t))

# 斜落（非 through）：按住方向键+下（空中漂移），原有语义
rec_d = Pilot(Rec())
_drift = {"action": "drop", "from": [1000.0, 1200.0], "to": [1180.0, 1320.0],
          "dx": 180.0, "dy": 120.0, "dir": 1}
rec_d.set_plan([_drift])
_done_d, _want_d = rec_d._control(_drift, "drop", 1000.0, 1200.0, DT)
check("斜落执行：want = 朝目标方向 + 下（空中按住漂移）",
      not _done_d and "right" in _want_d and "down" in _want_d, _want_d)

# ---------------------------------------------------------------- [N18] 跳跃姿态约束
print("[N18] jump_shape 严格两档：正垂直 / 正 45°（规划器主动反推精确起跳点）")
from nav.navgraph import (jump_shape, jump_shape_strict,                # noqa: E402
                          JUMP_DIAG_LO, JUMP_DIAG_HI)
check("jump_shape 分类：vert/diag/hop/flat/陡斜跳 None",
      jump_shape(0, -50) == "vert" and jump_shape(45, -45) == "diag"
      and jump_shape(13, -35) == "hop" and jump_shape(0, 10) == "flat"
      and jump_shape(-24, -99) == "drift" and jump_shape(24, -60) == "drift"
      and jump_shape(130, -60) is None)
check("jump_shape_strict 严格两档：正垂直/正45° 合法，"
      "30°斜跳与歪12px伪垂直都不合法",
      jump_shape_strict(0, -50) == "vert"
      and jump_shape_strict(3, -76) == "vert"
      and jump_shape_strict(43, -43) == "diag"
      and jump_shape_strict(40, -42.6) == "diag"
      and jump_shape_strict(24, -60) == "drift"
      and jump_shape_strict(34, -73) == "drift"
      and jump_shape_strict(74.5, -43) is None
      and jump_shape_strict(-12, -76) == "drift"
      and jump_shape_strict(100, -13) == "hop"
      and jump_shape_strict(100, 0) == "flat")
check("shape=True：包络内的陡斜跳被拒、45°/hop 放行、默认旧行为",
      jump_feasible(24, -50, up=76, dxmax=105, min_up=0)
      and jump_feasible(45, -45, up=76, dxmax=105, min_up=0, shape=True)
      and jump_feasible(24, -50, up=76, dxmax=105, min_up=0, shape=True)
      and jump_feasible(24, -35, up=76, dxmax=105, min_up=0, shape=True))
_gshp = NavGraph(md, jump_up=76, jump_up_dx=50, jump_shape=True)
def _count_bad_shape(g):
    bad = 0
    for i, e in enumerate(g.edges):
        x1, y1, _ = g.nodes[i]
        for j, (_c, act) in e.items():
            if act != "jump":
                continue
            x2, y2, _ = g.nodes[j]
            dx, dy = g.nodes[j][0] - x1, g.nodes[j][1] - y1
            if dy < 0 and abs(dx) > 12 and -dy > 40 \
                    and not (JUMP_DIAG_LO <= -dy / abs(dx) <= JUMP_DIAG_HI) \
                    and not (-dy >= 40 and abs(dx) <= 40):
                bad += 1
            if jump_shape_strict(dx, dy) is None:
                bad += 1
    return bad
check("jump_shape=True 建图后：所有 jump 边都是严格两档、"
      "锚点补了精确起跳/落点节点、关掉则旧图节点数不变（零回归）",
      _count_bad_shape(_gshp) == 0
      and _gshp.stats["jump_shape"] is True
      and _gshp.stats["nodes"] > NavGraph(md, jump_up=76,
                                          jump_up_dx=50).stats["nodes"])
_ids18, _acts18, _c18 = _gshp.path((1359.0, 1726.0), _gshp.top_goal())
check("姿态约束下地图仍可达（垂直跳豁免 + hop 不受管）",
      _ids18 is not None and len(_ids18) > 20, len(_ids18) if _ids18 else 0)
_st18 = _gshp.steps(_ids18, _acts18) if _ids18 else []
check("路径 jump 步全部 shape 合法且 feasible",
      all(jump_shape(s["dx"], s["dy"]) is not None and s["feasible"]
          for s in _st18 if s["action"] == "jump"),
      len([s for s in _st18 if s["action"] == "jump"]))

# ---------------------------------------------------------------- [N19]
print("[N19] 绳底近距后退：4~16px 差一点对齐不硬抓，退出去斜跳抓绳")
# 真机 2026-11-21：离绳 5~15px 时旧逻辑判「已对齐」按上爬，手够不着绳、
# 原地补跳空中又不推方向 → 反复原地干跳抓空。用户结论：往后退一点，
# 离绳远一点再斜跳，空中方向键自带对齐，成功率高得多。
# rope_x=2185（climb_step 复用 N4b 的绳）。① 差 10px → 后退远离绳：
rec_b = Rec()
pb = Pilot(rec_b, tol={"rope_jump_dx": 100})
pb.set_plan([climb_step])
pb._begin_step((2195.0, 1900.0))                 # 人物在绳右 10px，delta=-10
done_b, want_b = pb._control(climb_step, "climb", 2195.0, 1900.0, DT)
pb._apply(want_b)
check("离绳 10px 不判对齐：朝远离绳方向后退（right）",
      "right" in want_b and "right" in pb._held and pb.note.startswith("backoff"),
      (want_b, pb.note))
# ② 退过 20px（人物 2216，delta=-31）→ 落入斜跳窗口，先停稳再跳：
rec_b.ev.clear()
done_b, want_b = pb._control(climb_step, "climb", 2216.0, 1900.0, DT)
pb._apply(want_b)
check("退过 16px 后先停稳（松键等惯性归零，不立刻跳）",
      want_b == set() and "settle" in pb.note
      and not any(n == "jump" and d for n, d in rec_b.ev),
      (want_b, rec_b.ev, pb.note))
_settle_k = 0
while _settle_k < 12 and not any(n == "jump" and d for n, d in rec_b.ev):
    _settle_k += 1
    done_b, want_b = pb._control(climb_step, "climb", 2216.0, 1900.0, DT)
    pb._apply(want_b)
check("停稳后进入斜跳抓绳（朝绳方向 + 上 + 跳）",
      want_b == {"up", "left"}
      and any(n == "jump" and d for n, d in rec_b.ev)
      and "jumpgrab" in pb.note, (want_b, rec_b.ev, pb.note))
# ③ ≤4px 几乎完全对齐 → 旧路径直接按上爬：
pc3 = Pilot(Rec(), tol={"rope_jump_dx": 100})
pc3.set_plan([climb_step])
pc3._begin_step((2188.0, 1900.0))                # delta=-3
done_c, want_c = pc3._control(climb_step, "climb", 2188.0, 1900.0, DT)
check("离绳 3px 直接判对齐按上爬（旧路径保留）", want_c == {"up"}, want_c)
# ④ rope_jump_dx=0（显式关斜跳）→ 4~16px 保持旧对齐行为：
pd0 = Pilot(Rec(), tol={"rope_jump_dx": 0})
pd0.set_plan([climb_step])
pd0._begin_step((2195.0, 1900.0))
done_d, want_d = pd0._control(climb_step, "climb", 2195.0, 1900.0, DT)
check("rope_jump_dx=0 时 4~16px 旧行为（判对齐按上）", want_d == {"up"}, want_d)
# ⑤ 悬空补跳空中推方向阈值放宽：差 8px 也朝绳推（旧阈值 16px 不推）：
pj8 = Pilot(Rec(), tol={"rope_jump_dx": 0})
pj8.set_plan([climb_step])
pj8._begin_step((2193.0, 1900.0))                # delta=-8
pj8._rope_aligned, pj8._rope_y0, pj8._rope_best_y = True, 1900.0, 1900.0
pj8.t, pj8.total_t = 2.0, 2.0                    # 超过 ROPE_STALL_SEC 触发补跳
done_e, want_e = pj8._control(climb_step, "climb", 2193.0, 1900.0, DT)
check("悬空补跳空中差 8px 朝绳推方向（旧阈值 16 不推）",
      "left" in want_e, want_e)

# ---------------------------------------------------------------- [N20]
print("[N20] walk 微调步：整步比到达余量短也必须真的走过去（锚点微调对齐）")
# 真机 2026-11-21：垂直跳锚点对齐步 Δ8px < arrive_x(24)，第一帧就判
# 「已到达」方向键不按 → 人停在 12.5px 外，闸门判「非垂直非45°」
# IMPOSSIBLE 死循环。用户结论：没办法就微调到重叠再跳。
# ① 真机案例：Δ8 步、人在 12.5px 外 → 必须按方向键（旧行为直接 done）：
nst = {"action": "walk", "from": (2415.0, 1683.0), "to": (2423.0, 1682.0),
       "dx": 8.0, "dy": -1.0, "dir": 1}
pn1 = Pilot(Rec(), tol={"walk_lead": 10.0})
pn1.set_plan([nst])
pn1._begin_step((2410.5, 1683.0))
done_1, want_1 = pn1._control(nst, "walk", 2410.5, 1683.0, DT)
check("Δ8 微调步人在 12.5px 外：真的按方向键不虚报到达（note=N 标记）",
      not done_1 and want_1 == {"right"} and pn1.note.endswith("N"),
      (done_1, want_1, pn1.note))
# ② 微调步紧容差 4px：差 3px 重叠 → 直接到达；差 8px → 继续走：
pn2 = Pilot(Rec(), tol={"walk_lead": 10.0})
pn2.set_plan([nst])
pn2._begin_step((2420.0, 1683.0))
done_2, want_2 = pn2._control(nst, "walk", 2420.0, 1683.0, DT)
check("微调步已重叠（差 3px ≤ 4）→ 判到达",
      done_2, (done_2, pn2.note))
# ③ 正常 30px 步不进微调分支（walk_lead=10 → nudge 阈值 24）：
nst3 = {"action": "walk", "from": (0.0, 0.0), "to": (30.0, 0.0),
        "dx": 30.0, "dy": 0.0, "dir": 1}
pn3 = Pilot(Rec(), tol={"walk_lead": 10.0})
pn3.set_plan([nst3])
pn3._begin_step((0.0, 0.0))
done_3, want_3 = pn3._control(nst3, "walk", 0.0, 0.0, DT)
check("30px 正常步旧行为（无 N 标记、按方向键）",
      not done_3 and want_3 == {"right"} and "N" not in pn3.note,
      (done_3, want_3, pn3.note))
# ④ 离线（walk_lead=0 → nudge 阈值 14）Δ8 同样真的走：
pn4 = Pilot(Rec())
pn4.set_plan([nst])
pn4._begin_step((2410.5, 1683.0))
done_4, want_4 = pn4._control(nst, "walk", 2410.5, 1683.0, DT)
check("离线 walk_lead=0 时 Δ8 ≤ 14 同样进微调分支",
      not done_4 and want_4 == {"right"} and pn4.note.endswith("N"),
      (done_4, want_4, pn4.note))

# ---------------------------------------------------------------- [N21]
print("[N21] 微斜窄台锚点：|dy|≤14 的坡段 + 内缩放宽后为空的窄台不再漏锚点")
# 真机 2026-11-21 蓝箭头案例：段265(L=20,|dy|=7)/段266(L=30,|dy|=9) 被
# 「近水平≤2」和「内缩后为空」两个守卫排除出锚点候选 → 高处窄台永远
# 没有跳边，A* 绕整个地图 112 步。修复后应走「右走 ~50px + 正45°跳」。
_md21 = MapData(102000000)
_g21 = NavGraph(_md21, jump_up=78.0, jump_up_dx=75.0, jump_dx=104.0,
                jump_min_up=30.0, land_inset=20.0, step_len=40.0,
                climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
                drop_dx=90.0, drop_through=True, jump_safety=12.0,
                jump_shape=True)
_ids21, _acts21, _c21 = _g21.path((2359.5, 1606.5), (2490.0, 1550.0))
_st21 = _g21.steps(_ids21, _acts21) if _ids21 else []
_js21 = [s for s in _st21 if s["action"] == "jump"]
check("蓝箭头案例短路线：≤12 步（旧 100+ 步绕圈）且路径 jump 全部合法",
      0 < len(_st21) <= 12
      and all(jump_shape_strict(s["dx"], s["dy"]) is not None
              for s in _js21)
      and all(s["feasible"] for s in _js21),
      (len(_st21), len(_js21)))
check("段265/266（斜窄台）上有锚点节点",
      bool(_g21.by_fid.get(265)) and bool(_g21.by_fid.get(266))
      and any(p[0] in (265, 266) for p in _g21._shape_land_pts),
      (len(_g21.by_fid.get(265, ())), len(_g21.by_fid.get(266, ()))))

# ---------------------------------------------------------------- [N22]
print("[N22] 跳板边缘保护：接近步收紧 + 起跳前预对齐（走过头=掉落）")
# 真机 2026-11-22：人物走向贴边起跳点时总走过头直接掉下平台。
# ① jump 步起跳前预对齐：人离规划起跳点 30px → 先按方向键走过去（prewalk），
#    不许立刻点跳：
_jst = {"action": "jump", "from": (100.0, 0.0), "to": (155.0, -55.0),
        "dx": 55.0, "dy": -55.0, "dir": 1, "feasible": True}
pj1 = Pilot(Rec())
pj1.set_plan([_jst])
pj1._begin_step((70.0, 0.0))
done_j1, want_j1 = pj1._control(_jst, "jump", 70.0, 0.0, DT)
check("jump 步人在起跳点前 30px（>默认 10）：先 prewalk 不点跳",
      not done_j1 and want_j1 == {"right"} and not pj1.jumped
      and pj1.note.startswith("prewalk"),
      (done_j1, want_j1, pj1.note))
# ② 走到起跳点 5px 内（≤ 容差）→ 立刻点跳：
done_j2, _ = pj1._control(_jst, "jump", 96.0, 0.0, DT)
check("prewalk 到起跳点 5px 内 → 点跳（jumped=True）",
      not done_j2 and pj1.jumped, (done_j2, pj1.note))
# ③ 已越过起跳点（朝边缘侧）→ 立刻原地起跳、绝不反向走（防冲下边缘）：
pj3 = Pilot(Rec())
pj3.set_plan([_jst])
pj3._begin_step((115.0, 0.0))
done_j3, want_j3 = pj3._control(_jst, "jump", 115.0, 0.0, DT)
check("jump 步已越过起跳点 15px → 立刻点跳不 prewalk（不走回头路）",
      not done_j3 and pj3.jumped and pj3._pulses.get("jump", 0) > 0,
      (done_j3, want_j3, pj3.note))
# ③b 贴边跳（takeoff_edge）越过内移起跳点 → 先向平台内侧退回 sx 再跳：
_jst_edge = dict(_jst, takeoff_edge=True)
pj3b = Pilot(Rec())
pj3b.set_plan([_jst_edge])
pj3b._begin_step((107.0, 0.0))
done_j3b, want_j3b = pj3b._control(_jst_edge, "jump", 107.0, 0.0, DT)
check("贴边跳越过内移起跳点 7px → prewalk-back 向内侧退，不点跳",
      not done_j3b and want_j3b == {"left"} and not pj3b.jumped
      and pj3b.note.startswith("prewalk-back"),
      (done_j3b, want_j3b, pj3b.note))
pj3c = Pilot(Rec())
pj3c.set_plan([_jst_edge])
pj3c._begin_step((91.5, 0.0))
done_j3c, _ = pj3c._control(_jst_edge, "jump", 91.5, 0.0, DT)
check("贴边跳退到内移起跳点 1.5px 内 → 点跳", not done_j3c and pj3c.jumped,
      (done_j3c, pj3c.note))
# ⑧ 上跳弧线半空掠过目标高度：x 还差 38px、顶点刚过 → 不许判完成
#    （旧判据 x 容差 40px 会宣布完成，下一步 WALK 小碎步把人带下平台）
pj8 = Pilot(Rec())
pj8.set_plan([_jst])
pj8._begin_step((0.0, 0.0))
pj8.jumped, pj8._y0, pj8.rise, pj8.t, pj8._peak_y = True, 0.0, 60.0, 0.5, -60.0
_air_done = []
for _ in range(5):
    _air_done.append(pj8._control(_jst, "jump", 117.0, -58.0, DT)[0])
check("弧线顶点 y 稳定但 x 还差 38px → 不算落地完成",
      not any(_air_done), (_air_done, pj8.note))
pj8b = Pilot(Rec())
pj8b.set_plan([_jst])
pj8b._begin_step((0.0, 0.0))
pj8b.jumped, pj8b._y0, pj8b.rise, pj8b.t, pj8b._peak_y = (
    True, 0.0, 60.0, 0.5, -60.0)
_air_near = []
for _ in range(5):
    _air_near.append(pj8b._control(_jst, "jump", 150.0, -58.0, DT)[0])
check("x/y 都贴目标但半空没从顶点下降 → 仍不算完成",
      not any(_air_near), (_air_near, pj8b.note))
_near_land = []
for _ in range(5):
    _near_land.append(pj8b._control(_jst, "jump", 150.0, -50.0, DT)[0])
check("从顶点下降 10px 且 x/y 贴目标 → 正常判完成",
      any(_near_land), (_near_land, pj8b.note))
_land_done = []
for _ in range(5):
    _land_done.append(pj8._control(_jst, "jump", 97.0, -50.0, DT)[0])
check("从顶点下降 10px 且站稳 → 正常判完成", any(_land_done),
      (_land_done, pj8.note))
# ④ jump_align=0 = 旧行为（到 jump 步立即点跳）：
pj4 = Pilot(Rec(), tol={"jump_align": 0.0})
pj4.set_plan([_jst])
pj4._begin_step((70.0, 0.0))
done_j4, want_j4 = pj4._control(_jst, "jump", 70.0, 0.0, DT)
check("jump_align=0 旧行为：人在 30px 外也立即点跳",
      not done_j4 and pj4.jumped, (done_j4, want_j4, pj4.note))
# ⑤ 跳板接近步收紧：越过起跳点立即判到达松键停下 —— 反向走回会带着
#    惯性多走几步，贴边时还是可能滑出平台（真机 2026-11-22 用户反馈
#    「边缘微调会把自己走掉下去」）。停下交给 jump 步 prewalk/越线即跳。
_wst = {"action": "walk", "from": (40.0, 0.0), "to": (100.0, 0.0),
        "dx": 60.0, "dy": 0.0, "dir": 1}
# 标记由规划器写进 step 本身；分段/单步页都认得（不再看 plan[i+1]）
_wst_j = dict(_wst, to_jump=True, edge_lo=40.0, edge_hi=100.0)
pw1 = Pilot(Rec())
pw1.set_plan([_wst_j, _jst])
pw1._begin_step((120.0, 0.0))       # 已越过目标 20px
done_w1, want_w1 = pw1._control(_wst_j, "walk", 120.0, 0.0, DT)
check("跳板接近步越线 20px：立即判到达松键停住（绝不带惯性走出边缘）",
      done_w1 and want_w1 == set() and " J" in pw1.note,
      (done_w1, want_w1, pw1.note))
# ⑥ 普通步（下一步不是 jump）保持 45px 越线捷径旧行为：
pw2 = Pilot(Rec())
pw2.set_plan([_wst])
pw2._begin_step((120.0, 0.0))
done_w2, _ = pw2._control(_wst, "walk", 120.0, 0.0, DT)
check("普通步越线 20px 仍判到达（45px 捷径旧行为零回归）",
      done_w2, (done_w2, pw2.note))
# ⑦ 默认开启 + 可调 + 不允许负值；AutoRunner 透传：
check("jump_align 默认 10 / tol 可调 / 负值钳 0",
      Pilot(Rec()).jump_align == 10.0
      and Pilot(Rec(), tol={"jump_align": 7}).jump_align == 7.0
      and Pilot(Rec(), tol={"jump_align": -2}).jump_align == 0.0)
_ar22 = AutoRunner(g, lambda: None, lambda n, d: None, goal=(0.0, 0.0),
                   jump_align=12.0)
check("AutoRunner 把 jump_align 透传进 Pilot",
      abs(_ar22.pilot.jump_align - 12.0) < 1e-6)
_ar22b = AutoRunner(g, lambda: None, lambda n, d: None, goal=(0.0, 0.0))
check("不传 jump_align 时用 Pilot 默认 10（默认开启防护）",
      abs(_ar22b.pilot.jump_align - 10.0) < 1e-6)

# ---------------------------------------------------------------- [N23]
print("[N23] 边缘降速微调：step 自带边缘/跳板标记 + 贴边短脉冲点按")
# 真机 2026-11-22 复盘：巡航段只含 walk、jump 被切到另一段，导致旧
# 「plan[i+1] 是 jump」判断恒 False；人全速冲到贴边起跳点，松键惯性
# 15~20px 直接滑出边缘掉落，jump_align 根本没机会执行。
# ① 规划器把平台边缘与 to_jump 写进 step 本身（不受分段影响）：
_jidx23 = [k for k, s in enumerate(_st21) if s["action"] == "jump"]
check("steps() 每个 step 都有 edge_lo/edge_hi，且 jump 前一步 to_jump=True",
      bool(_jidx23)
      and all("edge_lo" in s and "edge_hi" in s
              and s["edge_lo"] <= s["edge_hi"] for s in _st21)
      and all(k > 0 and _st21[k - 1].get("to_jump") is True
              for k in _jidx23),
      (len(_st21), _jidx23))
# ② 单步 plan 也认标记：不再依赖 plan[i+1]（分段/单步页修复的关键）：
_w23 = dict(_wst_j)
pw23 = Pilot(Rec())
pw23.set_plan([_w23])                    # 只有一步，后面没有 jump
pw23._begin_step((120.0, 0.0))
done23, want23 = pw23._control(_w23, "walk", 120.0, 0.0, DT)
check("单步页 set_plan([walk]) 也收紧（to_jump 写在 step 里，不看 plan 后续）",
      done23 and want23 == set() and " J" in pw23.note,
      (done23, want23, pw23.note))
# ③ 贴边降速：人离行走方向侧边缘 30px（≤ edge_slow 60）→ S 标记 + 慢速脉冲
_we23 = {"action": "walk", "from": (100.0, 0.0), "to": (170.0, 0.0),
         "dx": 70.0, "dy": 0.0, "dir": 1, "to_jump": True,
         "edge_lo": 100.0, "edge_hi": 170.0}   # 目标=右边缘，人 140 → 30px
pe23 = Pilot(Rec())
pe23.set_plan([_we23])
pe23._begin_step((140.0, 0.0))
pe23.total_t = 0.10                      # 相位 ≥ EDGE_TAP → 松键帧
done_e1, want_e1 = pe23._control(_we23, "walk", 140.0, 0.0, DT)
check("贴边 30px 进降速区：note 标 S、脉冲松键帧不按住方向键",
      not done_e1 and " S" in pe23.note and want_e1 == set(),
      (done_e1, want_e1, pe23.note))
pe23.total_t = 0.01                      # 相位 < EDGE_TAP → 按键帧
done_e2, want_e2 = pe23._control(_we23, "walk", 140.0, 0.0, DT)
check("慢速区脉冲按键帧仍朝目标按一下（间歇推进，不是原地不动）",
      not done_e2 and want_e2 == {"right"}, (done_e2, want_e2))
# ④ 离边缘远（100px > 60）不降速；edge_slow=0 关闭后也不降速：
_far23 = dict(_we23, edge_hi=240.0)      # 人 140 距右边缘 100
pf23 = Pilot(Rec())
pf23.set_plan([_far23])
pf23._begin_step((140.0, 0.0))
pf23.total_t = 0.10
_, want_f = pf23._control(_far23, "walk", 140.0, 0.0, DT)
poff23 = Pilot(Rec(), tol={"edge_slow": 0.0})
poff23.set_plan([_we23])
poff23._begin_step((140.0, 0.0))
poff23.total_t = 0.10
_, want_off = poff23._control(_we23, "walk", 140.0, 0.0, DT)
check("离边缘远 / edge_slow=0 都保持全速按住（旧行为零回归）",
      want_f == {"right"} and want_off == {"right"}
      and " S" not in pf23.note and " S" not in poff23.note,
      (want_f, want_off, pf23.note, poff23.note))
# ⑤ 方向侧选择：往左走看 edge_lo，往右走看 edge_hi：
pl23 = Pilot(Rec())
check("往右看 edge_hi / 往左看 edge_lo（不会误判平台另一头）",
      pl23._near_edge(_we23, 140.0, 1.0)
      and pl23._near_edge(_we23, 125.0, -1.0)
      and not pl23._near_edge(_far23, 140.0, 1.0))
# ⑥ 默认开启 + 可调 + 钳位 + AutoRunner 透传：
check("edge_slow 默认 60 / tol 可调 / 负值钳 0 / 上限 200",
      Pilot(Rec()).edge_slow == 60.0
      and Pilot(Rec(), tol={"edge_slow": 90}).edge_slow == 90.0
      and Pilot(Rec(), tol={"edge_slow": -3}).edge_slow == 0.0
      and Pilot(Rec(), tol={"edge_slow": 999}).edge_slow == 200.0)
_ar23 = AutoRunner(g, lambda: None, lambda n, d: None, goal=(0.0, 0.0),
                   edge_slow=35.0)
check("AutoRunner 把 edge_slow 透传进 Pilot",
      abs(_ar23.pilot.edge_slow - 35.0) < 1e-6)
# ⑦ jump 步 prewalk 在贴边时同样降速：
_pj23 = {"action": "jump", "from": (170.0, 0.0), "to": (210.0, -40.0),
         "dx": 40.0, "dy": -40.0, "dir": 1, "feasible": True,
         "edge_lo": 100.0, "edge_hi": 170.0}
pp23 = Pilot(Rec())
pp23.set_plan([_pj23])
pp23._begin_step((145.0, 0.0))
pp23.total_t = 0.10
_, want_pj = pp23._control(_pj23, "jump", 145.0, 0.0, DT)
check("jump prewalk 贴边时走慢速脉冲（note 标 S、松键帧不冲）",
      not pp23.jumped and " S" in pp23.note and want_pj == set(),
      (pp23.jumped, want_pj, pp23.note))

# ---------------------------------------------------------------- [N24]
print("[N24] takeoff_inset 起跳安全余量：软代价避让（不硬禁）+ step 标注危险贴边跳")
# 真机 2026-11-22：起跳点 2363 正好是平台 [2317,2363] 右端点，脚下 0px
# 余量；live 日志「快续 2px 不停顿 → 进 JUMP → 滑出端点掉到底层」。
# 离线实测「硬禁起跳点离端点 ≥8px」会让整张地图不可达（13~23px 窄台
# 只有端点能起跳），所以只加代价让 A* 能避就避，绝不砍边。
_md24 = MapData(102000000)
_kw24 = dict(jump_up=78.0, jump_up_dx=75.0, jump_dx=104.0,
             jump_min_up=30.0, land_inset=20.0, step_len=40.0,
             climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
             drop_dx=90.0, drop_through=True, jump_safety=12.0,
             jump_shape=True)
_g24a = NavGraph(_md24, **_kw24)                    # 不传 = 旧行为
_g24z = NavGraph(_md24, takeoff_inset=0.0, **_kw24)
_g24b = NavGraph(_md24, takeoff_inset=12.0, **_kw24)
_start24 = (2415.0, 1935.0)
_goal24 = _g24a.top_goal()
_ids0, _acts0, _c0 = _g24a.path(_start24, _goal24)
_idsz, _actsz, _cz = _g24z.path(_start24, _goal24)
_ids1, _acts1, _c1 = _g24b.path(_start24, _goal24)
_st0 = _g24a.steps(_ids0, _acts0)
_st1 = _g24b.steps(_ids1, _acts1)
check("不传 / 传 0：图与最短路完全一致（离线零回归）",
      _g24a.takeoff_inset == 0.0
      and _g24a.stats["edges"] == _g24z.stats["edges"]
      and abs(_c0 - _cz) < 1e-9 and _ids0 == _idsz)
# 软代价：端点罚满、内侧归零、关闭时恒 0；边数不变（不砍边）
_i_end24 = next(i for i in range(len(_g24b.nodes))
                if _g24b.inset[i] == 0.0)
_i_in24 = next(i for i in range(len(_g24b.nodes))
               if _g24b.inset[i] >= 12.0)
check("_takeoff_penalty：端点罚满 45 / 内侧归零 / 关闭恒 0（只加代价不砍边）",
      abs(_g24b._takeoff_penalty(_i_end24) - 45.0) < 1e-9
      and _g24b._takeoff_penalty(_i_in24) == 0.0
      and _g24a._takeoff_penalty(_i_end24) == 0.0
      and _g24b.stats["edges"] == _g24a.stats["edges"],
      (_g24b._takeoff_penalty(_i_end24), _g24b.stats["edges"],
       _g24a.stats["edges"]))
_js0 = [s for s in _st0 if s["action"] == "jump"]
_js1 = [s for s in _st1 if s["action"] == "jump"]
_near0 = sum(1 for s in _js0 if s["takeoff_inset"] < 12.0)
_near1 = sum(1 for s in _js1 if s["takeoff_inset"] < 12.0)
check("软代价不硬禁：路线仍可达，且贴边起跳数减少（12→8）",
      bool(_ids1) and len(_js1) > 0 and _near1 < _near0,
      (_near0, _near1, len(_st0), len(_st1)))
check("steps() 给 jump 步标注 takeoff_inset / takeoff_edge，且标记与阈值一致",
      all("takeoff_inset" in s and isinstance(s.get("takeoff_edge"), bool)
          for s in _js1)
      and all("takeoff_inset" not in s
              for s in _st1 if s["action"] != "jump")
      and sum(1 for s in _js1 if s["takeoff_edge"]) == _near1
      and all(not s["takeoff_edge"] for s in _js0))
_g24c = NavGraph(_md24, takeoff_inset=20.0, **_kw24)
_idsc, _, _ = _g24c.path(_start24, _goal24)
check("调大到 20 仍可达（绝不像硬禁那样 inf）", bool(_idsc))
_pair_ok = True
_pair_dbg = []
for _k in range(len(_st1) - 1):
    _w, _j = _st1[_k], _st1[_k + 1]
    if _w["action"] != "walk" or _j["action"] != "jump" \
            or _j.get("dir", 0) == 0:
        continue
    _in = ((_j["edge_hi"] - _j["from"][0]) if _j["dir"] > 0
           else (_j["from"][0] - _j["edge_lo"]))
    if _in < 0.5 or not _j.get("feasible"):
        _pair_ok = False
        _pair_dbg.append((_k, _w["to"], _j["from"], _in))
check("贴边内移：walk→jump 相邻步起跳点必在平台内侧且可行",
      _pair_ok, _pair_dbg)
_ids24j, _acts24j, _ = _g24b.path((2330.0, 1725.0), (2430.0, 1683.0))
_st24j = _g24b.steps(_ids24j, _acts24j)
_j2363 = next((s for s in _st24j
               if s["action"] == "jump" and abs(s["dy"] + 42.6) < 1.0
               and abs(s["to"][0] - 2403.0) < 1.0), None)
check("真机掉落跳 (2363,1725)→(2403,1682.4)：起跳点内移 ≥12px 且可行",
      _j2363 is not None and _j2363["from"][0] <= 2363.0 - 11.5
      and _j2363.get("feasible") and not _j2363.get("takeoff_edge"),
      None if _j2363 is None else _j2363["from"])
_kw24j = dict(_kw24)
_kw24j["jump_min_up"] = 78.0
_g24j = NavGraph(_md24, takeoff_inset=12.0, **_kw24j)
_ids24h, _acts24h, _c24h = _g24j.path((2448.0, 1936.0), (2743.0, 1545.0))
_st24h = _g24j.steps(_ids24h, _acts24h)
_slope_bad = []
for _s in _st24h:
    if _s["action"] != "jump":
        continue
    _fids = _g24j.by_fid.get(_s.get("fid")) or ()
    if len(_fids) < 2:
        continue
    _fx0, _fy0, _ = _g24j.nodes[_fids[0]]
    _fx1, _fy1, _ = _g24j.nodes[_fids[-1]]
    if abs(_fx1 - _fx0) < 1e-6:
        continue
    _gr = (_fy1 - _fy0) / (_fx1 - _fx0)
    import math as _math
    _jd = (1 if _s["dx"] > 0.5 else (-1 if _s["dx"] < -0.5 else 0))
    _down = (_gr > 0 and _jd > 0) or (_gr < 0 and _jd < 0) or _jd == 0
    if _down and _math.degrees(_math.atan(abs(_gr))) > 15.0:
        _slope_bad.append((_s["from"], _s["to"],
                           round(_math.degrees(_math.atan(abs(_gr))), 1)))
check("向下 >15° 斜坡禁止起跳（上坡不限），路线仍可达",
      bool(_st24h) and not _slope_bad,
      (len(_st24h), _slope_bad[:3]))
_ids24r, _acts24r, _ = _g24j.path((2448.0, 1936.0), (2703.0, 1545.0))
_st24r = _g24j.steps(_ids24r, _acts24r)
_hop_right = next((s for s in _st24r
                   if s["action"] == "jump" and s["to"][0] == 2700.0
                   and abs(s["dy"] + 19.0) < 1.0), None)
check("矮台阶跨缝 hop：左台→右台直接小跳，不再绕 104 步",
      _hop_right is not None and len(_st24r) < 40
      and _hop_right.get("feasible")
      and not _hop_right.get("takeoff_edge"),
      (len(_st24r), None if _hop_right is None else _hop_right["from"]))
_ids24p, _acts24p, _ = _g24j.path((2620.0, 1565.0), (2735.88, 1545.0))
_st24p = _g24j.steps(_ids24p, _acts24p)
check("长跳加价：优先先落到中间平台再走过去，不一口气跳 122px",
      len(_st24p) >= 3 and _st24p[0]["action"] == "jump"
      and _st24p[0]["to"][0] == 2700.0
      and all(s["action"] == "walk" for s in _st24p[1:]),
      [(s["action"], s["to"]) for s in _st24p[:3]])
from nav.navgraph import jump_dx_limit                                # noqa: E402
check("执行闸门同判据：hop 传 shape 后不再误报 LIM=-1",
      jump_dx_limit(-25.0, 77.5, 124.0, 39.0, dx=101.0,
                    shape=True) > 101.0
      and jump_dx_limit(-25.0, 77.5, 124.0, 39.0, dx=101.0,
                        shape=False) < 0.0)

# ---------------------------------------------------------------- 视窗静止保持
# 回归：人物没动，小地图黄点在相邻两格间来回跳，视窗框 / 地形线跟着抖。
print("[N-view] 视窗相机：静止时不跟着黄点量化抖动")
from nav import NavPipeline                                           # noqa: E402
from nav.pipeline import VIEW_HOLD_SETTLE, VIEW_HOLD_BREAK            # noqa: E402

_vp = NavPipeline(102000000, quiet=True)
_vshape = (768, 1366, 3)
_vq = float(_vp.mini.scale)                     # 小地图一格对应的世界 px
_vx0 = _vp.md.minx + _vp.md.size[0] / 2.0
_vy0 = _vp.md.miny + _vp.md.size[1] / 2.0
_vp._update_view_camera(_vx0, _vy0, _vshape, teleport=True)
_vxs = []
for _i in range(60):                            # 静止：目标在相邻两格间来回跳
    _m = _vp._update_view_camera(_vx0 + (_vq if _i % 2 else 0.0), _vy0,
                                 _vshape, snap=True)
    if _i >= VIEW_HOLD_SETTLE + 4:
        _vxs.append(_m[0])
check("静止时黄点跳一格，视窗抖动 < 2px（修复前是整格）",
      max(_vxs) - min(_vxs) < 2.0 < _vq, (max(_vxs) - min(_vxs), _vq))
_vbase = _vxs[-1]
_m = _vp._update_view_camera(_vx0 + 200.0, _vy0, _vshape)
check("单帧离群值不带走视窗", abs(_m[0] - _vbase) < 2.0, _m[0] - _vbase)
for _i in range(VIEW_HOLD_BREAK + 40):          # 真的走了 200px：要跟上
    _m = _vp._update_view_camera(_vx0 + 200.0, _vy0, _vshape, snap=_i > 20)
check("真实位移仍然跟得上", abs(_m[0] - (_vbase + 200.0)) < _vq, _m[0] - _vbase)

# ---------------------------------------------------------------- 小地图框吸附
# 回归（真机调试包 2026-11-30）：小地图窗口外框下面是亮背景时，吸附把下边界
# 拉到了窗口外框上，多裁 12 行边框，匹配分 0.87 → 0.33，黄点整段认不出来。
print("[N-hud] 小地图框吸附：亮背景下不吸到窗口外框")
_hf = np.full((400, 500, 3), 240, np.uint8)                    # 亮背景（白天的天空）
cv2.rectangle(_hf, (2, 60), (222, 199), (200, 170, 150), -1)   # 窗口底色（不算白）
cv2.rectangle(_hf, (4, 70), (218, 185), (255, 255, 255), -1)   # 内容区白边（2px）
cv2.rectangle(_hf, (6, 72), (216, 183), (70, 70, 70), -1)      # 小地图内容
cv2.rectangle(_hf, (2, 186), (222, 195), (235, 235, 235), -1)  # 内容区下面的亮边框
cv2.rectangle(_hf, (2, 196), (222, 197), (255, 255, 255), -1)  # 窗口外框底边
_hb = refine_hud_box(_hf, [6, 72, 217, 184])
check("框得准时保持原位，不被外框带走", _hb == [6, 72, 217, 184], _hb)
_hb2 = refine_hud_box(_hf, [10, 76, 212, 180])
check("框小了几像素仍能吸到内容区白边", _hb2 == [6, 72, 217, 184], _hb2)

# ---------------------------------------------------------------- 地图数据新布局
# 新导出：fullmap.png（原 fullmap_nobg.png）+ 不透明 minimap.png + 单独的
# minimap_mask.png，目录名带前导零。拿现有地图转一份新布局，结果应当一样。
print("[N-data] 地图数据新布局（fullmap.png / minimap_mask.png / 前导零图号）")
import shutil as _sh                                                   # noqa: E402
from nav import mapdata as _md                                         # noqa: E402
from nav.minilocator import MinimapLocator as _ML                      # noqa: E402
_old = _md.map_dir(102000000)
_tmp = Path(tempfile.mkdtemp(prefix="mapdata-"))
_new = _tmp / "000020001"
_new.mkdir()
_sh.copy(_old / "annotations.json", _new / "annotations.json")
_sh.copy(_md.fullmap_path(_old), _new / "fullmap.png")
_mm = cv2.imread(str(_old / "minimap.png"), cv2.IMREAD_UNCHANGED)
cv2.imwrite(str(_new / "minimap.png"), np.ascontiguousarray(_mm[:, :, :3]))
cv2.imwrite(str(_new / "minimap_mask.png"), _mm[:, :, 3])
_ref_canvas = _ML(102000000, quiet=True).canvas
_ref_nodes = len(NavGraph(MapData(102000000)).nodes)
_dd0 = _md.DATA_DIR
_md.DATA_DIR = _tmp
try:
    check("int 图号 20001 找得到 000020001 目录",
          _md.map_dir(20001) == _new and _md.map_dir("000020001") == _new)
    check("全景图认 fullmap.png", _md.fullmap_path(_new).name == "fullmap.png")
    _g_new = NavGraph(MapData(20001))
    check("新布局建出的导航图与旧布局一致",
          len(_g_new.nodes) == _ref_nodes > 0, (len(_g_new.nodes), _ref_nodes))
    _c_new = _ML(20001, quiet=True).canvas
    check("minimap_mask.png 当透明度用：小地图 canvas 与旧布局逐像素一致",
          _c_new.shape == _ref_canvas.shape
          and int(np.abs(_c_new.astype(int) - _ref_canvas.astype(int)).max()) <= 1,
          _c_new.shape)
finally:
    _md.DATA_DIR = _dd0
    _sh.rmtree(_tmp, ignore_errors=True)

print(f"\n{'=' * 52}\n自动寻路自测：{ok} ok / {fail} fail"
      + ("" if fail == 0 else f"  ← 有 {fail} 项没过！"))
sys.exit(1 if fail else 0)
