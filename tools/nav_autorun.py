# -*- coding: utf-8 -*-
"""自动寻路真机入口：抓屏 -> 定位 -> 规划 -> 按键 -> 闭环，把角色送上地图最顶端。

三种模式（互不干扰，越靠前越安全）
--------------------------------
1) --once      只抓一帧：定位 + A* 规划 + 画 overlay，打印坐标/anchor 校准信息后退出。
               **不实例化按键出口、不发任何真键、不需要管理员**。上线前先用它确认
               「窗口能抓到 / 定位准不准 / anchor_dy 该取多少 / 路径通不通」。
2) --dry-run   纯离线：SimWorld 当假游戏，跑完整条 定位(伪)->规划->执行->反馈 链路。
               不碰窗口、不发系统按键，任何时候都能跑，用来做提交前自测。
3) (默认) 真机 连游戏窗口，用 bot/hidinput 发真键。默认走**软件注入 SendInput**，
                **必须以管理员身份启动**（游戏是管理员进程，UIPI 会丢弃低权限注入），
                scripts/go_top.bat 会先 UAC 提权，额外参数原样透传。
                CH9329F 小板当前没应答；若插好小板可 --input hid（硬件 HID 不需管理员）。

安全（和 bot.Bot / AutoRunner 同一套前提）：
  - 只在游戏窗口**前台**时发键；失焦立刻 release_all，绝不往别的窗口打字。
  - 定位连续丢失 / 到达 / 超时 / 卡死耗尽 -> 松键停机。
  - 退出或 Ctrl-C 一定补一帧 HID 全零帧，避免方向键卡在按下状态让角色一直跑。

真机模式默认**录制过程**（"自己试试看"要能看到结果，不只是最后一句 reached）：
  - 每 N 帧存一张叠图：地形/绳梯 + 已走过的轨迹折线 + 当前脚底 + 状态文字；
  - 逐帧写 track.jsonl（时间/坐标/动作/按键/重规划/前台/定位来源）；
  - 每秒打印一行进度（y 与累计爬升高度），跑完写 report.json 汇总。
  录制挂在 observe() 上——AutoRunner 每帧必调它，既拿得到原始帧也拿得到坐标，
  不用改 driver.py 的循环、不侵入控制逻辑。--no-record 可关。

用法示例：
    python tools/nav_autorun.py --once                      # 上线前校准
    python tools/nav_autorun.py --once --overlay-out .tmp/image/nav/autorun_once.png
    python tools/nav_autorun.py --dry-run                   # 离线自测
    python tools/nav_autorun.py                             # 真机(默认=管理员软件注入)
    python tools/nav_autorun.py --input soft                # 同上，显式写法
    python tools/nav_autorun.py --input hid --port COM5     # 真机(硬件小板, 不需管理员)
    python tools/nav_autorun.py --anchor-dy 96 --max-seconds 240
    python tools/nav_autorun.py --input soft --jump-up 78 --jump-dx 105
                                            # 真机校准：补定位偏差 + 按实测跳跃高度规划
    python tools/nav_autorun.py --dry-run --step-len 44 --walk-lead 4
                                            # 网格密度调到 44、额外提前量 4px
                                            # （正常留 0，由在线测速自动算过冲）

键位（用户拍板）：方向键 上/下/左/右 = 人物上下左右，Alt = 跳；遇绳按上爬，
够不到就跳起再按上。规划器只连 jump_feasible 判为可行的跳，不会去够跳不上的距离。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav import (MapData, NavGraph, NavPipeline, Overlay,          # noqa: E402
                 SimWorld, AutoRunner, wincap)
from nav.navgraph import (JUMP_UP, JUMP_DX, JUMP_MIN_UP, LAND_INSET,  # noqa: E402
                          SAMPLE)

MAP_ID = 102000000
DEFAULT_ANCHOR_DY = 96.0        # NavPipeline 给人物中心，图节点是脚底，中心比脚底高约 96px
DEFAULT_TICK = 0.033            # ~30Hz


# ---------------------------------------------------------------- 按键出口
def make_sender(kind, port):
    """返回 (send(name,down), release_all(), 描述, 是否需要管理员)。

    延迟 import：--once / --dry-run 不会碰 bot / hidinput，也就不会扫串口或发键。
    """
    if str(ROOT / "webui") not in sys.path:
        sys.path.insert(0, str(ROOT / "webui"))
    if kind == "soft":
        import bot
        # Sender("soft") 不扫串口，且会检查 SendInput 返回值（被 UIPI 拒时写 .err）
        s = bot.Sender("soft")
        return s, s.release_all, "软件注入 SendInput（要求管理员）", True
    if kind == "hid":
        from inputs import hid as hidinput
        p = port or hidinput.find_port()
        if not p:
            raise RuntimeError("没找到应答 CH9329 的串口（小板没插/驱动没装？）")
        k = hidinput.HidKeyboard(p)
        return k, k.release_all, f"硬件 HID {p}", False
    if kind == "auto":
        import bot
        s = bot.Sender("auto", port)
        # 构造时若真连上了 CH9329，就是硬件键盘事件，不需要管理员；
        # 只有回落到软件注入才受 UIPI 限制。别一刀切按"最严格"误拦。
        got_hid = getattr(s, "hid", None) is not None
        if got_hid:
            return s, s.release_all, f"auto → 硬件 HID {s.hid.port}", False
        return s, s.release_all, "auto → 软件注入回落（要管理员）", True
    raise ValueError(f"未知 --input: {kind}")


def make_null_sender():
    """录音器：只记 (name, down)，绝不往系统发键。给 --dry-run 兜底/自测用。"""
    log = []

    def send(name, down):
        log.append((name, bool(down)))

    return send, log


# ---------------------------------------------------------------- --once
def run_once(args):
    """抓一帧，定位 + 规划 + 叠图，并打印 anchor_dy 校准线索。不发键、不需窗口前置。"""
    import cv2

    hwnd = None
    if args.shot:
        frame = cv2.imread(args.shot)
        if frame is None:
            raise RuntimeError(f"读不到截图: {args.shot}")
        src = f"文件 {args.shot}"
    else:
        hwnd = wincap.find_window()
        if not hwnd:
            raise RuntimeError("找不到游戏窗口（标题含「游戏」）")
        frame = wincap.grab_frame(hwnd)
        src = f"窗口 hwnd={hwnd}"

    nav = NavPipeline(args.map, quiet=True)   # --once 的 stdout 必须只有 JSON
    st = nav.update(frame)
    md = nav.md
    graph = NavGraph(md, jump_up=args.jump_up, jump_up_dx=args.jump_up_dx,
                     jump_dx=args.jump_dx,
                     jump_min_up=args.jump_min_up, land_inset=args.land_inset,
                     step_len=args.step_len, rope_anchor=args.rope_anchor,
                     rope_jump_dx=args.rope_jump_dx,
                     drop_dx=args.drop_dx,
                     drop_through=args.drop_through,
                     jump_safety=args.jump_safety,
                     takeoff_inset=getattr(args, "takeoff_inset", 0.0),
                     jump_shape=args.jump_shape,
                     double_jump=getattr(args, "double_jump", False),
                     double_jump_dx=getattr(args, "double_jump_dx", None))
    goal = tuple(args.goal) if args.goal else graph.top_goal()

    pw = st.get("player_world")            # 人物中心（小地图黄点/名牌）
    out = {
        "source": src,
        "frame_size": [frame.shape[1], frame.shape[0]],
        "locate_ms": st.get("ms"),
        "cam_ok": st.get("ok"),
        "cam_mode": st.get("mode"),
        "cam_M": st.get("cam", {}).get("M"),
        "mini_ok": st.get("mini", {}).get("ok"),
        "mini_world": st.get("mini", {}).get("world"),
        "plate_ok": st.get("plate", {}).get("ok"),
        "plate_screen": st.get("plate", {}).get("screen"),
        "player_world_center": pw,
        "player_source": st.get("player_source"),
        "consistent": st.get("consistent"),
        "anchor_dy": args.anchor_dy,
        "top_goal": list(goal),
        "graph": graph.stats,
    }

    ids = acts = None
    if pw is not None:
        # 中心 -> 脚底，再规划；ground_at 用来核对 anchor_dy 取得对不对：
        # 脚底 y 应该正好落在某段地面上（tol 内），偏差大就说明 anchor_dy 要调。
        feet = (float(pw[0]), float(pw[1]) + args.anchor_dy)
        out["feet"] = list(feet)
        g = md.ground_at(feet[0], feet[1], tol=90.0)
        out["feet_nearest_ground_y"] = round(g[1], 1) if g else None
        out["feet_ground_gap"] = round(feet[1] - g[1], 1) if g else None
        ids, acts, cost = graph.path(feet, goal)
        out["reachable"] = ids is not None
        out["raw_steps"] = len(acts) if acts else 0
        out["cost"] = round(cost, 1)
        if ids is not None:
            steps = graph.steps(ids, acts)
            from collections import Counter
            out["structured_steps"] = len(steps)
            out["actions"] = dict(Counter(s["action"] for s in steps))
            out["path_ok"] = graph.path_ok(ids, acts)
            out["foot_to_goal_dx"] = round(goal[0] - feet[0], 1)
            out["foot_to_goal_dy"] = round(goal[1] - feet[1], 1)

        if args.overlay_out:
            img = Overlay(nav.loc).draw(frame.copy(), path_ids=ids, graph=graph)
            if pw is not None:
                Overlay(nav.loc).world_marker(img, feet[0], feet[1],
                                              label="feet", color=(0, 0, 255))
            p = Path(args.overlay_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
            out["overlay_out"] = str(p)
    else:
        out["reachable"] = False
        out["note"] = "这一帧没定位到人物：把游戏窗口置于前台、可见，再试；或先用 --shot 截图"

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


# ---------------------------------------------------------------- --dry-run
def run_dry(args):
    """纯离线闭环：SimWorld 当假游戏，不发真键、不碰窗口。"""
    md = MapData(args.map)
    graph = NavGraph(md, jump_up=args.jump_up, jump_up_dx=args.jump_up_dx,
                     jump_dx=args.jump_dx,
                     jump_min_up=args.jump_min_up, land_inset=args.land_inset,
                     step_len=args.step_len, rope_anchor=args.rope_anchor,
                     rope_jump_dx=args.rope_jump_dx,
                     drop_dx=args.drop_dx,
                     drop_through=args.drop_through,
                     jump_safety=args.jump_safety,
                     takeoff_inset=getattr(args, "takeoff_inset", 0.0),
                     jump_shape=args.jump_shape,
                     double_jump=getattr(args, "double_jump", False),
                     double_jump_dx=getattr(args, "double_jump_dx", None))
    goal = tuple(args.goal) if args.goal else graph.top_goal()
    world = SimWorld(md, start=tuple(args.start), noise=args.noise,
                     anchor_dy=args.anchor_dy)
    events = []

    def clock():
        world.advance(DEFAULT_TICK)
        return world.player_world(), None

    runner = AutoRunner(graph,
                        observe=lambda: world.player_world(),
                        send=world,                      # SimWorld.__call__ 就是 sender
                        goal=goal,
                        fg=lambda: True,                 # 离线恒「前台」
                        focus=lambda: True,
                        on_event=lambda k, d: events.append(k),
                        tick=DEFAULT_TICK,
                        max_seconds=0,                   # 离线用帧数兜底，不看墙钟
                        anchor_dy=args.anchor_dy,
                        walk_lead=args.walk_lead,
                        jump_lead=getattr(args, "jump_lead", None),
                        speed_brake=getattr(args, "speed_brake", 0.0),
                        cruise=getattr(args, "cruise", False),
                        jump_align=getattr(args, "jump_align", None),
                        edge_slow=getattr(args, "edge_slow", None))
    res = runner.run(clock=clock, max_frames=args.frames)
    res["events"] = {k: events.count(k) for k in set(events)}
    res["final_feet"] = list(world.feet())
    res["goal"] = list(goal)
    try:
        runner.pilot.release_all()
    except Exception:
        pass
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


# ---------------------------------------------------------------- 过程录制
def _make_recorder(args, nav, graph, goal):
    """建一个录制器（或 None）。--no-record 时完全不碰磁盘。"""
    if args.no_record:
        return None
    from collections import Counter
    d = Path(args.record_dir) if args.record_dir else (
        ROOT / ".tmp/image" / "nav" / "go_top" / time.strftime("%Y%m%d_%H%M%S"))
    d.mkdir(parents=True, exist_ok=True)
    return {
        "dir": d, "every": max(1, args.record_every), "graph": graph,
        # nav=None 时不做地形叠加（纯合成帧自测用）；真机永远传真定位器
        "goal": list(goal), "ov": Overlay(nav.loc) if nav is not None else None,
        "runner": None,
        "track": [], "images": 0, "last_image": None,
        "t0": time.perf_counter(), "last_progress": 0.0,
        "actions": Counter(), "lost_frames": 0, "no_focus_frames": 0,
        "log": open(d / "track.jsonl", "w", encoding="utf-8"),
    }


def _record(rec, frame, pw, st, n, fg_ok, anchor_dy):
    """每帧调一次：写一条轨迹 + 每 N 帧存一张叠图 + 每秒打印进度。"""
    import cv2
    r = rec["runner"]
    prog = r.pilot.progress() if r else {}
    action = prog.get("action")
    keys = sorted(r.pilot._held) if r else []
    t = round(time.perf_counter() - rec["t0"], 2)
    feet = ([round(float(pw[0]), 1), round(float(pw[1]) + anchor_dy, 1)]
            if pw is not None else None)
    min_y = r.min_y if r else None
    row = {
        "t": t, "frame": n, "feet": feet,
        "center": [round(float(pw[0]), 1), round(float(pw[1]), 1)] if pw is not None else None,
        "min_y": round(min_y, 1) if min_y is not None else None,
        "action": action, "step": prog.get("i"), "steps": prog.get("n"),
        "keys": keys, "replans": r.replans if r else 0,
        "fg": bool(fg_ok), "locate": st.get("player_source"),
        "cam_mode": st.get("mode"),
        "mini_ok": bool(st.get("mini", {}).get("ok")),
    }
    rec["log"].write(json.dumps(row, ensure_ascii=False) + "\n")
    if action:
        rec["actions"][action] += 1
    if pw is None:
        rec["lost_frames"] += 1
    if not fg_ok:
        rec["no_focus_frames"] += 1
    if feet:
        rec["track"].append(feet)
        if len(rec["track"]) > 1200:
            rec["track"] = rec["track"][-1200:]

    if t - rec["last_progress"] >= 1.0:
        rec["last_progress"] = t
        start = r.start if r else None
        climbed = round(start[1] - min_y, 1) if (start and min_y is not None) else None
        print(f"[进度] t={t:6.1f}s y={feet[1] if feet else '?':>9} "
              f"爬升={climbed if climbed is not None else '?':>7} "
              f"act={str(action):<6} step={prog.get('i')}/{prog.get('n')} "
              f"keys={','.join(keys) or '-':<10} replan={r.replans if r else 0} "
              f"fg={bool(fg_ok)}", flush=True)

    if n % rec["every"] == 0:
        img = _snapshot(rec, frame, feet, row)
        p = rec["dir"] / f"f{n:06d}.jpg"
        cv2.imwrite(str(p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        rec["images"] += 1
        rec["last_image"] = str(p)
        rec["log"].flush()


def _snapshot(rec, frame, feet, row):
    """原帧 + 地形/绳梯 + 走过的轨迹折线 + 当前脚底 + 状态条。"""
    import cv2
    img = frame.copy()
    ov = rec["ov"]
    if ov is not None:
        # 叠图只是"给人看的"，定位器冷启动/跟丢时 M 可能为 None；
        # 整块包起来，绝不能因为画不出来就把控制循环带崩。
        try:
            # 不画规划路径：那要每次 A*；轨迹折线才是"实际走到哪"
            ov.draw(img, graph=rec["graph"], show_path=False, alpha=0.55)
            pts = [ov._p(x, y) for x, y in rec["track"]]
            pts = [p for p in pts if p]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, (0, 0, 255), 2, cv2.LINE_AA)
            if feet:
                ov.world_marker(img, feet[0], feet[1], label="feet",
                                color=(0, 255, 255))
            gp = ov._p(rec["goal"][0], rec["goal"][1])
            if gp:
                cv2.drawMarker(img, gp, (0, 255, 0), cv2.MARKER_STAR, 22, 2)
        except Exception:                                    # noqa: BLE001
            pass
    lines = [
        f"frame {row['frame']}  t={row['t']}s",
        f"feet {row['feet']}  min_y={row['min_y']}",
        f"act={row['action']} step={row['step']}/{row['steps']} "
        f"keys={','.join(row['keys']) or '-'}",
        f"replans={row['replans']} fg={row['fg']} "
        f"locate={row['locate']} cam={row['cam_mode']} mini={row['mini_ok']}",
    ]
    cv2.rectangle(img, (6, 6), (620, 20 + 22 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (14, 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _write_report(rec, res, args, graph, admin, desc):
    """跑完写 report.json，并把摘要并进返回结果。"""
    goal = res.get("goal")
    start = res.get("start")
    min_y = res.get("min_y")
    climbed = round(start[1] - min_y, 1) if (start and min_y is not None) else None
    summary = {
        "reached_top": res.get("state") == "reached",
        "climbed_px": climbed,
        "goal_y": goal[1] if goal else None,
        "start_y": start[1] if start else None,
        "min_y": min_y,
        "input": args.input, "admin": admin, "sender": desc,
        # 校准参数写进报告，几次真机试跑才能对照（trial4 卡住就是靠这些字段复盘的）
        "anchor_dy": getattr(args, "anchor_dy", None),
        "jump_up": getattr(args, "jump_up", None),
        "jump_up_dx": getattr(args, "jump_up_dx", None),
        "rope_anchor": getattr(args, "rope_anchor", False),
        "rope_jump_dx": getattr(args, "rope_jump_dx", None),
        "drop_dx": getattr(args, "drop_dx", None),
        "drop_through": getattr(args, "drop_through", False),
        "jump_dx": getattr(args, "jump_dx", None),
        "jump_min_up": getattr(args, "jump_min_up", None),
        "jump_safety": getattr(args, "jump_safety", None),
        "takeoff_inset": getattr(args, "takeoff_inset", None),
        "jump_shape": getattr(args, "jump_shape", False),
        "double_jump": getattr(args, "double_jump", False),
        "double_jump_dx": getattr(args, "double_jump_dx", None),
        "land_inset": getattr(args, "land_inset", None),
        "step_len": getattr(args, "step_len", None),
        "walk_lead": getattr(args, "walk_lead", None),
        "jump_lead": getattr(args, "jump_lead", None),
        "jump_align": getattr(args, "jump_align", None),
        "edge_slow": getattr(args, "edge_slow", None),
        "speed_brake": getattr(args, "speed_brake", 0.0),
        "cruise": getattr(args, "cruise", False),
    }
    if rec:
        try:
            rec["log"].flush()
            rec["log"].close()
        except Exception:
            pass
        summary.update({
            "record_dir": str(rec["dir"]), "images": rec["images"],
            "last_image": rec["last_image"],
            "actions": dict(rec["actions"]),
            "lost_frames": rec["lost_frames"],
            "no_focus_frames": rec["no_focus_frames"],
        })
        (rec["dir"] / "report.json").write_text(
            json.dumps({**res, **summary}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"[报告] {rec['dir'] / 'report.json'}  |  录了 {rec['images']} 张过程帧",
              flush=True)
    res.update(summary)
    return res


# ---------------------------------------------------------------- 真机
def run_live(args):
    """连真机：抓屏 -> NavPipeline -> AutoRunner -> 按键出口，闭环往上爬。"""
    # 1) 窗口（不需要管理员）
    hwnd = wincap.find_window()
    if not hwnd:
        raise RuntimeError("找不到游戏窗口（标题含「游戏」）")
    ok, msg = wincap.bring_to_front(hwnd)
    print(f"[窗口] hwnd={hwnd} 前置: {msg}", flush=True)
    if not ok:
        print("[!] 窗口没能前置，先把游戏窗口点出来再跑；"
              "最小化状态抓不到帧（IsIconic）。", file=sys.stderr)

    # 2) 按键出口（先建才知道实际走硬件还是软件，据此判断要不要管理员）
    send, release_all, desc, need_admin = make_sender(args.input, args.port)
    admin = wincap.is_admin()
    print(f"[按键] {desc} | 管理员={admin} | 需要管理员={need_admin}", flush=True)
    if need_admin and admin is False and not args.force:
        print("[!] 实际走的是软件注入，但本进程不是管理员：游戏以管理员运行时 "
              "UIPI 会丢弃 SendInput，按键等于没按。请用管理员身份重跑，"
              "或插上 CH9329 小板走硬件 HID（--input hid / auto）。", file=sys.stderr)
        return {"state": "need_admin", "admin": False, "sender": desc}

    # 3) 定位 + 规划
    nav = NavPipeline(args.map, quiet=True)
    graph = NavGraph(nav.md, jump_up=args.jump_up, jump_up_dx=args.jump_up_dx,
                     jump_dx=args.jump_dx,
                     jump_min_up=args.jump_min_up, land_inset=args.land_inset,
                     step_len=args.step_len, rope_anchor=args.rope_anchor,
                     rope_jump_dx=args.rope_jump_dx,
                     drop_dx=args.drop_dx,
                     drop_through=args.drop_through,
                     jump_safety=args.jump_safety,
                     takeoff_inset=getattr(args, "takeoff_inset", 0.0),
                     jump_shape=args.jump_shape,
                     double_jump=getattr(args, "double_jump", False),
                     double_jump_dx=getattr(args, "double_jump_dx", None))
    goal = tuple(args.goal) if args.goal else graph.top_goal()
    print(f"[地图] {graph.stats} | 目标 {tuple(round(v,1) for v in goal)}", flush=True)

    # 4) 过程录制（挂在 observe 上，每帧必过，不侵入 AutoRunner 循环）
    rec = _make_recorder(args, nav, graph, goal)
    if rec:
        print(f"[录制] 每 {rec['every']} 帧存一张叠图 -> {rec['dir']}", flush=True)

    frames = [0]

    def observe(frame=None):
        f = wincap.grab_frame(hwnd) if frame is None else frame
        st = nav.update(f)
        frames[0] += 1
        pw = st.get("player_world")
        if rec:
            _record(rec, f, pw, st, frames[0],
                    wincap.is_foreground(hwnd), args.anchor_dy)
        return pw, f                               # (中心坐标|None, BGR帧)

    def on_event(kind, data):
        if kind in ("plan", "replan", "stuck"):
            pos = data.get("pos")
            print(f"[{kind}] replan={data.get('replan', 0)} "
                  f"pos={[round(v, 1) for v in pos] if pos else None} "
                  f"steps={data.get('steps') or data.get('n')}", flush=True)

    runner = AutoRunner(graph,
                        observe=observe,
                        send=send,
                        goal=goal,
                        fg=lambda: wincap.is_foreground(hwnd),
                        focus=lambda: wincap.bring_to_front(hwnd),
                        on_event=on_event,
                        tick=args.tick,
                        max_seconds=args.max_seconds,
                        anchor_dy=args.anchor_dy,
                        walk_lead=args.walk_lead,
                        jump_lead=getattr(args, "jump_lead", None),
                        speed_brake=getattr(args, "speed_brake", 0.0),
                        cruise=getattr(args, "cruise", False),
                        jump_align=getattr(args, "jump_align", None),
                        edge_slow=getattr(args, "edge_slow", None))
    if rec:
        rec["runner"] = runner
    print("[开始] Ctrl-C 可随时停机（会松开所有键）", flush=True)
    try:
        res = runner.run()
    except KeyboardInterrupt:
        res = {"state": "interrupted"}
    finally:
        try:
            runner.pilot.release_all()             # 逐键松（软件注入路径靠这个）
        except Exception:
            pass
        try:
            release_all()                          # HID 补一帧全零，防卡键
        except Exception:
            pass
    res["frames_grabbed"] = frames[0]
    res["goal"] = list(goal)
    res = _write_report(rec, res, args, graph, admin, desc)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="自动寻路：把角色送上地图最顶端")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true",
                      help="只抓一帧定位+规划+叠图，不发键、不需管理员（上线前校准）")
    mode.add_argument("--dry-run", action="store_true",
                      help="纯离线 SimWorld 闭环，不碰窗口/不发真键")
    ap.add_argument("--map", type=int, default=MAP_ID)
    ap.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"),
                    help="目标世界坐标，默认地图最顶端 top_goal()")
    ap.add_argument("--anchor-dy", type=float, default=DEFAULT_ANCHOR_DY,
                    help="人物中心->脚底的 y 偏移（真机 NavPipeline 约 96；若 --once "
                         "报 feet_ground_gap≈57，可试 153 把定位偏差补回来）")
    ap.add_argument("--rope-anchor", action="store_true",
                    help="在绳梯底/顶端地面精确补节点：路径正好走到绳子处停下"
                         "再爬，不受一格标定长度影响（默认关）")
    ap.add_argument("--rope-jump-dx", type=float, default=None,
                    help="斜跳上绳距离（默认关）。离绳水平距离 ≤ 此值时路径直接"
                         "从附近节点朝绳斜跳抓绳，不再走到绳子正下方对齐；"
                         "真机建议 60~90，0/不传 = 旧行为")
    ap.add_argument("--jump-up-dx", type=float, default=None,
                    help="斜跳峰值上限（默认=jump_up 旧行为）。按住方向键的跳"
                         "峰值必然低于垂直跳，贴着垂直上限的斜坡台阶必须正着跳；"
                         "真机垂直 ~76px 时可试 --jump-up-dx 58")
    ap.add_argument("--jump-up", type=float, default=JUMP_UP,
                    help="一次跳跃最大上升像素（默认 120 是离线标定；真机实测峰值 "
                         "只有 ~78px，可试 --jump-up 78 让规划器别连跳不上去的边）")
    ap.add_argument("--jump-dx", type=float, default=JUMP_DX,
                    help="一次跳跃最大水平距离（默认 165 是离线标定；真机轨迹从未 "
                         "成功跨过 >105px，可试 --jump-dx 105。注意与 jump-up 独立："
                         "只收紧 jump-up 时平跳仍会放行 165px 的假边）")
    ap.add_argument("--jump-min-up", type=float, default=JUMP_MIN_UP,
                    help="最小起跳高度（默认 0 不启用）。跳跃是固定腾空高度，rise "
                         "小于该值的矮台阶跳起来会越过、落不稳；真机建议 30。"
                         "图内部会夹紧到 jump_up/2，防止区间被压空导致不可达")
    ap.add_argument("--land-inset", type=float, default=LAND_INSET,
                    help="跳/落落点离平台端点的最小内缩像素（默认 0 不启用）。"
                         "A* 爱挑端点当落点、容易没站稳掉下去；真机建议 20，"
                         "短平台会自动放宽到中点")
    ap.add_argument("--step-len", type=float, default=SAMPLE,
                    help="A* 内部网格密度/地面采样间距（默认 40）。只影响图节点"
                         "疏密与可达性，不是「真机走一格多长」的标定项 —— "
                         "执行层已改为连续巡航 + 在线测速，行走步长与它解耦；"
                         "一般不用调，调太大节点变稀会断链；改了会重建导航图")
    ap.add_argument("--takeoff-inset", type=float, default=0.0,
                    help="起跳安全余量 px（默认 0=旧行为）。起跳点离平台端点"
                         "小于该值的跳加软代价让 A* 避开、并标为危险贴边跳；"
                         "只加代价不硬禁（硬禁会让窄台全图不可达）。真机建议 12")
    ap.add_argument("--jump-safety", type=float, default=0.0,
                    help="规划层跳跃安全余量 px（默认 0=旧行为）。连 jump 边时要求 "
                         "|dx| <= LIM-该值，从源头不把余量 1~3px 的贴线跳选进最短路；"
                         "真机建议 12。太大(>30)会砍掉楼梯跳边、逼 A* 绕远路")
    ap.add_argument("--drop-dx", type=float, default=None,
                    help="下落漂移（斜落）：下落 120px 高度时按住方向键能漂移"
                         "的水平距离，上限随高度 sqrt 增长；默认关 = 恒定 90px。"
                         "真机建议先按 90 试，再按实测漂移校准")
    ap.add_argument("--drop-through", action="store_true",
                    help="下穿软平台：站平台中间按住 下+跳 直接落到正下方，"
                         "不必走到平台端点（默认关）")
    ap.add_argument("--jump-shape", action="store_true",
                    help="严格跳跃姿态：向上跳只连正垂直(|dx|<=4) 或正 45°"
                         "(|dx|≈落差) 两种边，并按目标落点反推精确起跳点补进"
                         "采样序列，避免 30° 斜跳/歪一点点的伪垂直（默认关 = "
                         "旧行为；真机建议开）")
    ap.add_argument("--double-jump", action="store_true",
                    help="允许规划并执行二段跳（角色能在空中再点一次跳跃时启用；"
                         "默认关，避免把无空中跳技能的角色规划到不可达路线）")
    ap.add_argument("--double-jump-dx", type=float, default=None,
                    help="二段跳平地水平距离（默认 190px；60px 左右的上跳会"
                         "自动收紧，并继续扣 jump_safety 余量）")
    ap.add_argument("--cruise", action="store_true",
                    help="连续巡航：连续同向 walk 段内换步不松方向键（默认关）。"
                         "真机走长平路更连贯，离线闭环默认关保证零回归")
    ap.add_argument("--speed-brake", type=float, default=0.0,
                    help="松键响应延迟（秒，默认 0=关）。Pilot 在移动中在线"
                         "测出人物速度 v(px/s)，提前 v*该值 松键抵消惯性过冲；"
                         "真机建议 0.10。0 保持旧行为、离线零回归")
    ap.add_argument("--walk-lead", type=float, default=0.0,
                    help="额外人工提前松键量（默认 0）。松键惯性过冲现在由"
                         "Pilot 在线测速 × speed_brake 自动补偿，正常留 0；"
                         "只有自动补偿后仍系统性过冲/不到位时才微调这个")
    ap.add_argument("--jump-lead", type=float, default=None,
                    help="跳跃空中提前松方向量（默认 22=原行为）。跳跃落点总是"
                         "冲过黄圈就调大、落不到就调小")
    ap.add_argument("--jump-align", type=float, default=None,
                    help="起跳前预对齐容差 px（默认 10）。jump 步按下跳前先核对"
                         "实际站位与规划起跳点，超差就先微调走过去、停住再跳，"
                         "防止跳板边缘走过头掉落；0 = 旧行为（到点立即起跳）")
    ap.add_argument("--edge-slow", type=float, default=None,
                    help="边缘降速微调区半径 px（默认 60）。跳板接近步里人贴到"
                         "平台边缘该范围就改短脉冲点按低速挪动，松键惯性小、"
                         "不会滑出边缘；0 = 不降速（旧行为）")
    ap.add_argument("--input", choices=("soft", "hid", "auto"), default="soft",
                    help="真机按键出口；默认 soft=SendInput(要管理员) hid=CH9329 auto=优先硬件")
    ap.add_argument("--port", default="", help="CH9329 串口，如 COM3（留空自动扫）")
    ap.add_argument("--force", action="store_true",
                    help="非管理员也继续跑（仅为调试；按键大概率被 UIPI 丢弃）")
    ap.add_argument("--max-seconds", type=float, default=180.0, help="真机最长运行秒数")
    ap.add_argument("--tick", type=float, default=DEFAULT_TICK, help="真机控制周期")
    ap.add_argument("--shot", default="", help="--once 时改用本地截图而非抓窗口")
    ap.add_argument("--overlay-out", default="", help="--once 时叠加图输出路径")
    ap.add_argument("--record-dir", default="",
                    help="真机过程帧/轨迹/report.json 输出目录（默认 .tmp/image/nav/go_top/<时间戳>）")
    ap.add_argument("--record-every", type=int, default=15,
                    help="每多少帧存一张叠图（默认 15，约 0.5s 一张）")
    ap.add_argument("--no-record", action="store_true",
                    help="关掉真机过程录制，只打印最终结果")
    ap.add_argument("--start", nargs=2, type=float, default=(2265.0, 1935.0),
                    metavar=("X", "Y"), help="--dry-run 起点（脚底坐标）")
    ap.add_argument("--noise", type=float, default=0.0, help="--dry-run 定位噪声像素")
    ap.add_argument("--frames", type=int, default=4000, help="--dry-run 帧数上限")
    args = ap.parse_args(argv)

    try:
        if args.once:
            run_once(args)
        elif args.dry_run:
            res = run_dry(args)
            return 0 if res.get("state") == "reached" else 1
        else:
            res = run_live(args)
            return 0 if res.get("state") == "reached" else 1
    except Exception as e:                          # noqa: BLE001
        print(f"[错误] {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
