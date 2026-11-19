# -*- coding: utf-8 -*-
"""自动寻路真机入口：抓屏 -> 定位 -> 规划 -> 按键 -> 闭环，把角色送上地图最顶端。

三种模式（互不干扰，越靠前越安全）
--------------------------------
1) --once      只抓一帧：定位 + A* 规划 + 画 overlay，打印坐标/anchor 校准信息后退出。
               **不实例化按键出口、不发任何真键、不需要管理员**。上线前先用它确认
               「窗口能抓到 / 定位准不准 / anchor_dy 该取多少 / 路径通不通」。
2) --dry-run   纯离线：SimWorld 当假游戏，跑完整条 定位(伪)->规划->执行->反馈 链路。
               不碰窗口、不发系统按键，任何时候都能跑，用来做提交前自测。
3) (默认) 真机 连游戏窗口，用 bot/hidinput 发真键。软件注入(SendInput)必须
               **以管理员身份启动**（游戏是管理员进程，UIPI 会丢弃低权限注入），
               用根目录「以管理员启动.bat」那种方式提权；插了 CH9329F 小板走
               --input hid 则不需要管理员（硬件 HID 是独立 USB 键盘）。

安全（和 bot.Bot / AutoRunner 同一套前提）：
  - 只在游戏窗口**前台**时发键；失焦立刻 release_all，绝不往别的窗口打字。
  - 定位连续丢失 / 到达 / 超时 / 卡死耗尽 -> 松键停机。
  - 退出或 Ctrl-C 一定补一帧 HID 全零帧，避免方向键卡在按下状态让角色一直跑。

用法示例：
    python tools/nav_autorun.py --once                      # 上线前校准
    python tools/nav_autorun.py --once --overlay-out .image/nav/autorun_once.png
    python tools/nav_autorun.py --dry-run                   # 离线自测
    python tools/nav_autorun.py --input soft                # 真机(管理员, 软件注入)
    python tools/nav_autorun.py --input hid --port COM3     # 真机(硬件小板)
    python tools/nav_autorun.py --anchor-dy 96 --max-seconds 240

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
        # send_key 是纯函数；release_all 由 Pilot 逐键发 down=False 自己完成
        return bot.send_key, lambda: None, "软件注入 SendInput（要求管理员）", True
    if kind == "hid":
        import hidinput
        p = port or hidinput.find_port()
        if not p:
            raise RuntimeError("没找到应答 CH9329 的串口（小板没插/驱动没装？）")
        k = hidinput.HidKeyboard(p)
        return k, k.release_all, f"硬件 HID {p}", False
    if kind == "auto":
        import bot
        s = bot.Sender("auto", port)
        # 回落软件注入时同样需要管理员；这里按最严格情况提示
        return s, s.release_all, "auto（优先硬件，回落到软件注入）", True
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
            raise RuntimeError("找不到游戏窗口（标题含「冒险岛」）")
        frame = wincap.grab_frame(hwnd)
        src = f"窗口 hwnd={hwnd}"

    nav = NavPipeline(args.map, quiet=True)   # --once 的 stdout 必须只有 JSON
    st = nav.update(frame)
    md = nav.md
    graph = NavGraph(md)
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
    graph = NavGraph(md)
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
                        anchor_dy=args.anchor_dy)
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


# ---------------------------------------------------------------- 真机
def run_live(args):
    """连真机：抓屏 -> NavPipeline -> AutoRunner -> 按键出口，闭环往上爬。"""
    # 1) 权限：软件注入到管理员游戏窗口必须同权限；硬件 HID 不需要
    admin = wincap.is_admin()
    if admin is False and args.input in ("soft", "auto"):
        print("[!] 当前不是管理员。游戏以管理员运行时 UIPI 会丢弃 SendInput，"
              "按键等于没按。请用管理员身份重跑（根目录「以管理员启动.bat」同级方式），"
              "或改用 --input hid（CH9329 小板）。", file=sys.stderr)
        if not args.force:
            return {"state": "need_admin", "admin": False}

    # 2) 窗口
    hwnd = wincap.find_window()
    if not hwnd:
        raise RuntimeError("找不到游戏窗口（标题含「冒险岛」）")
    ok, msg = wincap.bring_to_front(hwnd)
    print(f"[窗口] hwnd={hwnd} 前置: {msg}", flush=True)
    if not ok:
        print("[!] 窗口没能前置，先把游戏窗口点出来再跑；"
              "最小化状态抓不到帧（IsIconic）。", file=sys.stderr)

    # 3) 按键出口（只在真机模式实例化，会扫串口/起后台线程）
    send, release_all, desc, need_admin = make_sender(args.input, args.port)
    print(f"[按键] {desc} | 管理员={admin} | 需要管理员={need_admin}", flush=True)

    # 4) 定位 + 规划
    nav = NavPipeline(args.map, quiet=True)
    graph = NavGraph(nav.md)
    goal = tuple(args.goal) if args.goal else graph.top_goal()
    print(f"[地图] {graph.stats} | 目标 {tuple(round(v,1) for v in goal)}", flush=True)

    frames = [0]

    def observe(frame=None):
        f = wincap.grab_frame(hwnd) if frame is None else frame
        st = nav.update(f)
        frames[0] += 1
        return st.get("player_world"), f          # (中心坐标|None, BGR帧)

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
                        anchor_dy=args.anchor_dy)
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
                    help="人物中心->脚底的 y 偏移（真机 NavPipeline 约 96）")
    ap.add_argument("--input", choices=("soft", "hid", "auto"), default="auto",
                    help="真机按键出口；soft=SendInput(要管理员) hid=CH9329 auto=优先硬件")
    ap.add_argument("--port", default="", help="CH9329 串口，如 COM3（留空自动扫）")
    ap.add_argument("--force", action="store_true",
                    help="非管理员也继续跑（仅为调试；按键大概率被 UIPI 丢弃）")
    ap.add_argument("--max-seconds", type=float, default=180.0, help="真机最长运行秒数")
    ap.add_argument("--tick", type=float, default=DEFAULT_TICK, help="真机控制周期")
    ap.add_argument("--shot", default="", help="--once 时改用本地截图而非抓窗口")
    ap.add_argument("--overlay-out", default="", help="--once 时叠加图输出路径")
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
