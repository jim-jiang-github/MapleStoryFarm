# -*- coding: utf-8 -*-
"""自动寻路「单步调试器」后端：抓屏 → 定位 → A* → 一步一确认 → 按键。

为什么独立成模块：webui/server.py 已经 4000 行，而且一 import 就开 90fps 抓屏
线程、motion/mm 循环、Bot 线程。这里只由 server.py 注入 grabber / encode 两个
现成能力，绝不反向 import server（避免循环导入），也不自己再开一条抓屏线程。

交互模型（用户要的「我先看清下一步，点一下再走」）：
  - 后台线程 20Hz 抓帧 + NavPipeline 定位 + 生成带标注的 JPEG 缓存。
  - 页面上列出 A* 拆出来的全部 steps，当前步高亮，并在画面上用红圈/箭头
    标出这一步的目的点。
  - 「下一步」只把**一个** step 喂给 Pilot；跑完 / stuck / 超时立刻松键回到
    idle 等下一次点击，绝不自动连跑。
  - 「重新规划」从角色当前实际位置重新 A*，方便看跳偏之后规划器怎么改主意。

安全（比全自动更严，因为是人在页面上一帧帧盯着）：
  - 默认只读出口，页面里选了 hid/auto/soft 才发真键；
  - 只在游戏窗口前台发键，失焦立刻松键停机；
  - 页面 2.5s 没轮询（关了标签页/断网）立刻松键停机，不让角色一直跑；
  - 急停按钮 / 服务退出都补一次 release_all + HID 全零帧。
"""
from __future__ import annotations

import collections
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav import NavPipeline, NavGraph, Overlay, Pilot, wincap   # noqa: E402

MAP_ID = 102000000
TICK = 0.05                 # 20Hz：抓屏/定位/控制
HEARTBEAT_SEC = 2.5         # 页面多久没轮询就松键停机
TRAIL_MAX = 400
PAGE = Path(__file__).with_name("navdbg.html")
HEADLESS = os.environ.get("MAPLE_HEADLESS") == "1"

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
        self.cfg = {"anchor_dy": 96.0, "jump_up": 78.0,
                    "input": "none", "port": ""}
        self.steps = []
        self.ids = []
        self.step_i = 0
        self.cost = None
        self.mode = "idle"           # idle / running / error
        self.err = ""
        self.sender = None
        self.release = None
        self.sender_desc = "只读（不发真键）"
        self.pilot = None
        self.frame_jpg = b""
        self.frame_no = 0
        self.info = {}
        self.log = collections.deque(maxlen=120)
        self.trail = collections.deque(maxlen=TRAIL_MAX)
        self.last_beat = time.monotonic()
        self.thread = None
        self.stop_evt = threading.Event()
        self._prev_t = None
        self._auto_plan_done = False     # 首次定位成功时自动出一次计划

    # ---- 由 server.py 注入，避免循环导入 ---------------------------------
    def bind(self, grabber, encode_fn, bring_fn=None):
        self.grabber = grabber
        self._encode = encode_fn
        self._bring = bring_fn

    # ---- 初始化（懒加载：第一次访问页面才建定位器/图/找窗口） ------------
    def ensure(self):
        with self.lock:
            if self.nav is None:
                self.nav = NavPipeline(MAP_ID, quiet=True)
                self.graph = NavGraph(self.nav.md, jump_up=self.cfg["jump_up"])
                self.ov = Overlay(self.nav.loc)
                self.goal = self.graph.top_goal()
                self._log(f"定位器/导航图就绪 jump_up={self.cfg['jump_up']}")
            if self.hwnd is None:
                self.hwnd = wincap.find_window()
                self._log(f"游戏窗口 hwnd={self.hwnd}")
            if not HEADLESS and (self.thread is None or not self.thread.is_alive()):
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
            self.hwnd = None
            self.steps = []
            self.ids = []
            self.step_i = 0
            self.frame_jpg = b""
            self.trail.clear()
            self.err = ""
            self.mode = "idle"
            self._auto_plan_done = False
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

    # ---- 规划 -----------------------------------------------------------
    def replan(self, pos=None):
        with self.lock:
            self.ensure()
            p = pos or self.info.get("feet") or self.info.get("player_world")
            if p is None:
                self.err = "还没定位到人物，等画面出来再点重新规划"
                self._log(self.err)
                return False
            ids, acts, cost = self.graph.path((float(p[0]), float(p[1])), self.goal)
            if ids is None:
                self.err = "从当前位置到顶端不可达（A* 返回 None）"
                self._log(self.err)
                return False
            self.ids = list(ids)
            self.steps = self.graph.steps(ids, acts)
            self.cost = round(float(cost), 1)
            self.step_i = 0
            self.err = ""
            self.trail.clear()
            self._auto_plan_done = True
            self._log(f"重新规划：{len(self.steps)} 步，代价 {self.cost}，"
                      f"起点 ({p[0]:.0f},{p[1]:.0f})")
            return True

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
            import hidinput
            p = self.cfg["port"] or hidinput.find_port()
            if not p:
                raise RuntimeError("没找到应答 CH9329 的串口（小板没插/被别的进程占了？）")
            k = hidinput.HidKeyboard(p)
            return k, k.release_all, f"硬件 HID {p}", None
        if kind == "soft":
            import bot
            return bot.send_key, lambda: None, "软件注入 SendInput（需管理员）", None
        # auto：优先硬件 HID，扫不到才回落软件注入
        import bot
        s = bot.Sender("auto", self.cfg["port"] or None)
        got = getattr(s, "hid", None) is not None
        desc = (f"auto → 硬件 HID {s.hid.port}" if got
                else "auto → 软件注入回落（需管理员）")
        return s, s.release_all, desc, None

    # ---- 单步 -----------------------------------------------------------
    def step(self):
        with self.lock:
            if self.mode == "running":
                return False, "上一步还在执行，等它跑完"
            self.ensure()
            if not self.steps or self.step_i >= len(self.steps):
                if not self.replan():
                    return False, self.err
            feet = self.info.get("feet")
            if feet is None:
                return False, "没定位到人物，不能发键"
            if not wincap.is_foreground(self.hwnd):
                return False, "游戏窗口不在前台，先点「窗口前置」"
            try:
                self.sender, self.release, self.sender_desc, _ = self._make_sender()
            except Exception as e:                           # noqa: BLE001
                self.err = f"按键出口起不来：{e}"
                self._log(self.err)
                return False, self.err
            st = self.steps[self.step_i]
            self.pilot = Pilot(self.sender)
            self.pilot.set_plan([st])
            self.pilot.begin(feet)
            self.mode = "running"
            self.err = ""
            self.info["last_res"] = None
            self.touch()
            self._log(f"执行 #{self.step_i + 1}/{len(self.steps)} "
                      f"{st['action'].upper()} {st['from']} -> {st['to']} "
                      f"[{self.sender_desc}]")
            return True, "开始执行"

    def skip(self):
        with self.lock:
            self._halt("跳过当前步")
            if self.step_i < len(self.steps):
                self.step_i += 1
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
                    self._log(f"[err] {self.err}")
                    self._halt("后台异常")
                    self.mode = "error"
            time.sleep(max(0.0, TICK - (time.perf_counter() - t0)))

    def _tick(self, dt):
        frame = self.grabber.snapshot()
        if frame is None:
            return
        with self.lock:
            st = self.nav.update(frame)
            pw = st.get("player_world")
            feet = ((float(pw[0]), float(pw[1]) + self.cfg["anchor_dy"])
                    if pw else None)
            fg = wincap.is_foreground(self.hwnd)

            mini = st.get("mini") or {}
            plate = st.get("plate") or {}
            cam = st.get("cam") or {}
            prev_res = self.info.get("last_res")
            prev_halt = self.info.get("last_halt")
            self.info = {
                "player_world": list(pw) if pw else None,
                "feet": list(feet) if feet else None,
                "source": st.get("player_source"),
                "mini_ok": bool(mini.get("ok")),
                "mini_conf": mini.get("conf"),
                "cam_mode": st.get("mode") or cam.get("mode"),
                "plate_ok": bool(plate.get("ok")),
                "consistent": st.get("consistent"),
                "ms": st.get("ms"),
                "fg": bool(fg),
                "hwnd": self.hwnd,
                "last_res": prev_res,       # 一步结束后状态栏仍要显示上一步结果
                "last_halt": prev_halt,
            }
            if feet:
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
                else:
                    res = self.pilot.tick(feet, dt)
                    self.info["last_res"] = res
                    if res["state"] in ("step_done", "plan_done", "stuck"):
                        self._halt("")   # 先松键，再记结果
                        if res["state"] != "stuck":
                            self.step_i += 1
                        self._log(f"步骤结束：{res['state']} "
                                  f"pos=({feet[0]:.0f},{feet[1]:.0f}) → "
                                  f"下一步 #{self.step_i + 1}/{len(self.steps)}")

            self.frame_jpg = self._annotate(frame, st, feet)
            self.frame_no += 1

    # ---- 标注 -----------------------------------------------------------
    def _annotate(self, frame, st, feet):
        out = frame.copy()
        try:
            out = self.ov.draw(out, geo=st.get("visible"),
                               path_ids=self.ids, graph=self.graph, alpha=0.85)
        except Exception:                                    # noqa: BLE001
            pass
        h, w = out.shape[:2]

        def p(wx, wy):
            q = self.ov._p(wx, wy)
            return q if q and -w < q[0] < 2 * w and -h < q[1] < 2 * h else None

        # 已走过的轨迹（黄）
        pts = [p(x, y) for x, y in self.trail]
        pts = [q for q in pts if q]
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, (0, 220, 255), 2, cv2.LINE_AA)

        # 人物：称号牌框 + 中心 + 脚底
        plate = st.get("plate") or {}
        if plate.get("ok") and plate.get("box"):
            bx, by, bw, bh = plate["box"]
            cv2.rectangle(out, (int(bx), int(by)),
                          (int(bx + bw), int(by + bh)), (255, 255, 0), 2)
        pw = st.get("player_world")
        if pw:
            q = p(pw[0], pw[1])
            if q:
                cv2.circle(out, q, 7, (255, 255, 0), 2)
                cv2.putText(out, "ME", (q[0] + 9, q[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        if feet:
            q = p(feet[0], feet[1])
            if q:
                cv2.drawMarker(out, q, (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(out, "FEET", (q[0] + 11, q[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # 已完成的步：绿色小点；当前步：箭头 + 醒目红圈 + 文字
        for k in range(min(self.step_i, len(self.steps))):
            q = p(*self.steps[k]["to"])
            if q:
                cv2.circle(out, q, 4, (60, 235, 95), -1)
        if self.step_i < len(self.steps):
            s = self.steps[self.step_i]
            a, b = p(*s["from"]), p(*s["to"])
            if a and b:
                cv2.arrowedLine(out, a, b, (0, 0, 255), 3, cv2.LINE_AA,
                                tipLength=0.18)
            if b:
                cv2.circle(out, b, 15, (0, 0, 255), 3)
                cv2.circle(out, b, 3, (0, 0, 255), -1)
                cv2.putText(out, f"NEXT #{self.step_i + 1} {s['action'].upper()}",
                            (b[0] + 18, b[1] - 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(out, f"({s['to'][0]:.0f},{s['to'][1]:.0f})",
                            (b[0] + 18, b[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 255), 1, cv2.LINE_AA)

        # 顶部状态条（英文，cv2 画中文会变方框）
        cv2.rectangle(out, (0, 0), (w, 26), (0, 0, 0), -1)
        bar = (f"MODE:{self.mode.upper()}  FG:{'OK' if self.info.get('fg') else 'NO'}"
               f"  SRC:{self.info.get('source') or '-':<8}"
               f"  MINI:{self.info.get('mini_conf')}"
               f"  STEP:{self.step_i + 1}/{len(self.steps)}"
               f"  FRAME:{self.frame_no}")
        cv2.putText(out, bar, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return self._encode(out, width=1100, quality=82)

    # ---- 对外状态 -------------------------------------------------------
    def state(self):
        with self.lock:
            return {
                "ok": self.nav is not None,
                "headless": HEADLESS,
                "mode": self.mode, "err": self.err,
                "sender": self.sender_desc,
                "cfg": dict(self.cfg),
                "goal": list(self.goal) if self.goal else None,
                "cost": self.cost,
                "steps": self.steps,
                "step_i": self.step_i,
                "frame_no": self.frame_no,
                "info": dict(self.info),
                "log": list(self.log)[-40:],
                "trail": list(self.trail)[-60:],
            }


dbg = NavDebugger()


async def _body(request):
    try:
        return await request.json()
    except Exception:                                        # noqa: BLE001
        return {}


@router.get("/navdbg", response_class=HTMLResponse)
async def page():
    dbg.touch()
    try:
        html = PAGE.read_text(encoding="utf-8")
    except OSError:
        return HTMLResponse("<h1>navdbg.html 不见了</h1>", status_code=500)
    return HTMLResponse(html, headers={"Cache-Control": "no-store, max-age=0"})


@router.get("/api/navdbg/state")
async def state():
    dbg.touch()
    if not dbg.ensure():
        return JSONResponse({"ok": False, "err": "定位器没起来"})
    return JSONResponse(dbg.state())


@router.get("/api/navdbg/frame")
async def frame():
    dbg.touch()
    if not dbg.ensure():
        return Response(b"", media_type="image/jpeg")
    with dbg.lock:
        jpg = dbg.frame_jpg
    if not jpg:
        # 后台线程还没画第一帧（或 headless）：同步画一张，别让页面一直空着。
        # 与后台线程共用 nav/ov，必须在同一把锁里跑。
        with dbg.lock:
            try:
                raw = dbg.grabber.snapshot()
                if raw is not None:
                    st = dbg.nav.update(raw)
                    feet = ((float(st["player_world"][0]),
                             float(st["player_world"][1]) + dbg.cfg["anchor_dy"])
                            if st.get("player_world") else None)
                    jpg = dbg._annotate(raw, st, feet)
            except Exception:                                # noqa: BLE001
                jpg = b""
    return Response(content=jpg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store, max-age=0",
                             "X-Frame-No": str(dbg.frame_no)})


@router.post("/api/navdbg/config")
async def config(request: Request):
    dbg.touch()
    d = await _body(request)
    with dbg.lock:
        old_jump = dbg.cfg["jump_up"]
        for k in ("anchor_dy", "jump_up", "input", "port"):
            if k in d:
                dbg.cfg[k] = float(d[k]) if k in ("anchor_dy", "jump_up") else str(d[k])
        if dbg.cfg["input"] not in ("none", "hid", "soft", "auto"):
            dbg.cfg["input"] = "none"
        if abs(dbg.cfg["jump_up"] - old_jump) > 1e-6 and dbg.nav is not None:
            dbg.graph = NavGraph(dbg.nav.md, jump_up=dbg.cfg["jump_up"])
            dbg._log(f"jump_up 改成 {dbg.cfg['jump_up']}，重建导航图")
            dbg.replan()
        dbg._log(f"参数：{dbg.cfg}")
    return JSONResponse({"ok": True, "cfg": dict(dbg.cfg)})


@router.post("/api/navdbg/replan")
async def replan():
    dbg.touch()
    ok = dbg.replan()
    return JSONResponse({"ok": ok, "err": dbg.err, "state": dbg.state()})


@router.post("/api/navdbg/step")
async def step():
    ok, msg = dbg.step()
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
    return JSONResponse({"ok": True, "state": dbg.state()})


@router.post("/api/navdbg/init")
async def init():
    dbg.touch()
    dbg.reset()
    return JSONResponse({"ok": True, "state": dbg.state()})


@router.post("/api/navdbg/focus")
async def focus():
    dbg.touch()
    ok, msg = (dbg._bring() if dbg._bring else (False, "服务没注入窗口前置函数"))
    return JSONResponse({"ok": bool(ok), "msg": msg})
