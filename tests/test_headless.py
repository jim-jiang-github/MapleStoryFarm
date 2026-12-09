# -*- coding: utf-8 -*-
"""无头全链路自测：合成画面 + 假 YOLO + 录音按键，把服务端功能整个跑一遍。

不依赖：游戏窗口、YOLO 模型（ultralytics 不会被 import）、CH9329 硬件、
真实按键注入（绝不往系统发键）。可以在任何时候跑，包括游戏开着的时候。

用法（以后每次改完 webui/ 都跑一遍，提交前必须全绿）：
    python tests/test_headless.py

原理：
  - MAPLE_DATA_DIR=临时目录  → 配置指到临时目录下 profiles/default，
    跑多少遍都不碰仓库里真实的那几份配置；
  - MAPLE_HEADLESS=1         → 跳过启动时的模型预热线程；
  - 停掉真实抓屏线程，改由测试往 grabber 里塞合成画面（暗底 + 三条状态槽
    + 白字名字牌 + 标记色怪方块）；
  - srv.detector._YOLO 塞一个假 YOLO：按标记色扫描画面返回检测框，格式与真模型一致，
    走的还是真实的检测→去重→跟踪→锁定→显示全链路；
  - game_bot.sender 换成录音器，只记录 (时刻, 键名, 按下/抬起)。

分段：
  [S0] 替身注入与线程接管
  [S1] 静态页与只读 API
  [S2] 血条测量（合成画面 → /api/bars → EXP 记录）
  [S3] 人物模板上传 → 定位 → body_c
  [S4] 检测全链路（假 YOLO → 计数/过滤/门限/稳定帧/屏蔽区）
  [S5] 挂机端到端（真实线程 + 录音按键：技能/群攻偏好/跳放/走路/拾取/喝药链/喝蓝）
  [S6] 配置校验与持久化
  [S7] 真实 HTTP 冒烟（uvicorn 线程 + MJPEG 流）
  [S8] 既有单测套件（test_bot / test_charbox / test_sender / test_detprog / test_hidinput）
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(tempfile.mkdtemp(prefix="maple-headless-"))
# ↓ 必须在 import server 之前设好：paths / 预热线程都在 import 时就定了
os.environ["MAPLE_DATA_DIR"] = str(DATA)
os.environ["MAPLE_HEADLESS"] = "1"

sys.path.insert(0, str(ROOT / "webui"))
import cv2  # noqa: E402
import server as srv  # noqa: E402
import bot as botmod  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

ok = 0
fail = 0


def check(title, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ok   {title}")
    else:
        fail += 1
        print(f"  FAIL {title}" + (f"  <- {detail}" if detail else ""))


def wait_until(cond, timeout=8.0, interval=0.05):
    """轮询等条件成立；到点没成立返回 False（check 交给调用方报细节）。"""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            if cond():
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(interval)
    return cond()


def _try(fn):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return False


# ---------------- S0 前台闸门的口径 ----------------
# 回归：远程桌面最小化/断开时 GetForegroundWindow() 返回 0，以前被当成
# 「不在前台」→ 挂机整段停摆。现在只有「别的窗口真的在前台」才拦。
print("[S0] 前台闸门口径（远程断开不停摆）")

_real_fg = srv.botrun._game_foreground
_gw = srv.window.win32gui.GetForegroundWindow
_ic = srv.window.win32gui.IsIconic
_iv = srv.window.win32gui.IsWindowVisible
srv.window.find_window = lambda: 4321
srv.window.win32gui.IsWindowVisible = lambda h: True
srv.window.win32gui.IsIconic = lambda h: False
srv.window.win32gui.GetForegroundWindow = lambda: 4321
check("前台就是游戏 → 放行", _real_fg() is True)
srv.window.win32gui.GetForegroundWindow = lambda: 0
check("没人持焦（远程最小化/断开）→ 放行", _real_fg() is True)
srv.window.win32gui.GetForegroundWindow = lambda: 9999
check("别的窗口在前台 → 拦住（防误注入）", _real_fg() is False)
srv.window.win32gui.GetForegroundWindow = lambda: 4321
srv.window.win32gui.IsIconic = lambda h: True
check("游戏最小化 → 拦住（一帧都抓不到）", _real_fg() is False)
srv.window.find_window = lambda: None
srv.window.win32gui.GetForegroundWindow, srv.window.win32gui.IsIconic = _gw, _ic
srv.window.win32gui.IsWindowVisible = _iv

# ---------------- S0b 局域网地址：虚拟网卡不能当成「手机能用」的入口 ----------------
# 回归：Hyper-V 的 vEthernet（WSL / Default Switch，典型 172.x）、VMware、
# VirtualBox、VPN 的 tun/tap 也都是「本机 IPv4」，gethostbyname_ex 一视同仁
# 吐出来，启动横幅照着打两行，用户还得猜哪个才对——而照着虚拟网卡敲的
# 那个永远连不上。
print("[S0b] 局域网地址滤掉虚拟网卡")
_ni = srv.bootstrap.netinfo
check("虚拟网卡上的地址被判为不可用", not _ni._usable("172.25.16.1", {"172.25.16.1"}))
check("没在虚拟集合里的地址放行", _ni._usable("192.168.31.176", {"172.25.16.1"}))
check("回环地址判掉", not _ni._usable("127.0.0.1", set()))
check("169.254 自立地址判掉（没拿到 DHCP，谁都连不上）",
      not _ni._usable("169.254.10.2", set()))
check("空地址判掉", not _ni._usable("", set()))
check("接口名 vEthernet (Default Switch) 认得出是虚拟的",
      any(h in "vethernet (default switch)" for h in _ni._VIRTUAL_HINTS))
check("接口名 Wi-Fi 不会被误判成虚拟",
      not any(h in "wi-fi" for h in _ni._VIRTUAL_HINTS))
check("lan_ipv4 里不会混进回环 / 自立地址",
      all(not ip.startswith(("127.", "169.254.")) for ip in _ni.lan_ipv4()),
      _ni.lan_ipv4())

# ---------------- S0 替身注入 ----------------
print("[S0] 替身注入（合成画面 / 假 YOLO / 录音按键）")

srv.window.find_window = lambda: None          # 全程「没有游戏窗口」，绝不碰真实桌面
srv.screen.grabber.running = False             # 停掉真实抓屏，画面改由测试喂
srv.screen.grabber.join(timeout=2)
check("真实抓屏线程已停", not srv.screen.grabber.is_alive())
srv.botrun._game_foreground = lambda: True     # 挂机测试全程视为「游戏在前台」

EVENTS = []
EVENTS_LOCK = threading.Lock()


def recorder(name, down):
    with EVENTS_LOCK:
        EVENTS.append((time.monotonic(), str(name), bool(down)))


srv.botrun.game_bot.sender = recorder
check("按键出口换成录音器（不会真按键盘）",
      srv.botrun.game_bot.input_info()["mode"] == "test")

# 假 YOLO：按标记色扫描画面。名字带 mob_ 前缀（真实模型也是这么命名的，
# 检测循环里 name.split("_",1)[-1] 剥前缀）。
MOB_BGR = {
    "mob_Blue_Snail": (255, 0, 255),       # 品红
    "mob_Blue_Mushroom": (0, 255, 255),    # 黄
    "mob_Orange_Mushroom": (0, 128, 255),  # 橙
}


class _BoxList:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return list(self.data)


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _BoxList(xyxy), _BoxList(conf), _BoxList(cls)


class _Result:
    def __init__(self, names, boxes):
        self.names, self.boxes = names, boxes


class FakeYOLO:
    """接口与 ultralytics.YOLO 对齐：_ensure_model 会拿它实例化模型。"""

    def __init__(self, path, task=None):
        self.names = dict(enumerate(MOB_BGR))

    def predict(self, img, **kw):
        xyxy, conf, cls = [], [], []
        for i, color in enumerate(MOB_BGR.values()):
            m = np.all(img == np.array(color, np.uint8), axis=2)
            if not m.any():
                continue
            # 同色的怪可能有好几只：按连通域拆开，一只一个框（整图 min/max
            # 会把两只怪并成一个大框）
            ncc, _, stats, _ = cv2.connectedComponentsWithStats(
                m.astype(np.uint8), connectivity=8)
            for ci in range(1, ncc):
                x, y, w, h, area = stats[ci]
                if area < 40:                 # 抗锯齿碎屑不算怪
                    continue
                xyxy.append([float(x), float(y), float(x + w), float(y + h)])
                conf.append(0.92)
                cls.append(i)
        return [_Result(self.names, _Boxes(xyxy, conf, cls))]


srv.detector._YOLO[0] = FakeYOLO
check("假 YOLO 已注入（真实模型不会被加载）", True)

W, H = 1366, 768
FALLBACK_HUE = {"hp": 1, "mp": 103, "exp": 33}


def _hue_bgr(hue):
    px = np.uint8([[[max(0, min(179, int(hue))), 255, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0])


CHAR_TEXT = "HERO"
CHAR_XY = (600, 400)          # 名字牌文字基线左下角（画面绝对坐标）
CHAR_TW, CHAR_TH = cv2.getTextSize(CHAR_TEXT, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
CHAR_TPL_PX = (CHAR_XY[0] - 2, CHAR_XY[1] - CHAR_TH - 2,
               CHAR_XY[0] + CHAR_TW + 2, CHAR_XY[1] + 2)   # 上传模板用的框


def make_scene(hp=0.6, mp=0.8, exp=0.3, mobs=(), with_char=True, char_dx=0):
    """合成一帧。mobs: [(类名, (x, y, w, h))] 画面绝对坐标。char_dx：名字牌水平位移。"""
    img = np.full((H, W, 3), 40, np.uint8)
    bars = srv.statusbars.bar_snapshot()
    for kind, frac in (("hp", hp), ("mp", mp), ("exp", exp)):
        r = bars.get(kind)
        if not r:
            continue
        x1, y1 = int(r["x1"] * W), int(r["y1"] * H)
        x2, y2 = int(r["x2"] * W), int(r["y2"] * H)
        if x2 - x1 < 8 or y2 - y1 < 4:
            continue
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (85, 85, 85), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), -1)
        fw = max(1, int((x2 - x1) * min(1.0, max(0.0, frac))))
        cv2.rectangle(img, (x1, y1), (x1 + fw, y2),
                      _hue_bgr(r.get("hue") or FALLBACK_HUE[kind]), -1)
    if with_char:
        cv2.putText(img, CHAR_TEXT, (CHAR_XY[0] + char_dx, CHAR_XY[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for name, (x, y, w, h) in mobs:
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)),
                      MOB_BGR[name], -1)
    return img


def set_frame(img):
    with srv.screen.grabber.lock:
        srv.screen.grabber.frame = img
        srv.screen.grabber.window_found = True
        srv.screen.grabber.window_minimized = False
        srv.screen.grabber.client_size = (img.shape[1], img.shape[0])
        srv.screen.grabber.last_frame_ts = time.time()
        srv.screen.grabber.error = ""


def det_vis():
    with srv.detector.det_lock:
        return list(srv.detector.det_state["vis"])


def det_counts():
    with srv.detector.det_lock:
        return dict(srv.detector.det_state["counts"])


client = TestClient(srv.app)


def get(path, **kw):
    r = client.get(path, **kw)
    return r.status_code, (r.json() if "json" in r.headers.get("content-type", "")
                           else r.content)


def post(path, payload=None):
    r = client.post(path, json=payload or {})
    return r.status_code, (r.json() if "json" in r.headers.get("content-type", "")
                           else r.content)


def press_keys(evs):
    """事件流里「按下」的键，按时间排序（拾取/方向抬起这些杂项也保留）。"""
    return [n for _, n, d in evs if d]


def wait_press(key, timeout=6.0):
    return wait_until(lambda: any(n == key and d for _, n, d in new_events()),
                      timeout=timeout)


NEW_MARK = [0]


def new_events():
    with EVENTS_LOCK:
        return list(EVENTS[NEW_MARK[0]:])


def mark_events():
    with EVENTS_LOCK:
        NEW_MARK[0] = len(EVENTS)


# ---------------- S1 静态页与只读 API ----------------
print("[S1] 静态页与只读 API")
code, html = get("/")
check("GET / 200", code == 200)
check("首页包含技能面板（skillList）", b"skillList" in html, html[:80] if isinstance(html, bytes) else "")
check("首页不再有旧的攻击距离滑块（rngRange）", b"rngRange" not in html)
code, mhtml = get("/m")
check("GET /m 200", code == 200 and len(mhtml) > 500)
code, ver = get("/api/ver")
check("GET /api/ver 200", code == 200 and isinstance(ver, dict))
check("首页有寻路单步调试入口", b"/navdbg" in html)

# 自动寻路单步调试器：页面 / 只读 API / 默认绝不发真键
code, dh = get("/navdbg")
check("GET /navdbg 200 且含单步控制",
      code == 200 and b"btnStep" in dh and b"btnReplan" in dh)
code, ds = get("/api/navdbg/state")
check("GET /api/navdbg/state 200 且字段齐全",
      code == 200 and isinstance(ds, dict)
      and all(k in ds for k in ("mode", "steps", "step_i", "cfg", "info", "goal")))
check("调试器默认只读出口（自测绝不发真键）",
      isinstance(ds, dict) and ds.get("cfg", {}).get("input") == "none",
      ds.get("cfg") if isinstance(ds, dict) else ds)
code, di = get("/api/navdbg/frame")
check("GET /api/navdbg/frame 返回带标注的 JPEG",
      code == 200 and isinstance(di, (bytes, bytearray)) and di[:2] == b"\xff\xd8")
code, dstop = post("/api/navdbg/stop")
check("POST /api/navdbg/stop 能松键停机",
      code == 200 and isinstance(dstop, dict) and dstop.get("ok")
      and dstop["state"]["mode"] == "idle")
code, dcfg = post("/api/navdbg/config",
                  {"anchor_dy": 96, "jump_up": 78, "input": "none", "port": ""})
check("POST /api/navdbg/config 参数可下发",
      code == 200 and isinstance(dcfg, dict) and dcfg.get("ok"))
check("改按键出口下拉会立即下发（不必再点应用参数）",
      b"onchange = () => applyCfg()" in dh and b"lastCfg" in dh)
check("下一步执行前自动同步未应用的出口配置 / 只读给出显性提示",
      b"value !== lastCfg.input" in dh
      and "只读预览".encode("utf-8") in dh
      and "只读（不发真键）".encode("utf-8") in dh)

# 帧间稳定器：单帧尖峰必须被挡住，真传送要连续多帧才切换，正常小移动不糊
from nav.stabilizer import ViewStabilizer   # noqa: E402
_vs = ViewStabilizer()


def _st_frame(pw, conf=0.95, cons=True):
    return {"player_world": [float(pw[0]), float(pw[1])],
            "cam": {"M": [[1, 0, pw[0] - 500], [0, 1, pw[1] - 300]], "ok": True},
            "mini": {"conf": conf}, "consistent": cons}


_p0, _m0 = _vs.update(_st_frame((100.0, 200.0)))
check("稳定器首帧建立基准",
      _p0 is not None and abs(_p0[0] - 100) < 1 and _m0 is not None, _p0)
_p1, _ = _vs.update(_st_frame((900.0, -400.0)))
check("单帧识别尖峰被挡下，稳定坐标不跳（画面不抖）",
      _vs.last_rejected and abs(_p1[0] - 100) < 1, (_p1, _vs.rejected))
_p2, _ = _vs.update(_st_frame((103.0, 198.0)))
check("正常小移动仍跟随（防抖不是把画面糊住）",
      (not _vs.last_rejected) and _p2[0] > 100, _p2)
_tp = False
for _ in range(8):
    _pt, _ = _vs.update(_st_frame((900.0, -400.0)))
    if _vs.teleport:
        _tp = True
check("连续多帧指向同一新位置才判定传送并切换基准",
      _tp and abs(_pt[0] - 900) < 1, (_tp, _pt))
_vs2 = ViewStabilizer()
_po, _ = _vs2.update(_st_frame((100.0, 200.0)), enabled=False)
check("防抖关闭时直接透传原始帧（可 A/B 对比）",
      abs(_po[0] - 100) < 1, _po)
_vs3 = ViewStabilizer(ema=0.25, cam_dead_zone=2.0)
_vs3.limits_on = False
_vs3.update(_st_frame((100.0, 200.0)))
_, _mj = _vs3.update(_st_frame((101.0, 200.0)))
check("关掉跳变上限仍保留小位移死区",
      abs(_mj[0, 2] + 400.0) < 0.01, _mj)
_, _mm = _vs3.update(_st_frame((108.0, 200.0)))
check("行走大位移快速跟随，不因平滑拖慢",
      abs(_mm[0, 2] + 392.0) < 0.01, _mm)
_ndsrc2 = (ROOT / "webui" / "navui" / "debugger.py").read_bytes()
check("地形/路径改走平滑相机投影（StableLocator 代理）",
      b"StableLocator" in _ndsrc2 and b"set_M(M)" in _ndsrc2)
check("轨迹异常点断开，不再画放射状长线",
      b"TRAIL_BREAK" in _ndsrc2 and "跨度过大就断开".encode("utf-8") in _ndsrc2)
check("页面提供画面防抖开关与状态显示",
      b'id="stabon"' in dh and b'id="stab"' in dh)
check("画面不再叠黑色调试状态条",
      b"cv2.rectangle(out, (0, 0), (w, 26)" not in _ndsrc2)
check("state 暴露防抖状态（默认开）",
      isinstance(ds, dict) and isinstance(ds.get("stab"), dict)
      and ds["stab"].get("on") is True,
      ds.get("stab") if isinstance(ds, dict) else None)

# 下一步：自动把游戏窗口抬到前台再执行；路线按步骤分色（当前步黄/后续红）
check("调试页写明下一步会先激活游戏窗口",
      "先激活窗口".encode("utf-8") in dh)
check("图例区分下一步黄线与后续红线",
      b"#ffea00" in dh and b"#ff3c00" in dh
      and "后续线路".encode("utf-8") in dh)
_ndsrc = (ROOT / "webui" / "navui" / "debugger.py").read_bytes()
check("标注按步骤分色（当前步黄 / 后续红 / 已完成绿）",
      b"COLOR_NEXT" in _ndsrc and b"COLOR_REST" in _ndsrc
      and b"show_path=False" in _ndsrc)

# 独立实例验证 step()：不在前台时先调注入的前置函数，成功后才进 running。
# 全程只读出口 + 假前台判定，绝不往系统发真键，也不碰全局 dbg。
from navui import debugger as _nd                                      # noqa: E402
_d = _nd.NavDebugger()
_calls = []


def _fake_bring():
    _calls.append("bring")
    return True, "fake front"


_d._bring = _fake_bring
_orig_fg = _nd.wincap.is_foreground
_seq = iter([False, True, True, True, True])
_nd.wincap.is_foreground = lambda h: next(_seq, True)
try:
    _d.nav = _nd.dbg.nav
    _d.graph = _nd.dbg.graph
    _d.ov = _nd.dbg.ov
    _d.goal = _nd.dbg.goal
    _d.hwnd = 1
    _d.info = {"feet": [100.0, 200.0]}
    _d.steps = [{"action": "walk", "from": [100.0, 200.0],
                 "to": [160.0, 200.0], "dx": 60.0, "dy": 0.0, "dir": 1}]
    _d.step_i = 0
    _d.cfg["input"] = "none"
    _ok, _msg = _d.step()
    check("下一步会先自动前置窗口（注入的前置函数被调用）",
          "bring" in _calls, _calls)
    check("前置成功后直接执行这一步（不再要求手动点「窗口前置」）",
          _ok and _d.mode == "running", (_ok, _msg, _d.mode))
    check("单步仍走只读出口（绝不发真键）",
          _d.sender_desc == "只读（不发真键）", _d.sender_desc)
    _d._halt("自测结束")
finally:
    _nd.wincap.is_foreground = _orig_fg

code, motion = get("/api/motion")
check("GET /api/motion 200", code == 200 and isinstance(motion, dict))
code, stats = get("/api/stats")
check("GET /api/stats 200 且含 bot_on/window_found",
      code == 200 and "bot_on" in stats and "window_found" in stats)
check("人物识别状态行存在（识别出错/多久没认到都直接写在面板上）",
      b'id="charStat"' in html and b'paintCharStat' in html)
check("技能范围是滑块（宽/上/下），数字输入框只允许技能 CD 那一个",
      b'skgrid' in html and b'class="skr"' in html and b'data-a="w"' in html
      and html.count(b'type="number"') == html.count(b'class="skcdv"'))
check("方向改成两种：以人物为中心 / 正前方",
      "以人物为中心".encode() in html and "正前方".encode() in html)
check("卡片里不再画示意图（范围只画在实时画面上，不重复占一块画布）",
      b"skmini" not in html)
check("「以地面范围放大」按钮仍是删掉的状态（两套范围互不派生）",
      b"skgrow" not in html)
check("stats.char 带 body_c（技能范围编辑的锚点）",
      "body_c" in stats.get("char", {}))
code, snap = get("/api/snapshot")
check("GET /api/snapshot 返回 JPEG", code == 200 and bytes(snap[:2]) == b"\xff\xd8")
code, focus = get("/api/window/focus")
check("无窗口时 /api/window/focus 报 ok=False",
      code == 200 and focus.get("ok") is False, focus)

# ---------------- S2 血条测量 ----------------
print("[S2] 合成画面 → 血条测量")
set_frame(make_scene(hp=0.60, mp=0.80, exp=0.30))
check("HP 读数 ≈ 60%", wait_until(
    lambda: (get("/api/bars")[1]["values"]["hp"] or 0) and
            abs(get("/api/bars")[1]["values"]["hp"] - 60) < 4),
    detail=str(get("/api/bars")[1]["values"]))
check("MP 读数 ≈ 80%", wait_until(
    lambda: abs((get("/api/bars")[1]["values"]["mp"] or 0) - 80) < 4),
    detail=str(get("/api/bars")[1]["values"]))
check("EXP 读数 ≈ 30%", wait_until(
    lambda: abs((get("/api/bars")[1]["values"]["exp"] or 0) - 30) < 4),
    detail=str(get("/api/bars")[1]["values"]))

set_frame(make_scene(hp=0.25))      # 掉血要立刻反映
check("掉血到 25% 读数跟上（EMA 快降）", wait_until(
    lambda: abs((get("/api/bars")[1]["values"]["hp"] or 0) - 25) < 4, timeout=4),
    detail=str(get("/api/bars")[1]["values"]))

code, expd = get("/api/exp", params={"ms": 60000})
check("EXP 走势记到 30（5 秒一个采样点，等它来）", wait_until(
    lambda: any(abs(p[1] - 30) < 4 for p in
                get("/api/exp", params={"ms": 60000})[1]["points"]),
    timeout=15),
    detail=str(get("/api/exp", params={"ms": 60000})[1]["points"][-3:]))

code, r = post("/api/bars/set", {"kind": "hp", "x1": 0.34, "y1": 0.972,
                                 "x2": 0.46, "y2": 0.994})
check("手框血条 → ok 且采到色相", code == 200 and r.get("ok") is True
      and isinstance(r.get("hue"), (int, float)), r)
code, r = post("/api/bars/reset")
check("POST /api/bars/reset 200", code == 200)
set_frame(make_scene(hp=0.60))
check("重置后仍能读到血量", wait_until(
    lambda: abs((get("/api/bars")[1]["values"]["hp"] or 0) - 60) < 5))

# ---------------- S3 人物定位 ----------------
print("[S3] 人物模板上传 → 定位")
set_frame(make_scene(hp=0.60, mp=0.80, exp=0.30, mobs=()))
tx1, ty1, tx2, ty2 = CHAR_TPL_PX
code, r = post("/api/char/template", {
    "x1": tx1 / W, "y1": ty1 / H, "x2": tx2 / W, "y2": ty2 / H})
check("上传名字牌模板 ok", code == 200 and r.get("ok") is True, r)
check("人物定位到名字牌（score ≥ 0.8 且框落在文字上）", wait_until(
    lambda: (lambda c: c.get("has_tpl") and c.get("box") and c["score"] >= 0.8
             and abs(c["box"][0] - CHAR_XY[0]) < 12
             and abs(c["box"][3] - CHAR_XY[1]) < 12)
            (get("/api/char")[1])))
code, png = get("/api/char/template.png")
check("GET /api/char/template.png 返回 PNG",
      code == 200 and bytes(png[:4]) == b"\x89PNG")

CHAR_BOX = get("/api/char")[1]["box"]
body = botmod.char_body_box(CHAR_BOX)
BCX, BCY = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
code, stats = get("/api/stats")
check("stats.char.body_c = 身体中心", code == 200 and
      stats["char"]["body_c"] and
      abs(stats["char"]["body_c"][0] - BCX) < 1.5 and
      abs(stats["char"]["body_c"][1] - BCY) < 1.5,
      stats["char"].get("body_c"))
check("stats.char 带 error / box（面板那句状态话就是靠它）",
      stats["char"].get("error") == "" and stats["char"].get("box") is not None,
      (stats["char"].get("error"), stats["char"].get("box")))

# 识别区不只是搜索窗，还是挂机走位的边界（bot.walk_x_limits）。人一旦被挤到
# 识别区边上、名字牌只剩半个在框内，框内匹配永远不到分——丢人时横向外扩才捞得回来。
print("[S3b] 识别区边上丢了人 → 横向外扩重找")
_roi0 = list(srv.charfinder.char_state["roi"])
with srv.charfinder.char_lock:
    srv.charfinder.char_state["roi"] = [0.50, 0.08, 0.95, 0.90]      # 名字牌中心 0.454 明确在框外
    srv.charfinder.char_state["box"], srv.charfinder.char_state["ts"] = None, 0.0
    srv.charfinder.char_state["misses"] = srv.charfinder.CHAR_REACQ_MISS + 2
_scene = make_scene(hp=0.99, mp=0.80, exp=0.30)
_box, _sc = srv.charfinder.find_char(_scene)
check("名字牌落在识别区左边外面 → 外扩后仍能认出",
      _box is not None and _sc >= 0.8, (_box, _sc))
_pad0 = srv.charfinder.CHAR_LOST_PAD_X
srv.charfinder.CHAR_LOST_PAD_X = 0.0
# 上一次 find_char 成功后会把缓存框写回 char_state，直接再调就走局部跟踪命中了
# （后台 char_loop 也可能覆写）。重置成「丢了人」的同一初始态，才能真正证明
# 起作用的就是横向外扩这一条，而不是缓存/时序碰巧。
with srv.charfinder.char_lock:
    srv.charfinder.char_state["box"], srv.charfinder.char_state["ts"] = None, 0.0
    srv.charfinder.char_state["misses"] = srv.charfinder.CHAR_REACQ_MISS + 2
_box0, _sc0 = srv.charfinder.find_char(_scene)
srv.charfinder.CHAR_LOST_PAD_X = _pad0
check("不外扩就真找不到（证明起作用的就是这一条）", _box0 is None, (_box0, _sc0))
check("左右惩罚只在候选跑出识别区时才扣（框内贴边不再冤枉）",
      srv.charfinder._hud_penalty([10, 300, 60, 320], W, H, (0.0, 1.0)) == 0.0
      and srv.charfinder._hud_penalty([10, 300, 60, 320], W, H, (0.20, 1.0)) > 0.0
      and srv.charfinder._hud_penalty([10, 300, 60, 320], W, H, None) == 0.0)
check("bot 状态里带识别区（走位边界就是按它算的）",
      srv.botrun._bot_state().get("roi") == [0.50, 0.08, 0.95, 0.90],
      srv.botrun._bot_state().get("roi"))
with srv.charfinder.char_lock:
    srv.charfinder.char_state["roi"] = _roi0
    srv.charfinder.char_state["misses"] = 0

# 上一帧的框跑到识别区外面时，旧代码会切出空矩阵把 morphologyEx 打炸；异常被
# char_loop 吞掉后 misses 不涨、box 不清，下一轮拿同一个坏框再炸一次 —— 永久卡死。
# 现场：识别区右边界 1097，框中心 1204（人走到识别区外了），两分钟不刷新。
print("[S3c] 上一帧的框跑到识别区外 → 不许抛异常，而且要跟得住")
_true_box, _ = srv.charfinder.find_char(make_scene(hp=0.99, mp=0.80, exp=0.30))
check("先正常认出人（拿真框做基准）", _true_box is not None, _true_box)
with srv.charfinder.char_lock:
    _roi_bak = list(srv.charfinder.char_state["roi"])
    srv.charfinder.char_state["roi"] = [0.02, 0.08, 0.30, 0.90]      # 右边界 410，真框在 620 附近
    srv.charfinder.char_state["box"] = list(_true_box)
    srv.charfinder.char_state["misses"] = 0
try:
    _b2, _s2 = srv.charfinder.find_char(make_scene(hp=0.99, mp=0.80, exp=0.30))
    _raised = None
except Exception as _e:                                   # noqa: BLE001
    _b2, _s2, _raised = None, 0.0, _e
check("框在识别区外时 find_char 不抛异常", _raised is None, _raised)
check("仍然跟得住（搜索块并上了上一帧的框）", _b2 is not None and _s2 >= 0.8, (_b2, _s2))
check("搜索块把识别区外的那只框并进来了",
      srv.charfinder._search_band((H, W), _true_box)[2] > _true_box[2],
      (srv.charfinder._search_band((H, W), _true_box), _true_box))
check("空切片只返回 None，不会打炸 morphologyEx",
      srv.charfinder._local_search(np.full((100, 100), 30, np.uint8), srv.charfinder.char_state["tpl_w"],
                        [500, 500, 554, 515], 60) is None)
check("跟踪允许掉 0.06 分（名字牌被压住一角），但位置必须在 8px 内",
      srv.charfinder._track_ok(([100, 100, 154, 115], 0.76), [100, 100, 154, 115], 0.80)
      and not srv.charfinder._track_ok(([130, 100, 184, 115], 0.76), [100, 100, 154, 115], 0.80)
      and not srv.charfinder._track_ok(([100, 100, 154, 115], 0.70), [100, 100, 154, 115], 0.80))
with srv.charfinder.char_lock:
    srv.charfinder.char_state["roi"] = _roi_bak
    srv.charfinder.char_state["box"] = None
    srv.charfinder.char_state["misses"] = 0


def mob(name, dx, dy, w=40, h=30):
    return (name, (int(BCX + dx - w / 2), int(BCY + dy - h / 2), w, h))


# ---------------- S4 检测全链路 ----------------
print("[S4] 假 YOLO 检测全链路")
post("/api/masks/clear")                       # 临时目录复制来的真实屏蔽区先清掉
get("/api/detect/mask", params={"on": 0})      # 屏蔽区测试放最后单独做
get("/api/detect/stability", params={"v": 2})  # 2 帧稳定就显示，测试节奏快
get("/api/detect/fps", params={"v": 30})

set_frame(make_scene(mobs=[mob("mob_Blue_Snail", 80, 0),
                           mob("mob_Blue_Snail", -120, 0),
                           mob("mob_Blue_Mushroom", 10, -80)]))
code, r = get("/api/detect/toggle")
check("打开识别", code == 200 and r["enabled"] is True, r)
check("3 只怪全部识别（2 蜗牛 + 1 蘑菇）", wait_until(
    lambda: det_counts().get("Blue_Snail") == 2 and
            det_counts().get("Blue_Mushroom") == 1, timeout=12),
    detail=str(det_counts()))
vis = det_vis()
check("检测框和合成位置对得上（第一只蜗牛 x≈BCX+80）",
      any(abs((b["box"][0] + b["box"][2]) / 2 - (BCX + 80)) < 6 for b in vis),
      vis)

get("/api/detect/filter", params={"name": "Mushroom"})
check("类别过滤：只剩蘑菇", wait_until(
    lambda: det_counts() == {"Blue_Mushroom": 1}, timeout=6), str(det_counts()))
get("/api/detect/filter", params={"name": ""})
check("清空过滤：3 只全回来", wait_until(
    lambda: sum(det_counts().values()) == 3, timeout=6), str(det_counts()))

get("/api/detect/conf", params={"v": 0.95})    # 假模型 conf=0.92，门限抬高就没了
check("显示门限 0.95 → 全部滤掉", wait_until(
    lambda: not det_vis(), timeout=6), str(det_counts()))
get("/api/detect/conf", params={"v": 0.5})
check("门限降回 0.5 → 全部回来", wait_until(
    lambda: sum(det_counts().values()) == 3, timeout=6), str(det_counts()))

# 屏蔽区：把第一只蜗牛盖住 → 推理前涂掉，画面上不该再有它
get("/api/detect/mask", params={"on": 1})
cx = (BCX + 80) / W                       # 以怪框中心为遮罩中心，盖全
cy = BCY / H
code, r = post("/api/masks/add", {"x1": cx - 0.03, "y1": cy - 0.06,
                                  "x2": cx + 0.03, "y2": cy + 0.06})
check("添加屏蔽区 ok", code == 200 and r.get("id"), r)
check("屏蔽区里的怪被排除（2 只）", wait_until(
    lambda: sum(det_counts().values()) == 2, timeout=8), str(det_counts()))
mid = r["id"]
code, r = post("/api/masks/delete", {"id": mid})
check("删除屏蔽区 → 3 只回来", code == 200 and wait_until(
    lambda: sum(det_counts().values()) == 3, timeout=8), str(det_counts()))

# ---------------- S5 挂机端到端 ----------------
print("[S5] 挂机端到端（录音按键）")
SKILLS = [
    {"key": "KeyS", "type": "single", "ground": [150, 150, 60, 60],
     "jump": True, "jrect": [150, 150, 220, 140]},
    {"key": "KeyD", "type": "aoe", "ground": [100, 100, 60, 60],
     "jump": False, "jrect": [100, 100, 120, 60]},
]
code, r = post("/api/bot/set", {
    "skills": SKILLS, "pot_key": "Digit1",
    "pot_chain": ["Digit2", "Digit3", "Digit4", "Digit5"],
    "mp_key": "Digit9", "mp_chain": [], "pot_sec": 0.5, "hp_pct": 40, "mp_pct": 30,
    "pick": False, "patrol": False, "move": True})
check("挂机参数下发 ok（技能表原样保存）",
      code == 200 and [s["key"] for s in r["cfg"]["skills"]] == ["KeyS", "KeyD"], r)

set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", 80, 0)]))
check("等检测稳定（1 只蜗牛）", wait_until(
    lambda: sum(det_counts().values()) == 1, timeout=8), str(det_counts()))
mark_events()
code, r = post("/api/bot/set", {"on": True})
check("挂机开启", code == 200 and r["cfg"]["on"] is True)
check("单只怪 → 单体技能 KeyS 出手", wait_press("KeyS"),
      detail=str(new_events()[-12:]))
check("出手前先轻点方向对正（老流程保留）",
      "right" in press_keys(new_events()[:6]), str(new_events()[:8]))

set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", 80, 0),
                           mob("mob_Blue_Snail", -90, 0)]))
mark_events()
check("两只怪 → 优先群攻 KeyD", wait_until(
    lambda: "KeyD" in press_keys(new_events()), timeout=8),
    detail=str(new_events()[-12:]))

set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", 80, 0)]))
mark_events()
check("回到单只 → 换回单体 KeyS", wait_until(
    lambda: "KeyS" in press_keys(new_events()), timeout=8),
    detail=str(new_events()[-12:]))

# 跳放：怪在跳放框里、地面框外（头顶 140px）
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", 50, -140)]))


def jump_pair():
    evs = new_events()
    for i, (t, n, d) in enumerate(evs):
        if d and n == srv.botrun.game_bot.cfg["jump_key"]:
            for t2, n2, d2 in evs[i + 1:]:
                if d2 and n2 == "KeyS":
                    return 0.05 <= t2 - t <= 0.5
    return False


mark_events()
check("跳放连招：跳 → ~100ms → 技能键", wait_until(jump_pair, timeout=10),
      detail=str(new_events()[-16:]))

# 走路：怪在所有技能框之外（右侧 400px），但还在候选带的高度范围内
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", 400, 0)]))
mark_events()
check("范围外的怪 → 按住 right 走过去", wait_until(
    lambda: "right" in press_keys(new_events()), timeout=8),
    detail=str(new_events()[-12:]))

# 方向只有两种：全方位 / 身前；旧的固定单边值自动并成身前
post("/api/bot/set", {"skills": [
    {"key": "KeyS", "type": "single", "dir": "left",
     "ground": [150, 150, 60, 60], "jump": False, "jrect": [150, 150, 220, 140]}]})
check("旧值 left → 迁移成 front（没有固定单边的技能），左偏移收成 0",
      srv.botrun.game_bot.cfg["skills"][0]["dir"] == "front"
      and srv.botrun.game_bot.cfg["skills"][0]["ground"][0] == 0,
      srv.botrun.game_bot.cfg["skills"][0])

# 方向：身前单向 → 左右两半边都是感知范围，出手前先转身朝怪
post("/api/bot/set", {"skills": [
    {"key": "KeyS", "type": "single", "dir": "front",
     "ground": [150, 150, 60, 60], "jump": False, "jrect": [150, 150, 220, 140]}]})
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30,
                     mobs=[mob("mob_Blue_Snail", -80, 0)]))
mark_events()
check("身前技能：左边的怪照打（先点左对正再出 KeyS）", wait_until(
    lambda: "left" in press_keys(new_events())
            and "KeyS" in press_keys(new_events()), timeout=8),
    detail=str(new_events()[-14:]))
post("/api/bot/set", {"skills": SKILLS})

# 朝向跟人物实际位移走：无怪+巡逻关（bot 不发任何键），合成画面里把人物
# 挪动，身前技能的朝向也得跟着翻——用户手动转向时框不能僵在旧的一边
post("/api/bot/set", {"patrol": False})
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, mobs=[]))
time.sleep(0.6)
face0 = srv.botrun.game_bot.snapshot()[1]["face"]
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, mobs=[], char_dx=40))
check("人物右移 40px → 朝向翻成右（face=1）", wait_until(
    lambda: srv.botrun.game_bot.snapshot()[1]["face"] == 1, timeout=8),
    detail=f"face0={face0} now={srv.botrun.game_bot.snapshot()[1]['face']}")
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, mobs=[], char_dx=-50))
check("人物左移 → 朝向翻成左（face=-1）", wait_until(
    lambda: srv.botrun.game_bot.snapshot()[1]["face"] == -1, timeout=8),
    detail=str(srv.botrun.game_bot.snapshot()[1]))
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, mobs=[]))
post("/api/bot/set", {"patrol": True})

# 丢人兜底端到端：画面里没有人物（识别不到）→ 默认锚在画面正中心，
# 靠近中心的怪照打，不整段停摆（窗口都没了才认栽停手）
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, with_char=False,
                     mobs=[("mob_Blue_Snail", (700, 350, 40, 30))]))
mark_events()
check("丢人时靠近画面中心的怪照打（中心兜底锚点）", wait_until(
    lambda: "KeyS" in press_keys(new_events()), timeout=10),
    detail=str(new_events()[-12:]))

# 画框回归（用户实测「技能框都没了」的两条根因）：
#   ① 身前技能左右不对称（左30 右170）时，朝左必须整体镜像——不许砍成 30px 窄条
#   ② 挂机关着也得是看得见的颜色——灰线在岩石背景上等于隐形
print("  -- 画框回归：身前技能朝左镜像 / 挂机关着也可见")
_cfg0, _ = srv.botrun.game_bot.snapshot()
_flat = np.full((720, 1280, 3), 150, np.uint8)
_box = [600.0, 380.0, 640.0, 392.0]


def _sk_span(face, on):
    srv.botrun.game_bot.cfg["on"] = on
    srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "front",
                                   "ground": [0, 200, 60, 60], "jump": False,
                                   "jrect": [0, 200, 100, 60]}]
    srv.botrun.game_bot._status["face"] = face
    im = _flat.copy()
    srv.render.draw_skill_ranges(im, _box)
    xs = np.nonzero(np.any(im != 150, axis=2))[1]
    return None if len(xs) == 0 else (int(xs.min()), int(xs.max()))


# 后台找人线程按帧推进，偶尔会在两次采样之间把 game_bot._status["face"]
# 覆写回去，让两次都画成同一朝向（自测偶发红）。重采样几次拿稳定镜像，
# 断言语义不变（仍要求朝左框确实翻到左边），只是避开这个竞态窗口。
_sp_r, _sp_l = _sk_span(1, True), _sk_span(-1, True)
for _ in range(5):
    if _sp_l and _sp_r and _sp_l[0] < _sp_r[0] - 100:
        break
    _sp_r, _sp_l = _sk_span(1, True), _sk_span(-1, True)
check("朝右框宽 ≈200（人物中心往右 200）",
      _sp_r and 190 <= _sp_r[1] - _sp_r[0] <= 250, _sp_r)
check("朝左框同样宽 ≈200（整体镜像，不是 30px 窄条）",
      _sp_l and 190 <= _sp_l[1] - _sp_l[0] <= 250, _sp_l)
check("朝左的框确实翻到了左边（左边界比朝右更靠左）",
      _sp_l and _sp_r and _sp_l[0] < _sp_r[0] - 100, (_sp_l, _sp_r))
_sp_off = _sk_span(1, False)
check("挂机关着画框依旧可见（不再是灰线隐形）", _sp_off is not None, _sp_off)
srv.botrun.game_bot.cfg["on"] = _cfg0["on"]
srv.botrun.game_bot.cfg["skills"] = _cfg0["skills"]
srv.botrun.game_bot._status["face"] = 0

# 换分辨率 / 换系统缩放：技能范围按 base_w 等比，画框和判定用同一个系数
print("  -- 画框回归：换画面尺寸后技能框等比（base_w）")


def _sk_span_at(w, h, base_w):
    srv.botrun.game_bot.cfg["on"] = True
    srv.botrun.game_bot.cfg["base_w"] = base_w
    srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "both",
                                   "ground": [100, 100, 60, 60], "jump": False,
                                   "jrect": [100, 100, 100, 60]}]
    im = np.full((h, w, 3), 150, np.uint8)
    bx = [w / 2 - 20, h / 2 - 6, w / 2 + 20, h / 2 + 6]
    srv.render.draw_skill_ranges(im, bx)
    xs = np.nonzero(np.any(im != 150, axis=2))[1]
    return None if len(xs) == 0 else int(xs.max() - xs.min())


_s1 = _sk_span_at(1280, 720, 1280)
_s2 = _sk_span_at(1920, 1080, 1280)
_s3 = _sk_span_at(1920, 1080, 0)
check("基准宽度下框宽 ≈200（±100）", _s1 and 190 <= _s1 <= 240, _s1)
check("画面放大 1.5 倍后框宽 ≈300（按 base_w 等比）",
      _s1 and _s2 and abs(_s2 - _s1 * 1.5) <= 25, (_s1, _s2))
check("base_w 未知（老配置）时 1:1，框还是 ≈200",
      _s3 and 190 <= _s3 <= 240, _s3)
# 保存那一刻的画面宽度就是基准：前端拖框用的也是当前画面像素，两边天然对齐
_cw = srv.screen.grabber.client_size[0]
_r = post("/api/bot/set", {"skills": [{"key": "KeyS", "type": "aoe", "dir": "both",
                                       "ground": [100, 100, 60, 60], "jump": False}]})
check("保存技能时把当时的画面宽度记成 base_w",
      _cw > 0 and _r[1]["cfg"]["base_w"] == _cw,
      (_cw, _r[1]["cfg"].get("base_w")))
srv.botrun.game_bot.cfg["base_w"] = _cfg0.get("base_w", 0)
srv.botrun.game_bot.cfg["on"] = _cfg0["on"]
srv.botrun.game_bot.cfg["skills"] = _cfg0["skills"]

# 面板上点选某个技能 → 画面上只画它的框（其余先不画，调范围时不被糊住）。
# 选中的是「配置里的第几张卡」，和面板 SK 编号同一个口径——中间夹一张没设
# 键位的卡也占一个编号，不能把后面的顶上来。
print("  -- 画框回归：只画选中的那个技能")


def _sk_focus_span(focus):
    srv.botrun.game_bot.cfg["on"] = True
    srv.botrun.game_bot.cfg["base_w"] = 1280
    srv.botrun.game_bot.cfg["skills"] = [
        {"key": "KeyA", "type": "aoe", "dir": "center", "ground": [100, 100, 60, 60],
         "jump": False, "jrect": [100, 100, 100, 60]},
        {"key": "", "type": "aoe", "dir": "center", "ground": [200, 200, 60, 60],
         "jump": False, "jrect": [200, 200, 100, 60]},     # 没录键位：只占编号，不画
        {"key": "KeyC", "type": "aoe", "dir": "center", "ground": [300, 300, 60, 60],
         "jump": False, "jrect": [300, 300, 100, 60]},
    ]
    with srv.uistate.ui_lock:
        srv.uistate.ui_state["skill_focus"] = focus
    im = np.full((720, 1280, 3), 150, np.uint8)
    srv.render.draw_skill_ranges(im, [600, 380, 640, 392])
    xs = np.nonzero(np.any(im != 150, axis=2))[1]
    return None if len(xs) == 0 else (int(xs.min()), int(xs.max()))


_fa_all, _fa_1, _fa_mid, _fa_3 = (_sk_focus_span(-1), _sk_focus_span(0),
                                 _sk_focus_span(1), _sk_focus_span(2))
check("没选中 → 两个有键位的框都画（一直画到 300px 那个）",
      _fa_all and _fa_all[1] - _fa_all[0] > 400, _fa_all)
check("选中第 1 张 → 只剩窄框（跨度 < 250）",
      _fa_1 and _fa_1[1] - _fa_1[0] < 250, _fa_1)
check("选中第 3 张 → 画的是那个宽框（中间那张没键位没串位）",
      _fa_3 and _fa_3[1] - _fa_3[0] > 500 and _fa_3[1] > _fa_1[1] + 100,
      (_fa_1, _fa_3))
check("选中的是没设键位的那张 → 什么都不画（不瞎画别人的）",
      _fa_mid is None, _fa_mid)
check("选中值越界（技能被删了）→ 退回全画",
      _sk_focus_span(9) == _fa_all, _sk_focus_span(9))
with srv.uistate.ui_lock:
    srv.uistate.ui_state["skill_focus"] = -1
srv.botrun.game_bot.cfg["base_w"] = _cfg0.get("base_w", 0)
srv.botrun.game_bot.cfg["on"] = _cfg0["on"]
srv.botrun.game_bot.cfg["skills"] = _cfg0["skills"]

# 丢人兜底已改：识别不到人物时 bot 不再拿「画面中心」假锚点继续打（改成
# 往识别区中间走回来），所以 ME 标记和技能框都不画——画了只会让人误以为
# 还在按那个位置打
print("  -- 画框回归：丢人时 ME 和技能框都不画（假锚点已废除）")
with srv.charfinder.char_lock:
    _cb, _ct = srv.charfinder.char_state["box"], srv.charfinder.char_state["ts"]
    srv.charfinder.char_state["box"], srv.charfinder.char_state["ts"] = None, 0.0
srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "both",
                               "ground": [150, 150, 60, 60], "jump": False,
                               "jrect": [150, 150, 220, 140]}]
im = _flat.copy()
srv.render.overlay_char(im)
ys, xs = np.nonzero(np.any(im != 150, axis=2))
check("丢人时什么都不画（整帧保持原样）", len(xs) == 0, len(xs))
srv.botrun.game_bot.cfg["skills"] = _cfg0["skills"]
with srv.charfinder.char_lock:
    srv.charfinder.char_state["box"], srv.charfinder.char_state["ts"] = _cb, _ct

# 朝向：挂机关着的时候靠「手动走位的位移」观察（server.observe_face，找人线程里
# 一直在跑），身前技能的框跟着翻——用户实测的诉求：按方向键走，框得跟着翻
print("  -- 画框回归：挂机关着手动走，身前技能框跟着翻")
with srv.charfinder.char_lock:
    _face0, _anc0 = srv.charfinder.char_state["face"], srv.charfinder.char_state["face_anchor"]
    srv.charfinder.char_state["face"], srv.charfinder.char_state["face_anchor"] = 0, None
srv.botrun.game_bot.cfg["on"] = False
srv.botrun.game_bot.cfg["base_w"] = 0              # 1:1，数字好核对
srv.botrun.game_bot._status["face"] = 0            # bot 那份朝向是停着的旧值，不该被用到
srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "front",
                               "ground": [0, 200, 60, 60], "jump": False,
                               "jrect": [0, 200, 100, 60]}]


def _span_face():
    im = _flat.copy()
    srv.render.draw_skill_ranges(im, _box)
    xs = np.nonzero(np.any(im != 150, axis=2))[1]
    return None if len(xs) == 0 else (int(xs.min()), int(xs.max()))


srv.charfinder.observe_face(_box)                                      # 第一帧只立锚点
_f0 = _span_face()
srv.charfinder.observe_face([_box[0] + 40, _box[1], _box[2] + 40, _box[3]])   # 往右挪 40px
_fr = _span_face()
srv.charfinder.observe_face([_box[0] - 60, _box[1], _box[2] - 60, _box[3]])   # 再往左挪 100px
_fl = _span_face()
check("朝向还没读到：按朝右画，框只在人物右侧（不再偷偷对称展开）",
      _f0 and _f0[1] - _f0[0] <= 260 and _f0[0] > 560, _f0)
check("往右走 40px → 朝右：框还在右边，不翻",
      _fr and _f0 and abs(_fr[0] - _f0[0]) < 50, (_f0, _fr))
check("往左走 → 朝左：框整体镜像翻到左边", _fl and _fr and _fl[1] < _fr[1] - 80,
      (_fr, _fl))

# 用户真实的配置：方向=正前方 + 宽 140（只够得着身前那半边）。以前镜像只对
# dir=front 生效，这种框朝左时纹丝不动 —— 就是用户看到的「框不跟着朝向」。
srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "front",
                               "ground": [0, 140, 55, 31], "jump": False,
                               "jrect": [0, 153, 103, 42]}]
with srv.charfinder.char_lock:
    srv.charfinder.char_state["face"], srv.charfinder.char_state["face_anchor"] = 0, None
srv.charfinder.observe_face(_box)
_b0 = _span_face()
srv.charfinder.observe_face([_box[0] + 40, _box[1], _box[2] + 40, _box[3]])
_br = _span_face()
srv.charfinder.observe_face([_box[0] - 60, _box[1], _box[2] - 60, _box[3]])
_bl = _span_face()
check("正前方 + 宽140：朝向未知时按朝右画，只往右边伸（不当成两边都够）",
      _b0 and _b0[1] - _b0[0] < 200 and _b0[0] > 560, _b0)
check("正前方 + 宽140：往右走 → 框还在人物右边",
      _br and _b0 and abs(_br[0] - _b0[0]) < 20 and abs(_br[1] - _b0[1]) < 20,
      (_b0, _br))
check("正前方 + 宽140：往左走 → 框整体镜像翻到左边",
      _bl and _br and _bl[1] < _br[1] - 80, (_br, _bl))
srv.botrun.game_bot.cfg["skills"] = [{"key": "KeyS", "type": "single", "dir": "front",
                               "ground": [30, 170, 60, 60], "jump": False,
                               "jrect": [30, 170, 100, 60]}]

# 端到端：真靠找人线程发现「名字牌往右挪了」（不是手工喂 observe_face）
with srv.charfinder.char_lock:
    srv.charfinder.char_state["face"], srv.charfinder.char_state["face_anchor"] = 0, None
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, char_dx=0))
check("先认出人物、立起朝向观测锚点",
      wait_until(lambda: srv.charfinder.char_state["face_anchor"] is not None, timeout=8))
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, char_dx=45))
check("名字牌往右挪 → 观察到的朝向变成右", wait_until(
    lambda: srv.charfinder.char_state["face"] == 1, timeout=8), srv.charfinder.char_state["face"])

with srv.charfinder.char_lock:
    srv.charfinder.char_state["face"], srv.charfinder.char_state["face_anchor"] = _face0, _anc0
srv.botrun.game_bot.cfg["base_w"] = _cfg0.get("base_w", 0)
srv.botrun.game_bot.cfg["on"] = _cfg0["on"]
srv.botrun.game_bot.cfg["skills"] = _cfg0["skills"]

# 拾取
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30, mobs=[]))
mark_events()
post("/api/bot/set", {"pick": True})
check("拾取开 → Z 连按", wait_until(
    lambda: press_keys(new_events()).count("KeyZ") >= 4, timeout=4),
    detail=str(new_events()[-10:]))
post("/api/bot/set", {"pick": False})

# 喝红药：按了就回血 → 键留用
set_frame(make_scene(hp=0.20, mp=0.80, exp=0.30, mobs=[]))
mark_events()
check("血 20% → 按主药键 Digit1", wait_press("Digit1"),
      detail=str(new_events()[-8:]))
set_frame(make_scene(hp=0.90, mp=0.80, exp=0.30, mobs=[]))
time.sleep(1.6)
check("血涨回来 → 判定喝到，不换键（没有 Digit2..Digit5）",
      not any(k in press_keys(new_events())
              for k in ("Digit2", "Digit3", "Digit4", "Digit5")),
      str(new_events()[-12:]))

# 喝红药：一直不回血 → 顺着链换 Digit1→Digit5
set_frame(make_scene(hp=0.20, mp=0.80, exp=0.30, mobs=[]))
mark_events()
CHAIN = ["Digit1", "Digit2", "Digit3", "Digit4", "Digit5"]


def chain_order():
    seen = []
    for k in press_keys(new_events()):
        if k in CHAIN and (not seen or seen[-1] != k):
            seen.append(k)
    return len(seen) >= 5 and seen[:5] == CHAIN


check("药空了 → 换链 Digit1→Digit2→…→Digit5",
      wait_until(chain_order, timeout=12),
      detail=str([k for k in press_keys(new_events())
                  if k.startswith("Digit")]))
set_frame(make_scene(hp=0.90, mp=0.80, exp=0.30, mobs=[]))

# 喝蓝
set_frame(make_scene(hp=0.90, mp=0.10, exp=0.30, mobs=[]))
mark_events()
check("蓝 10% → 按蓝药键 Digit9", wait_press("Digit9"),
      detail=str(new_events()[-8:]))
set_frame(make_scene(hp=0.90, mp=0.80, exp=0.30, mobs=[]))
time.sleep(1.2)

code, r = post("/api/bot/set", {"on": False})
check("挂机关闭", code == 200 and r["cfg"]["on"] is False)

# ---------------- S6 配置校验与持久化 ----------------
print("[S6] 配置校验与持久化")
code, r = post("/api/bot/set", {"skills": [
    {"key": "NotAKey", "type": "zzz", "ground": [9999, -5, 60, 60],
     "jump": True, "jrect": [100, 100, 200, 60]}] * 9})
sk = r["cfg"]["skills"]
check("技能列表最多 8 个", len(sk) == 8, len(sk))
check("非法键清空 / 非法类型退回 aoe / 范围钳到 0~600 并收成左右相等",
      sk[0]["key"] == "" and sk[0]["type"] == "aoe" and sk[0]["dir"] == "center"
      and sk[0]["ground"] == [600, 600, 60, 60], sk[0])
code, r = post("/api/bot/set", {"hp_pct": 999, "pot_key": "zzz", "pot_sec": 0})
check("数值钳位 / 非法药键退回默认",
      r["cfg"]["hp_pct"] == 95.0 and r["cfg"]["pot_key"] == "pot8"
      and r["cfg"]["pot_sec"] == 0.5, r["cfg"])

post("/api/bot/set", {"skills": SKILLS})
saved = json.loads(
    (DATA / "profiles" / "default" / "botconf.json").read_text(encoding="utf-8")
)
check("技能配置已落盘到临时数据目录",
      [s["key"] for s in saved["skills"]] == ["KeyS", "KeyD"], saved.get("skills"))
check("数据目录确实隔离（不在仓库 webui/ 下）",
      DATA.resolve() != (ROOT / "webui").resolve())

# ---------------- S6b 小地图限位 ----------------
print("[S6b] 小地图限位：黄点检测 / 配置接口 / 10Hz 线程端到端")
# 纯函数：黄点检测（冷启动认最大、噪点红块滤掉、prev 优先、跳太远认丢）
crop = np.zeros((80, 100, 3), np.uint8)
crop[18:23, 28:33] = (0, 255, 255)      # 黄点 ~ (30.5, 20.5)
crop[10:12, 10:12] = (0, 255, 255)      # 2×2 噪点（面积 < 6px²）
crop[40:50, 60:70] = (40, 40, 200)      # 红块（不是黄）
p = srv.minimap.find_dot(crop)
check("find_dot：冷启动拿最大黄点（噪点/红块不算）",
      p is not None and abs(p[0] - 30.5) <= 2.5 and abs(p[1] - 20.5) <= 2.5, p)
p = srv.minimap.find_dot(crop, prev=(31.0, 20.0))
check("find_dot：prev 在附近 → 正常跟踪", p is not None, p)
check("find_dot：prev 离得远 → 认丢（不乱跳）",
      srv.minimap.find_dot(crop, prev=(95.0, 75.0)) is None)
crop2 = crop.copy()
crop2[55:58, 80:83] = (0, 255, 255)     # 第二颗黄点（假 NPC）
p = srv.minimap.find_dot(crop2, prev=(81.0, 56.0))
check("find_dot：两颗黄点，取离 prev 近的（不是大的）",
      p is not None and abs(p[0] - 81.5) <= 1.5, p)

# 配置接口：归一化、排序、非法关掉
code, r = post("/api/mm/zone", {"zone": [0.7, 0.1, 0.3, 0.9]})
check("POST /api/mm/zone 排序归一", code == 200 and r["zone"] == [0.3, 0.1, 0.7, 0.9], r)
code, r = post("/api/mm/zone", {"zone": "zz"})
check("非法范围 → 400 报错（不再静默清空成「未启用」）", code == 400, r)
code, r = post("/api/mm/box", {"box": [0.0, 0.0, 0.17, 0.26]})
check("POST /api/mm/box ok", code == 200 and r["box"] == [0.0, 0.0, 0.17, 0.26], r)

# 端到端：合成帧里画一颗黄点，10Hz 跟踪线程应把它读出来（默认框 0~17%×0~26%）
post("/api/mm/zone", {"zone": [0.1, 0.1, 0.9, 0.9]})
img = make_scene()
img[45:50, 55:60] = (0, 255, 255)       # 黄点中心 ≈ (57.5, 47.5)
set_frame(img)
mm_seen = wait_until(lambda: (get("/api/mm")[1] or {}).get("u") is not None, timeout=4)
check("10Hz 黄点线程读到点", mm_seen)
mmr = get("/api/mm")[1]
if mmr and mmr.get("u") is not None:
    check("黄点归一化位置对（57.5 / 232px）", abs(mmr["u"] - 57.5 / 232) < 0.02, mmr["u"])
else:
    check("黄点归一化位置对（57.5 / 232px）", False, mmr)
code, r = get("/api/mm/crop")
check("GET /api/mm/crop 返回 JPEG", code == 200 and r[:2] == b"\xff\xd8", code)
code, r = get("/api/stats")
check("/api/stats 带 mm 段（面板状态行用）",
      code == 200 and "mm" in r and "zone" in r["mm"] and "u" in r["mm"], r.get("mm"))
check("/api/stats 带 nav 段（页面据此收起寻路入口）",
      isinstance((r.get("nav") or {}).get("available"), bool)
      and r["nav"]["available"] == srv.navfeature.available, r.get("nav"))
post("/api/mm/zone", {"zone": []})      # 收尾：关掉限位

# ---------------- S7 真实 HTTP 冒烟 ----------------
# 回归（真机调试包）：寻路自己的名字牌模板文件不在时，人物锚点恒为「没有」，
# 相机只能按人物居中估，地形标注整体偏几十像素。锚点只该依赖挂机认到的框。
import types as _types   # noqa: E402
_nb = srv.navbridge
_np0 = _nb.navfeature.nameplate
_nb.navfeature.nameplate = lambda: _types.SimpleNamespace(tpl=None, name_dx=0.0, name_dy=-50.0)
with srv.charfinder.char_lock:
    _cb0, _ce0 = srv.charfinder.char_state["box"], srv.charfinder.char_state["enabled"]
    srv.charfinder.char_state["box"], srv.charfinder.char_state["enabled"] = [644, 468, 670, 483], True
try:
    _pa = _nb._nav_char_provider()
finally:
    with srv.charfinder.char_lock:
        srv.charfinder.char_state["box"], srv.charfinder.char_state["enabled"] = _cb0, _ce0
    _nb.navfeature.nameplate = _np0
check("寻路人物锚点不依赖 nav 自带的名字牌模板文件",
      _pa["ok"] and abs(_pa["screen"][0] - 657.0) < 0.5 and 425 < _pa["screen"][1] < 432, _pa)

print("[S7] 真实 HTTP 冒烟（uvicorn 线程 + MJPEG）")
import requests  # noqa: E402
import uvicorn   # noqa: E402

s = socket.socket()
s.bind(("127.0.0.1", 0))
PORT = s.getsockname()[1]
s.close()
ucfg = uvicorn.Config(srv.app, host="127.0.0.1", port=PORT, log_level="error")
uv = threading.Thread(target=lambda: uvicorn.Server(ucfg).run(), daemon=True)
uv.start()
base = f"http://127.0.0.1:{PORT}"
check("uvicorn 起来了", wait_until(
    lambda: _try(lambda: requests.get(base + "/api/ver", timeout=1).ok), timeout=10))
r = requests.get(base + "/", timeout=5)
check("真实 GET / 200 且含技能面板", r.ok and "skillList" in r.text)
r = requests.get(base + "/api/snapshot", timeout=5)
check("真实 /api/snapshot 返回 JPEG", r.ok and r.content[:2] == b"\xff\xd8")
chunk = b""
try:
    with requests.get(base + "/stream", stream=True, timeout=6) as rs:
        for piece in rs.iter_content(4096):
            chunk += piece
            if len(chunk) > 48 * 1024:
                break
except requests.exceptions.RequestException:
    pass
def _stream_frame(query):
    with requests.get(base + "/stream" + query, stream=True, timeout=6) as _rs:
        _buf = b""
        for _chunk in _rs.iter_content(8192):
            _buf += _chunk
            _a = _buf.find(b"\xff\xd8")
            _b = _buf.find(b"\xff\xd9", _a + 2) if _a >= 0 else -1
            if _b > 0:
                return cv2.imdecode(np.frombuffer(_buf[_a:_b + 2], np.uint8), 1)
    return None


_f_on, _f_off = _try(lambda: _stream_frame("?bars=1")), _try(lambda: _stream_frame("?bars=1&bg=0"))
check("/stream?bg=0 只留标注：底图抹黑，但状态条框还在",
      _f_on is not None and _f_off is not None and _f_on is not False
      and float(np.median(_f_on)) > 20 and float(np.median(_f_off)) < 8
      and int((_f_off.max(axis=2) > 150).sum()) > 30,
      None if _f_off is None or _f_off is False
      else (float(np.median(_f_off)), int((_f_off.max(axis=2) > 150).sum())))
import io as _io          # noqa: E402
import zipfile as _zf     # noqa: E402
_er = client.get("/api/debug/export")
_ez = _try(lambda: _zf.ZipFile(_io.BytesIO(_er.content)))
_en = set(_ez.namelist()) if _ez else set()
check("调试包导出：zip 里有画面 / 时间线 / 状态 / 配置 / 日志",
      _er.status_code == 200 and "attachment" in _er.headers.get("content-disposition", "")
      and {"README.txt", "env.json", "timeline.json", "frames/00.png", "frames/00.jpg",
           "annotated.jpg", "state/stats.json", "state/bot.json", "logs/service.log",
           "config/botconf.json"} <= _en, sorted(_en)[:40])
check("调试包导出：时间线逐帧带人物 / 状态条读数，帧能解码",
      bool(_ez) and len(json.loads(_ez.read("timeline.json"))) >= 10
      and all(k in json.loads(_ez.read("timeline.json"))[0] for k in ("char", "bars", "mm"))
      and cv2.imdecode(np.frombuffer(_ez.read("frames/00.png"), np.uint8), 1).shape[:2] == (H, W))
check("MJPEG /stream 持续输出 JPEG 帧",
      b"\xff\xd8" in chunk and len(chunk) > 8192, f"{len(chunk)}B")
get("/api/detect/toggle")          # 收尾：识别关掉

# ---------------- S9 尺度自愈（窗口尺寸变了） ----------------
print("[S9] 窗口变大 → 尺度重标（用户实测：模板 1366 截的，游戏拉到 2049 名字牌是 1.5 倍）")
set_frame(make_scene(hp=0.99, mp=0.80, exp=0.30))
check("基线：能正常找到人物", wait_until(
    lambda: get("/api/char")[1]["box"] is not None, timeout=8))
_base = get("/api/char")[1]
check("基线：标定宽度 = 当前画面宽 1366", _base["calib_w"] == 1366, _base["calib_w"])
# 整幅画面放大 1.5 倍：名字牌跟着变大，等价于把游戏窗口从 1366 拉到 2049。
# 尺度还停在旧值 → 真实环境里匹配分掉到 0.6、框消失（合成字没那么脆，
# 这里不靠「框丢不丢」触发，直接调 char_loop 里那个自愈函数）
_big = cv2.resize(make_scene(hp=0.99, mp=0.80, exp=0.30),
                  None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
set_frame(_big)
time.sleep(0.4)
# 面板上那个「重标尺度」按钮已经删了（换窗口时这段逻辑本来就会自己跑）：
# 直接调自愈函数，验的还是同一段逻辑
_ok = srv.charfinder._auto_recalibrate(_big)
check("尺度自愈：窗口变大后重标成功", _ok is True, _ok)
check("尺度换到了 ≈1.5 倍",
      abs(srv.charfinder.char_state["scale"] - _base["scale"] * 1.5) < 0.12,
      f"base={_base['scale']} new={srv.charfinder.char_state['scale']}")
check("标定宽度更新成新画面宽", srv.charfinder.char_state["calib_w"] == int(_big.shape[1]),
      srv.charfinder.char_state["calib_w"])
check("重标后 ME 框还在", wait_until(
    lambda: get("/api/char")[1]["box"] is not None, timeout=8),
    detail=str(get("/api/char")[1]))
# 窗口尺寸没再变 → 什么都不做（不然每 4 秒一轮全尺度扫描，白烧 CPU）
_sc = srv.charfinder.char_state["scale"]
check("窗口没再变时不去瞎扫（返回 False、尺度不动）",
      srv.charfinder._auto_recalibrate(_big) is False and srv.charfinder.char_state["scale"] == _sc,
      srv.charfinder.char_state["scale"])

# ---------------- S10 抓屏优先级：窗口直读 > 抓屏幕 ----------------
print("[S10] 抓屏优先级：先读游戏窗口绘制表面（原生像素），失败才退回抓屏幕")
class _FakeSct:
    """假装是 mss 的抓屏对象：返回什么由测试说了算。"""
    def __init__(self, img=None, boom=False):
        self.img, self.boom, self.calls = img, boom, 0
    def grab(self, region):
        self.calls += 1
        if self.boom:
            raise RuntimeError("BitBlt: Access is denied.")
        return self.img.copy()

_REGION = {"left": 0, "top": 0, "width": 1366, "height": 768}
_real_grab_window = srv.screen.grab_window
try:
    # ① 窗口直读成功 → 用它，且客户区尺寸跟着帧走（不是 GetClientRect 的值）
    srv.screen.grab_window = lambda hwnd: np.full((768, 1366, 3), 40, np.uint8)
    g = srv.screen.grabber
    g.win_fails, g.screen_until = 0, 0.0
    fake = _FakeSct(np.full((768, 2049, 3), 90, np.uint8))
    got = g._grab(fake, 1, _REGION)
    check("窗口直读成功时优先用它", got is not None and got[1] == "window", got and got[1])
    check("窗口直读时不去抓屏幕", fake.calls == 0, fake.calls)
    check("帧尺寸来自帧本身（原生像素）", got[0].shape[:2] == (768, 1366), got[0].shape)

    # ② 窗口直读抛异常 →退回抓屏幕，帧尺寸换成屏幕抓到的
    def _boom(hwnd):
        raise RuntimeError("BitBlt 失败（错误码 5）")
    srv.screen.grab_window = _boom
    g.win_fails, g.screen_until = 0, 0.0
    fake = _FakeSct(np.full((1152, 2049, 3), 90, np.uint8))
    got = g._grab(fake, 1, _REGION)
    check("窗口直读失败时退回抓屏幕", got is not None and got[1] == "screen", got and got[1])
    check("退回时用的是屏幕帧的尺寸", got[0].shape[:2] == (1152, 2049), got[0].shape)

    # ③ 窗口全黑（游戏没在渲染）不能当有效帧
    srv.screen.grab_window = lambda hwnd: np.zeros((768, 1366, 3), np.uint8)
    g.win_fails, g.screen_until = 0, 0.0
    fake = _FakeSct(np.full((768, 1366, 3), 90, np.uint8))
    got = g._grab(fake, 1, _REGION)
    check("窗口画面全黑时不当真，改用屏幕", got is not None and got[1] == "screen",
          got and got[1])

    # ④ 两条路都失败 → 返回 None，且错误信息里两条原因都在
    srv.screen.grab_window = _boom
    g.win_fails, g.screen_until = 0, 0.0
    got = g._grab(_FakeSct(boom=True), 1, _REGION)
    check("两条路都失败时返回 None", got is None, got)
    check("错误信息里同时写了窗口和屏幕的原因",
          "窗口" in g.error and "屏幕" in g.error and "Access is denied" in g.error,
          g.error)
finally:
    srv.screen.grab_window = _real_grab_window
    srv.screen.grabber.win_fails, srv.screen.grabber.screen_until = 0, 0.0
    srv.screen.grabber.error = ""

# ---------------- S8 既有单测套件 ----------------
print("[S8] 既有单测套件")
for t in ("test_bot.py", "test_charbox.py", "test_sender.py",
          "test_detprog.py", "test_hidinput.py",
          "test_navfeature.py",      # 没有地图数据时寻路整块停用、其余照常
          "test_nav_autopilot.py"):   # 自动寻路离线闭环/鲁棒性/安全闸门/入口冒烟
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "tests" / t)],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    tail = (r.stdout or "").strip().splitlines()[-1:] + (r.stderr or "").strip().splitlines()[-1:]
    check(f"{t} 通过", r.returncode == 0, " | ".join(tail))

# ---------------- S9 切方案：CH9329 没应答 → 管理员软件注入 ----------------
# 放在全文件最后：这段要 monkeypatch nav.wincap，放 S1 会扰动 S3/S4 里
# 后台线程按帧推进的时序（实测会让前面的合成画面断言偶发挂不同项）。
print("[S9] 按键出口切换：管理员软件注入")
check("state 暴露 admin 供页面判断能否软件注入", "admin" in ds)
check("页面显示服务权限并推荐软件注入",
      "权限".encode("utf-8") in dh
      and "软件注入 SendInput".encode("utf-8") in dh
      and "navdbg_admin.bat".encode("utf-8") in dh)
_bats = {n: (ROOT / "scripts" / n).read_bytes() for n in ("go_top.bat", "navdbg_admin.bat")}
check("go_top.bat 默认走管理员软件注入并 UAC 提权",
      b"--input soft" in _bats["go_top.bat"]
      and b"net session" in _bats["go_top.bat"]
      and b"Verb RunAs" in _bats["go_top.bat"])
check("navdbg_admin.bat 以管理员起服务且是 CRLF/纯 ASCII",
      b"webui\\server.py" in _bats["navdbg_admin.bat"]
      and b"Verb RunAs" in _bats["navdbg_admin.bat"]
      and all(all(c < 128 for c in b)
              and b.count(b"\n") == b.count(b"\r\n")
              for b in _bats.values()))
_ndb = _bats["navdbg_admin.bat"]
check("navdbg_admin.bat 透传参数 / 空参占位 / 依赖检查 / token 提示",
      b'set "ARGS=%*"' in _ndb
      and b'if not defined ARGS set "ARGS=--default"' in _ndb
      and b"-ArgumentList $env:ARGS" in _ndb
      and b'if "%EXTRA%"=="--default" set "EXTRA="' in _ndb
      and b"import numpy,cv2,win32gui,fastapi,uvicorn,mss" in _ndb
      and b"?k=token" in _ndb
      and b"webui\\server.py\" %EXTRA%" in _ndb)
_orig_admin = _nd.wincap.is_admin
_nd.wincap.is_admin = lambda: False        # 与测试进程自身权限解耦
try:
    _d.cfg["input"] = "soft"
    _ok2, _msg2 = _d.step()
    check("非管理员服务下软件注入被明确拦住（UIPI 会丢键）",
          (not _ok2) and "管理员" in _msg2, (_ok2, _msg2))
finally:
    _nd.wincap.is_admin = _orig_admin
    _d.cfg["input"] = "none"

# ---------------- S10 服务端启动自提权（下沉进 webui/server.py 的 __main__） ----------------
# 同样放全文件最后：这段要 patch srv 的模块级函数，别扰动前面按帧推进的时序。
print("[S10] 服务端启动自提权")
check("已提权子进程(--elevated)不再重复提权",
      srv.bootstrap.need_elevation(["webui/server.py", "--open", "--elevated"], {}) is False)
check("MAPLE_HEADLESS=1 跳过提权（自测不会弹 UAC）",
      srv.bootstrap.need_elevation(["webui/server.py", "--open"],
                         {"MAPLE_HEADLESS": "1"}) is False)
_src = (ROOT / "webui" / "server.py").read_text(encoding="utf-8")
_main = _src.split('if __name__ == "__main__":')[-1]
check("server.py __main__ 调用 ensure_admin() 自提权", "ensure_admin()" in _main)
check("启动横幅打印 admin 权限与带 token 的地址",
      "admin   ->" in _main and "open_url" in _main)
_calls = {}
def _fake_shell(hwnd, verb, exe, params, cwd, show):
    _calls.update(verb=verb, exe=exe, params=params, show=show)
    return 42                                # >32 = ShellExecute 成功
_orig_need = srv.bootstrap.need_elevation
srv.bootstrap.need_elevation = lambda argv=None, env=None: True
try:
    _exit = None
    try:
        srv.bootstrap.ensure_admin(argv=["webui/server.py", "--open"], env={},
                         _shell=_fake_shell)
    except SystemExit as e:
        _exit = e.code
finally:
    srv.bootstrap.need_elevation = _orig_need
check("非管理员启动会请求 UAC 并退出父进程", _exit == 0, _exit)
check("提权动词 runas 且带 --elevated 防死循环",
      _calls.get("verb") == "runas" and "--elevated" in _calls.get("params", ""),
      _calls)
check("提权保留原有 --open 参数",
      "--open" in _calls.get("params", ""), _calls.get("params"))

# ---- 跳跃包络可校准 + 单步页「判断框」防回归 ---------------------------
from nav.navgraph import jump_dx_limit, jump_feasible   # noqa: E402
check("水平跳距独立可校准：收紧 dx 后不再放行 149px 平跳",
      jump_feasible(149, 0, 42, 165) and not jump_feasible(149, 0, 42, 105))
check("平跳上限随 dxmax 收紧（不是只跟 jump_up 走）",
      jump_dx_limit(0, 42, 105) < jump_dx_limit(0, 42, 165))
check("超出上升能力一律拒绝",
      jump_dx_limit(-1, 42, 105) >= 0 and jump_dx_limit(-60, 42, 105) < 0)
check("往上跳越高水平越短（椭圆包络）",
      jump_dx_limit(-40, 120, 165) < jump_dx_limit(0, 120, 165))
_nd = (ROOT / "webui" / "navui" / "debugger.py").read_text(encoding="utf-8")
_dh2 = (ROOT / "webui" / "navdbg.html").read_bytes()
check("调试器 cfg / 构图 / config 三处都带 jump_dx",
      '"jump_dx": 105.0' in _nd
      and 'jump_dx=self.cfg["jump_dx"]' in _nd
      and '"jump_dx"' in _nd.split("async def config")[-1])
check("改跳跃/落点参数会重建导航图并重规划",
      "NavGraph(dbg.nav.md," in _nd
      and 'jump_min_up=dbg.cfg["jump_min_up"]' in _nd
      and 'land_inset=dbg.cfg["land_inset"]' in _nd
      and "dbg.replan()" in _nd.split("async def config")[-1])
check("画面画出跳跃标尺线且超出标红（竖=UP / 横=DX，替代旧的大包络框）",
      "_draw_reach" in _nd and "UP<=" in _nd and "DX<=" in _nd
      and "OUT OF REACH" in _nd and "jump_dx_limit" in _nd
      and "fillPoly" not in _nd)          # 大半透明框已删（用户嫌乱）
check("页面有 jump_dx 输入框 / 图例 / 步骤上限显示",
      b'id="jumpdx"' in _dh2
      and "跳跃标尺".encode("utf-8") in _dh2
      and b"dx_max" in _dh2)
check("真机脚本 --jump-dx 与 go_top.bat 默认值已接通",
      "--jump-dx" in (ROOT / "tools" / "nav_autorun.py").read_text(encoding="utf-8")
      and "--jump-dx 105" in (ROOT / "scripts" / "go_top.bat").read_text(encoding="utf-8"))

# 真跑一次绘制：源码字符串断言挡不住「多边形被保护条件跳过、框其实没画」
import numpy as np                                        # noqa: E402
from webui.navui import debugger as navdebug                                # noqa: E402
class _FakeOv:
    def _p(self, wx, wy):
        return (int(round(wx)), int(round(wy)))
_d = navdebug.NavDebugger()
_d.ov = _FakeOv()
def _reach_pixels(up, dx):
    _d.cfg["jump_up"], _d.cfg["jump_dx"] = up, dx
    img = np.zeros((420, 900, 3), np.uint8)
    _d._draw_reach(img, (450.0, 260.0), 900, 420)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return int(((b == 255) & (g == 190) & (r == 60)).sum())
_o1 = _reach_pixels(78, 105)
_o2 = _reach_pixels(120, 165)
check("跳跃标尺真的画进画面（竖线 + 横线 + 端点刻度）", _o1 > 300, (_o1,))
check("调大跳跃参数时标尺同步变长", _o2 > _o1 * 1.2, (_o1, _o2))

# ---- 最小起跳高度 / 落点内缩 / 名字牌精定位 -----------------------------
from nav.mapdata import MapData                              # noqa: E402
from nav.navgraph import NavGraph, JUMP_MIN_UP, LAND_INSET   # noqa: E402
from nav import NamePlate                                    # noqa: E402
import cv2                                                   # noqa: E402

check("离线常量默认 0（新约束不影响离线闭环零回归）",
      JUMP_MIN_UP == 0.0 and LAND_INSET == 0.0)
check("最小起跳高度拒绝矮台阶、放行正常上跳与平跳（不传 dx = 旧行为）",
      jump_dx_limit(-10, 78, 105, 30) < 0
      and jump_dx_limit(-40, 78, 105, 30) > 0
      and jump_dx_limit(0, 78, 105, 30) > 0)
check("min_up 传进 jump_feasible（不是只改判据函数）",
      not jump_feasible(30, -10, 78, 105, 30)
      and jump_feasible(30, -40, 78, 105, 30))
check("垂直跳豁免 min_up：矮台阶原地直接跳上去（平台可从下方跳穿落稳）",
      jump_dx_limit(-30, 78, 105, 40, dx=0) > 0
      and jump_dx_limit(-39, 78, 105, 40, dx=5) > 0
      and jump_feasible(0, -30, 78, 105, 40)
      and jump_feasible(5, -35, 78, 105, 40))
check("min_up 仍拦斜跳矮台阶（豁免只限 |dx|≤12 的垂直跳）",
      jump_dx_limit(-30, 78, 105, 40, dx=69) < 0
      and jump_dx_limit(-30, 78, 105, 40, dx=13) < 0
      and jump_dx_limit(-30, 78, 105, 40, dx=12) > 0
      and not jump_feasible(69, -30, 78, 105, 40))

_md = MapData(102000000)
_g0 = NavGraph(_md, jump_up=78, jump_dx=105)
_g2 = NavGraph(_md, jump_up=78, jump_dx=105,
               jump_min_up=30, land_inset=20)
_goal = _g0.top_goal()
_ids0, _acts0, _ = _g0.path((1359.0, 1726.0), _goal)
_ids2, _acts2, _ = _g2.path((1359.0, 1726.0), _goal)
check("收紧两个约束后边数显著减少", _g2.stats["edges"] < _g0.stats["edges"],
      (_g0.stats["edges"], _g2.stats["edges"]))
check("收紧后仍能从真机位置规划到顶端（没把路径规划死）", _ids2 is not None)
_st2 = _g2.steps(_ids2, _acts2)
check("新路径里没有 rise < min_up 的矮斜跳（垂直跳豁免：矮台可直接跳上去）",
      all(-x["dy"] >= 30 - 1e-6 for x in _st2
          if x["action"] == "jump" and x["dy"] < 0
          and abs(x["dx"]) > 12))
check("新路径的跳/落落点全部满足内缩（land_safe 无 False）",
      all(x.get("land_safe", True) for x in _st2
          if x["action"] in ("jump", "drop")))
check("steps 带 land_inset 字段",
      all("land_inset" in x for x in _st2
          if x["action"] in ("jump", "drop")))
check("min_up 被夹紧到 jump_up/2（低上限时不会压空可行区间）",
      NavGraph(_md, jump_up=42, jump_dx=105,
               jump_min_up=30, land_inset=20).jump_min_up == 21.0)

# ---- 不可达诊断：reach() 洪泛 + 放宽参数重试 ----------------------------
_gu = NavGraph(_md, jump_up=70, jump_dx=100, jump_min_up=30,
               land_inset=20, step_len=50)
_ru = _gu.reach((1359.0, 1726.0))
_r40 = NavGraph(_md, jump_up=70, jump_dx=100, jump_min_up=30,
                land_inset=20, step_len=40).reach((1359.0, 1726.0))
check("真实复现用户案例：step_len 50 不可达 / 40 可达，reach 给出卡点",
      not _ru["goal_reachable"] and _r40["goal_reachable"]
      and _ru["reachable"] < _ru["total"]
      and _ru["best_y"] > _ru["goal_y"],
      (_ru["reachable"], _ru["total"], _ru["best_y"], _ru["goal_y"]))
_dg = navdebug.NavDebugger()
_dg.graph = _gu
_dg.goal = _gu.top_goal()
_diag = _dg._diagnose((1359.0, 1726.0))
check("诊断不甩一句 None，直接给出可行动的参数建议（含 step_len）",
      "step_len" in _diag and "可达" in _diag and "试试" in _diag,
      _diag.split("\n")[:4])
check("诊断洪泛信息齐全（占比 / 最高点 / 卡点坐标）",
      all(x in _diag for x in ("节点", "y=", "卡点约在")))
check("离线默认建图零回归（不加约束时路径不变）",
      NavGraph(_md).path((2264.0, 1839.0), _goal)[0] is not None)

# 名字牌模板：合成帧贴上模板应能命中，且稳态 <5ms（20Hz 预算）
_tpl = cv2.imread(str(ROOT / "nav" / "data" / "nameplate.png"))
check("名字牌模板文件存在", _tpl is not None and _tpl.shape[1] > 20)
_bg = np.full((480, 800, 3), 96, np.uint8)
if _tpl is not None:
    _bg[200:200 + _tpl.shape[0], 300:300 + _tpl.shape[1]] = _tpl
_np = NamePlate()
_r0 = _np.locate(_bg, expect_screen=(327.0, 209.0))
check("名字牌模板能在合成帧里命中", _r0["ok"] and _r0["conf"] > 0.9, _r0)
_r1 = _np.locate(_bg, expect_screen=(327.0, 209.0))
check("名字牌稳态走局部快路径（<5ms）", _r1["ok"] and _r1["ms"] < 5.0,
      _r1["ms"])
check("名字牌未命中时自动清空帧间缓存（不会锁死旧位置）",
      (lambda n: (n.locate(np.full((480, 800, 3), 96, np.uint8)),
                  n._last_center is None)[1])(NamePlate()))

check("页面有 min_up / land_inset / 名字牌偏移 输入框与开关",
      all(x.encode() in _dh2 for x in
          ('id="minup"', 'id="inset"', 'id="namedx"', 'id="namedy"',
           'id="nameon"', 'id="name"')))
check("画面画名字牌框、MIN UP 死区刻度（DIAG=仅斜跳）、落点内缩标注",
      all(x in _nd for x in ("NAME ", 'f"MIN {min_up:.0f} DIAG"', "LAND INSET",
                             "nameplate")))
check("真机脚本与 go_top.bat 已接 --jump-min-up / --land-inset",
      "--jump-min-up" in (ROOT / "tools" / "nav_autorun.py").read_text(encoding="utf-8")
      and "--land-inset 20" in (ROOT / "scripts" / "go_top.bat").read_text(encoding="utf-8"))

# ---- 一格标定长度 / 提前松键量（真机「前进一格比标定长一点点」）--------
from nav.navgraph import SAMPLE                                  # noqa: E402
from nav.pilot import Pilot, ARRIVE_X                             # noqa: E402
_ng = (ROOT / "nav" / "navgraph.py").read_text(encoding="utf-8")
_na = (ROOT / "tools" / "nav_autorun.py").read_text(encoding="utf-8")
_ng = (ROOT / "nav" / "navgraph.py").read_text(encoding="utf-8")
_np = (ROOT / "nav" / "pilot.py").read_text(encoding="utf-8")
_drv = (ROOT / "nav" / "driver.py").read_text(encoding="utf-8")
_gb = (ROOT / "scripts" / "go_top.bat").read_text(encoding="utf-8")

check("离线默认值零回归：SAMPLE=40 / walk_lead 默认 0",
      SAMPLE == 40.0
      and '"step_len": SAMPLE' in _nd
      and '"walk_lead": 0.0' in _nd)
check("规划器改用 self.step_len 采样（不再是写死的 SAMPLE）",
      "/ self.step_len" in _ng and NavGraph(_md).step_len == 40.0)
_g44 = NavGraph(_md, step_len=44.0)
check("调大格长 → 节点变少、stats 暴露格长、仍可达顶端",
      _g44.stats["step_len"] == 44.0
      and _g44.stats["nodes"] < NavGraph(_md).stats["nodes"]
      and _g44.path((2264.0, 1839.0), _g44.top_goal())[0] is not None)
check("Pilot 接线 tol.walk_lead 到到达容差（默认零回归）",
      Pilot(lambda n, d: None).arrive_x == ARRIVE_X
      and abs(Pilot(lambda n, d: None, tol={"walk_lead": 4.0}).arrive_x
              - (ARRIVE_X + 4.0)) < 1e-6)
_d2 = navdebug.NavDebugger()
check("单步调试器默认 cfg 带两个新参数",
      _d2.cfg["step_len"] == 40.0 and _d2.cfg["walk_lead"] == 0.0)
check("单步页 cfg / 构图 / config / Pilot / 状态条五处都带新参数",
      'step_len=self.cfg["step_len"]' in _nd
      and 'tol={"walk_lead": self.cfg["walk_lead"],' in _nd
      and '"jump_lead": self.cfg["jump_lead"]' in _nd
      and 'step_len=dbg.cfg["step_len"]' in _nd
      and '"step_len"' in _nd.split("async def config")[-1]
      and '"walk_lead"' in _nd.split("async def config")[-1]
      and "LEN:" in _nd and "LEAD:" in _nd)
check("改格长/爬绳/斜跳上限/绳梯锚点/斜跳上绳会重建导航图并重规划"
      "（提前量/步间校对只在下一步生效）",
      all(x in _nd.split("keys = ")[1].split("old = ")[0]
          for x in ('"jump_up"', '"jump_up_dx"', '"jump_min_up"',
                    '"land_inset"', '"step_len"', '"climb_cost"',
                    '"rope_jump_dx"', '"rope_anchor"'))
      and 'old = {k: dbg.cfg[k] for k in keys}' in _nd
      and "rebuild = any" in _nd.split("async def config")[-1]
      and "dbg.replan()" in _nd.split("async def config")[-1])
check("页面有 step_len / walk_lead 输入框、顶部「一格」显示、说明文字",
      all(x.encode() in _dh2 for x in
          ('id="steplen"', 'id="walklead"', 'id="grid"',
           "step_len: num('steplen'", "walk_lead: num('walklead'",
           "一格标定长度", "提前松键量")))
check("真机脚本接 --step-len / --walk-lead（构图+AutoRunner+report）",
      all(x in _na for x in
          ("--step-len", "--walk-lead", "step_len=args.step_len",
           "walk_lead=args.walk_lead", '"step_len": getattr')))
check("go_top.bat 带上两个默认值",
      "--step-len 40" in _gb and "--walk-lead 0" in _gb)

# ---- 参数持久化（页面调好的值重启服务不再丢）---------------------------
# navdbg.json 只认 MAPLE_DATA_DIR 下实际存在的文件（不走 data_file 的内置默认
# 复制），所以仓库里即使有别的值也不会污染自测；出口等敏感项同样落盘但自测
# 里始终保持 none，非默认出口只在真实数据目录出现。
import json as _json                                            # noqa: E402
_cf = Path(os.environ["MAPLE_DATA_DIR"]) / "profiles" / "default" / "navdbg.json"
check("config 应用后参数原子落盘到数据目录",
      _cf.exists()
      and (lambda j: j.get("jump_up") == 78.0 and j.get("step_len") == 40.0
           and j.get("input") == "none")(_json.loads(_cf.read_text("utf-8")))
      and not list(_cf.parent.glob("navdbg.tmp")))
post("/api/navdbg/config", {"step_len": 44})
_d3 = navdebug.NavDebugger()
check("改参数立即重新落盘，新实例启动即恢复（= 重启服务不丢）",
      _json.loads(_cf.read_text("utf-8"))["step_len"] == 44.0
      and _d3.cfg["step_len"] == 44.0)
post("/api/navdbg/config", {"step_len": 40})
check("改回默认值同样落盘，不留脏数据",
      navdebug.NavDebugger().cfg["step_len"] == 40.0)
_base = navdebug.NavDebugger().cfg
check("坏文件 / 未知键 / 坏类型不炸启动，非法出口强制回只读",
      navdebug._load_saved(_cf.parent / "no-such.json") == {}
      and navdebug._merge_saved(
          dict(_base), {"step_len": "abc", "input": "hack", "junk": 1}
      )["input"] == "none"
      and navdebug._merge_saved(
          dict(_base), {"step_len": "abc", "input": "hack", "junk": 1}
      )["step_len"] == 40.0
      and navdebug._merge_saved(dict(_base), "not-a-dict")["step_len"] == 40.0)
check("页面说明写明参数自动保存与恢复",
      "自动保存到 navdbg.json".encode("utf-8") in _dh2)
check("「显示游戏画面/显示标注」双开关：cfg 默认开 / 页面有框 / 黑底纯标注",
      _d3.cfg["show_frame"] is True and _d3.cfg["show_annot"] is True
      and 'self.cfg.get("show_frame", True)' in _nd
      and 'self.cfg.get("show_annot", True)' in _nd
      and "np.zeros_like(frame)" in _nd
      and b'id="showframe"' in _dh2 and b'id="showannot"' in _dh2
      and b"show_annot: $('showannot')" in _dh2
      and "if (!showFrame && !annotOn()) return;" in _dh2.decode("utf-8"))
check("页面说明写明垂直跳/斜跳分开计算与标尺含义",
      "垂直跳".encode("utf-8") in _dh2 and "JUMP^".encode("utf-8") in _dh2
      and "黄色预测线的长度".encode("utf-8") in _dh2)
check("jump_lead 全链路接线：默认 22 / 夹紧 / Pilot tol / 页面输入框",
      _d3.cfg["jump_lead"] == 22.0
      and navdebug._clamp_cfg(dict(_base, jump_lead=999))["jump_lead"] == 80.0
      and navdebug._clamp_cfg(dict(_base, jump_lead=-5))["jump_lead"] == 0.0
      and 'tol={"walk_lead": self.cfg["walk_lead"],' in _nd
      and '"jump_lead": self.cfg["jump_lead"]' in _nd
      and b'id="jumplead"' in _dh2
      and "跳跃空中提前松方向量".encode("utf-8") in _dh2)

check("jump_align 起跳预对齐全链路：cfg 默认 10 / 夹紧 0~60 / 两处 Pilot tol / "
      "config floats / 状态条 ALI / 页面输入框 / 跳板接近步收紧",
      _d3.cfg["jump_align"] == 10.0
      and navdebug._clamp_cfg(dict(_base, jump_align=999))["jump_align"] == 60.0
      and navdebug._clamp_cfg(dict(_base, jump_align=-5))["jump_align"] == 0.0
      and '"jump_align"' in _nd.split("CFG_FLOATS = ")[1].split(")")[0]
      and _nd.count('"jump_align": self.cfg["jump_align"]') == 2
      and '"jump_align"' in _nd.split("floats = ")[1].split(")")[0]
      and "ALI:" in _nd
      and b'id="jumpalign"' in _dh2
      and "jump_align: num('jumpalign', 'jump_align', 10)" in _dh2.decode("utf-8")
      and "起跳前预对齐".encode("utf-8") in _dh2
      and 'bool(st.get("to_jump"))' in _np)

check("edge_slow 边缘降速全链路：cfg 默认 60 / 夹紧 0~200 / 两处 Pilot tol / "
      "config floats / 状态条 ES / 页面输入框 / 规划器 step 标注边缘 / "
      "跳板前单独成段",
      _d3.cfg["edge_slow"] == 60.0
      and navdebug._clamp_cfg(dict(_base, edge_slow=999))["edge_slow"] == 200.0
      and navdebug._clamp_cfg(dict(_base, edge_slow=-5))["edge_slow"] == 0.0
      and '"edge_slow"' in _nd.split("CFG_FLOATS = ")[1].split(")")[0]
      and _nd.count('"edge_slow": self.cfg["edge_slow"]') == 2
      and '"edge_slow"' in _nd.split("floats = ")[1].split(")")[0]
      and "ES:" in _nd
      and 'st["edge_lo"] = ' in _ng and 'st["to_jump"] = ' in _ng
      and "跳板前最后一个 walk 单独成段" in _nd
      and b'id="edgeslow"' in _dh2
      and "edge_slow: num('edgeslow', 'edge_slow', 60)" in _dh2.decode("utf-8")
      and "边缘降速微调区".encode("utf-8") in _dh2
      and "_slow_keys" in _np and "EDGE_TAP" in _np)

check("takeoff_inset 起跳安全余量全链路：cfg 默认 12 / 夹紧 0~60 / 建图三处透传 / "
      "重建 keys+floats / 状态条 TI / 页面输入框 / 规划器 step 标注 / "
      "危险贴边跳禁止快续 / CLI / go_top.bat",
      _d3.cfg["takeoff_inset"] == 12.0
      and navdebug._clamp_cfg(dict(_base, takeoff_inset=999))["takeoff_inset"] == 60.0
      and navdebug._clamp_cfg(dict(_base, takeoff_inset=-5))["takeoff_inset"] == 0.0
      and '"takeoff_inset"' in _nd.split("CFG_FLOATS = ")[1].split(")")[0]
      and '"takeoff_inset"' in _nd.split("floats = ")[1].split(")")[0]
      and 'takeoff_inset=self.cfg["takeoff_inset"]' in _nd
      and 'takeoff_inset=dbg.cfg["takeoff_inset"]' in _nd
      and "takeoff_inset=self.graph.takeoff_inset" in _nd
      and "TI:" in _nd and "tinset=" in _nd
      and "danger_jump" in _nd and "贴边起跳：松键等" in _nd
      and 'st["takeoff_inset"] = ' in _ng
      and 'st["takeoff_edge"] = ' in _ng
      and "TAKEOFF_EDGE_COST" in _ng and "_takeoff_penalty" in _ng
      and b'id="takeoffinset"' in _dh2
      and "takeoff_inset: num('takeoffinset', 'takeoff_inset', 12)" in _dh2.decode("utf-8")
      and "起跳安全余量".encode("utf-8") in _dh2
      and "--takeoff-inset" in _na
      and '"takeoff_inset": getattr' in _na
      and "--takeoff-inset 12" in (ROOT / "scripts" / "go_top.bat").read_text(encoding="utf-8"))

check("jump_up_dx 斜跳上限全链路：默认 58 / 夹紧 ≤jump_up / 建图两处透传 / "
      "OUT OF REACH 分跳法 / 页面输入框与 DXUP 刻度",
      _d3.cfg["jump_up_dx"] == 58.0
      and navdebug._clamp_cfg(dict(_base, jump_up_dx=999))["jump_up_dx"] == 78.0
      and navdebug._clamp_cfg(dict(_base, jump_up_dx=-5))["jump_up_dx"] == 10.0
      and 'jump_up_dx=self.cfg["jump_up_dx"]' in _nd
      and 'jump_up_dx=dbg.cfg["jump_up_dx"]' in _nd
      and "jump_up_for(ddx" in _nd and "DXUP" in _nd
      and b'id="jumpupdx"' in _dh2
      and "DXUP".encode("utf-8") in _dh2
      and "斜跳峰值必然更低".encode("utf-8") in _dh2)

check("rope_anchor 绳梯锚点：页面默认开 / 建图两处透传 / 重建 keys 含它",
      _d3.cfg["rope_anchor"] is True
      and _nd.count('rope_anchor=self.cfg["rope_anchor"]') == 1
      and 'rope_anchor=dbg.cfg["rope_anchor"]' in _nd
      and '"rope_anchor", "drop_dx", "drop_through",'
      in _nd.split("keys = ")[1].split("old = ")[0]
      and b'id="ropeanchor"' in _dh2
      and "绳梯锚点".encode("utf-8") in _dh2)

check("rope_jump_dx 斜跳上绳全链路：默认 100 / 夹紧 0..160 / 建图+Pilot tol 透传 / "
      "重建 keys 含它 / 页面输入框与说明 / CLI 接线",
      _d3.cfg["rope_jump_dx"] == 100.0
      and navdebug._clamp_cfg(dict(_base, rope_jump_dx=999))["rope_jump_dx"] == 160.0
      and navdebug._clamp_cfg(dict(_base, rope_jump_dx=-5))["rope_jump_dx"] == 0.0
      and 'rope_jump_dx=self.cfg["rope_jump_dx"]' in _nd
      and 'rope_jump_dx=dbg.cfg["rope_jump_dx"]' in _nd
      and _nd.count('"rope_jump_dx": self.cfg["rope_jump_dx"]') == 2
      and '"rope_jump_dx"' in _nd.split("keys = ")[1].split("old = ")[0]
      and b'id="ropejumpdx"' in _dh2
      and "斜跳上绳".encode("utf-8") in _dh2
      and all(x in _na for x in ("--rope-jump-dx", "rope_jump_dx=args.rope_jump_dx",
                                 '"rope_jump_dx": getattr'))
      and "rope_jump_dx" in _ng and "ROPE_JUMP_COST" in _ng
      and "rope_jump_dx" in _np and "_rope_jump_grab" in _np)
check("绳底近距后退接线：4~16px 退出去斜跳（差几像素硬抓必失败）+ "
      "补跳空中推方向放宽到 ROPE_GRAB_X",
      "ROPE_GRAB_X" in _np
      and "_dir_key(-delta)" in _np
      and "backoff" in _np
      and "ROPE_ALIGN_X < ad <= self.rope_jump_dx" in _np
      and "ROPE_GRAB_X < ad <= ROPE_ALIGN_X" in _np
      and "abs(rx - x) > ROPE_GRAB_X" in _np)
check("walk 微调步接线：Δ步 ≤ ARRIVE_X+walk_lead 用紧容差 WALK_NUDGE_EPS "
      "真的走过去（锚点对齐步不再原地虚报到达）",
      "WALK_NUDGE_EPS" in _np
      and "WALK_NUDGE_CROSS" in _np
      and "nudge = abs(dx) <= ARRIVE_X + self.walk_lead" in _np
      and '(" N" if nudge else "")' in _np)
check("下落漂移/下穿全链路：默认 90/开 / 夹紧 / drop_dx_limit / 建图透传 / "
      "重建 keys 含它 / 页面输入框与说明 / CLI 接线",
      _d3.cfg["drop_dx"] == 90.0 and _d3.cfg["drop_through"] is True
      and navdebug._clamp_cfg(dict(_base, drop_dx=999))["drop_dx"] == 400.0
      and navdebug._clamp_cfg(dict(_base, drop_dx=-5))["drop_dx"] == 0.0
      and "def drop_dx_limit" in _ng and "DROP_THRU_DX" in _ng
      and "drop_dx=(self.cfg[\"drop_dx\"] or None)" in _nd
      and 'drop_through=self.cfg["drop_through"]' in _nd
      and 'drop_dx=(dbg.cfg["drop_dx"] or None)' in _nd
      and '"drop_dx", "drop_through",'
      in _nd.split("keys = ")[1].split("old = ")[0]
      and b'id="dropdx"' in _dh2 and b'id="ropethru"' in _dh2
      and "下落漂移".encode("utf-8") in _dh2
      and "下穿软平台".encode("utf-8") in _dh2
      and all(x in _na for x in ("--drop-dx", "drop_dx=args.drop_dx",
                                 "drop_through=args.drop_through",
                                 '"drop_dx": getattr')))

# ---- 点图选目标 / 自动寻路到目标 ----------------------------------------
check("点图选目标 / 自动寻路端点与前端接线全齐",
      "/api/navdbg/goal" in _nd and "/api/navdbg/auto" in _nd
      and "/api/navdbg/goal_top" in _nd
      and "_continue_auto" in _nd and "_replan_locked" in _nd
      and "to_world(x * k, y * k)" in _nd
      and "GOAL" in _nd and "_frame_w" in _nd
      and b'id="btnAuto"' in _dh2 and b'id="btnTop"' in _dh2
      and b'id="goallbl"' in _dh2
      and b"$('shot').onclick" in _dh2
      and "点图选目标".encode("utf-8") in _dh2)
check("手动单步/急停会取消自动寻路（卡住也不续跑）",
      "dbg.auto_run = False     # 手动单步：取消自动模式" in _nd
      and "dbg.auto_run = False\n        dbg._auto_next = False" in _nd
      and 'self._auto_next = (self.auto_run\n                                           and res["state"] != "stuck")' in _nd)
_da = navdebug.NavDebugger()
_da.nav = navdebug.dbg.nav
_da.graph = navdebug.dbg.graph
_da.ov = navdebug.dbg.ov
_da.cfg["input"] = "none"
_da.sender, _da.release, _da.sender_desc, _ = _da._make_sender()
_da.steps = [{"action": "walk", "from": [100.0, 200.0], "to": [160.0, 200.0],
              "dx": 60.0, "dy": 0.0, "dir": 1}]
_da.step_i = 0
_da._continue_auto((100.0, 200.0))
check("自动续跑：直接进入 running、pilot 带计划、日志记「自动 #」",
      _da.mode == "running" and _da.pilot is not None
      and any("自动 #" in m for m in _da.log), list(_da.log)[-2:])
_da._halt("")
_da.auto_run = False

# ---- 步间校对 / 爬绳代价 / 路线代价构成 ----------------------------------
check("climb_cost 与 step_gap 默认值与夹紧范围",
      _d3.cfg["climb_cost"] == 1.9 and _d3.cfg["step_gap"] == 0.45
      and navdebug._clamp_cfg(dict(_base, climb_cost=99))["climb_cost"] == 4.0
      and navdebug._clamp_cfg(dict(_base, climb_cost=-1))["climb_cost"] == 0.1
      and navdebug._clamp_cfg(dict(_base, step_gap=99))["step_gap"] == 3.0
      and navdebug._clamp_cfg(dict(_base, step_gap=-1))["step_gap"] == 0.0)
check("climb_cost 全链路：ensure 建图 / config 重建图 / 页面输入框",
      'climb_cost=self.cfg["climb_cost"]' in _nd
      and 'climb_cost=dbg.cfg["climb_cost"]' in _nd
      and '"climb_cost"' in _nd.split("async def config")[-1]
      and b'id="climbcost"' in _dh2)
check("步间校对：settling 状态、稳定帧、从实际坐标重规划、页面显示",
      'self.mode = "settling"' in _nd
      and "SETTLE_FRAMES" in _nd and "SETTLE_EPS" in _nd
      and "self._replan_locked(feet)" in _nd
      and "校对完成" in _nd and '"settle":' in _nd
      and b'id="stepgap"' in _dh2
      and "步间校对".encode("utf-8") in _dh2
      and "校对中".encode("utf-8") in _dh2)
check("路线代价构成：state 暴露 route、页面显示走/跳/爬/落",
      '"route": self.route' in _nd
      and "_route_breakdown" in _nd
      and b"rt.counts.walk" in _dh2
      and "代价构成".encode("utf-8") in _dh2
      and "climb_cost 调小".encode("utf-8") in _dh2)
_dr = navdebug.NavDebugger()
_dr.graph = _g2
_rids, _racts, _ = _g2.path((1359.0, 1726.0), _g2.top_goal())
_rb = _dr._route_breakdown(_rids, _racts)
check("路线代价构成真的算出来（步数/像素/代价/climb_cost）",
      _rb["counts"]["walk"] > 0 and _rb["px"]["walk"] > 0
      and _rb["cost"]["walk"] > 0
      and _rb["climb_cost"] == _g2.climb_cost == 1.9
      and sum(_rb["counts"].values()) == len(_racts), _rb["counts"])

# 真跑一次步间校对状态机：绝不允许「完成即续跑」回潮
class _FakeNav:
    def __init__(self, md):
        self.md = md
        self.pw = [1359.0, 1691.0]

    def update(self, frame):
        return {"player_world": tuple(self.pw), "mini": {}, "plate": {},
                "nameplate": {}, "cam": {}, "visible": {}, "mode": "plate",
                "ms": 0.0, "consistent": True}


_ds = navdebug.NavDebugger()
_ds.nav = _FakeNav(_md)
_ds.graph = NavGraph(_md, jump_up=78, jump_dx=105,
                     jump_min_up=30, land_inset=20)
navdebug.wincap.is_foreground = lambda h: True   # 覆盖前面用例的 patch
_ds.ov = type("Ov", (), {
    "_p": lambda s, wx, wy: (int(wx), int(wy)),
    "loc": type("L", (), {"set_M": lambda s, M: None,
                          "to_world": lambda s, x, y: (x, y)})(),
    "draw": lambda s, f, **kw: f})()
_ds.hwnd, _ds.stab, _ds.ensure = 1, None, lambda: True
_ds.goal = _ds.graph.top_goal()
_ds.grabber = type("G", (), {
    "snapshot": lambda s: np.zeros((40, 80, 3), np.uint8)})()
_ds._encode = lambda out, **kw: b"JPG"
_ds.cfg.update(show_frame=False, show_annot=False, input="none", step_gap=0.0)
_ds.info = {"feet": [1359.0, 1726.0]}
_ds._auto_plan_done = True
_ds.sender = lambda n, down: None
_ds.release = lambda: None
_ds.auto_run = True
_ds.last_beat = time.monotonic()
_ds.pilot = type("P", (), {
    "tick": lambda s, feet, dt: {"state": "step_done", "keys": [],
                                 "pos": list(feet)},
    "release_all": lambda s: None})()
_ds.steps = [{"action": "walk", "from": [1359, 1726],
              "to": [1399, 1726], "dx": 40, "dy": 0, "dir": 1}]
_ds.step_i, _ds.mode, _ds.cost = 0, "running", 1.0
_ds._tick(0.05)
check("自动寻路步完成后先进入 settling（不再完成即续跑）",
      _ds.mode == "settling", _ds.mode)
for _i in range(6):
    _ds.nav.pw[0] = 1359.0 + _i * 50
    _ds._tick(0.05)
check("坐标还在跳时绝不停校对、稳定帧清零",
      _ds.mode == "settling" and _ds.settle_stable == 0,
      (_ds.mode, _ds.settle_stable))
import time as _time                                            # noqa: E402
_time.sleep(0.02)
for _i in range(6):
    _ds.nav.pw[0] = 1359.0
    _ds._tick(0.05)
check("站稳后从实际坐标重规划再续跑（延迟不累积）",
      _ds.mode == "running" and len(_ds.steps) > 1,
      (_ds.mode, len(_ds.steps)))

# 走路链快续：平地 walk→walk 同向且没走偏 → 不进校对直接续下一步。
# 没有它，52 步小碎步路线会耗近 30 秒在每步 0.45s 的校对上（用户实测）。
_ds2 = navdebug.NavDebugger()
_ds2.nav = _FakeNav(_md)
_ds2.nav.pw = [1399.0, 1630.0]          # feet = pw + anchor_dy(96) = (1399,1726)
_ds2.graph = _ds.graph
_ds2.ov = _ds.ov
_ds2.hwnd, _ds2.stab, _ds2.ensure = 1, None, lambda: True
_ds2.goal = _ds.graph.top_goal()
_ds2.grabber = _ds.grabber
_ds2._encode = lambda out, **kw: b"JPG"
_ds2.cfg.update(show_frame=False, show_annot=False, input="none", step_gap=0.45,
                anchor_dy=96.0, walk_lead=0.0, jump_lead=22.0)
_ds2.info = {"feet": [1399.0, 1726.0]}
_ds2._auto_plan_done = True
_ds2.sender = lambda n, down: None
_ds2.release = lambda: None
_ds2.auto_run = True
_ds2.last_beat = time.monotonic()
_ds2.pilot = type("P", (), {
    "tick": lambda s, feet, dt: {"state": "step_done", "keys": [],
                                 "pos": list(feet)},
    "release_all": lambda s: None})()
_ds2.steps = [{"action": "walk", "from": [1359, 1726], "to": [1399, 1726],
               "dx": 40, "dy": 0, "dir": 1},
              {"action": "walk", "from": [1399, 1726], "to": [1439, 1726],
               "dx": 40, "dy": 0, "dir": 1}]
_ds2.step_i, _ds2.mode, _ds2.cost = 0, "running", 1.0
_ds2._tick(0.05)
check("走路链（walk→walk 同向没走偏）不停顿直接续下一步",
      _ds2.mode == "running" and _ds2.step_i == 1
      and _ds2.mode != "settling",
      (_ds2.mode, _ds2.step_i))

# 走偏了（离下一步起点 >14px）必须仍然进校对 —— 快续只给没走偏的平地链
_ds2.nav.pw = [1399.0 + 40.0, 1630.0]   # feet 偏 40px
_ds2.steps = [{"action": "walk", "from": [1359, 1726], "to": [1399, 1726],
               "dx": 40, "dy": 0, "dir": 1},
              {"action": "walk", "from": [1399, 1726], "to": [1439, 1726],
               "dx": 40, "dy": 0, "dir": 1}]
_ds2.step_i, _ds2.mode = 0, "running"
_ds2._tick(0.05)
check("走路链走偏 >14px 仍进步间校对（快续不放走偏的行）",
      _ds2.mode == "settling" and _ds2.step_i == 1, (_ds2.mode, _ds2.step_i))

check("快续（走路链 + 微步衔接）+ 滑窗抖动判定都已接线（源码 + 页面文案）",
      "WALK_CHAIN_DEV" in _nd and "CHAIN_ANY_DEV" in _nd
      and "快续：离下一步起点" in _nd
      and "_settle_hist" in _nd
      and "抖动".encode("utf-8") in _dh2
      and "直接续跑不停顿".encode("utf-8") in _dh2)

# 来回振荡修复（真机 2026-11-21 实测：人物在两个目的点之间来回踏步不前进）。
# 根因：每步校对都整条 A*，起点吸附随定位偏差在相邻节点间摆动 → A* 在两条
# 代价接近的路线间来回翻转，每步方向反转；且旧快续用含 y 的欧氏距离，
# feet 与节点的 30px 纵向系统偏差让它永远 >14 → 快续从不触发，每步必重规划。
check("快续/沿用距离只看 x（y 是定位系统偏差，不算走偏）",
      "WALK_CHAIN_Y_DEV" in _nd
      and 'abs(feet[0] - nxt["from"][0])' in _nd
      and "math.hypot(feet[0] - nxt" not in _nd)
check("步间校对后沿用旧路线改为任意动作（_plan_reusable：微步桥接+DROP "
      "若每次重规划会活锁，DROP 永远排不到）",
      "WALK_REUSE_X" in _nd and "REUSE_X_OTHER" in _nd
      and "路线沿用" in _nd
      and "_plan_reusable(feet, nxt)" in _nd
      and 'nxt["action"] == "walk"' in _nd)
check("振荡防护：方向交替+无净推进 → 自动停机并提示（源码接线）",
      "_oscillating" in _nd and "OSC_NET_DX" in _nd
      and "_replan_hist.clear()" in _nd
      and "来回翻转".encode("utf-8") in _dh2)
check("微步活锁防护：重规划反复生成零作用微步 → 停机提示（源码接线）",
      "_same_replans" in _nd and "SAME_REPLAN_LIMIT" in _nd
      and "_same_replans = 0" in _nd
      and "微步活锁".encode("utf-8") in _dh2)

# 振荡判定行为级测试：直接喂重规划历史
_ds3 = navdebug.NavDebugger()
_ds3.auto_run = True
for _x, _s in ((100.0, 1), (105.0, -1), (98.0, 1), (103.0, -1)):
    _ds3._replan_hist.append((_x, _s))
check("振荡判定：第0步方向 +−+− 且净位移 <150px → 判振荡",
      _ds3._oscillating(), list(_ds3._replan_hist))
_ds3._replan_hist.clear()
for _x, _s in ((0.0, 1), (60.0, -1), (120.0, 1), (180.0, -1)):
    _ds3._replan_hist.append((_x, _s))
check("方向交替但净推进 ≥150px（正常绕路）不误判振荡",
      not _ds3._oscillating())
_ds3._replan_hist.clear()
for _x, _s in ((100.0, 1), (140.0, 1), (180.0, 1), (220.0, 1)):
    _ds3._replan_hist.append((_x, _s))
check("同方向连续重规划（正常推进）不判振荡",
      not _ds3._oscillating())

# 微步活锁（真机 2026-11-21：微型桥接 walk(Δ2,1) 一帧就「完成」→ 校对 →
# 重规划吸附回同一节点又生成同一微步 → 后面的 DROP 永远排不到，REJ 空转）。
# 三层防护：① 微步衔接快续（离下一步起点 ≤12px 任意动作直接续）；
# ② 校对后 _plan_reusable 任意动作沿用旧计划；③ 重规划反复生成
# 「人物已站在其终点上」的零作用微步 → 停机提示。
_dlk = navdebug.NavDebugger()
_dlk.auto_run = True
_drop = {"action": "drop", "from": [1083.0, 1207.0], "to": [1172.0, 1259.0],
         "dx": 89.0, "dy": 52.0, "dir": 1}
check("沿用判定：feet 贴近 DROP 起点（1px）→ 沿用旧计划不重规划",
      _dlk._plan_reusable((1082.4, 1206.2), _drop))
check("沿用判定：feet 离 DROP 起点 30px → 不沿用（动作起点要贴，走重规划）",
      not _dlk._plan_reusable((1053.0, 1206.2), _drop))
check("沿用判定：walk 下一步 44px 仍可沿用（walk 容差宽）",
      _dlk._plan_reusable((1129.0, 1259.0),
                          {"action": "walk", "from": [1172.0, 1259.0],
                           "to": [1208.0, 1259.0], "dx": 36.0, "dy": 0.0,
                           "dir": 1}))
check("沿用判定：没有下一步 → 不沿用（该重规划或到站停机）",
      not _dlk._plan_reusable((1082.4, 1206.2), None))

# ---- 卡住/跑偏自动纠错（真机 2026-11-21：跳抓绳失败掉回原地就死等人工）----
# 根治：卡住 / 落点大幅跑偏不再停机，等坐标站稳后从实际位置重规划续跑；
# 只有相对上次纠错起点无净推进、连续 STUCK_RECOVER_MAX 次才真正停机。
_dr1 = navdebug.NavDebugger()
_dr1.auto_run = True
check("纠错守门：首次卡住放行自动纠错",
      _dr1._stuck_recover_ok((833.0, 1665.0)) and _dr1._stuck_streak == 1)
check("纠错守门：原地反复卡住累计 ≤3 次都放行重试",
      all(_dr1._stuck_recover_ok((833.0, 1665.0)) for _ in range(2))
      and _dr1._stuck_streak == 3)
check("纠错守门：第 4 次原地卡住 → 放弃纠错停机 + err 排查提示",
      not _dr1._stuck_recover_ok((834.0, 1664.0))
      and _dr1.auto_run is False and "自动纠错" in _dr1.err)
_dr2 = navdebug.NavDebugger()
_dr2.auto_run = True
_dr2._stuck_recover_ok((833.0, 1665.0))
_dr2._stuck_recover_ok((840.0, 1670.0))
check("纠错守门：距上次纠错起点位移 >40px = 有推进，计数清零重试",
      _dr2._stuck_recover_ok((900.0, 1700.0))
      and _dr2._stuck_streak == 1 and _dr2._stuck_anchor == (900.0, 1700.0))
check("自动纠错全链路接线：stuck 恢复 / 落点偏差记账 / 复位 / 启动清零",
      "STUCK_RECOVER_MAX" in _nd and "STUCK_PROGRESS_DX" in _nd
      and "STEP_DEVIATION_MAX" in _nd
      and 'in ("jump", "climb", "drop")' in _nd
      and "_stuck_recover_ok" in _nd and "_recover_reset" in _nd
      and 'was_auto and self._stuck_recover_ok(feet)' in _nd
      and "dbg._recover_reset()" in _nd)

# ---- jump 执行前可及性闸门（真机 2026-11-21：落点偏差让贴线跳必失败还硬跳）----
# 规划器从规划起点连边可行，人物走完上一步站偏几像素后 LIM 就不够了；
# _continue_auto 执行 jump 前从实际 feet 复核，不可及 → 重规划找可行起跳点。
from nav.navgraph import jump_dx_limit as _jdl                      # noqa: E402
_djr = navdebug.NavDebugger()
_djr.cfg.update({"jump_up": 76.0, "jump_up_dx": 66.0,
                 "jump_dx": 82.0, "jump_min_up": 20.0})
_lim46 = _jdl(-46.0, 66.0, 82.0, 20.0, dx=-80.0)    # dy=-46 斜跳的最大 |dx|
_need = _djr._jump_reach((980.0, 1666.0),
                         {"action": "jump", "to": (900.0, 1620.0)})
check("jump 闸门：明显不可及（|dx| 超出 LIM+裕量）→ 拦下",
      _lim46 > 0 and _need is not None
      and abs(_need[0] + 80.0) < 1e-6 and abs(_need[1] + 46.0) < 1e-6
      and abs(_need[2] - _lim46) < 1e-6)
check("jump 闸门：可及 → 放行不误杀",
      _djr._jump_reach((965.0, 1666.0),
                       {"action": "jump", "to": (900.0, 1620.0)}) is None)
check("jump 闸门：贴线跳（超出 LIM 但在裕量内）→ 仍交给 Pilot 去试",
      _djr._jump_reach((975.0, 1666.0),
                       {"action": "jump", "to": (900.0, 1620.0)}) is None)
check("jump 闸门全链路接线：_continue_auto 拦下重规划 + 守门停机提示 + 单步提醒",
      "self._jump_reach(feet, st)" in _nd
      and "当前步 JUMP 从实际站位不可及" in _nd
      and "jump 不可及" in _nd
      and "把 jump_dx 调大" in _nd
      and "仍按你的要求执行" in _nd)

# ---- 贴极限垂直跳横向容差 + 微步快续回退（真机 2026-11-21 死循环复盘）----
# feet=(2414.3,1683.9) 距锚点 2423 差 8.7px，dy=-78.9 比 jump_up=78 大
# 0.9px 纯定位噪声；旧逻辑 lim 钳 0 + 快续收紧 4px → 补位 walk Δ8px
# （<到达阈值 24px）原地结束 → 闸门判超裕量 → 重规划死循环（REJ:13）。
# 修法：垂直跳钳回 VERTICAL_JUMP_DX 横向容差、快续恢复 12px。
_djn = navdebug.NavDebugger()
_djn.cfg.update({"jump_up": 78.0, "jump_up_dx": 69.0,
                 "jump_dx": 104.0, "jump_min_up": 30.0})
_djst = {"action": "jump", "from": (2423.0, 1681.7),
         "to": (2423.0, 1605.0)}
check("贴极限垂直跳带 8.7px 横偏：闸门放行（不再因 lim=0 判超裕量重规划）",
      _djn._jump_reach((2414.3, 1683.9), _djst) is None
      and navdebug._noise_vert_lim(-1.0, 8.7, -78.9, 78.0) == 12.0)
check("噪声钳位只给垂直跳：斜跳 |dx|>12 不钳、仍拦下",
      navdebug._noise_vert_lim(-1.0, 15.0, -78.9, 69.0) == -1.0
      and _djn._jump_reach((2408.0, 1683.9), _djst) is not None)
check("闸门/诊断/画面标注三处共用 _noise_vert_lim（不再各写一份 lim=0）",
      _nd.count("lim = _noise_vert_lim(") == 3
      and "def _noise_vert_lim(" in _nd
      and "lim = 0.0" not in _nd)
check("微步快续回退：jump 恢复 12px 快续（删掉 JUMP_ALIGN_DEV 收紧分支）",
      "JUMP_ALIGN_DEV" not in _nd
      and "dev <= CHAIN_ANY_DEV" in _nd
      and 'if nxt["action"] == "jump"' not in _nd)

# ---- reach 诊断：state 常驻暴露「为什么标红」的数字（用户问怎么看错误）----
_djr.steps = [{"action": "jump", "from": (1000.0, 1666.0),
               "to": (900.0, 1620.0)}]
_djr.step_i = 0
_djr.info = {"feet": [980.0, 1666.0]}          # ddx=-80 → 超裕量 beyond
_rc = _djr._cur_reach()
check("reach 诊断：beyond 时给出 dx/dy/lim/margin 全套数字",
      _rc is not None and _rc["beyond"] is True and _rc["tight"] is False
      and abs(_rc["dx"] + 80.0) < 0.11 and abs(_rc["dy"] + 46.0) < 0.11
      and _rc["lim"] is not None and abs(_rc["lim"] - _lim46) < 0.11
      and abs(_rc["margin"] - (_lim46 - 80.0)) < 0.11)
_djr.info = {"feet": [975.0, 1666.0]}          # ddx=-75 → 贴线 tight
_rc2 = _djr._cur_reach()
check("reach 诊断：贴线 tight=True / 可跳两者皆 False / 非 jump 与无定位为 None",
      _rc2["tight"] is True and _rc2["beyond"] is False
      and _rc2["margin"] is not None and _rc2["margin"] < 0.0
      and _djr.info.__setitem__("feet", [965.0, 1666.0]) is None
      and _djr._cur_reach()["tight"] is False
      and _djr._cur_reach()["beyond"] is False
      and _djr.steps.__setitem__(0, {"action": "walk",
                                     "from": (0, 0), "to": (10, 0)}) is None
      and _djr._cur_reach() is None
      and _djr.steps.__setitem__(0, {"action": "jump",
                                     "from": (0, 0), "to": (10, 0)}) is None
      and _djr.info.__setitem__("feet", None) is None
      and _djr._cur_reach() is None)
check("reach 接线：state() 暴露 reach / 画面分档 TIGHT+余量 M= / 页面常驻诊断条",
      '"reach": self._cur_reach()' in _nd
      and "TIGHT " in _nd and "OUT OF REACH " in _nd
      and "M={need[2] - abs(need[0]):+.0f}" in _nd
      and b'id="reach"' in _dh2
      and "贴线跳：仍会尝试".encode("utf-8") in _dh2
      and "执行前闸门会自动从当前位置重规划".encode("utf-8") in _dh2)

# ---- 连续巡航 + 在线测速（step_len 与执行步长解耦）-----------------------
check("cruise / speed_brake 默认值与夹紧范围",
      _d3.cfg["cruise"] is True and _d3.cfg["speed_brake"] == 0.10
      and navdebug._clamp_cfg(dict(_base, speed_brake=99))["speed_brake"] == 0.30
      and navdebug._clamp_cfg(dict(_base, speed_brake=-1))["speed_brake"] == 0.0)
check("连续巡航接线：_cruise_span / Pilot tol cruise / 段内 step_done 不 halt",
      "_cruise_span" in _nd
      and '"cruise": self._cruise_active' in _nd
      and '"speed_brake": self.cfg["speed_brake"]' in _nd
      and 'state == "step_done" and self._cruise_active' in _nd
      and "巡航段内部换步" in _nd
      and "self.cruise" in _np and "_track_speed" in _np)
check("cruise/speed_brake 是执行层参数：改了不重建导航图（不进 keys）",
      '"cruise"' not in _nd.split("keys = ")[1].split("old = ")[0]
      and '"speed_brake"' not in _nd.split("keys = ")[1].split("old = ")[0]
      and '"speed_brake"' in _nd.split("floats = ")[1].split("for k in")[0])
check("在线测速全链路：Pilot 测速刹车 / driver tol / CLI / report / 页面显示",
      "SPEED_WINDOW" in _np and "SPEED_MAX" in _np
      and "self.speed * self.brake_lag" in _np
      and '"speed_brake": speed_brake' in _drv
      and '"cruise": bool(cruise)' in _drv
      and all(x in _na for x in ("--speed-brake", "--cruise",
                                 "speed_brake=getattr", "cruise=getattr",
                                 '"speed_brake": getattr'))
      and "--cruise --speed-brake 0.10" in _gb
      and b'id="cruise"' in _dh2 and b'id="speedbrake"' in _dh2
      and b'id="speedlbl"' in _dh2
      and "实测速度".encode("utf-8") in _dh2
      and "连续巡航".encode("utf-8") in _dh2)
check("step_len 降级为内部网格密度（页面/图/CLI 不再说标定一格）",
      "内部网格密度".encode("utf-8") in _dh2
      and "A* 内部网格密度" in _ng
      and "不是「真机走一格多长」的标定项" in _ng
      and "不是「真机走一格多长」的标定项" in _na
      and "旧称「一格标定长度」".encode("utf-8") in _dh2)


def _wstep(d):
    return {"action": "walk", "from": [1000, 1900], "to": [1040, 1900],
            "dx": 40, "dy": 0, "dir": d}


def _jstep():
    return {"action": "jump", "from": [1120, 1900], "to": [1160, 1830],
            "dx": 40, "dy": -70, "dir": 1}


_dcr = navdebug.NavDebugger()
_dcr.steps = [_wstep(1), _wstep(1), _wstep(1), _jstep(),
              _wstep(-1), _wstep(-1)]
check("巡航段：连续同向 walk 合并，跳板前最后一个 walk 单独成段（速度归零再微调）",
      _dcr._cruise_span(0) == 2)
check("巡航段：非 walk 单步 / 反向段独立成段",
      _dcr._cruise_span(3) == 4 and _dcr._cruise_span(4) == 6)
_dcr.steps[4]["dir"] = 0
check("巡航段：dir=0 接缝不合并", _dcr._cruise_span(4) == 5)
_dcr.steps[4]["dir"] = -1
_dcr.auto_run = True
_dcr.cfg["cruise"] = True
_dcr.sender = lambda n, d: None
_dcr.release = lambda: None
_dcr.step_i = 0
_dcr._continue_auto((1000.0, 1900.0))
check("cruise 开：整段一次交给 Pilot（跳板前最后一步拆出单独执行）",
      _dcr._cruise_active and _dcr._cruise_n == 2
      and len(_dcr.pilot.plan) == 2, _dcr._cruise_n)
_dcr.cfg["cruise"] = False
_dcr._continue_auto((1000.0, 1900.0))
check("cruise 关：一键回退为一次一步（旧行为）",
      not _dcr._cruise_active and _dcr._cruise_n == 1
      and len(_dcr.pilot.plan) == 1)

# 段内 step_done 不松键不停顿、段末一次推进整段步数
_dcru = navdebug.NavDebugger()
_dcru.nav = _FakeNav(_md)
_dcru.graph = _ds.graph
_dcru.ov = _ds.ov
_dcru.hwnd, _dcru.stab, _dcru.ensure = 1, None, lambda: True
_dcru.goal = _ds.graph.top_goal()
_dcru.grabber = _ds.grabber
_dcru._encode = lambda out, **kw: b"JPG"
_dcru.cfg.update(show_frame=False, show_annot=False, input="none", step_gap=0.0)
_dcru.info = {"feet": [1359.0, 1726.0]}
_dcru._auto_plan_done = True
_dcru.sender = lambda n, d: None
_dcru.release = lambda: None
_dcru.auto_run = True
_dcru.last_beat = time.monotonic()
_dcru.steps = [_wstep(1), _wstep(1), _wstep(1), _jstep()]
_dcru.step_i, _dcru.mode, _dcru.cost = 0, "running", 1.0
_dcru._cruise_active, _dcru._cruise_start, _dcru._cruise_n = True, 0, 3
_dcru.pilot = type("P", (), {
    "i": 2, "speed": 180.0,
    "tick": lambda s, feet, dt: {"state": "step_done", "keys": [],
                                 "pos": list(feet)},
    "release_all": lambda s: None})()
_dcru._tick(0.05)
check("巡航段内 step_done：不 halt 不 settling、索引按 pilot.i 推进、显示实测速度",
      _dcru.mode == "running" and _dcru.step_i == 2
      and _dcru._cruise_active and _dcru.info.get("speed") == 180.0,
      (_dcru.mode, _dcru.step_i, _dcru.info.get("speed")))
_dcru._cruise_active, _dcru._cruise_start, _dcru._cruise_n = True, 0, 3
_dcru.mode = "running"
_dcru.pilot = type("P", (), {
    "i": 3, "speed": 180.0,
    "tick": lambda s, feet, dt: {"state": "plan_done", "keys": [],
                                 "pos": list(feet)},
    "release_all": lambda s: None})()
_dcru._tick(0.05)
check("巡航段末 plan_done：一次推进整段步数（不是只 +1）",
      _dcru.step_i == 3 and not _dcru._cruise_active,
      (_dcru.step_i, _dcru._cruise_active))
post("/api/navdbg/config", {"cruise": False, "speed_brake": 0.15})
_cc = _json.loads(_cf.read_text("utf-8"))
check("config 接受 cruise/speed_brake 并落盘（重启不丢、可一键回退）",
      _cc["cruise"] is False and _cc["speed_brake"] == 0.15
      and navdebug.NavDebugger().cfg["cruise"] is False, _cc)
post("/api/navdbg/config", {"cruise": True, "speed_brake": 0.10})

# ---- S11 自动校准器：从 track.jsonl 反推物理参数（纯合成轨迹，不依赖真机文件）----
import tempfile as _tempfile                                # noqa: E402
sys.path.insert(0, str(ROOT))
import tools.nav_calibrate as _cal                          # noqa: E402


def _mkjump(t0, y0, x0, peak, land_y, land_x, diag):
    """合成一次抛物线跳跃：起跳脉冲 → 上升 5 帧 → 下降 5 帧 → 落地站稳 3 帧。"""
    rs = [{"t": t0, "action": "jump", "feet": [x0, y0],
           "keys": ["jump"] + (["left"] if diag else [])}]
    for i in range(1, 6):
        rs.append({"t": t0 + .05 * i, "action": "jump",
                   "feet": [x0 + (land_x - x0) * i / 10,
                            y0 + (peak - y0) * i / 5],
                   "keys": ["left"] if diag else []})
    for i in range(1, 6):
        rs.append({"t": t0 + .25 + .05 * i, "action": "jump",
                   "feet": [x0 + (land_x - x0) * (5 + i) / 10,
                            peak + (land_y - peak) * i / 5],
                   "keys": ["left"] if diag else []})
    for i in range(3):
        rs.append({"t": t0 + .5 + .05 * i, "action": "jump",
                   "feet": [land_x, land_y], "keys": []})
    return rs


_cal_rows = []
for _k in range(5):                       # 垂直跳 rise=78、落回同层
    _cal_rows += _mkjump(_k * 2, 1900, 1000, 1822, 1900, 1000, False)
for _k in range(5):                       # 斜跳 rise=60、dy=-40、dx=80
    _cal_rows += _mkjump(10 + _k * 2, 1900, 1000, 1840, 1860, 1080, True)
_cal_res = _cal.calibrate(_cal_rows)
_cal_p = {k: v["value"] for k, v in _cal_res["params"].items()}
check("校准器从合成轨迹精确还原 jump_up / jump_up_dx / jump_dx 真值",
      _cal_p["jump_up"] == 78.0 and _cal_p["jump_up_dx"] == 60.0
      and abs(_cal_p["jump_dx"] - 91.2) < 0.5, _cal_p)
check("校准器样本统计：10 次跳跃 / 5 斜跳上升 / 5 个 dxmax 反解",
      _cal_res["stats"]["jumps"] == 10
      and _cal_res["stats"]["dx_candidates"] == 5)
check("斜跳按水平净位移判定（keys 带 left 但 dx=0 的垂直跳不算斜跳）",
      _cal.calibrate(_mkjump(0, 1900, 1000, 1822, 1900, 1000, True))
      ["stats"]["diagonal"] == 0)
check("dxmax 下界取最紧样本，不把全力平跳当离群剔除",
      _cal._lower_bound([27.8, 18.8, 38.1, 88.0]) == 88.0
      and _cal._lower_bound([-25.9, 3.0, 210.0]) is None)
check("校准器如实列出不能自动校准的策略/画面参数",
      all(k in _cal_res["manual"] for k in
          ("climb_cost", "step_len", "land_inset", "anchor_dy", "name_dy")))

# 松键过冲：真松键要连续几帧无方向键且人停住，按键毛刺不算
# 前 3 帧按住 left 匀速走（v=120px/s），第 4 帧松键，滑 7px 后停稳
_cal_ov = [
    {"t": 0.00, "action": "walk", "feet": [80, 100], "keys": ["left"]},
    {"t": 0.05, "action": "walk", "feet": [86, 100], "keys": ["left"]},
    {"t": 0.10, "action": "walk", "feet": [92, 100], "keys": ["left"]},
    {"t": 0.15, "action": "walk", "feet": [98, 100], "keys": []},
    {"t": 0.20, "action": "walk", "feet": [104, 100], "keys": []},
    {"t": 0.25, "action": "walk", "feet": [105, 100], "keys": []},
    {"t": 0.30, "action": "walk", "feet": [105, 100], "keys": []},
    {"t": 0.35, "action": "walk", "feet": [105, 100], "keys": []},
]
_cal_ovs = list(_cal.iter_walk_overshoot(_cal_ov))
check("松键过冲只认真松键且停住（drift=7px 而不是 40px 的按键毛刺）",
      len(_cal_ovs) == 1 and abs(_cal_ovs[0]["drift"] - 7) < 0.5
      and _cal_ovs[0]["v"] > 20, _cal_ovs)
_cal_glitch = [dict(r) for r in _cal_ov]
_cal_glitch[5] = {"t": 0.25, "action": "walk", "feet": [105, 100],
                  "keys": ["left"]}       # 松键后又按上 = 毛刺
check("按键毛刺（松键后马上又按上）不产生过冲样本",
      len(list(_cal.iter_walk_overshoot(_cal_glitch))) == 0)

# --apply：只写 high/mid、自动备份、绝不碰仓库真实配置
with _tempfile.TemporaryDirectory() as _cal_tmp:
    _cal_cfg = Path(_cal_tmp) / "navdbg.json"
    _cal_cfg.write_text(_json.dumps({"jump_up": 60.0, "climb_cost": 1.9}),
                        encoding="utf-8")
    _fake = {"params": {
        "jump_up": {"value": 78.0, "n": 36, "conf": "high", "why": "",
                    "advice": "="},
        "jump_up_dx": {"value": 64.0, "n": 2, "conf": "low", "why": "",
                       "advice": ">="},
        "jump_dx": {"value": 88.0, "n": 5, "conf": "high", "why": "",
                    "advice": ">="},
        "drop_dx": {"value": None, "n": 0, "conf": "none", "why": "",
                    "advice": ">="},
    }}
    _chg, _bak = _cal.apply_cfg(_fake, _cal_cfg)
    _after = _json.loads(_cal_cfg.read_text("utf-8"))
    check("--apply 只写 high/mid：low / none 不写、策略参数不动、生成备份",
          _after["jump_up"] == 78.0 and _after["jump_dx"] == 88.0
          and "jump_up_dx" not in _after and "drop_dx" not in _after
          and _after["climb_cost"] == 1.9 and Path(_bak).exists(), _after)
    check("--apply 幂等：再跑一次没有改动",
          _cal.apply_cfg(_fake, _cal_cfg)[0] == [])
    # jump_dx 是下界：用户已调到 105（比建议 88 大）时绝不压回 88
    _cal_cfg.write_text(_json.dumps({"jump_dx": 105.0, "jump_up": 60.0}),
                        encoding="utf-8")
    _cal.apply_cfg(_fake, _cal_cfg)
    check("--apply 下界只往上抬：已填 105 不会被下界 88 覆盖",
          _json.loads(_cal_cfg.read_text("utf-8"))["jump_dx"] == 105.0)

# ---- S12: 规划层跳跃安全余量（真机：楼梯明明一级一级却规划出贴线两格跳）----
# 根因：A* 只按「距离 + 固定起跳代价」选最短路，贴着能力上限（余量 1~3px）
# 的跳被当成正常可行边；执行层只能反复重规划补救。这里从连边源头收窄判据。
from nav.navgraph import jump_up_for as _juf                       # noqa: E402
_gcfg = dict(jump_up=69.0, jump_up_dx=69.0, jump_dx=100.0,
             jump_min_up=30.0, land_inset=20.0, step_len=40.0,
             climb_cost=1.9)
_gs0 = NavGraph(_md, **_gcfg)
_gs12 = NavGraph(_md, jump_safety=12.0, **_gcfg)
check("jump_safety 默认 0 = 旧行为；开 12px 后贴线边被砍掉",
      _gs0.jump_safety == 0.0 and _gs12.jump_safety == 12.0
      and _gs12.stats["edges"] < _gs0.stats["edges"]
      and _gs12.stats["jump_safety"] == 12.0)
_ids12, _acts12, _c12 = _gs12.path((1305.0, 1875.0), _gs12.top_goal())
_st12 = _gs12.steps(_ids12, _acts12) if _ids12 else []
_js12 = [s for s in _st12 if s["action"] == "jump"]
_margins = [
    _jdl(s["dy"], _juf(s["dx"], 69.0, 69.0), 100.0, 30.0, dx=s["dx"])
    - abs(s["dx"])
    for s in _js12[:12]
]
check("安全余量后仍可达，且前 12 个 jump 步从规划起点算余量都 >= 12px",
      bool(_st12) and len(_js12) >= 5
      and all(m >= 12.0 - 1e-6 for m in _margins), _margins[:5])
# 截图案例：旧图首步 Δ-69,-56 余量只有 1.4px，新图第一步必须先走近再跳
_s0 = _gs0.steps(*_gs0.path((1305.0, 1875.0), _gs0.top_goal())[:2])
_s1 = _st12[0] if _st12 else None
check("真机案例：旧图首步是贴线两格跳，新图改成先走 30px 再跳（余量足）",
      _s0 and _s0[0]["action"] == "jump"
      and abs(_s0[0]["dx"] + 69) < 1 and abs(_s0[0]["dy"] + 56) < 1
      and _s1 is not None and _s1["action"] == "walk"
      and abs(_s1["dx"] + 30) < 1)
_gs40 = NavGraph(_md, jump_safety=40.0, **_gcfg)
_c40 = _gs40.path((1305.0, 1875.0), _gs40.top_goal())[2]
check("余量设太大（40px）会砍掉楼梯跳边、逼 A* 绕远路（所以要夹上限）",
      _c40 > _c12, (round(_c12), round(_c40)))
check("jump_safety 全链路接线：建图/配置重建/不可达诊断/页面/CLI/夹紧",
      'jump_safety=self.cfg["jump_safety"]' in _nd
      and 'jump_safety=dbg.cfg["jump_safety"]' in _nd
      and '"jump_safety",' in _nd.split("keys = ")[1].split("old = ")[0]
      and "jump_safety=kw.get" in _nd
      and "SF:{self.cfg.get('jump_safety'" in _nd
      and b'id="jumpsafety"' in _dh2
      and "jump_safety: num('jumpsafety'" in _dh2.decode("utf-8")
      and "--jump-safety" in _na
      and "jump_safety=args.jump_safety" in _na
      and "_jump_link_ok" in _ng
      and navdebug._clamp_cfg(dict(_base, jump_safety=999))["jump_safety"] == 60.0
      and navdebug._clamp_cfg(dict(_base, jump_safety=-5))["jump_safety"] == 0.0)

# ---- S13: 跳跃姿态约束（垂直 或 ≈45° 斜跳；2026-11-21 用户结论）----
# 根因：路线出现 dx=-24/dy=-99 的 76° 陡斜跳 —— 椭圆包络判可行，但按住
# 方向键的水平速度固定，「又陡又偏」的跳物理上做不出来。开启约束后爬升跳
# （rise>40 且非垂直）必须落在斜率带 [0.50,1.80] 内；矮台阶小跳不受管。
from nav.navgraph import jump_shape as _jshp, JUMP_DIAG_LO as _JDLO, \
    JUMP_DIAG_HI as _JDHI                                  # noqa: E402
check("jump_shape 姿态分类：垂直/45°/hop/平跳/陡斜跳不合法",
      _jshp(0, -40) == "vert" and _jshp(12, -40) == "vert"
      and _jshp(13, -40) == "hop" and _jshp(45, -45) == "diag"
      and _jshp(60, -45) == "diag" and _jshp(0, 10) == "flat"
      and _jshp(-24, -99) is None and _jshp(24, -60) is None
      and _jshp(90, -30) == "hop" and _jshp(105, -56) == "diag")
check("jump_feasible shape=True 拒绝包络内的陡斜跳、放行 45°/hop、"
      "shape=False 旧行为",
      jump_feasible(24, -50, 78, 105, 0)
      and not jump_feasible(24, -50, 78, 105, 0, shape=True)
      and jump_feasible(45, -45, 78, 105, 0, shape=True)
      and jump_feasible(24, -35, 78, 105, 0, shape=True)
      and not jump_feasible(-24, -99, 78, 105, 0, shape=True))
check("jump_dx_limit shape=True：爬升跳上限被斜率带截断 / 陡到斜跳够不着判 -1",
      _jdl(-50, 78, 105, 0, dx=24, shape=True) > 0       # 上限本身不算 -1
      and _jdl(-45, 78, 105, 0, dx=45, shape=True)
          <= 45.0 / _JDLO + 1e-6
      and _jdl(-76, 78, 105, 0, dx=30, shape=True) == -1.0
      and _jdl(-76, 78, 105, 0, dx=30) > 0
      and _jdl(-35, 78, 105, 0, dx=24, shape=True) > 0)  # hop 不受带管
_gshp = NavGraph(_md, jump_shape=True, **_gcfg)
def _steep_edges(g):
    bad = 0
    for i, e in enumerate(g.edges):
        x1, y1, _ = g.nodes[i]
        for j, (_c, act) in e.items():
            if act != "jump":
                continue
            x2, y2, _ = g.nodes[j]
            dx, dy = x2 - x1, y2 - y1
            if dy < 0 and abs(dx) > 12 and -dy > 40 \
                    and not (_JDLO <= -dy / abs(dx) <= _JDHI):
                bad += 1
    return bad
from nav.navgraph import jump_shape_strict as _jss                 # noqa: E402

def _strict_bad(g):
    """图里有多少条 jump 边不满足「正垂直 / 正 45°」严格两档。"""
    bad = 0
    for i, e in enumerate(g.edges):
        x1, y1, _ = g.nodes[i]
        for j, (_c, act) in e.items():
            if act != "jump":
                continue
            x2, y2, _ = g.nodes[j]
            if _jss(x2 - x1, y2 - y1) is None:
                bad += 1
    return bad

check("jump_shape=True 建图：所有 jump 边都是严格垂直/45°、锚点补了节点、"
      "steps 全部 feasible；关掉则与旧图节点数一致（离线零回归）",
      _steep_edges(_gshp) == 0 and _strict_bad(_gshp) == 0
      and _gshp.stats["nodes"] > _gs0.stats["nodes"]   # 精确起跳/落点锚点
      and _gshp.stats["jump_shape"] is True
      and NavGraph(_md, **_gcfg).stats["nodes"] == _gs0.stats["nodes"]
      and all(s.get("feasible", True)
              for s in _gshp.steps(*_gshp.path((1305.0, 1875.0),
                                               _gshp.top_goal())[:2])
              if s["action"] == "jump"))
# 真机截图用例：feet=(2267.9,1935.8) → goal=(2366.2,1605)，真机参数。
# 旧图 15 步但两跳是 30° 斜跳 + 歪 12px 伪垂直；严格图必须仍然短路线
# （不能绕 100+ 步平路），且两跳分别是正 45° / 正垂直。
_greal = NavGraph(_md, jump_up=77.0, jump_up_dx=69.0, jump_dx=104.0,
                  jump_min_up=30.0, land_inset=20.0, step_len=40.0,
                  climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
                  drop_dx=90.0, drop_through=True, jump_safety=12.0,
                  jump_shape=True)
_idsR, _actsR, _costR = _greal.path((2267.9, 1935.8), (2366.23, 1605.0))
_stR = _greal.steps(_idsR, _actsR) if _idsR else []
_jsR = [s for s in _stR if s["action"] == "jump"]
check("真机案例：严格两档仍走 18 步短路线（不绕路），"
      "一跳正 45° 一跳正垂直，且没有 30°/伪垂直",
      len(_stR) <= 24 and len(_jsR) == 2
      and all(_jss(s["dx"], s["dy"]) is not None for s in _jsR)
      and any(_jss(s["dx"], s["dy"]) == "diag" for s in _jsR)
      and any(_jss(s["dx"], s["dy"]) == "vert" for s in _jsR)
      and all(abs(abs(s["dx"]) - (-s["dy"])) <= 6.0
              or abs(s["dx"]) <= 4.0 for s in _jsR),
      [(s["dx"], s["dy"]) for s in _jsR])
check("jump_shape 全链路接线：cfg 默认开 / 建图两处透传 / 重建 keys / 诊断放宽 / "
      "状态条 / 页面勾选 / CLI / go_top.bat",
      _d3.cfg["jump_shape"] is True
      and 'jump_shape=self.cfg["jump_shape"]' in _nd
      and 'jump_shape=dbg.cfg["jump_shape"]' in _nd
      and '"jump_shape"' in _nd.split("keys = ")[1].split("old = ")[0]
      and '"takeoff_inset"' in _nd.split("keys = ")[1].split("old = ")[0]
      and "jump_shape=kw.get" in _nd
      and "45:{'Y' if self.cfg.get('jump_shape'" in _nd
      and "jump_shape(ddx, ddy)" in _nd
      and "SHAPE!" in _nd
      and '{"jump_shape": False},' in _nd
      and b'id="jumpshape"' in _dh2
      and "严格跳跃姿态".encode("utf-8") in _dh2
      and "正 45°".encode("utf-8") in _dh2
      and "jump_shape: $('jumpshape').checked" in _dh2.decode("utf-8")
      and all(x in _na for x in ("--jump-shape", "jump_shape=args.jump_shape",
                                 '"jump_shape": getattr'))
      and "--jump-shape" in (ROOT / "scripts" / "go_top.bat").read_text(encoding="utf-8"))

print(f"\n{'=' * 46}\n无头自测：{ok} ok / {fail} fail"
      + ("" if fail == 0 else f"  ← 有 {fail} 项没过！"))
sys.exit(1 if fail else 0)
