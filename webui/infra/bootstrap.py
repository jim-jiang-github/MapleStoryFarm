# -*- coding: utf-8 -*-
"""服务启动辅助：UAC 提权判定、端口探测、日志与崩溃诊断。"""
import ctypes
import os
import socket
import subprocess
import sys
import threading
import time

from infra import netinfo
from infra import paths as apppaths


class _TimestampTee:
    """把控制台输出同步写入日志，并给每一行加上时间戳。"""

    def __init__(self, *streams):
        self._streams = streams
        self._lock = threading.Lock()
        self._local = threading.local()

    @staticmethod
    def _stamp():
        return time.strftime("[%m-%d %H:%M:%S] ")

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        line_start = getattr(self._local, "line_start", True)
        parts = []
        for part in s.splitlines(keepends=True):
            if line_start:
                parts.append(self._stamp())
            parts.append(part)
            line_start = part.endswith(("\n", "\r"))
        self._local.line_start = line_start
        text = "".join(parts)
        with self._lock:
            for st in self._streams:
                try:
                    st.write(text)
                except Exception:  # noqa: BLE001
                    pass
        return len(s)

    def flush(self):
        with self._lock:
            for st in self._streams:
                try:
                    st.flush()
                except Exception:  # noqa: BLE001
                    pass

    def isatty(self):
        return False

    def fileno(self):
        for st in self._streams:
            if hasattr(st, "fileno"):
                try:
                    return st.fileno()
                except Exception:  # noqa: BLE001
                    pass
        raise OSError("no fileno")


def need_elevation(argv=None, env=None):
    """启动前是否需要 UAC 提权（纯判定，方便自测直接调用）。

    软件注入(SendInput) 要发给管理员权限的游戏窗口，低完整性进程会被
    Windows UIPI 静默丢弃，所以服务本身必须是管理员。以下情况不提权：
      * 已经是提权后的子进程（argv 带 ``--elevated``）；
      * ``TIMESAVER_HEADLESS=1``（无头自测 / 被别处 import 后嵌入运行）；
      * 非 Windows，或当前进程本来就是管理员。
    """
    argv = sys.argv if argv is None else argv
    env = os.environ if env is None else env
    if "--elevated" in argv:
        return False
    if env.get("TIMESAVER_HEADLESS") == "1":
        return False
    if env.get("TIMESAVER_NO_ADMIN") == "1":
        return False
    if not sys.platform.startswith("win"):
        return False
    try:
        return not bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                          # noqa: BLE001
        return False                           # 判定不了就别拦住启动


def ensure_admin(argv=None, env=None, _shell=None):
    """非管理员就弹一次 UAC，把自己重启成管理员；父进程退出、子进程接管。

    返回 True 表示当前进程可以继续跑服务，否则会 ``raise SystemExit``。
    ``_shell`` 仅供自测注入假的 ShellExecuteW，避免自测里真弹 UAC。
    """
    argv = sys.argv if argv is None else argv
    if not need_elevation(argv, env):
        return True
    rest = [a for a in argv[1:] if a != "--elevated"]
    if getattr(sys, "frozen", False):
        params = subprocess.list2cmdline(rest + ["--elevated"])
    else:
        params = subprocess.list2cmdline(
            [os.path.abspath(__file__)] + rest + ["--elevated"])
    print("[权限] 软件注入需要管理员，正在请求 UAC 提权…")
    print("[权限] 请在弹窗点「是」；服务会在新窗口以管理员启动，本窗口随即关闭。")
    try:
        shell = _shell or ctypes.windll.shell32.ShellExecuteW
        rc = shell(None, "runas", sys.executable, params, os.getcwd(), 1)
        if int(rc) <= 32:                     # ShellExecute 返回 <=32 表示失败
            print(f"[权限] 提权失败(code={rc})；请右键「以管理员身份运行」")
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as e:                    # noqa: BLE001
        print(f"[权限] 提权失败：{e}；请右键「以管理员身份运行」")
        raise SystemExit(1)
    raise SystemExit(0)                       # 父进程退出，提权后的子进程接管


def port_busy(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def listener_pids(port):
    """返回正在监听指定 TCP 端口的进程号。"""
    pids = set()
    try:
        if sys.platform.startswith("win"):
            proc = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 5 or parts[3].upper() != "LISTENING":
                    continue
                if parts[1].rsplit(":", 1)[-1] != str(port):
                    continue
                try:
                    pids.add(int(parts[-1]))
                except ValueError:
                    pass
        else:
            proc = subprocess.run(
                ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                capture_output=True, text=True, timeout=5,
            )
            for line in proc.stdout.splitlines():
                try:
                    pids.add(int(line.strip()))
                except ValueError:
                    pass
    except (OSError, subprocess.SubprocessError):
        pass
    return pids


def stop_port_occupiers(port, host="127.0.0.1", timeout=6.0):
    """结束监听指定端口的进程，并等到端口真正释放。

    双击启动时旧服务经常还占着端口。这里不再复用旧实例，也不再悄悄换口，
    而是结束旧监听进程后继续在同一个端口启动。权限不足或无法结束时返回 False。
    """
    pids = {pid for pid in listener_pids(port) if pid != os.getpid()}
    if not pids:
        return not port_busy(host, port)

    for pid in sorted(pids):
        print(f"[端口] 结束占用 {port} 的进程 PID={pid}")
        _log(f"结束占用 port={port} pid={pid}")
        try:
            if sys.platform.startswith("win"):
                # 不用 /T：页面切换模式时，新服务是由旧服务直接启动的子进程；
                # 按进程树清理会把刚启动的新服务也一起结束。
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/F"],
                    capture_output=True, text=True, timeout=8,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                os.kill(pid, 15)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[端口] 无法结束 PID={pid}: {exc}")
            _log(f"结束 port={port} pid={pid} 失败: {exc}")

    deadline = time.monotonic() + timeout
    while port_busy(host, port):
        if time.monotonic() >= deadline:
            print(f"[端口] {port} 仍未释放；可能是权限不足或进程由其他用户运行")
            _log(f"port={port} 结束旧进程后仍未释放")
            return False
        time.sleep(0.15)
    return True


def lan_ipv4():
    """本机在局域网里的地址（手机连同一个 WiFi 时该用这个，而不是穿透域名）。

    实现在 infra/netinfo.py：默认出口网卡排最前，其余把虚拟网卡（虚拟交换机、
    host-only、VPN 等）上的地址滤掉——那些地址手机
    根本连不上，打出来只会让人多猜一次「这两个哪个是对的」。
    """
    return netinfo.lan_ipv4()


LOG_FILE = apppaths.LOG_ROOT / "service.log"


def _log(msg):
    """带时间戳追加一行到 logs/service.log——排查「用着用着就没了」的唯一线索。"""
    try:
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
        return line
    except Exception:  # noqa: BLE001
        return msg


def _diag_bootstrap():
    """服务退出诊断：控制台输出镜像进日志、挂上原生崩溃转储和异常钩子。

    之前进程退出后只有黑框里一行 Service stopped，什么原因都查不到。
    现在所有去向都有记录：
    - 原生崩溃（access violation 之类）→ faulthandler 把原生栈写进日志
    - Python 异常 → excepthook 写进日志
    - Ctrl+C / 关闭信号 → uvicorn 优雅退出，结尾记「正常退出」
    - 控制台被直接关掉/任务管理器杀 → 日志里什么都没有（这本身就是线索）
    """
    log_file = str(LOG_FILE)
    # 日志超过 2MB 就翻代，只留一份旧的，别无限涨
    try:
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > 2 * 1024 * 1024:
            LOG_FILE.replace(LOG_FILE.with_suffix(".old.log"))
    except Exception:  # noqa: BLE001
        pass

    import faulthandler

    _fh = open(log_file, "a", encoding="utf-8", errors="replace")
    faulthandler.enable(_fh)          # 原生崩溃时自动把所有线程的栈拍进来

    # 控制台输出同时写日志（print 的启动信息、uvicorn 的告警都算线索）
    sys.stdout = _TimestampTee(sys.stdout, _fh)
    sys.stderr = _TimestampTee(sys.stderr, _fh)
    print(f"日志 -> {log_file}")

    def _hook(kind, value, tb):
        _log(f"!! {kind.__name__}: {value}")
        import traceback
        traceback.print_exception(kind, value, tb)   # 会经 Tee 落盘
        _log("!! 异常结束")

    sys.excepthook = _hook
    threading.excepthook = lambda a: _hook(a.exc_type, a.exc_value, a.exc_traceback)

    # 关掉控制台 QuickEdit：在黑框里点一下鼠标就进入选择模式，输出被冻住，
    # 看起来跟「服务死了」一模一样（实际进程还活着）。
    try:
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-10)                       # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, (mode.value | 0x0080) & ~0x0040)  # EXTENDED，去 QUICK_EDIT
            _log("控制台 QuickEdit 已关闭")
    except Exception:  # noqa: BLE001
        pass
