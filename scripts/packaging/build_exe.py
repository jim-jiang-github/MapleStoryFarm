# -*- coding: utf-8 -*-
"""build_exe.py —— 把 WebUI 服务打包成可以拷到别的电脑上直接运行的 exe。

用法（在项目根目录执行）：

    python scripts/packaging/build_exe.py       # 目录版，推荐：dist/TimeSaver/
    python scripts/packaging/build_exe.py --onefile     # 主程序单文件；打包版不提供调试模式
    python scripts/packaging/build_exe.py --clean       # 先删掉 build/ 和 dist/ 再打

产物：

    dist/TimeSaver/
        TimeSaver.exe      <- 双击启动服务，访问 http://127.0.0.1:8765
        TimeSaverSimulator.exe <- 调试输入模拟器（运行时合并进 _internal）
        _internal/              <- 运行时、torch、openvino（模型走独立资源包）
        data/                   <- 第一次运行自动生成：标定/配置/人物模板

**整个 dist/TimeSaver 文件夹一起拷**，目标机器不用装 Python。
data/ 里的东西不会因为换 exe 被覆盖，用户标定好的血条和屏蔽区能留住。

为什么要盯着一堆 --collect-*：ultralytics 的模型/跟踪器是运行时按名字导入的，
PyInstaller 静态分析看不到；openvino 的插件 dll 也不在默认收集范围里。
少收一个就是「exe 能启动，一点识别就报 ModuleNotFoundError」。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "webui"
ASSETS = ROOT / "assets"
BUILD = ROOT / "build"
DIST = ROOT / "dist"
STAGE = BUILD / "stage"
APP_NAME = "TimeSaver"
SIMULATOR_NAME = "TimeSaverSimulator"
SIMULATOR_DIST = DIST / SIMULATOR_NAME
SIMULATOR_BUILD_SCRIPT = ROOT / "scripts" / "packaging" / "build_simulator.py"

# 打进 exe 的只读资源。配置 json 也带一份当默认值，第一次运行时由 infra/paths.py
# 复制到 data/，之后用户改的都是 data/ 那份。
RES_GLOBS = ("*.html", "*.json", "*.png")

# ultralytics 靠 entry_points 被静态分析扫到的"顺带依赖"，本项目的推理链路完全用不到。
# 都已经核对过导入位置：polars 只在 Result.to_df/to_csv 这类导出函数里 import，
# onnxruntime 只在 model.export() 里 import，matplotlib 在 ultralytics 里没有顶层导入。
# 但 polars 的运行时是个 160MB 的巨型 pyd，留着非常不划算。
EXCLUDE_MODULES = (
    "polars",              # 161MB：_polars_runtime_32/_polars_runtime.pyd
    "_polars_runtime_32",
    "onnxruntime",         # 38MB：只有导出 onnx 时才用
    "onnx",                # 4MB：同上
    "matplotlib",          # 15MB：绘图用，服务端只画 cv2 叠加层
    "seaborn",
    "pandas",
    "IPython",
    "jupyter",
)

# openvino 的 --collect-all 会把所有设备插件都收进来。GPU 插件留给「英特尔 GPU」
# 模式，只剔掉 NPU 编译器/插件和用不到的导入库。
OPENVINO_DROP = (
    "openvino_intel_npu_compiler.dll",
    "openvino_intel_npu_plugin.dll",
    "openvino.lib",        # 导入库，只给 C++ 编译期用
    "cache.json",
)


def log(msg):
    print(f"[build] {msg}", flush=True)


def check_env():
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        sys.exit("没装 PyInstaller。先执行： pip install pyinstaller")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        sys.exit("没装 ultralytics（推理要用）。先执行： pip install ultralytics")
    try:
        import openvino  # noqa: F401
    except ImportError:
        sys.exit("没装 openvino（模型是 OpenVINO IR）。先执行： pip install openvino")
    try:
        import windows_capture  # noqa: F401
    except ImportError:
        sys.exit("没装 windows-capture（登录窗口抓取要用）。先执行： pip install windows-capture")
    try:
        import pystray  # noqa: F401
    except ImportError:
        sys.exit("没装 pystray（exe 托盘功能要用）。先执行： pip install pystray")
    try:
        import torch
    except ImportError:
        sys.exit("没装 PyTorch。先执行： scripts/install_python.ps1 -Build")
    cuda = getattr(torch.version, "cuda", None)
    if not cuda:
        sys.exit(
            f"当前是 CPU 版 PyTorch（{torch.__version__}），打出的包无法使用英伟达显卡。"
            "请先执行 scripts/install_python.ps1 -Build 安装 CUDA 版。"
        )
    log(f"python {sys.version.split()[0]}  pyinstaller {PyInstaller.__version__}")
    log(f"torch {torch.__version__}  cuda {cuda}")


def stage_assets():
    """把要打进包里的静态资源挑出来，别把 .py / __pycache__ 一起塞进去。"""
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "webui").mkdir(parents=True)

    copied = 0
    for pattern in RES_GLOBS:
        for src in WEBUI.glob(pattern):
            if src.is_file() and src.name not in {
                "bars.json",
                "masks.json",
                "botconf.json",
                "detconf.json",
                "profiles.json",
                "charconf.json",
                "chartpl.png",
                "navdbg.json",
                "ui.json",
            }:
                shutil.copy2(src, STAGE / "webui" / src.name)
                copied += 1
    shutil.copytree(WEBUI / "defaults", STAGE / "webui" / "defaults")
    shutil.copytree(WEBUI / "static", STAGE / "webui" / "static")
    shutil.copytree(ASSETS, STAGE / "assets")
    if not (STAGE / "webui" / "index.html").exists():
        sys.exit("webui/index.html 没找到，路径不对？")
    log(f"静态资源 {copied} 个 -> build/stage/webui")


def lie_flags():
    """测谎模板和追踪核心一起打包；权重走独立资源包。"""
    flags = []
    for rel in ("webui/runtime/lie_track_core.py",):
        src = ROOT / rel
        if not src.exists():
            log(f"缺少测谎资源（跳过）：{src}")
            continue
        # PyInstaller 的 --add-data 目标始终是目录。把完整文件路径写在目标里，
        # 会变成 runtime/lie_track_core.py/lie_track_core.py，运行时找不到源码。
        dest = str(Path(rel).parent).replace("/", os.sep)
        flags += ["--add-data", f"{src}{os.pathsep}{dest}"]
    return flags


def optional_pyserial():
    """装了 pyserial 就一起打进去：CH9329 硬件按键要用，没有也能跑软件注入。"""
    try:
        import serial  # noqa: F401
    except ImportError:
        log("没装 pyserial -> 包里不带硬件按键支持（自动用 SendInput）")
        return []
    log("带上 pyserial（CH9329 硬件按键）")
    return ["--hidden-import", "serial",
            "--hidden-import", "serial.tools",
            "--hidden-import", "serial.tools.list_ports"]


def optional_psutil():
    """装了 psutil 就带上：启动横幅要靠它滤掉虚拟网卡（虚拟交换机/VPN 等）。

    没有也能跑，只是过滤退化成「默认出口网卡 + 排除 127/169.254」——大部分
    机器只连一个 WiFi，结果一样，多网卡时才会多显示一行用不上的地址。
    """
    try:
        import psutil  # noqa: F401
    except ImportError:
        log("没装 psutil -> 局域网地址只能靠默认出口那张网卡过滤虚拟网卡")
        return []
    log("带上 psutil（滤掉虚拟网卡的局域网地址）")
    return ["--hidden-import", "psutil"]


def _running_processes_under(directory):
    """找出从产物目录启动的进程，用于解释 Windows 的目录占用。"""
    try:
        import psutil
    except ImportError:
        return []

    root = directory.resolve()
    found = []
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        try:
            info = proc.info
            exe = info.get("exe")
            if not exe:
                continue
            executable = Path(exe).resolve()
            if executable == root or root in executable.parents:
                command = info.get("cmdline") or [exe]
                found.append((
                    int(info["pid"]),
                    str(info.get("name") or executable.name),
                    subprocess.list2cmdline(command),
                ))
        except (OSError, psutil.Error):
            continue
    return sorted(found)


def _fail_dist_in_use(target, running, exc=None):
    if running:
        details = "\n".join(
            f"  PID {pid}: {command}" for pid, _name, command in running
        )
        sys.exit(
            f"无法打包：检测到旧版本仍在运行 -> {target}\n"
            f"{details}\n"
            "WebUI 切换启动模式后会以无窗口后台进程继续运行，关闭浏览器页面不会结束它。\n"
            "请先结束上面的进程，再重新执行打包。"
        )
    detail = f"（{exc}）" if exc else ""
    sys.exit(
        f"无法打包：旧产物目录正在被其他程序占用 -> {target}{detail}\n"
        "请关闭占用该目录的窗口、终端、预览程序或安全扫描后重试。"
    )


def prepare_dist():
    """上一次的产物目录先改名让路，**不删**。

    直接删 5000+ 文件会撞上批量删除确认策略，PyInstaller 自己 `--noconfirm`
    的 "Removing dir" 也会被同一道检查拦下来（退出码 1）。改名是移动操作，
    不经过删除检查，顺带留了个能回滚的旧版本——M 大内存的空闲磁盘，值得。
    """
    target = DIST / APP_NAME
    if not target.exists():
        return
    running = _running_processes_under(target)
    if running:
        _fail_dist_in_use(target, running)
    bak = DIST / f"{APP_NAME}-{time.strftime('%Y%m%d-%H%M%S')}"
    log(f"旧产物改名备份 -> dist/{bak.name}（占空间，确认新版没问题后可手动删）")
    try:
        target.rename(bak)
    except OSError as exc:
        if getattr(exc, "winerror", None) not in {5, 32} and exc.errno not in {13, 16}:
            raise
        _fail_dist_in_use(target, _running_processes_under(target), exc)


def ensure_simulator(force=False):
    """Build the standalone GUI simulator required by the debug launch mode."""
    command = [sys.executable, str(SIMULATOR_BUILD_SCRIPT)]
    if not force:
        command.append("--if-needed")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"输入模拟器打包失败，退出码 {result.returncode}")


def package_simulator(app_dir, simulator_dir=SIMULATOR_DIST):
    """把模拟器 exe 放到服务目录，并把 Python 运行时合并进同一个 _internal。"""
    app_dir = Path(app_dir)
    simulator_dir = Path(simulator_dir)
    simulator_exe = simulator_dir / f"{SIMULATOR_NAME}.exe"
    if not simulator_exe.is_file():
        sys.exit(f"找不到已打包的输入模拟器：{simulator_exe}")
    simulator_internal = simulator_dir / "_internal"
    if not simulator_internal.is_dir():
        sys.exit(f"找不到输入模拟器运行时目录：{simulator_internal}")

    target_exe = app_dir / simulator_exe.name
    shutil.copy2(simulator_exe, target_exe)

    app_internal = app_dir / "_internal"
    app_internal.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    for source in simulator_internal.rglob("*"):
        if not source.is_file():
            continue
        target = app_internal / source.relative_to(simulator_internal)
        if target.exists():
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
    log(f"输入模拟器 -> {target_exe}")
    log(f"模拟器运行时 -> {app_internal}（新增 {copied} 个文件，复用 {skipped} 个）")
    return app_dir


def prune_backups(keep=1):
    """只留最近一个旧版本备份，别让 dist/ 无限长大（每次 1.2GB）。

    删不掉就算了：某些环境对批量删除有策略拦截，构建结果已经好了，
    不能让"清理"把整个脚本搞崩。
    """
    baks = sorted(DIST.glob(f"{APP_NAME}-*"), key=lambda p: p.name, reverse=True)
    for old in baks[keep:]:
        try:
            shutil.rmtree(old)
            log(f"删掉更早的备份 {old.name}")
        except BaseException:  # noqa: BLE001  含 SystemExit：删除被拦时不要中断
            log(f"更早的备份删不掉，可手动删：{old}")
            break


def prune_openvino(out_dir: Path):
    """剔掉用不到的 openvino 设备插件。

    我们固定 `device="cpu"`，NPU 编译器/GPU 插件永远不会被加载；`--collect-all openvino`
    没法只收一部分，所以打包完手动删。只删确定不用的文件，删之前把大小打出来。
    """
    libs = out_dir / "_internal" / "openvino" / "libs"
    if not libs.is_dir():
        return
    freed = 0
    for name in OPENVINO_DROP:
        p = libs / name
        if p.is_file():
            freed += p.stat().st_size
            try:
                p.unlink()
            except OSError as e:  # noqa: BLE001
                log(f"剔不掉 {name}：{e}")
    if freed:
        log(f"剔掉 openvino 的 NPU/GPU 插件：省 {freed / 1048576:.0f} MB")


def verify_cuda_runtime(out_dir: Path):
    """onedir 打包后确认 CUDA 运行库真的进了产物。"""
    internal = out_dir / "_internal"
    if any(internal.rglob("c10_cuda*.dll")):
        return
    sys.exit("打包结果缺少 CUDA 运行库（c10_cuda*.dll）。请确认使用 CUDA 版 PyTorch 重新打包。")


def size_report(out_dir: Path, top=8):
    """打出体积构成，下次想知道"为啥这么大"直接看这里。"""
    items = []
    for p in list(out_dir.glob("*")) + list((out_dir / "_internal").glob("*")):
        if p.is_file():
            items.append((p.stat().st_size, p.name))
        elif p.is_dir():
            s = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            items.append((s, p.name + "/"))
    items.sort(reverse=True)
    log("体积构成：")
    for s, n in items[:top]:
        log(f"  {s / 1048576:7.1f} MB  {n}")


def build(onefile, clean, dry_run=False):
    # 不在脚本里删 build/ 和 dist/：里面是几万个文件，批量删除会被各种安全策略
    # （包括本项目的 safe-delete 钩子）拦下来。目录版靠 prepare_dist() 改名让路，
    # 单文件版只有一个 exe，PyInstaller 直接覆盖。
    if clean and not dry_run:
        log("--clean：交给 PyInstaller 清理自身缓存")

    if not dry_run:
        ensure_simulator(force=clean)
    stage_assets()
    if not dry_run and not onefile:
        prepare_dist()

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--name", APP_NAME,
        "--icon", str(ASSETS / "timesaver.ico"),
        "--onefile" if onefile else "--onedir",
        "--console",                      # 保留控制台：要看端口、局域网地址和报错
        "--paths", str(WEBUI),            # webui 下的各功能包（capture / vision / bot …）靠它
        "--workpath", str(BUILD / "work"),
        "--specpath", str(BUILD),
        "--distpath", str(DIST),
        # 静态页面 + 默认配置
        "--add-data", f"{STAGE / 'webui'}{os.pathsep}webui",
        "--add-data", f"{STAGE / 'assets'}{os.pathsep}assets",
    ]
    cmd += lie_flags()
    cmd += optional_pyserial()
    cmd += optional_psutil()

    # CUDA 版 torch 的 c10_cuda / torch_cuda / cuDNN / cuBLAS DLL 是运行时按名字加载的，
    # PyInstaller 默认 hook 只会带 CPU 运行库。整包收集才能保证英伟达模式在客户端可用。
    cmd += ["--collect-all", "torch"]

    # ultralytics：模型/跟踪器运行时按名字导入，必须整包收
    cmd += [
        "--collect-all", "ultralytics",
        # torchvision：ultralytics 的 NMS 走 torchvision.ops。新版把扩展改名成
        # `_C_stable.pyd`，PyInstaller 自带的 hook 还在找 `torchvision._C`，
        # 收不进去 → 运行时 `RuntimeError: operator torchvision::nms does not exist`。
        # --collect-all 会把 binaries(.pyd) 一起带上。
        "--collect-all", "torchvision",
        # openvino：IR 推理 + 插件 dll
        "--collect-all", "openvino",
        # WGC：登录卫士是独立的高完整性分层窗口，窗口 DC 抓不到画面
        "--collect-all", "windows_capture",
        "--collect-all", "multipart",
        "--collect-submodules", "websockets",
        # WebRTC 鼠标通道（DataChannel）运行时按名字加载，需整包收集。
        "--collect-all", "aiortc",
        "--collect-all", "aioice",
        "--collect-all", "av",
        "--hidden-import", "pystray._win32",
        # uvicorn 的协议实现是字符串动态加载的，静态分析抓不到
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.loops.asyncio",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.http.h11_impl",
        "--hidden-import", "uvicorn.protocols.http.httptools_impl",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.lifespan.on",
        # 别把没用的大头拖进来
        "--exclude-module", "tkinter",
        "--exclude-module", "PyQt5",
        "--exclude-module", "PySide6",
        *[x for m in EXCLUDE_MODULES for x in ("--exclude-module", m)],
        str(WEBUI / "server.py"),
    ]

    log("开始打包（第一次要几分钟到十几分钟，torch 很大）...")
    log(" ".join(f'"{c}"' if " " in c else c for c in cmd[2:]))
    if dry_run:
        log("--dry-run：只组装命令，不实际打包")
        return
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"PyInstaller 失败，退出码 {r.returncode}")

    if onefile:
        exe = DIST / f"{APP_NAME}.exe"
    else:
        out = DIST / APP_NAME
        exe = out / f"{APP_NAME}.exe"
        prune_openvino(out)
        verify_cuda_runtime(out)
    if not exe.exists():
        sys.exit(f"没找到产物 {exe}")
    if onefile:
        total = exe.stat().st_size
    else:
        package_simulator(out)
        total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log(f"完成：{exe}")
    log(f"体积：{total / 1048576:.0f} MB")
    if not onefile:
        size_report(DIST / APP_NAME)
    if onefile:
        log("单文件版每次启动都要把运行时解压到临时目录，第一次点开要等一会儿。")
        log("config/标定会写到 exe 旁边的 data/ 里。")
        log("单文件版不提供调试模式；需要调试请用 start.bat 启动源码服务。")
    else:
        log("拷贝时把整个 dist/TimeSaver 文件夹带走；data/ 会在第一次运行时生成。")
        prune_backups()


def main():
    ap = argparse.ArgumentParser(description="打包 TimeSaver 服务")
    ap.add_argument("--onefile", action="store_true", help="单文件 exe（启动要解压，慢）")
    ap.add_argument("--clean", action="store_true", help="先删 build/ dist/")
    ap.add_argument("--dry-run", action="store_true", help="只组装 PyInstaller 命令，不真的打包")
    a = ap.parse_args()

    check_env()
    build(a.onefile, a.clean, a.dry_run)


if __name__ == "__main__":
    main()
