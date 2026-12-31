# -*- coding: utf-8 -*-
"""真机连续 30 轮验证通用二段跳红色路线。

每轮先用已有真机脚本把角色放回中层起点，再启动独立进程执行通用
AutoRunner。被验收的路线从第一次按键开始必须一次性到达，不允许重规划；
轮与轮之间的复位属于测试准备，不混入单轮执行时间。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PYTHON = sys.executable
TEMP = Path(os.environ.get("TEMP") or ".")
TOOLS = Path(__file__).resolve().parent
RESET = TOOLS / "nav_redline_30_reset.py"
SETUP = TOOLS / "nav_double_route_setup.py"
ROUTE = TOOLS / "nav_double_route_once.py"
LOG = TEMP / "timesaver-nav-double-route-30.log"


def run(script, env):
    return subprocess.run(
        [PYTHON, "-u", str(script)],
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )


def last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--log", default=str(LOG))
    args = parser.parse_args()
    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1",
        "NAV_PORT": args.port,
        "NAV_INPUT": "hid",
    })

    chunks = []
    started_all = time.monotonic()
    for number in range(1, args.rounds + 1):
        for label, script in (("reset", RESET), ("setup", SETUP)):
            result = run(script, env)
            chunks.extend([
                f"===== RUN {number} {label.upper()} =====",
                result.stdout,
            ])
            passed_word = "[pass]" if label == "setup" else "after"
            if result.returncode != 0 or passed_word not in result.stdout:
                print(f"[FAIL] run={number} stage={label}", flush=True)
                print(result.stdout, flush=True)
                Path(args.log).write_text("\n".join(chunks), encoding="utf-8")
                raise SystemExit(1)

        result = run(ROUTE, env)
        chunks.extend([f"===== RUN {number} ROUTE =====", result.stdout])
        report = last_json(result.stdout) or {}
        route_ok = (
            result.returncode == 0
            and report.get("ok") is True
            and not report.get("replans")
            and not report.get("faults")
        )
        if not route_ok:
            print(f"[FAIL] run={number} stage=route", flush=True)
            print(result.stdout, flush=True)
            Path(args.log).write_text("\n".join(chunks), encoding="utf-8")
            raise SystemExit(1)

        route_result = report.get("result") or {}
        print(
            f"[PASS] {number}/{args.rounds} "
            f"elapsed={float(route_result.get('elapsed') or 0.0):.2f}s "
            f"pos={route_result.get('pos')} "
            f"children={report.get('planned_children')} "
            f"double_jumps={report.get('planned_double_jumps')}",
            flush=True,
        )

    Path(args.log).write_text("\n".join(chunks), encoding="utf-8")
    print(
        f"[COMPLETE] {args.rounds}/{args.rounds} "
        f"wall={time.monotonic() - started_all:.1f}s log={args.log}",
        flush=True,
    )


if __name__ == "__main__":
    main()
