import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PYTHON = sys.executable
TEMP = Path(os.environ.get("TEMP") or ".")
TOOLS = Path(__file__).resolve().parent
RESET = TOOLS / "nav_redline_30_reset.py"
ROUTE = TOOLS / "nav_redline_30_route.py"
LOG = TEMP / "timesaver-nav-redline-30.log"


def run(script):
    return subprocess.run(
        [PYTHON, "-u", str(script)],
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def clean(text):
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text).replace("\r", "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--jump-x", type=float, default=2148.0)
    ap.add_argument("--input", choices=("hid", "soft"), default="hid")
    ap.add_argument("--log", default=str(LOG))
    args = ap.parse_args()
    log_path = Path(args.log)
    os.environ["NAV_PORT"] = args.port
    os.environ["NAV_JUMP_X"] = str(args.jump_x)
    os.environ["NAV_INPUT"] = args.input

    lines = []
    started = time.monotonic()
    try:
        for number in range(1, args.rounds + 1):
            reset = run(RESET)
            reset_text = clean(reset.stdout)
            lines.extend([f"===== RUN {number} RESET =====", reset_text])
            if reset.returncode != 0:
                print(f"[FAIL] run={number} stage=reset", flush=True)
                print(reset_text, flush=True)
                sys.exit(1)

            route = run(ROUTE)
            route_text = clean(route.stdout)
            lines.extend([f"===== RUN {number} ROUTE =====", route_text])
            if route.returncode != 0:
                print(f"[FAIL] run={number} stage=route", flush=True)
                print(route_text, flush=True)
                sys.exit(1)

            pass_line = next(
                (line.strip() for line in route_text.splitlines() if "[pass]" in line),
                "",
            )
            elapsed = re.search(r'"elapsed":\s*([0-9.]+)', route_text)
            final = re.search(
                r'"final_feet":\s*\[\s*([0-9.]+),\s*([0-9.]+)\s*\]',
                route_text,
            )
            if not pass_line or not elapsed or not final:
                print(f"[FAIL] run={number} stage=parse", flush=True)
                print(route_text, flush=True)
                sys.exit(1)
            print(
                f"[PASS] {number}/{args.rounds} elapsed={float(elapsed.group(1)):.2f}s "
                f"final=({final.group(1)},{final.group(2)}) {pass_line}",
                flush=True,
            )
    finally:
        log_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"[COMPLETE] {args.rounds}/{args.rounds} "
        f"wall={time.monotonic() - started:.1f}s log={log_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
