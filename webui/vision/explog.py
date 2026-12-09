# -*- coding: utf-8 -*-
"""EXP 走势历史：服务端记录 + 落盘（保留 24h）。"""
import json
import threading
import time

from infra import paths as apppaths


# ---------- EXP 走势历史：服务端记录 + 落盘（保留 24h，页面刷新/重启都不丢） ----------
# 每 5 秒固定记一个点（数值变了也立刻记），一天约 1.7 万点、几百 KB；
# 文件按行追加（JSONL），每小时整一次（剪掉过期行）。
EXP_KEEP_MS = 24 * 3600 * 1000
EXP_STEP_MS = 5000
EXP_COMPACT_SEC = 3600.0
EXP_FILE = apppaths.DATA_DIR / "explog.jsonl"
exp_hist = []                   # [[t_ms, v], ...] 时间升序
exp_lock = threading.Lock()
_exp_last = {"v": None, "t": 0}
_exp_compact_at = [0.0]


def _exp_load():
    if not EXP_FILE.exists():
        return
    cut = int(time.time() * 1000) - EXP_KEEP_MS
    try:
        with open(EXP_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    t, v = json.loads(line)
                except Exception:
                    continue
                if t >= cut and isinstance(v, (int, float)):
                    exp_hist.append([t, v])
    except OSError:
        pass


def reload_profile():
    global EXP_FILE
    EXP_FILE = apppaths.DATA_DIR / "explog.jsonl"
    with exp_lock:
        exp_hist.clear()
        _exp_last.update(v=None, t=0)
        _exp_compact_at[0] = 0.0
        _exp_load()


def _exp_compact():
    """把文件重写成保留窗口内的点（去掉过期行），写坏也不影响内存里的数据。"""
    tmp = EXP_FILE.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for t, v in exp_hist:
                f.write(json.dumps([t, v], separators=(",", ":")) + "\n")
        tmp.replace(EXP_FILE)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def exp_record(v):
    if v is None or apppaths.PROFILE_SWITCHING:
        return
    now = int(time.time() * 1000)
    if now - _exp_last["t"] < EXP_STEP_MS:
        return                  # 5 秒一个采样点，别把图表和文件塞太密
    pt = [now, v]
    with exp_lock:
        exp_hist.append(pt)
        while exp_hist and exp_hist[0][0] < now - EXP_KEEP_MS:
            exp_hist.pop(0)
        try:
            with open(EXP_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(pt, separators=(",", ":")) + "\n")
        except OSError:
            pass                # 磁盘异常别把采血线程带崩
        if time.time() - _exp_compact_at[0] > EXP_COMPACT_SEC:
            _exp_compact_at[0] = time.time()
            _exp_compact()
    _exp_last["v"], _exp_last["t"] = v, now


_exp_load()
