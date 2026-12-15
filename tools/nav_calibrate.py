# -*- coding: utf-8 -*-
"""从真机 track.jsonl 自动反推跳跃物理参数（离线、不需要游戏在线）。

用法（使用项目虚拟环境）：
    .\\.venv\\Scripts\\python.exe tools\\nav_calibrate.py
  python tools/nav_calibrate.py                        # 扫 .tmp/image/nav/**/track.jsonl 出报告
  python tools/nav_calibrate.py path/to/track.jsonl   # 指定文件 / 目录
  python tools/nav_calibrate.py --apply               # 把够置信的建议写回 navdbg.json（自动备份）
  python tools/nav_calibrate.py --json                # 机器可读输出

为什么能自动校准
----------------
track.jsonl 每帧记了 feet / center / keys / action / t。以 keys 里出现
'jump' 的帧为起跳脉冲切出每一次跳跃，就能量到物理真值：

  rise = 起跳 y - 空中最低 y   腾空峰值，直接对应 jump_up / jump_up_dx
  dy   = 落地 y - 起跳 y       平台高度差（规划器连边判据用的就是它）
  dx   = 落地 x - 起跳 x       水平位移
  diag = 片段内按过 left/right 斜跳（峰值比垂直跳低）

反解时调用 nav.navgraph.jump_dx_limit 的同一份椭圆公式，保证算出来的
jump_dx 填回页面后，规划器连边 / 画面标尺 / OUT OF REACH 全部一致。
另外用「历史成功跳上的最高平台」兜底抬高 jump_up，保证参数至少能覆盖
所有实测跳成功的台阶 —— 这正是「跳不上去、要手调参数」的根治点。

诚实边界
--------
- 腾空峰值（jump_up / jump_up_dx）是**上限的直接测量**：每次按跳键都跳到
  物理顶点，取高分位即可，置信度高。
- jump_dx 是从「角色实际跳了多远」反解的**下界**：角色只跳了规划让它跳的
  距离，没跳到物理极限。所以建议值偏保守、安全；想测真上限要专门录一段
  全力斜跳（见报告末尾「怎么录一段干净的标定轨迹」）。
- climb_cost / step_len / land_inset / jump_min_up / rope_jump_dx /
  step_gap / jump_lead 是策略或安全裕量，不是物理量，不能从轨迹测；
  anchor_dy / name_dx / name_dy 需要画面真值（人工对齐名字牌框）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# 与规划器 / 单步页共用同一份判据（纯标准库，不拉起抓屏线程 / FastAPI）
from nav.navgraph import (JUMP_SLACK, JUMP_FALL_GAIN, VERTICAL_JUMP_DX,  # noqa: E402
                          DROP_REF_H, jump_dx_limit)

# 片段切分 / 落地判定阈值
SEG_MAX_T = 2.5          # 超过这么久还没落地 = 卡住的步，整段丢弃
SEG_MIN_T = 0.15         # 太短的片段是按键毛刺
SEG_MIN_FRAMES = 5
RISE_MIN = 15.0          # 腾空峰值小于这个 = 没真跳起来
RISE_MAX = 200.0         # 大于这个 = 定位跳变 / 传送假象
PEAK_DROP = 8.0          # 落地帧必须比空中顶点低这么多（y 向下为正）
LAND_STABLE = 4.0        # 连续 3 帧 y 变化 < 此值 = 站稳
LAND_BACK = 3            # 稳定窗口必须在顶点之后至少这么多帧
PCTL = 0.90              # 稳健高分位（抗采样漏顶点 / 定位毛刺）
CFG = ROOT / "webui" / "navdbg.json"

# 能自动校准的物理量 → 中文说明
PHYS = {
    "jump_up": "垂直跳峰值（不按方向键原地跳能升多高）",
    "jump_up_dx": "斜跳峰值（按住方向键的跳，必然低于垂直跳）",
    "jump_dx": "水平跳距上限（椭圆包络的 dxmax，保守下界）",
    "walk_lead": "松键过冲（走→松方向键后还会滑多少 px）",
    "speed_brake": "过冲系数 = 过冲 / 速度（秒）",
    "drop_dx": "下落漂移（落 120px 高时按住方向键能漂多远）",
}
# 不能自动校准 → 原因（报告里如实列出，别让用户以为工具全包了）
MANUAL = {
    "climb_cost": "A* 路线偏好（爬绳贵不贵），不是物理量，按想绕路还是想爬绳调",
    "step_len": "A* 内部网格密度，不是走路步长，改它只影响建图疏密",
    "land_inset": "落点离平台端点的安全裕量，防踩空，按胆量调",
    "jump_min_up": "最小起跳高度死区（矮台阶会越过），是游戏手感约束",
    "rope_jump_dx": "离绳多远就斜跳抓绳，是执行策略",
    "step_gap": "决策点等坐标站稳的停顿时长",
    "jump_lead": "斜跳空中提前松方向量，按落点冲过头/够不到调",
    "anchor_dy": "人物中心→脚底的纵向偏移，要看画面上绿框端点与脚底对齐",
    "name_dx": "名字牌→人物中心 x 偏移，人工对齐绿框",
    "name_dy": "名字牌→人物中心 y 偏移，人工对齐绿框",
}


def _pctl(vals, p=PCTL):
    """线性插值分位数；样本空返回 None。"""
    s = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not s:
        return None
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _median(vals):
    s = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not s:
        return None
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _lower_bound(vals, hard_cap=200.0):
    """从「每个样本都是 dxmax 的下界」推出最紧的估计。

    一次成功跳跃只证明「能跳 ≥ 这次距离」，所以**最大值才是最紧的下界**，
    取 P90（会系统性低估）或按中位数剔离群（会把「全力平跳」这个最有
    信息量的样本当噪声丢掉，真机实测 c=88 被误剔成 38）都是错的。
    只挡明显是定位跳变的超大值，其余取最大。
    """
    s = [v for v in vals if v is not None and math.isfinite(v)
         and 10.0 < v < hard_cap]
    return max(s) if s else None


def iter_jumps(rows):
    """按 'jump' 脉冲切出每次跳跃，yield 量到的物理真值。

    顶点必须之后有真实回落（y 增大）才算数：单调减到片段结束说明人落到
    了更高平台 / 被下一个脉冲截断，那时 min_y 不是抛物线顶点，量出来会
    虚高（真机轨迹里见过 rise=88 > 垂直峰值的假样本）。
    """
    n = len(rows)
    pulses = [i for i, r in enumerate(rows)
              if r.get("feet") and "jump" in (r.get("keys") or [])]
    for k, s in enumerate(pulses):
        e = pulses[k + 1] if k + 1 < len(pulses) else n
        seg = [r for r in rows[s:e] if r.get("feet")]
        if len(seg) < SEG_MIN_FRAMES:
            continue
        t0 = seg[0]["t"]
        dur = seg[-1]["t"] - t0
        if dur < SEG_MIN_T or dur > SEG_MAX_T:
            continue
        x0, y0 = seg[0]["feet"]
        ys = [r["feet"][1] for r in seg]
        pk = min(range(len(ys)), key=lambda i: ys[i])
        peak = ys[pk]
        rise = y0 - peak
        if not (RISE_MIN <= rise <= RISE_MAX):
            continue
        # 顶点之后必须有回落（排除「落到更高平台」把 min_y 当峰值的假样本）
        if pk >= len(seg) - 2 or not any(ys[j] > peak + PEAK_DROP
                                         for j in range(pk + 1, len(seg))):
            continue
        # 落地 = 顶点之后第一处连续 3 帧 y 稳定的窗口（同层 / 更高平台都覆盖）
        land = None
        for j in range(pk + LAND_BACK, len(seg) - 2):
            if (ys[j] > peak + PEAK_DROP
                    and max(abs(ys[j + 1] - ys[j]),
                            abs(ys[j + 2] - ys[j + 1])) < LAND_STABLE):
                land = j
                break
        # 斜跳判定必须与规划器 jump_up_for() 一致：看**水平净位移**而不是
        # 按键。空中闭环只补了一帧方向键的垂直跳按 keys 会被误判成斜跳，
        # 把 jump_up_dx 抬到和 jump_up 一样（真机 6 段轨迹实测踩过）。
        dx_end = seg[-1]["feet"][0] - x0
        diag = abs(dx_end) > VERTICAL_JUMP_DX
        yield {
            "t": t0, "rise": rise, "x0": x0, "y0": y0, "diag": diag,
            "peak": peak, "dur": dur,
            "landed": land is not None,
            "dx": (seg[land]["feet"][0] - x0) if land is not None else None,
            "dy": (seg[land]["feet"][1] - y0) if land is not None else None,
        }


def iter_walk_overshoot(rows):
    """走→松方向键后人物继续滑行的距离（walk_lead / speed_brake 的样本）。

    必须验证是**真松键**：q 之后连续几帧都没有方向键、且 x 最后停住。
    否则采到的是「某一帧 keys 空了、下一帧又按上」的按键毛刺 —— 那种
    drift ≈ 0.4s × 速度 ≈ 40px，会把 walk_lead 顶到 42、speed_brake 顶到
    上限 0.30（真机 6 段轨迹实测踩过）。真惯性过冲只有 6~8px。
    """
    n = len(rows)
    for i in range(1, n - 1):
        p, q = rows[i - 1], rows[i]
        if not (p.get("feet") and q.get("feet")):
            continue
        pk, qk = set(p.get("keys") or []), set(q.get("keys") or [])
        if not (p.get("action") == "walk" and ({"left", "right"} & pk)
                and not ({"left", "right"} & qk)):
            continue
        # 真松键：q 之后至少 3 帧（约 0.15s）都保持没有方向键
        tail = rows[i:i + 4]
        if len(tail) < 4 or any(({"left", "right"} & set(r.get("keys") or []))
                                for r in tail):
            continue
        # 且人物确实停住：最后 2 帧 x 变化 < 3px
        a, b = tail[-2]["feet"][0], tail[-1]["feet"][0]
        if abs(b - a) >= 3.0:
            continue
        drift = abs(b - q["feet"][0])
        # 松键前 0.2s 的瞬时速度
        k = i - 1
        while k > 0 and rows[i - 1]["t"] - rows[k]["t"] < 0.2:
            k -= 1
        dt = rows[i - 1]["t"] - rows[k]["t"] or 0.05
        v = abs(rows[i - 1]["feet"][0] - rows[k]["feet"][0]) / dt
        if 0 < drift < 25 and v > 20:
            yield {"drift": drift, "v": v}


def iter_drops(rows):
    """drop 段：下落高度 h 与水平漂移 dx → 反解 drop_dx。"""
    seg, cur = [], None
    for r in rows:
        a = r.get("action")
        if a == "drop" and r.get("feet"):
            if cur != "drop":
                seg = []
            seg.append(r)
        else:
            if cur == "drop" and len(seg) >= 4:
                y0, x0 = seg[0]["feet"][1], seg[0]["feet"][0]
                h = seg[-1]["feet"][1] - y0
                dx = abs(seg[-1]["feet"][0] - x0)
                if 30 < h < 600 and dx < 300:
                    yield {"h": h, "dx": dx}
            seg = []
        cur = a
    if cur == "drop" and len(seg) >= 4:
        y0, x0 = seg[0]["feet"][1], seg[0]["feet"][0]
        h = seg[-1]["feet"][1] - y0
        dx = abs(seg[-1]["feet"][0] - x0)
        if 30 < h < 600 and dx < 300:
            yield {"h": h, "dx": dx}


def calibrate(rows):
    """核心：一/多段轨迹的逐帧 rows → 建议参数 dict（纯函数，便于自测）。

    返回 {"params": {名: {"value", "n", "conf", "why"}}, "stats": {...},
          "manual": {...}}。conf: high / mid / low / none。
    """
    jumps = list(iter_jumps(rows))
    vert = [j for j in jumps if not j["diag"]]
    diag = [j for j in jumps if j["diag"]]
    landed = [j for j in jumps if j["landed"]]

    # 1) 垂直跳：腾空峰值就是「原地能跳上多高」的物理上限，取高分位抗
    #    采样漏顶点；且必须覆盖历史上真跳上去过的最高台阶（否则规划器会
    #    把已验证可行的边判成不可达 —— 真机「跳不上去」的常见根因）。
    up_v = _pctl([j["rise"] for j in vert])
    hi_v = max([-j["dy"] for j in landed if not j["diag"] and j["dy"] < 0]
               or [0.0])
    if up_v is not None:
        up_v = max(up_v, hi_v + 4.0)

    # 2) 斜跳：jump_up_for() 的 up_dx 语义是「斜跳时 dy<0 的上升上限」，
    #    **不是腾空峰值**。按住方向键的斜跳照样腾空 60~78px（这批真机
    #    轨迹里几乎全是平跳 / 下落跳，腾空峰值自然和垂直跳一样），拿它
    #    当 up_dx 会把斜跳上限抬到 = jump_up，等于没启用这个约束。
    #    只有「斜跳成功跳上的最高台阶」才是有效样本；样本不足就诚实降级
    #    为下界（conf=low），别假装测准了。
    d_up = [-j["dy"] for j in landed if j["diag"] and j["dy"] < 0]
    hi_d = max(d_up or [0.0])
    rise_d = _pctl([j["rise"] for j in diag if j["landed"]])
    if len(d_up) >= 3 and rise_d:
        # 有足够「全力斜跳上高台」样本：腾空峰值才是物理上限（最理想是
        # 抛物线顶点刚好落在目标平台上），同时不低于实测最高台阶。
        up_d = max(rise_d, hi_d + 4.0)
        up_d_n, up_d_conf = len(d_up), None
    elif d_up:
        up_d = hi_d + 4.0
        up_d_n, up_d_conf = len(d_up), "low"   # 只有下界，别 --apply 写死
    else:
        up_d = round(up_v * 0.80, 1) if up_v else None
        up_d_n, up_d_conf = 0, "none"          # 无样本：按经验比例兜底
    if up_v is not None and up_d is not None:
        up_d = min(up_d, up_v)          # 斜跳峰值不许高过垂直跳
    if up_v is None and up_d is not None:
        up_v = up_d

    # 3) 反解 jump_dx：用规划器同一份椭圆公式，逐样本解出 dxmax 后取高分位
    cand = []
    for j in landed:
        dx, dy = j["dx"], j["dy"]
        if dx is None or dy is None or abs(dx) < 1e-6:
            continue
        up = up_d if j["diag"] else up_v
        if up is None or up <= 0:
            continue
        if dy < 0:                                   # 往上跳
            rise = -dy
            if rise >= up:
                continue
            denom = math.sqrt(max(1e-6, 1.0 - (rise / up) ** 2))
            c = (abs(dx) - JUMP_SLACK) / denom
        else:                                        # 平跳 / 往下跳
            c = abs(dx) - min(dy, 200.0) * JUMP_FALL_GAIN - JUMP_SLACK
        if 10 < c < 400:
            cand.append(c)
    jdx = _lower_bound(cand)

    # 4) 松键过冲 → walk_lead / speed_brake
    ov = list(iter_walk_overshoot(rows))
    wlead = _median([o["drift"] for o in ov])
    sbrake = _median([o["drift"] / o["v"] for o in ov])

    # 5) 下落漂移 → drop_dx（按 sqrt(h/120) 归一）
    dr = list(iter_drops(rows))
    ddx = _pctl([d["dx"] / math.sqrt(max(1e-6, d["h"] / DROP_REF_H))
                 for d in dr])

    def conf(n, need=5):
        if n >= need:
            return "high"
        if n >= 2:
            return "mid"
        return "low" if n else "none"

    params = {}
    def put(k, v, n, why, cap=None, conf_override=None, advice="="):
        if v is None:
            params[k] = {"value": None, "n": n, "conf": "none",
                         "why": why, "advice": advice}
            return
        if cap is not None:
            v = min(v, cap)
        params[k] = {"value": round(float(v), 1), "n": n,
                     "conf": conf_override or conf(n), "why": why,
                     "advice": advice}

    put("jump_up", up_v, len(vert),
        "垂直跳腾空峰值 P90；且 ≥ 历史成功跳上的最高台阶 +4")
    put("jump_up_dx", up_d, up_d_n,
        "斜跳腾空峰值 / 实测最高台阶（样本不足时是下界，conf=low 不写回）",
        conf_override=up_d_conf, advice=">=" if up_d_conf == "low" else "=")
    put("jump_dx", jdx, len(cand),
        "逐次成功跳跃按椭圆公式反解 dxmax，取最紧下界（偏保守）",
        cap=200.0, advice=">=",
        # 下界来自「全力平跳」样本；全是垂直/小位移跳时样本再多也只是
        # 下界，别标 high 让用户误以为是真上限 --apply 写死。
        conf_override=(None if (jdx and jdx >= 80 and len(cand) >= 3)
                       else "mid" if jdx else None))
    put("walk_lead", wlead, len(ov),
        "走→松方向键后滑行距离的中位数")
    put("speed_brake", sbrake, len(ov),
        "过冲 / 松键前速度 的中位数（秒）", cap=0.30)
    put("drop_dx", ddx, len(dr),
        "drop 段 dx/√(h/120) 的 P90", cap=400.0, advice=">=")

    return {
        "params": params,
        "stats": {
            "frames": len(rows), "jumps": len(jumps),
            "vertical": len(vert), "diagonal": len(diag),
            "landed": len(landed), "dx_candidates": len(cand),
            "rise_vert": [round(j["rise"], 1) for j in vert],
            "rise_diag": [round(j["rise"], 1) for j in diag],
            "dx_obs": [round(abs(j["dx"])) for j in landed
                       if j["dx"] is not None],
            "overshoot": len(ov), "drops": len(dr),
        },
        "manual": MANUAL,
    }


def load(paths):
    """把若干 jsonl / 目录展开成逐帧 rows（按文件名+t 排序拼起来）。"""
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(p.rglob("track.jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            files.extend(sorted(Path(ROOT).glob(str(p))) if not p.is_absolute()
                         else [])
    rows, used = [], []
    for f in files:
        try:
            cur = [json.loads(l) for l in f.read_text(
                encoding="utf-8").splitlines() if l.strip()]
        except (OSError, ValueError):
            continue
        rows.extend(cur)
        used.append(str(f))
    return rows, used


def apply_cfg(res, cfg_path=CFG):
    """只写 high/mid 置信度且非 None 的物理量；先备份，返回改动表。"""
    cfg_path = Path(cfg_path)
    raw = {}
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
    changed = {}
    for k, v in res["params"].items():
        if v["conf"] in ("high", "mid") and v["value"] is not None:
            old = raw.get(k)
            if old is None:
                changed[k] = (old, v["value"], v["conf"])
                continue
            old = float(old)
            # advice=">=" 是下界：只往上抬（当前值小于建议才写），绝不把
            # 用户已经调到更大的值（比如 jump_dx 105）压回 88。
            if v.get("advice", "=") == ">=":
                if old < v["value"] and abs(old - v["value"]) > 0.05:
                    changed[k] = (old, v["value"], v["conf"])
            elif abs(old - v["value"]) > 0.05:
                changed[k] = (old, v["value"], v["conf"])
    if not changed:
        return [], cfg_path
    bak = cfg_path.with_suffix(".json.bak")
    if cfg_path.exists():
        bak.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    for k, (_, val, _) in changed.items():
        raw[k] = val
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    import os
    os.replace(tmp, cfg_path)
    return changed, bak


def main(argv=None):
    ap = argparse.ArgumentParser(description="从真机轨迹自动校准跳跃参数")
    ap.add_argument("paths", nargs="*", help="track.jsonl / 目录；默认扫 .tmp/image/nav")
    ap.add_argument("--apply", action="store_true", help="写回 navdbg.json（自动备份）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    a = ap.parse_args(argv)
    paths = a.paths or [str(ROOT / ".tmp/image" / "nav")]
    rows, used = load(paths)
    if not rows:
        print("没找到可用的 track.jsonl。先跑一次真机（scripts\go_top.bat）录下轨迹。")
        return 2
    res = calibrate(rows)
    if a.json:
        print(json.dumps({"files": used, **res}, ensure_ascii=False, indent=2))
        return 0

    print(f"读取 {len(used)} 份轨迹 / {len(rows)} 帧：")
    for f in used:
        print("  " + f)
    s = res["stats"]
    print(f"\n切出 {s['jumps']} 次跳跃（垂直 {s['vertical']} / 斜跳 "
          f"{s['diagonal']}，落地可测 {s['landed']}，可反解 dxmax "
          f"{s['dx_candidates']}）")
    if s["rise_vert"]:
        print(f"  垂直跳 rise 实测: {sorted(s['rise_vert'])}")
    if s["dx_obs"]:
        print(f"  成功跳水平位移  : {sorted(s['dx_obs'])}")
    print(f"  松键过冲样本 {s['overshoot']} / drop 漂移样本 {s['drops']}")

    print("\n建议参数（advice：= 直接填 / >= 至少填这么多，可再往上留余量）：")
    print(f"  {'参数':<14}{'建议':>8} {'填':<4}{'置信':<7}{'样本':>5}  依据")
    for k, v in res["params"].items():
        val = "-" if v["value"] is None else f"{v['value']:g}"
        print(f"  {k:<14}{val:>8} {v['advice']:<4}{v['conf']:<7}{v['n']:>5}  {v['why']}")

    print("\n⚠ 读这份报告前必看（避免把下界当上限）：")
    print("  · jump_dx / drop_dx 是**下界**：轨迹里角色只跳了规划让它跳的距离，")
    print("    没跳到物理极限。填 >= 建议值是安全的；直接填等于可能仍偏小")
    print("    （老轨迹多为保守小跳/失败跳，样本越少低估越多）。")
    print("  · jump_up（垂直跳腾空峰值）才是接近真上限的量，可以直接填。")
    print("  · 轨迹越新越准：每跑一趟真机（scripts\go_top.bat，会写 track.jsonl）再跑")
    print("    本工具，样本会累积；专门按下面方法录一段全力跳能把下界顶到真值。")
    print("  · conf=low / none 的项 --apply 不会写入，必须人工判断。")

    print("\n这些参数没法自动校准（策略/安全裕量/需要画面真值）：")
    for k, why in res["manual"].items():
        print(f"  {k:<14}{why}")

    print("\n怎么录一段干净的标定轨迹（想测跳跃「真上限」而不是下界）：")
    print("  在平坦安全平台上手动做几组：原地垂直跳 ×5、按住左/右全力斜跳")
    print("  各 ×5、走一小段后松键 ×3；用 scripts\go_top.bat 或真机录制留下")
    print("  track.jsonl，再跑本工具。腾空峰值不依赖规划器，测出来就是物理上限。")

    if a.apply:
        changed, bak = apply_cfg(res)
        if not changed:
            print("\n--apply：没有够置信度的改动，未写文件。")
        else:
            print(f"\n--apply 已写回 {CFG}（原文件备份 {bak.name}）：")
            for k, (old, val, cf) in changed.items():
                print(f"  {k:<14}{str(old):>8} -> {val:<8} [{cf}]")
            print("  重启管理员服务后生效；页面会自动重载 navdbg.json。")
    else:
        print("\n（只出报告没改文件；确认无误后加 --apply 自动写回）")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                        # noqa: BLE001
        pass
    raise SystemExit(main())
