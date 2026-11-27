# -*- coding: utf-8 -*-
"""MapIdentifier 离线基准：用 pathdata 的 minimap 合成 HUD 帧来验证识别。

合成规则（对齐游戏行为）：
  - canvas > HUD 窗口：取一个滚动窗口 208x110，窗口内随机偏移（clamp），
    代表玩家在图内任意位置时看到的局部；
  - canvas <= HUD 窗口：整张 canvas 居中放到 208x110 的 UI 底色上；
  - 随机叠玩家黄点，模拟真实 HUD。
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from nav.mapid import MapIdentifier, REF_CW, REF_CH


def synth(entry, rng):
    c = entry["canvas"]
    ch, cw = c.shape[:2]
    ww, wh = min(cw, REF_CW), min(ch, REF_CH)
    ox = rng.randint(0, cw - ww) if cw > ww else 0
    oy = rng.randint(0, ch - wh) if ch > wh else 0
    tile = np.full((REF_CH, REF_CW), 40, np.uint8)
    x0, y0 = (REF_CW - ww) // 2, (REF_CH - wh) // 2
    tile[y0:y0 + wh, x0:x0 + ww] = c[oy:oy + wh, ox:ox + ww]
    frame = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    u = rng.randint(4, REF_CW - 4)
    v = rng.randint(4, REF_CH - 4)
    cv2.circle(frame, (u, v), 3, (30, 220, 255), -1)
    return frame


def main(n=60):
    rng = random.Random(7)
    ident = MapIdentifier(quiet=True)
    print(f"indexed {len(ident.entries)} maps")
    picks = rng.sample(ident.entries, min(n, len(ident.entries)))
    ok = 0
    ms = []
    for e in picks:
        frame = synth(e, rng)
        r = ident.identify(hud=frame)
        ms.append(r["ms"])
        good = r["ok"] and e["map_id"] in r["maps"]
        ok += good
        if not good:
            top = r["candidates"][:2]
            print(f"  MISS {e['map_id']} ({e['cw']}x{e['ch']}) -> "
                  + ", ".join(f"{c['map_id']}:{c['conf']}" for c in top))
    print(f"accuracy {ok}/{len(picks)}, identify {min(ms):.0f}-{max(ms):.0f}ms "
          f"(avg {sum(ms)/len(ms):.0f}ms)")
    e = picks[0]
    frame = synth(e, rng)
    ident.current = e["map_id"]
    r = ident.verify(frame, hud=frame)
    print(f"verify {e['map_id']}: ok={r['ok']} conf={r['conf']}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
