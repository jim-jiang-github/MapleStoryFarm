# -*- coding: utf-8 -*-
"""寻路可选加载门面（webui/navui/feature.py）的测试：没有地图数据时整块停用。

只 import navfeature 本身（不碰 server.py，不开抓屏线程），用 TIMESAVER_NAV=0
强制走「不可用」分支，所以有没有 mapdata/ 的机器上结果都一样。
跑法：python test/unit_test/test_navfeature.py
"""
import os
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["TIMESAVER_NAV"] = "0"
sys.path.insert(0, str(ROOT / "webui"))

import numpy as np  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from navui import feature as nf  # noqa: E402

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


print("[1] 地图数据探测")
with tempfile.TemporaryDirectory() as tmp:
    data = Path(tmp)
    check("目录不存在 → 没有数据", not nf.has_map_data(data / "nope"))
    check("空目录 → 没有数据", not nf.has_map_data(data))
    (data / "102000000").mkdir()
    check("有图号目录但缺标注文件 → 没有数据", not nf.has_map_data(data))
    (data / "102000000" / nf.MAP_FILE).write_text("{}", encoding="utf-8")
    check("空标注文件不启用完整寻路", not nf.has_map_data(data))
    (data / "102000000" / "minimap.json").write_text("{}", encoding="utf-8")
    check("只有基础小地图不启用完整寻路", not nf.has_map_data(data))
    (data / "102000000" / nf.MAP_FILE).write_text(json.dumps({
        "fullmap": {"w": 100, "h": 100}, "footholds": [{"id": 1}],
    }), encoding="utf-8")
    check("只有标注而缺全景图仍不启用寻路", not nf.has_map_data(data))
    (data / "102000000" / "fullmap.png").write_bytes(b"full")
    check("完整寻路标注齐全 → 有数据", nf.has_map_data(data))

print("[2] 停用后的空实现")
check("available=False 且带原因", nf.available is False and "TIMESAVER_NAV" in nf.reason,
      nf.info())
frame = np.zeros((4, 4, 3), np.uint8)
check("地形叠图原样返回同一帧", nf.terrain_overlay(frame) is frame)
check("名字牌定位器为 None", nf.nameplate() is None)
check("bind 不抛异常", nf.bind(None, None, None, None, None) is None)

print("[3] 兜底路由")
app = FastAPI()
for r in nf.routers():
    app.include_router(r)
c = TestClient(app)
r = c.get("/api/navdbg/state")
check("state 回 200 + available=false（主页轮询据此收起入口）",
      r.status_code == 200 and r.json().get("available") is False
      and r.json().get("reason") == nf.reason, r.text)
r = c.post("/api/navdbg/config", json={"nav_enabled": True})
check("navdbg 写接口回 503", r.status_code == 503 and r.json()["ok"] is False, r.text)
r = c.get("/api/navdbg/mini_dot")
check("navdbg 读接口回 503", r.status_code == 503, r.status_code)
r = c.post("/api/maptool/match", json={"box": [0, 0, 1, 1]})
check("maptool 接口回 503", r.status_code == 503 and r.json()["available"] is False,
      r.text)
for path in ("/navdbg", "/maptool"):
    r = c.get(path)
    check(f"{path} 页面回 503 并写明原因",
          r.status_code == 503 and "TIMESAVER_NAV" in r.text, r.status_code)

print(f"\n通过 {ok} / {ok + fail}")
sys.exit(1 if fail else 0)
