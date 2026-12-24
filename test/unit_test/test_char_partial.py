# -*- coding: utf-8 -*-
"""名字牌被部分遮挡时仍能局部定位。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from vision import charfinder  # noqa: E402


def glyph_template():
    tpl = np.zeros((18, 55), np.uint8)
    cv2.putText(tpl, "AB7", (1, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, 255, 2, cv2.LINE_AA)
    return tpl


tpl = glyph_template()
mask = charfinder._tpl_mask_at(tpl, 1.0)
x, y = 200, 100
box = [x, y, x + 52, y + 13]

th, tw = mask.shape[:2]
crop = tpl[:th, :tw]
frame = np.zeros((768, 1366, 3), np.uint8)
frame[y:y + th, x:x + tw] = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
full = charfinder._local_search(gray, mask, box, 20)
assert full is not None and abs(full[0][0] - x) <= 8, full

frame[y:y + th, x + 18:x + tw] = 0
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
full = charfinder._local_search(gray, mask, box, 20)
assert full is None or full[1] < charfinder.CHAR_THRESH_DEFAULT, full

partial = charfinder._local_search_partial(gray, mask, box, 20)
assert partial is not None, "部分遮挡后应能兜底找到整块名字牌"
assert abs(partial[0][0] - x) <= 2 and abs(partial[0][1] - y) <= 2, partial
assert partial[1] >= charfinder.CHAR_PARTIAL_MIN_SCORE, partial
hud_gray = gray.copy()
hud_gray[748:748 + th, 200:200 + tw] = crop
global_partial = charfinder._global_partial_search(hud_gray, mask)
assert global_partial is not None, "没有历史框时也应能全画面部分重捕获"
assert abs(global_partial[0][0] - x) <= 2, global_partial

# 被遮挡时仍在移动：允许在局部搜索半径内跟随，不要因为旧框相距超过 12px
# 就突然丢掉名字牌（真机在梯子顶部连续走过时出现过坐标冻结）。
nx = x + 28
moved = np.zeros((768, 1366, 3), np.uint8)
moved[y:y + th, nx:nx + tw] = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
moved[y:y + th, nx + 18:nx + tw] = 0
moved_gray = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY)
partial_moved = charfinder._local_search_partial(moved_gray, mask, box, 48)
assert partial_moved is not None, "遮挡状态下移动也应保持局部跟踪"
assert abs(partial_moved[0][0] - nx) <= 2, partial_moved

print("PASS 名字牌部分遮挡仍能定位")
