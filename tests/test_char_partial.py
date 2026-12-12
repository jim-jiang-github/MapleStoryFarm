# -*- coding: utf-8 -*-
"""名字牌被部分遮挡时仍能局部定位。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webui"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from vision import charfinder  # noqa: E402


def glyph_template():
    tpl = np.full((13, 52), 40, np.uint8)
    for x in range(2, 50, 6):
        cv2.line(tpl, (x, 2), (x + 3, 10), 255, 2, cv2.LINE_AA)
    cv2.line(tpl, (2, 11), (49, 11), 255, 1, cv2.LINE_AA)
    return tpl


tpl = glyph_template()
mask = charfinder._tpl_mask_at(tpl, 1.0)
x, y = 100, 100
box = [x, y, x + 52, y + 13]

frame = np.full((768, 1366, 3), 40, np.uint8)
frame[y:y + 13, x:x + 52] = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
full = charfinder._local_search(gray, mask, box, 20)
assert full is not None and abs(full[0][0] - x) <= 8, full

frame[y:y + 13, x + 30:x + 52] = 40
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
full = charfinder._local_search(gray, mask, box, 20)
assert full is None or full[1] < charfinder.CHAR_THRESH_DEFAULT, full

partial = charfinder._local_search_partial(gray, mask, box, 20)
assert partial is not None, "部分遮挡后应能兜底找到整块名字牌"
assert abs(partial[0][0] - x) <= 2 and abs(partial[0][1] - y) <= 2, partial
assert partial[1] >= charfinder.CHAR_PARTIAL_MIN_SCORE, partial

print("PASS 名字牌部分遮挡仍能定位")
