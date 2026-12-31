# -*- coding: utf-8 -*-
"""裁剪游戏底部的对所有人说话栏，供文字识别适配器读取。"""
from __future__ import annotations

import cv2


# 以 1366x768 游戏画面标定：只保留文字所在的 12px 高一行。左侧留出
# 8px 避开闪烁光标，纵向紧贴游戏字形，不带整条聊天栏背景。
# 使用归一化坐标，抓屏分辨率按 DPI 缩放后仍会落在同一块 UI 上。
DEFAULT_CHAT_BOX = (
    8.0 / 1366.0,
    704.0 / 768.0,
    680.0 / 1366.0,
    716.0 / 768.0,
)


def crop_chat_text(frame, box=DEFAULT_CHAT_BOX, scale=1.0):
    """返回放大后的聊天文字图像，不修改输入帧。"""
    if frame is None or getattr(frame, "ndim", 0) < 2:
        raise ValueError("画面帧不可用")
    if len(box) != 4:
        raise ValueError("聊天区域必须包含四个坐标")
    x0, y0, x1, y1 = (float(value) for value in box)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("聊天区域坐标必须在 0~1 范围内")
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        raise ValueError("放大倍数必须是数字") from None
    if not 0.5 <= scale <= 6.0:
        raise ValueError("放大倍数必须在 0.5~6 之间")

    height, width = frame.shape[:2]
    left = max(0, min(width - 1, int(round(x0 * width))))
    top = max(0, min(height - 1, int(round(y0 * height))))
    right = max(left + 1, min(width, int(round(x1 * width))))
    bottom = max(top + 1, min(height, int(round(y1 * height))))
    crop = frame[top:bottom, left:right]
    if scale == 1.0:
        return crop.copy()
    out_size = (
        max(1, int(round(crop.shape[1] * scale))),
        max(1, int(round(crop.shape[0] * scale))),
    )
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_CUBIC)


__all__ = ["DEFAULT_CHAT_BOX", "crop_chat_text"]
