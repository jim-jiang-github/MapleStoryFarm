# -*- coding: utf-8 -*-
"""排除区配置接口（框选 / 选择 / 删除 / 持久化）。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from vision import detector
from vision import masks

router = APIRouter()


# ---------- 排除区配置（WebUI 框选 / 选择 / 删除 / 持久化） ----------
@router.get("/api/masks")
async def masks_get():
    return JSONResponse({"masks": masks.mask_snapshot(), "on": detector.det_state["mask"]})


@router.post("/api/masks/add")
async def masks_add(payload: dict = Body(...)):
    m = masks._clean_mask(payload)
    if m is None:
        return JSONResponse({"error": "区域太小或坐标非法", "masks": masks.mask_snapshot()},
                            status_code=400)
    with masks.mask_lock:
        m["id"] = masks._next_mask_id()
        masks.UI_MASKS.append(m)
        snap = [dict(x) for x in masks.UI_MASKS]
    try:
        masks.save_masks(snap)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"写入 {masks.MASK_FILE.name} 失败: {e}", "masks": snap},
                            status_code=500)
    return JSONResponse({"masks": snap, "id": m["id"]})


@router.post("/api/masks/update")
async def masks_update(payload: dict = Body(...)):
    """移动 / 缩放已有区域。"""
    mid = str(payload.get("id") or "")
    m = masks._clean_mask(payload, mid)
    if m is None:
        return JSONResponse({"error": "区域太小或坐标非法", "masks": masks.mask_snapshot()},
                            status_code=400)
    with masks.mask_lock:
        for i, cur in enumerate(masks.UI_MASKS):
            if cur["id"] == mid:
                masks.UI_MASKS[i] = m
                break
        snap = [dict(x) for x in masks.UI_MASKS]
    try:
        masks.save_masks(snap)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"写入 {masks.MASK_FILE.name} 失败: {e}", "masks": snap},
                            status_code=500)
    return JSONResponse({"masks": snap, "id": mid})


@router.post("/api/masks/delete")
async def masks_delete(payload: dict = Body(...)):
    mid = str(payload.get("id") or "")
    with masks.mask_lock:
        keep = [m for m in masks.UI_MASKS if m["id"] != mid]
        removed = len(keep) != len(masks.UI_MASKS)
        masks.UI_MASKS[:] = keep
        snap = [dict(x) for x in masks.UI_MASKS]
    if removed:
        try:
            masks.save_masks(snap)
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": f"写入 {masks.MASK_FILE.name} 失败: {e}", "masks": snap},
                                status_code=500)
    return JSONResponse({"masks": snap, "removed": removed})


@router.post("/api/masks/clear")
async def masks_clear():
    with masks.mask_lock:
        masks.UI_MASKS.clear()
    try:
        masks.save_masks([])
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"写入 {masks.MASK_FILE.name} 失败: {e}", "masks": []},
                            status_code=500)
    return JSONResponse({"masks": []})


@router.post("/api/masks/reset")
async def masks_reset():
    """恢复内置的一整套默认区域（小地图/灯泡列/底栏/快捷栏/任务提示）。"""
    with masks.mask_lock:
        masks.UI_MASKS[:] = [dict(m) for m in masks.DEFAULT_MASKS]
        snap = [dict(x) for x in masks.UI_MASKS]
    try:
        masks.save_masks(snap)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"写入 {masks.MASK_FILE.name} 失败: {e}", "masks": snap},
                            status_code=500)
    return JSONResponse({"masks": snap})
