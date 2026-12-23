# -*- coding: utf-8 -*-
"""Export one lie-detector best.pt into the three deployment variants.

AMD and NVIDIA use the original PyTorch weights.  Only Intel GPU needs an
OpenVINO export.  Each generated directory also gets a model.json descriptor
so the WebUI discovery can expose it as a selectable inference mode.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path


DESCRIPTOR_NAME = "model.json"
PYTORCH_NAME = "best.pt"
OPENVINO_FILES = ("best.xml", "best.bin", "metadata.yaml")


def read_model_imgsz(source):
    """Read the export input size recorded inside the PyTorch checkpoint."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "读取 PT 权重尺寸需要 ultralytics / torch，请先安装依赖。"
        ) from exc
    model = YOLO(str(source))
    raw = None
    args = getattr(model.model, "args", None)
    if isinstance(args, dict):
        raw = args.get("imgsz")
    if raw is None:
        overrides = getattr(model, "overrides", None)
        if isinstance(overrides, dict):
            raw = overrides.get("imgsz")
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        height, width = int(raw[0]), int(raw[1])
    elif raw is not None:
        height = width = int(raw)
    else:
        raise SystemExit("无法从 PT 权重文件读取 imgsz，请确认权重格式正确。")
    if height <= 0 or width <= 0:
        raise SystemExit(f"PT 权重里的 imgsz 无效：{height}x{width}")
    return height, width


def read_source_description(source):
    """Reuse the description from the source model.json when present."""
    descriptor = source.parent / DESCRIPTOR_NAME
    try:
        data = json.loads(descriptor.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("description") or "").strip()


def write_descriptor(directory, identifier, label, device, runtime,
                     weight_name, imgsz, order, description):
    payload = {
        "id": identifier,
        "label": label,
        "description": description,
        "path": weight_name,
        "runtime": runtime,
        "device": device,
        "imgsz": list(imgsz) if isinstance(imgsz, tuple) else imgsz,
        "order": order,
        "default": False,
    }
    (directory / DESCRIPTOR_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export_openvino(source, destination, imgsz):
    """Export best.pt to OpenVINO IR and copy the runtime files."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "导出 Intel GPU 模型需要 ultralytics / torch / openvino。"
            "请先安装依赖，或使用已导出好的 OpenVINO 模型。"
        ) from exc

    model = YOLO(str(source))
    exported = Path(model.export(format="openvino", imgsz=imgsz, quantize=16))
    if exported.is_file():
        exported = exported.parent
    missing = [name for name in OPENVINO_FILES if not (exported / name).is_file()]
    if missing:
        raise SystemExit(f"OpenVINO 导出缺少文件：{', '.join(missing)}（{exported}）")
    destination.mkdir(parents=True, exist_ok=True)
    for name in OPENVINO_FILES:
        shutil.copy2(exported / name, destination / name)
    return exported


def stage_variant(stage_root, name, source, imgsz, source_description):
    directory = stage_root / name
    directory.mkdir(parents=True)
    if name == "amd_gpu":
        shutil.copy2(source, directory / PYTORCH_NAME)
        write_descriptor(
            directory, name, "AMD 显卡", "dml", "pytorch", PYTORCH_NAME,
            imgsz, 10,
            (source_description + " " if source_description else "")
            + "PyTorch 权重，通过 DirectML 使用 AMD 显卡。",
        )
    elif name == "nvidia_gpu":
        shutil.copy2(source, directory / PYTORCH_NAME)
        write_descriptor(
            directory, name, "英伟达显卡", "0", "pytorch", PYTORCH_NAME,
            imgsz, 20,
            (source_description + " " if source_description else "")
            + "PyTorch 权重，通过 CUDA 使用英伟达显卡。",
        )
    elif name == "intel_gpu":
        exported = export_openvino(source, directory, imgsz)
        write_descriptor(
            directory, name, "英特尔 GPU", "xpu", "openvino", "best.xml",
            imgsz, 50,
            (source_description + " " if source_description else "")
            + "OpenVINO FP16，通过核显或 Arc 推理。导出目录：" + str(exported),
        )
    else:
        raise SystemExit(f"未知变体：{name}")
    return directory


def install_variant(staged, target, overwrite):
    if target.exists():
        if not overwrite:
            raise SystemExit(f"目标目录已存在：{target}（需要覆盖请加 --overwrite）")
        backup = target.with_name(target.name + ".old")
        if backup.exists():
            shutil.rmtree(backup)
        target.rename(backup)
        try:
            staged.rename(target)
        except BaseException:
            if target.exists():
                shutil.rmtree(target)
            backup.rename(target)
            raise
        shutil.rmtree(backup)
    else:
        staged.rename(target)


def main():
    parser = argparse.ArgumentParser(
        description="把一个测谎 best.pt 生成 AMD / NVIDIA / Intel GPU 三种部署目录"
    )
    parser.add_argument(
        "--source",
        default=str(Path.home() / "AppData" / "Roaming" / "MapleStoryFarm"
                    / "resources" / "models" / "lie_detector" / "cpu" / "best.pt"),
        help="源 best.pt，默认当前线上 CPU 权重",
    )
    parser.add_argument(
        "--output-root", default="",
        help="输出根目录，默认取 source 父目录的父目录（lie_detector）",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的目标目录")
    parser.add_argument("--dry-run", action="store_true", help="只显示将要生成的目录")
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise SystemExit(f"源权重不存在或为空：{source}")
    if source.suffix.lower() != ".pt":
        raise SystemExit(f"源权重必须是 .pt：{source}")

    output_root = (Path(args.output_root).expanduser().resolve()
                   if args.output_root else source.parent.parent)
    imgsz = read_model_imgsz(source)
    source_description = read_source_description(source)
    targets = [output_root / name for name in ("amd_gpu", "nvidia_gpu", "intel_gpu")]

    print(f"source      : {source}")
    print(f"output root : {output_root}")
    print(f"imgsz       : {imgsz}")
    for target in targets:
        print(f"target      : {target}")
    if args.dry_run:
        return

    for target in targets:
        if target.exists() and not args.overwrite:
            raise SystemExit(f"目标目录已存在：{target}（需要覆盖请加 --overwrite）")

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lie-export-", dir=output_root.parent) as tmp:
        stage_root = Path(tmp)
        staged = []
        for name in ("amd_gpu", "nvidia_gpu", "intel_gpu"):
            print(f"[export] {name}")
            staged.append(stage_variant(stage_root, name, source, imgsz, source_description))
        for item, target in zip(staged, targets):
            install_variant(item, target, args.overwrite)
            print(f"[install] {target}")

    print("完成。请自行重启服务，测谎模型下拉框会显示新增的推理模式。")


if __name__ == "__main__":
    main()
