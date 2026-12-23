# -*- coding: utf-8 -*-
"""Generate all five YOLO deployment folders from one best.pt.

Drop a single ``*.pt`` file next to this script and double-click the BAT file.
The export size is read from the checkpoint itself.  AMD and NVIDIA keep the
PyTorch weights; CPU and CPU fast are INT8 OpenVINO; Intel GPU is FP16.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CALIBRATION_DIR = ROOT / "calibration"
VARIANTS = ("amd_gpu", "nvidia_gpu", "cpu", "cpu_fast", "intel_gpu")
OPENVINO_FILES = ("best.xml", "best.bin", "metadata.yaml")
STRIDE = 32
FAST_HEIGHT_RATIO = 0.5
FAST_WIDTH_RATIO = 0.9
MODEL_KINDS = (
    ("测谎模型", "lie_detector", {"white_shape", "vortex", "bg_shape"}),
    ("怪物检测模型", "monster_detector", {"mob", "boss", "drop", "player"}),
)


def _align_up(value, stride=STRIDE):
    return max(stride, int((int(value) + stride - 1) // stride * stride))


def _read_imgsz(model):
    """Read the training/export image size stored inside the checkpoint."""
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
        raise SystemExit(
            "无法从 .pt 里读取 imgsz。请确认这是 Ultralytics 导出的 YOLO 权重。"
        )
    if height <= 0 or width <= 0:
        raise SystemExit(f".pt 里的 imgsz 无效：{height}x{width}")
    return height, width


def _detect_model_kind(model):
    """Identify the two model families used by the application when possible."""
    names = getattr(model, "names", None) or {}
    class_names = {str(value).strip().lower() for value in names.values()}
    for label, directory_name, expected_names in MODEL_KINDS:
        if class_names & expected_names:
            return label, directory_name
    return "通用 YOLO 模型", ""


def _find_source():
    candidates = sorted(path for path in ROOT.glob("*.pt") if path.is_file())
    if not candidates:
        raise SystemExit(f"请把一个 .pt 权重文件放到脚本同目录：{ROOT}")
    if len(candidates) > 1:
        names = "、".join(path.name for path in candidates)
        raise SystemExit(f"脚本同目录只能有一个 .pt，当前找到：{names}")
    source = candidates[0]
    if source.stat().st_size <= 0:
        raise SystemExit(f"权重文件为空：{source}")
    return source


def _load_model(source):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "缺少 ultralytics。请先用能运行项目的 Python 环境安装依赖。"
        ) from exc
    return YOLO(str(source))


def _calibration_images(calibration_dir):
    images = sorted(
        path for path in calibration_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise SystemExit(f"校准图目录没有图片：{calibration_dir}")
    return images


def _make_calibration_dataset(model, work_dir, calibration_dir):
    """Build a tiny YOLO dataset used only for INT8 calibration."""
    images = _calibration_images(calibration_dir)
    dataset_root = work_dir / "calibration_dataset"
    image_dir = dataset_root / "images"
    label_dir = dataset_root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image in images:
        shutil.copy2(image, image_dir / image.name)
        (label_dir / (image.stem + ".txt")).write_text("", encoding="utf-8")

    names = getattr(model, "names", None) or {}
    names = {
        int(key): str(value)
        for key, value in names.items()
        if str(key).lstrip("-").isdigit()
    }
    if not names:
        names = {0: "object"}
    lines = [
        f"path: {dataset_root}",
        "train: images",
        "val: images",
        "names:",
    ]
    for key in sorted(names):
        lines.append(f"  {key}: {names[key]}")
    data_yaml = work_dir / "calibration.yaml"
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[校准] 使用 {len(images)} 张图：{calibration_dir}")
    return data_yaml


def _write_descriptor(directory, identifier, label, device, runtime,
                      weight_name, imgsz, order, description):
    payload = {
        "id": identifier,
        "label": label,
        "description": description,
        "path": weight_name,
        "runtime": runtime,
        "device": device,
        "imgsz": [int(imgsz[0]), int(imgsz[1])],
        "order": order,
        "default": identifier == "cpu",
    }
    (directory / "model.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _stage_pytorch(source, stage_root, name, device, imgsz, order, description):
    directory = stage_root / name
    directory.mkdir(parents=True)
    shutil.copy2(source, directory / "best.pt")
    _write_descriptor(directory, name, {
        "amd_gpu": "AMD 显卡",
        "nvidia_gpu": "英伟达显卡",
    }[name], device, "pytorch", "best.pt", imgsz, order, description)
    return directory


def _export_openvino(source, stage_root, name, device, imgsz, order,
                     description, quantize, data_yaml=None):
    """Export into an isolated work dir so repeated exports do not collide."""
    from ultralytics import YOLO

    work = stage_root / (".work-" + name)
    work.mkdir(parents=True, exist_ok=True)
    staged_source = work / "best.pt"
    shutil.copy2(source, staged_source)

    model = YOLO(str(staged_source))
    kwargs = {
        "format": "openvino",
        "imgsz": [int(imgsz[0]), int(imgsz[1])],
        "quantize": quantize,
    }
    if data_yaml is not None:
        kwargs["data"] = str(data_yaml)
    exported = Path(model.export(**kwargs))
    if exported.is_file():
        exported = exported.parent
    missing = [item for item in OPENVINO_FILES if not (exported / item).is_file()]
    if missing:
        raise SystemExit(f"OpenVINO 导出缺少文件：{', '.join(missing)}（{exported}）")

    directory = stage_root / name
    directory.mkdir(parents=True, exist_ok=True)
    for item in OPENVINO_FILES:
        shutil.copy2(exported / item, directory / item)
    _write_descriptor(directory, name, {
        "cpu": "纯 CPU",
        "cpu_fast": "纯 CPU 速度档",
        "intel_gpu": "英特尔 GPU",
    }[name], device, "openvino", "best.xml", imgsz, order, description)
    return directory


def _install(staged, backups):
    """Replace all target folders only after every variant was built."""
    for name, directory in staged.items():
        target = ROOT / name
        if target.exists():
            if target.is_symlink():
                raise SystemExit(f"目标目录是符号链接，拒绝覆盖：{target}")
            backup = ROOT / f".{name}.old"
            if backup.exists():
                shutil.rmtree(backup)
            target.rename(backup)
            backups[name] = backup
        target.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(target)
        print(f"[完成] {target}")


def _restore(backups):
    for name, backup in backups.items():
        target = ROOT / name
        if target.exists():
            shutil.rmtree(target)
        backup.rename(target)


def main():
    source = _find_source()
    model = _load_model(source)
    model_label, model_directory = _detect_model_kind(model)
    source_imgsz = _read_imgsz(model)
    fast_imgsz = (
        _align_up(source_imgsz[0] * FAST_HEIGHT_RATIO),
        _align_up(source_imgsz[1] * FAST_WIDTH_RATIO),
    )
    print(f"[读取] 权重：{source}")
    print(f"[识别] 模型类型：{model_label}")
    print(f"[读取] imgsz：{source_imgsz[0]}x{source_imgsz[1]}")
    print(f"[计算] 速度档 imgsz：{fast_imgsz[0]}x{fast_imgsz[1]}")
    calibration_dir = CALIBRATION_DIR
    if model_directory:
        specific_dir = CALIBRATION_DIR / model_directory
        if specific_dir.is_dir():
            calibration_dir = specific_dir
        else:
            print(f"[提示] 未找到 {specific_dir}，使用 calibration 根目录图片。")

    with tempfile.TemporaryDirectory(prefix=".model-export-", dir=ROOT) as tmp:
        work_dir = Path(tmp)
        stage_root = work_dir / "staged"
        stage_root.mkdir()
        data_yaml = _make_calibration_dataset(
            model, work_dir, calibration_dir
        )

        staged = {
            "amd_gpu": _stage_pytorch(
                source, stage_root, "amd_gpu", "dml", source_imgsz, 10,
                "PyTorch 权重，通过 DirectML 使用 AMD 显卡。",
            ),
            "nvidia_gpu": _stage_pytorch(
                source, stage_root, "nvidia_gpu", "0", source_imgsz, 20,
                "PyTorch 权重，通过 CUDA 使用英伟达显卡。",
            ),
            "cpu": _export_openvino(
                source, stage_root, "cpu", "cpu", source_imgsz, 30,
                f"OpenVINO INT8 标准档，{source_imgsz[0]}x{source_imgsz[1]}。",
                quantize=8, data_yaml=data_yaml,
            ),
            "cpu_fast": _export_openvino(
                source, stage_root, "cpu_fast", "cpu", fast_imgsz, 40,
                f"OpenVINO INT8 速度档，{fast_imgsz[0]}x{fast_imgsz[1]}，帧率更高。",
                quantize=8, data_yaml=data_yaml,
            ),
            "intel_gpu": _export_openvino(
                source, stage_root, "intel_gpu", "xpu", source_imgsz, 50,
                "OpenVINO FP16，通过核显或 Arc 推理。",
                quantize=16,
            ),
        }

        backups = {}
        try:
            _install(staged, backups)
        except BaseException:
            _restore(backups)
            raise
        for backup in backups.values():
            shutil.rmtree(backup, ignore_errors=True)

    if model_directory:
        target = f"resources/models/{model_directory}/"
        print(f"完成。把生成的五个目录复制到 {target} 即可。")
    else:
        print("完成。请把生成的五个目录复制到 resources/models/ 下对应的模型目录。")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - BAT keeps the console open
        print(f"生成失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
