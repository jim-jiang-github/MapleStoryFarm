from __future__ import annotations

"""Headless validation with the production detector and shared live fusion.

The script replays manually annotated debug sessions without launching the
simulator or touching CH9329.  It feeds every recorded frame in order through
the same candidate post-processing and ``LiveLieFusion`` used by real gameplay.
The primary and temporal model outputs are cached by weight digests and image
metadata, so tracker or fusion changes can be replayed without rerunning YOLO.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
WEBUI_ROOT = REPO_ROOT / "webui"
if str(WEBUI_ROOT) not in sys.path:
    sys.path.insert(0, str(WEBUI_ROOT))

from runtime import lie, lie_live_fusion, lie_track_core  # noqa: E402
from runtime import lie_reticle  # noqa: E402
from runtime.lie_viterbi import START  # noqa: E402


TRACK_W = int(lie.TRACK_W)
TRACK_H = int(lie.TRACK_H)
DEFAULT_ROI = tuple(int(value) for value in lie.GAME_LIE_ROI)
DEFAULT_DEBUG_ROOT = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "TimeSaver" / "debug"
)
DEFAULT_OUTPUT = REPO_ROOT / "test" / "manual" / "lie_headless_validation" / "results"
DEFAULT_CACHE = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "TimeSaver" / "cache" / "lie_headless"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CACHE_SCHEMA = "timesaver.lie-headless-detections/3"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _manual(folder):
    path = Path(folder) / "manual_annotations.json"
    if not path.is_file():
        return None
    try:
        data = _read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) and data else None


def _discover_sessions(debug_root, scope="all"):
    """Return annotated sessions from the debug root and/or its pass folder."""
    root = Path(debug_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"验证根目录不存在：{root}")
    groups = []
    if scope in ("all", "root"):
        groups.append(("root", root))
    if scope in ("all", "pass"):
        pass_root = root / "pass"
        if pass_root.is_dir():
            groups.append(("pass", pass_root))
        elif scope == "pass":
            raise FileNotFoundError(f"pass 目录不存在：{pass_root}")
    sessions = []
    for kind, base in groups:
        for folder in sorted(base.iterdir()):
            if (folder.is_dir() and _manual(folder)
                    and any(path.suffix.lower() in IMAGE_EXTS
                            for path in folder.iterdir() if path.is_file())):
                sessions.append((kind, folder.resolve()))
    return sessions


def _select_sessions(all_sessions, requested):
    if not requested:
        return all_sessions
    selected = []
    seen = set()
    for value in requested:
        raw = Path(value).expanduser()
        matches = []
        for row in all_sessions:
            kind, folder = row
            if (str(folder) == str(raw)
                    or folder.name == value
                    or f"{kind}/{folder.name}" == value.replace("\\", "/")):
                matches.append(row)
        if not matches:
            raise FileNotFoundError(f"找不到带人工标注的验证会话：{value}")
        for row in matches:
            key = str(row[1]).casefold()
            if key not in seen:
                seen.add(key)
                selected.append(row)
    return selected


def _session_frames(folder):
    """Return recorded frames in production timeline order with ROI GT."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from input_simulator import load_frame_folder_entries

    manual = _manual(folder) or {}
    try:
        metas, _session = load_frame_folder_entries(folder)
    except (OSError, ValueError, RuntimeError):
        metas = []
    records = []
    if metas:
        for path, meta in metas:
            name = path.name
            records.append({
                "path": path,
                "name": name,
                "meta": meta,
                "annotated": name in manual,
            })
    else:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                records.append({
                    "path": path,
                    "name": path.name,
                    "meta": {},
                    "annotated": path.name in manual,
                })
    return records, manual


def _gt_for_frame(record, manual_row):
    meta = record["meta"]
    client = meta.get("manual_gt_client")
    if isinstance(client, (list, tuple)) and len(client) >= 2:
        x, y = float(client[0]), float(client[1])
    else:
        x, y = float(manual_row["x"]), float(manual_row["y"])
    roi = meta.get("source_roi") or DEFAULT_ROI
    rx, ry, rw, rh = (float(value) for value in roi[:4])
    if rw <= 0 or rh <= 0:
        return None
    return ((x - rx) * TRACK_W / rw, (y - ry) * TRACK_H / rh)


def _weights_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _detector_config():
    return {
        "conf": float(lie.LIVE_DET_CONF),
        "multi_scales": [int(value) for value in lie.LIVE_MULTI_SCALES],
        "target": [TRACK_W, TRACK_H],
        "roi": list(DEFAULT_ROI),
        "reticle_repair_gate": float(lie_reticle.RETICLE_REPAIR_GATE),
        "reticle_dilate": int(lie_reticle.RETICLE_DILATE),
        "reticle_inpaint_radius": int(lie_reticle.RETICLE_INPAINT_RADIUS),
    }


def _cache_path(cache_dir, model_identity):
    key = hashlib.sha256(
        json.dumps(model_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    return Path(cache_dir) / f"detections_{key}.json"


def _load_cache(path):
    if not path.is_file():
        return {"schema": CACHE_SCHEMA, "sessions": {}}
    try:
        payload = _read_json(path)
    except (OSError, ValueError, TypeError):
        return {"schema": CACHE_SCHEMA, "sessions": {}}
    if payload.get("schema") != CACHE_SCHEMA:
        return {"schema": CACHE_SCHEMA, "sessions": {}}
    payload.setdefault("sessions", {})
    return payload


def _frame_stamp(path):
    stat = Path(path).stat()
    return stat.st_mtime_ns, stat.st_size


def _load_track_frame(path, meta):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取验证图片：{path}")
    roi = meta.get("source_roi") or DEFAULT_ROI
    rx, ry, rw, rh = (int(round(float(value))) for value in roi[:4])
    if image.shape[1] != TRACK_W or image.shape[0] != TRACK_H:
        crop = image[ry:ry + rh, rx:rx + rw]
        if crop.size:
            image = crop
        if image.shape[1] != TRACK_W or image.shape[0] != TRACK_H:
            image = cv2.resize(image, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)
    return image


class _Detector:
    def __init__(self, weights):
        mode = lie._model_mode()
        cfg = lie.LIE_MODES.get(mode, {})
        self.imgsz = cfg.get("imgsz") or lie_track_core.MODEL_IMGSZ
        self.device = lie.resolve_model_device(mode)
        production = Path(cfg.get("path") or "").resolve()
        self.uses_production_model = production == Path(weights).resolve()
        self.model = None
        if not self.uses_production_model:
            from infra import yolo_compat

            yolo_compat.enable_xml_openvino_support()
            from ultralytics import YOLO

            self.model = YOLO(str(weights), task="detect")

    def detect(self, frame):
        if self.uses_production_model:
            primary = lie._predict_lie(lie_track_core, frame, lie.LIVE_DET_CONF)
            primary_dets = lie_track_core.detections_from_result(primary)
            return lie._live_selector_detections(
                lie_track_core, frame, lie.LIVE_DET_CONF, primary_dets)
        primary = self.model.predict(
            frame, imgsz=self.imgsz, conf=lie.LIVE_DET_CONF,
            verbose=False, device=self.device)[0]
        groups = [lie_track_core.detections_from_result(primary)]
        configured = self.imgsz if isinstance(self.imgsz, (list, tuple)) else (self.imgsz,)
        primary_scale = int(configured[0])
        for scale in lie.LIVE_MULTI_SCALES:
            if int(scale) == primary_scale:
                continue
            result = self.model.predict(
                frame, imgsz=int(scale), conf=lie.LIVE_DET_CONF,
                verbose=False, device=self.device)[0]
            groups.append(lie_track_core.detections_from_result(result))
        return lie._merge_live_detections(groups)


@lie_live_fusion.pause_gc_collection
def evaluate_session(kind, folder, session_cache, detector_factory,
                     rebuild, hit_radius, pass_rate):
    records, manual = _session_frames(folder)
    if not records:
        raise RuntimeError(f"验证会话没有可读取的帧：{folder}")
    first = _frame_stamp(records[0]["path"])
    if rebuild or session_cache.get("__first__") != list(first):
        session_cache.clear()
        session_cache["__first__"] = list(first)
    fusion = lie_live_fusion.LiveLieFusion(
        start=START, params=lie.LIVE_STREAM_PARAMS)
    detector = None
    inferred = 0
    scored = 0
    hits = 0
    errors = []
    misses = []
    def cached_match(cached, stamp):
        return (
            not rebuild
            and isinstance(cached, dict)
            and cached.get("mtime_ns") == stamp[0]
            and cached.get("size") == stamp[1]
            and isinstance(cached.get("dets"), list)
            and isinstance(cached.get("v2style"), list)
        )

    complete_cache = all(
        cached_match(session_cache.get(record["name"]),
                     _frame_stamp(record["path"]))
        for record in records
    )
    for record in records:
        cached = session_cache.get(record["name"])
        stamp = _frame_stamp(record["path"])
        cache_hit = cached_match(cached, stamp)
        if cache_hit:
            rows = cached["dets"]
            v2style = cached["v2style"]
            if not complete_cache:
                # A mixed cache still needs the temporal builder to advance
                # so a later missing frame sees the correct previous image.
                frame = _load_track_frame(record["path"], record["meta"])
                fusion.prepare_temporal(frame)
        else:
            frame = _load_track_frame(record["path"], record["meta"])
            detect_frame = lie_reticle.prepare_live_detection_frame(fusion, frame)
            if detector is None:
                detector = detector_factory()
            rows, v2style = fusion.predict_primary_and_temporal(
                frame, lambda: detector.detect(detect_frame))
            session_cache[record["name"]] = {
                "mtime_ns": stamp[0], "size": stamp[1],
                "dets": [list(det) for det in rows],
                "v2style": [list(row) for row in v2style],
            }
            inferred += 1
        result = fusion.update(rows, v2style)
        if not record["annotated"]:
            continue
        manual_row = manual.get(record["name"])
        if not isinstance(manual_row, dict):
            continue
        gt = _gt_for_frame(record, manual_row)
        if gt is None:
            continue
        error = math.hypot(float(result.target[0]) - gt[0],
                           float(result.target[1]) - gt[1])
        errors.append(error)
        scored += 1
        if error <= hit_radius:
            hits += 1
        else:
            misses.append({
                "frame": record["name"],
                "gt": [round(gt[0], 2), round(gt[1], 2)],
                "pred": [round(float(result.target[0]), 2),
                         round(float(result.target[1]), 2)],
                "error_px": round(error, 2),
            })
    rate = hits / scored if scored else 0.0
    return {
        "scope": kind,
        "name": folder.name,
        "folder": str(folder),
        "frames": scored,
        "hits": hits,
        "misses": scored - hits,
        "hit_rate": rate,
        "passed": scored > 0 and rate >= float(pass_rate),
        "mean_error_px": sum(errors) / max(1, len(errors)),
        "max_error_px": max(errors, default=0.0),
        "inferred_frames": inferred,
        "missed_frames": misses,
    }


def run(args):
    sessions = _discover_sessions(args.debug_root, args.scope)
    sessions = _select_sessions(sessions, args.sessions)
    if not sessions:
        raise FileNotFoundError(
            f"没有找到带 manual_annotations.json 的验证会话：{args.debug_root}")
    if args.weights:
        weights = Path(args.weights).expanduser().resolve()
    else:
        mode = lie._model_mode()
        weights = Path(lie.LIE_MODES[mode]["path"]).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"生产权重不存在：{weights}")
    weights_digest = _weights_digest(weights)
    auxiliary_weights = lie_live_fusion.weight_info()
    model_identity = {
        "schema": CACHE_SCHEMA,
        "primary": {"path": str(weights), "sha256": weights_digest},
        "auxiliary": auxiliary_weights,
        "detector": _detector_config(),
        "temporal_outputs": lie_live_fusion.model_config(),
    }
    print(f"使用权重：{weights}", flush=True)
    for name, info in auxiliary_weights.items():
        print(f"辅助时序权重（{name}）：{info['path']}", flush=True)
    cache_path = _cache_path(args.cache_dir, model_identity)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _load_cache(cache_path)
    payload["schema"] = CACHE_SCHEMA
    payload["weights"] = str(weights)
    payload["weights_sha256"] = weights_digest
    payload["auxiliary_weights"] = auxiliary_weights
    payload["model_identity"] = model_identity
    payload["detector"] = _detector_config()
    detector_factory = lambda: _Detector(weights)
    rows = []
    started = time.perf_counter()
    for kind, folder in sessions:
        key = f"{kind}/{folder.name}"
        session_cache = payload["sessions"].setdefault(key, {})
        row = evaluate_session(
            kind, folder, session_cache, detector_factory, args.rebuild_detections,
            args.hit_radius, args.pass_rate)
        rows.append(row)
        if row["inferred_frames"]:
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8")
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8")
    elapsed = time.perf_counter() - started
    scored = sum(row["frames"] for row in rows)
    hits = sum(row["hits"] for row in rows)
    passed = sum(bool(row["passed"]) for row in rows)
    report = {
        "schema": "timesaver.lie-headless-validation/1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": (
            "production 640 detector + live same-class candidate post-processing "
            "+ shared causal v2style temporal fusion + recentered six-branch "
            "beam + mouse target output; no simulator/CH9329"
        ),
        "weights": str(weights),
        "weights_sha256": weights_digest,
        "weight_files": {
            "primary": {"path": str(weights), "sha256": weights_digest},
            **auxiliary_weights,
        },
        "fusion": lie_live_fusion.describe(),
        "hit_radius": float(args.hit_radius),
        "pass_rate": float(args.pass_rate),
        "stream_params": dict(lie.LIVE_STREAM_PARAMS),
        "multi_scales": list(lie.LIVE_MULTI_SCALES),
        "sessions_total": len(rows),
        "sessions_passed": passed,
        "all_passed": passed == len(rows),
        "frames_total": scored,
        "hits_total": hits,
        "hit_rate_total": hits / max(1, scored),
        "elapsed_s": elapsed,
        "detection_cache": str(cache_path),
        "sessions": rows,
    }
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report_path = output_dir / f"headless_validation_{stamp}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"无头验证：{passed}/{len(rows)} 通过，"
          f"逐帧命中 {hits}/{scored} = {report['hit_rate_total'] * 100:.2f}%，"
          f"耗时 {elapsed:.2f}s")
    for row in sorted(rows, key=lambda item: item["hit_rate"]):
        flag = "PASS" if row["passed"] else "FAIL"
        print(f"  {flag}  {row['scope']}/{row['name']}  "
              f"{row['hits']}/{row['frames']} = {row['hit_rate'] * 100:.2f}%  "
              f"max_error={row['max_error_px']:.1f}px")
    print(f"报告：{report_path}")
    print(f"检测缓存：{cache_path}")
    return 0 if report["all_passed"] else 1


def _parser():
    parser = argparse.ArgumentParser(
        description="无头回放带人工标注的测谎会话，复用生产权重和在线跟踪器。")
    parser.add_argument("sessions", nargs="*", help="只验证指定会话名称或路径")
    parser.add_argument("--debug-root", default=str(DEFAULT_DEBUG_ROOT))
    parser.add_argument("--scope", choices=("all", "root", "pass"), default="all",
                        help="all 同时包含 debug 根目录与 debug/pass")
    parser.add_argument("--weights", default="")
    parser.add_argument("--hit-radius", type=float, default=40.0)
    parser.add_argument("--pass-rate", type=float, default=0.99)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--rebuild-detections", action="store_true")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return run(args)
    except Exception as exc:  # noqa: BLE001 - CLI should report actionable errors
        print(f"无头验证失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
