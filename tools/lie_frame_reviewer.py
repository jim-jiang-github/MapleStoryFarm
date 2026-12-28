import argparse
import hashlib
import io
import json
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

try:
    from frame_timeline import build_frame_timeline as _build_metas_timeline
except ImportError:
    from tools.frame_timeline import build_frame_timeline as _build_metas_timeline

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "TimeSaver" / "debug"
)
MODEL = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "TimeSaver" / "resources" / "models" / "lie_detector"
    / "cpu" / "best.pt"
)
DATA = REPO_ROOT / "test" / "manual" / "lie_frame_reviewer"
VERSION = 1
HOLD_FRAME_INTERVAL_MS = 200
KEY_RELEASE_DEBOUNCE_MS = 50


def image_files(folder):
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def discover_sessions(root):
    """列出 debug 根目录和 debug/pass 下由自动取证生成的会话。"""
    rows = []
    for base in (root, root / "pass"):
        if not base.is_dir():
            continue
        for folder in sorted(base.iterdir()):
            if not folder.is_dir() or not image_files(folder):
                continue
            if ((folder / "session.json").is_file()
                    or (folder / "frames.jsonl").is_file()):
                rows.append(folder.resolve())
    return rows


def result_path(folder):
    identifier = hashlib.sha256(str(folder.resolve()).encode("utf-8")).hexdigest()[:16]
    return DATA / f"predictions-{identifier}.json"


def signature(files):
    entries = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def save_json_with_retry(path, data, attempts=8, delay=0.15):
    payload = json.dumps(data, ensure_ascii=False)
    last_error = None
    for _ in range(attempts):
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
            return
        except OSError as error:
            last_error = error
            try:
                path.write_text(payload, encoding="utf-8")
                if temporary.exists():
                    temporary.unlink()
                return
            except OSError as fallback_error:
                last_error = fallback_error
            time.sleep(delay)
    raise last_error


def manual_annotation_path(folder):
    return folder / "manual_annotations.json"


def read_manual_annotations(folder):
    path = manual_annotation_path(folder)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        messagebox.showerror("无法读取人工标记", str(error))
        raise
    if not isinstance(data, dict):
        raise ValueError(f"人工标记文件格式错误：{path}")
    return data


def save_manual_annotations(folder, data):
    save_json_with_retry(manual_annotation_path(folder), data)


def migrate_legacy_reviews(path):
    if not path.is_file():
        return
    try:
        legacy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        messagebox.showerror("无法读取旧人工标记", str(error))
        raise
    if not isinstance(legacy, dict):
        return

    grouped = {}
    for key, point in legacy.items():
        if not isinstance(key, str) or "|" not in key or not isinstance(point, dict):
            continue
        folder_text, name = key.rsplit("|", 1)
        folder = Path(folder_text)
        x = point.get("x")
        y = point.get("y")
        if not folder.is_dir() or not name:
            continue
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            continue
        grouped.setdefault(folder, {})[name] = {"x": float(x), "y": float(y)}

    for folder, annotations in grouped.items():
        current = read_manual_annotations(folder)
        changed = False
        for name, point in annotations.items():
            if name not in current:
                current[name] = point
                changed = True
        if changed:
            save_manual_annotations(folder, current)

    backup = path.with_name("reviews.json.migrated")
    if backup.exists():
        backup = path.with_name(f"reviews.json.migrated-{time.time_ns()}")
    path.replace(backup)


def read_log(folder):
    path = folder / "frames.jsonl"
    records = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                name = record.get("file")
                if name:
                    records[name] = record
    return records


def build_frame_timeline(files, logs, fallback_fps=15.0):
    """Build the reviewer timeline with the shared simulator logic."""
    metas = [(path, logs.get(path.name) or {}) for path in files]
    return _build_metas_timeline(metas, fallback_fps)


def choose_detection(boxes, previous, missing):
    candidates = []
    for box in boxes:
        cls = int(box.cls[0])
        confidence = float(box.conf[0])
        x, y, w, h = (float(value) for value in box.xywh[0])
        if cls not in (0, 1) or confidence < 0.25:
            continue
        if previous is None or missing > 8:
            if cls != 0 or confidence < 0.5 or not (240 < x < 510 and 140 < y < 350):
                continue
            rank = confidence - ((x - 375) ** 2 + (y - 230) ** 2) ** 0.5 / 1000
        else:
            distance = ((x - previous[0]) ** 2 + (y - previous[1]) ** 2) ** 0.5
            if distance > 60 + min(missing, 8) * 8:
                continue
            rank = confidence - distance / 180
        candidates.append((rank, x, y, confidence, cls, w, h))
    if not candidates:
        return None
    _, x, y, confidence, cls, w, h = max(candidates)
    return {"x": x, "y": y, "confidence": confidence, "class": cls, "w": w, "h": h}


class Reviewer:
    def __init__(self, window):
        self.window = window
        window.title("图形跟踪审核器")
        window.geometry("1400x860")
        window.minsize(1000, 620)
        DATA.mkdir(exist_ok=True)
        migrate_legacy_reviews(DATA / "reviews.json")
        self.manual_cache = {}
        self.folder_labels = {}
        self.folders = discover_sessions(ROOT)
        self.folder = None
        self.files = []
        self.frame_data = []
        self.frame_times = []
        self.duration = 0.0
        self.timeline_mode = False
        self.play_start = 0.0
        self.logs = {}
        self.predictions = {}
        self.temporal_predictions = {}
        self.progress = {}
        self.messages = queue.Queue()
        self.annotation_queue = queue.Queue()
        self.tasks = queue.Queue()
        self.queued = set()
        self.worker_started = False
        self.index = 0
        self.playing = False
        self.timer = None
        self.photo = None
        self.render_bounds = None
        self.dragging = False
        self._drag_xy = None
        self._overlay_after = None
        self.manual_dirty = False
        self.space_held = False
        self.space_timer = None
        self.space_release_timer = None

        top = ttk.Frame(window, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="视频目录：").pack(side="left")
        self.selected = tk.StringVar()
        self.selector = ttk.Combobox(
            top, textvariable=self.selected, state="readonly", width=80
        )
        self.selector.pack(side="left", fill="x", expand=True, padx=4)
        self.selector.bind("<<ComboboxSelected>>", self.on_select)
        ttk.Button(top, text="打开其他目录", command=self.open_folder).pack(
            side="left", padx=5
        )
        self.status = tk.StringVar(value="准备中")
        ttk.Label(top, textvariable=self.status).pack(side="left", padx=10)

        self.canvas = tk.Canvas(window, bg="#1c1c1c", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8)
        self.canvas.bind("<Configure>", lambda event: self.render())
        self.canvas.bind("<ButtonPress-1>", self.start_mark)
        self.canvas.bind("<B1-Motion>", self.drag_mark)
        self.canvas.bind("<ButtonRelease-1>", self.end_mark)
        self.window.bind("<ButtonRelease-1>", self.end_mark, add="+")

        controls = ttk.Frame(window, padding=(8, 4))
        controls.pack(fill="x")
        ttk.Button(controls, text="上一帧", command=lambda: self.step(-1)).pack(
            side="left"
        )
        self.play_button = ttk.Button(controls, text="播放", command=self.toggle)
        self.play_button.pack(side="left", padx=5)
        ttk.Button(controls, text="下一帧", command=lambda: self.step(1)).pack(
            side="left"
        )
        ttk.Label(controls, text="速度 FPS").pack(side="left", padx=(15, 3))
        self.fps = tk.StringVar(value="15")
        self.fps_spin = ttk.Spinbox(
            controls, from_=1, to=60, width=5, textvariable=self.fps)
        self.fps_spin.pack(
            side="left"
        )
        self.play_mode = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self.play_mode).pack(side="left", padx=6)
        self.frame_label = tk.StringVar()
        ttk.Label(controls, textvariable=self.frame_label).pack(side="left", padx=15)
        ttk.Button(controls, text="清除本帧人工标记", command=self.clear_mark).pack(
            side="right"
        )

        self.slider = tk.Canvas(window, height=28, highlightthickness=0, cursor="hand2")
        self.slider.pack(fill="x", padx=12)
        self.slider.bind("<Configure>", lambda event: self.render_timeline())
        self.slider.bind("<Button-1>", self.seek)
        self.slider.bind("<B1-Motion>", self.seek)
        lower = ttk.Frame(window, padding=8)
        lower.pack(fill="x")
        self.review_status = tk.StringVar()
        ttk.Label(lower, textvariable=self.review_status).pack(anchor="w")
        self.log_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            lower,
            text="显示原日志位置（仅对照）",
            variable=self.log_enabled,
            command=self.render,
        ).pack(anchor="w")
        self.prediction_source = tk.StringVar(value="temporal")
        source_row = ttk.Frame(lower)
        source_row.pack(anchor="w")
        ttk.Label(source_row, text="预测来源：").pack(side="left")
        for label, value in (
            ("原 YOLO", "YOLO"),
            ("非 YOLO 时序实验（尚不可靠）", "temporal"),
        ):
            ttk.Radiobutton(
                source_row,
                text=label,
                value=value,
                variable=self.prediction_source,
                command=self.change_source,
            ).pack(side="left", padx=5)
        self.info = tk.StringVar()
        ttk.Label(lower, textvariable=self.info, wraplength=1000).pack(anchor="w")
        ttk.Label(
            lower,
            text="红色：预测候选（可能漂移）  黄色：人工标记  蓝色：原日志位置",
        ).pack(anchor="w")
        ttk.Label(
            lower,
            text="左键按住拖动标记；按住空格以 5 帧/秒逐帧前进；松开空格停止。L：下一帧",
        ).pack(anchor="w")
        self.refresh_selector()
        self.window.bind_class("ReviewShortcut", "<KeyPress-space>", self.space_press)
        self.window.bind_class(
            "ReviewShortcut", "<KeyRelease-space>", self.space_release
        )
        self.window.bind_class(
            "ReviewShortcut", "<KeyPress-l>", self.next_frame_shortcut
        )
        self.window.bind_class(
            "ReviewShortcut", "<KeyPress-L>", self.next_frame_shortcut
        )
        self.bind_shortcuts(self.window)
        self.window.bind("<FocusOut>", self.on_focus_out, add="+")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        if self.folders:
            self.select_folder(self.folders[0])
        self.window.after(200, self.poll)
        threading.Thread(target=self.annotation_writer, daemon=True).start()

    def change_source(self):
        if self.prediction_source.get() == "YOLO" and not self.worker_started:
            self.worker_started = True
            threading.Thread(target=self.worker, daemon=True).start()
            for folder in self.folders:
                self.enqueue(folder)
        self.render()

    def bind_shortcuts(self, widget):
        widget.bindtags(("ReviewShortcut",) + widget.bindtags())
        for child in widget.winfo_children():
            self.bind_shortcuts(child)

    def next_frame_shortcut(self, event):
        self.step(1)
        return "break"

    def space_press(self, event):
        if self.space_release_timer is not None:
            self.window.after_cancel(self.space_release_timer)
            self.space_release_timer = None
        if not self.space_held:
            if self.playing:
                self.toggle()
            self.space_held = True
            self.step(1)
        if self.space_timer is None and self.files and self.index < len(self.files) - 1:
            self.space_timer = self.window.after(
                HOLD_FRAME_INTERVAL_MS, self.advance_held_space
            )
        return "break"

    def space_release(self, event):
        if self.space_release_timer is not None:
            self.window.after_cancel(self.space_release_timer)
        self.space_release_timer = self.window.after(
            KEY_RELEASE_DEBOUNCE_MS, self.stop_held_space
        )
        return "break"

    def advance_held_space(self):
        self.space_timer = None
        if not self.space_held or self.space_release_timer is not None:
            return
        if self.files and self.index < len(self.files) - 1:
            self.step(1)
            self.space_timer = self.window.after(
                HOLD_FRAME_INTERVAL_MS, self.advance_held_space
            )

    def stop_held_space(self):
        self.space_release_timer = None
        self.space_held = False
        if self.space_timer is not None:
            self.window.after_cancel(self.space_timer)
            self.space_timer = None

    def on_focus_out(self, event):
        self.window.after(50, self.stop_if_unfocused)

    def stop_if_unfocused(self):
        if not str(self.window.tk.call("focus")):
            if self.space_release_timer is not None:
                self.window.after_cancel(self.space_release_timer)
                self.space_release_timer = None
            self.stop_held_space()
            self.finish_drag()

    def enqueue(self, folder):
        if folder not in self.queued:
            self.queued.add(folder)
            self.tasks.put(folder)

    def worker(self):
        try:
            from ultralytics import YOLO

            model = YOLO(str(MODEL))
            while True:
                folder = self.tasks.get()
                if folder is None:
                    return
                try:
                    self.analyze(model, folder)
                except Exception as error:
                    self.messages.put(("error", folder, str(error)))
        except Exception as error:
            self.messages.put(("error", None, str(error)))

    def analyze(self, model, folder):
        files = image_files(folder)
        digest = signature(files)
        path = result_path(folder)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("version") == VERSION and cached.get("signature") == digest:
                self.messages.put(("cached", folder, cached["frames"]))
                return
        frames = {}
        previous = None
        missing = 0
        for number, path in enumerate(files, 1):
            result = model.predict(str(path), conf=0.20, verbose=False, device="cpu")[0]
            detection = choose_detection(result.boxes, previous, missing)
            if detection is None:
                missing += 1
            else:
                previous = (detection["x"], detection["y"])
                missing = 0
            frames[path.name] = detection
            self.messages.put(
                ("frame", folder, (path.name, detection, number, len(files)))
            )
        save_json(
            result_path(folder),
            {"version": VERSION, "signature": digest, "frames": frames},
        )
        self.messages.put(("done", folder, len(files)))

    def annotation_writer(self):
        while True:
            item = self.annotation_queue.get()
            if item is None:
                self.annotation_queue.task_done()
                return

            pending = {item[0]: item[1]}
            self.annotation_queue.task_done()
            stop = False
            while True:
                try:
                    next_item = self.annotation_queue.get_nowait()
                except queue.Empty:
                    break
                self.annotation_queue.task_done()
                if next_item is None:
                    stop = True
                    break
                pending[next_item[0]] = next_item[1]

            for folder, data in pending.items():
                try:
                    save_manual_annotations(Path(folder), data)
                except OSError as error:
                    self.messages.put(("annotation-error", folder, str(error)))
            if stop:
                return

    def queue_manual_save(self):
        if self.folder is None:
            return
        manual = self.current_manual()
        snapshot = json.loads(json.dumps(manual, ensure_ascii=False))
        self.annotation_queue.put((str(self.folder.resolve()), snapshot))

    def flush_manual(self, sync=False):
        """Persist all annotations buffered during a drag in one write."""
        if self.folder is None or not self.manual_dirty:
            return False
        if sync:
            try:
                save_manual_annotations(self.folder, self.current_manual())
            except OSError as error:
                self.messages.put(("annotation-error", str(self.folder), str(error)))
        else:
            self.queue_manual_save()
        self.manual_dirty = False
        return True

    def _cancel_overlay_update(self):
        if self._overlay_after is not None:
            try:
                self.window.after_cancel(self._overlay_after)
            except Exception:  # noqa: BLE001
                pass
            self._overlay_after = None

    def _schedule_overlay_update(self):
        if self._overlay_after is None:
            self._overlay_after = self.window.after(16, self._flush_overlay_update)

    def _flush_overlay_update(self):
        self._overlay_after = None
        self._draw_overlays()

    def _drag_mark_at_pointer(self):
        if not self.dragging:
            return
        try:
            px, py = self.canvas.winfo_pointerxy()
            x, y = px - self.canvas.winfo_rootx(), py - self.canvas.winfo_rooty()
            self._drag_xy = (x, y)
        except Exception:  # noqa: BLE001
            x, y = self._drag_xy or (None, None)
        if x is not None and y is not None:
            self.mark_at(x, y)

    def poll(self):
        changed = False
        while True:
            try:
                kind, folder, data = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "frame":
                name, detection, count, total = data
                self.predictions.setdefault(str(folder), {})[name] = detection
                self.progress[str(folder)] = f"分析中 {count}/{total}"
                changed = True
            elif kind == "cached":
                self.predictions[str(folder)] = data
                self.progress[str(folder)] = f"分析完成 {len(data)} 帧"
                changed = True
            elif kind == "done":
                self.progress[str(folder)] = f"分析完成 {data} 帧"
                changed = True
            elif kind == "annotation-error":
                messagebox.showerror("标记保存失败", data)
            else:
                self.progress[str(folder)] = f"分析失败：{data}"
                if folder is None:
                    messagebox.showerror("模型加载失败", data)
                changed = True
        if changed:
            self.render()
        self.window.after(200, self.poll)

    def folder_has_manual(self, folder):
        folder_key = str(folder.resolve())
        if folder_key in self.manual_cache:
            return bool(self.manual_cache[folder_key])
        path = manual_annotation_path(folder)
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and bool(data)

    def label_for_folder(self, folder):
        label = str(folder)
        if self.folder_has_manual(folder):
            label += "  🟢"
        self.folder_labels[label] = str(folder.resolve())
        return label

    def folder_from_label(self, label):
        return Path(self.folder_labels.get(label, label))

    def refresh_selector(self):
        self.folder_labels = {}
        labels = [self.label_for_folder(folder) for folder in self.folders]
        self.selector["values"] = labels

    def open_folder(self):
        chosen = filedialog.askdirectory(
            initialdir=str(ROOT), title="选择图片帧所在目录"
        )
        if not chosen:
            return
        folder = Path(chosen)
        if not image_files(folder):
            messagebox.showwarning("没有图片", "该目录中没有 JPG 或 PNG 图片。")
            return
        if folder not in self.folders:
            self.folders.append(folder)
        self.refresh_selector()
        if self.worker_started:
            self.enqueue(folder)
        self.select_folder(folder)

    def on_select(self, event=None):
        self.select_folder(self.folder_from_label(self.selected.get()))

    def select_folder(self, folder):
        if self.dragging:
            self.dragging = False
            self._drag_xy = None
        self.flush_manual()
        self._cancel_overlay_update()
        try:
            files = image_files(folder)
            logs = read_log(folder)
        except (OSError, ValueError) as error:
            messagebox.showerror("读取目录失败", str(error))
            return
        self.playing = False
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.play_button.config(text="播放")
        self.folder = folder
        self.files = files
        self.logs = logs
        self.frame_data = self._preload_frames(files)
        try:
            fallback_fps = float(self.fps.get())
        except ValueError:
            fallback_fps = 15.0
        self.frame_times, self.duration, effective_fps, skipped_gaps = (
            build_frame_timeline(files, logs, fallback_fps)
        )
        timed = sum(
            1 for path in files
            if (logs.get(path.name) or {}).get("t") is not None
            or (logs.get(path.name) or {}).get("wall_ts") is not None
        )
        self.timeline_mode = timed >= 2 and len(self.frame_times) == len(files)
        if self.timeline_mode:
            self.fps.set(str(round(effective_fps, 1)))
            self.fps_spin.config(state="disabled")
            note = f"按帧时间戳回放（{effective_fps:.1f} FPS"
            if skipped_gaps:
                note += f"，压缩 {skipped_gaps} 处时间空洞"
            self.play_mode.set(note + "）")
        else:
            self.fps_spin.config(state="normal")
            self.play_mode.set("固定 FPS 回放（无时间戳）")
        if folder.parent == ROOT:
            temporal_file = DATA / f"temporal-{folder.name}.json"
            if temporal_file.exists():
                try:
                    cached = json.loads(temporal_file.read_text(encoding="utf-8"))
                    if cached.get("signature") == signature(files):
                        self.temporal_predictions[str(folder)] = cached["frames"]
                    else:
                        self.temporal_predictions.pop(str(folder), None)
                        messagebox.showwarning(
                            "时序实验结果过期", "图片已发生变化，需要重新运行时序实验。"
                        )
                except (OSError, ValueError, KeyError) as error:
                    messagebox.showerror("读取时序实验结果失败", str(error))
                    return
        self.selected.set(self.label_for_folder(folder))
        self.index = 0
        self.render()

    def seek(self, event):
        if self.files:
            width = max(1, self.slider.winfo_width() - 20)
            fraction = min(1.0, max(0.0, (event.x - 10) / width))
            self.index = min(len(self.files) - 1, int(fraction * len(self.files)))
            self._sync_play_start()
            self.render()

    def step(self, delta):
        if self.files:
            previous = self.index
            self.index = max(0, min(len(self.files) - 1, self.index + delta))
            self._sync_play_start()
            if self.dragging and self.index != previous:
                self._drag_mark_at_pointer()
            self.render()

    def render_timeline(self):
        self.slider.delete("all")
        if not self.files:
            return
        width = max(1, self.slider.winfo_width() - 20)
        total = len(self.files)
        manual = self.current_manual()
        marked = [path.name in manual for path in self.files]
        start = 0
        for end in range(1, total + 1):
            if end == total or marked[end] != marked[start]:
                x0 = 10 + width * start / total
                x1 = 10 + width * end / total
                color = "#82a58c" if marked[start] else "#e34242"
                tag = "marked" if marked[start] else "unmarked"
                self.slider.create_rectangle(
                    x0, 9, x1, 19, fill=color, outline="", tags=tag
                )
                start = end
        x = 10 + width * (self.index + 0.5) / total
        self.slider.create_line(x, 3, x, 25, fill="#1769d2", width=3, tags="position")
        missing = total - sum(marked)
        current = "已标注" if marked[self.index] else "未标注"
        self.review_status.set(
            f"进度条：红色 = 未人工标注，绿色 = 已标注，蓝线 = 当前帧   未标注 {missing}/{total}   当前帧：{current}"
        )

    def toggle(self):
        self.playing = not self.playing
        self.play_button.config(text="暂停" if self.playing else "播放")
        if self.playing:
            if self.index >= len(self.files) - 1:
                self.index = 0
                self.render()
            self._sync_play_start()
            self.tick()
        elif self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None

    def tick(self):
        self.timer = None
        if not self.playing:
            return
        if self.timeline_mode and self.frame_times:
            pos = time.perf_counter() - self.play_start
            if pos >= self.duration:
                self.index = len(self.files) - 1
                self.render()
                self.playing = False
                self.play_button.config(text="播放")
                return
            target = self.index
            while (target + 1 < len(self.frame_times)
                   and self.frame_times[target + 1] <= pos):
                target += 1
            if target != self.index:
                self.index = target
                if self.dragging:
                    self._drag_mark_at_pointer()
                self.render()
            boundary = (self.frame_times[self.index + 1]
                        if self.index + 1 < len(self.frame_times)
                        else self.duration)
            delay = max(1, int((boundary - pos) * 1000))
            self.timer = self.window.after(delay, self.tick)
            return
        if self.index >= len(self.files) - 1:
            self.playing = False
            self.play_button.config(text="播放")
            return
        self.step(1)
        try:
            fps = min(60, max(1, float(self.fps.get())))
        except ValueError:
            fps = 15
        self.timer = self.window.after(int(1000 / fps), self.tick)

    def _sync_play_start(self):
        if self.timeline_mode and self.frame_times:
            self.play_start = time.perf_counter() - self.frame_times[self.index]

    def _preload_frames(self, files):
        """Read the whole sequence once so playback never touches the disk."""
        data = []
        total = len(files)
        for index, path in enumerate(files):
            try:
                data.append(path.read_bytes())
            except OSError as error:
                self.info.set(f"预载图片失败：{path.name}（{error}）")
                data.append(None)
            if index % 50 == 0 or index == total - 1:
                self.info.set(f"正在预载图片：{index + 1} / {total}")
                self.window.update_idletasks()
        self.info.set(f"已预载 {total} 帧到内存")
        return data

    def current_manual(self):
        if self.folder is None:
            return {}
        folder_key = str(self.folder.resolve())
        if folder_key not in self.manual_cache:
            self.manual_cache[folder_key] = read_manual_annotations(self.folder)
        return self.manual_cache[folder_key]

    def start_mark(self, event):
        if self.dragging:
            self.finish_drag()
        elif self.manual_dirty:
            self.flush_manual()
        self._drag_xy = (event.x, event.y)
        self.dragging = self.mark_at(event.x, event.y)
        if not self.dragging:
            self._drag_xy = None

    def drag_mark(self, event):
        if self.dragging:
            self._drag_xy = (event.x, event.y)
            self.mark_at(event.x, event.y)

    def end_mark(self, event):
        self.finish_drag()

    def finish_drag(self):
        if self.dragging:
            self._drag_mark_at_pointer()
        self.dragging = False
        self._drag_xy = None
        self._cancel_overlay_update()
        if self.flush_manual():
            self.render_timeline()
            self._draw_overlays()

    def mark_at(self, canvas_x, canvas_y):
        if not self.files or not self.render_bounds:
            return False
        left, top, width, height, iw, ih = self.render_bounds
        if not (left <= canvas_x < left + width and top <= canvas_y < top + height):
            return False
        x = round((canvas_x - left) * iw / width, 1)
        y = round((canvas_y - top) * ih / height, 1)
        name = self.files[self.index].name
        manual = self.current_manual()
        previous = manual.get(name)
        point = {"x": x, "y": y}
        if previous == point:
            return True
        had_manual = bool(manual)
        manual[name] = point
        self.manual_dirty = True
        if not had_manual:
            self.refresh_selector()
            self.selected.set(self.label_for_folder(self.folder))
        self._schedule_overlay_update()
        return True

    def clear_mark(self):
        if not self.files:
            return
        name = self.files[self.index].name
        manual = self.current_manual()
        if name not in manual:
            return
        manual.pop(name)
        self.queue_manual_save()
        self.manual_dirty = False
        if not manual:
            self.refresh_selector()
            self.selected.set(self.label_for_folder(self.folder))
        self.render()

    def cross(self, x, y, color, label):
        left, top, width, height, iw, ih = self.render_bounds
        sx, sy = left + x * width / iw, top + y * height / ih
        tags = ("overlay",)
        self.canvas.create_oval(sx - 9, sy - 9, sx + 9, sy + 9,
                                outline=color, width=3, tags=tags)
        self.canvas.create_line(sx - 14, sy, sx + 14, sy,
                                fill=color, width=2, tags=tags)
        self.canvas.create_line(sx, sy - 14, sx, sy + 14,
                                fill=color, width=2, tags=tags)
        self.canvas.create_text(
            sx + 14,
            sy - 16,
            text=label,
            anchor="w",
            fill=color,
            font=("Arial", 11, "bold"),
            tags=tags,
        )

    def render(self):
        if not self.files:
            return
        self._cancel_overlay_update()
        self.render_timeline()
        path = self.files[self.index]
        if self.prediction_source.get() == "temporal":
            self.status.set(
                "时序实验：已加载"
                if str(self.folder) in self.temporal_predictions
                else "时序实验：无结果"
            )
        else:
            self.status.set(self.progress.get(str(self.folder), "等待分析"))
        self.frame_label.set(f"第 {self.index + 1} / {len(self.files)} 帧  {path.name}")
        try:
            raw = self.frame_data[self.index] if self.index < len(self.frame_data) else None
            if raw is None:
                self.info.set("图片读取失败：未预载到内存")
                return
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
        except OSError as error:
            self.info.set(f"图片读取失败：{error}")
            return
        iw, ih = image.size
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(cw / iw, ch / ih)
        width, height = max(1, int(iw * scale)), max(1, int(ih * scale))
        left, top = (cw - width) // 2, (ch - height) // 2
        self.render_bounds = (left, top, width, height, iw, ih)
        self.photo = ImageTk.PhotoImage(
            image.resize((width, height), Image.Resampling.LANCZOS)
        )
        self.canvas.delete("all")
        self.canvas.create_image(left, top, image=self.photo, anchor="nw",
                                 tags=("base",))
        self._draw_overlays()

    def _draw_overlays(self):
        if not self.files or not self.render_bounds:
            return
        path = self.files[self.index]
        self.canvas.delete("overlay")
        temporal = self.prediction_source.get() == "temporal"
        detections = (self.temporal_predictions if temporal else self.predictions).get(
            str(self.folder), {}
        )
        detection = detections.get(path.name)
        review = self.current_manual().get(path.name)
        log = self.logs.get(path.name, {})
        if temporal:
            text = (
                "时序实验：无结果"
                if path.name not in detections
                else "时序实验：未找到候选"
            )
        else:
            text = (
                "模型：等待分析" if path.name not in detections else "模型：未找到候选"
            )
        if detection:
            x, y = detection["x"], detection["y"]
            if temporal:
                self.cross(x, y, "#ff3030", "时序实验")
                text = f"时序实验候选：({x:.1f}, {y:.1f})  阶段 {detection['phase']}（可能漂移）"
            else:
                self.cross(x, y, "#ff3030", "模型")
                category = (
                    "white_shape"
                    if detection["class"] == 0
                    else "vortex（涡流，非目标轮廓）"
                )
                text = f"模型候选：({x:.1f}, {y:.1f})  类别 {category}  检测分数 {detection['confidence']:.2f}"
        if self.log_enabled.get() and log.get("pos"):
            self.cross(*log["pos"], "#20a8ff", "日志")
        if review:
            self.cross(review["x"], review["y"], "#ffed00", "人工")
            text += f"  |  人工：({review['x']:.1f}, {review['y']:.1f})"
        self.info.set(text)

    def close(self):
        self.playing = False
        if self.dragging:
            self._drag_mark_at_pointer()
            self.dragging = False
            self._drag_xy = None
        self.flush_manual(sync=True)
        self._cancel_overlay_update()
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.annotation_queue.put(None)
        self.window.destroy()


def parse_args():
    parser = argparse.ArgumentParser(
        description="TimeSaver 测谎录像人工标注工具")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="自动取证目录，默认使用 TimeSaver\\debug")
    parser.add_argument("--model", type=Path, default=MODEL,
                        help="用于候选提示的测谎权重，默认使用已部署生产权重")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ROOT = args.root.expanduser().resolve()
    MODEL = args.model.expanduser().resolve()
    if not ROOT.is_dir():
        raise SystemExit(f"自动取证目录不存在：{ROOT}")
    if not MODEL.is_file():
        raise SystemExit(f"测谎权重不存在：{MODEL}")
    root = tk.Tk()
    Reviewer(root)
    root.mainloop()
