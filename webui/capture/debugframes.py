"""Load and cycle through still frames used by the standalone debug mode."""
from pathlib import Path

import cv2
import numpy as np


_IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})


class DebugFrameSequence:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        files = sorted(
            (
                path for path in self.directory.iterdir()
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        if not files:
            self.frames = (("空白画面", np.zeros((768, 1366, 3), dtype=np.uint8)),)
            self.index = 0
            return

        self.frames = []
        for path in files:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"调试截图无法读取：{path}")
            self.frames.append((path.name, frame))
        self.frames = tuple(self.frames)
        self.index = 0

    @property
    def count(self):
        return len(self.frames)

    def next_frame(self):
        index = self.index
        name, frame = self.frames[index]
        self.index = (index + 1) % self.count
        return frame.copy(), name, index + 1, self.count
