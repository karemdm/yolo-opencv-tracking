"""Stand-ins for OpenCV trackers, captures, writers and the YOLO model."""

from typing import Optional

import cv2
import numpy as np


class FakeTracker:
    """Tracker that replays scripted (ok, box) answers, then repeats the last one."""

    def __init__(self, answers: Optional[list] = None, init_result=None) -> None:
        self.answers = answers or []
        self.init_result = init_result
        self.init_calls: list = []
        self.updates = 0

    def init(self, frame, box):
        self.init_calls.append(box)
        return self.init_result

    def update(self, frame):
        if not self.answers:
            self.updates += 1
            return False, (0, 0, 0, 0)
        index = min(self.updates, len(self.answers) - 1)
        self.updates += 1
        return self.answers[index]


class FakeCapture:
    """Capture over a list of frames."""

    def __init__(self, frames, opened=True, fps=25.0, total=None, can_seek=True) -> None:
        self.frames = list(frames)
        self.opened = opened
        self.fps = fps
        self.total = len(self.frames) if total is None else total
        self.can_seek = can_seek
        self.pos = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.total
        return 0

    def set(self, prop, value):
        if not self.can_seek:
            return False
        self.pos = int(value)
        return True

    def grab(self):
        if self.pos >= len(self.frames):
            return False
        self.pos += 1
        return True

    def read(self):
        if self.pos >= len(self.frames):
            return False, None
        frame = self.frames[self.pos].copy()
        self.pos += 1
        return True, frame

    def release(self):
        self.released = True


class FakeWriter:
    """Writer that stores what it receives."""

    def __init__(self, path, fourcc, fps, size, opened=True) -> None:
        self.args = (path, fourcc, fps, size)
        self.opened = opened
        self.frames: list = []
        self.released = False

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


def blank_frame(width: int = 100, height: int = 80) -> np.ndarray:
    """Return a black BGR frame."""
    return np.zeros((height, width, 3), dtype=np.uint8)
