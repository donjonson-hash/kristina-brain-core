"""Local camera. Stage 34 optionally extracts a descriptor from a single frame in memory."""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from zlib import crc32

from .mock import Region, Sample

_INSTALL = "Установите 'opencv-python-headless>=4.8,<5' либо системные python3-opencv 4.x и opencv-data."


def _detector(cv: Any, name: str = "default") -> Any:
    if not callable(getattr(cv, "CascadeClassifier", None)):
        raise RuntimeError(f"В этой сборке OpenCV нет CascadeClassifier. {_INSTALL}")
    roots = [Path("/usr/share/opencv4/haarcascades"), Path("/usr/share/opencv/haarcascades")]
    bundled = getattr(getattr(cv, "data", None), "haarcascades", None)
    if bundled:
        roots.insert(0, Path(bundled))
    for root in roots:
        path = root / f"haarcascade_frontalface_{name}.xml"
        if path.is_file():
            try:
                cascade = cv.CascadeClassifier(str(path))
                if not cascade.empty():
                    return cascade
            except cv.error:
                continue
    raise RuntimeError(f"Не найден рабочий каскад OpenCV для лиц. {_INSTALL}")


Box = tuple[int, int, int, int]


def _overlap(a: Box, b: Box) -> float:
    x, y, w, h = a
    i, j, u, v = b
    width = max(0, min(x + w, i + u) - max(x, i))
    height = max(0, min(y + h, j + v) - max(y, j))
    intersection = width * height
    return intersection / (w * h + u * v - intersection)


def _boxes(raw: Any, rows: int, cols: int) -> list[Box]:
    result: list[Box] = []
    for rect in raw:
        x, y, w, h = map(int, rect)
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > cols or y + h > rows:
            raise ValueError("Invalid face rectangle")
        box = x, y, w, h
        if not any(_overlap(box, previous) >= .80 for previous in result):
            result.append(box)
    return result


class Camera:
    """One explicitly opened device. No identity, previews, frame history or files."""

    def __init__(self, index: int = 0, *,
                 describe: Callable[[Any, Any, Box], list[float] | None] | None = None) -> None:
        if type(index) is not int or not 0 <= index < 2**31:
            raise ValueError("Индекс локальной камеры должен быть целым неотрицательным числом.")
        self._index = index
        self._describe = describe
        self.vector: list[float] | None = None
        self.box: Box | None = None
        self._capture: Any = None
        self._cv: Any = None
        self._detector: Any = None
        self._verifier: Any = None
        self.stats: Counter[str] = Counter()

    def __enter__(self) -> Self:
        if self._capture is not None:
            raise RuntimeError("Камера уже открыта.")
        try:
            cv = import_module("cv2")
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Для камеры нужен OpenCV. {_INSTALL}") from exc
        self._cv = cv
        self._detector = _detector(cv)
        self._verifier = _detector(cv, "alt2")
        self.stats.clear()
        message = f"Камера {self._index} недоступна. Проверьте индекс, разрешения и другие приложения."
        try:
            capture = cv.VideoCapture(self._index)
        except (cv.error, OSError) as exc:
            raise RuntimeError(message) from exc
        try:
            opened = capture.isOpened()
        except (cv.error, OSError) as exc:
            capture.release()
            raise RuntimeError(message) from exc
        if not opened:
            capture.release()
            raise RuntimeError(message)
        self._capture = capture
        return self

    def __exit__(self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        self.vector = None
        self.box = None
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()

    def measure_stream(self, seconds: float) -> dict[str, int | float | str]:
        """Measure the active device before any resizing, detection or polling delay."""
        capture, cv = self._capture, self._cv
        if capture is None:
            raise RuntimeError("Камера закрыта.")
        try:
            backend = str(capture.getBackendName())
            fps = float(capture.get(cv.CAP_PROP_FPS))
        except (cv.error, OSError, AttributeError, TypeError, ValueError):
            backend, fps = "unknown", 0.
        previous = None
        valid = errors = invalid = repeated = changes = width = height = 0
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            try:
                ok, frame = capture.read()
            except (cv.error, OSError):
                ok, frame = False, None
            if not ok or frame is None:
                errors += 1
                previous = None
                time.sleep(.02)
                continue
            if (frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 48
                    or frame.dtype.name != "uint8"):
                invalid += 1
                previous = None
                continue
            if valid and frame.shape[:2] != (height, width):
                changes += 1
            height, width = frame.shape[:2]
            current = crc32(frame if frame.flags.c_contiguous else frame.tobytes())
            repeated += int(current == previous)
            previous = current
            valid += 1
        elapsed = time.monotonic() - start
        return dict(backend=backend, width=width, height=height, valid=valid, read_errors=errors,
                    invalid=invalid, repeated=repeated, size_changes=changes,
                    reported_fps=round(fps, 2) if 0 < fps < 1000 else 0.,
                    measured_fps=round(valid / max(.001, elapsed), 2))

    def sample(self) -> Sample:
        self.vector = None
        self.box = None
        if self._capture is None:
            raise RuntimeError("Сначала откройте камеру через with Camera(...).")
        cv = self._cv
        try:
            ok, frame = self._capture.read()
        except (cv.error, OSError):
            return Sample(quality="unavailable")
        if not ok or frame is None:
            return Sample(quality="unavailable")
        try:
            height, width, channels = frame.shape
            if channels != 3 or min(height, width) < 48 or frame.dtype.name != "uint8":
                return Sample(quality="unknown")
            if width > 640:
                frame = cv.resize(frame, (640, round(height * 640 / width)), interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            # A covered lens or a blank image is not evidence of an empty scene.
            if not 15 <= gray.mean() <= 240 or gray.std() < 4:
                return Sample(quality="unknown")
            raw = self._detector.detectMultiScale(
                cv.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(36, 36),
            )
            rows, cols = gray.shape
            faces = _boxes(raw, rows, cols)
            if not faces:
                return Sample(quality="no_detection")
            if len(raw) > 1:
                self.stats["multi_raw"] += 1
                if len(faces) == 1:
                    self.stats["duplicate"] += 1
                else:
                    # Verify the entire unenhanced frame with a different cascade.
                    # Never choose a face just because it is larger or more central.
                    other = self._verifier.detectMultiScale(
                        gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36),
                    )
                    checks = _boxes(other, rows, cols)
                    # Each claimed face needs a different rectangle in BOTH passes.
                    # Two disjoint edges exist iff both sets of endpoints have size >= 2.
                    primary, secondary = set(), set()
                    for i, first in enumerate(faces):
                        for j, second in enumerate(checks):
                            if _overlap(first, second) >= .40:
                                primary.add(i)
                                secondary.add(j)
                    if len(primary) >= 2 and len(secondary) >= 2:
                        self.stats["multi_verified"] += 1
                        return Sample(quality="ambiguous")
                    if len(primary) != 1 or len(secondary) != 1:
                        self.stats["inconclusive"] += 1
                        return Sample(quality="unknown")
                    if len(checks) >= 2:
                        self.stats["different_locations"] += 1
                    self.stats["one_verified"] += 1
                    faces = [faces[primary.pop()]]
            x, _, w, _ = faces[0]
            center = (x + w / 2) / cols
            region = Region.LEFT if center < 1 / 3 else Region.RIGHT if center >= 2 / 3 else Region.CENTER
            if self._describe is not None:
                self.vector = self._describe(cv, frame, faces[0])
                self.box = faces[0]
            return Sample(region=region, quality="single")
        except (cv.error, AttributeError, ValueError, TypeError, OverflowError):
            return Sample(quality="unknown")
