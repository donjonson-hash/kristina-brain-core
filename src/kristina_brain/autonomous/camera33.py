"""Optional local camera. Only the quality and horizontal third leave the adapter."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from .mock import Region, Sample

_INSTALL = "Установите 'opencv-python-headless>=4.8,<5' либо системные python3-opencv 4.x и opencv-data."


def _detector(cv: Any) -> Any:
    if not callable(getattr(cv, "CascadeClassifier", None)):
        raise RuntimeError(f"В этой сборке OpenCV нет CascadeClassifier. {_INSTALL}")
    roots = [Path("/usr/share/opencv4/haarcascades"), Path("/usr/share/opencv/haarcascades")]
    bundled = getattr(getattr(cv, "data", None), "haarcascades", None)
    if bundled:
        roots.insert(0, Path(bundled))
    for root in roots:
        path = root / "haarcascade_frontalface_default.xml"
        if path.is_file():
            try:
                cascade = cv.CascadeClassifier(str(path))
                if not cascade.empty():
                    return cascade
            except cv.error:
                continue
    raise RuntimeError(f"Не найден рабочий каскад OpenCV для лиц. {_INSTALL}")


class Camera:
    """One explicitly opened device. No identity, previews, frame history or files."""

    def __init__(self, index: int = 0) -> None:
        if type(index) is not int or not 0 <= index < 2**31:
            raise ValueError("Индекс локальной камеры должен быть целым неотрицательным числом.")
        self._index = index
        self._capture: Any = None
        self._cv: Any = None
        self._detector: Any = None

    def __enter__(self) -> Self:
        if self._capture is not None:
            raise RuntimeError("Камера уже открыта.")
        try:
            cv = import_module("cv2")
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Для камеры нужен OpenCV. {_INSTALL}") from exc
        self._cv = cv
        self._detector = _detector(cv)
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
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()

    def sample(self) -> Sample:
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
            faces = self._detector.detectMultiScale(
                cv.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(36, 36),
            )
            if not len(faces):
                return Sample(quality="no_detection")
            if len(faces) != 1:
                return Sample(quality="ambiguous")
            x, y, w, h = map(int, faces[0])
            rows, cols = gray.shape
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > cols or y + h > rows:
                return Sample(quality="unknown")
            center = (x + w / 2) / cols
            region = Region.LEFT if center < 1 / 3 else Region.RIGHT if center >= 2 / 3 else Region.CENTER
            return Sample(region=region, quality="single")
        except (cv.error, AttributeError, ValueError, TypeError, OverflowError):
            return Sample(quality="unknown")
