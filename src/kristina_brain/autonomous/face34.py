"""Experimental local appearance matching for explicitly enrolled profiles.

The caller owns camera access and profile persistence. No images or landmarks
are retained here. This matcher cannot establish liveness or authenticate users.
"""
from __future__ import annotations

import math
from functools import lru_cache
from importlib import import_module
from operator import mul
from pathlib import Path
from statistics import median
from typing import Any

from .camera33 import Box, _boxes, _detector, _overlap

VERSION = "eyes-hog-ltp-v1"
DIM = 8 * 8 * (8 + 16)
MIN_SAMPLES = 3
# Engineering defaults for a frontal, close-range camera, not probabilities.
_MIN_SCORE = .92
_MARGIN = .07


@lru_cache(maxsize=1)
def _cascades(cv: Any) -> tuple[Any, list[Any]]:
    folders = [Path("/usr/share/opencv4/haarcascades"), Path("/usr/share/opencv/haarcascades")]
    packaged = getattr(getattr(cv, "data", None), "haarcascades", None)
    if packaged:
        folders.insert(0, Path(packaged))
    eyes = []
    for name in ("eye", "eye_tree_eyeglasses"):
        for folder in folders:
            path = folder / f"haarcascade_{name}.xml"
            if path.is_file():
                cascade = cv.CascadeClassifier(str(path))
                if not cascade.empty():
                    eyes.append(cascade)
                    break
    if not eyes:
        raise RuntimeError("Не найден каскад OpenCV для глаз. Проверьте установку opencv-data.")
    return _detector(cv, "alt2"), eyes


def _landmarks(cv: Any, crop: Any, detectors: list[Any]) -> tuple[float, float, float, float] | None:
    h, w = crop.shape
    unit = min(h, w)
    roi = crop[:round(h * .60)]
    for detector in detectors:
        rects = detector.detectMultiScale(
            roi, scaleFactor=1.08, minNeighbors=5,
            minSize=(round(unit * .13),) * 2, maxSize=(round(unit * .39),) * 2,
        )
        points = sorted((float(x) + a / 2, float(y) + b / 2) for x, y, a, b in rects)
        if len(points) != 2:
            continue
        (lx, ly), (rx, ry) = points
        if (.12*w <= lx <= .43*w and .57*w <= rx <= .88*w and .27*w <= rx-lx <= .56*w
                and .20*h <= min(ly, ry) <= max(ly, ry) <= .52*h and abs(ly-ry) <= .26*(rx-lx)):
            return lx, ly, rx, ry
    return None


def _descriptor(cv: Any, patch: Any) -> list[float] | None:
    np = import_module("numpy")

    # Area pooling on a fixed 8 x 8 grid. Discard the outer corners to avoid hair and background.
    smooth = cv.GaussianBlur(patch, (5, 5), 1.1).astype(np.float32)
    residual = np.abs(smooth - cv.GaussianBlur(smooth, (0, 0), 4))
    contrast = np.maximum(6., cv.GaussianBlur(residual, (0, 0), 4))
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0) / contrast
    gy = cv.Sobel(smooth, cv.CV_32F, 0, 1) / contrast
    yy, xx = np.mgrid[:80, :80]
    mask = ((xx - 39.5) / 36) ** 2 + ((yy - 39.5) / 36) ** 2 <= 1

    def pool(channel: Any) -> Any:
        return cv.resize(channel * mask, (8, 8), interpolation=cv.INTER_AREA)

    gradients: list[Any] = []
    texture: list[Any] = []
    for step in range(8):
        angle = step * math.pi / 4
        dx, dy = math.cos(angle), math.sin(angle)
        gradients.append(pool(np.maximum(0, gx * dx + gy * dy)))
        shift = (round(dy * 3), round(dx * 3))
        delta = (np.roll(smooth, shift, axis=(0, 1)) - smooth) / contrast
        texture.extend((pool(np.clip(delta - .35, 0, 1)), pool(np.clip(-delta - .35, 0, 1))))
    parts = []
    for channels in (gradients, texture):
        features = np.stack(channels, axis=0)
        features -= features.mean(axis=0)
        norm = np.linalg.norm(features)
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        parts.append(features.ravel() / (norm * math.sqrt(2)))
    return [float(value) for value in np.concatenate(parts)]


def extract(cv: Any, frame: Any, box: Box) -> list[float] | None:
    """Recheck the single frontal face and align both eyes to (22,26) and (58,26)."""
    np = import_module("numpy")

    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    try:
        rows, cols = frame.shape[:2]
        x, y, w, h = map(int, box)
        if min(x, y) < 0 or x+w > cols or y+h > rows or min(w, h) < 88:
            return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        crop = gray[y:y+h, x:x+w]
        if not 35 <= crop.mean() <= 224 or crop.std() < 14 or np.mean((crop < 4) | (crop > 251)) > .18:
            return None
        verify, eye_models = _cascades(cv)
        raw = verify.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
        faces = _boxes(raw, rows, cols)
        if len(faces) != 1 or _overlap((x, y, w, h), faces[0]) < .55:
            return None
        eyes = _landmarks(cv, crop, eye_models)
        if eyes is None:
            return None
        lx, ly, rx, ry = eyes
        dx, dy = rx - lx, ry - ly
        scale = 36 / (dx * dx + dy * dy)
        a, b = dx * scale, dy * scale
        u, v = x + lx, y + ly
        transform = np.array([[a, b, 22-a*u-b*v], [-b, a, 26+b*u-a*v]])
        bounds = np.array([[[0, 0], [79, 0], [0, 79], [79, 79]]], dtype=np.float32)
        corners = cv.transform(bounds, cv.invertAffineTransform(transform))
        if np.any(corners < 0) or np.any(corners >= [cols-1, rows-1]):
            return None
        patch = cv.warpAffine(gray, transform, (80, 80))
        if cv.Laplacian(patch, cv.CV_32F).var() < 12:
            return None
        return _descriptor(cv, patch)
    except (cv.error, ValueError, TypeError, OverflowError):
        return None


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(map(mul, a, b)))


def _valid(v: list[float]) -> bool:
    try:
        return (isinstance(v, list) and len(v) == DIM
                and all(type(x) in (float, int) and math.isfinite(x) for x in v)
                and abs(_dot(v, v) - 1) < 1e-4)
    except (ValueError, TypeError, OverflowError):
        return False


def similar(a: list[float], b: list[float]) -> bool:
    return _valid(a) and _valid(b) and _dot(a, b) >= _MIN_SCORE


def identify(vector: list[float], profiles: dict[str, list[list[float]]]) -> str | None:
    """Require absolute similarity, multiple votes, and separation from every competitor."""
    if not _valid(vector):
        return None
    ranked = []
    for name, samples in profiles.items():
        if not isinstance(name, str) or not name or not isinstance(samples, list) or not samples:
            return None
        if not all(_valid(v) for v in samples):
            return None
        scores = [_dot(vector, v) for v in samples]
        support = sum(s >= _MIN_SCORE for s in scores)
        ranked.append((median(scores), support, name))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    score, support, best = ranked[0]
    if support < MIN_SAMPLES or score < _MIN_SCORE:
        return None
    if len(ranked) > 1 and score - ranked[1][0] < _MARGIN:
        return None
    return best
