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

from .align341 import Pair
from .align341 import landmarks as _landmarks
from .camera33 import Box, _boxes, _detector, _overlap
from .pose3421 import Pose, measure

VERSION = "eyes-hog-ltp-v1"
DIM = 8 * 8 * (8 + 16)
MIN_SAMPLES = 3
VIEW_SIZE = 6
MAX_VIEWS = 4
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


def _balance(cv: Any, patch: Any) -> Any:
    """Attenuate broad side illumination only. Keep high-frequency facial texture."""
    np = import_module("numpy")
    raw = patch.astype(np.float32)
    intensity = np.log(raw + 3)
    field = cv.GaussianBlur((intensity[:, ::-1] - intensity) * .5, (0, 0), 5.)
    if np.percentile(np.abs(field[12:66, 10:70]), 75) < .064:
        return patch
    return np.clip(raw * np.exp(np.clip(field, -.45, .45)), 0, 255)


def _native_landmarks(crop: Any, detectors: list[Any]) -> Pair | None:
    """Stage 34 alignment, for comparison with the initial enrollment only."""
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


def _warp(cv: Any, gray: Any, x: int, y: int, eyes: Pair, diagnostics: dict[str, str] | None) -> Any:
    np = import_module("numpy")
    rows, cols = gray.shape
    lx, ly, rx, ry = eyes
    dx, dy = rx - lx, ry - ly
    scale = 36 / (dx * dx + dy * dy)
    a, b = dx * scale, dy * scale
    u, v = x + lx, y + ly
    transform = np.array([[a, b, 22-a*u-b*v], [-b, a, 26+b*u-a*v]])
    bounds = np.array([[[0, 0], [79, 0], [0, 79], [79, 79]]], dtype=np.float32)
    corners = cv.transform(bounds, cv.invertAffineTransform(transform))
    if diagnostics is not None:
        diagnostics["reason"] = "border"
    if np.any(corners < 0) or np.any(corners >= [cols-1, rows-1]):
        return None
    patch = cv.warpAffine(gray, transform, (80, 80))
    if diagnostics is not None:
        diagnostics["reason"] = "blur"
    if cv.Laplacian(patch, cv.CV_32F).var() < 12:
        return None
    return patch


def extract(cv: Any, frame: Any, box: Box, *, diagnostics: dict[str, str] | None = None,
            native: list[float] | None = None, retry_empty: bool = True,
            pose: list[Pose] | None = None, checks: dict[str, bool] | None = None) -> list[float] | None:
    """Recheck the single frontal face and align both eyes to (22,26) and (58,26)."""
    np = import_module("numpy")

    if checks is not None:
        checks.clear()
    if pose is not None:
        pose.clear()
    if native is not None:
        native.clear()
    if diagnostics is not None:
        diagnostics["reason"] = "invalid"
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    try:
        rows, cols = frame.shape[:2]
        x, y, w, h = map(int, box)
        if diagnostics is not None:
            diagnostics["reason"] = "size"
        if min(x, y) < 0 or x+w > cols or y+h > rows or min(w, h) < 88:
            return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        crop = gray[y:y+h, x:x+w]
        if diagnostics is not None:
            diagnostics["reason"] = "light"
        if not 35 <= crop.mean() <= 224 or crop.std() < 14 or np.mean((crop < 4) | (crop > 251)) > .18:
            return None
        verify, eye_models = _cascades(cv)
        raw = verify.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
        faces = _boxes(raw, rows, cols)
        if not faces and retry_empty:
            # Search the full frame at a finer scale only on a complete miss.
            # Never use a second pass to overrule a different or additional face.
            raw = verify.detectMultiScale(gray, scaleFactor=1.04, minNeighbors=4, minSize=(36, 36))
            faces = _boxes(raw, rows, cols)
        if len(faces) != 1 or _overlap((x, y, w, h), faces[0]) < .55:
            if checks is not None:
                checks["verification"] = False
            if diagnostics is not None:
                diagnostics["reason"] = ("verify_empty" if not faces else
                                         "verify_multiple" if len(faces) > 1 else "verify_offset")
            return None
        if checks is not None:
            checks["verification"] = True
        eyes = _landmarks(cv, crop, eye_models, diagnostics=diagnostics)
        if checks is not None:
            checks["eyes"] = eyes is not None
        if eyes is None:
            return None
        if pose is not None:
            try:
                pose.append(measure(cv, crop, eyes))
            except (cv.error, ValueError, TypeError):
                pass  # Optional measurements never veto a valid identity match.
        patch = _warp(cv, gray, x, y, eyes, diagnostics)
        if patch is None:
            return None
        if diagnostics is not None:
            diagnostics["reason"] = "texture"
        result = _descriptor(cv, _balance(cv, patch))
        if result is not None and native is not None:
            pair = _native_landmarks(crop, eye_models)
            if pair is not None and all(abs(a-b) <= .055 * min(w, h) for a, b in zip(pair, eyes, strict=True)):
                raw = _warp(cv, gray, x, y, pair, None)
                if raw is not None:
                    native.extend(_descriptor(cv, raw) or [])
        if result is not None and diagnostics is not None:
            diagnostics.clear()
        return result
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
    """Old API. Never pool votes across views or compete against a second view of oneself."""
    return match(vector, profiles)[0]


def match(vector: list[float], profiles: dict[str, list[list[float]]], *,
          native: list[float] | None = None) -> tuple[str | None, str]:
    """Return the identity plus an aggregate diagnostic category, without exposing scores."""
    who, reason, _ = compare(vector, profiles, native=native)
    return who, reason


def compare(vector: list[float], profiles: dict[str, list[list[float]]], *,
            native: list[float] | None = None, current: str | None = None,
            measurements: dict[str, float] | None = None) -> tuple[str | None, str, bool]:
    """Optionally measure the requested profile without changing the competition."""
    if measurements is not None:
        measurements.clear()
    if not _valid(vector) or (native is not None and not _valid(native)):
        return None, "invalid", False
    measured: dict[str, float] | None = None
    ranked = []
    candidates = set()
    for name, samples in profiles.items():
        if (not isinstance(name, str) or not name or not isinstance(samples, list) or not samples
                or len(samples) > MAX_VIEWS * VIEW_SIZE
                or (len(samples) > VIEW_SIZE and len(samples) % VIEW_SIZE)
                or not all(_valid(v) for v in samples)):
            return None, "invalid", False
        views = []
        for first in range(0, len(samples), VIEW_SIZE):
            scores = [_dot(vector, v) for v in samples[first:first + VIEW_SIZE]]
            views.append((median(scores), sum(s >= _MIN_SCORE for s in scores), first == 0))
        best_score, support, original = max(views)
        original_score = views[0][0]
        reason = "original" if original else "additional"
        if native is not None:
            # Keep each route's votes independent. Competing identities still
            # count toward the margin, even if only one route accepts them.
            scores = [_dot(native, v) for v in samples[:VIEW_SIZE]]
            legacy = median(scores), sum(s >= _MIN_SCORE for s in scores)
            original_score = max(original_score, legacy[0])
            if legacy[0] >= _MIN_SCORE and legacy[1] >= MIN_SAMPLES:
                reason = "both" if best_score >= _MIN_SCORE and support >= MIN_SAMPLES else "native_only"
            best_score, support = max((best_score, support), legacy)
        if best_score >= _MIN_SCORE and support >= MIN_SAMPLES:
            candidates.add(name)
        ranked.append((best_score, support, name, reason))
        if measurements is not None and name == current:
            # The original view alone has a second alignment route.
            measured = {"score": best_score, "original": original_score}
            if len(views) > 1:
                measured["additional"] = max(view[0] for view in views[1:])
    if not ranked:
        return None, "empty", False
    ranked.sort(reverse=True)
    if measurements is not None and measured is not None:
        measurements.update(measured)
        if len(ranked) > 1:
            runner = ranked[1] if ranked[0][2] == current else ranked[0]
            measurements["margin"] = measured["score"] - runner[0]
    score, support, best, reason = ranked[0]
    separated = len(ranked) == 1 or score - ranked[1][0] >= _MARGIN
    if support < MIN_SAMPLES or score < _MIN_SCORE:
        near_current = .85 <= score < _MIN_SCORE and best == current and separated
        return None, "low" if score < .85 else "near", near_current
    if (native is not None and len(candidates) > 1) or not separated:
        return None, "conflict", False
    return best, reason, False
