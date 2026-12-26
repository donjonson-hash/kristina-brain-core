"""Stateless, multiscale eye localization within one prevalidated face crop."""
from __future__ import annotations

import math
from importlib import import_module
from statistics import median
from typing import Any

Pair = tuple[float, float, float, float]


def _plausible(left: tuple[float, float], right: tuple[float, float], size: int) -> bool:
    lx, ly = left
    rx, ry = right
    return (
        .12 * size <= lx <= .43 * size and .57 * size <= rx <= .88 * size
        and .27 * size <= rx - lx <= .56 * size
        and .20 * size <= min(ly, ry) <= max(ly, ry) <= .52 * size
        and abs(ly - ry) <= .26 * (rx - lx)
    )


def _refine(crop: Any, px: float, py: float, radius: int) -> tuple[float, float]:
    """Move partway toward the local dark center, never estimate a missing eye."""
    np = import_module("numpy")
    x, y = round(px), round(py)
    patch = crop[y-radius:y+radius+1, x-radius:x+radius+1]
    if patch.shape != (2*radius + 1, 2*radius + 1):
        return px, py
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    weights = np.exp(-.5 * (dx*dx + dy*dy) / (.64 * radius)**2) * np.maximum(patch.mean() - patch, 0)**2
    total = float(weights.sum())
    if total < 1.:
        return px, py
    cx, cy = x + float((weights * dx).sum()) / total, y + float((weights * dy).sum()) / total
    return (px + cx) / 2, (py + cy) / 2


def _split_votes(cv: Any, crop: Any, detectors: list[Any]) -> list[Pair] | None:
    """Only accept two observed eyes in disjoint native-resolution regions."""
    h, w = crop.shape
    unit = min(h, w)
    votes: list[Pair] = []
    for detector in detectors:
        for equalize in (False, True):
            centers = []
            for start, end in ((0, w // 2), (w // 2, w)):
                region = crop[:round(.60*h), start:end]
                if equalize:
                    region = cv.equalizeHist(region)
                hits = detector.detectMultiScale(
                    region, scaleFactor=1.06, minNeighbors=5,
                    minSize=(round(unit * .13),) * 2, maxSize=(round(unit * .39),) * 2,
                )
                if len(hits) > 1:
                    return None
                if not len(hits):
                    break
                x, y, width, height = hits[0]
                centers.append((start + float(x) + width/2, float(y) + height/2))
            if len(centers) != 2:
                continue
            (lx, ly), (rx, ry) = centers
            # Require a tighter separation when the full-face detector had no pair.
            if .28*w <= rx-lx <= .47*w and _plausible((lx, ly*w/h), (rx, ry*w/h), w):
                votes.append((lx, ly, rx, ry))
    return votes


def landmarks(cv: Any, crop: Any, detectors: list[Any], *,
              diagnostics: dict[str, str] | None = None) -> Pair | None:
    """Return left/right coordinates in the original gray crop, or refuse ambiguous evidence."""
    if diagnostics is not None:
        diagnostics["reason"] = "eyes_missing"
    h, w = crop.shape
    if min(h, w) < 88 or max(h, w) > 1.2 * min(h, w) or not detectors:
        return None
    votes: list[Pair] = []
    extra_candidates = False
    for size in (152, 192, 224):
        view = cv.resize(crop, (size, size), interpolation=cv.INTER_AREA if w > size else cv.INTER_LINEAR)
        for attempt in range(2):
            if attempt:
                view = cv.equalizeHist(view)
            roi = view[:round(size * .60)]
            for detector in detectors:
                rects = detector.detectMultiScale(
                    roi, scaleFactor=1.08, minNeighbors=5,
                    minSize=(round(size * .13),) * 2, maxSize=(round(size * .39),) * 2,
                )
                if len(rects) < 2:
                    continue
                centers = sorted((float(x) + width/2, float(y) + height/2) for x, y, width, height in rects)
                pairs = [(a, b) for a in centers for b in centers if _plausible(a, b, size)]
                if len(pairs) > 1:
                    if diagnostics is not None:
                        diagnostics["reason"] = "eyes_multiple"
                    return None
                extra_candidates |= len(centers) > 2
                if not pairs or len(centers) > 2:
                    continue
                (lx, ly), (rx, ry) = pairs[0]
                votes.append((lx*w/size, ly*h/size, rx*w/size, ry*h/size))
                break
            else:
                continue
            break
    if not votes:
        fallback = None if extra_candidates else _split_votes(cv, crop, detectors)
        if fallback is None:
            if diagnostics is not None:
                diagnostics["reason"] = "eyes_multiple"
            return None
        if not fallback:
            return None
        votes = fallback
    # Never average two distinct interpretations of the crop into an invented pair.
    columns = list(zip(*votes, strict=True))
    if any(max(v) - min(v) > .055 * min(h, w) for v in columns):
        if diagnostics is not None:
            diagnostics["reason"] = "eyes_conflict"
        return None
    if diagnostics is not None:
        diagnostics.pop("reason", None)
    lx, ly, rx, ry = (median(v) for v in columns)
    radius = round(math.hypot(rx - lx, ry - ly) * .16)
    return (*_refine(crop, lx, ly, radius), *_refine(crop, rx, ry, radius))
