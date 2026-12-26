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


def landmarks(cv: Any, crop: Any, detectors: list[Any]) -> Pair | None:
    """Return left/right coordinates in the original gray crop, or refuse ambiguous evidence."""
    h, w = crop.shape
    if min(h, w) < 88 or max(h, w) > 1.2 * min(h, w) or not detectors:
        return None
    votes: list[Pair] = []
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
                    return None
                if not pairs or len(centers) > 2:
                    continue
                (lx, ly), (rx, ry) = pairs[0]
                votes.append((lx*w/size, ly*h/size, rx*w/size, ry*h/size))
                break
            else:
                continue
            break
    if not votes:
        return None
    # Never average two distinct interpretations of the crop into an invented pair.
    columns = list(zip(*votes, strict=True))
    if any(max(v) - min(v) > .055 * min(h, w) for v in columns):
        return None
    lx, ly, rx, ry = (median(v) for v in columns)
    radius = round(math.hypot(rx - lx, ry - ly) * .16)
    return (*_refine(crop, lx, ly, radius), *_refine(crop, rx, ry, radius))
