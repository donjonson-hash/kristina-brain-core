"""Transient image measurements. No inference of identity, gaze or eyelid state."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .align341 import Pair


@dataclass(frozen=True)
class Pose:
    offset: float  # Fraction of crop width, positive to image right.
    roll: float  # Degrees, positive clockwise in image coordinates.
    eye_detail: float  # Bilateral dark-centre contrast in [0, 1].


def measure(cv: Any, crop: Any, eyes: Pair) -> Pose:
    """Measure two already located eyes in a grayscale face crop.

    Contrast is a visibility cue only. Shadows, glasses and landmark error
    also change it. Neither low nor high contrast establishes an eye state.
    """
    import numpy as np  # type: ignore[import-not-found]  # numpy is optional: only the vision path needs it

    if crop.ndim != 2 or crop.dtype != np.uint8:
        raise ValueError("Expected an 8-bit grayscale face crop")
    h, w = crop.shape
    lx, ly, rx, ry = map(float, eyes)
    if not (0 <= lx < rx < w and 0 <= ly < h and 0 <= ry < h):
        raise ValueError("Expected ordered eye centres inside the crop")
    dx, dy = rx - lx, ry - ly
    # One patch pixel spans 1/50 of the eye separation along the eye line.
    a, b = dx / 50, dy / 50

    def contrast(x: float, y: float) -> float:
        transform = np.array([[a, -b, x - 10*a + 4*b], [b, a, y - 10*b - 4*a]])
        patch = cv.warpAffine(crop, transform, (21, 9), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                              borderMode=cv.BORDER_REPLICATE)
        centre = float(patch[:, 7:14].mean())
        sides = float(patch[:, :5].mean() + patch[:, -5:].mean()) / 2
        return max(0., sides - centre) / max(1., sides + centre)

    detail = math.sqrt(contrast(lx, ly) * contrast(rx, ry))
    return Pose((lx + rx - w) / (2*w), math.degrees(math.atan2(dy, dx)), detail)
