"""Frame-level synthetic comparison. No real camera, user profile or persistent storage.

Run from the project root: PYTHONPATH=src .venv33/bin/python -B tests/bench341.py
The three protocols reuse the same 168 frames per series. Do not add their denominators.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from functools import partial
from inspect import signature
from itertools import product
from unittest.mock import patch

import cv2
import numpy as np
from test_face34 import ExtractionTests

from kristina_brain.autonomous import face34
from kristina_brain.autonomous.camera33 import Camera

ANGLES = (-12, -8, -4, 0, 4, 8, 12)
SCALES = (.65, .82, 1., 1.15)
LIGHT = ((.64, 5), (.98, 4), (1.15, 8))
ENROLL = ((1., 0), (.88, 25), (1.05, 2), (.99, 2), (.98, 1), (1., 2))
SERIES = {"uniform": (0., 0.), "moderate": (.15, 2.), "shadow_noise": (.30, 5.)}


def benchmark(matcher=face34, enrollment=None, *, series="uniform"):
    """Supply a different enrollment module to test an upgrade with old descriptors."""
    cv2.setNumThreads(1)
    shade, sigma = SERIES[series]
    rng = np.random.default_rng(341)
    # A moving shadow boundary across the face, plus repeatable sensor noise.
    x = np.arange(250)[None, :, None]
    images = {"A": ExtractionTests.portrait(), "B": ExtractionTests.portrait(34, 25, 17, 40, -70)}
    protocols = {
        "known_pair": Counter(correct=0, wrong=0, rejected=0, unusable=0),
        "known_single": Counter(correct=0, wrong=0, rejected=0, unusable=0),
        "stranger_single": Counter(false_accept=0, rejected=0, unusable=0),
    }
    breakdown = defaultdict(Counter)
    failures = Counter()
    diagnostics = {}
    describe = matcher.extract
    if "diagnostics" in signature(describe).parameters:
        describe = partial(describe, diagnostics=diagnostics)
    native = []
    compatibility = "native" in signature(matcher.extract).parameters
    if compatibility:
        describe = partial(describe, native=native)

    def identify(vector, profiles):
        if compatibility:
            return matcher.match(vector, profiles, native=native or None)[0]
        return matcher.identify(vector, profiles)

    enrolled = {}
    with patch.object(cv2, "VideoCapture") as capture:
        with Camera(describe=(enrollment or matcher).extract) as cam:
            for name, image in images.items():
                samples = []
                for gain, offset in ENROLL:
                    capture.return_value.read.return_value = True, cv2.convertScaleAbs(image, alpha=gain, beta=offset)
                    if cam.sample().quality != "single" or cam.vector is None:
                        raise ValueError(f"Cannot enroll {name} at gain {gain}")
                    samples.append(cam.vector)
                enrolled[name] = samples

        with Camera(describe=describe) as cam:
            for name, angle, scale, (gain, offset) in product(images, ANGLES, SCALES, LIGHT):
                matrix = cv2.getRotationMatrix2D((125, 125), angle, scale)
                frame = cv2.warpAffine(images[name], matrix, (250, 250), borderValue=(65, 65, 65))
                if shade:
                    direction = 1 if name == "A" else -1
                    illumination = 1 - shade + shade * np.tanh(direction * (x - 125 - 2 * angle) / 12.)
                    noise = rng.normal(0, sigma, (250, 250, 1))
                    frame = np.uint8(np.clip((frame * illumination + noise).round(), 0, 255))
                capture.return_value.read.return_value = True, cv2.convertScaleAbs(frame, alpha=gain, beta=offset)
                diagnostics.clear()
                native.clear()
                quality = cam.sample().quality
                vector = cam.vector
                if quality != "single" or vector is None:
                    cause = "no_descriptor" if quality == "single" else quality
                    failures[diagnostics.get("reason", cause)] += 1
                    for counts in protocols.values():
                        counts["unusable"] += 1
                else:
                    stranger = "B" if name == "A" else "A"
                    other = identify(vector, {stranger: enrolled[stranger]})
                    protocols["stranger_single"]["rejected" if other is None else "false_accept"] += 1
                    own = identify(vector, {name: enrolled[name]})
                    pair = identify(vector, enrolled)
                    for key, result in (("known_single", own), ("known_pair", pair)):
                        protocols[key]["rejected" if result is None else "correct" if result == name else "wrong"] += 1
                    if pair is None:
                        cause = "pair_only_rejection" if own == name else "rejected_even_alone"
                    else:
                        cause = "correct" if pair == name else "wrong"
                for group in ("all", f"roll {angle}", f"scale {scale}", f"gain {gain}", f"portrait {name}"):
                    breakdown[group][cause] += 1
    return {"opencv": cv2.__version__, "protocols": protocols, "known_pair_breakdown": breakdown,
            "unusable_reasons": failures}


if __name__ == "__main__":
    print(json.dumps({s: benchmark(series=s) for s in SERIES}, indent=2, sort_keys=True))
