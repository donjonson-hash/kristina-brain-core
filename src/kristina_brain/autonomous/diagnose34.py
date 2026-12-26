"""Local camera check. No enrollment, encounter session, images or vectors on disk."""
from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from typing import Any

from . import face34
from .camera33 import Box, Camera, _boxes, _overlap
from .people34 import Vector, profiles

STREAM_SECONDS = 3.
FACE_SECONDS = 12.


def diagnose(path: Path, device: int, say: Callable[[str], str]) -> None:
    enrolled = {}
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            enrolled = profiles(db)
    diagnostics: dict[str, str] = {}
    native: Vector = []
    reasons: Counter[str] = Counter()
    quality: Counter[str] = Counter()
    comparisons: Counter[str] = Counter()
    measures: dict[str, list[float]] = {"face_px": [], "brightness": [], "contrast": [], "side_delta": []}

    def describe(cv: Any, frame: Any, box: Box) -> Vector | None:
        x, y, w, h = box
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        crop = gray[y:y+h, x:x+w]
        measures["face_px"].append(min(w, h))
        measures["brightness"].append(float(crop.mean()))
        measures["contrast"].append(float(crop.std()))
        measures["side_delta"].append(abs(float(crop[:, :w//2].mean() - crop[:, w//2:].mean())))
        result = face34.extract(cv, frame, box, diagnostics=diagnostics, native=native, retry_empty=False)
        if diagnostics.get("reason") == "verify_empty":
            # Compare recovery paths without feeding their results into profile matching.
            detector, _ = face34._cascades(cv)
            for key, image, scale in (("contrast_retry", cv.equalizeHist(gray), 1.08), ("scale_retry", gray, 1.04)):
                raw = detector.detectMultiScale(image, scaleFactor=scale, minNeighbors=4, minSize=(36, 36))
                checks = _boxes(raw, *gray.shape)
                if len(checks) == 1 and _overlap(box, checks[0]) >= .55:
                    comparisons[key] += 1
        return result

    with Camera(device, describe=describe) as cam:
        say("Проверяю видеопоток без распознавания. Подготовьтесь смотреть в камеру.")
        stream = cam.measure_stream(STREAM_SECONDS)
        say(f"Вход · {stream['width']}×{stream['height']} · {stream['measured_fps']} кадр/с · "
            f"ошибок чтения {stream['read_errors']} · повторов {stream['repeated']}")
        say("Теперь смотрите прямо в камеру 12 секунд. Профиль и история не меняются.")
        previous = None
        start = time.monotonic()
        while time.monotonic() - start < FACE_SECONDS:
            native.clear()
            diagnostics.clear()
            sample = cam.sample()
            quality[sample.quality] += 1
            vector = cam.vector if sample.quality == "single" else None
            if vector is not None:
                if previous is not None:
                    comparisons["adjacent"] += 1
                    comparisons["similar"] += int(face34.similar(previous, vector))
                comparisons["usable"] += 1
                comparisons["native_available"] += int(bool(native))
                who, reason = face34.match(vector, enrolled, native=native or None)
                comparisons["matched"] += int(who is not None)
                reasons[reason] += 1
            elif sample.quality == "single":
                reasons[diagnostics.get("reason", "invalid")] += 1
            previous = vector
            time.sleep(.15)
        elapsed = time.monotonic() - start
    data = dict(at=datetime.now(UTC).isoformat(), stream=stream, frames=quality.total(),
                observed_fps=round(quality.total() / max(.001, elapsed), 2), quality=quality,
                reasons=reasons, comparisons=comparisons, detections=cam.stats,
                medians={k: round(median(v), 1) for k, v in measures.items() if v})
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out, allow_nan=False)
    Path(out.name).replace(path.with_name("camera-check.json"))
    say(f"Обработано {quality.total()} · одно лицо {quality['single']} · "
        f"пригодных образцов {comparisons['usable']} · совпадений {comparisons['matched']}")
    say(f"Сходных соседних образцов {comparisons['similar']} из {comparisons['adjacent']}. "
        "Камера закрыта. Отчёт сохранён в runtime/camera-check.json.")
