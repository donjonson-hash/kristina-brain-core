"""Guided, read-only profile study. Only per-condition summaries leave memory."""
from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from tempfile import NamedTemporaryFile
from typing import Any

from . import face34
from .calibrate341 import target
from .camera33 import Box, Camera
from .people34 import Vector, profiles
from .pose3421 import Pose
from .vision33 import Row

VERSION = "34.2.4"
REPORT = "face-stability.json"
PREP_SECONDS = 4.
SAMPLE_SECONDS = 6.
MIN_USABLE = 5
PHASES = {
    "front": ("Анфас", "Смотрите прямо в камеру с обычного расстояния."),
    "left": ("Влево", "Слегка поверните голову влево. Оба глаза должны оставаться видны."),
    "right": ("Вправо", "Слегка поверните голову вправо. Расстояние до камеры оставьте прежним."),
    "far": ("Дальше", "Смотрите прямо и отодвиньтесь от камеры на 20–30 см."),
    "light": ("Свет", "Вернитесь на исходное место. Измените освещение, если можете. Смотрите прямо."),
    "return": ("Повтор", "Верните исходное освещение и положение. Смотрите прямо в камеру."),
}


def _distribution(values: list[float]) -> Row:
    if not values:
        return {"median": None, "p10": None, "p90": None}
    middle = round(median(values), 4)
    if len(values) < MIN_USABLE:
        return {"median": middle, "p10": None, "p90": None}
    cuts = quantiles(values, n=10, method="inclusive")
    return {"median": middle, "p10": round(cuts[0], 4), "p90": round(cuts[-1], 4)}


class _Phase:
    def __init__(self) -> None:
        self.checks: dict[str, Counter[bool]] = defaultdict(Counter)
        self.usable_sizes: list[float] = []
        self.quality: Counter[str] = Counter()
        self.decisions: Counter[str] = Counter()
        self.scores: dict[str, list[float]] = defaultdict(list)
        self.metrics: dict[str, list[float]] = defaultdict(list)

    def observe(self, quality: str, vector: Vector | None, native: Vector,
                reason: str, metrics: dict[str, float], enrolled: dict[str, list[Vector]], key: str) -> None:
        self.quality[quality] += 1
        if quality != "single":
            return
        for field, value in metrics.items():
            self.metrics[field].append(value)
        if vector is None:
            self.decisions[reason] += 1
            return
        values: dict[str, float] = {}
        who, decision, _ = face34.compare(vector, enrolled, native=native or None,
                                         current=key, measurements=values)
        if not values:
            raise ValueError("Невозможно проверить образцы профиля. Отчёт не изменён.")
        if "face_px" in metrics:
            self.usable_sizes.append(metrics["face_px"])
        for field, value in values.items():
            self.scores[field].append(value)
        if who == key:
            self.decisions["matched"] += 1
        elif who is not None:
            self.decisions["other"] += 1
        else:
            self.decisions[decision] += 1

    def summary(self, condition: str) -> Row:
        frames = self.quality.total()
        usable = len(self.scores["score"])
        matched = self.decisions["matched"]
        return {
            "condition": condition, "frames": frames, "usable": usable, "matched": matched,
            "quality": dict(self.quality), "decisions": dict(self.decisions),
            "match_fraction": round(matched / frames, 4) if frames else None,
            "match_given_usable": round(matched / usable, 4) if usable else None,
            "score": _distribution(self.scores["score"]),
            "metrics": {k: round(median(v), 1) for k, v in self.metrics.items()},
            "medians": {k: round(median(v), 4) for k, v in self.scores.items() if k != "score" and v},
        }


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def show(data: Row, say: Callable[[str], str]) -> None:
    say(f"Этап {data['version']} · {data['at'][:19]} UTC · порог сходства {data['threshold']}")
    for phase in data["phases"]:
        name = PHASES[phase["condition"]][0]
        metrics, medians = phase["metrics"], phase["medians"]
        delta = phase["delta"]
        change = f"Δ {delta:+.3f}" if delta is not None else "мало данных для сравнения"
        say(f"{name} · совпадений {phase['matched']} из {phase['usable']} пригодных · "
            f"всего кадров {phase['frames']} · сходство {_number(phase['score']['median'])} · {change}")
        say(f"  Исходная группа {_number(medians.get('original'))} · "
            f"дополнительные {_number(medians.get('additional'))} · "
            f"размер лица {metrics.get('face_px', '—')} пикс. · яркость {metrics.get('brightness', '—')}")
        if phase["score"]["p10"] is not None:
            say(f"  Сходство P10–P90 · {_number(phase['score']['p10'])}–{_number(phase['score']['p90'])}")
        if phase["decisions"].get("other") or phase["decisions"].get("conflict"):
            say("  Есть другой профиль или неоднозначные совпадения. Повторите опыт в одиночку.")
    say("Δ — изменение медианы сходства относительно первого анфаса. Размер и яркость измерены на изображении.")
    if not data["phases"][0]["matched"]:
        say("В исходном замере профиль не подтверждён. Проверьте выбранное имя и условия съёмки.")


Guide = Callable[[str, float, float | None], bool]


def collect(path: Path, device: int, name: str, say: Callable[[str], str], *,
            version: str, instructions: dict[str, str], prep: float,
            guide: Guide | None = None) -> list[_Phase]:
    """Share the camera, read-only profile access and measurement path across studies."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        key = target(db, name)
        enrolled = profiles(db)

    diagnostics: dict[str, str] = {}
    checks: dict[str, bool] = {}
    native: Vector = []
    metrics: dict[str, float] = {}
    pose: list[Pose] = []

    def describe(cv: Any, frame: Any, box: Box) -> Vector | None:
        x, y, w, h = box
        crop = cv.cvtColor(frame[y:y+h, x:x+w], cv.COLOR_BGR2GRAY)
        metrics.update(face_px=min(w, h), brightness=float(crop.mean()), contrast=float(crop.std()),
                       side_delta=abs(float(crop[:, :w//2].mean() - crop[:, w//2:].mean())))
        vector = face34.extract(cv, frame, box, diagnostics=diagnostics, native=native, pose=pose, checks=checks)
        if pose:
            metrics.update(asymmetry_pct=100 * pose[0].offset, tilt_deg=pose[0].roll)
        return vector

    phases: list[_Phase] = []
    unavailable = 0
    with Camera(device, describe=describe) as cam:
        say(f"Этап {version} · один человек в кадре · профиль и встречи доступны только для чтения.")
        for index, (condition, instruction) in enumerate(instructions.items(), 1):
            say(f"{index}/{len(instructions)} · {instruction} Подготовка до {prep:g} с.")
            phase = _Phase()
            # Keep draining the stream during transitions, excluding those frames.
            for measuring, seconds in ((False, prep), (True, SAMPLE_SECONDS)):
                if measuring:
                    say(f"Замер {SAMPLE_SECONDS:g} с. Сохраняйте положение до следующей подсказки.")
                start = time.monotonic()
                stop = start + seconds
                while time.monotonic() < stop:
                    checks.clear()
                    native.clear()
                    diagnostics.clear()
                    metrics.clear()
                    sample = cam.sample()
                    unavailable = unavailable + 1 if sample.quality == "unavailable" else 0
                    if unavailable >= 10:
                        raise RuntimeError("Нет сигнала камеры. Прежний отчёт сохранён.")
                    if measuring:
                        phase.observe(sample.quality, cam.vector, native, diagnostics.get("reason", "invalid"),
                                      metrics, enrolled, key)
                        if sample.quality == "single":
                            for stage, passed in checks.items():
                                phase.checks[stage][passed] += 1
                    elif guide is not None:
                        size = metrics.get("face_px") if sample.quality == "single" else None
                        if guide(condition, time.monotonic() - start, size):
                            break
                    time.sleep(.15)
            phases.append(phase)
    return phases


def save(path: Path, version: str, phases: list[Row], **extra: Any) -> Row:
    data = {"version": version, "at": datetime.now(UTC).isoformat(), "phases": phases,
            "threshold": face34._MIN_SCORE, "margin_required": face34._MARGIN, "min_usable": MIN_USABLE,
            **extra}
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out, allow_nan=False)
    Path(out.name).replace(path)
    return data


def study(path: Path, device: int, name: str, say: Callable[[str], str]) -> None:
    samples = collect(path, device, name, say, version=VERSION, prep=PREP_SECONDS,
                      instructions={k: v[1] for k, v in PHASES.items()})
    phases = [phase.summary(key) for key, phase in zip(PHASES, samples, strict=True)]
    baseline = phases[0]
    for summary in phases:
        summary["delta"] = (round(summary["score"]["median"] - baseline["score"]["median"], 4)
                            if min(baseline["usable"], summary["usable"]) >= MIN_USABLE else None)
    data = save(path.with_name(REPORT), VERSION, phases)
    say(f"Камера закрыта. Отчёт сохранён в runtime/{REPORT}.")
    show(data, say)
