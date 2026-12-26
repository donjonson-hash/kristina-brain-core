"""Compare five image scales and a repeated control without changing profile data."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from statistics import median

from . import stability3424 as stability
from .vision33 import Row

VERSION = "34.2.5"
REPORT = "face-distance.json"
TARGETS = {"start": 210, "closest": 250, "close": 230, "far": 190, "farthest": 170, "return": 210}
TOLERANCE = 8
PREP = 12.
# Comparability checks for this experiment only. None changes a recognition decision.
LIMITS = {"brightness": 12., "side_delta": 12., "asymmetry_pct": 4., "tilt_deg": 5.}
NOTES = {
    "size": "размер вне цели", "samples": "мало пригодных кадров",
    "brightness": "изменилась яркость", "side_delta": "изменился боковой свет",
    "asymmetry_pct": "изменилось положение лица", "tilt_deg": "изменился наклон",
    "missing": "недостаточно измерений света или положения", "identity": "конкуренция профилей",
    "control": "контрольные замеры несопоставимы", "drift": "результат при повторе изменился",
    "coverage": "меньше трёх сопоставимых размеров", "zero": "нет совпадений",
    "tie": "одинаковая доля совпадений",
}


class _Guide:
    def __init__(self, say: Callable[[str], str]) -> None:
        self.say = say
        self.condition = ""
        self.streak = 0
        self.next_hint = 0.

    def __call__(self, condition: str, elapsed: float, size: float | None) -> bool:
        if self.condition != condition:
            self.condition, self.streak, self.next_hint = condition, 0, 0.
        target = TARGETS[condition]
        inside = size is not None and abs(size - target) <= TOLERANCE
        self.streak = self.streak + 1 if inside else 0
        if self.streak >= 3 and elapsed >= 2.:
            self.say("Размер достигнут. Замрите в этом положении.")
            return True
        if elapsed >= self.next_hint:
            if size is None:
                self.say("Нужно одно лицо по центру кадра.")
            else:
                hint = "Удерживайте положение" if inside else (
                    "Чуть ближе" if size < target else "Чуть дальше")
                self.say(f"{hint} · сейчас {size:.0f} пикс. · цель {target} ± {TOLERANCE}")
            self.next_hint = elapsed + 1.
        return False


def _summary(phase: stability._Phase, condition: str) -> Row:
    row = phase.summary(condition)
    target = TARGETS[condition]
    sizes = phase.metrics.get("face_px", [])
    eyes, boxes = phase.checks["eyes"], phase.checks["verification"]
    row.update(
        target_px=target, in_band=sum(abs(s - target) <= TOLERANCE for s in sizes),
        usable_px=round(median(phase.usable_sizes), 1) if phase.usable_sizes else None,
        eye_attempts=eyes.total(), eye_pairs=eyes[True],
        eye_fraction=round(eyes[True] / eyes.total(), 4) if eyes else None,
        checks=boxes.total(), rejected=boxes[False],
    )
    return row


def _exclusions(row: Row, base: Row) -> list[str]:
    flags = []
    if (not row["frames"] or row["in_band"] / row["frames"] < .7
            or row["usable_px"] is None or abs(row["usable_px"] - row["target_px"]) > TOLERANCE):
        flags.append("size")
    if row["usable"] < stability.MIN_USABLE:
        flags.append("samples")
    if row["decisions"].get("other") or row["decisions"].get("conflict"):
        flags.append("identity")
    for key, limit in LIMITS.items():
        if key not in row["metrics"] or key not in base["metrics"]:
            if "missing" not in flags:
                flags.append("missing")
        elif abs(row["metrics"][key] - base["metrics"][key]) > limit:
            flags.append(key)
    return flags


def evaluate(rows: list[Row]) -> Row:
    first, last = rows[0], rows[-1]
    for row in rows:
        row["excluded"] = _exclusions(row, first)
    # Pool the two controls by frame count, never as two independent positions.
    totals: dict[int, list[int]] = {}
    for row in rows:
        if not row["excluded"]:
            counts = totals.setdefault(row["target_px"], [0, 0])
            counts[0] += row["matched"]
            counts[1] += row["frames"]
    rates = {px: hits / frames for px, (hits, frames) in totals.items()}
    best, reason = None, None
    if first["excluded"] or last["excluded"]:
        reason = "control"
    elif (abs(first["score"]["median"] - last["score"]["median"]) > .03 + 1e-9
          or abs(first["match_fraction"] - last["match_fraction"]) > .25 + 1e-9):
        reason = "drift"
    elif len(rates) < 3:
        reason = "coverage"
    elif not max(rates.values()):
        reason = "zero"
    elif list(rates.values()).count(max(rates.values())) > 1:
        reason = "tie"
    else:
        best = max(rates, key=lambda px: rates[px])
    return {"best_px": best, "reason": reason, "rates": {str(k): round(v, 4) for k, v in rates.items()},
            "tolerance_px": TOLERANCE, "limits": LIMITS}


def show(data: Row, say: Callable[[str], str]) -> None:
    say(f"Этап {data['version']} · {data['at'][:19]} UTC · порог {data['threshold']}")
    for row in data["phases"]:
        m, groups = row["metrics"], row["medians"]
        repeat = " (повтор)" if row["condition"] == "return" else ""
        say(f"Цель {row['target_px']}{repeat} · размер {m.get('face_px', '—')} пикс. · "
            f"в диапазоне {row['in_band']}/{row['frames']} · яркость {m.get('brightness', '—')}")
        say(f"  Узнаваний {row['matched']} из {row['frames']} · пригодных {row['usable']} · "
            f"глаза {row['eye_pairs']}/{row['eye_attempts']} · отклонено рамок {row['rejected']}/{row['checks']}")
        say(f"  Сходство с исходной группой {stability._number(groups.get('original'))} · "
            f"с дополнительными {stability._number(groups.get('additional'))}")
        if row["excluded"]:
            say("  Вне сравнения · " + ", ".join(NOTES[k] for k in row["excluded"]))
    if data["best_px"] is None:
        say("Лучший размер не определён · " + NOTES[data["reason"]])
    else:
        best = data["best_px"]
        say(f"Среди {len(data['rates'])} сопоставимых размеров больше всего совпадений на кадр "
            f"при цели {best} пикс. · {data['rates'][str(best)]:.1%}")


def review(path: Path, say: Callable[[str], str]) -> None:
    report = path.with_name(REPORT)
    if not report.is_file():
        raise ValueError("Нет отчёта. Сначала выполните bash start34.sh --distance-map Имя")
    show(json.loads(report.read_text()), say)


def study(path: Path, device: int, name: str, say: Callable[[str], str]) -> None:
    say("Смотрите прямо, сохраняйте освещение и наклон головы. Меняйте только расстояние до камеры.")
    prompts = {k: f"Размер лица {px} ± {TOLERANCE} пикс." for k, px in TARGETS.items()}
    samples = stability.collect(path, device, name, say, version=VERSION, prep=PREP,
                                instructions=prompts, guide=_Guide(say))
    rows = [_summary(phase, key) for key, phase in zip(TARGETS, samples, strict=True)]
    data = stability.save(path.with_name(REPORT), VERSION, rows, **evaluate(rows))
    say(f"Камера закрыта. Отчёт сохранён в runtime/{REPORT}.")
    show(data, say)
