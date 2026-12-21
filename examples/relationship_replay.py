"""Replay synthetic histories against one unchanged affect frame. Run as a module."""
from __future__ import annotations

import json
import runpy
from collections import Counter
from dataclasses import asdict, replace
from datetime import timedelta
from itertools import product
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.relationship_history import Ratings, Sample
from kristina_brain.relationship_response import Model, Record, evaluate

DEMO = runpy.run_path(str(Path(__file__).with_name("roboparty_affect.py")))
NOW = DEMO["START"]
MODEL = Model(trust_days=30, bond_days=30, readiness_days=30, bond_gain=0.25, reserve=1)
LATEST = Ratings(trust=9, bond=9, readiness=9)


def track(earlier: Ratings, *, days: int = 8, gap: int = 0) -> tuple[Record, ...]:
    """Change only the seven earlier ratings. Keep the last event identical."""
    rows = []
    for age in range(days, 0, -1):
        at = NOW - timedelta(days=age + gap)
        episode = Episode("demo", f"day-{age}", at, ())
        sample = Sample(episode, "visitor", LATEST if age == 1 else earlier)
        rows.append(Record("observer", sample, at, topic="dream"))
    return tuple(rows)


def experiment() -> dict[str, object]:
    frames = DEMO["scenarios"]()
    ready = frames["curiosity"]
    histories = {
        "close": track(LATEST),
        "reserved": track(replace(LATEST, readiness=2)),
        "low_trust": track(replace(LATEST, trust=2)),
        "distant": track(replace(LATEST, bond=2)),
        "latest_only": track(LATEST, days=1),
        "long_gap": track(LATEST, gap=180),
    }
    runs = {}
    for name, rows in histories.items():
        result = evaluate(ready, rows, model=MODEL, topic="dream", available=True)
        outcomes = Counter()
        for half, gain, reserve in product((7, 30, 90), (0.15, 0.25, 0.35), (0.5, 1, 2)):
            settings = Model(half, half, half, gain, reserve)
            outcomes[evaluate(ready, rows, model=settings).contact] += 1
        runs[name] = {**asdict(result), "sensitivity": dict(outcomes)}
    return {
        "synthetic": True,
        "settings": asdict(MODEL),
        "latest": asdict(LATEST),
        "base_drives": dict(ready.with_stimulus.desires),
        "same_frame": runs,
        "global_pause_control": evaluate(frames["overload"], histories["close"], model=MODEL).contact,
        "no_history_effect_control": evaluate(ready, histories["distant"], model=replace(MODEL, bond_gain=0)).contact,
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
