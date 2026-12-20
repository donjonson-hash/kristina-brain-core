"""Recover responses in presentation order and apply the frozen transfer protocol."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from taste_cards import TRAIN, order

from kristina_brain.aesthetics import Rating, infer

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def read(subjects):
    name = "train" if subjects == TRAIN else "test"
    rows = json.loads((DATA / f"2026-12-20-taste-{name}.json").read_text(encoding="utf-8"))
    if len(rows) != 2:
        raise ValueError("expected two series")
    return tuple(
        Rating(str(s), bits, v, int(score))
        for v, answers in enumerate(rows)
        for (s, bits), score in zip(order(subjects, v), "".join(answers.split()), strict=True)
    )


def decision():
    model = infer(read(TRAIN))
    return {
        "subjects": model.subjects,
        "scores": [[d.axis, d.value, d.support, d.rank] for d in model.directions],
        "selected": asdict(model.selected) if model.selected else None,
    }


if __name__ == "__main__":
    print(json.dumps(decision(), indent=2))
