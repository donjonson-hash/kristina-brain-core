"""Synthetic continuity under motion. Six independent 5 Hz trials, no device or real profiles."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ..clock import FixedClock
from .face34 import DIM
from .mock import Region, Sample
from .people34 import SAMPLES, register, session, storage
from .vision33 import Row

_CASES = ("eyes_missing", "moving_near", "person_change", "absence", "signal_loss", "near_at_check")
_FACE = Sample(Region.CENTER, "single")
_EMPTY = Sample(quality="no_detection")
_LOSS = Sample(quality="unavailable")


def _trial(path: Path, case: str) -> Row:
    clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
    moving = case in ("moving_near", "person_change")
    greetings = 0

    def simulate(_: str) -> str:
        nonlocal greetings
        greetings += 1
        return "simulated"

    with storage(path) as db:
        a = register(db, "А", [[1., 0.] + [0.] * (DIM - 2)] * SAMPLES)
        b = register(db, "Б", [[0., 1.] + [0.] * (DIM - 2)] * SAMPLES)
        with session(db, 0, clock=clock, signal=simulate) as visitor:
            # A enters at n=3. The original deadline is n=23, including during a gap.
            for n in range(24):
                t = n / 5
                box = (120 + 4 * n if moving else 210, 120, 160, 160)
                if case == "absence" and n >= 6:
                    visitor.feed(_EMPTY, t)
                elif case == "signal_loss" and n == 22:
                    visitor.feed(_LOSS, t)
                elif case == "eyes_missing" and n == 22:
                    visitor.feed(_FACE, t, None, reason="eyes_missing", box=box)
                elif (moving and 17 <= n <= 21) or (case == "near_at_check" and n == 23):
                    visitor.feed(_FACE, t, None, reason="near", box=box, near_current=True)
                else:
                    who = b if case == "person_change" and n >= 22 else a
                    visitor.feed(_FACE, t, who, reason="both", box=box)
                clock.advance(seconds=.2)
            # Do not count the common empty tail as another experimental gap.
            counters = dict(visitor.continuity.stats)
            for n in range(24, 42):
                visitor.feed(_EMPTY, n / 5)
                clock.advance(seconds=.2)

        visits = db.execute("SELECT outcome,closure FROM encounters ORDER BY id").fetchall()
        if not visits or not visits[0]["outcome"] or not visits[0]["closure"]:
            raise RuntimeError(f"Incomplete synthetic trial {case}")
        return {"input": "synthetic", "case": case, "encounters": len(visits), "greetings": greetings,
                "outcome": visits[0]["outcome"], "closure": visits[0]["closure"], "counters": counters}


def study() -> list[Row]:
    with TemporaryDirectory() as folder:
        return [_trial(Path(folder) / f"{case}.db", case) for case in _CASES]
