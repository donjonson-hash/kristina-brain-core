"""Synthetic identity continuity with a fixed four-second check and a fresh journal per case."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ..clock import FixedClock
from .face34 import DIM
from .mock import Region, Sample
from .people34 import SAMPLES, register, session, storage
from .vision33 import Row

_CASES = ("strict_reset", "technical_gap", "gap_at_check", "person_change", "exit_return")
_BOX = (210, 120, 160, 160)
_FACE = Sample(Region.CENTER, "single")
_EMPTY = Sample(quality="no_detection")


def _trial(path: Path, case: str) -> Row:
    clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
    missed = None if case == "exit_return" else 23 if case == "gap_at_check" else 22
    greetings = 0

    def simulate(_: str) -> str:
        nonlocal greetings
        greetings += 1
        return "simulated"

    with storage(path) as db:
        a = register(db, "А", [[1., 0.] + [0.] * (DIM - 2)] * SAMPLES)
        b = register(db, "Б", [[0., 1.] + [0.] * (DIM - 2)] * SAMPLES)
        with session(db, 0, clock=clock, signal=simulate) as visitor:
            # At 5 Hz the first arrival is frame 3. Its deadline is frame 23.
            # All trials end with a clear scene, so shutdown cannot supply an outcome.
            for n in range(70):
                t = n / 5
                if n >= 52 or (case == "exit_return" and 5 <= n < 25):
                    visitor.feed(_EMPTY, t)
                elif n == missed:
                    if case == "strict_reset":
                        visitor.feed(_FACE, t, None)
                    else:
                        visitor.feed(_FACE, t, None, reason="eyes_missing", box=_BOX)
                else:
                    who = b if case == "person_change" and n >= 23 else a
                    visitor.feed(_FACE, t, who, box=_BOX)
                clock.advance(seconds=.2)

        history = []
        for row in db.execute("""SELECT p.name, e.started, e.observed, e.outcome, e.closure, e.context, e.decision
                                 FROM encounters e JOIN people p ON p.id=e.person ORDER BY e.id"""):
            if not row["observed"] or not row["closure"]:
                raise RuntimeError(f"Incomplete synthetic trial {case}")
            elapsed = datetime.fromisoformat(row["observed"]) - datetime.fromisoformat(row["started"])
            history.append({"name": row["name"], "outcome": row["outcome"], "closure": row["closure"],
                            "decision": row["decision"], "previous": json.loads(row["context"])["previous"],
                            "observed_after_s": elapsed.total_seconds()})
        return {"input": "synthetic", "case": case, "gap_frame": missed, "encounters": len(history),
                "greetings": greetings, "outcomes": [item["outcome"] for item in history], "history": history}


def study() -> list[Row]:
    with TemporaryDirectory() as folder:
        return [_trial(Path(folder) / f"{case}.db", case) for case in _CASES]
