"""A paired experiment with synthetic descriptors, independent histories and identical return scenes."""
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ..clock import FixedClock
from .face34 import DIM, identify
from .mock import Region, Sample
from .people34 import SAMPLES, profiles, register, session, storage
from .vision33 import Row


def study() -> list[Row]:
    origin = datetime(2026, 1, 1, 8, tzinfo=UTC)
    rows = []
    with TemporaryDirectory() as folder:
        for reverse in (False, True):
            path = Path(folder) / f"trial-{reverse}.db"
            vectors = {"А": [1., 0.] + [0.] * (DIM-2), "Б": [0., 1.] + [0.] * (DIM-2)}
            with storage(path) as db:
                for name, vector in vectors.items():
                    register(db, name, [vector] * SAMPLES)
            for index, name in enumerate(("А", "Б", "А", "Б")):
                delay = (index // 2) * 120 + (index % 2) * 15
                clock = FixedClock(origin + timedelta(seconds=delay))
                with storage(path) as db, session(db, 0, clock=clock, signal=lambda _: "simulated") as v:
                    uid = identify(vectors[name], profiles(db))
                    short = index < 2 and ((name == "Б") != reverse)
                    frames = [Sample(Region.CENTER, "single")] * (5 if short else 28)
                    frames.extend([Sample(quality="no_detection")] * 18)
                    events = []
                    for n, frame in enumerate(frames):
                        events.extend(v.feed(frame, n / 5, uid if frame.region else None))
                        clock.advance(seconds=.2)
                    if [e["event"] for e in events] != ["arrival", "followup", "exit"]:
                        raise RuntimeError("Incomplete synthetic encounter")
                    visit, check, _ = events
                    rows.append(dict(trial="swapped" if reverse else "original", input="synthetic",
                                     name=visit["name"], previous=visit["previous"],
                                     effective=visit["prior"]["effective"], elapsed=visit["since_signal"],
                                     decision=visit["decision"], reason=visit["reason"], outcome=check["outcome"]))
    return rows
