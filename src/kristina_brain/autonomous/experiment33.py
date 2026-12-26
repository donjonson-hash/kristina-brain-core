"""Three matched returns, an interrupted signal and an immediate return, without a camera."""
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ..clock import FixedClock
from .mock import Region, Sample
from .vision33 import Row, journal


async def experiment() -> list[Row]:
    results = []
    face = Sample(Region.CENTER, "single")
    empty = Sample(quality="no_detection")
    with TemporaryDirectory() as tmp:
        for name in ("visible", "brief", "interrupted", "rapid"):
            clock = FixedClock(datetime(2026, 1, 1, 8, tzinfo=UTC))
            path = Path(tmp) / (name + ".db")
            events = []
            signals: list[str] = []

            def simulate(text: str, signals: list[str] = signals) -> str:
                signals.append(text)
                return "simulated"

            for visit in range(2):
                with journal(path, 0, clock=clock, signal=simulate) as session:
                    stream = [face] * 5
                    if not visit and name == "interrupted":
                        stream.append(Sample(quality="unavailable"))
                    if visit or name != "brief":
                        stream += [face] * 22
                    stream += [empty] * 17
                    for i, sample in enumerate(stream):
                        events.extend(session.feed(sample, i / 5))
                        clock.advance(seconds=.2)
                if name != "rapid":
                    clock.set_utc(datetime(2026, 1, 1, 8, 2, tzinfo=UTC))
            results.append(dict(case=name, input="synthetic", events=events, signals=len(signals)))
    return results
