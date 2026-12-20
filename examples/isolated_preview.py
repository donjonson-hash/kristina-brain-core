"""Compare three outreach decisions offline, without taking a live tick."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock


async def main() -> None:
    with TemporaryDirectory() as directory:
        store = AsyncSQLiteStateStore(Path(directory) / "demo.db")
        profile = replace(DEFAULT_PROFILE, timezone="UTC", proactive_threshold=0.05)
        clock = FixedClock(datetime(2026, 12, 19, 12, tzinfo=UTC))
        brain = BrainEngine(store, profile=profile, clock=clock)
        await brain.start()
        try:
            report = await brain.preview_proactive("demo", variants=[
                {"name": "now"},
                {"name": "higher threshold", "proactive_threshold": 1.0},
                {"name": "midnight", "hours_ahead": 12},
            ])
            for variant in report["variants"]:
                decision = variant["effective_decision"]
                print(variant["name"], variant["at"], decision["action"], decision["reason"])
        finally:
            await brain.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
