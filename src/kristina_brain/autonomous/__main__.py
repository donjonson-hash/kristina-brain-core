"""Run an isolated demo or apply a stream of local mock events."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import VERSION, AutonomousCore

EXPERIMENTS = ("significance", "valuation", "anticipation", "calibration", "attribution", "selective", "discovery", "sleep-study", "outlook", "trust", "conditions", "timing", "affect", "experience", "return-study", "revision-study", "search-study", "room-study", "place-study", "retry-study", "choice-study", "content-study", "semantic-study", "verification-study", "source-study", "sequence-study", "vision-study")


def emit(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


async def demo(path: Path) -> None:
    async with AutonomousCore(path) as core:

        async def send(**data: Any) -> dict[str, Any]:
            result = await core.process(data)
            emit(result)
            return result

        await send(id="cold", type="encounter", samples=["center"] * 4)
        for action in ("nod", "look-left"):
            await send(id="prior-" + action, type="example", action=action, effect="seen")
        await send(id="lost", type="encounter", samples=["center"] * 3 + ["absent"])
        first = await send(id="first", type="encounter", samples=["center"] * 4)
    # Intentionally reopen with the first command awaiting independent feedback.
    async with AutonomousCore(path) as reopened:
        emit(await reopened.status())
        emit(await reopened.process({"id": "first", "type": "encounter", "samples": ["center"] * 4}))
        emit(
            await reopened.process(
                {
                    "id": "negative",
                    "type": "feedback",
                    "command_id": first["receipt"]["command_id"],
                    "effect": "not_seen",
                }
            )
        )
        second = await reopened.process({"id": "second", "type": "encounter", "samples": ["center"] * 4})
        emit(second)
        emit(
            await reopened.process(
                {"id": "positive", "type": "feedback", "command_id": second["receipt"]["command_id"], "effect": "seen"}
            )
        )
        emit(await reopened.process({"id": "rest", "type": "tick"}))
        emit(await reopened.status())


async def run(mode: str, db: Path | None) -> None:
    if mode in EXPERIMENTS:
        if db is not None:
            raise ValueError("Experiments run only in fresh temporary worlds")
        if mode == "vision-study":
            from .experiment33 import experiment
        elif mode == "sequence-study":
            from .experiment32 import experiment
        elif mode == "source-study":
            from .experiment31 import experiment
        elif mode == "verification-study":
            from .experiment30 import experiment
        elif mode == "semantic-study":
            from .experiment29 import experiment
        elif mode == "content-study":
            from .experiment28 import experiment
        elif mode == "choice-study":
            from .experiment27 import experiment
        elif mode == "retry-study":
            from .experiment26 import experiment
        elif mode == "place-study":
            from .experiment25 import experiment
        elif mode == "room-study":
            from .experiment24 import experiment
        elif mode == "search-study":
            from .experiment23 import experiment
        elif mode == "revision-study":
            from .experiment22 import experiment
        elif mode == "return-study":
            from .experiment21 import experiment
        elif mode == "experience":
            from .experiment20 import experiment
        elif mode == "affect":
            from .experiment19 import experiment
        elif mode == "timing":
            from .experiment18 import experiment
        elif mode == "conditions":
            from .experiment17 import experiment
        elif mode == "trust":
            from .experiment16 import experiment
        elif mode == "outlook":
            from .experiment15 import experiment
        elif mode == "sleep-study":
            from .experiment14 import experiment
        elif mode == "discovery":
            from .experiment13 import experiment
        elif mode == "selective":
            from .experiment12 import experiment
        elif mode == "attribution":
            from .experiment11 import experiment
        elif mode == "calibration":
            from .experiment10 import experiment
        elif mode == "anticipation":
            from .experiment09 import experiment
        elif mode == "valuation":
            from .experiment08 import experiment
        else:
            from .experiment07 import experiment

        for row in await experiment():
            emit(row)
        return
    if mode == "demo":
        if db is not None:
            raise ValueError("Demo only runs in a fresh temporary world")
        with TemporaryDirectory() as folder:
            await demo(Path(folder) / "demo.db")
        return
    if db is None:
        raise ValueError("Provide --db PATH for a persistent mock world")
    if mode in ("status", "stop", "monitor") and not db.is_file():
        raise ValueError("Database not found")
    async with AutonomousCore(db) as core:
        if mode == "stop":
            await core._db.request_stop()
            emit({"stop_requested": True})
            return
        if mode in ("monitor", "status"):
            from .live import Scheduler, is_active

            report = await Scheduler(core).view() if mode == "monitor" else await core.status()
            if sys.platform.startswith("linux"):
                report["scheduler_active"] = is_active(db)
            emit(report)
            return
        for number, line in enumerate(sys.stdin, 1):
            if line.strip():
                try:
                    emit(await core.process(json.loads(line)))
                except ValueError as exc:
                    raise ValueError(f"Input line {number}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Brain Core Autonomous {VERSION} (mock only)")
    parser.add_argument("mode", choices=("demo", *EXPERIMENTS, "events", "status", "live", "monitor", "stop"))
    parser.add_argument("--db", type=Path)
    parser.add_argument("--room", type=Path, help="Optional local virtual room JSON for live mode")
    parser.add_argument("--panel", type=Path, help="HTML dashboard for live mode")
    parser.add_argument("--interval", type=int, default=60, help="Seconds per heartbeat")
    parser.add_argument("--timezone", default="Asia/Colombo", help="IANA time zone")
    parser.add_argument("--ticks", type=int, help="Stop after N live heartbeats (default: continuous)")
    args = parser.parse_args()
    db = args.db or (Path("runtime/world.db") if args.mode not in ("demo", *EXPERIMENTS) else None)
    try:
        if args.mode == "live" and db is not None:
            from .live import serve
            from .room import VirtualRoom

            room = VirtualRoom.model_validate_json(args.room.read_bytes()) if args.room else None

            panel = args.panel or (db.with_name("panel.html") if args.db is None else db.with_suffix(".html"))
            asyncio.run(serve(db, panel, args.interval, args.timezone, limit=args.ticks, report=emit, room=room))
        else:
            if args.room:
                raise ValueError("--room is for live mode only")
            asyncio.run(run(args.mode, db))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
