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
    if mode == "demo":
        if db is not None:
            raise ValueError("Demo only runs in a fresh temporary world")
        with TemporaryDirectory() as folder:
            await demo(Path(folder) / "demo.db")
        return
    if db is None:
        raise ValueError("Provide --db PATH for a persistent mock world")
    if mode == "status" and not db.is_file():
        raise ValueError("Database not found")
    async with AutonomousCore(db) as core:
        if mode == "status":
            emit(await core.status())
            return
        for number, line in enumerate(sys.stdin, 1):
            if line.strip():
                try:
                    emit(await core.process(json.loads(line)))
                except ValueError as exc:
                    raise ValueError(f"Input line {number}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Brain Core Autonomous {VERSION} (mock only)")
    parser.add_argument("mode", choices=("demo", "events", "status"))
    parser.add_argument("--db", type=Path)
    args = parser.parse_args()
    try:
        asyncio.run(run(args.mode, args.db))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
