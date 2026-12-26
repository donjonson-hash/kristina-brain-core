"""Offline, one independent five-observation world per Colombo hour, with restartable checkpoints."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zoneinfo import ZoneInfo

from ..clock import FixedClock
from . import AutonomousCore
from .experiment24 import _copy
from .experiment27 import prepare
from .experiment28 import next_scene
from .experiment31 import encounter
from .live import Scheduler

Row = dict[str, Any]
ZONE = ZoneInfo("Asia/Colombo")
END = datetime(2026, 12, 28, 17, tzinfo=ZONE)
# The matched endpoints come first. The remaining histories cover every ordering exactly once.
FIRST = ("++++-", "-++++", "----+", "+----", "+++++", "-----")
SERIES = FIRST + tuple(s for bits in product("+-", repeat=5) if (s := "".join(bits)) not in FIRST)
LEVELS = (None, 0.75, 0.78, 0.795, 0.81, 0.85, 0.97)


async def train(directory: Path, pattern: str) -> Row:
    """A fresh lab database. Each probe forks the same state and can never train its peers."""
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    path = directory / "learning.db"
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start)
    history = []
    for day, mark in enumerate(pattern, 1):
        result = await encounter(path, at, day, mark == "+")
        expected = "confirmed" if mark == "+" else "absent"
        if (result["trace"][-1]["status"] != expected or result["after"]["status"] != "ready"
                or sum(t["debited"] > 0 for t in result["trace"]) != 1):
            raise RuntimeError(f"Unverified history on day {day}")
        history.append(result["after"])
        at = await next_scene(path, at, suffix=f"series-{day}")
    probes = []
    with TemporaryDirectory(dir=directory) as tmp:
        for index, level in enumerate(LEVELS):
            branch = Path(tmp) / f"{index}.db"
            _copy(path, branch)
            result = await encounter(branch, at, 6, True, curiosity=level)
            choice = result["trace"][2]
            status = result["trace"][-1]["status"]
            payments = sum(t["debited"] > 0 for t in result["trace"])
            if (result["before"] != history[-1] or result["after"]["status"] != "ready"
                    or status not in ("confirmed", "declined") or payments != int(status == "confirmed")
                    or (not payments and result["after"] != result["before"])):
                raise RuntimeError("Probe lost its source or paid twice")
            probes.append(dict(curiosity=level, gain=choice["gain"], cost=choice["cost"], outcome=status,
                               after=result["after"]["effective"]))
    return dict(pattern=pattern, history=history, probes=probes)


def records(root: Path) -> list[Row]:
    completed: list[Row] = []
    for number, pattern in enumerate(SERIES, 1):
        directory = root / f"series-{number:02d}"
        if not directory.exists():
            continue
        data = json.loads((directory / "summary.json").read_text())
        if (number != len(completed) + 1 or data["pattern"] != pattern or len(data["history"]) != 5
                or [p["curiosity"] for p in data["probes"]] != list(LEVELS) or not (directory / "learning.db").is_file()):
            raise RuntimeError(f"Invalid checkpoint {number}")
        completed.append(data)
    return completed


def dashboard(rows: list[Row]) -> str:
    titles = "".join(f'<th>{str(x).replace(".", ",") if x is not None else "Контроль"}</th>' for x in LEVELS)
    body = []
    for i, item in enumerate(rows, 1):
        prior = item["history"][-1]
        marks = " ".join("✓" if m == "+" else "×" for m in item["pattern"])
        cells = "".join('<td class="yes">Осмотр</td>' if p["outcome"] == "confirmed" else "<td>Пропуск</td>"
                        for p in item["probes"])
        value = f'{prior["effective"] * 100:.1f}'.replace(".", ",")
        body.append(f'<tr><th>{i}</th><td>{marks}</td><td>{value} %</td>{cells}</tr>')
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Кристина · Учебные прогоны</title><style>
body{{margin:4vw auto;padding:0 4%;max-width:1200px;color:#173939;background:#f6f5ee;font:16px/1.5 system-ui}}
h1{{font:clamp(30px,5vw,52px) Georgia}}th,td{{white-space:nowrap;padding:10px;border-bottom:1px solid #d8e0db}}
table{{background:white;width:100%;border-collapse:collapse;font-size:14px}}th,.yes{{color:#155b4d;background:#dcf1e7}}
div{{overflow:auto}}progress{{width:100%;accent-color:#155b4d}}p{{max-width:820px}}</style>
<h1>Кристина · {len(rows)} из {len(SERIES)} историй</h1><progress max="{len(SERIES)}" value="{len(rows)}"></progress>
<p>Серия до 28 декабря 2026 года, 17:00 по Коломбо. Обновите страницу для просмотра новых результатов.</p>
<p><a href="../panel.html">Открыть панель Кристины</a></p>
<p>✓ — сообщение подтвердилось. × — предмет не нашли. В каждой строке пять осмотров, затем семь независимых
вариантов шестого чтения. Числа в заголовках обозначают заданное любопытство. В контроле после чтения состояние не меняли.</p>
<div><table><thead><tr><th>№</th><th>Порядок</th><th>Доверие</th>{titles}</tr></thead>
<tbody>{''.join(body)}</tbody></table></div><p>Учебные базы отделены от памяти действующей службы.</p></html>"""


def publish(root: Path, rows: list[Row]) -> None:
    tmp = root / ".index.tmp"
    tmp.write_text(dashboard(rows))
    os.replace(tmp, root / "index.html")


def status(rows: list[Row], now: datetime) -> Row:
    last = rows[-1]["slot"] if rows else None
    state = ("complete" if len(rows) == len(SERIES) else "expired" if now >= END
             else "already_run" if last and last >= now.strftime("%Y%m%d%H") else "ready")
    remaining = len(SERIES) - len(rows)
    first = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=int(state == "already_run"))
    slots = max(0, int((END - first).total_seconds() // 3600))
    return dict(status=state, completed=len(rows), total=len(SERIES), last_slot=last, deadline=END.isoformat(),
                remaining=remaining, hourly_slots=slots, shortfall=max(0, remaining - slots))


async def advance(root: Path, now: datetime) -> Row:
    """One writer across the timer and remote assistant. Publish only a complete directory."""
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(status="busy")
        rows = records(root)
        current = status(rows, now)
        if current["status"] != "ready":
            if rows and (not (root / "index.html").exists() or (root / "index.html").stat().st_mtime_ns < (root / f"series-{len(rows):02d}").stat().st_mtime_ns):
                publish(root, rows)
            return current
        number = len(rows) + 1
        target = root / f"series-{number:02d}"
        try:
            with TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
                work = Path(tmp) / "result"
                work.mkdir()
                row = await asyncio.wait_for(train(work, SERIES[number - 1]), (END - now).total_seconds())
                row["slot"] = now.strftime("%Y%m%d%H")
                (work / "summary.json").write_text(json.dumps(row, allow_nan=False, indent=2))
                os.rename(work, target)
        except Exception as exc:
            (root / "last-error.json").write_text(json.dumps(dict(job=number, at=now.isoformat(), error=str(exc))))
            raise
        rows.append(row)
        publish(root, rows)
        return dict(status(rows, now), status="complete" if number == len(SERIES) else "saved", job=number)


def main(root: Path) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "status"))
    args = parser.parse_args()
    os.umask(0o077)
    now = datetime.now(ZONE)
    result = status(records(root), now) if args.command == "status" else asyncio.run(advance(root, now))
    print(json.dumps(result, allow_nan=False))
