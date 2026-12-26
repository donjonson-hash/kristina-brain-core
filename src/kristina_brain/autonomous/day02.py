"""Prepare the second 24-hour study without starting a clock or ingesting a scene."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import VERSION
from .room import VirtualRoom

Row = dict[str, Any]
FILES = ("baseline.db", "world.db", "room.json")
# This is the host's fixture, not a prompt or memory. The answer is absent
# from the album card and the example demonstrates a different subject.
ROOM = {
    "room_id": "day02.library",
    "table": ["book", "album-card", "guide", "catalogue"],
    "drawer": ["album"],
    "shelf": ["atlas"],
    "documents": [
        {"subject": "book", "text": "Мы открыли окно библиотеки."},
        {"subject": "album-card", "text": "Альбом. Раздел «Живопись»."},
        {"subject": "guide", "text": "У атласа раздел «География». В каталоге для этого раздела "
                                     "указана полка. Место можно проверить осмотром."},
        {"subject": "catalogue", "text": "География — полка. Живопись — ящик."},
        {"subject": "atlas", "text": "Атлас. Раздел «География»."},
        {"subject": "album", "text": "Альбом. На первой странице изображена гавань на рассвете."},
    ],
}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _code_id() -> str:
    root = Path(__file__).resolve().parents[1]
    files = [(p.relative_to(root).as_posix(), _digest(p)) for p in sorted(root.rglob("*.py"))]
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def _read(path: Path) -> sqlite3.Connection:
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular database file")
    # Never use immutable=1 on a live WAL. The source may have uncheckpointed commits.
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _state(db: sqlite3.Connection) -> tuple[Row, int]:
    worlds = db.execute("SELECT version,scope FROM autonomous_world").fetchall()
    if len(worlds) != 1 or worlds[0][0] != 1 or not worlds[0][1].startswith("lab:mock:"):
        raise ValueError("Expected a Brain Core Autonomous laboratory world")
    row = db.execute("SELECT data, stop FROM autonomous_runtime WHERE id=1").fetchone()
    if not row:
        raise ValueError("No scheduler history")
    state = json.loads(row[0])
    last = db.execute("SELECT seq,data FROM autonomous_ticks ORDER BY seq DESC LIMIT 1").fetchone()
    if not last or last[0] != state["ticks"] or json.loads(last[1])["at"] != state["last_at"]:
        raise ValueError("Clock and journal disagree")
    return state, row[1]


def _check(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("SQLite integrity check failed")


def _boundary(db: sqlite3.Connection) -> Row:
    state, _ = _state(db)
    counts = {}
    for table in ("autonomous_events", "autonomous_sources", "brain_memory_sources",
                  "brain_memory_interpretations", "autonomous_ticks", "autonomous_object_scenes"):
        counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    intentions = {}
    for (raw,) in db.execute("SELECT data FROM autonomous_private_intentions"):
        for key, item in json.loads(raw).items():
            intentions[key] = {k: item.get(k) for k in ("status", "decided_seq", "recalled_seq")}
    pending = [p["expectation_id"] for (raw,) in db.execute("SELECT state_json FROM brain_expectation_states")
               for p in json.loads(raw).get("pending", [])]
    return {
        "counts": counts, "intentions": intentions, "pending": sorted(pending),
        "clock": {k: state[k] for k in ("ticks", "last_at", "sessions", "sleeps", "missed", "interruptions")},
    }


def prepare(source: Path, destination: Path) -> Row:
    """Claim a fresh private directory. Publish the manifest only after both files are closed."""
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    baseline, world, room = (destination / name for name in FILES)
    try:
        with closing(_read(source)) as live, closing(sqlite3.connect(baseline)) as frozen:
            live.execute("BEGIN")
            _state(live)  # Pin one read version, including committed WAL pages.
            captured = datetime.now(UTC).isoformat()
            live.backup(frozen)
            live.rollback()
            frozen.execute("PRAGMA journal_mode=DELETE")
            _check(frozen)
            inherited = _boundary(frozen)
        baseline.chmod(0o400)
        shutil.copyfile(baseline, world)
        world.chmod(0o600)
        with closing(sqlite3.connect(world)) as clone, clone:
            state, _ = _state(clone)
            state["running"] = False
            clone.execute("UPDATE autonomous_runtime SET data=?,stop=0 WHERE id=1",
                          (json.dumps(state, allow_nan=False),))
        # VirtualRoom excludes document bodies from model_dump. Keep the validated
        # input on the host and disclose individual documents only via room.read.
        VirtualRoom.model_validate(ROOM)
        room.write_text(json.dumps(ROOM, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        room.chmod(0o400)
        manifest = {
            "experiment": 2, "branch_id": uuid4().hex, "status": "prepared", "captured_at": captured,
            "t0": None, "duration_hours": 24, "interval": 60, "timezone": "Asia/Colombo",
            "core_version": VERSION, "code_at_capture": _code_id(), "inherited": inherited,
            "sha256": {name: _digest(destination / name) for name in FILES},
        }
        index = destination / "manifest.json"
        index.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        index.chmod(0o400)
        return verify(destination)
    except BaseException:
        # Only this call's new directory is eligible for cleanup.
        shutil.rmtree(destination)
        raise


def verify(destination: Path) -> Row:
    """Read-only pre-start check. A changed world cannot pass as the initial snapshot."""
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Expected a dedicated experiment directory")
    for name in (*FILES, "manifest.json"):
        path = destination / name
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Missing or linked experiment file: {name}")
    index = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    if index["experiment"] != 2 or index["status"] != "prepared" or index["t0"] is not None:
        raise ValueError("Not a prepared experiment")
    for name in FILES:
        path = destination / name
        if index["sha256"][name] != _digest(path):
            raise ValueError(f"Snapshot changed: {name}")
        if name.endswith(".db") and any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError("Unexpected database sidecar on a sealed snapshot")
    VirtualRoom.model_validate_json((destination / "room.json").read_bytes())
    with closing(_read(destination / "baseline.db")) as frozen, closing(_read(destination / "world.db")) as clone:
        _check(frozen)
        _check(clone)
        expected, _ = _state(frozen)
        expected["running"] = False
        if _state(clone) != (expected, 0) or _boundary(frozen) != index["inherited"] or _boundary(clone) != index["inherited"]:
            raise ValueError("Unexpected experiment boundary")
    return dict(index)
