"""Opt-in SQLite evidence log for private rereading. No text, shared recall or delivery."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from .expectations import ExpectationConflict, _validate_ids
from .private_expression import Intent

Trigger = Literal["free", "cue", "prompt"]
Appraisal = Literal["keep", "qualify", "revise", "unclear"]


@dataclass(frozen=True, slots=True)
class NoteKey:
    tenant: str
    scope: str
    owner: str
    source: str

    def __post_init__(self) -> None:
        _validate_ids(tenant=self.tenant, scope=self.scope, owner=self.owner, source=self.source)

    @property
    def ids(self) -> tuple[str, str, str, str]:
        return self.tenant, self.scope, self.owner, self.source


@dataclass(frozen=True, slots=True)
class Entry:
    event_id: str
    at: datetime
    stage: str
    parent: str | None
    code: str | None
    receipt: str | None


class RevisitLog:
    """One host-owned log. Caller authenticates the owner and attests storage receipts."""

    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(path)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS private_visits (
                tenant TEXT, scope TEXT, owner TEXT, source TEXT,
                event TEXT, stamp TEXT, stage TEXT, parent TEXT, code TEXT, receipt TEXT,
                PRIMARY KEY(tenant, scope, event),
                UNIQUE(tenant, scope, receipt)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_saved_note
                ON private_visits(tenant, scope, source) WHERE stage='saved';
            CREATE UNIQUE INDEX IF NOT EXISTS one_outcome_per_step
                ON private_visits(tenant, scope, parent)
                WHERE stage IN ('opened','unavailable','assessed');
        """)

    def close(self) -> None:
        self._db.close()

    def history(self, note: NoteKey) -> tuple[Entry, ...]:
        rows = self._db.execute(
            """SELECT event, stamp, stage, parent, code, receipt FROM private_visits
               WHERE tenant=? AND scope=? AND owner=? AND source=? ORDER BY stamp, rowid""", note.ids)
        return tuple(Entry(e, datetime.fromisoformat(t), s, p, c, r) for e, t, s, p, c, r in rows)

    def saved(self, note: NoteKey, intent: Intent, at: datetime, receipt: str) -> bool:
        if intent.scope != note.scope or intent.express != "yes":
            raise ValueError("missing matching expression intent")
        _validate_ids(receipt=receipt)
        return self._append(note, Entry(intent.event_id, at, "saved", None, None, receipt))

    def select(self, note: NoteKey, event: str, at: datetime, *, saved: str, trigger: Trigger) -> bool:
        if trigger not in ("free", "cue", "prompt"):
            raise ValueError("unknown trigger")
        return self._append(note, Entry(event, at, "selected", saved, trigger, None))

    def access(self, note: NoteKey, event: str, at: datetime, *, selection: str, receipt: str | None) -> bool:
        """Call only for a reported result. An explicit None records a failed opening."""
        if receipt is not None:
            _validate_ids(receipt=receipt)
        return self._append(note, Entry(event, at, "opened" if receipt else "unavailable", selection, None, receipt))

    def assess(self, note: NoteKey, event: str, at: datetime, *, opened: str, appraisal: Appraisal) -> bool:
        if appraisal not in ("keep", "qualify", "revise", "unclear"):
            raise ValueError("unknown appraisal")
        return self._append(note, Entry(event, at, "assessed", opened, appraisal, None))

    def _append(self, note: NoteKey, row: Entry) -> bool:
        _validate_ids(event=row.event_id)
        if not isinstance(row.at, datetime) or row.at.utcoffset() is None:
            raise ValueError("expected an aware time")
        stamp = row.at.astimezone(UTC).isoformat(timespec="microseconds")
        if row.stage != "saved":
            if row.parent is None:
                raise ValueError("missing parent")
            _validate_ids(parent=row.parent)
        values = (*note.ids, row.event_id, stamp, row.stage, row.parent, row.code, row.receipt)
        try:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                old = self._db.execute(
                    "SELECT * FROM private_visits WHERE tenant=? AND scope=? AND event=?",
                    (note.tenant, note.scope, row.event_id)).fetchone()
                if old is not None:
                    if old == values:
                        return False
                    raise ExpectationConflict("event already recorded differently")
                if row.parent is not None:
                    previous = self._db.execute(
                        """SELECT stage, stamp FROM private_visits
                           WHERE tenant=? AND scope=? AND owner=? AND source=? AND event=?""",
                        (*note.ids, row.parent)).fetchone()
                    needs = {"selected": "saved", "opened": "selected",
                             "unavailable": "selected", "assessed": "opened"}
                    if previous is None or previous[0] != needs[row.stage] or previous[1] > stamp:
                        raise ExpectationConflict("missing, unrelated or later evidence")
                self._db.execute("INSERT INTO private_visits VALUES (?,?,?,?,?,?,?,?,?,?)", values)
        except sqlite3.IntegrityError as exc:
            raise ExpectationConflict("duplicate source, outcome or receipt") from exc
        return True
