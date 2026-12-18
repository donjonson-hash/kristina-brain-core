"""Bounded, source-preserving episodic records in the relationship's existing transaction."""

from __future__ import annotations

from typing import Any

from .expectations import ExpectationConflict, _validate_ids

Row = dict[str, Any]
_BUFFER = 32
_ARCHIVE = 128


def tags(cues: list[str] | None) -> list[str]:
    if cues is None:
        return []
    if not isinstance(cues, list) or len(cues) > 16:
        raise ValueError("cues must contain at most 16 opaque identifiers")
    for cue in cues:
        _validate_ids(cue=cue)
    return sorted(set(cues))


def motifs(journal: Row) -> list[Row]:
    """Count each distinct image once, including when sleep has not run yet."""
    recent = journal.get("recent", [])
    # Preserve the latest occurrence of each repeated motif, within one source/channel.
    distinct: dict[tuple[Any, ...], Row] = {}
    for row in [*journal.get("archive", []), *recent]:
        key = (
            row["channel"], row["source"], tuple(row["cues"]),
            tuple((f["subject"], f["relation"], f["value"]) for f in row["facts"]),
        )
        previous = distinct.pop(key, None)
        if previous:
            row = {**row, "repetitions": previous.get("repetitions", 1) + 1}
        distinct[key] = row
    return list(distinct.values())


def consolidate(state: Row) -> bool:
    """Rehearsing an image retains its origin. It never increments an outcome or establishes a fact."""
    journal = state.get("episodes", {})
    recent = journal.get("recent", [])
    if not recent:
        return False
    state["episodes"] = {"recent": [], "archive": motifs(journal)[-_ARCHIVE:]}
    return True


def capture(
    state: Row, *, event_id: str, revision: int, source: str, cues: list[str], facts: list[Row],
    channel: str = "observation", source_id: str | None = None,
) -> bool:
    entry = {
        "event_id": event_id, "revision": revision, "channel": channel, "source": source,
        "cues": cues, "facts": facts,
    }
    if source_id is not None:
        entry["source_id"] = source_id
    journal = state.get("episodes", {})
    recent = journal.get("recent", [])
    if channel == "reply":
        for row in reversed([*journal.get("archive", []), *recent]):
            if row["channel"] == "reply" and row["event_id"] == event_id:
                if all(row[k] == v for k, v in entry.items()):
                    return False
                raise ExpectationConflict("reply already has a different dream")
    if len(recent) >= _BUFFER:
        consolidate(state)
        journal = state["episodes"]
    state["episodes"] = {**journal, "recent": [*journal.get("recent", []), entry]}
    return True
