"""Opt-in, bounded recall of the writer's delivered statements by a Russian phrase."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

from ._source_read import current_source_read, dialogue_turn
from .authoring_ru import _ENDING, _IMAGINE, _WORK, _clean
from .expectations import _validate_ids
from .provenance import MemorySource
from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

Row = dict[str, Any]
_PREFIX = "@episode.pair."
_REQUEST = re.compile(r"(?:а )?(?:ты )?(?:помнишь|помните|припомнишь) (?:про )?(?:(?:тот|ту|те|то|эту|эти|этот) )?([а-я -]+)\?")
_STOP = frozenset((
    "когда тебя меня тебе себе надо очень потом снова тогда только было была были здесь этот этой свою свои "
    "вместо кроме перед почти чтобы потому просто вдруг почему рядом теперь минут"
).split())
_JOIN = frozenset("с со из в на у под за".split())
_REQUIRED = {"episodic", "autobiographical", "associative"}


def _pairs(scope: str, text: str) -> list[str]:
    """Keep ordered pairs in one clause. Never index a single token."""
    labels: dict[str, None] = {}
    for clause in re.split(r"[^а-я -]", text):
        words = clause.split()
        positions = [i for i, w in enumerate(words) if len(w) >= 4 and w not in _STOP]
        for i, j in pairwise(positions):
            # Keep prepositions. In particular "с" and "без" must never collapse.
            if j > i + 1 and (j != i + 2 or words[i + 1] not in _JOIN):
                continue
            left, right = (_ENDING.sub("", words[k]) for k in (i, j))
            if left != right:
                value = "\0".join((scope, left, *words[i + 1:j], right)).encode()
                labels[_PREFIX + hashlib.sha256(value).hexdigest()[:32]] = None
                if len(labels) == 16:
                    return list(labels)
    return list(labels)


def episode_cues(scope: str, text: str) -> list[str]:
    if len(text) > 4096:
        return []
    body = _clean(text)
    if _IMAGINE.search(body) or _WORK.search(body) or "?" in body:
        return []
    return _pairs(scope, body)


@dataclass(frozen=True, slots=True)
class Episode:
    """Resolve against the same relationship's journal and revalidate immediately before use."""

    status: Literal["candidate", "pass", "unavailable", "ambiguous", "stale"]
    scope_id: str
    revision: int
    sources: tuple[MemorySource, ...] = ()
    turn: int | None = field(default=None, kw_only=True)

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        if self.status != "candidate" or scope_id != self.scope_id:
            return False
        return await current_source_read(brain, scope_id, self.revision, self.turn)


def _eligible(row: Row, observer: str) -> bool:
    source = row["source"]
    return bool(
        source["channel"] == "reply" and source["kind"] == "statement"
        and source["author_id"] == source["observer_id"] == observer and source.get("delivery_id")
        and not source.get("work_revision") and _REQUIRED.issubset(active_zones(row))
    )


def _near(one: Row, two: Row) -> bool:
    start, end = sorted((one["source"], two["source"]), key=lambda s: s["revision"])
    delta = datetime.fromisoformat(end["occurred_at"]) - datetime.fromisoformat(start["occurred_at"])
    return bool(0 < end["revision"] - start["revision"] <= 4 and timedelta() <= delta <= timedelta(hours=2))


async def recall_episode(
    brain: BrainEngine, scope_id: str, *, observer_id: str, question: str,
) -> Episode:
    """A unique seed, then at most two unambiguous local hops via different phrases."""
    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    _validate_ids(observer_id=observer_id)
    request = _REQUEST.fullmatch(_clean(question)) if len(question) <= 256 else None
    # Do not silently drop a contradictory or unrelated half of a request.
    phrase = request[1].split() if request else []
    if any(w in _STOP or (len(w) < 4 and w not in _JOIN) for w in phrase):
        return Episode("pass", scope_id, 0)
    keys = episode_cues(scope_id, request[1]) if request else []
    if len(keys) != sum(w not in _JOIN for w in phrase) - 1:
        return Episode("pass", scope_id, 0)
    if not 1 <= len(keys) <= 3 or not (await brain.profile_for(scope_id)).memory_routing:
        return Episode("pass", scope_id, 0)
    turn = await dialogue_turn(brain, scope_id)
    state = await brain.store.get_expectation_state(scope_id) or {}
    rev = state.get("rev", 0)
    unavailable = Episode("unavailable", scope_id, rev)
    if state.get("source_heads", {}).get("observer_id") != observer_id:
        return unavailable
    rows = await brain.store.find_memory_entries(scope_id, keys, limit=9)
    seeds = [r for r in rows if set(keys).issubset(r["cues"]) and _eligible(r, observer_id)]
    if len(rows) > 8 or len(seeds) > 1:
        return Episode("ambiguous", scope_id, rev)
    if not seeds:
        return unavailable

    path = [seeds[0]]
    used = set(keys)
    for _ in range(2):
        links = {v for v in path[-1]["cues"] if v.startswith(_PREFIX)} - used
        if not links:
            break
        rows = await brain.store.find_memory_entries(scope_id, sorted(links), limit=9)
        # A fork or an incomplete neighbourhood cannot justify taking another step.
        adjacent = [
            row for row in rows if row not in path and _eligible(row, observer_id)
            and all(_near(previous, row) for previous in path)
        ]
        if len(rows) > 8 or len(adjacent) != 1:
            break
        path.append(adjacent[0])
        used.update(links)

    sources = tuple(
        MemorySource.model_validate({k: row["source"][k] for k in MemorySource.model_fields})
        for row in sorted(path, key=lambda r: r["source"]["revision"])
    )
    result = Episode("candidate", scope_id, rev, sources, turn=turn)
    return result if await result.is_current(brain, scope_id) else Episode("stale", scope_id, rev)
