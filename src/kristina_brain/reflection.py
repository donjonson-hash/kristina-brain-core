"""Bounded revision of a first-person appraisal. No instruction or generated target is accepted."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from .expectations import ExpectationConflict
from .provenance import MemoryInterpretation, _check_valence
from .state_store import StateStore

Row = dict[str, Any]

# Match the entire proposition, not two keywords, a stem or the last place visited.
# A supported correction can add one narrowly delimited explanation.
_CLAIM = re.compile(
    r"(?:(?P<marker>на самом деле|поправка|уточнение|actually|correction)[:,]? )?"
    r"(?P<subject>мы|we have) (?:(?P<negative>не|not) )?"
    r"(?P<action>отменили|перенесли|закрыли|открыли|получили|потеряли|нашли|вернули|"
    r"cancelled|canceled|moved|closed|opened|received|lost|found|returned) "
    r"(?P<object>[а-яa-z-]+(?: [а-яa-z-]+){1,9})"
    r"(?P<tail>, (?:а перенесли|а провели|but moved|but held) [а-яa-z -]+)?[.!]?"
)
_UNCERTAIN = re.compile(
    r"\b(?:сон|сне|будто|якобы|бы|если|кажется|возможно|наверное|или|не|ни|и|"
    r"dream|if|maybe|perhaps|or|and|not|never)\b"
)


def claim_signal(scope: str, text: str, *, subject: bool = False) -> Row | None:
    """Private equality key over a short statement. Do not retain its words."""
    if len(text) > 240 or "\n" in text:
        return None
    m = _CLAIM.fullmatch(" ".join(text.casefold().split()))
    if not m or _UNCERTAIN.search(m["object"]) or (m["tail"] and (
        not m["marker"] or not m["negative"] or _UNCERTAIN.search(m["tail"])
    )):
        return None
    russian = m["subject"] == "мы"
    if (russian == m["action"].isascii()
            or (m["negative"] and russian != (m["negative"] == "не"))):
        return None
    claim = " ".join([m["subject"], m["action"], m["object"]])
    key = hashlib.sha256((scope + "\0" + claim).encode()).hexdigest()
    signal: Row = {"key": key, "negative": bool(m["negative"]), "correction": bool(m["marker"])}
    if subject:
        signal["subject"] = hashlib.sha256((scope + "\0" + m["object"]).encode()).hexdigest()
    return signal


def _latest(entry: Row, zone: str) -> Row:
    return next((n for n in reversed(entry["interpretations"]) if n["zone"] == zone), {})


def plan_review(
    entry: Row, basis: Row, now: datetime, *, route: str, strength: float,
) -> tuple[Row, Row | None]:
    """Pure plan. The caller commits it with its cause under the same revision check."""
    source = entry["source"]
    later = basis["source"]
    old = _latest(entry, "emotional")
    new = _latest(basis, "emotional")
    details = {"route": route, "source_id": source["source_id"], "basis_source_id": later["source_id"]}

    def stop(status: str, reason: str) -> tuple[Row, None]:
        return {**details, "status": status, "reason": reason}, None

    if (not old.get("meaning_id") or old.get("valence") is None
            or not _latest(entry, "associative").get("meaning_id")):
        return stop("defer", "no_active_appraisal")
    if old["version"] != 1 or old.get("router_version") != 1:
        return stop("keep", "prior_revision")
    if new and (new["version"] != 1 or new.get("router_version") != 1 or new.get("valence") is None):
        return stop("defer", "unclear_reaction")
    if (not 0.5 < strength <= 1 or source["event_id"] == later["event_id"]
            or datetime.fromisoformat(old["recorded_at"]) > now
            or (new and datetime.fromisoformat(new["recorded_at"]) > now)):
        return stop("defer", "insufficient_evidence")

    # A verified contradiction alone can temper an old response, never reverse its sign.
    # Only an independently recorded opposite response can take it across zero.
    before = float(old["valence"])
    response = float(new.get("valence", 0.0))
    if before == 0 or before * response > 0:
        return stop("keep", "consistent_reaction")
    after = round(before + 0.5 * strength * (response - before), 8)
    if after == before:
        return stop("keep", "no_change")
    note = MemoryInterpretation(
        source_id=source["source_id"], source_revision=source["revision"], zone="emotional",
        interpretation_id="auto.reflect.v1." + route, meaning_id="reconsidered." + route,
        expected_version=old["version"], basis_source_id=later["source_id"], valence=after,
    )
    try:
        _check_valence(note, entry, basis, now)
    except ExpectationConflict:
        return stop("defer", "inadmissible_basis")
    revision = {
        **note.model_dump(mode="json"), "version": old["version"] + 1,
        "sequence": len(entry["interpretations"]) + 1, "recorded_at": now.astimezone(UTC).isoformat(),
        "reflection": {"route": route, "strength": strength, "previous": before,
                       "response": new.get("valence"), "basis_revision": later["revision"]},
    }
    return {**details, "status": "revise", "reason": "contradiction", "before": before, "after": after}, revision


async def register_claim(
    store: StateStore, scope: str, basis: Row, cues: list[str], signal: Row, now: datetime,
) -> tuple[Row, Row | None]:
    """Attach an index key to the initial statement or resolve one exact antecedent."""
    source = basis["source"]
    if source["kind"] not in {"observed", "confirmed"}:
        return {"status": "defer", "reason": "unverified"}, None
    if datetime.fromisoformat(source["occurred_at"]) > now:
        return {"status": "defer", "reason": "future_event"}, None
    actor = source["author_id"]
    key = "@claim." + hashlib.sha256((actor + "\0" + signal["key"]).encode()).hexdigest()
    if not signal["correction"]:
        cues.append(key)
        if "subject" in signal:
            cues.append("@subject." + hashlib.sha256((actor + "\0" + signal["subject"]).encode()).hexdigest())
        _latest(basis, "working")["claim_negative"] = signal["negative"]
        return {"status": "keep", "reason": "indexed"}, None
    matches = await store.find_memory_entries(scope, [key], limit=2)
    if len(matches) != 1:
        return {"status": "defer", "reason": "ambiguous" if matches else "no_match"}, None
    entry = await store.get_memory_entry(scope, matches[0]["source"]["source_id"])
    if not entry or "claim_negative" not in (first := _latest(entry, "working")):
        return {"status": "defer", "reason": "missing_anchor"}, None
    if first["claim_negative"] == signal["negative"]:
        return {"status": "keep", "reason": "restatement"}, None
    return plan_review(entry, basis, now, route="correction", strength=1.0)
