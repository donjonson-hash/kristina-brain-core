"""Classify a registered turn without storing its words or promoting it to evidence.

Only closed-vocabulary signals and host-supplied opaque cues cross a turn boundary.
An attention route describes *why* to look at a source. It never creates a fact,
an actionable plan, a goal, a command or a delivery.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

Row = dict[str, Any]

# Internal cue keys cannot collide with the public opaque ID grammar.
_FIRST = re.compile(
    r"\b(?:перв\w*\s+(?:слов\w*|реплик\w*|сообщени\w*|встреч\w*)|в\s+первый\s+раз|"
    r"first\s+(?:word|message|meeting|time)|first\s+met)\b"
)
_COMMITMENT = re.compile(
    r"\b(?:я (?:обещаю|собираюсь|планирую|буду)|обещаю|i (?:promise|plan to|will)|i['’]ll)\b"
)
_NEGATIVE = re.compile(r"\b(?:не|нет|никогда|not|never|won['’]t|cannot)\b")
_STEPS = re.compile(r"\b(?:сначала|сперва|first)\b.*\b(?:потом|затем|далее|then|next)\b")
_FEELING = re.compile(r"\b(?:мне (?:радостно|грустно|страшно|тревожно)|я (?:рада?|боюсь|волнуюсь)|i feel)\b")


_TOPICS = {
    "@creative": re.compile(r"\b(?:снил\w*|сны|сне|сон|приснил\w*|вымыс\w*|придумал\w*|dreamt|dreams?|fiction)\b"),
    "@prospective": re.compile(r"\b(?:обещал\w*|обещани\w*|планировал\w*|promises?|promised|planned)\b"),
    "@procedural": re.compile(r"\b(?:по шагам|порядок действий|как повторить|пошагов\w*|step by step|procedure)\b"),
    "@emotional": re.compile(r"\b(?:чувствовал\w*|ощущал\w*|испытывал\w*|feelings?|felt|how did you feel)\b"),
}


def _words(text: str) -> str:
    return " ".join(text[:4096].casefold().replace("ё", "е").split())


def question_cues(text: str) -> list[str]:
    """Extract a narrow set of retrieval cues, keeping the opening speakers distinct."""
    words = _words(text)
    if not _FIRST.search(words):
        if "?" not in words and not words.startswith(("вспомни", "напомни", "remember", "remind")):
            return []
        return [cue for cue, pattern in _TOPICS.items() if pattern.search(words)]
    if re.search(r"\b(?:твое|твои|твоя|твоим|свое|свою|your)\b", words):
        return ["@first.reply"]
    if re.search(r"\b(?:мое|мои|моя|моим|my)\b", words):
        return ["@first.observation"]
    if re.search(r"\b(?:ты (?:сказала?|написала?|произнесла?)|you (?:said|wrote))\b", words):
        return ["@first.reply"]
    if re.search(r"\b(?:я (?:сказала?|написала?|произнесла?)|i (?:said|wrote))\b", words):
        return ["@first.observation"]
    return ["@first"]


def sense(text: str, cues: list[str], *, reaction: str = "neutral") -> Row:
    """Capture hints, never raw tokens, free-form appraisal fields or generated identifiers."""
    words = _words(text)
    hints: Row = {"cues": cues}
    if reaction in {"warmth", "concern", "frustration", "curiosity"}:
        hints["emotion"] = reaction
    if _FEELING.search(words):
        hints["feeling"] = True
    if _STEPS.search(words) and "?" not in words:
        hints["steps"] = True
    if "?" not in words and not _NEGATIVE.search(words) and (
        _COMMITMENT.search(words)
        or re.search(r"\b(?:завтра я|я завтра|я обязательно|я скоро)\b", words)
    ):
        hints["future"] = True
    return hints


def stage(updated: Row, channel: str, signals: Row | None) -> None:
    """Keep at most one revision-bound hint per channel inside the dialogue CAS."""
    previous = updated.pop("_memory_signals", {})
    keep: Row = {}
    if channel == "reply" and previous.get("observation"):
        keep["observation"] = previous["observation"]
    if signals is not None:
        # A speaker can take several turns before the other first responds.
        # Never relabel a later turn as the beginning after opt-in or erasure.
        waiting = previous.get("awaiting")
        first = updated["revision"] == 1 or waiting == channel
        if updated["revision"] == 1:
            keep["awaiting"] = "reply" if channel == "observation" else "observation"
        elif waiting and waiting != channel:
            keep["awaiting"] = waiting
        keep[channel] = {**signals, "revision": updated["revision"], "first": first}
    if keep:
        updated["_memory_signals"] = keep


def _reading(source: Row, zone: str, reason: str, sequence: int, now: datetime) -> Row:
    return {
        "source_id": source["source_id"], "source_revision": source["revision"],
        "interpretation_id": f"auto.v1.{zone}", "zone": zone, "meaning_id": reason,
        "expected_version": 0, "basis_source_id": None, "version": 1, "sequence": sequence,
        "recorded_at": now.astimezone(UTC).isoformat(), "router_version": 1,
    }


def work_cue(work_id: str, *, first: bool = False) -> str:
    """Private index namespaces. Neither is accepted as a public memory cue."""
    return ("@work-first:" if first else "@work:") + work_id


def route(source: Row, dialogue: Row, now: datetime) -> tuple[list[Row], list[str]]:
    """Apply independent rules. The trusted source type gates every inference."""
    channel, kind = source["channel"], source["kind"]
    signals = dialogue.get("_memory_signals", {}).get(channel)
    if not signals or signals["revision"] != source["revision"]:
        return [], []
    labels = set(signals["cues"])
    zones = {"working": "current-turn"}
    factual = kind in {"observed", "confirmed"}
    own = channel == "reply" and kind == "statement"
    if kind == "synthetic":
        # Keep diagnostic provenance, never index a simulator input for ordinary recall.
        labels.clear()
    else:
        if signals["first"]:
            labels.update(("@first", f"@first.{channel}"))
            zones["episodic"] = "opening-turn"
        elif labels or factual or own or signals.get("emotion"):
            zones["episodic"] = "encounter"
        if factual:
            zones["semantic"] = "observed-evidence"
            if signals.get("steps"):
                zones["procedural"] = "observed-sequence"
        if own:
            zones["autobiographical"] = "delivered-statement"
            link = source.get("work_revision")
            if link is not None:
                labels.add(work_cue(link["work_id"]))
                if link["previous"] is None:
                    labels.add(work_cue(link["work_id"], first=True))
            else:
                labels.update(signals.get("episode_details", ()))
            if signals.get("future"):
                zones["prospective"] = "possible-plan"
        if kind in {"fiction", "dream"}:
            zones["creative"] = kind
        if signals.get("emotion"):
            zones["emotional"] = signals["emotion"]
        elif own and signals.get("feeling"):
            zones["emotional"] = "expressed-feeling"
        labels.update(key for key in _TOPICS if key[1:] in zones)
        if labels:
            zones["associative"] = "linked-cues"
    notes = [_reading(source, zone, reason, i, now) for i, (zone, reason) in enumerate(zones.items(), 1)]
    return notes, sorted(labels)


def plan_readings(entry: Row, now: datetime) -> list[Row]:
    """A structured intention can supply a signal even when the text had no future marker."""
    notes = entry["interpretations"]
    used = {n["zone"] for n in notes}
    if "prospective" in used or not any(n.get("router_version") for n in notes):
        return []
    readings = [_reading(entry["source"], "prospective", "linked-plan", len(notes) + 1, now)]
    if "associative" not in used:
        readings.append(_reading(entry["source"], "associative", "linked-cues", len(notes) + 2, now))
    return readings


def active_zones(entry: Row) -> list[str]:
    last = {n["zone"]: n["meaning_id"] for n in entry["interpretations"]}
    return sorted(zone for zone, meaning in last.items() if meaning is not None)


def enrich(row: Row, entry: Row) -> None:
    """Preserve the specialized neuron's evidence and its own reason for firing."""
    source = entry["source"]
    row["origin"] = {key: source[key] for key in (
        "source_id", "author_id", "observer_id", "kind", "channel", "event_id", "revision", "occurred_at",
    )}
    row["zones"] = active_zones(entry)


def bind_sources(rows: list[Row], matches: list[Row], query: set[str]) -> None:
    """A match competes once for attention through the existing association neuron."""
    by_source = {row["source_id"]: row for row in rows if "source_id" in row}
    for entry in matches:
        source = entry["source"]
        zones = active_zones(entry)
        if "associative" not in zones:
            continue
        matched = sorted(
            cue for cue in query.intersection(entry["cues"])
            if cue not in _TOPICS or cue[1:] in zones
        )
        if not matched:
            continue
        existing = by_source.get(source["source_id"])
        if existing is not None:
            # This is an exact match only. Learnt links come from the structured projection.
            existing["route_matches"] = matched
        else:
            rows.append({
                "zone": "association", "source": source["kind"], "channel": source["channel"],
                "event_id": source["event_id"], "revision": source["revision"],
                "source_id": source["source_id"], "facts": [], "cues": [],
                "route_matches": matched,
            })
