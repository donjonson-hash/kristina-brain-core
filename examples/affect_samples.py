"""Read paired snapshots from one observer's local legacy JSONL exports, without text or IDs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kristina_brain.emotions import FAST_STATE_KEYS, REACTION_DELTAS


class MalformedSample(ValueError):
    """The file does not establish an adjacent, time-ordered input and reaction."""


class SampleConflict(ValueError):
    """Two observations disagree about one event."""


@dataclass(frozen=True)
class Sample:
    reaction: str
    intensity: float
    before: dict[str, float]
    after: dict[str, float]
    hours: float
    time_only: bool


def _time(value):
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise MalformedSample("missing time zone")
    return instant.astimezone(UTC)


def _unit(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise MalformedSample("invalid state component or intensity")
    return float(value)


def _state(frame):
    values = frame["state"]
    if not isinstance(values, dict) or set(values) != set(FAST_STATE_KEYS):
        raise MalformedSample("expected seven state components")
    return {key: _unit(values[key]) for key in FAST_STATE_KEYS}


def _pair(start, end):
    pending, event = start["event"], end["event"]
    if (type(start["frame"]) is not int or type(end["frame"]) is not int
            or end["frame"] != start["frame"] + 1 or pending["core_match"] != "pending"
            or type(pending["seq"]) is not int or type(event["seq"]) is not int
            or pending["seq"] != event["seq"] or _time(pending["incoming_at"]) != _time(event["incoming_at"])):
        raise MalformedSample("unpaired frames")
    before, after = _time(start["state_at"]), _time(end["state_at"])
    incoming, core = _time(event["incoming_at"]), _time(event["core_at"])
    if not (before <= incoming <= _time(start["at"]) <= core <= after <= _time(end["at"])
            and before < after and _time(event["recent_at"]) == after):
        raise MalformedSample("inconsistent state timeline")
    if (event["core_match"] != "exact" or event["mode_verified"] is not True
            or event["recent_match"] != "time_only" or event["reaction"] not in REACTION_DELTAS):
        raise MalformedSample("unverified reaction or unsupported matching method")
    strength = _unit(event["recent_intensity"])
    if (event["mode_pattern"] != event["reaction"] or event.get("mode_conflict") or event.get("intensity_conflict")
            or any(event.get(key) is not None and _unit(event[key]) != strength
                   for key in ("reply_intensity", "intensity"))):
        raise SampleConflict("reaction or intensity mismatch")
    sample = Sample(event["reaction"], strength, _state(start), _state(end),
                    (after - before).total_seconds() / 3600, time_only=True)
    return incoming, (before, core, after, sample)


def _pairs(path):
    # These exports have no explicit version. Do not silently accept a new wire format.
    pending = None
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if not isinstance(row, dict) or {"schema", "schema_version", "version"}.intersection(row):
                raise MalformedSample("unsupported journal format")
            phase = row["phase"]
            if phase == "reaction" and pending is not None:
                yield _pair(pending, row)
                pending = None
            elif pending is not None or phase == "reaction":
                raise MalformedSample("non-adjacent input and reaction")
            elif phase == "input":
                pending = row
            elif phase not in ("history", "baseline", "update", "reply", "finish"):
                raise MalformedSample("unrecognized phase")
    if pending is not None:
        raise MalformedSample("missing reaction")


def samples(folder: Path) -> list[Sample]:
    """Use incoming_at only within one observer's exports, never as a global event ID."""
    seen = {}
    for pattern in ("live-*.jsonl", "letter-watch*.jsonl"):
        for path in sorted(folder.glob(pattern)):
            try:
                for incoming, pair in _pairs(path):
                    if seen.setdefault(incoming, pair) != pair:
                        raise SampleConflict("conflicting snapshots for one input")
            except (MalformedSample, SampleConflict):
                raise
            except (KeyError, ValueError, TypeError, OverflowError):
                raise MalformedSample("unreadable observation") from None
    return [seen[key][-1] for key in sorted(seen)]
