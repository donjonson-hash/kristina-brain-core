"""Bounded recombination of labelled sources. No free text, predictions or writes."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations, product
from random import Random
from typing import TYPE_CHECKING, Any, Literal

from .expectations import _validate_ids
from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

Key = tuple[str, str, str]
_ROLES = ("activity", "place", "detail")
_INDEX = "image.v1"
_LIMIT = 128
_MAX_VARIANTS = 64


def image_cues(
    *, activity: str | None = None, place: str | None = None,
    detail: str | None = None, episode: str | None = None,
) -> list[str]:
    """Mark one existing source, sharing an episode ID only for the same earlier scene."""
    parts = [("activity", activity), ("place", place), ("detail", detail), ("episode", episode)]
    if all(value is None for _, value in parts[:3]):
        raise ValueError("expected at least one scene component")
    result = [_INDEX]
    for role, value in parts:
        if value is not None:
            label = f"{_INDEX}.{role}.{value}"
            _validate_ids(component=value, cue=label)
            result.append(label)
    return result


@dataclass(frozen=True, slots=True, repr=False)
class Part:
    value: str
    source_id: str
    revision: int
    kind: str
    author_id: str


@dataclass(frozen=True, slots=True, repr=False)
class Image:
    activity: Part
    place: Part
    detail: Part
    new_pairs: tuple[str, ...]
    origin: Literal["imagination"] = field(default="imagination", init=False)

    @property
    def key(self) -> Key:
        return self.activity.value, self.place.value, self.detail.value


@dataclass(frozen=True, slots=True)
class Composition:
    status: Literal["created", "known", "missing", "incomplete", "budget", "repeated", "unsupported"]
    image: Image | None = field(default=None, repr=False)
    available: int = 0
    recalled: int = 0
    repeated: int = 0


def _labels(cues: list[str]) -> dict[str, str]:
    parsed = {}
    for cue in cues:
        if cue == _INDEX or not cue.startswith(_INDEX + "."):
            continue
        role, _, value = cue[len(_INDEX) + 1:].partition(".")
        if role not in (*_ROLES, "episode") or role in parsed:
            raise ValueError("ambiguous image cue")
        _validate_ids(component=value)
        parsed[role] = value
    if not set(parsed).intersection(_ROLES):
        raise ValueError("missing component")
    return parsed


def _donor(entry: dict[str, Any], role: str, observer: str, anchor: str) -> bool:
    source = entry["source"]
    zones = set(active_zones(entry))
    if "associative" not in zones:
        return False
    if role == "detail":
        return bool(source["channel"] == "observation" and source["author_id"] != observer
                    and source["kind"] in ("observed", "confirmed") and "semantic" in zones)
    if source["channel"] != "reply" or source["author_id"] != observer or not source.get("delivery_id"):
        return False
    if role == "activity":
        return bool(source["kind"] == "statement" and "autobiographical" in zones)
    return bool(source["source_id"] == anchor and source["kind"] == "hypothesis")


async def _compose_image(
    reader: BrainEngine, scope: str, observer: str, *, anchor: str, reset: int, turn: int,
    seen: frozenset[Key], seed: int, keep: Part | None = None,
    preferred_details: frozenset[Image] = frozenset(),
) -> Composition:
    """Called inside the same read snapshot and deadline as the selected association."""
    entries = await reader.store.find_observer_page(scope, _INDEX, observer, after=None, limit=_LIMIT + 1)
    return _assemble(entries, observer, anchor=anchor, reset=reset, turn=turn, now=reader.clock.now_utc(),
                     seen=seen, seed=seed, keep=keep, preferred_details=preferred_details)


def _assemble(
    entries: list[dict[str, Any]], observer: str, *, anchor: str, reset: int, turn: int, now: datetime,
    seen: frozenset[Key], seed: int, keep: Part | None = None, original: Image | None = None, supported: frozenset[str] = frozenset(),
    preferred_details: frozenset[Image] = frozenset(),
) -> Composition:
    """Select from one detached journal. A variation must keep both original sources."""
    if len(entries) > _LIMIT:
        return Composition("incomplete")
    scenes: dict[tuple[str, str], dict[str, str]] = {}
    donors: dict[str, dict[str, Part]] = {role: {} for role in _ROLES}
    for entry in entries:
        src = entry["source"]
        if (src["observer_id"] != observer or src["kind"] == "synthetic" or not reset < src["revision"] <= turn
                or datetime.fromisoformat(src["occurred_at"]) > now):
            continue
        try:
            labels = _labels(entry["cues"])
        except ValueError:
            return Composition("incomplete")
        episode = labels.pop("episode", None)
        group = ("episode", episode) if episode else (src["channel"], src["event_id"])
        prior = scenes.setdefault(group, {})
        if any(role in prior and prior[role] != value for role, value in labels.items()):
            return Composition("incomplete")
        prior.update(labels)
        # All descriptions can veto novelty. Only a separate, active single-role
        # record can supply material. Never borrow a complete scene as a donor.
        if len(labels) == 1:
            role, value = next(iter(labels.items()))
            if _donor(entry, role, observer, anchor):
                donors[role].setdefault(value, Part(value, src["source_id"], src["revision"], src["kind"], src["author_id"]))

    if not all(donors.values()):
        return Composition("missing")
    if len(donors["activity"]) * len(donors["detail"]) > _MAX_VARIANTS:
        return Composition("incomplete")
    pairs = tuple(combinations(_ROLES, 2))
    old = {tuple(scene[r] for r in _ROLES) for scene in scenes.values() if all(r in scene for r in _ROLES)}
    links = {(a, scene[a], b, scene[b]) for scene in scenes.values() for a, b in pairs if a in scene and b in scene}
    options: list[Image] = []
    recalled = repeated = 0
    unsupported = False
    place, = donors["place"].values()
    for activity, detail in product(sorted(donors["activity"]), sorted(donors["detail"])):
        if keep is not None and keep not in (donors["activity"][activity], donors["detail"][detail]):
            continue
        if original and (donors["activity"][activity] != original.activity or place != original.place):
            continue
        key = (activity, place.value, detail)
        if key in old:
            recalled += 1
            continue
        if key in seen:
            repeated += 1
            continue
        if original and detail not in supported:
            unsupported = True
            continue
        values = dict(zip(_ROLES, key, strict=True))
        new = tuple(f"{a}_{b}" for a, b in pairs if (a, values[a], b, values[b]) not in links)
        options.append(Image(donors["activity"][activity], place, donors["detail"][detail], new))
    if not options:
        if unsupported:
            return Composition("unsupported", recalled=recalled, repeated=repeated)
        return Composition("repeated" if repeated else "known", recalled=recalled, repeated=repeated)
    # Prefer an unseen activity/place link. For equal novelty on this axis,
    # retain as many familiar contextual links as possible.
    def rank(image: Image) -> tuple[bool, int]:
        return "activity_place" in image.new_pairs, -len(image.new_pairs)

    best = max(map(rank, options))
    finalists = [option for option in options if rank(option) == best]
    rng = Random(seed)
    chosen = rng.choice(finalists)
    if preferred_details and keep is None and original is None:
        # Preserve the ordinary draw of activity and place. With three equally novel details,
        # a second draw gives the preferred one 1/2 overall and leaves each other one 1/4.
        peers = [im for im in finalists if im.activity == chosen.activity and im.place == chosen.place]
        if len(peers) == 3 and rng.randrange(4) == 0:
            chosen = next((im for im in peers if im in preferred_details), chosen)
    return Composition("created", chosen, len(options), recalled, repeated)
