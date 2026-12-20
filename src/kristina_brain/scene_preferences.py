"""Opt-in, fixed-clock comparison of private scenes. No writes to the character's memory."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import product
from typing import Literal

from ._interaction_guard import Stamp
from ._source_read import current_source_read, dialogue_turn
from .aesthetics import Bits, Rating, infer
from .clock import FixedClock
from .composition import _INDEX, _LIMIT, _ROLES, Image, Key, _assemble, _labels
from .context_taste import Comparison, confirm, summarize
from .engine import BrainEngine
from .image_affect import Feeling, Judge
from .reading_change import _key
from .state_store import SnapshotStore

Role = Literal["activity", "place", "detail"]


@dataclass(frozen=True, slots=True)
class Preference:
    status: Literal["insufficient", "unbalanced", "undecided", "selected"]
    contexts: int
    selected: str | None = field(default=None, repr=False)
    # One directed comparison per pair, with wins in the two separate series.
    wins: tuple[tuple[str, str, int, int], ...] = field(default=(), repr=False)


def _axis(role: Role) -> int:
    if role not in _ROLES:
        raise ValueError("unknown scene component")
    return _ROLES.index(role)


def _context(key: Key, axis: int) -> tuple[str, ...]:
    return key[:axis] + key[axis + 1:]


class SceneStudy:
    """One closed, balanced sandbox. Host checkpoints contain responses, never a chosen favourite."""

    def __init__(self, brain: BrainEngine, scope: str, revision: int, turn: int,
                 images: tuple[Image, ...], owner: str) -> None:
        self._brain, self._scope, self._observer = brain, scope, owner
        self._revision, self._turn = revision, turn
        self._session = brain._imagination_session
        self._clock, self._store = brain.clock, brain.store
        self._opened = brain.clock.now_utc()
        self._images = images
        # The opaque binding detects accidental mixing of scopes or source sets on replay.
        self._binding = _key(scope, json.dumps([owner, revision, turn, [
            [(part.source_id, part.revision, part.value) for part in (im.activity, im.place, im.detail)]
            for im in images
        ]]))
        self._responses: dict[tuple[int, Key], Feeling] = {}
        self._busy = False

    @property
    def images(self) -> tuple[Image, ...]:
        return self._images

    async def _require(self) -> None:
        brain = self._brain
        if (not isinstance(self._store, SnapshotStore) or brain.store is not self._store
                or brain._imagination_session is not self._session):
            raise ValueError("snapshot unavailable")
        async with self._store.read_snapshot():
            if (not await current_source_read(brain, self._scope, self._revision, self._turn)
                    or brain._imagination_session is not self._session or brain.store is not self._store
                    or brain.clock is not self._clock or self._clock.now_utc() < self._opened):
                raise ValueError("stale scene study")

    async def assess(self, block: int, image: Image, judge: Judge) -> Feeling:
        """Present one scene. The judge receives neither alternatives nor earlier scores."""
        if (self._busy or type(block) is not int or block not in (0, 1)
                or not any(item is image for item in self._images)):
            raise ValueError("expected an idle study and one current scene from block 0 or 1")
        self._busy = True
        try:
            await self._require()
            slot = block, image.key
            if slot in self._responses:
                return self._responses[slot]
            at = self._clock.now_utc()
            feeling = await judge(image)
            await self._require()
            if type(feeling) is not Feeling or self._clock.now_utc() != at:
                raise ValueError("invalid or outdated reaction")
            self._responses[slot] = feeling
            return feeling
        finally:
            self._busy = False

    def preference(self, role: Role) -> Preference:
        """Describe the accepted evidence. Only choose() can select a current unseen scene."""
        axis = _axis(role)
        contexts: dict[tuple[str, ...], dict[tuple[int, str], int]] = {}
        labels = sorted({im.key[axis] for im in self._images})
        for (block, key), feeling in self._responses.items():
            row = contexts.setdefault(_context(key, axis), {})
            row[block, key[axis]] = feeling.strength if feeling.kind == "joy" else 0
        complete = sum(len(row) == 2 * len(labels) for row in contexts.values())
        if complete != len(contexts):
            return Preference("unbalanced", complete)
        if complete < 3:
            return Preference("insufficient", complete)
        counts = []
        winners = set(labels)
        for left, right in product(labels, repeat=2):
            if left == right:
                continue
            first, second = (sum(row[b, left] > row[b, right] for row in contexts.values()) for b in (0, 1))
            counts.append((left, right, first, second))
            # Ties count in the denominator. Never pool a failing series into a stronger one.
            if 2 * min(first, second) <= complete:
                winners.discard(left)
        if len(winners) == 1:
            return Preference("selected", complete, next(iter(winners)), tuple(counts))
        return Preference("undecided", complete, wins=tuple(counts))

    async def choose(self, role: Role, options: tuple[Image, ...]) -> Image | None:
        """Offer all three alternatives from a context held out in both series."""
        axis = _axis(role)
        if (self._busy or len(options) != 3 or any(not any(i is im for i in self._images) for im in options)
                or len({_context(im.key, axis) for im in options}) != 1
                or len({im.key[axis] for im in options}) != 3
                or any((b, im.key) in self._responses for im in options for b in (0, 1))):
            raise ValueError("expected one complete, unassessed comparison")
        self._busy = True
        try:
            await self._require()
            selected = self.preference(role).selected
            return next((im for im in options if im.key[axis] == selected), None)
        finally:
            self._busy = False

    def _check_binding(self, brain: BrainEngine, scope: str, observer: str, stamp: Stamp) -> None:
        if (self._busy or self._brain is not brain or self._scope != scope
                or self._observer != observer or stamp.owner != observer
                or self._session is not brain._imagination_session or self._store is not brain.store
                or self._clock is not brain.clock or stamp.at < self._opened
                or (stamp.revision, stamp.turn) != (self._revision, self._turn)):
            raise ValueError("expected a current, idle scene study for this interaction")

    def _freeze_details(self, brain: BrainEngine, scope: str, observer: str, stamp: Stamp) -> frozenset[Image]:
        """Bind a private, immutable set of eligible alternatives to the opening snapshot."""
        self._check_binding(brain, scope, observer, stamp)
        winner = self.preference("detail").selected
        if winner is None:
            return frozenset()
        # One response to any of the three versions disqualifies the entire context.
        assessed = {key[:2] for _, key in self._responses}
        return frozenset(im for im in self._images if im.detail.value == winner and im.key[:2] not in assessed)

    def checkpoint(self) -> str:
        """Portable replay for the trusted sandbox host. No source text or learned score."""
        if self._busy:
            raise ValueError("study in progress")
        return json.dumps(["scene.v1", self._binding, [
            [block, key, f.kind, f.strength] for (block, key), f in sorted(self._responses.items())
        ]], separators=(",", ":"))

    def _restore(self, data: str) -> None:
        if type(data) is not str or len(data) > 65536:
            raise ValueError("invalid study checkpoint")
        raw = json.loads(data)
        if (not isinstance(raw, list) or len(raw) != 3 or raw[:2] != ["scene.v1", self._binding]
                or not isinstance(raw[2], list) or len(raw[2]) > 54):
            raise ValueError("unrelated study checkpoint")
        for row in raw[2]:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("invalid study response")
            block, labels, kind, strength = row
            key = next((im.key for im in self._images if list(im.key) == labels), None)
            if (type(block) is not int or block not in (0, 1) or key is None or (block, key) in self._responses):
                raise ValueError("unknown or repeated study response")
            self._responses[block, key] = Feeling(kind, strength)


async def open_study(brain: BrainEngine, scope: str, *, observer_id: str, checkpoint: str | None = None) -> SceneStudy:
    """Reconstruct all 27 combinations from the active journal, with no target or historical topic votes."""
    if not isinstance(brain.clock, FixedClock) or not isinstance(brain.store, SnapshotStore) or not scope.strip():
        raise ValueError("expected a fixed-clock sandbox")
    async with brain.store.read_snapshot():
        state = await brain.store.get_expectation_state(scope) or {}
        if (not observer_id or state.get("source_heads", {}).get("observer_id") != observer_id
                or not (await brain.profile_for(scope)).memory_routing):
            raise ValueError("unavailable observer")
        revision, turn = int(state.get("rev", 0)), await dialogue_turn(brain, scope)
        reset, now = int(state.get("scene_cleared_at", 0)), brain.clock.now_utc()
        entries = await brain.store.find_observer_page(scope, _INDEX, observer_id, after=None, limit=_LIMIT + 1)
        if len(entries) > _LIMIT:
            raise ValueError("incomplete journal")
        # Restrict the experiment to a closed set of single-role donors. In particular, an
        # old complete scene or an alias must not supply an extra vote for the same option.
        roles: dict[str, dict[str, str]] = {role: {} for role in _ROLES}
        for entry in entries:
            labels = _labels(entry["cues"])
            if len(labels) != 1:
                raise ValueError("expected separate source records")
            role, value = next(iter(labels.items()))
            if value in roles[role]:
                raise ValueError("ambiguous study component")
            roles[role][value] = entry["source"]["source_id"]
        if any(len(items) != 3 for items in roles.values()):
            raise ValueError("expected three sources per role")
        images: dict[Key, Image] = {}
        for anchor in roles["place"].values():
            for _ in range(9):
                item = _assemble(entries, observer_id, anchor=anchor, reset=reset, turn=turn, now=now,
                                 seen=frozenset(images), seed=0)
                if item.image is None:
                    raise ValueError("incomplete scene set")
                images[item.image.key] = item.image
        if (len(images) != 27 or any(len({key[i] for key in images}) != 3 for i in range(3))
                or brain.clock.now_utc() != now):
            raise ValueError("expected 27 distinct and current scenes")
        study = SceneStudy(brain, scope, revision, turn, tuple(images[k] for k in sorted(images)), observer_id)
    if checkpoint is not None:
        study._restore(checkpoint)
    return study


class _BoundContrast:
    """A trusted sandbox host supplies the identities and annotations of three sources."""

    def __init__(self, study: SceneStudy, subjects: tuple[str, ...], subject: str,
                 features: Mapping[str, Bits]) -> None:
        if type(study) is not SceneStudy or study._busy or study._responses:
            raise ValueError("expected a fresh study without local ratings")
        if (not isinstance(subject, str) or not subject or subject.strip() != subject
                or subject in subjects):
            raise ValueError("expected a held-out subject")
        sources = {image.detail.source_id for image in study.images}
        if len(sources) != 3 or set(features) != sources:
            raise ValueError("expected features for the three current detail sources")
        cues = dict(features)
        if any(type(bits) is not tuple or len(bits) != 3
               or any(type(x) is not int or x not in (0, 1) for x in bits) for bits in cues.values()):
            raise ValueError("invalid visual cues")
        self._study = study
        self._cues = cues

    def _matches(self, axis: int, value: int) -> frozenset[Image]:
        matches = [source for source, bits in self._cues.items() if bits[axis] == value]
        if len(matches) != 1:
            return frozenset()
        return frozenset(im for im in self._study.images if im.detail.source_id == matches[0])

    def _check(self, brain: BrainEngine, scope: str, observer: str, stamp: Stamp) -> None:
        self._study._check_binding(brain, scope, observer, stamp)
        if self._study._responses:
            raise ValueError("held-out scenes have already been rated")


class VisualTransfer(_BoundContrast):
    """Offline probe only. Match one learned contrast to a fresh set of detail sources."""

    def __init__(self, study: SceneStudy, training: Iterable[Rating], *, subject: str,
                 features: Mapping[str, Bits]) -> None:
        pattern = infer(training)
        super().__init__(study, pattern.subjects, subject, features)
        selected = pattern.selected
        self._preferred: frozenset[Image] = (frozenset() if selected is None
                                             else self._matches(selected.axis, selected.value))

    def _freeze_details(self, brain: BrainEngine, scope: str, observer: str, stamp: Stamp) -> frozenset[Image]:
        self._check(brain, scope, observer, stamp)
        return self._preferred


class EnergyTransfer(_BoundContrast):
    """Offline probe only. Use a replicated switch at either measured opening state."""

    def __init__(self, study: SceneStudy, training: Iterable[Comparison], verification: Iterable[Comparison],
                 *, subject: str, features: Mapping[str, Bits]) -> None:
        first, second = summarize(training), summarize(verification)
        super().__init__(study, first.subjects + second.subjects, subject, features)
        self._switch = confirm(first, second)

    def _freeze_details(self, brain: BrainEngine, scope: str, observer: str, stamp: Stamp) -> frozenset[Image]:
        self._check(brain, scope, observer, stamp)
        raw = stamp.fast
        if self._switch is None or not isinstance(raw, Mapping) or raw.get("updated_at") != stamp.at.isoformat():
            return frozenset()
        state = raw.get("state")
        energy = state.get("energy") if isinstance(state, Mapping) else None
        if type(energy) is not float or energy not in (0.20, 0.80):
            return frozenset()
        axis, high = self._switch
        return self._matches(axis, high if energy == 0.80 else 1 - high)
