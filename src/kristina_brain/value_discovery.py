"""Private hypotheses from unlabeled alternatives. No writes, speech or automatic priorities."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .preference_change import Position
from .self_appraisal import Action
from .value_learning import Review, Tradeoff

# Numeric measurements are compared by order. Roles hold actor IDs, never goal labels.
Facts = tuple[tuple[str, int | str], ...]


def validate_facts(facts: Facts) -> None:
    if type(facts) is not tuple or any(type(item) is not tuple or len(item) != 2 for item in facts):
        raise ValueError("need immutable field/value pairs")
    for name, value in facts:
        _key(name)
        if isinstance(value, str):
            _key(value)
        elif type(value) is not int:
            raise ValueError("expected an actor ID or integer measurement")
    if len(dict(facts)) != len(facts):
        raise ValueError("duplicate field")


@dataclass(frozen=True, slots=True)
class Contrast:
    act: Action
    alternative: str
    context: str
    free: bool | None
    actual: Facts
    other: Facts

    def __post_init__(self) -> None:
        _key(self.context)
        _key(self.alternative)
        if self.alternative == self.act.aim or (self.free is not None and type(self.free) is not bool):
            raise ValueError("need two alternatives and explicit or unknown availability")
        for facts in (self.actual, self.other):
            validate_facts(facts)


@dataclass(frozen=True, slots=True)
class Comparison:
    case: Contrast
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    position: Position

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        act = self.case.act
        if (self.author != act.observer or type(self.version) is not int or self.version < 1
                or not act.event.at < self.at <= self.known_at):
            raise ValueError("need the actor's own later comparison")
        if not isinstance(self.position, Position) or not (self.position.choices or set()) <= {
            act.aim, self.case.alternative
        }:
            raise ValueError("judgment concerns other alternatives")

    @property
    def key(self) -> str:
        return self.case.act.event.event_id

    @property
    def vote(self) -> int:
        choices = self.position.choices
        if self.case.free is not True or not choices or len(choices) != 1:
            return 0
        return 1 if self.case.act.aim in choices else -1


@dataclass(frozen=True, slots=True, order=True)
class Rule:
    field: str
    kind: Literal["role", "number"]
    direction: int

    def predict(self, case: Contrast) -> int:
        """Return +1 for the actual option, -1 for the other, 0 for no contrast."""
        return self.compare(case.act.observer, case.actual, case.other)

    def compare(self, observer: str, first: Facts, second: Facts) -> int:
        """Compare two options without needing an action or a designated winner."""
        left = dict(first).get(self.field)
        right = dict(second).get(self.field)
        if self.kind == "role" and isinstance(left, str) and isinstance(right, str):
            return self.direction * (int(left == observer) - int(right == observer))
        if self.kind == "number" and isinstance(left, int) and isinstance(right, int):
            return self.direction * ((left > right) - (left < right))
        return 0


@dataclass(frozen=True, slots=True)
class Study:
    scope: str
    observer: str
    synthetic: bool

    def __post_init__(self) -> None:
        _key(self.scope)
        _key(self.observer)
        if type(self.synthetic) is not bool:
            raise ValueError("need source kind")

    def check(self, case: Contrast) -> None:
        act = case.act
        if (act.event.scope, act.observer, act.synthetic) != (self.scope, self.observer, self.synthetic):
            raise ValueError("unrelated history")


def _latest(study: Study, history: Iterable[Comparison], cut: datetime) -> tuple[Comparison, ...]:
    by_version: dict[tuple[str, int], Comparison] = {}
    for row in history:
        if not isinstance(row, Comparison):
            raise ValueError("only personal comparisons are admissible")
        if row.known_at >= cut:
            continue
        study.check(row.case)
        if by_version.setdefault((row.key, row.version), row) != row:
            raise ValueError("conflicting comparison")
    used = {key for key, _ in by_version}
    latest: dict[str, Comparison] = {}
    for (key, version), row in sorted(by_version.items()):
        prev = latest.get(key)
        if row.basis in used or version != (prev.version + 1 if prev else 1):
            raise ValueError("reused grounds or missing version")
        if prev and (row.case != prev.case or row.at <= prev.at or row.known_at <= prev.known_at):
            raise ValueError("revision cannot rewrite facts or precede the previous comparison")
        used.add(row.basis)
        latest[key] = row
    return tuple(latest.values())


@dataclass(frozen=True, slots=True)
class Hypothesis:
    study: Study
    cut: datetime
    evidence: tuple[Comparison, ...]
    candidates: tuple[Rule, ...]

    @property
    def rule(self) -> Rule | None:
        return self.candidates[0] if len(self.candidates) == 1 else None


def discover(study: Study, history: Iterable[Comparison], *, at: datetime) -> Hypothesis:
    """Strict exploratory screen. Freeze all competing explanations before testing."""
    cut = _utc(at)
    evidence = _latest(study, history, cut)
    rows = [r for r in evidence if r.vote]
    candidates = []
    schemas = {frozenset((k, type(v)) for k, v in option)
               for r in rows for option in (r.case.actual, r.case.other)}
    if len(schemas) == 1 and len(rows) >= 3 and len({r.case.context for r in rows}) >= 2:
        # A tie says nothing. Reject a candidate only on a discriminating counterexample.
        for name, value in rows[0].case.actual:
            for sign in (-1, 1):
                rule = Rule(name, "role" if isinstance(value, str) else "number", sign)
                informative = [r for r in rows if rule.predict(r.case)]
                if (len(informative) >= 3 and len({r.case.context for r in informative}) >= 2
                        and all(rule.predict(r.case) == r.vote for r in informative)):
                    candidates.append(rule)
    return Hypothesis(study, cut, evidence, tuple(sorted(candidates)))


@dataclass(frozen=True, slots=True)
class Check:
    hypothesis: Hypothesis
    at: datetime
    status: Literal["insufficient", "ambiguous", "revised", "untested", "supported", "challenged"]
    supporting: tuple[str, ...] = ()
    opposing: tuple[str, ...] = ()
    log: frozenset[Comparison] = frozenset()

    @property
    def reserved(self) -> frozenset[str]:
        return frozenset(ref for row in self.log for ref in (row.key, row.basis))


def validate(hypothesis: Hypothesis, history: Iterable[Comparison], *, at: datetime) -> Check:
    """Replay the full log. An earlier event learned late cannot serve as a test."""
    cut = _utc(at)
    if cut <= hypothesis.cut:
        raise ValueError("test must follow discovery")
    log = tuple(history)
    if discover(hypothesis.study, log, at=hypothesis.cut) != hypothesis:
        raise ValueError("frozen discovery is not reproducible from this history")
    rows = _latest(hypothesis.study, log, cut)
    earlier = tuple(row for row in rows if row.case.act.event.at < hypothesis.cut)
    if earlier != hypothesis.evidence:
        return Check(hypothesis, cut, "revised")
    rule = hypothesis.rule
    if rule is None:
        return Check(hypothesis, cut, "ambiguous" if hypothesis.candidates else "insufficient")
    contexts = {r.case.context for r in earlier if r.vote}
    support, opposition = [], []
    for row in rows:
        if row.case.act.event.at <= hypothesis.cut or not row.vote:
            continue
        prediction = rule.predict(row.case)
        if prediction and prediction != row.vote:
            opposition.append(row.key)
        elif prediction and row.case.context not in contexts:
            support.append(row.key)
    status: Literal["challenged", "supported", "untested"] = (
        "challenged" if opposition else "supported" if support else "untested"
    )
    visible = frozenset(r for r in log if r.known_at < cut)
    return Check(hypothesis, cut, status, tuple(support), tuple(opposition), visible)


@dataclass(frozen=True, slots=True)
class Recognition:
    """A separate private endorsement. A supported prediction alone cannot create this record."""

    check: Check
    author: str
    goal: str
    basis: str
    known_at: datetime

    def __post_init__(self) -> None:
        _key(self.goal)
        _key(self.basis)
        object.__setattr__(self, "known_at", _utc(self.known_at))
        h = self.check.hypothesis
        if (self.check.status != "supported" or not self.check.supporting or h.rule is None
                or self.author != h.study.observer or self.known_at <= self.check.at):
            raise ValueError("need a later independent endorsement from the actor")
        if validate(h, self.check.log, at=self.check.at) != self.check:
            raise ValueError("validation cannot be reproduced")
        if self.basis in self.check.reserved:
            raise ValueError("old evidence is not an endorsement")

    def as_review(self, row: Comparison, *, competing_goal: str, history: Iterable[Comparison]) -> Review:
        """Project a fresh, separately annotated tradeoff into stage 5. Never reuse discovery votes."""
        h = self.check.hypothesis
        h.study.check(row.case)
        rule = h.rule
        if (rule is None or row.case.act.event.at <= self.known_at or row.case.free is not True
                or {row.key, row.basis} & (self.check.reserved | {self.basis})):
            raise ValueError("need a separate comparison after recognition")
        # Recheck strictly before the new action. Its own evaluation cannot validate itself.
        current = validate(h, history, at=row.case.act.event.at)
        if (current.status != "supported" or not self.check.log <= current.log
                or {row.key, row.basis, self.basis} & current.reserved):
            raise ValueError("recognition is stale or evidence overlaps")
        sign = rule.predict(row.case)
        if not sign:
            raise ValueError("the alternatives do not distinguish this concern")
        pair = (self.goal, competing_goal) if sign > 0 else (competing_goal, self.goal)
        tradeoff = Tradeoff(row.case.act, row.case.alternative, *pair, row.case.free)
        return Review(tradeoff, row.author, row.version, row.basis, row.at, row.known_at, row.position)
