"""Private review of a factual judgment using only contemporaneous access to evidence."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .ambivalence import Report
from .cognitive_autonomy import Binding
from .forecast_evidence import Evidence, Inference, Observation, Status
from .forecast_evidence import Question as Proposition
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_episode_choice import Outlook
from .motive_fairness import Standard
from .motive_judgment import Question
from .motive_past_meaning import Meaning, Reading, Record, reassess
from .motive_recall_intent import Estimate
from .motive_reconsideration import _opportunities
from .motive_reexperience import Visit, _reserved
from .motive_selectivity import Impression
from .self_inquiry import Tick
from .value_learning import Review

VERSION = "motive-hindsight-1"
Finding = Literal["detectable_then", "later_evidence", "not_recalled", "not_understood",
                  "unknown_then", "timing_unknown", "conflict", "unverified", "tentative", "supported"]
State = Literal["no_basis", "pending", "prompted", "unknown_trigger", "active", "superseded"]


def proposition(key: Binding) -> Proposition:
    """One synthetic predicate. Repetition says nothing about intent, consent or fault."""
    return Proposition(key.scope, key.speaker, key.recipient, True, key.event_id, "request_repeated")


@dataclass(frozen=True, slots=True)
class Judgment:
    key: Binding
    author: str
    claim: Inference
    confidence: Literal["certain", "tentative"]

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        if (type(self.claim) is not Inference or self.claim.question != proposition(self.key)
                or self.author != self.key.speaker or self.confidence not in ("certain", "tentative")):
            raise ValueError("expected the owner's recorded judgment about the exact request")


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    key: Binding
    record: Observation | Inference

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        if type(self.record) not in (Observation, Inference) or self.record.question != proposition(self.key):
            raise ValueError("unrelated observation or inference")


@dataclass(frozen=True, slots=True)
class Knowledge:
    """Host-attested complete set of direct records at a pre-judgment checkpoint. None means unknown."""

    key: Binding
    author: str
    basis: str
    at: datetime
    sources: tuple[Observation, ...]
    recalled: bool | None
    understood: bool | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "at", _utc(self.at))
        _key(self.basis)
        if self.author != self.key.speaker or type(self.sources) is not tuple:
            raise ValueError("expected the owner's historical checkpoint")
        for r in self.sources:
            if type(r) is not Observation or r.question != proposition(self.key) or r.known_at > self.at:
                raise ValueError("unknown or unrelated historical observation")
        if any(x is not None and type(x) is not bool for x in (self.recalled, self.understood)):
            raise ValueError("availability must be explicit or unknown")
        if self.recalled is True and not self.sources:
            raise ValueError("cannot recall an absent observation")
        object.__setattr__(self, "sources", tuple(sorted(set(self.sources), key=lambda x: x.basis)))


@dataclass(frozen=True, slots=True)
class Audit:
    meaning: Meaning = field(repr=False)
    tick: Tick
    judgment: Judgment = field(repr=False)
    checkpoint: Knowledge | None = field(repr=False)
    observations: tuple[Observation, ...] = field(repr=False)
    then: Status
    now: Status
    finding: Finding


@dataclass(frozen=True, slots=True)
class Result:
    status: State
    historical: Audit | None = None

    @property
    def current(self) -> Audit | None:
        return self.historical if self.status == "active" else None


def _classify(judgment: Judgment, checkpoint: Knowledge | None, observations: tuple[Observation, ...],
              then: Status, now: Status, repeated: bool) -> Finding:
    if now == "unknown":
        return "unverified"
    if now == "conflict" or (now == "confirmed") != repeated:
        return "conflict"
    if judgment.confidence == "tentative":
        return "tentative"
    if judgment.claim.positive == repeated:
        return "supported"
    if checkpoint is None:
        return "unknown_then"
    if then == "unknown":
        if any(r.known_at == judgment.claim.at for r in observations):
            return "timing_unknown"
        return "later_evidence"
    if checkpoint.recalled is False:
        return "not_recalled"
    if checkpoint.understood is False:
        return "not_understood"
    if checkpoint.recalled is not True or checkpoint.understood is not True:
        return "unknown_then"
    return "detectable_then"


def _check(past: Record, meaning: Meaning, judgment: Judgment, knowledge: Knowledge | None,
           evidence: tuple[EvidenceItem, ...], tick: Tick) -> Audit:
    response = meaning.reading.response
    if response is None or judgment.key != meaning.reading.key:
        raise ValueError("judgment belongs to another encounter")
    choice = response.visit.target
    recognition = choice.outlook.target.estimate.target.prior.prior.recognition
    if recognition is None:
        raise ValueError("missing original encounter")
    q = recognition.qualification
    case, = (r for r in (*q.discovery.basis, *q.panel.cases) if r.outcome.enacted.decision.key == judgment.key)
    decision = case.outcome.enacted.decision
    start = decision.fact.source.occurred_at
    claim = judgment.claim
    if (case.encounter is None or case.encounter.repeated is None or decision.fact.source.kind != "synthetic"
            or not start < claim.at <= claim.known_at < decision.experience.view.at):
        raise ValueError("need a judgment recorded after the input and before the decision")

    used = _reserved(choice)
    for v in past.experience.visits:
        used.update((v.basis, v.before.episode.event_id))
        if v.receipt is not None:
            used.add(v.receipt)
    if past.initial is not None:
        used.add(past.initial.reading.basis)
    for m in past.revisions:
        used.add(m.reading.basis)
    if past.learned:
        for comparison in past.learned.evidence:
            used.update((comparison.basis, comparison.tradeoff.act.event.event_id))
    if claim.basis in used:
        raise ValueError("reused judgment basis")
    used.add(claim.basis)
    if knowledge is not None:
        if (type(knowledge) is not Knowledge or knowledge.key != judgment.key or knowledge.basis in used
                or not start <= knowledge.at < claim.at):
            raise ValueError("invalid or reused historical checkpoint")
        used.add(knowledge.basis)

    distinct: dict[str, Observation | Inference] = {}
    for item in evidence:
        if type(item) is not EvidenceItem:
            raise ValueError("expected typed evidence")
        r = item.record
        if r.known_at >= tick.at:
            continue
        if item.key != judgment.key or r.at < start or r.basis in used or distinct.setdefault(r.basis, r) != r:
            raise ValueError("unrelated, conflicting or reused evidence")
    records = tuple(sorted(distinct.values(), key=lambda x: (x.known_at, x.basis)))
    observations = tuple(r for r in records if type(r) is Observation)
    if knowledge is not None and set(knowledge.sources) != {r for r in observations if r.known_at < claim.at}:
        raise ValueError("historical checkpoint disagrees with the direct evidence")
    ledger = Evidence(records, frozenset(used))
    then = ledger.status(claim.question, before=claim.at)
    now = ledger.status(claim.question, before=tick.at)
    finding = _classify(judgment, knowledge, observations, then, now, case.encounter.repeated)
    return Audit(meaning, tick, judgment, knowledge, observations, then, now, finding)


def inspect(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
            preferences: Iterable[Review], ticks: Iterable[Tick], question: Question, at: datetime,
            impressions: Iterable[Impression], state: Report, estimate: Estimate | None, outlook: Outlook | None,
            visits: Iterable[Visit], initial: Reading | None, comparisons: Iterable[Review], readings: Iterable[Reading],
            judgment: Judgment | None, knowledge: Knowledge | None, evidence: Iterable[EvidenceItem],
            limit: int = 4, previous: Result | None = None) -> Result:
    """Use one separate opportunity after the first revision. Later evidence never authors an earlier finding."""
    cut = _utc(at)
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior, annotations = tuple(rows), tuple(preferences), tuple(impressions)
    attempts, values, ratings = tuple(visits), tuple(comparisons), tuple(readings)

    def snapshot(moment: datetime) -> Record:
        return reassess(forecast, ledger, claim=claim, standard=standard, preferences=prior, ticks=clock,
                        question=question, at=moment, impressions=annotations, state=state, estimate=estimate,
                        outlook=outlook, visits=attempts, initial=initial, comparisons=values,
                        readings=ratings, limit=limit)

    def finish(status: State, report: Audit | None = None) -> Result:
        if previous is not None and previous.historical is not None:
            if previous.historical != report or (previous.status == "superseded" and status != "superseded"):
                raise ValueError("cannot rewrite a recorded audit")
        return Result(status, report)

    final = snapshot(cut)
    if not final.revisions or judgment is None:
        return finish("no_basis")
    meaning = final.revisions[0]
    if meaning.tick is None or meaning.value is None:
        return finish("no_basis")
    tick = next((t for t in clock if t.at > meaning.tick.at), None)
    if tick is None or any(v.request == tick for v in attempts):
        return finish("pending")
    if tick.trigger != "free":
        return finish("unknown_trigger" if tick.trigger is None else "prompted")
    past = snapshot(tick.at)
    if past.current != meaning:
        return finish("no_basis")
    if type(judgment) is not Judgment:
        raise ValueError("expected a typed judgment")
    items = tuple(evidence)
    audit = _check(past, meaning, judgment, knowledge, items, tick)
    if final.current != meaning:
        return finish("superseded", audit)
    # New direct evidence may suspend a reading, never replace it on the original tick.
    if any(type(item.record) is Observation and tick.at <= item.record.known_at < cut
           and item.key == judgment.key for item in items):
        return finish("superseded", audit)
    return finish("active", audit)
