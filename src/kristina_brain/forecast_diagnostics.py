"""Evidence about a sequence of forecasts, never a claim about a person's motives."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import lgamma, log
from typing import Literal

from .consequences import _RESPONSES, Probabilities, Response, _model, _predict

Hypothesis = Literal["uncertain", "model", "context", "pattern"]


@dataclass(frozen=True, slots=True)
class Step:
    condition: str
    actual: Response
    predicted: Probabilities | None


@dataclass(frozen=True, slots=True)
class Diagnosis:
    hypothesis: Hypothesis
    reason: str
    scored: int
    brier: float | None
    comparator: str | None = None
    gain: float | None = None
    split: int | None = None
    change_score: float | None = None


def _loss(p: Probabilities, actual: Response) -> float:
    return sum((value - int(k == actual)) ** 2 for k, value in zip(
        _RESPONSES, (p.position, p.objection, p.other), strict=True
    ))


def _smooth(counts: Counter[str]) -> Probabilities:
    return Probabilities(*((counts[k] + 1) / (sum(counts.values()) + 3) for k in _RESPONSES))


def _log_mass(counts: Counter[str]) -> float:
    # Integrated probability of the ordered labels under a uniform Dirichlet prior.
    return lgamma(3) - lgamma(sum(counts.values()) + 3) + sum(lgamma(n + 1) for n in counts.values())


def _distance(a: Counter[str], b: Counter[str]) -> float:
    return max(abs(a[k] / sum(a.values()) - b[k] / sum(b.values())) for k in _RESPONSES)


def _change(labels: list[str]) -> tuple[int, float] | None:
    """Test one sustained shift with a penalty for searching over possible splits."""
    n = len(labels)
    if n < 18:
        return None
    left: Counter[str] = Counter()
    right = Counter(labels)
    base = _log_mass(right) + log(n - 8)
    best = None
    for i, label in enumerate(labels, 1):
        left[label] += 1
        right[label] -= 1
        if i < 8 or i == n or _distance(left, right) < 0.55:
            continue
        score = _log_mass(left) + _log_mass(right) - base
        if score >= log(10) and (best is None or score > best[1]):
            best = (i, score)
    return best


def _repeated(steps: tuple[Step, ...]) -> bool:
    """Require an observed return of both the condition and the earlier response profile."""
    runs = [(key, Counter(str(s.actual) for s in items)) for key, items in groupby(steps, key=lambda s: s.condition)]
    for (first, a), (second, b), (third, c) in zip(runs, runs[1:], runs[2:], strict=False):
        if first != third or first == second or min(sum(x.values()) for x in (a, b, c)) < 4:
            continue
        if _distance(a, c) <= 0.35 and min(_distance(a, b), _distance(b, c)) >= 0.5:
            return True
    return False


def diagnose(steps: tuple[Step, ...]) -> Diagnosis:
    """Prequential comparison. The final label never enters its own prediction."""
    labels: list[str] = []
    pooled: Counter[str] = Counter()
    contextual: dict[str, Counter[str]] = defaultdict(Counter)
    order_two: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    gains: dict[str, list[float]] = {k: [] for k in ("frequency", "order_two", "condition")}
    errors: list[float] = []
    for step in steps:
        pair = tuple(labels[-2:])
        if step.predicted is not None:
            loss = _loss(step.predicted, step.actual)
            errors.append(loss)
            for name, counts in (("frequency", pooled), ("order_two", order_two[pair]),
                                 ("condition", contextual[step.condition])):
                gains[name].append(loss - _loss(_smooth(counts), step.actual))
        labels.append(step.actual)
        pooled[step.actual] += 1
        contextual[step.condition][step.actual] += 1
        order_two[pair][step.actual] += 1
    n = len(errors)
    mean = sum(errors) / n if n else None
    if n < 10 or len(steps) < 18:
        return Diagnosis("uncertain", "short_history", n, mean)
    if "" in contextual:
        return Diagnosis("uncertain", "unverified_history", n, mean)
    if len(contextual) > 1:
        # A single A -> B transition is indistinguishable from a coincident change over time.
        if len(contextual) != 2 or not _repeated(steps) or min(sum(c.values()) for c in contextual.values()) < 6:
            return Diagnosis("uncertain", "confounded", n, mean)
        a, b = contextual.values()
        gain = sum(gains["condition"]) / n
        if _distance(a, b) >= 0.5 and gain >= 0.07:
            return Diagnosis("context", "recurring_conditions", n, mean, "condition", gain)
        return Diagnosis("uncertain", "mixed_evidence", n, mean)
    shift = _change(labels)
    if shift:
        split, score = shift
        if len(labels) - split < 8:
            return Diagnosis("uncertain", "recent_change", n, mean)
        tail = Counter(labels[-8:])
        if (_distance(tail, Counter(labels[:split])) <= _distance(tail, Counter(labels[split:]))
                or _change(labels[:split]) or _change(labels[split:])):
            return Diagnosis("uncertain", "mixed_changes", n, mean)
        return Diagnosis("pattern", "within_condition_shift", n, mean, split=split, change_score=score)
    if n >= 16 and _distance(Counter(labels[:len(labels)//2]), Counter(labels[len(labels)//2:])) < 0.3:
        for name in sorted(("frequency", "order_two"), key=lambda k: -sum(gains[k])):
            series = gains[name]
            gain = sum(series) / n
            if gain >= 0.06 and sum(series[:n//2]) > 0 and sum(series[n//2:]) > 0:
                return Diagnosis("model", "persistent_prediction_gap", n, mean, name, gain)
    return Diagnosis("uncertain", "no_stable_signal", n, mean)


def replay(events: tuple[tuple[str, Response], ...]) -> Diagnosis:
    """Simulator only. Real observations require the verified delivery path."""
    model = _model()
    steps = []
    for i, (condition, actual) in enumerate(events):
        steps.append(Step(condition, actual, _predict(model, i)))
        model.observe("partner", actual)
    return diagnose(tuple(steps))
