"""Prospective tests for conditions associated with waking forecast errors."""
from __future__ import annotations

from datetime import datetime, timedelta
from math import fsum
from statistics import mean
from typing import Any

from .store import Journal

Row = dict[str, Any]
FEATURES = ("observations", "v_cognitive", "loneliness")
TRAIN = 8
MIN_SIDE = 3
MIN_CHECKS = 2
MAX_CHECKS = 8
EPS = 1e-8


def _fit(rows: list[Row], candidates_for_split: tuple[str, ...] = FEATURES) -> Row:
    result = dict(status="collecting", samples=len(rows), checks=0)
    if len(rows) < TRAIN:
        return result
    pooled = mean(r["loss"] for r in rows)
    candidates = []
    for feature in candidates_for_split:
        values = sorted({r[feature] for r in rows})
        for lo, hi in zip(values, values[1:], strict=False):
            threshold = (lo + hi) / 2
            groups = [[r["loss"] for r in rows if (r[feature] > threshold) == side] for side in (False, True)]
            if min(map(len, groups)) < MIN_SIDE:
                continue
            # One observation of shrinkage toward the training mean on each side.
            estimates = [(fsum(group) + pooled) / (len(group) + 1) for group in groups]
            gain = fsum((y - pooled) ** 2 - (y - m) ** 2
                        for group, m in zip(groups, estimates, strict=True) for y in group) / len(rows)
            candidates.append((gain, dict(feature=feature, threshold=threshold, estimates=estimates)))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    if (not candidates or candidates[0][0] <= EPS
            or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] <= EPS)):
        return dict(result, status="ambiguous")
    return dict(result, **candidates[0][1], status="testing", pooled=pooled, counts=[0, 0], gains=[0.0, 0.0])


def _models(view: Row) -> dict[str, str]:
    keys = {"state": "state"}
    choice = view.get("choice")
    if choice:
        keys["choice"] = choice["evening"] + "/" + choice["predicted"]
    return keys


async def freeze(db: Journal, record: Row, pending: Row) -> None:
    view = pending["view"]
    models = record.get("models", {})
    view["conditions"] = {kind: models.get(key, {}).get("rule", _fit([]))
                          for kind, key in _models(view).items()}
    pending["cursor"] = await db.event_cursor()


async def before_wake(db: Journal, record: Row, now: datetime) -> Row | None:
    """Only the evening snapshot and observations already committed before the wake tick."""
    pending = record.get("pending")
    if not pending or "cursor" not in pending:
        return None
    view = pending["view"]
    target = datetime.fromisoformat(view["target"])
    if not target <= now < target + timedelta(hours=1):
        return None
    count = await db.observation_count(pending["cursor"], view["at"], now.isoformat())
    if count is None:
        return None
    features = dict(view["before"], observations=count)
    context: Row = dict(observations=count)
    for kind, rule in view["conditions"].items():
        if rule["status"] not in ("testing", "active"):
            continue
        side = int(features[rule["feature"]] > rule["threshold"])
        estimate = rule["estimates"][side]
        context[kind] = dict(side=side, estimate=estimate, pooled=rule["pooled"])
        # Do not promote an open question or change the original forecast.
        if kind == "choice" and rule["status"] == "active" and view.get("revisit"):
            context["revisit"] = "open" if estimate >= 0.5 else view["revisit"]
    return context


def _advance(model: Row, frozen: Row, features: Row, prediction: Row | None, loss: float,
             *, candidates_for_split: tuple[str, ...] = FEATURES) -> None:
    if frozen["status"] not in ("testing", "active"):
        rows = [] if frozen["status"] == "rejected" else model.get("rows", [])
        rows = (rows + [dict(features, loss=loss)])[-TRAIN:]
        model.update(rows=rows, rule=_fit(rows, candidates_for_split))
        return
    if prediction is None:
        return
    # Create new counters so neither the evening nor the pre-wake snapshot can be revised.
    side = prediction["side"]
    counts, gains = list(frozen["counts"]), list(frozen["gains"])
    baseline = (loss - prediction["pooled"]) ** 2
    if "reference" in prediction:
        baseline = min(baseline, (loss - prediction["reference"]) ** 2)
    gain = baseline - (loss - prediction["estimate"]) ** 2
    counts[side] += 1
    gains[side] += gain
    rule = dict(frozen, counts=counts, gains=gains, checks=sum(counts))
    if frozen["status"] == "active":
        if gain < -EPS:
            rule["status"] = "rejected"
    elif min(counts) >= MIN_CHECKS:
        rule["status"] = "active" if min(gains) > EPS else "rejected"
    elif sum(counts) >= MAX_CHECKS:
        rule["status"] = "rejected"
    model["rule"] = rule


def review(record: Row, view: Row, context: Row | None) -> None:
    if context is None or "conditions" not in view:
        return
    view["context_check"] = context
    features = dict(view["before"], observations=context["observations"])
    models = record.setdefault("models", {})
    after = dict(view["conditions"])
    for kind, key in _models(view).items():
        if kind == "choice":
            choice = view["choice"]
            if choice.get("cancelled") is not False or "actual" not in choice:
                continue
            loss = float(choice["actual"] != choice["predicted"])
        else:
            loss = fsum(view["error"].values())
        model = models.setdefault(key, {})
        _advance(model, view["conditions"][kind], features, context.get(kind), loss)
        after[kind] = model["rule"]
    view["next_conditions"] = after
