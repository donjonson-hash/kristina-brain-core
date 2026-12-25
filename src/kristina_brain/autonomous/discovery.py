"""Learn a single additional predictor within a time band and test it prospectively."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from statistics import median
from typing import Any

from .calibration import CAP, MIN_BIAS, _period_record, _sample
from .store import Journal

Row = dict[str, Any]
FEATURES = ("elapsed", "loneliness", "v_cognitive", "night")
TRAIN = 8
MIN_SIDE = 3
CHECKS = 4
VERSION = "contact.forecast.v3"


def _features(f: Row, at: datetime) -> Row:
    return dict(elapsed=(at - datetime.fromisoformat(f["at"])).total_seconds(),
                loneliness=f["state"]["loneliness"], v_cognitive=f["state"]["v_cognitive"],
                night=int(f["night"]))


def _offset(rows: list[Row]) -> float:
    return float(round(max(-CAP, min(CAP, median(r["error"] for r in rows))), 8))


def _loss(rows: list[Row], offset: float) -> float:
    return fsum(abs(r["error"] - offset) for r in rows)


def fit(rows: list[Row]) -> Row:
    """Search midpoints on training data alone. A tied feature has no priority."""
    result = dict(status="collecting", samples=len(rows), checks=0)
    if len(rows) < TRAIN:
        return result
    pooled = _offset(rows)
    control = min(_loss(rows, pooled), _loss(rows, 0.0))
    best: list[Row] = []
    for feature in FEATURES:
        values = sorted({r[feature] for r in rows})
        options = []
        for a, b in zip(values, values[1:], strict=False):
            threshold = round((a + b) / 2, 10)
            left = [r for r in rows if r[feature] <= threshold]
            right = [r for r in rows if r[feature] > threshold]
            if min(len(left), len(right)) < MIN_SIDE:
                continue
            low, high = _offset(left), _offset(right)
            gain = round((control - _loss(left, low) - _loss(right, high)) / len(rows), 8)
            options.append(dict(feature=feature, threshold=threshold, offsets=[low, high], gain=gain))
        if options:
            best.append(max(options, key=lambda item: item["gain"]))
    best.sort(key=lambda item: item["gain"], reverse=True)
    if not best or best[0]["gain"] < MIN_BIAS or (
        len(best) > 1 and round(best[0]["gain"] - best[1]["gain"], 8) < MIN_BIAS
    ):
        return dict(result, status="ambiguous")
    return dict(result, **best[0], status="testing", pooled=pooled, basis=[r["id"] for r in rows],
                tests=[], counts=[0, 0], gains=[0.0, 0.0], pooled_gains=[0.0, 0.0])


def adjustment(rule: Row, f: Row, at: datetime) -> tuple[int, float]:
    side = int(_features(f, at)[rule["feature"]] > rule["threshold"])
    return side, rule["offsets"][side]


def score(rule: Row, f: Row, at: datetime, base: float, actual: float) -> Row:
    """Score the frozen alternative even while it is only a shadow estimate."""
    side, offset = adjustment(rule, f, at)
    expected = round(base + offset, 8)
    error = round(actual - expected, 8)
    return dict(status=rule["status"], side=side, expected=expected, error=error,
                gain=round(abs(actual - base) - abs(error), 8),
                pooled_gain=round(abs(actual - base - rule["pooled"]) - abs(error), 8))


def _advance(rule: Row, check: Row, uid: str) -> None:
    if rule["status"] == "active":
        if check["gain"] <= -MIN_BIAS:
            rule["status"] = "rejected"
        return
    side = check["side"]
    rule["checks"] += 1
    rule["tests"].append(uid)
    rule["counts"][side] += 1
    for key in ("gain", "pooled_gain"):
        totals = rule[key + "s"]
        totals[side] = round(totals[side] + check[key], 8)
    if min(rule["counts"]) >= CHECKS // 2:
        wins = all(rule[key][i] >= MIN_BIAS * rule["counts"][i]
                   for key in ("gains", "pooled_gains") for i in (0, 1))
        rule["status"] = "active" if wins else "rejected"
    elif rule["checks"] >= 2 * CHECKS:
        rule["status"] = "rejected"


async def discover(db: Journal, subject: str, period: str, history: list[Row]) -> Row:
    """Replay non-overlapping observations, never mint a test on a past prediction."""
    rows: list[Row] = []
    rule = fit(rows)
    last = 0
    for ep in reversed(history):
        if ep["first"] <= last:
            continue
        record = await db.anticipation_record(ep["scene"])
        if not record:
            return dict(status="unavailable", samples=0, checks=0)
        f = record["forecast"]
        branch = f.get("periods", {}).get(period, {})
        if f.get("model") != VERSION or branch.get("status") != "predicted":
            continue
        state = f.get("state")
        if (not isinstance(state, dict) or type(f.get("night")) is not bool
                or any(type(state.get(k)) not in (int, float) or not 0 <= state[k] <= 1
                       for k in ("loneliness", "v_cognitive"))):
            return dict(status="unavailable", samples=0, checks=0)
        projected = _period_record(record, period, ep)
        if not _sample(projected, ep, subject):
            return dict(status="unavailable", samples=0, checks=0)
        last = ep["last"]
        end = datetime.fromisoformat(ep["at"])
        review = record["review"]
        frozen = branch.get("discovery") or {}
        if rule["status"] in ("testing", "active"):
            # A rolling history may have lost the evidence for an older rule.
            # Only the same committed split and the same checks can continue it.
            if frozen != rule:
                rows, rule = [], fit([])
                continue
            check = score(rule, f, end, branch["expected"], ep["actual"])
            if review.get("discovery_score") != check:
                return dict(status="unavailable", samples=0, checks=0)
            _advance(rule, check, ep["outcome"])
            continue
        if rule["status"] == "rejected":
            rows = []
        rows.append(dict(_features(f, end), id=ep["outcome"], error=review["period_score"]["error"]))
        rows = rows[-TRAIN:]
        rule = fit(rows)
    return rule
