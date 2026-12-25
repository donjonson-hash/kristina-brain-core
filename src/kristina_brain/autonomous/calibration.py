"""Prequential bias correction. A trial cannot affect a choice until it wins twice."""
from __future__ import annotations

from statistics import median
from typing import Any

from .store import Journal

Row = dict[str, Any]
MIN_BIAS = 0.0005
CAP = 0.01
TRAIN = 3
CHECKS = 2


def errors(forecast: Row, actual: float) -> Row:
    """Compare the issued estimate and its frozen alternatives with one outcome."""
    cal = forecast.get("calibration")
    if not cal:
        return {}
    raw = round(actual - cal["baseline"], 8)
    result = dict(baseline_error=raw)
    if cal["status"] in ("testing", "active"):
        result["candidate_error"] = round(raw - cal["candidate"], 8)
    return result


def _sample(record: Row | None, episode: Row, subject: str) -> Row | None:
    if not record or record["outcome"] != episode["outcome"] or record["last"] != episode["last"]:
        return None
    f, review = record["forecast"], record.get("review") or {}
    if (f.get("status") != "predicted" or f.get("object_id") != subject
            or f.get("event_id") != episode["scene"] or f.get("revision") != episode["first"]
            or review.get("status") != "compared" or review.get("event_id") != episode["outcome"]
            or review.get("scene") != episode["scene"] or review.get("actual") != episode["actual"]
            or review.get("expected") != f["expected"]
            or review.get("error") != round(episode["actual"] - f["expected"], 8)):
        return None
    cal = f.get("calibration") or {}
    if cal:
        if (round(cal["baseline"] + cal["offset"], 8) != f["expected"]
                or any(review.get(k) != v for k, v in errors(f, episode["actual"]).items())):
            return None
    # Stage 09 reviews can establish bias but cannot count as prospective checks.
    return dict(id=episode["outcome"], first=episode["first"], last=episode["last"],
                raw=review["baseline_error"] if cal else review["error"], trial=cal)


def period_score(period: str, branch: Row, actual: float) -> Row:
    """Only score an estimate issued before the outcome for this period."""
    if branch.get("status") != "predicted":
        return dict(period=period, status=branch.get("status", "insufficient"))
    expected = branch["expected"]
    return dict(period=period, status="compared", expected=expected, actual=actual,
                error=round(actual - expected, 8), **errors(branch, actual))


def _period_record(record: Row, period: str, episode: Row) -> Row | None:
    """Restrict both the forecast and its prospective check to one elapsed interval."""
    forecast, review = record["forecast"], record.get("review") or {}
    branch = forecast.get("periods", {}).get(period)
    if not branch or branch.get("status") != "predicted":
        return dict(record, review=None) if (review.get("period_score") or {}).get("status") == "compared" else None
    if "calibration" not in branch or "expected" not in branch:
        return dict(record, review=None)
    score = review.get("period_score")
    if (review.get("status") != "compared" or score != period_score(period, branch, episode["actual"])
            or review.get("at") != episode["at"] or forecast.get("at") != episode["started"]):
        return dict(record, review=None)
    return dict(record, forecast=dict(forecast, **branch), review=dict(review, **score))


async def correction(db: Journal, base: Row, history: list[Row], *, period: str | None = None) -> Row:
    """Replay verified outcomes in completion order, bounded by the stage 09 window."""
    status, candidate, checks = "collecting", 0.0, 0
    run: list[Row] = []
    basis: list[str] = []
    tests: list[str] = []
    last = 0
    for episode in reversed(history):
        record = await db.anticipation_record(episode["scene"])
        if period and record:
            record = _period_record(record, period, episode)
        sample = _sample(record, episode, base["object_id"])
        if not sample:
            # A broken comparison breaks the streak, including any active trial.
            if record and record["forecast"].get("status") == "predicted":
                status, candidate, checks = "collecting", 0.0, 0
                run, basis, tests = [], [], []
            continue
        if sample["first"] <= last:
            # A delayed outcome cannot validate a candidate based on later knowledge.
            continue
        last = sample["last"]
        if status == "rejected":
            status, candidate, checks = "collecting", 0.0, 0
            run, basis, tests = [], [], []
        if status in ("testing", "active"):
            trial = sample["trial"]
            if (trial.get("status") == status and trial.get("candidate") == candidate
                    and trial.get("basis") == basis and trial.get("tests") == tests):
                tests.append(sample["id"])
                checks += 1
                if abs(round(sample["raw"] - candidate, 8)) >= abs(sample["raw"]):
                    status = "rejected"
                elif checks >= CHECKS:
                    status = "active"
                continue
            # No recorded shadow estimate for this trial. Start fresh, never backtest.
            status, candidate, checks = "collecting", 0.0, 0
            run, basis, tests = [], [], []
        residual = sample["raw"]
        if not run or run[-1]["raw"] * residual <= 0 or abs(residual) < MIN_BIAS:
            run = []
        if abs(residual) >= MIN_BIAS:
            run.append(sample)
        if len(run) == TRAIN:
            candidate = min(CAP, max(-CAP, median(s["raw"] for s in run)))
            basis = [s["id"] for s in run]
            status = "testing"
    return dict(status=status, candidate=candidate, offset=candidate if status == "active" else 0.0,
                samples=len(run), checks=checks, basis=basis, tests=tests, baseline=base["expected"],
                baseline_decision=base["decision"], changed=False)
