"""Read-only decomposition of a contact forecast error against a pre-outcome reference."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from statistics import median
from typing import Any

from ..emotions import REACTION_DELTAS
from .calibration import MIN_BIAS
from .store import Journal
from .valuation import _balance

Row = dict[str, Any]
MODEL = "contact.reference.v1"
KEYS = ("loneliness", "v_cognitive")


def _replay(state: Row, contact: Row) -> float | None:
    """Hold the observed turn count and per-turn spend fixed, respecting saturation."""
    turns = contact["contact_turns"]
    spent = round(contact["before"]["v_cognitive"] - contact["after"]["v_cognitive"], 8)
    reserve = state["v_cognitive"]
    if turns and (reserve < spent or reserve - spent * (turns - 1) / turns < 0.05 - 1e-8):
        return None
    after = dict(loneliness=round(max(0.0, state["loneliness"] + turns * REACTION_DELTAS["neutral"]["loneliness"]), 4),
                 v_cognitive=round(reserve - spent, 6))
    return float(_balance(state, after)["value"])


async def reference(db: Journal, forecast: Row, history: list[Row]) -> Row:
    """Freeze a typical pre-contact state using only verified, earlier pairs."""
    shifts: list[Row] = []
    for episode in history:
        record = await db.anticipation_record(episode["scene"])
        if not record:
            return dict(status="unknown")
        past = record["forecast"]
        state = past.get("state")
        if (past.get("object_id") != forecast["object_id"] or past.get("event_id") != episode["scene"]
                or record["outcome"] != episode["outcome"] or record["revision"] != episode["first"]
                or record["last"] != episode["last"] or past.get("revision") != episode["first"]
                or not isinstance(state, dict)
                or any(type(state.get(k)) not in (int, float) or not 0 <= state[k] <= 1 for k in KEYS)):
            return dict(status="unknown")
        shifts.append({k: episode["before"][k] - state[k] for k in KEYS})
    typical = {k: round(forecast["state"][k] + median(d[k] for d in shifts), 4 if k == "loneliness" else 6)
               for k in KEYS}
    if any(not 0 <= v <= 1 for v in typical.values()):
        return dict(status="unknown")
    values = []
    for episode in history:
        if _replay(episode["before"], episode) != episode["actual"]:
            return dict(status="unknown")
        value = _replay(typical, episode)
        if value is None:
            return dict(status="unknown")
        values.append(value)
    return dict(status="ready", model=MODEL, state=typical, samples=len(values),
                value=round(fsum(values) / len(values), 8))


def decompose(forecast: Row, measured: Row, at: datetime) -> Row:
    """Order matters: change the contact at fixed state, then the state at fixed contact."""
    ref = forecast.get("reference") or {}
    delay = (at - datetime.fromisoformat(forecast["at"])).total_seconds()
    if delay < 0 or ref.get("status") != "ready" or ref.get("model") != MODEL:
        return dict(status="unknown")
    replay = _replay(ref["state"], measured)
    actual = measured["value"]
    if replay is None or _replay(measured["before"], measured) != actual:
        return dict(status="unknown")
    expected = forecast["expected"]
    baseline = forecast["calibration"]["baseline"]
    forecast_error = round(ref["value"] - expected, 8)
    contact = round(replay - ref["value"], 8)
    state = round(actual - replay, 8)
    error = round(actual - expected, 8)
    model_shift = abs(forecast_error) >= MIN_BIAS
    changed = max(abs(contact), abs(state)) >= MIN_BIAS
    if abs(error) < MIN_BIAS:
        kind = "offsetting" if model_shift or changed else "aligned"
    elif model_shift and changed:
        kind = "mixed"
    elif model_shift:
        kind = "forecast"
    elif changed:
        kind = "circumstances"
    else:
        return dict(status="unknown")
    return dict(status="assessed", kind=kind, delay_seconds=delay,
                reference_value=ref["value"], replay_value=replay,
                forecast_error=forecast_error, contact_effect=contact, state_effect=state,
                correction_gain=round(abs(round(actual - baseline, 8)) - abs(error), 8))
