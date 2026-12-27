"""Prospective contact value by emotional state. No edits to the contact score or to actions."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from ..emotions import FAST_STATE_KEYS, REACTION_DELTAS
from . import conditions
from .store import Journal
from .valuation import TURN_COST, _balance

Row = dict[str, Any]
VERSION = "affect.value.v1"
SCALES = {"direct": tuple(FAST_STATE_KEYS), "residual": tuple(k for k in FAST_STATE_KEYS if k != "loneliness")}


def _reference(point: Row, turns: int) -> float:
    # Projection at presentation. Never substitute the later pre-contact measurements.
    after = dict(loneliness=max(0.0, point["loneliness"] + turns * REACTION_DELTAS["neutral"]["loneliness"]),
                 v_cognitive=max(0.0, point["v_cognitive"] - turns * TURN_COST))
    return float(_balance(point, after)["value"])


def _key(turns: int, start: str, end: str) -> str:
    seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    return f"{turns}/{int(seconds)}"


def _predictions(models: Row, state: Row) -> Row:
    result: Row = {}
    for name in SCALES:
        rule = models.get(name, {}).get("rule", {})
        if rule.get("status") in ("testing", "active"):
            side = int(state[rule["feature"]] > rule["threshold"])
            pred = dict(side=side, estimate=rule["estimates"][side], pooled=rule["pooled"])
            if name == "residual":
                pred["reference"] = 0.0
            result[name] = dict(rule=rule, prediction=pred)
    return result


def _learn(models: Row, state: Row, frozen: Row, value: float, baseline: float) -> None:
    models["samples"] = models.get("samples", 0) + 1
    for name, scales in SCALES.items():
        model = models.setdefault(name, {})
        rule = model.get("rule", conditions._fit([]))
        issued = frozen.get(name, {})
        if rule["status"] in ("testing", "active") and issued.get("rule") != rule:
            # The bounded journal may have lost part of the original training history.
            # Do not award a retrospective check to a different hypothesis.
            model.clear()
            rule = conditions._fit([])
        conditions._advance(model, rule, state, issued.get("prediction"),
                            value if name == "direct" else value - baseline, candidates_for_split=scales)


def _valid(scene: Row, point: Row) -> bool:
    state = scene.get("after", {})
    return (isinstance(state, dict) and all(type(state.get(k)) in (float, int) and 0 <= state[k] <= 1
                                          for k in FAST_STATE_KEYS)
            and state["loneliness"] == point["loneliness"] and state == scene["affect_forecast"].get("scales"))


async def prepare(db: Journal, history: list[Row] | None, point: Row, state: Row) -> tuple[Row, Row]:
    """Compare like objects at equal presentation resource. Never assume future duration or turns."""
    if history is None:
        return dict(status="unavailable"), {}
    groups: Row = {}
    basis = []
    last = 0
    for episode in reversed(history):
        turns = episode["contact_turns"]
        if not turns or episode["first"] <= last:
            continue
        prior = await db.affect_event(episode["scene"])
        saved = prior.get("affect_forecast", {})
        if saved.get("version") != VERSION:
            continue
        header = prior.get("anticipation", {})
        if (header.get("event_id") != episode["scene"] or header.get("at") != episode["started"]
                or header.get("revision") != episode["first"]):
            return dict(status="unavailable"), {}
        start = header["state"]
        if start["v_cognitive"] != point["v_cognitive"]:
            continue
        if not _valid(prior, start) or saved.get("reserve") != start["v_cognitive"]:
            return dict(status="unavailable"), {}
        last = episode["last"]
        key = _key(turns, episode["started"], episode["at"])
        models = groups.setdefault(key, {})
        committed = saved["branches"].get(key, {})
        if committed != _predictions(models, prior["after"]):
            # Ignore any unrepeatable check. Training can resume from measured values.
            committed = {}
        _learn(models, prior["after"], committed, episode["actual"], _reference(start, turns))
        basis.append(episode["outcome"])
    branches = {key: _predictions(models, state) for key, models in groups.items()}
    return dict(version=VERSION, scales=dict(state), reserve=point["v_cognitive"], basis=basis, branches=branches,
                baselines=[_reference(point, n) for n in range(1, 9)]), groups


async def review(db: Journal, scene_id: str, subject: str, measured: Row) -> Row:
    from .anticipation import _history

    if measured.get("status") != "measured" or not measured.get("contact_turns"):
        return dict(status="unavailable")
    scene = await db.affect_event(scene_id)
    saved = scene.get("affect_forecast", {})
    if saved.get("version") != VERSION:
        return dict(status="unavailable")
    f = scene["anticipation"]
    origin = await db.object_scene(scene_id)
    if (not origin or f["revision"] != origin["revision"] or scene["at"] != f["at"]
            or not _valid(scene, f["state"]) or f["object_id"] != subject or f["event_id"] != scene_id):
        return dict(status="unavailable")
    since = (await db.get_expectation_state(db.scope) or {}).get("scene_cleared_at", 0)
    history = await _history(db, subject, since, f["revision"], datetime.fromisoformat(f["at"]))
    forecast, groups = await prepare(db, history, f["state"], scene["after"])
    if forecast != saved:
        return dict(status="unavailable")
    turns = measured["contact_turns"]
    key = _key(turns, f["at"], measured["at"])
    models = groups.get(key, {})
    baseline = saved["baselines"][turns - 1]
    predictions = saved["branches"].get(key, {})
    _learn(models, scene["after"], predictions, measured["value"], baseline)
    adjusted = baseline
    residual = predictions.get("residual", {})
    if residual.get("rule", {}).get("status") == "active":
        adjusted += residual["prediction"]["estimate"]
    return dict(status="reviewed", turns=turns, samples=models["samples"], adjusted=adjusted,
                actual=measured["value"], baseline=baseline, issued=predictions,
                direct=models["direct"]["rule"], residual=models["residual"]["rule"])


async def latest(db: Journal, valuation: Row) -> Row:
    if valuation.get("status") != "measured":
        return dict(status=valuation.get("status", "idle"))
    result = await db.affect_event(valuation["event_id"])
    view: Row = result.get("affect_value", {})
    if (view.get("status") != "reviewed" or view.get("actual") != valuation["value"]
            or view.get("turns") != valuation["contact_turns"]):
        return dict(status="unavailable")
    return {k: view[k] for k in ("status", "turns", "samples", "actual", "baseline", "adjusted", "direct", "residual")}
