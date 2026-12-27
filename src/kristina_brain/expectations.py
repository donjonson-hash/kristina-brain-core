"""Delayed, observable outcomes for one relationship. No dialogue text or model calls."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from .routing import plan_readings
from .state_store import StateStore

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}")
_OUTCOMES = ("occurred", "did_not_occur", "unknown", "withdrawn")
_MAX_PENDING = 32
_MAX_KEYS = 128
_HISTORY = 64


class ExpectationConflict(ValueError):
    """An event is stale, unobserved or inconsistent with an existing record."""


def _validate_ids(**fields: str) -> None:
    for name, value in fields.items():
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise ValueError(f"{name} must be an opaque identifier matching {_ID.pattern}")


def _anchor(dialogue: Mapping[str, Any], event_id: str) -> int:
    if dialogue.get("last_user_event_id") != event_id:
        raise ExpectationConflict("event must be the latest ingested observation in this scope")
    return int(dialogue["revision"])


def _inbound(dialogue: Mapping[str, Any]) -> int:
    # 1.15 snapshots have only a shared revision. apply_assistant_turn preserves
    # its old value before advancing that counter on the first subsequent reply.
    return int(dialogue.get("last_user_revision", dialogue.get("revision", 0)))


def requires_sources(state: Mapping[str, Any]) -> bool:
    return bool(state.get("source_heads") or state.get("require_observation_source"))


def needs_evidence_review(state: Mapping[str, Any]) -> bool:
    # Old cumulative counts may include simulations older than the 64-row history.
    # Never "repair" them by subtracting just the suspicious rows still in view.
    return bool(
        (requires_sources(state) or state.get("scene"))
        and state.get("beliefs") and not state.get("checked_outcomes")
    )


def _bind_observation(
    state: dict[str, Any], dialogue: Mapping[str, Any], event_id: str, *, allow_report: bool = False,
) -> dict[str, Any]:
    """Bind the exact inbound turn inside each CAS attempt, before publishing effects."""
    _anchor(dialogue, event_id)
    inbound = _inbound(dialogue)
    if inbound <= state.get("scene_cleared_at", 0):
        raise ExpectationConflict("memory was cleared, ingest a new observation")
    head = state.get("source_heads", {}).get("observation", {})
    scene = state.get("scene", {})
    # With routing enabled, even the first incoming turn is staged for a source.
    # A caller racing its registration must not take the legacy path.
    if requires_sources(state) or dialogue.get("_memory_signals", {}).get("observation"):
        if head.get("event_id") != event_id or head.get("revision") != inbound:
            raise ExpectationConflict("register the current observation source before using it as evidence")
        origin = {"kind": head["kind"], "source_id": head["source_id"]}
    elif scene.get("event_id") == event_id:
        origin = {"kind": scene.get("origin")}
    else:
        # The pre-journal API is a host attestation. Never use this fallback
        # for a missing turn in a journaled relationship, even after reset.
        state["untyped_revision"] = inbound
        return {"kind": "host"}

    kind = origin["kind"]
    if kind not in ("confirmed", "observed") and not (allow_report and kind == "reported"):
        raise ExpectationConflict("this source cannot establish the requested observation")
    return origin


def _snapshot(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "pending": list(raw.get("pending", [])),
        "beliefs": dict(raw.get("beliefs", {})),
        "history": list(raw.get("history", [])),
    }


class ExpectationMemory:
    """Compare-and-swap protects the pending record, evidence and counts as one unit."""

    def __init__(self, store: StateStore) -> None:
        self.store = store

    async def read(self, scope_id: str) -> dict[str, Any]:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        state = await self.store.get_expectation_state(scope_id) or {}
        result = _snapshot(state)
        if needs_evidence_review(state):
            result["review_required"] = True
        return result

    async def transact(
        self,
        scope_id: str,
        mutate: Callable[[dict[str, Any], Mapping[str, Any]], bool],
        *,
        clear: bool = False,
        plan_at: datetime | None = None,
        reflect_outcome_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Commit observations and derived goals together, including when writers race a reset."""
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        for _ in range(8):
            raw = await self.store.get_expectation_state(scope_id) or {}
            state = {**raw, **_snapshot(raw)}
            dialogue = await self.store.get_dialogue_state(scope_id) or {}
            if not mutate(state, dialogue):
                return {**state, "applied": False}
            # No event, source or observer IDs survive a reset. Keep the boundary
            # and the source requirement so erasure cannot downgrade validation.
            revision = int(dialogue.get("revision", 0))
            payload = {"scene_cleared_at": revision} if clear else state
            if clear and requires_sources(raw):
                payload["require_observation_source"] = True
            options: dict[str, Any] = {}
            if clear and (raw.get("source_heads") or dialogue.get("_memory_signals")):
                options["clear_sources"] = True
            if plan_at is not None:
                source_id = state["prospects"]["pending"][-1].get("source_id")
                if source_id:
                    entry = await self.store.get_memory_entry(scope_id, source_id)
                    if entry is None:
                        continue  # A reset may have raced this plan.
                    if notes := plan_readings(entry, plan_at):
                        options.update(memory_notes=notes, memory_cues=["@prospective"])
            detail = {}
            if reflect_outcome_at is not None:
                # Recompute after every CAS miss. A stale note must never outlive its evidence.
                result, note = await self._reflect_outcome(scope_id, state, reflect_outcome_at)
                detail["reflection"] = result
                if note is not None:
                    state["reflection_basis_revision"] = state["history"][-1]["outcome_revision"]
                    options["memory_notes"] = [note]
            if await self.store.commit_expectation_state(
                scope_id,
                payload,
                expected_rev=int(raw.get("rev", 0)),
                expected_dialogue_revision=revision,
                **options,
            ):
                return {**payload, "applied": True, **detail}
        raise ExpectationConflict("concurrent changes, read the current expectations and retry")

    async def _update(
        self,
        scope_id: str,
        mutate: Callable[[dict[str, Any], Mapping[str, Any]], bool],
        *,
        clear: bool = False,
    ) -> dict[str, Any]:
        state = await self.transact(scope_id, mutate, clear=clear)
        return {**_snapshot(state), "applied": state["applied"]}

    async def clear(self, scope_id: str) -> dict[str, Any]:
        affected = False

        def erase(state: dict[str, Any], dialogue: Mapping[str, Any]) -> bool:
            nonlocal affected
            # Recompute on each CAS retry. As in 1.16 a reply alone is not a new
            # observation. Fence off late annotations even when nothing was erased.
            inbound = _inbound(dialogue)
            cleared = state.get("scene_cleared_at", 0)
            affected = any(
                state.get(k) for k in (
                    "pending", "beliefs", "history", "goals", "scene", "episodes", "past", "prospects", "source_heads",
                )
            ) or bool(dialogue.get("last_user_event_id") and inbound > cleared)
            return affected or bool(dialogue.get("_memory_signals")) or bool(dialogue.get("last_reply_id") and dialogue["revision"] > cleared)

        result = await self._update(scope_id, erase, clear=True)
        return {**result, "applied": affected}

    async def open(
        self,
        scope_id: str,
        *,
        expectation_id: str,
        key: str,
        source_event_id: str,
        prediction: float | None = None,
        delivered_reply_id: str | None = None,
    ) -> dict[str, Any]:
        _validate_ids(expectation_id=expectation_id, key=key, source_event_id=source_event_id)
        if delivered_reply_id is not None:
            _validate_ids(delivered_reply_id=delivered_reply_id)
        if prediction is not None and (
            isinstance(prediction, bool)
            or not isinstance(prediction, (int, float))
            or not 0 <= prediction <= 1
            or not math.isfinite(prediction)
        ):
            raise ValueError("prediction must be a finite probability in [0, 1]")

        def begin(state: dict[str, Any], dialogue: Mapping[str, Any]) -> bool:
            pending = state["pending"]
            for previous in pending + state["history"]:
                if previous["expectation_id"] == expectation_id:
                    if (
                        previous["key"] == key
                        and previous["source_event_id"] == source_event_id
                        and previous.get("delivered_reply_id") == delivered_reply_id
                        and (prediction is None or previous["prediction"] == prediction)
                    ):
                        return False
                    raise ExpectationConflict("expectation_id already used for another prediction")
            origin = _bind_observation(state, dialogue, source_event_id, allow_report=True)
            if needs_evidence_review(state):
                raise ExpectationConflict("review pre-upgrade evidence before reusing these beliefs")
            if delivered_reply_id is not None and delivered_reply_id != dialogue.get("last_reply_id"):
                raise ExpectationConflict("reply must be the latest accepted turn after this observation")
            keys = {p["key"] for p in pending}
            if key in keys:
                raise ExpectationConflict("an expectation for this key is already pending")
            if len(pending) >= _MAX_PENDING or len(keys | state["beliefs"].keys() | {key}) > _MAX_KEYS:
                raise ExpectationConflict("expectation capacity reached for this scope")
            belief = state["beliefs"].get(key, {})
            pending.append(
                {
                    "expectation_id": expectation_id,
                    "key": key,
                    "source_event_id": source_event_id,
                    "source_revision": _inbound(dialogue),
                    "source_origin": origin,
                    "delivered_reply_id": delivered_reply_id,
                    "prediction": belief.get("probability", 0.5) if prediction is None else float(prediction),
                }
            )
            return True

        return await self._update(scope_id, begin)

    async def _reflect_outcome(
        self, scope_id: str, state: dict[str, Any], at: datetime,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """A forecast can link two observations. Its error never determines emotional sign."""
        from .reflection import plan_review

        history = state["history"]
        current = history[-1]
        if current["outcome"] == "withdrawn":
            return {"status": "defer", "reason": "withdrawn"}, None
        if current["outcome_revision"] <= state.get("reflection_basis_revision", 0) or any(
            item["outcome_event_id"] == current["outcome_event_id"] for item in history[:-1]
        ):
            return {"status": "defer", "reason": "shared_outcome"}, None
        original = current.get("source_origin", {}).get("source_id")
        observed = current["outcome_origin"].get("source_id")
        if not original or not observed:
            return {"status": "defer", "reason": "unlinked_outcome"}, None
        strength = abs(current["prediction_error"])
        if strength == 0.5:
            return {"status": "defer", "reason": "uninformative_prediction"}, None
        if strength < 0.5:
            return {"status": "keep", "reason": "prediction_confirmed"}, None
        entry = await self.store.get_memory_entry(scope_id, original)
        basis = await self.store.get_memory_entry(scope_id, observed)
        if not entry or not basis or any(
            record["source"]["event_id"] != current[f"{prefix}_event_id"]
            or record["source"]["revision"] != current[f"{prefix}_revision"]
            for record, prefix in ((entry, "source"), (basis, "outcome"))
        ):
            return {"status": "defer", "reason": "unlinked_outcome"}, None
        return plan_review(entry, basis, at, route="prediction", strength=strength)

    async def resolve(
        self,
        scope_id: str,
        *,
        expectation_id: str,
        outcome_event_id: str,
        outcome: str,
        reflect_at: datetime | None = None,
    ) -> dict[str, Any]:
        _validate_ids(expectation_id=expectation_id, outcome_event_id=outcome_event_id)
        if outcome not in _OUTCOMES:
            raise ValueError(f"outcome must be one of {_OUTCOMES}")

        def observe(state: dict[str, Any], dialogue: Mapping[str, Any]) -> bool:
            history = state["history"]
            for previous in history:
                if previous["expectation_id"] == expectation_id:
                    if previous["outcome_event_id"] == outcome_event_id and previous["outcome"] == outcome:
                        return False
                    raise ExpectationConflict("this expectation has already been resolved")
            item = next((p for p in state["pending"] if p["expectation_id"] == expectation_id), None)
            if item is None:
                raise ExpectationConflict("no pending expectation with this id")
            _anchor(dialogue, outcome_event_id)
            inbound = _inbound(dialogue)
            if (
                item["source_revision"] <= state.get("scene_cleared_at", 0)
                or inbound <= item["source_revision"]
                or outcome_event_id == item["source_event_id"]
            ):
                raise ExpectationConflict("outcome requires a distinct, later observation")
            if outcome == "unknown":
                return False

            origin = _bind_observation(state, dialogue, outcome_event_id, allow_report=outcome == "withdrawn")
            key = item["key"]
            error = None
            if outcome != "withdrawn":
                if any(h["key"] == key and h["outcome_event_id"] == outcome_event_id for h in history):
                    raise ExpectationConflict("observation already used for this key")
                if needs_evidence_review(state) or (requires_sources(state) and "source_origin" not in item):
                    raise ExpectationConflict("review pre-upgrade evidence before scoring this expectation")
                if not state["beliefs"]:
                    state["checked_outcomes"] = True
                counts = state["beliefs"].get(key, {})
                observed = int(outcome == "occurred")
                positive = counts.get("positive", 0) + observed
                negative = counts.get("negative", 0) + 1 - observed
                # Beta(1,1). A supplied prediction is a forecast, never a pseudo-observation.
                state["beliefs"][key] = {
                    "positive": positive,
                    "negative": negative,
                    "probability": (positive + 1) / (positive + negative + 2),
                }
                error = observed - item["prediction"]
            state["pending"].remove(item)
            history.append(
                {
                    **item,
                    "outcome_event_id": outcome_event_id,
                    "outcome_revision": inbound,
                    "outcome_origin": origin,
                    "outcome": outcome,
                    "prediction_error": error,
                }
            )
            state["history"] = history[-_HISTORY:]
            return True

        state = await self.transact(scope_id, observe, reflect_outcome_at=reflect_at)
        result = {**_snapshot(state), "applied": state["applied"]}
        if reflect_at is not None:
            result["reflection"] = state.get("reflection") or {
                "status": "defer", "reason": "unknown" if outcome == "unknown" else "already_resolved",
            }
        return result
