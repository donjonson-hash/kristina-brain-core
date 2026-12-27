"""Value the marginal effect of a simulated contact, never the observation itself."""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..emotions import REACTION_DELTAS
from ..homeostasis import NeurotransmitterPool, OpKind
from ..neuro import NeuromodulatorField

if TYPE_CHECKING:
    from . import AutonomousCore

Row = dict[str, Any]
TURN_COST = 0.025
MODEL = "contact.v1"


def _balance(before: Row, after: Row) -> Row:
    # Marginal relief is larger at higher unmet need. Resource becomes more
    # expensive as reserves run low. Neither term depends on the object label.
    relief = before["loneliness"] ** 2 - after["loneliness"] ** 2
    cost = (1 - after["v_cognitive"]) ** 2 - (1 - before["v_cognitive"]) ** 2
    return dict(relief=round(relief, 8), cost=round(cost, 8), value=round(relief - cost, 8))


async def measure_contact(core: AutonomousCore, subject: str, uid: str, turns: int, at: datetime) -> Row:
    """Called once inside the same SQLite turn as ingest and source binding."""
    brain, db, scope = core._brain, core._db, core._scope
    # Both quiet drift and the neutral registration have already happened.
    # Do not ingest a second event or run the clock again to measure this effect.
    raw = await db.load_fast_state(scope)
    if raw is None:
        raise RuntimeError("Missing contact baseline")
    state = await brain.homeostasis.load_state(scope)
    before = dict(loneliness=raw["state"]["loneliness"], v_cognitive=state.energy.v_cognitive)
    ref = dict(model=MODEL, event_id=uid, object_id=subject, contact_turns=turns, at=at.isoformat())
    if turns:
        modes = await brain.modes.snapshot_readonly(scope, at=at)
        chem = NeuromodulatorField.from_brain_state(raw, modes)
        nt = state.nt_override or NeurotransmitterPool.from_mapping(chem.to_dict())
        entropy = state.priors.synaptic_entropy()
        for _ in range(turns):
            allowed, _ = state.energy.gate_and_consume(OpKind.HABIT_GREEN, TURN_COST, nt, entropy)
            if not allowed:
                # The local copy was never saved. An incomplete measurement is not a zero.
                return dict(ref, status="unavailable", reason="insufficient_reserve")
        delta = turns * REACTION_DELTAS["neutral"]["loneliness"]
        raw["state"]["loneliness"] = round(max(0.0, before["loneliness"] + delta), 4)
        await db.save_fast_state_atomic(scope, raw)
        await brain.homeostasis.save_state(scope, state)
    fast = await db.load_fast_state(scope)
    if fast is None:
        raise RuntimeError("Missing contact result")
    actual = await brain.homeostasis.load_state(scope)
    after = dict(loneliness=fast["state"]["loneliness"], v_cognitive=actual.energy.v_cognitive)
    return dict(ref, status="measured", before=before, after=after, **_balance(before, after))


def checked(record: Row | None, original: Row, subject: str, revision: int) -> Row | None:
    """Recompute the balance from the historical snapshots, never today's mood."""
    if (not record or record["object_id"] != subject or record["outcome"] != original["id"]
            or record["revision"] != revision or record["scene"] != original["consequence_of"]):
        return None
    item = record["valuation"]
    if not isinstance(item, dict):
        return None
    ref = dict(model=MODEL, object_id=subject, event_id=record["outcome"],
               contact_turns=original["contact_turns"], at=record["at"])
    if any(item.get(k) != v for k, v in ref.items()):
        return None
    if item.get("status") == "unavailable":
        return dict(ref, status="unavailable")
    before, after = item.get("before"), item.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    for point in (before, after):
        if set(point) != {"loneliness", "v_cognitive"}:
            return None
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point.values()):
            return None
    if not ref["contact_turns"] and before != after:
        return None
    if after["loneliness"] > before["loneliness"] or after["v_cognitive"] > before["v_cognitive"]:
        return None
    expected = dict(ref, status="measured", before=before, after=after, **_balance(before, after))
    return expected if expected == item else None
