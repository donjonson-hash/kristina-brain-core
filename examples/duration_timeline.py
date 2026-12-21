"""Synthetic dated controls. These are not the 32 independent model replies."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from kristina_brain.affect_shadow import Episode
from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice
from kristina_brain.relationship_duration import Visit, follow_up
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

EVENT = Episode("fiction", "origin", datetime(2025, 1, 1, tzinfo=UTC), ())


def visit(day, score, action):
    key = f"day-{day}"
    ep = Episode(EVENT.scope, key, EVENT.at + timedelta(days=day), ())
    public = Observation(ep.scope, key, "public", opportunity=True, choice="share")
    private = Observation(ep.scope, key, "private", opportunity=action is not None, choice=action)
    choice = Choice(ep.scope, key, "reader", True, None, None, private, public)
    return Visit(ep, choice, Reading(score, Ratings()), EVENT.event_id if day > 0 else None)


def replay(mode):
    # All series start alike. Only one variable changes at a time.
    reference = visit(-1, 0, "share")
    days = [1, 30, 90, 120, 180]
    loads = [8, 5, 1, 0, 0]
    actions = ["withhold"] * len(days)
    if mode == "reopened":
        actions[2:] = ["share"] * 3
    elif mode == "unavailable":
        actions[2:] = [None] * 3
    elif mode == "still_high":
        loads[2:] = [5, 4, 4]
    elif mode != "persistent":
        raise ValueError("unknown control")
    rows = [visit(*args) for args in zip(days, loads, actions, strict=True)]
    result = follow_up(reference, EVENT, rows, tolerance=1, spacing=timedelta(days=30))

    def offset(at):
        return (at - EVENT.at).days if at is not None else None

    def summary(run):
        return {"last_known_changed": run.changed, "previous_opposite": offset(run.previous_opposite),
                "first": offset(run.first), "confirmed": offset(run.confirmed), "last_seen": offset(run.last)}

    return {"burden": summary(result.burden), "boundary": summary(result.boundary),
            "joint_days": [offset(at) for at in result.joint_visits]}


if __name__ == "__main__":
    print(json.dumps({k: replay(k) for k in ("persistent", "reopened", "unavailable", "still_high")}, indent=2))
