"""Forecast state persistence (export/import) and schema migration (ADR-0007)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from kristina_brain.forecast import CounterPolicy, PlayerForecaster
from kristina_brain.forecast_eval import ACTIONS, PLAYERS, _features
from kristina_brain.forecast_schema import ContextSchema, migrate_player_state, migrate_population_state

V1 = ContextSchema.from_dict({
    "name": "duel", "version": 1, "actions": list(ACTIONS),
    "features": {"distance": ["near", "far"], "ability": ["ready", "cooldown"]},
})


def _stream(n: int = 800, seed: int = 5, player: str = "stationary") -> list[tuple[str, dict[str, str]]]:
    rng = random.Random(seed)
    feats: dict[str, str] | None = None
    history: list[str] = []
    out = []
    policy = PLAYERS[player].policy_at(0)
    for _ in range(n):
        feats = _features(rng, feats)
        action = policy(history, feats, rng)
        history.append(action)
        out.append((action, dict(feats)))
    return out


def _train(model: PlayerForecaster, stream: list[tuple[str, dict[str, str]]], keep: tuple[str, ...] | None = None) -> None:
    for action, feats in stream:
        f = {k: v for k, v in feats.items() if keep is None or k in keep}
        model.observe("p", action, f)


def _cells(state: dict[str, Any], memory: int = 0) -> dict[tuple[Any, ...], dict[str, float]]:
    """Cells keyed by (features, history), counts aligned to the state's step."""
    half_life = state["memory_half_lives"][memory]
    gamma = 1.0 if half_life is None else 0.5 ** (1.0 / half_life)
    now = state["step"]
    out = {}
    for c in state["memories"][memory]["cells"]:
        key = (tuple(tuple(kv) for kv in c["f"]), tuple(c["h"]))
        out[key] = {a: v * gamma ** (now - c["s"]) for a, v in c["c"].items()}
    return out


# -- persistence ----------------------------------------------------------------------------


def test_export_import_round_trip_continues_identically() -> None:
    stream = _stream()
    a = PlayerForecaster(ACTIONS)
    _train(a, stream[:600])
    b = PlayerForecaster(ACTIONS)
    exported = a.export_player("p", prune_below=0.0)
    assert exported is not None
    b.import_player("p", exported)
    b.import_population(a.export_population())
    for action, feats in stream[600:]:
        assert a.observe("p", action, feats).log_loss == pytest.approx(b.observe("p", action, feats).log_loss, abs=1e-12)


def test_pruning_drops_stale_cells_without_moving_forecasts_much() -> None:
    a = PlayerForecaster(ACTIONS)
    _train(a, _stream(1500))
    full = a.export_player("p", prune_below=0.0)
    pruned = a.export_player("p")
    assert full is not None and pruned is not None
    n_full = sum(len(m["cells"]) for m in full["memories"])
    n_pruned = sum(len(m["cells"]) for m in pruned["memories"])
    assert n_pruned < n_full
    b = PlayerForecaster(ACTIONS)
    b.import_player("p", pruned)
    b.import_population(a.export_population())
    for feats in ({"distance": "near", "ability": "ready"}, {"distance": "far", "ability": "cooldown"}):
        pa, pb = a.predict("p", feats).probabilities, b.predict("p", feats).probabilities
        assert max(abs(pa[x] - pb[x]) for x in ACTIONS) < 0.02


def test_import_refuses_foreign_state() -> None:
    a = PlayerForecaster(ACTIONS)
    a.observe("p", "attack")
    state = a.export_player("p")
    assert state is not None
    with pytest.raises(ValueError):
        PlayerForecaster(ACTIONS[:-1]).import_player("p", state)
    with pytest.raises(ValueError):
        PlayerForecaster(ACTIONS, memories=(None,)).import_player("p", state)
    with pytest.raises(ValueError):
        PlayerForecaster(ACTIONS).import_player("p", {**state, "format": "player-forecast/1"})
    assert a.export_player("nobody") is None


def test_counter_policy_round_trip() -> None:
    a = CounterPolicy(share_window=5)
    model = PlayerForecaster(ACTIONS)
    for action, feats in _stream(200):
        d = a.decide(model.predict("p", feats))
        a.feedback(d, action)
        model.observe("p", action, feats)
    b = CounterPolicy.from_dict(a.to_dict())
    assert b.to_dict() == a.to_dict()
    with pytest.raises(ValueError):
        CounterPolicy.from_dict({**a.to_dict(), "tau_counter": float("nan")})


# -- schema ---------------------------------------------------------------------------------


def test_schema_validation_and_hash() -> None:
    assert V1.features == (("ability", ("ready", "cooldown")), ("distance", ("near", "far")))
    same_body = ContextSchema.from_dict({**V1.to_dict(), "version": 7})
    assert same_body.content_hash() == V1.content_hash()
    changed = ContextSchema.from_dict({**V1.to_dict(), "version": 2, "actions": [*ACTIONS, "parry"]})
    assert changed.content_hash() != V1.content_hash()
    for bad in (
        {**V1.to_dict(), "name": "Bad Name"},
        {**V1.to_dict(), "version": 0},
        {**V1.to_dict(), "version": True},
        {**V1.to_dict(), "actions": ["only"]},
        {**V1.to_dict(), "actions": ["a", "a"]},
        {**V1.to_dict(), "actions": ["ok", "no spaces"]},
        {**V1.to_dict(), "actions": [f"a{i}" for i in range(65)]},
        {**V1.to_dict(), "features": {f"f{i}": ["x"] for i in range(9)}},
        {**V1.to_dict(), "features": {"distance": []}},
    ):
        with pytest.raises(ValueError):
            ContextSchema.from_dict(bad)


def test_observation_features_are_all_or_none() -> None:
    assert V1.validate_observation("attack", None) == {}
    assert V1.validate_observation("attack", {"distance": "near", "ability": "ready"}) == {
        "distance": "near", "ability": "ready"}
    for action, feats in (
        ("parry", {}),
        ("attack", {"distance": "near"}),
        ("attack", {"distance": "near", "ability": "ready", "mood": "x"}),
        ("attack", {"distance": "close", "ability": "ready"}),
    ):
        with pytest.raises(ValueError):
            V1.validate_observation(action, feats)


# -- migration ------------------------------------------------------------------------------


def _v2(**changes: Any) -> ContextSchema:
    return ContextSchema.from_dict({**V1.to_dict(), "version": 2, **changes})


def test_removing_a_feature_is_exact() -> None:
    """Migrated counts equal those of a model that never saw the feature."""
    stream = _stream()
    with_both = PlayerForecaster(ACTIONS)
    _train(with_both, stream)
    distance_only = PlayerForecaster(ACTIONS)
    _train(distance_only, stream, keep=("distance",))
    v2 = _v2(features={"distance": ["near", "far"]})
    state = with_both.export_player("p", prune_below=0.0)
    assert state is not None
    migrated, report = migrate_player_state(state, V1, v2)
    reference = distance_only.export_player("p", prune_below=0.0)
    assert reference is not None
    assert report.marginalized_features == ["ability"] and not report.feature_chain_reset
    for memory in range(2):
        got, want = _cells(migrated, memory), _cells(reference, memory)
        assert got.keys() == want.keys()
        for key, counts in want.items():
            for action, value in counts.items():
                # Same numbers up to float rounding of the decay products (~1e-9 relative).
                assert got[key][action] == pytest.approx(value, rel=1e-7, abs=1e-12)
    pop, _ = migrate_population_state(with_both.export_population(), V1, v2)
    want_pop = {(tuple(map(tuple, c["f"])), tuple(c["h"])): c["c"] for c in distance_only.export_population()["cells"]}
    got_pop = {(tuple(map(tuple, c["f"])), tuple(c["h"])): c["c"] for c in pop["cells"]}
    assert got_pop.keys() == want_pop.keys()


def test_adding_a_feature_keeps_the_history_chain() -> None:
    stream = _stream(1200)
    old = PlayerForecaster(ACTIONS)
    _train(old, stream[:900], keep=("distance",))
    v1 = ContextSchema.from_dict({**V1.to_dict(), "features": {"distance": ["near", "far"]}})
    v2 = _v2()
    state = old.export_player("p", prune_below=0.0)
    assert state is not None
    migrated, report = migrate_player_state(state, v1, v2)
    assert report.added_features == ["ability"] and report.feature_chain_reset
    assert all(not c["f"] for m in migrated["memories"] for c in m["cells"])  # only history cells survive
    assert migrated["history"] == state["history"]
    carried = PlayerForecaster(ACTIONS)
    carried.import_player("p", migrated)
    fresh = PlayerForecaster(ACTIONS)
    # The first decisions after the change are where relearning costs: measured gain is
    # 0.10-0.18 nats per decision over the first 50 on four seeds.
    loss_carried = [carried.observe("p", a, f).log_loss for a, f in stream[900:950]]
    loss_fresh = [fresh.observe("p", a, f).log_loss for a, f in stream[900:950]]
    assert sum(loss_carried) / 50 < sum(loss_fresh) / 50 - 0.08


def test_adding_and_renaming_actions() -> None:
    model = PlayerForecaster(ACTIONS)
    _train(model, _stream())
    renamed = ["strike" if a == "attack" else a for a in ACTIONS]
    v2 = _v2(actions=[*renamed, "parry"])
    state = model.export_player("p", prune_below=0.0)
    assert state is not None
    migrated, report = migrate_player_state(state, V1, v2, action_renames={"attack": "strike"})
    assert report.renamed_actions == {"attack": "strike"} and report.added_actions == ["parry"]
    assert report.cells_after == report.cells_before
    before = _cells(state)
    after = _cells(migrated)
    key_old = next(k for k in before if k[1] == ("attack",) and not k[0])
    key_new = ((), ("strike",))
    assert after[key_new].get("strike", 0.0) == pytest.approx(before[key_old].get("attack", 0.0))
    target = PlayerForecaster([*renamed, "parry"])
    target.import_player("p", migrated)
    assert target.predict("p", {"distance": "near", "ability": "ready"}).probabilities["parry"] < 0.05


def test_removing_an_action_drops_its_contexts_and_history() -> None:
    model = PlayerForecaster(ACTIONS)
    _train(model, _stream(300))
    v2 = _v2(actions=[a for a in ACTIONS if a != "dodge"])
    state = model.export_player("p", prune_below=0.0)
    assert state is not None
    migrated, report = migrate_player_state(state, V1, v2)
    assert report.removed_actions == ["dodge"]
    for m in migrated["memories"]:
        for c in m["cells"]:
            assert "dodge" not in c["h"] and "dodge" not in c["c"]
    target = PlayerForecaster([a for a in ACTIONS if a != "dodge"])
    target.import_player("p", migrated)
    target.observe("p", "attack", {"distance": "near", "ability": "ready"})


def test_merging_values_sums_cells() -> None:
    v1 = ContextSchema.from_dict({**V1.to_dict(), "features": {"distance": ["near", "mid", "far"], "ability": ["ready", "cooldown"]}})
    model = PlayerForecaster(ACTIONS, memories=(None,))
    for action, dist in (("attack", "near"), ("attack", "mid"), ("block", "mid"), ("heal", "far")):
        model.observe("p", action, {"distance": dist, "ability": "ready"})
    v2 = _v2(features={"distance": ["near", "far"], "ability": ["ready", "cooldown"]})
    state = model.export_player("p", prune_below=0.0)
    assert state is not None
    migrated, _ = migrate_player_state(state, v1, v2, value_renames={"distance": {"mid": "near"}})
    cells = _cells(migrated)
    general = cells[((("ability", "ready"), ("distance", "near")), ())]
    assert general == {"attack": pytest.approx(2.0), "block": pytest.approx(1.0)}


def test_migration_rejects_bad_requests() -> None:
    model = PlayerForecaster(ACTIONS)
    model.observe("p", "attack")
    state = model.export_player("p")
    assert state is not None
    with pytest.raises(ValueError):
        migrate_player_state(state, V1, V1)  # version must grow
    with pytest.raises(ValueError):
        migrate_player_state(state, V1, ContextSchema.from_dict({**V1.to_dict(), "name": "other", "version": 2}))
    with pytest.raises(ValueError):
        migrate_player_state(state, V1, _v2(), action_renames={"nope": "attack"})
    with pytest.raises(ValueError):
        migrate_player_state(state, V1, _v2(), value_renames={"distance": {"near": "close"}})
    with pytest.raises(ValueError):
        migrate_player_state({**state, "actions": ["x", "y"]}, V1, _v2())
