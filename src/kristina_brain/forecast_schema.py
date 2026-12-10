"""Context schemas for the player forecast and safe migration between their versions.

ADR-0007 (brainengine-internal): a studio registers a named schema with an explicit,
immutable version number: the decisions a player can make (actions) and the game
context it sends (features and their allowed values). Stored forecast state is tagged
with (schema, version). When the studio publishes a new version, state is migrated
lazily, and only by transformations that are exact for additive counts:

=============================  ===============================================
Change                         What happens to the learned counts
=============================  ===============================================
add an action                  nothing to do: it starts at zero
remove an action               its counts go; contexts with it in history go
rename an action or a value    exact, through an explicit map
remove a feature               exact: cells are summed over its values
merge values of a feature      exact: cells are summed (many-to-one value map)
add a feature, split a value   not possible: counts cannot be split, so the
                               feature chain starts over; the history chain stays
=============================  ===============================================

Everything here works on the JSON-safe dicts of :meth:`PlayerForecaster.export_player`
and :meth:`PlayerForecaster.export_population`, so the cloud can migrate stored rows
without instantiating a model.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .forecast import STATE_FORMAT, decay_factor
from .jcs import jcs_sha256

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,39}$")
MAX_ACTIONS = 64
MAX_FEATURES = 8
MAX_VALUES = 32


def _token(value: str, what: str) -> str:
    if not isinstance(value, str) or not _TOKEN_RE.match(value):
        raise ValueError(f"invalid {what} {value!r}: 1-40 characters of [A-Za-z0-9_.:-]")
    return value


@dataclass(frozen=True)
class ContextSchema:
    """What a forecast domain observes: actions and categorical features."""

    name: str
    version: int
    actions: tuple[str, ...]
    features: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise ValueError("schema name must be 1-40 characters of [a-z0-9_-], starting with a letter or digit")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("schema version must be an integer >= 1")
        if not 2 <= len(self.actions) <= MAX_ACTIONS or len(set(self.actions)) != len(self.actions):
            raise ValueError(f"a schema needs 2-{MAX_ACTIONS} distinct actions")
        for action in self.actions:
            _token(action, "action")
        if len(self.features) > MAX_FEATURES:
            raise ValueError(f"at most {MAX_FEATURES} features")
        names = [n for n, _ in self.features]
        if len(set(names)) != len(names) or names != sorted(names):
            raise ValueError("features must be unique and sorted by name")
        for fname, values in self.features:
            _token(fname, "feature name")
            if not 1 <= len(values) <= MAX_VALUES or len(set(values)) != len(values):
                raise ValueError(f"feature {fname!r} needs 1-{MAX_VALUES} distinct values")
            for value in values:
                _token(value, f"value of {fname!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContextSchema:
        feats = data.get("features") or {}
        if not isinstance(feats, Mapping):
            raise ValueError("features must be an object {name: [values]}")
        actions = data.get("actions")
        if not isinstance(actions, Sequence) or isinstance(actions, str):
            raise ValueError("actions must be a list")
        return cls(
            name=data.get("name"),  # type: ignore[arg-type]  # validated in __post_init__
            version=data.get("version"),  # type: ignore[arg-type]
            actions=tuple(actions),
            features=tuple(sorted((str(k), tuple(v)) for k, v in feats.items())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "actions": list(self.actions),
            "features": {k: list(v) for k, v in self.features},
        }

    @property
    def feature_values(self) -> dict[str, tuple[str, ...]]:
        return dict(self.features)

    def content_hash(self) -> str:
        """Hash of what the schema means (not its name or number): a changed body under
        an old version number is refused by the cloud with 409."""
        return jcs_sha256({"actions": list(self.actions), "features": {k: list(v) for k, v in self.features}})

    def validate_observation(self, action: str, features: Mapping[str, Any] | None) -> dict[str, str]:
        """Check one decision against the schema; returns the normalised features.

        Features are all-or-nothing: either every schema feature with an allowed value, or
        none (then only the history chain learns from this decision).
        """
        if action not in self.actions:
            raise ValueError(f"unknown action {action!r} for schema {self.name} v{self.version}")
        return self.validate_features(features)

    def validate_features(self, features: Mapping[str, Any] | None) -> dict[str, str]:
        """Normalise a feature set for a forecast request (same all-or-none rule)."""
        if not features:
            return {}
        if not isinstance(features, Mapping):
            raise ValueError("features must be an object")
        allowed = self.feature_values
        given = {str(k): str(v).lower() if isinstance(v, bool) else str(v) for k, v in features.items()}
        if set(given) != set(allowed):
            missing, extra = sorted(set(allowed) - set(given)), sorted(set(given) - set(allowed))
            raise ValueError(f"features must be all or none of the schema; missing={missing} unknown={extra}")
        for fname, value in given.items():
            if value not in allowed[fname]:
                raise ValueError(f"value {value!r} is not allowed for feature {fname!r}")
        return given


@dataclass
class MigrationReport:
    """What a migration kept, merged and reset (returned to the studio by the API)."""

    from_version: int
    to_version: int
    added_actions: list[str] = field(default_factory=list)
    removed_actions: list[str] = field(default_factory=list)
    renamed_actions: dict[str, str] = field(default_factory=dict)
    marginalized_features: list[str] = field(default_factory=list)
    added_features: list[str] = field(default_factory=list)
    removed_values: dict[str, list[str]] = field(default_factory=dict)
    feature_chain_reset: bool = False
    cells_before: int = 0
    cells_after: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class _Plan:
    action_map: dict[str, str | None]
    value_map: dict[str, dict[str, str | None]]
    dropped_features: frozenset[str]
    added_features: frozenset[str]
    report: MigrationReport


def plan_migration(
    old: ContextSchema,
    new: ContextSchema,
    *,
    action_renames: Mapping[str, str] | None = None,
    value_renames: Mapping[str, Mapping[str, str]] | None = None,
) -> _Plan:
    """Validate the maps and work out what each old name becomes (``None`` = dropped)."""
    if old.name != new.name:
        raise ValueError("can only migrate between versions of the same schema")
    if new.version <= old.version:
        raise ValueError("the new version must be greater than the old one")
    renames = dict(action_renames or {})
    for src, dst in renames.items():
        if src not in old.actions:
            raise ValueError(f"action_renames: {src!r} is not an action of v{old.version}")
        if dst not in new.actions:
            raise ValueError(f"action_renames: {dst!r} is not an action of v{new.version}")
    action_map: dict[str, str | None] = {}
    for a in old.actions:
        target = renames.get(a, a)
        action_map[a] = target if target in new.actions else None
    old_vals, new_vals = old.feature_values, new.feature_values
    vrenames = {k: dict(v) for k, v in (value_renames or {}).items()}
    value_map: dict[str, dict[str, str | None]] = {}
    removed_values: dict[str, list[str]] = {}
    for fname, values in old_vals.items():
        if fname not in new_vals:
            continue
        mapping = vrenames.get(fname, {})
        for src, dst in mapping.items():
            if src not in values:
                raise ValueError(f"value_renames[{fname!r}]: {src!r} is not a value of v{old.version}")
            if dst not in new_vals[fname]:
                raise ValueError(f"value_renames[{fname!r}]: {dst!r} is not a value of v{new.version}")
        value_map[fname] = {}
        for v in values:
            target = mapping.get(v, v)
            value_map[fname][v] = target if target in new_vals[fname] else None
            if value_map[fname][v] is None:
                removed_values.setdefault(fname, []).append(v)
    unknown = set(vrenames) - set(value_map)
    if unknown:
        raise ValueError(f"value_renames for features that are not in both versions: {sorted(unknown)}")
    dropped = frozenset(set(old_vals) - set(new_vals))
    added = frozenset(set(new_vals) - set(old_vals))
    report = MigrationReport(
        from_version=old.version,
        to_version=new.version,
        added_actions=sorted(set(new.actions) - {t for t in action_map.values() if t}),
        removed_actions=sorted(a for a, t in action_map.items() if t is None),
        renamed_actions={a: t for a, t in action_map.items() if t is not None and t != a},
        marginalized_features=sorted(dropped),
        added_features=sorted(added),
        removed_values={k: sorted(v) for k, v in removed_values.items()},
        feature_chain_reset=bool(added),
    )
    return _Plan(action_map, value_map, dropped, added, report)


def _migrate_features(feats: list[tuple[str, str]], plan: _Plan) -> list[tuple[str, str]] | None:
    """New feature part of a context key, or ``None`` if the cell cannot be carried over."""
    if not feats:
        return []  # history-chain cell: features never applied to it
    if plan.added_features:
        return None  # cannot place an old cell under a feature it never had
    out: list[tuple[str, str]] = []
    for k, v in feats:
        if k in plan.dropped_features:
            continue  # marginalised: summed with the cells of its other values
        target = plan.value_map.get(k, {}).get(v)
        if target is None:
            return None
        out.append((k, target))
    # Every feature removed: the history chain already holds exactly these counts.
    return out or None


def _migrate_cells(cells: Sequence[Mapping[str, Any]], gamma: float, plan: _Plan) -> list[dict[str, Any]]:
    merged: dict[tuple[tuple[tuple[str, str], ...], tuple[str, ...]], dict[str, Any]] = {}
    for cell in cells:
        mapped_hist = [plan.action_map.get(str(name)) for name in cell["h"]]
        if any(a is None for a in mapped_hist):
            continue  # history referenced a removed action: the context no longer exists
        hist = [a for a in mapped_hist if a is not None]
        feats_out = _migrate_features([(str(k), str(v)) for k, v in cell["f"]], plan)
        if feats_out is None:
            continue
        counts: dict[str, float] = {}
        for name, value in dict(cell["c"]).items():
            target = plan.action_map.get(str(name))
            if target is not None:
                counts[target] = counts.get(target, 0.0) + float(value)
        if not counts:
            continue
        key = (tuple(sorted(feats_out)), tuple(hist))
        step = int(cell["s"])
        existing = merged.get(key)
        if existing is None:
            merged[key] = {"c": counts, "s": step}
            continue
        # Align both cells to the later step before summing decayed counts.
        target_step = max(step, existing["s"])
        a = gamma ** (target_step - existing["s"])
        b = gamma ** (target_step - step)
        total = {n: c * a for n, c in existing["c"].items()}
        for n, c in counts.items():
            total[n] = total.get(n, 0.0) + c * b
        merged[key] = {"c": total, "s": target_step}
    return [{"f": [list(kv) for kv in f], "h": list(h), "c": v["c"], "s": v["s"]} for (f, h), v in merged.items()]


def _check_state(state: Mapping[str, Any], old: ContextSchema) -> None:
    if state.get("format") != STATE_FORMAT:
        raise ValueError(f"unsupported state format {state.get('format')!r}")
    if tuple(state.get("actions") or ()) != old.actions:
        raise ValueError("state does not belong to the old schema version")


def migrate_player_state(
    state: Mapping[str, Any],
    old: ContextSchema,
    new: ContextSchema,
    *,
    action_renames: Mapping[str, str] | None = None,
    value_renames: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[dict[str, Any], MigrationReport]:
    """Move one player's exported state from ``old`` to ``new`` (see the module table)."""
    _check_state(state, old)
    plan = plan_migration(old, new, action_renames=action_renames, value_renames=value_renames)
    report = plan.report
    memories = []
    for half_life, memory in zip(state["memory_half_lives"], state["memories"], strict=True):
        cells = list(memory["cells"])
        report.cells_before += len(cells)
        migrated = _migrate_cells(cells, decay_factor(None if half_life is None else float(half_life)), plan)
        report.cells_after += len(migrated)
        memories.append({"cells": migrated})
    history = [plan.action_map.get(str(a)) for a in state.get("history") or ()]
    weights = [float(w) for w in state["log_weights"]]
    if report.feature_chain_reset or report.removed_actions or report.removed_values:
        weights = [-math.log(len(weights))] * len(weights)  # let the experts re-earn their weight
    out = {
        **dict(state),
        "actions": list(new.actions),
        "history": [] if any(a is None for a in history) else history,
        "log_weights": weights,
        "memories": memories,
    }
    return out, report


def migrate_population_state(
    state: Mapping[str, Any],
    old: ContextSchema,
    new: ContextSchema,
    *,
    action_renames: Mapping[str, str] | None = None,
    value_renames: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[dict[str, Any], MigrationReport]:
    """Move the tenant's population prior from ``old`` to ``new``."""
    _check_state(state, old)
    plan = plan_migration(old, new, action_renames=action_renames, value_renames=value_renames)
    report = plan.report
    half_life = (state.get("memory_half_lives") or [None])[0]
    cells = list(state["cells"])
    report.cells_before = len(cells)
    migrated = _migrate_cells(cells, decay_factor(None if half_life is None else float(half_life)), plan)
    report.cells_after = len(migrated)
    return {**dict(state), "actions": list(new.actions), "cells": migrated}, report
