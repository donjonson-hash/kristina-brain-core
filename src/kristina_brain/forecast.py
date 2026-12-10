"""Player action forecast: variable-order Markov model with decaying counts.

First domain of the event forecast layer (spec: brainengine-internal
``docs/specs/player-forecast.md``, storage and schemas: ADR-0007). A bot predicts a
player's next *decision* (not frame) from the player's recent decisions and a small
discrete game context, then decides whether to commit to a counter-tactic. Pure
Python, deterministic, no I/O; the cloud persists state through
:meth:`PlayerForecaster.export_player` and friends.

Model
-----
* **Two context chains, variable order.** The *history* chain H reads only the
  player's recent decisions: ``() -> (last decision) -> (last 2 decisions)``. The
  *feature* chain F adds the game context the studio sends: ``(features) ->
  (features, last decision) -> (features, last 2 decisions)``. Each level is a
  Dirichlet estimate whose prior is the previous level, with a Witten-Bell escape:
  ``p = (counts + beta * p_parent) / (n + beta)``, ``beta = concentration * distinct``.
  H starts from the population's overall distribution, F from the population's
  distribution in these features; both back off to uniform. Keeping H free of features
  means a schema change that touches features resets only F: the player's sequence
  habits survive (ADR-0007).
* **Decaying counts, two timescales.** Every player keeps a *fast* and a *slow*
  memory. Decay is a half-life in decisions (``gamma = 0.5 ** (1 / half_life)``) and
  runs on the player's global decision counter, applied lazily, so contexts the player
  has not visited for a while age too. Discounted counts are an adaptive estimator, not
  exact Bayesian inference for a fixed action distribution; the effective sample size
  of a memory is capped at ``1 / (1 - gamma)``.
* **Online mixing over memories and depths.** Every (memory, chain level) pair is an
  expert; predictions are mixed with weights updated by each expert's predictive
  likelihood (Bayesian model averaging, a light form of context-tree weighting) plus a
  small fixed share, so the mixture can switch back after the player changes tactics.
  On a player who acts at random the short contexts win and the forecast stays
  calibrated; on a sharp combo the long context wins.

Decision
--------
:class:`CounterPolicy` maps a forecast to three zones: ``counter`` (commit to the
studio-defined counter of the predicted action), ``mixed`` (hedge) or ``default``.
Thresholds are adapted online (adaptive conformal inference, Gibbs & Candes 2021)
because a player who adapts to the bot breaks the exchangeability that offline
conformal risk control needs. Guarantee, for any sequence of play: the long-run rate
of *wrong counters per decision* is at most ``alpha_counter + (1 + lr - tau_0) /
(lr * T)``. A cap on the share of counters keeps the bot beatable.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

IDLE = "idle"
STATE_FORMAT = "player-forecast/2"
# A decayed count above this still counts as "seen" for the Witten-Bell escape.
_SEEN = 0.05
Features = Mapping[str, str | int | bool] | None
_FeatureKey = tuple[tuple[str, str], ...]
_ContextKey = tuple[_FeatureKey, tuple[int, ...]]


def decay_factor(half_life: float | None) -> float:
    """Per-decision multiplier for a half-life in decisions (``None`` = no decay)."""
    if half_life is None:
        return 1.0
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise ValueError(f"half_life must be a positive number of decisions, got {half_life!r}")
    return float(0.5 ** (1.0 / half_life))


def _feature_key(features: Features, use_features: bool) -> _FeatureKey:
    if not use_features or not features:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in features.items()))


@dataclass
class _Cell:
    counts: list[float]
    step: int


class _Memory:
    """Decayed action counts per context for one timescale."""

    def __init__(self, n_actions: int, half_life: float | None) -> None:
        self.n_actions = n_actions
        self.half_life = half_life
        self.gamma = decay_factor(half_life)
        self.cells: dict[_ContextKey, _Cell] = {}

    def counts(self, key: _ContextKey, now: int) -> list[float] | None:
        cell = self.cells.get(key)
        if cell is None:
            return None
        factor = self.gamma ** (now - cell.step)
        return [c * factor for c in cell.counts]

    def add(self, key: _ContextKey, action: int, now: int) -> None:
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = _Cell([0.0] * self.n_actions, now)
        factor = self.gamma ** (now - cell.step)
        cell.counts = [c * factor for c in cell.counts]
        cell.counts[action] += 1.0
        cell.step = now


@dataclass
class _PlayerState:
    history: deque[int]
    step: int
    memories: list[_Memory]
    log_weights: list[float]


@dataclass(frozen=True)
class Forecast:
    """Predictive distribution over the player's next decision."""

    probabilities: dict[str, float]
    top_action: str
    top_probability: float
    memory_weights: tuple[float, ...]
    depth_weights: tuple[float, ...]


@dataclass(frozen=True)
class Observation:
    """The forecast that preceded an observed decision, and how good it was."""

    forecast: Forecast
    action: str
    log_loss: float
    hit: bool


class PlayerForecaster:
    """Online forecaster of player decisions for one tenant (one action vocabulary).

    ``memories`` lists the half-lives (in decisions) of the per-player memories; ``None``
    means no decay. The defaults are the fast + slow pair from the spec: a fast memory with
    a 20-decision half-life and a slow one without decay (a decaying slow memory only
    lost data on the simulator). Defaults were chosen on the stage-1 simulator, see
    :mod:`kristina_brain.forecast_eval`. Baselines for evaluation are the same class:
    ``order=0, use_features=False, memories=(None,)`` is "frequency of actions",
    ``memories=(None,)`` is "Markov with smoothing".
    """

    def __init__(
        self,
        actions: Sequence[str],
        *,
        order: int = 2,
        use_features: bool = True,
        memories: Sequence[float | None] = (20.0, None),
        concentration: float = 1.0,
        population_half_life: float | None = 2000.0,
        fixed_share: float = 0.01,
    ) -> None:
        acts = tuple(str(a) for a in actions)
        if len(acts) < 2 or len(set(acts)) != len(acts):
            raise ValueError("actions must be at least two distinct names")
        if order < 0 or order > 4:
            raise ValueError("order must be between 0 and 4")
        if not memories:
            raise ValueError("at least one memory is required")
        if not math.isfinite(concentration) or concentration <= 0.0:
            raise ValueError("concentration must be a positive number")
        if not 0.0 <= fixed_share < 1.0:
            raise ValueError("fixed_share must be in [0, 1)")
        for half_life in memories:
            decay_factor(half_life)
        self.actions = acts
        self._index = {a: i for i, a in enumerate(acts)}
        self.order = order
        self.use_features = use_features
        self.memory_half_lives = tuple(memories)
        self.concentration = concentration
        self.population_half_life = population_half_life
        self.fixed_share = fixed_share
        self._population = _Memory(len(acts), population_half_life)
        self._population_step = 0
        self._players: dict[str, _PlayerState] = {}

    # -- internals ----------------------------------------------------------------------

    @property
    def _chain_length(self) -> int:
        return 1 + self.order

    @property
    def _depths(self) -> int:
        """Expert slots per memory: chain H, then chain F when features are used."""
        return self._chain_length * (2 if self.use_features else 1)

    def _new_player(self) -> _PlayerState:
        k = len(self.memory_half_lives) * self._depths
        return _PlayerState(
            history=deque(maxlen=max(1, self.order)),
            step=0,
            memories=[_Memory(len(self.actions), h) for h in self.memory_half_lives],
            log_weights=[-math.log(k)] * k,
        )

    def _chain(self, feats: _FeatureKey, history: Sequence[int]) -> list[_ContextKey]:
        """Keys of one chain (``feats=()`` for H), general to specific, fixed length.

        A level that is not available yet (history shorter than the order) repeats the
        previous key; :meth:`_smooth_chain` skips repeated keys.
        """
        hist = tuple(history)
        levels: list[_ContextKey] = [(feats, ())]
        for k in range(1, self.order + 1):
            levels.append((feats, hist[-k:]) if k <= len(hist) else levels[-1])
        return levels

    def _chains(self, feats: _FeatureKey, history: Sequence[int]) -> list[list[_ContextKey]]:
        chains = [self._chain((), history)]
        if self.use_features:
            # Without features the F chain coincides with H: same keys, so the update
            # stores them once and both chains read the same counts.
            chains.append(self._chain(feats, history))
        return chains

    def _smooth(self, memory: _Memory, key: _ContextKey, now: int, base: list[float]) -> list[float]:
        counts = memory.counts(key, now)
        if counts is None:
            return base
        n = sum(counts)
        # Witten-Bell escape (as in PPM): the more distinct decisions a context has
        # produced, the more it leans on the previous level. A sharp combo keeps its
        # edge, a context where the player does anything backs off.
        distinct = sum(1 for c in counts if c > _SEEN)
        beta = self.concentration * max(1, distinct)
        return [(c + beta * q) / (n + beta) for c, q in zip(counts, base, strict=True)]

    def _smooth_chain(self, memory: _Memory, levels: list[_ContextKey], now: int, base: list[float]) -> list[list[float]]:
        """Interpolated estimate after each level of a chain (each one is an expert)."""
        out: list[list[float]] = []
        p = base
        previous: _ContextKey | None = None
        for key in levels:
            if key != previous:
                p = self._smooth(memory, key, now, p)
            previous = key
            out.append(p)
        return out

    def _population_priors(self, feats: _FeatureKey) -> tuple[list[float], list[float]]:
        """Population prior for chain H (overall) and chain F (in these features)."""
        uniform = [1.0 / len(self.actions)] * len(self.actions)
        overall = self._smooth(self._population, ((), ()), self._population_step, uniform)
        in_features = self._smooth(self._population, (feats, ()), self._population_step, overall) if feats else overall
        return overall, in_features

    def _expert_probs(self, state: _PlayerState, feats: _FeatureKey) -> list[list[float]]:
        """Experts = memories x chain levels (a light form of context-tree weighting)."""
        bases = self._population_priors(feats)
        chains = self._chains(feats, state.history)
        experts: list[list[float]] = []
        for memory in state.memories:
            for chain, base in zip(chains, bases, strict=False):
                experts.extend(self._smooth_chain(memory, chain, state.step, base))
        return experts

    @staticmethod
    def _weights(log_weights: Sequence[float]) -> list[float]:
        top = max(log_weights)
        raw = [math.exp(w - top) for w in log_weights]
        total = sum(raw)
        return [r / total for r in raw]

    def _forecast(self, state: _PlayerState, feats: _FeatureKey) -> tuple[Forecast, list[list[float]]]:
        experts = self._expert_probs(state, feats)
        weights = self._weights(state.log_weights)
        mixed = [sum(w * e[i] for w, e in zip(weights, experts, strict=True)) for i in range(len(self.actions))]
        total = sum(mixed)
        mixed = [p / total for p in mixed]
        best = max(range(len(mixed)), key=lambda i: (mixed[i], -i))
        d = self._depths
        forecast = Forecast(
            probabilities={a: mixed[i] for i, a in enumerate(self.actions)},
            top_action=self.actions[best],
            top_probability=mixed[best],
            memory_weights=tuple(sum(weights[m * d:(m + 1) * d]) for m in range(len(state.memories))),
            depth_weights=tuple(sum(weights[m * d + j] for m in range(len(state.memories))) for j in range(d)),
        )
        return forecast, experts

    # -- public API -----------------------------------------------------------------------

    def predict(self, player_id: str, features: Features = None) -> Forecast:
        """Distribution over the player's next decision. Does not change any state."""
        state = self._players.get(player_id) or self._new_player()
        forecast, _ = self._forecast(state, _feature_key(features, self.use_features))
        return forecast

    def observe(self, player_id: str, action: str, features: Features = None) -> Observation:
        """Score the forecast for this decision, then learn from it (prequential order)."""
        idx = self._index.get(action)
        if idx is None:
            raise ValueError(f"unknown action {action!r}; known: {self.actions}")
        state = self._players.get(player_id)
        if state is None:
            state = self._players[player_id] = self._new_player()
        feats = _feature_key(features, self.use_features)
        forecast, experts = self._forecast(state, feats)
        p_actual = max(forecast.probabilities[action], 1e-12)

        # Mixture weights: Bayesian update by each expert's likelihood, then fixed share.
        logs = [lw + math.log(max(e[idx], 1e-12)) for lw, e in zip(state.log_weights, experts, strict=True)]
        weights = self._weights(logs)
        k = len(weights)
        weights = [(1.0 - self.fixed_share) * w + self.fixed_share / k for w in weights]
        state.log_weights = [math.log(w) for w in weights]

        state.step += 1
        keys = dict.fromkeys(key for chain in self._chains(feats, state.history) for key in chain)
        for key in keys:
            for memory in state.memories:
                memory.add(key, idx, state.step)
        self._population_step += 1
        for key in dict.fromkeys([((), ()), (feats, ())]):
            self._population.add(key, idx, self._population_step)
        state.history.append(idx)

        return Observation(
            forecast=forecast,
            action=action,
            log_loss=-math.log(p_actual),
            hit=forecast.top_action == action,
        )

    def forget_player(self, player_id: str) -> bool:
        """Drop everything stored for a player (deletion on request). Population stays."""
        return self._players.pop(player_id, None) is not None

    @property
    def player_count(self) -> int:
        return len(self._players)

    @property
    def player_ids(self) -> tuple[str, ...]:
        return tuple(self._players)

    # -- persistence ----------------------------------------------------------------------
    #
    # JSON-safe dicts. Contexts and counts are stored by action NAME, not index, so that
    # a schema migration (kristina_brain.forecast_schema) can rename, add and remove
    # actions without touching unrelated cells.

    def _export_cells(self, memory: _Memory, now: int, prune_below: float) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        for (feats, hist), cell in memory.cells.items():
            factor = memory.gamma ** (now - cell.step)
            if memory.gamma < 1.0 and sum(cell.counts) * factor < prune_below:
                continue
            counts = {self.actions[i]: c for i, c in enumerate(cell.counts) if c > 1e-9}
            cells.append({"f": [list(kv) for kv in feats], "h": [self.actions[i] for i in hist],
                          "c": counts, "s": cell.step})
        return cells

    def _import_cells(self, memory: _Memory, cells: Sequence[Mapping[str, Any]]) -> None:
        memory.cells = {}
        for item in cells:
            feats: _FeatureKey = tuple(sorted((str(k), str(v)) for k, v in item["f"]))
            hist = tuple(self._index[str(a)] for a in item["h"])
            counts = [0.0] * len(self.actions)
            for name, value in dict(item["c"]).items():
                counts[self._index[str(name)]] = float(value)
            if any(not math.isfinite(c) or c < 0.0 for c in counts):
                raise ValueError("counts must be finite and non-negative")
            memory.cells[(feats, hist)] = _Cell(counts, int(item["s"]))

    def _check_header(self, data: Mapping[str, Any], half_lives: Sequence[float | None]) -> None:
        if data.get("format") != STATE_FORMAT:
            raise ValueError(f"unsupported state format {data.get('format')!r}, expected {STATE_FORMAT!r}")
        if tuple(data.get("actions") or ()) != self.actions:
            raise ValueError("state was saved for a different action vocabulary; migrate it first")
        saved = tuple(None if h is None else float(h) for h in data.get("memory_half_lives") or ())
        if saved != tuple(None if h is None else float(h) for h in half_lives):
            raise ValueError("state was saved with different memory half-lives")

    def export_player(self, player_id: str, *, prune_below: float = 0.01) -> dict[str, Any] | None:
        """Player state as a JSON-safe dict, or ``None`` for an unknown player.

        Cells of decaying memories whose total decayed weight fell below ``prune_below``
        are dropped: they no longer move any forecast noticeably and would only grow the
        stored state.
        """
        state = self._players.get(player_id)
        if state is None:
            return None
        return {
            "format": STATE_FORMAT,
            "actions": list(self.actions),
            "memory_half_lives": list(self.memory_half_lives),
            "step": state.step,
            "history": [self.actions[i] for i in state.history],
            "log_weights": list(state.log_weights),
            "memories": [{"cells": self._export_cells(m, state.step, prune_below)} for m in state.memories],
        }

    def import_player(self, player_id: str, data: Mapping[str, Any]) -> None:
        """Restore a player saved by :meth:`export_player` (same actions and memories)."""
        self._check_header(data, self.memory_half_lives)
        state = self._new_player()
        state.step = int(data["step"])
        for name in data.get("history") or ():
            state.history.append(self._index[str(name)])
        weights = [float(w) for w in data["log_weights"]]
        if len(weights) != len(state.log_weights) or not all(math.isfinite(w) for w in weights):
            raise ValueError("log_weights do not match this model's experts")
        state.log_weights = weights
        mems = list(data["memories"])
        if len(mems) != len(state.memories):
            raise ValueError("memory count mismatch")
        for memory, saved in zip(state.memories, mems, strict=True):
            self._import_cells(memory, saved["cells"])
        self._players[player_id] = state

    def export_population(self) -> dict[str, Any]:
        return {
            "format": STATE_FORMAT,
            "actions": list(self.actions),
            "memory_half_lives": [self.population_half_life],
            "step": self._population_step,
            "cells": self._export_cells(self._population, self._population_step, prune_below=0.0),
        }

    def import_population(self, data: Mapping[str, Any]) -> None:
        self._check_header(data, (self.population_half_life,))
        self._population_step = int(data["step"])
        self._import_cells(self._population, data["cells"])


# -- decision: three zones with adaptive conformal thresholds ---------------------------

ZONE_COUNTER = "counter"
ZONE_MIXED = "mixed"
ZONE_DEFAULT = "default"


@dataclass(frozen=True)
class Decision:
    zone: str
    predicted_action: str
    top_probability: float
    capped: bool = False


@dataclass
class CounterPolicy:
    """Decide when to commit to a counter, with online-calibrated thresholds.

    ``alpha_counter`` bounds the long-run share of decisions on which the bot commits
    to a counter of the wrong action; ``alpha_mixed`` does the same for counter or
    hedge. ``max_counter_share`` caps how often the bot may counter within the last
    ``share_window`` decisions, so a predictable player can still bait it.
    """

    alpha_counter: float = 0.05
    alpha_mixed: float = 0.15
    learning_rate: float = 0.02
    initial_counter_threshold: float = 0.7
    initial_mixed_threshold: float = 0.45
    max_counter_share: float = 0.6
    share_window: int = 50
    tau_counter: float = field(init=False)
    tau_mixed: float = field(init=False)
    decisions: int = field(init=False, default=0)
    wrong_counters: int = field(init=False, default=0)
    _recent_counters: deque[bool] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("alpha_counter", "alpha_mixed"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.max_counter_share <= 1.0:
            raise ValueError("max_counter_share must be in [0, 1]")
        if self.share_window < 1:
            raise ValueError("share_window must be >= 1")
        for name in ("initial_counter_threshold", "initial_mixed_threshold"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.tau_counter = self.initial_counter_threshold
        self.tau_mixed = self.initial_mixed_threshold
        self._recent_counters = deque(maxlen=self.share_window)

    def decide(self, forecast: Forecast) -> Decision:
        p = forecast.top_probability
        if p >= self.tau_counter:
            share = sum(self._recent_counters) / self.share_window
            if share < self.max_counter_share:
                return Decision(ZONE_COUNTER, forecast.top_action, p)
            return Decision(ZONE_MIXED, forecast.top_action, p, capped=True)
        if p >= self.tau_mixed:
            return Decision(ZONE_MIXED, forecast.top_action, p)
        return Decision(ZONE_DEFAULT, forecast.top_action, p)

    def feedback(self, decision: Decision, actual_action: str) -> None:
        """Update thresholds after the decision's outcome is known (ACI step)."""
        wrong = decision.predicted_action != actual_action
        countered = decision.zone == ZONE_COUNTER
        err_counter = 1.0 if countered and wrong else 0.0
        err_mixed = 1.0 if decision.zone != ZONE_DEFAULT and wrong else 0.0
        # Clipping at 0 from below keeps the upper bound on the error rate intact.
        self.tau_counter = max(0.0, self.tau_counter + self.learning_rate * (err_counter - self.alpha_counter))
        self.tau_mixed = max(0.0, self.tau_mixed + self.learning_rate * (err_mixed - self.alpha_mixed))
        self._recent_counters.append(countered)
        self.decisions += 1
        self.wrong_counters += int(err_counter)

    def wrong_counter_bound(self) -> float:
        """Guaranteed upper bound on the wrong-counter rate after ``decisions`` steps."""
        if self.decisions == 0:
            return 1.0
        slack = (1.0 + self.learning_rate - self.initial_counter_threshold) / (self.learning_rate * self.decisions)
        return self.alpha_counter + max(0.0, slack)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_counter": self.alpha_counter,
            "alpha_mixed": self.alpha_mixed,
            "learning_rate": self.learning_rate,
            "initial_counter_threshold": self.initial_counter_threshold,
            "initial_mixed_threshold": self.initial_mixed_threshold,
            "max_counter_share": self.max_counter_share,
            "share_window": self.share_window,
            "tau_counter": self.tau_counter,
            "tau_mixed": self.tau_mixed,
            "decisions": self.decisions,
            "wrong_counters": self.wrong_counters,
            "recent_counters": [bool(x) for x in self._recent_counters],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CounterPolicy:
        policy = cls(
            alpha_counter=float(data["alpha_counter"]),
            alpha_mixed=float(data["alpha_mixed"]),
            learning_rate=float(data["learning_rate"]),
            initial_counter_threshold=float(data["initial_counter_threshold"]),
            initial_mixed_threshold=float(data["initial_mixed_threshold"]),
            max_counter_share=float(data["max_counter_share"]),
            share_window=int(data["share_window"]),
        )
        tau_c, tau_m = float(data["tau_counter"]), float(data["tau_mixed"])
        if not (math.isfinite(tau_c) and math.isfinite(tau_m)) or tau_c < 0.0 or tau_m < 0.0:
            raise ValueError("thresholds must be finite and non-negative")
        policy.tau_counter, policy.tau_mixed = tau_c, tau_m
        policy.decisions = int(data["decisions"])
        policy.wrong_counters = int(data["wrong_counters"])
        policy._recent_counters.extend(bool(x) for x in data.get("recent_counters") or ())
        return policy
