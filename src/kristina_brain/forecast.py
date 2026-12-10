"""Player action forecast: variable-order Markov model with decaying counts (stage 1).

First domain of the event forecast layer (spec: brainengine-internal
``docs/specs/player-forecast.md``). A bot predicts a player's next *decision* (not
frame) from the player's recent decisions and a small discrete game context, then
decides whether to commit to a counter-tactic. Pure Python, deterministic, no I/O.

Model
-----
* **Variable-order Markov with backoff.** Context levels, from specific to general:
  ``(features, last 2 decisions) -> (features, last decision) -> (features) -> ()``.
  Each level is a Dirichlet estimate whose prior is the next shorter level:
  ``p = (counts + beta * p_parent) / (n + beta)``. The shortest level backs off to the
  population prior (all players of this model, i.e. of one tenant), which in turn
  backs off to uniform. A context seen rarely therefore leans on shorter contexts and
  on other players, which is what keeps a sparse context from producing noise.
* **Decaying counts, two timescales.** Every player keeps a *fast* and a *slow*
  memory. Decay is expressed as a half-life in decisions
  (``gamma = 0.5 ** (1 / half_life)``) and runs on the player's global decision
  counter, applied lazily when a context is read or written, so contexts the player
  has not visited for a while age too. Discounted counts are an adaptive estimator,
  not exact Bayesian inference for a fixed action distribution; the effective sample
  size of a memory is capped at ``1 / (1 - gamma)``.
* **Online mixing over memories and depths.** Every (memory, context depth) pair is an
  expert; their predictions are mixed with weights updated by each expert's predictive
  likelihood (Bayesian model averaging, a light form of context-tree weighting) followed
  by a small fixed share, so the mixture can switch back after the player changes
  tactics. On a player who acts at random the short contexts win and the forecast stays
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

IDLE = "idle"
# A decayed count above this still counts as "seen" for the Witten-Bell escape.
_SEEN = 0.05
Features = Mapping[str, str | int | bool] | None
_ContextKey = tuple[tuple[tuple[str, str], ...], tuple[int, ...]]


def decay_factor(half_life: float | None) -> float:
    """Per-decision multiplier for a half-life in decisions (``None`` = no decay)."""
    if half_life is None:
        return 1.0
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise ValueError(f"half_life must be a positive number of decisions, got {half_life!r}")
    return float(0.5 ** (1.0 / half_life))


def _feature_key(features: Features, use_features: bool) -> tuple[tuple[str, str], ...]:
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
    :mod:`kristina_brain.forecast_eval`. Baselines for
    evaluation are the same class: ``order=0, use_features=False, memories=(None,)`` is
    "frequency of actions", ``memories=(None,)`` is "Markov with smoothing".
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
        self.fixed_share = fixed_share
        self._population = _Memory(len(acts), population_half_life)
        self._population_step = 0
        self._players: dict[str, _PlayerState] = {}

    # -- internals ----------------------------------------------------------------------

    @property
    def _depths(self) -> int:
        """Context depths that act as experts: general, [features], last 1..order decisions."""
        return 1 + (1 if self.use_features else 0) + self.order

    def _new_player(self) -> _PlayerState:
        k = len(self.memory_half_lives) * self._depths
        return _PlayerState(
            history=deque(maxlen=max(1, self.order)),
            step=0,
            memories=[_Memory(len(self.actions), h) for h in self.memory_half_lives],
            log_weights=[-math.log(k)] * k,
        )

    def _levels(self, feats: tuple[tuple[str, str], ...], history: Sequence[int]) -> list[_ContextKey]:
        """One context key per depth slot, general to specific.

        Slots are fixed (``_depths``) so that each depth keeps its own mixture weight.
        A slot that is not available yet (no features given, history shorter than the
        order) repeats the previous key; :meth:`_smooth_chain` skips repeated keys.
        """
        hist = tuple(history)
        levels: list[_ContextKey] = [((), ())]
        if self.use_features:
            levels.append((feats, ()) if feats else levels[-1])
        for k in range(1, self.order + 1):
            levels.append((feats, hist[-k:]) if k <= len(hist) else levels[-1])
        return levels

    def _smooth_chain(self, memory: _Memory, levels: list[_ContextKey], now: int, base: list[float]) -> list[list[float]]:
        """Interpolated estimate after each depth slot (each one is a mixture expert)."""
        out: list[list[float]] = []
        p = base
        previous: _ContextKey | None = None
        for key in levels:
            if key != previous:
                p = self._smooth(memory, [key], now, p)
            previous = key
            out.append(p)
        return out

    def _smooth(self, memory: _Memory, levels: list[_ContextKey], now: int, base: list[float]) -> list[float]:
        p = base
        for key in levels:
            counts = memory.counts(key, now)
            if counts is None:
                continue
            n = sum(counts)
            # Witten-Bell escape (as in PPM): the more distinct decisions a context has
            # produced, the more it leans on the shorter context. A sharp combo keeps its
            # edge, a context where the player does anything backs off.
            distinct = sum(1 for c in counts if c > _SEEN)
            beta = self.concentration * max(1, distinct)
            p = [(c + beta * q) / (n + beta) for c, q in zip(counts, p, strict=True)]
        return p

    def _population_prior(self, feats: tuple[tuple[str, str], ...]) -> list[float]:
        uniform = [1.0 / len(self.actions)] * len(self.actions)
        levels: list[_ContextKey] = [((), ())] + ([(feats, ())] if feats else [])
        return self._smooth(self._population, levels, self._population_step, uniform)

    def _expert_probs(self, state: _PlayerState, feats: tuple[tuple[str, str], ...]) -> list[list[float]]:
        """Experts = memories x context depths (a light form of context-tree weighting)."""
        base = self._population_prior(feats)
        levels = self._levels(feats, state.history)
        experts: list[list[float]] = []
        for memory in state.memories:
            experts.extend(self._smooth_chain(memory, levels, state.step, base))
        return experts

    @staticmethod
    def _weights(log_weights: Sequence[float]) -> list[float]:
        top = max(log_weights)
        raw = [math.exp(w - top) for w in log_weights]
        total = sum(raw)
        return [r / total for r in raw]

    def _forecast(self, state: _PlayerState, feats: tuple[tuple[str, str], ...]) -> tuple[Forecast, list[list[float]]]:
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

        # Mixture weights: Bayesian update by each memory's likelihood, then fixed share.
        logs = [lw + math.log(max(e[idx], 1e-12)) for lw, e in zip(state.log_weights, experts, strict=True)]
        weights = self._weights(logs)
        k = len(weights)
        weights = [(1.0 - self.fixed_share) * w + self.fixed_share / k for w in weights]
        state.log_weights = [math.log(w) for w in weights]

        state.step += 1
        for key in dict.fromkeys(self._levels(feats, state.history)):
            for memory in state.memories:
                memory.add(key, idx, state.step)
        self._population_step += 1
        for key in [((), ())] + ([(feats, ())] if feats else []):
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
