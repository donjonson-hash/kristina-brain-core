"""Scripted players and prequential backtest for :mod:`kristina_brain.forecast` (stage 1).

On a simulator the true strategy of every player is known, so it tests the mechanics
honestly: does the forecaster learn a real strategy, stay calibrated, adapt after a
tactic switch, and NOT claim an edge over a player who plays at random. It proves
nothing about real players; that needs a real gameplay log (spec, risk 3).

Evaluation is strictly prequential: forecast -> observe -> learn, no look-ahead.
Significance against the baseline uses a one-sided sign-flip permutation test on
per-decision log-loss differences, flipped in blocks so that autocorrelation within a
match does not inflate the significance.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .forecast import ZONE_COUNTER, CounterPolicy, PlayerForecaster

ACTIONS: tuple[str, ...] = ("attack", "block", "dodge", "heal", "idle")
Policy = Callable[[Sequence[str], Mapping[str, str], random.Random], str]


def _pick(weights: Mapping[str, float], rng: random.Random) -> str:
    names = list(weights)
    return rng.choices(names, weights=[weights[n] for n in names], k=1)[0]


def _features(rng: random.Random, prev: Mapping[str, str] | None) -> dict[str, str]:
    """Distance and ability readiness: sticky two-state processes."""
    if prev is None:
        return {"distance": rng.choice(("near", "far")), "ability": "ready"}
    distance = prev["distance"] if rng.random() < 0.8 else ("far" if prev["distance"] == "near" else "near")
    ability = "cooldown" if prev["ability"] == "ready" and rng.random() < 0.3 else "ready"
    return {"distance": distance, "ability": ability}


def aggressive_policy(history: Sequence[str], feats: Mapping[str, str], rng: random.Random) -> str:
    """Presses at close range, dodges after attacking, heals at range when ready."""
    if feats["distance"] == "far":
        if feats["ability"] == "ready":
            return _pick({"heal": 0.6, "idle": 0.3, "attack": 0.1}, rng)
        return _pick({"idle": 0.7, "attack": 0.3}, rng)
    if history and history[-1] == "attack":
        return _pick({"dodge": 0.65, "attack": 0.25, "block": 0.1}, rng)
    return _pick({"attack": 0.7, "block": 0.2, "dodge": 0.1}, rng)


def defensive_policy(history: Sequence[str], feats: Mapping[str, str], rng: random.Random) -> str:
    """Blocks at close range and answers a block with an attack; keeps distance."""
    if feats["distance"] == "far":
        return _pick({"idle": 0.5, "heal": 0.4, "attack": 0.1}, rng)
    if history and history[-1] == "block":
        return _pick({"attack": 0.6, "block": 0.3, "dodge": 0.1}, rng)
    return _pick({"block": 0.65, "dodge": 0.25, "attack": 0.1}, rng)


def random_policy(history: Sequence[str], feats: Mapping[str, str], rng: random.Random) -> str:
    return rng.choice(ACTIONS)


def feint_policy(history: Sequence[str], feats: Mapping[str, str], rng: random.Random) -> str:
    """Attack, attack, then dodge: a combo the bot must learn from the last two decisions."""
    if len(history) >= 2 and history[-1] == "attack" and history[-2] == "attack":
        return _pick({"dodge": 0.85, "attack": 0.15}, rng)
    return _pick({"attack": 0.85, "block": 0.15}, rng)


@dataclass(frozen=True)
class ScriptedPlayer:
    """A player whose policy may switch every ``switch_every`` decisions."""

    name: str
    policies: tuple[Policy, ...]
    switch_every: int = 0
    adaptive: bool = False

    def policy_at(self, t: int) -> Policy:
        if self.switch_every <= 0 or len(self.policies) == 1:
            return self.policies[0]
        return self.policies[(t // self.switch_every) % len(self.policies)]

    def switch_points(self, decisions: int) -> list[int]:
        if self.switch_every <= 0 or len(self.policies) == 1:
            return []
        return list(range(self.switch_every, decisions, self.switch_every))


PLAYERS: dict[str, ScriptedPlayer] = {
    "stationary": ScriptedPlayer("stationary", (aggressive_policy,)),
    "switching": ScriptedPlayer("switching", (aggressive_policy, defensive_policy), switch_every=300),
    "drift": ScriptedPlayer("drift", (aggressive_policy, defensive_policy), switch_every=1000),
    "random": ScriptedPlayer("random", (random_policy,)),
    "feint": ScriptedPlayer("feint", (feint_policy,)),
    "adaptive": ScriptedPlayer("adaptive", (aggressive_policy,), adaptive=True),
}


def default_predictors() -> dict[str, PlayerForecaster]:
    """The three predictors the spec compares, plus nothing else."""
    return {
        "frequency": PlayerForecaster(ACTIONS, order=0, use_features=False, memories=(None,)),
        "markov_smoothed": PlayerForecaster(ACTIONS, memories=(None,)),
        "markov_decayed": PlayerForecaster(ACTIONS),
    }


@dataclass
class PredictorTrace:
    losses: list[float] = field(default_factory=list)
    top_probs: list[float] = field(default_factory=list)
    hits: list[bool] = field(default_factory=list)


@dataclass
class BacktestRun:
    player: str
    decisions: int
    traces: dict[str, PredictorTrace]
    switch_points: list[int]
    policy: CounterPolicy


def simulate(
    player: ScriptedPlayer,
    *,
    decisions: int = 2000,
    seed: int = 7,
    predictors: Mapping[str, PlayerForecaster] | None = None,
    bot: str = "markov_decayed",
    bot_feature: bool = False,
) -> BacktestRun:
    """Play ``decisions`` decisions; every predictor scores the same realised sequence.

    The ``bot`` predictor also drives a :class:`CounterPolicy`. An adaptive player sees
    the bot's counters and shies away from an action that was just countered. With
    ``bot_feature`` the predictors also see the bot's last counter as a context feature:
    a studio always knows what its own bot did, and without it an adaptive player looks
    like noise the model cannot explain. Off by default: on players who ignore the bot
    the extra feature splits the data and costs ~0.03-0.04 nats, so studios should send
    only features that drive the player's choice.
    """
    preds = dict(predictors) if predictors is not None else default_predictors()
    if bot not in preds:
        raise ValueError(f"bot predictor {bot!r} is not among {sorted(preds)}")
    rng = random.Random(seed)
    policy = CounterPolicy()
    traces = {name: PredictorTrace() for name in preds}
    history: list[str] = []
    feats: dict[str, str] | None = None
    last_countered: str | None = None
    for t in range(decisions):
        feats = _features(rng, feats)
        model_feats: dict[str, str] = dict(feats)
        if bot_feature:
            model_feats["bot_countered"] = last_countered or "none"
        decision = policy.decide(preds[bot].predict(player.name, model_feats))
        action = player.policy_at(t)(history, feats, rng)
        if player.adaptive and last_countered is not None and action == last_countered and rng.random() < 0.6:
            action = rng.choice([a for a in ACTIONS if a != last_countered])
        for name, model in preds.items():
            obs = model.observe(player.name, action, model_feats)
            tr = traces[name]
            tr.losses.append(obs.log_loss)
            tr.top_probs.append(obs.forecast.top_probability)
            tr.hits.append(obs.hit)
        policy.feedback(decision, action)
        last_countered = decision.predicted_action if decision.zone == ZONE_COUNTER else None
        history.append(action)
    return BacktestRun(player.name, decisions, traces, player.switch_points(decisions), policy)


# -- statistics -----------------------------------------------------------------------------


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def block_sign_flip_p(
    baseline_losses: Sequence[float],
    model_losses: Sequence[float],
    *,
    block: int = 50,
    permutations: int = 2000,
    seed: int = 11,
) -> float:
    """One-sided p-value that the model has LOWER log-loss than the baseline.

    H0: per-block mean differences are symmetric around zero. Statistic: mean of the
    per-block differences (baseline minus model). Exact Monte Carlo p with +1 smoothing.
    """
    if len(baseline_losses) != len(model_losses) or not baseline_losses:
        raise ValueError("loss sequences must be non-empty and of equal length")
    diffs = [b - m for b, m in zip(baseline_losses, model_losses, strict=True)]
    blocks = [mean(diffs[i:i + block]) for i in range(0, len(diffs), block)]
    observed = mean(blocks)
    rng = random.Random(seed)
    exceed = 0
    for _ in range(permutations):
        flipped = mean([d if rng.random() < 0.5 else -d for d in blocks])
        if flipped >= observed - 1e-15:
            exceed += 1
    return (exceed + 1) / (permutations + 1)


def expected_calibration_error(top_probs: Sequence[float], hits: Sequence[bool], bins: int = 10) -> float:
    """Top-label ECE: bin-weighted |confidence - accuracy|."""
    n = len(top_probs)
    if n == 0 or n != len(hits):
        raise ValueError("need equal, non-empty sequences")
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(top_probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            conf = mean([top_probs[i] for i in idx])
            acc = mean([1.0 if hits[i] else 0.0 for i in idx])
            total += len(idx) / n * abs(conf - acc)
    return total


def post_switch_loss(losses: Sequence[float], switch_points: Sequence[int], *, window: int = 50) -> float:
    """Mean log-loss over the first ``window`` decisions after each tactic switch.

    Lower is faster adaptation. Compared across predictors on the same sequence, so the
    different entropy of the old and new tactic cancels out (a recovery-time metric
    relative to each model's own pre-switch level did not).
    """
    chunks = [losses[sp:sp + window] for sp in switch_points if sp < len(losses)]
    return mean([mean(c) for c in chunks if c]) if chunks else float("nan")


def summarize(run: BacktestRun, *, baseline: str = "frequency") -> dict[str, object]:
    """Report: mean log-loss, p-value vs baseline, ECE, accuracy, adaptation, policy."""
    base = run.traces[baseline].losses
    predictors: dict[str, dict[str, float]] = {}
    for name, tr in run.traces.items():
        row: dict[str, float] = {
            "log_loss": round(mean(tr.losses), 4),
            "accuracy": round(mean([1.0 if h else 0.0 for h in tr.hits]), 4),
            "ece": round(expected_calibration_error(tr.top_probs, tr.hits), 4),
        }
        if name != baseline:
            row["p_vs_baseline"] = round(block_sign_flip_p(base, tr.losses), 5)
        if run.switch_points:
            row["post_switch_log_loss"] = round(post_switch_loss(tr.losses, run.switch_points), 4)
        predictors[name] = row
    pol = run.policy
    return {
        "player": run.player,
        "decisions": run.decisions,
        "predictors": predictors,
        "counter_policy": {
            "wrong_counter_rate": round(pol.wrong_counters / max(1, pol.decisions), 4),
            "wrong_counter_bound": round(pol.wrong_counter_bound(), 4),
            "alpha_counter": pol.alpha_counter,
            "tau_counter": round(pol.tau_counter, 4),
        },
        "uniform_log_loss": round(math.log(len(ACTIONS)), 4),
    }


def run_backtest(decisions: int = 2000, seed: int = 7) -> dict[str, dict[str, object]]:
    """Backtest every scripted player; the stage-1 demo report."""
    return {name: summarize(simulate(p, decisions=decisions, seed=seed)) for name, p in PLAYERS.items()}
