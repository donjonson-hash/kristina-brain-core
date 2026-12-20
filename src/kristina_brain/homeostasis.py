from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypedDict

from ._locks import TaskLock


class CognitiveRegime(StrEnum):
    FULL_AGENCY = "full_agency"
    ECONOMY_FOCUS = "economy_focus"
    BIOROBOT_REFLEX = "biorobot_reflex"
    PROTECTIVE_TORPOR = "torpor"


class OpKind(StrEnum):
    VITAL_INVARIANT = "vital_invariant"
    HABIT_GREEN = "habit_green"
    COGNITIVE_SYNTH = "cognitive_synth"
    PLASTICITY_HEBB = "plasticity_hebb"
    PROACTIVE_INTENT = "proactive_intent"


class VoltageRailsDict(TypedDict):
    v_vital: float
    v_cognitive: float
    v_plasticity: float
    v_surge_reserve: float


class HomeostasisTelemetry(TypedDict):
    rails: VoltageRailsDict
    cvi: float
    regime: str
    torpor_locked: bool
    synaptic_entropy: float
    affective_vitality: float
    lif_threshold_delta: float
    degraded_mode: bool


def wilson_lower_bound(successes: int, total: int, z: float = 1.645) -> float:
    if total <= 0:
        return 0.0
    phat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = phat + z2 / (2.0 * total)
    spread = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - spread) / denom)


@dataclass(slots=True)
class NeurotransmitterPool:
    da: float = 0.50
    ne: float = 0.20
    sht: float = 0.60
    ox: float = 0.50
    gaba: float = 0.30

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> NeurotransmitterPool:
        return cls(
            da=float(data.get("DA", data.get("da", 0.50))),
            ne=float(data.get("NE", data.get("ne", 0.20))),
            sht=float(data.get("5HT", data.get("sht", 0.60))),
            ox=float(data.get("OX", data.get("ox", 0.50))),
            gaba=float(data.get("GABA", data.get("gaba", 0.30))),
        )

    def to_mapping(self, *, full_precision: bool = False) -> dict[str, float]:
        values = {"DA": self.da, "NE": self.ne, "5HT": self.sht, "OX": self.ox, "GABA": self.gaba}
        return values if full_precision else {k: round(v, 4) for k, v in values.items()}

    def affective_vitality(self) -> float:
        raw = (self.sht + 0.5 * (self.da + self.ox)) / (1.0 + self.ne)
        return max(0.0, min(1.0, raw))


@dataclass(slots=True)
class NociceptivePulse:
    source_id: str
    causal_hash: str
    intensity: float
    is_invariant_breach: bool = False
    timestamp: float = field(default_factory=time.time)


SOMA_SCOPE = "kristina:core"
"""Соматический скоуп Кристины: шины энергии, сон, torpor — один на всю систему."""


def is_person_scope(scope_id: str) -> bool:
    """Реляционный скоуп person:{id}: priors/доверие/привычки конкретного человека."""
    return str(scope_id).startswith("person:")


def person_scope(person_id: Any) -> str:
    return f"person:{person_id}"


@dataclass
class PersonEnergyBudget:
    """Leaky Bucket + гистерезис на person:{id} — защита соматических шин.

    Контракт Этапа A (red-team: 40-залповый спамер против добросовестного
    собеседника — статическое окно за 3-4 хода ловило самоблокировку):
    - burst_cap — предел залпа;
    - refill_rate — плавное истечение V/сек: нормальный темп диалога не
      копит штраф;
    - throttled_until_ts — карантин при пробое залпа: вызовы person не
      списывают ни милливольта с соматического kristina:core.
    """

    burst_cap: float = 0.18
    refill_rate: float = 0.0025
    quarantine_sec: float = 60.0
    level: float = 0.0
    updated_at: float = -1.0
    """Сентинел -1.0 = «ещё не было ни одного хода»; t=0 — валидное время."""
    throttled_until_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_cap": self.burst_cap,
            "refill_rate": self.refill_rate,
            "quarantine_sec": self.quarantine_sec,
            "level": round(self.level, 6),
            "updated_at": self.updated_at,
            "throttled_until_ts": self.throttled_until_ts,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PersonEnergyBudget:
        return cls(
            burst_cap=float(raw.get("burst_cap", 0.18)),
            refill_rate=float(raw.get("refill_rate", 0.0025)),
            quarantine_sec=float(raw.get("quarantine_sec", 60.0)),
            level=max(0.0, float(raw.get("level", 0.0))),
            updated_at=float(raw.get("updated_at", -1.0)),
            throttled_until_ts=float(raw.get("throttled_until_ts", 0.0)),
        )

    def _refill(self, now: float) -> None:
        if self.updated_at >= 0.0 and now > self.updated_at:
            self.level = max(
                0.0, self.level - self.refill_rate * (now - self.updated_at)
            )
        self.updated_at = now

    def try_draw(self, amount: float, now: float | None = None) -> tuple[bool, str]:
        """Списание залпа: (allowed, reason). Пробой залпа -> карантин."""
        ts = time.time() if now is None else float(now)
        if ts < self.throttled_until_ts:
            return False, "QUARANTINE"
        self._refill(ts)
        if self.level + amount > self.burst_cap:
            self.throttled_until_ts = ts + self.quarantine_sec
            self.level = self.burst_cap
            return False, "BURST_CAP"
        self.level += amount
        return True, "OK"

    def refund(self, amount: float) -> None:
        """Возврат неизрасходованного резерва после диспетчеризации."""
        self.level = max(0.0, self.level - max(0.0, float(amount)))


@dataclass(slots=True)
class EnergyHomeostasis:
    v_vital: float = 1.00
    v_cognitive: float = 1.00
    v_plasticity: float = 1.00
    v_surge_reserve: float = 0.20

    torpor_locked: bool = False
    torpor_wake_hysteresis: float = 0.45
    dedup_window_sec: float = 30.0
    max_dedup_entries: int = 512
    _pain_dedup: dict[tuple[str, str], float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        self._gc_pain_dedup(time.time())
        return {
            "v_vital": 1.0,
            # Округляем только телеметрию. Частые heartbeat не должны менять ставку.
            "v_cognitive": self.v_cognitive,
            "v_plasticity": self.v_plasticity,
            "v_surge_reserve": round(self.v_surge_reserve, 6),
            "torpor_locked": bool(self.torpor_locked),
            "torpor_wake_hysteresis": float(self.torpor_wake_hysteresis),
            "dedup_window_sec": float(self.dedup_window_sec),
            "max_dedup_entries": int(self.max_dedup_entries),
            "pain_dedup": [
                [src, chash, round(ts, 4)]
                for (src, chash), ts in self._pain_dedup.items()
            ],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EnergyHomeostasis:
        inst = cls(
            v_vital=1.0,
            v_cognitive=max(0.0, min(1.0, float(raw.get("v_cognitive", 1.0)))),
            v_plasticity=max(0.0, min(1.0, float(raw.get("v_plasticity", 1.0)))),
            v_surge_reserve=max(0.0, min(0.20, float(raw.get("v_surge_reserve", 0.20)))),
            torpor_locked=bool(raw.get("torpor_locked", False)),
            torpor_wake_hysteresis=float(raw.get("torpor_wake_hysteresis", 0.45)),
            dedup_window_sec=float(raw.get("dedup_window_sec", 30.0)),
            max_dedup_entries=int(raw.get("max_dedup_entries", 512)),
        )
        for entry in raw.get("pain_dedup", []) or []:
            if isinstance(entry, (list, tuple)) and len(entry) == 3:
                inst._pain_dedup[(str(entry[0]), str(entry[1]))] = float(entry[2])
        inst._gc_pain_dedup(time.time())
        return inst

    def cvi(self, nt: NeurotransmitterPool) -> float:
        score = (
            0.50 * self.v_cognitive
            + 0.25 * self.v_plasticity
            + 0.25 * nt.affective_vitality()
        )
        return max(0.0, min(1.0, score))

    def current_regime(self, nt: NeurotransmitterPool) -> CognitiveRegime:
        score = self.cvi(nt)
        if score < 0.15 or self.v_cognitive < 0.05:
            self.torpor_locked = True
            return CognitiveRegime.PROTECTIVE_TORPOR

        if self.torpor_locked:
            if score >= self.torpor_wake_hysteresis and self.v_cognitive >= 0.20:
                self.torpor_locked = False
            else:
                return CognitiveRegime.PROTECTIVE_TORPOR

        if self.v_cognitive < 0.35 or score < 0.40:
            return CognitiveRegime.BIOROBOT_REFLEX
        if score >= 0.70 and self.v_cognitive >= 0.65:
            return CognitiveRegime.FULL_AGENCY
        return CognitiveRegime.ECONOMY_FOCUS

    def effective_lif_threshold(
        self, base_v_th: float, nt: NeurotransmitterPool
    ) -> float:
        fatigue_gap = max(0.0, 0.75 - self.v_cognitive)
        return base_v_th + 0.35 * fatigue_gap + 0.25 * nt.gaba

    def _gc_pain_dedup(self, now_ts: float) -> None:
        cutoff = now_ts - self.dedup_window_sec
        expired = [k for k, ts in self._pain_dedup.items() if ts <= cutoff]
        for k in expired:
            self._pain_dedup.pop(k, None)
        while len(self._pain_dedup) >= self.max_dedup_entries:
            oldest_key = min(self._pain_dedup, key=lambda k: self._pain_dedup[k])
            self._pain_dedup.pop(oldest_key, None)

    def gate_and_consume(
        self,
        op: OpKind,
        cost: float,
        nt: NeurotransmitterPool,
        synaptic_entropy: float = 0.0,
    ) -> tuple[bool, CognitiveRegime]:
        if op == OpKind.VITAL_INVARIANT:
            return True, self.current_regime(nt)

        regime = self.current_regime(nt)
        clamped_h = max(0.0, min(1.0, synaptic_entropy))
        eff_cost = max(0.0, cost) * (1.0 + 0.5 * clamped_h)

        if regime == CognitiveRegime.PROTECTIVE_TORPOR:
            return False, regime

        if regime == CognitiveRegime.BIOROBOT_REFLEX:
            if op != OpKind.HABIT_GREEN or self.v_cognitive < eff_cost:
                return False, regime
            self.v_cognitive = max(0.0, self.v_cognitive - eff_cost)
            return True, regime

        if regime == CognitiveRegime.ECONOMY_FOCUS and op in {
            OpKind.PLASTICITY_HEBB,
            OpKind.PROACTIVE_INTENT,
        }:
            return False, regime

        if op == OpKind.PLASTICITY_HEBB:
            if self.v_plasticity < eff_cost:
                return False, regime
            self.v_plasticity = max(0.0, self.v_plasticity - eff_cost)
        else:
            if self.v_cognitive < eff_cost:
                return False, regime
            self.v_cognitive = max(0.0, self.v_cognitive - eff_cost)

        return True, self.current_regime(nt)

    def inject_nociception(
        self, pulse: NociceptivePulse, nt: NeurotransmitterPool
    ) -> bool:
        self._gc_pain_dedup(pulse.timestamp)
        key = (pulse.source_id, pulse.causal_hash)
        prev_ts = self._pain_dedup.get(key)
        if prev_ts is not None and (pulse.timestamp - prev_ts) < self.dedup_window_sec:
            return False
        self._pain_dedup[key] = pulse.timestamp

        p = max(0.0, min(1.0, pulse.intensity))
        nt.da = max(0.0, nt.da - 0.35 * p)
        nt.gaba = min(1.0, nt.gaba + 0.30 * p)
        nt.ne = min(1.0, nt.ne + 0.40 * p)
        nt.sht = max(0.0, nt.sht - 0.15 * p)

        if p >= 0.70 and self.v_cognitive < 0.35 and self.v_surge_reserve > 0.0:
            boost = min(self.v_surge_reserve, 0.12)
            self.v_surge_reserve = max(0.0, self.v_surge_reserve - boost)
            self.v_cognitive = min(1.0, self.v_cognitive + boost)

        return True


@dataclass(slots=True)
class PriorRecord:
    prior_id: str
    context_slot: str = "any"
    is_hard_invariant: bool = False
    alpha: float = 1.60
    beta: float = 0.40
    confirmations: int = 0
    contradictions: int = 0
    used_in_epoch: bool = False
    retention: float = 1.00
    nociceptive_tag: bool = False
    promoted_to_habit: bool = False
    archived: bool = False

    @property
    def trust_weight(self) -> float:
        if self.is_hard_invariant:
            return 1.0
        return (self.alpha / (self.alpha + self.beta)) * self.retention

    def to_dict(self) -> dict[str, Any]:
        return {
            "prior_id": self.prior_id,
            "context_slot": self.context_slot,
            "is_hard_invariant": self.is_hard_invariant,
            "alpha": round(self.alpha, 6),
            "beta": round(self.beta, 6),
            "confirmations": self.confirmations,
            "contradictions": self.contradictions,
            "used_in_epoch": self.used_in_epoch,
            "retention": round(self.retention, 6),
            "nociceptive_tag": self.nociceptive_tag,
            "promoted_to_habit": self.promoted_to_habit,
            "archived": self.archived,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PriorRecord:
        return cls(
            prior_id=str(raw["prior_id"]),
            context_slot=str(raw.get("context_slot", "any")),
            is_hard_invariant=bool(raw.get("is_hard_invariant", False)),
            alpha=float(raw.get("alpha", 1.60)),
            beta=float(raw.get("beta", 0.40)),
            confirmations=int(raw.get("confirmations", 0)),
            contradictions=int(raw.get("contradictions", 0)),
            used_in_epoch=bool(raw.get("used_in_epoch", False)),
            retention=float(raw.get("retention", 1.0)),
            nociceptive_tag=bool(raw.get("nociceptive_tag", False)),
            promoted_to_habit=bool(raw.get("promoted_to_habit", False)),
            archived=bool(raw.get("archived", False)),
        )


class EpistemicPriorEngine:
    REJECT_TRUST_FLOOR: float = 0.35
    HABIT_TRUST_THRESHOLD: float = 0.80
    HABIT_WILSON_FLOOR: float = 0.64
    HABIT_MIN_CONFIRMATIONS: int = 5
    ARCHIVE_RETENTION_FLOOR: float = 0.25

    def __init__(self, clutter_capacity: float = 20.0) -> None:
        self.priors: dict[str, PriorRecord] = {}
        self.clutter_capacity = max(1.0, clutter_capacity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clutter_capacity": self.clutter_capacity,
            "priors": {k: v.to_dict() for k, v in self.priors.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EpistemicPriorEngine:
        eng = cls(clutter_capacity=float(raw.get("clutter_capacity", 20.0)))
        priors_raw = raw.get("priors", {})
        if isinstance(priors_raw, Mapping):
            for k, v in priors_raw.items():
                if isinstance(v, Mapping):
                    eng.priors[str(k)] = PriorRecord.from_dict(v)
        return eng

    def register_prior(
        self,
        prior_id: str,
        *,
        authority_trust: float = 0.75,
        context_slot: str = "any",
        is_hard_invariant: bool = False,
        nociceptive_tag: bool = False,
    ) -> PriorRecord:
        t = max(0.05, min(0.99, authority_trust))
        rec = PriorRecord(
            prior_id=prior_id,
            context_slot=context_slot,
            is_hard_invariant=is_hard_invariant,
            alpha=2.0 * t,
            beta=2.0 * (1.0 - t),
            nociceptive_tag=nociceptive_tag,
        )
        self.priors[prior_id] = rec
        return rec

    def synaptic_entropy(self) -> float:
        clutter = 0.0
        for rec in self.priors.values():
            if rec.archived or rec.is_hard_invariant or rec.promoted_to_habit:
                continue
            p = max(0.01, min(0.99, rec.alpha / (rec.alpha + rec.beta)))
            uncertainty = 4.0 * p * (1.0 - p)
            clutter += 0.35 + 0.65 * uncertainty
        return max(0.0, min(1.0, clutter / self.clutter_capacity))

    def execute_rule(
        self,
        prior_id: str,
        context_slot: str,
        energy: EnergyHomeostasis,
        nt: NeurotransmitterPool,
        *,
        synth_cost: float = 0.08,
        habit_cost: float = 0.012,
        rehydrate_archived: bool = True,
    ) -> tuple[bool, str, float]:
        rec = self.priors[prior_id]
        if rec.archived:
            if not rehydrate_archived:
                return False, "archived_pruned", 0.0
            v_before = energy.v_cognitive
            ok_reh, reg_reh = energy.gate_and_consume(
                OpKind.COGNITIVE_SYNTH, synth_cost, nt, self.synaptic_entropy()
            )
            if not ok_reh:
                return False, f"deferred_{reg_reh.value}", 0.0
            rec.archived = False
            rec.retention = 0.50
            rec.used_in_epoch = True
            return True, "rehydrated_cognitive_synth", v_before - energy.v_cognitive

        if rec.is_hard_invariant:
            ok, _ = energy.gate_and_consume(OpKind.VITAL_INVARIANT, 0.0, nt)
            return ok, "vital_invariant", 0.0

        if rec.promoted_to_habit and rec.context_slot in {context_slot, "any"}:
            v_before = energy.v_cognitive
            ok, regime = energy.gate_and_consume(
                OpKind.HABIT_GREEN, habit_cost, nt, self.synaptic_entropy()
            )
            if not ok:
                return False, f"deferred_{regime.value}", 0.0
            rec.used_in_epoch = True
            return True, "habit_green", v_before - energy.v_cognitive

        if rec.trust_weight < self.REJECT_TRUST_FLOOR:
            return False, "rejected_low_trust", 0.0

        v_before = energy.v_cognitive
        ok, regime = energy.gate_and_consume(
            OpKind.COGNITIVE_SYNTH, synth_cost, nt, self.synaptic_entropy()
        )
        if not ok:
            return False, f"deferred_{regime.value}", 0.0
        rec.used_in_epoch = True
        return True, "cognitive_synth", v_before - energy.v_cognitive

    def record_outcome(
        self,
        prior_id: str,
        reward_rpe: float,
        pain_pulse: NociceptivePulse | None = None,
    ) -> float:
        rec = self.priors[prior_id]
        if rec.is_hard_invariant or rec.archived:
            return rec.trust_weight

        rec.used_in_epoch = True
        if pain_pulse is not None and pain_pulse.intensity > 0.0:
            rec.nociceptive_tag = True

        if reward_rpe < 0.0:
            pain_amp = (
                pain_pulse.intensity if pain_pulse is not None else abs(reward_rpe)
            )
            rec.beta += 1.0 + 3.0 * max(0.0, min(1.0, pain_amp))
            rec.contradictions += 1
            if pain_pulse is not None and pain_pulse.intensity >= 0.50:
                rec.promoted_to_habit = False
        elif reward_rpe > 0.0:
            # Множитель роста — сама награда. Раньше при наличии болевого импульса
            # бралась его интенсивность (зеркальная копия негативной ветки): боль
            # при ПОЛОЖИТЕЛЬНОМ исходе не должна усиливать доверие (ревизия 2026-12-10).
            gain = reward_rpe
            rec.alpha += 1.0 + 1.5 * max(0.0, min(1.0, gain))
            rec.confirmations += 1

        return rec.trust_weight

    def consolidate_and_prune(
        self, *, rem_completed: bool
    ) -> tuple[int, int, int]:
        active_total = sum(1 for r in self.priors.values() if not r.archived)
        pruned = 0
        promoted = 0

        for rec in self.priors.values():
            if rec.archived or rec.is_hard_invariant:
                continue

            if rec.used_in_epoch:
                rec.retention = min(1.0, rec.retention + 0.15)
            elif not rec.nociceptive_tag and not rec.promoted_to_habit:
                ebbinghaus_keep = 1.0 - (0.40 / (1.0 + 1.5 * rec.confirmations))
                rec.retention *= ebbinghaus_keep
                if rec.retention < self.ARCHIVE_RETENTION_FLOOR:
                    rec.archived = True
                    pruned += 1
                    rec.used_in_epoch = False
                    continue

            total_trials = rec.confirmations + rec.contradictions
            w_lb = wilson_lower_bound(rec.confirmations, total_trials)
            if (
                rem_completed
                and not rec.promoted_to_habit
                and not rec.nociceptive_tag
                and rec.confirmations >= self.HABIT_MIN_CONFIRMATIONS
                and w_lb >= self.HABIT_WILSON_FLOOR
                and rec.trust_weight >= self.HABIT_TRUST_THRESHOLD
            ):
                rec.promoted_to_habit = True
                promoted += 1

            rec.used_in_epoch = False

        return active_total, pruned, promoted


@dataclass(slots=True, frozen=True)
class SleepEpochSnapshot:
    epoch_id: int
    v_cognitive_snap: float
    v_plasticity_snap: float
    v_surge_snap: float
    entropy_before: float
    state_sha256: str


@dataclass(slots=True)
class SleepRecoveryReport:
    epoch_id: int
    nrem_efficiency: float
    rem_completed: bool
    pruned_synapses: int
    promoted_habits: int
    entropy_after: float
    post_cvi: float
    unlocked_from_torpor: bool
    commit_sha256: str


def _quiet_level(name: str, level: float, dt_hours: float) -> float:
    if name == "ne":
        return max(0.15, level * math.pow(0.80, dt_hours))
    if name == "gaba":
        return max(0.25, min(0.60, level))
    return level


class HomeostaticSleepCoordinator:
    SURGE_CAP: float = 0.20

    def __init__(self) -> None:
        self._live_spent_cog: float = 0.0
        self._live_spent_plast: float = 0.0
        self.rem_debt_epochs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rem_debt_epochs": self.rem_debt_epochs,
            "live_spent_cog": round(self._live_spent_cog, 6),
            "live_spent_plast": round(self._live_spent_plast, 6),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HomeostaticSleepCoordinator:
        inst = cls()
        inst.rem_debt_epochs = int(raw.get("rem_debt_epochs", 0))
        inst._live_spent_cog = float(raw.get("live_spent_cog", 0.0))
        inst._live_spent_plast = float(raw.get("live_spent_plast", 0.0))
        return inst

    def record_live_drain_during_sleep(
        self, dcog: float, dplast: float = 0.0
    ) -> None:
        self._live_spent_cog += max(0.0, dcog)
        self._live_spent_plast += max(0.0, dplast)

    def tick_quiet_hours(
        self,
        energy: EnergyHomeostasis,
        nt: NeurotransmitterPool,
        dt_hours: float,
    ) -> None:
        energy.current_regime(nt)
        quiet_cog_cap = 0.78
        if energy.v_cognitive < quiet_cog_cap:
            energy.v_cognitive = min(
                quiet_cog_cap, energy.v_cognitive + 0.12 * dt_hours
            )
        energy.v_plasticity = min(1.0, energy.v_plasticity + 0.02 * dt_hours)
        nt.ne = _quiet_level("ne", nt.ne, dt_hours)
        nt.gaba = _quiet_level("gaba", nt.gaba, dt_hours)

    def begin_sleep_epoch(
        self,
        epoch_id: int,
        energy: EnergyHomeostasis,
        nt: NeurotransmitterPool,
        synaptic_entropy: float,
    ) -> SleepEpochSnapshot:
        energy.current_regime(nt)
        self._live_spent_cog = 0.0
        self._live_spent_plast = 0.0

        payload = json.dumps(
            {
                "epoch": epoch_id,
                "vc": round(energy.v_cognitive, 6),
                "vp": round(energy.v_plasticity, 6),
                "vs": round(energy.v_surge_reserve, 6),
                "ne": round(nt.ne, 6),
                "h": round(synaptic_entropy, 6),
            },
            sort_keys=True,
        ).encode()
        return SleepEpochSnapshot(
            epoch_id=epoch_id,
            v_cognitive_snap=energy.v_cognitive,
            v_plasticity_snap=energy.v_plasticity,
            v_surge_snap=energy.v_surge_reserve,
            entropy_before=synaptic_entropy,
            state_sha256=hashlib.sha256(payload).hexdigest(),
        )

    def commit_sleep_cycle(
        self,
        snap: SleepEpochSnapshot,
        energy: EnergyHomeostasis,
        nt: NeurotransmitterPool,
        prior_engine: EpistemicPriorEngine | None = None,
        *,
        interrupted_by_crisis: bool = False,
    ) -> SleepRecoveryReport:
        debt_pressure = min(0.40, 0.24 * max(0, self.rem_debt_epochs - 1))
        nrem_eff = min(
            1.0,
            (1.0 / (1.0 + 1.4 * max(0.0, nt.ne - 0.30))) + 0.5 * debt_pressure,
        )
        ne_clearance = min(0.88, 0.65 * nrem_eff + debt_pressure)
        nt.ne = max(0.08, nt.ne * (1.0 - ne_clearance))
        nt.sht = min(1.0, nt.sht + 0.30 * nrem_eff)
        nt.gaba = 0.30

        rem_ok = (not interrupted_by_crisis) and (nt.ne <= 0.40)
        if rem_ok:
            self.rem_debt_epochs = 0
        else:
            self.rem_debt_epochs += 1

        total_syn, pruned_syn, promoted_hab = (0, 0, 0)
        if prior_engine is not None:
            total_syn, pruned_syn, promoted_hab = (
                prior_engine.consolidate_and_prune(rem_completed=rem_ok)
            )
            entropy_after = prior_engine.synaptic_entropy()
        else:
            entropy_after = max(
                0.05, snap.entropy_before * (1.0 - 0.55 * nrem_eff)
            )

        prune_ratio = pruned_syn / max(1, total_syn)
        rec_cog = 0.75 * nrem_eff
        rec_plast = (0.35 + 0.25 * min(1.0, prune_ratio * 4.0)) * nrem_eff
        rec_surge = 0.0

        if rem_ok:
            rem_eff = nrem_eff * (1.0 - 0.5 * nt.ne)
            rec_cog += 0.25 * rem_eff
            rec_plast += 0.45 * rem_eff
            rec_surge = self.SURGE_CAP * rem_eff
            nt.ox = min(1.0, max(nt.ox, 0.50 + 0.25 * rem_eff))
            nt.da = min(1.0, max(nt.da, 0.50 + 0.20 * rem_eff))

        recharged_cog = min(1.0, snap.v_cognitive_snap + rec_cog)
        recharged_plast = min(1.0, snap.v_plasticity_snap + rec_plast)
        energy.v_cognitive = max(0.0, recharged_cog - self._live_spent_cog)
        energy.v_plasticity = max(0.0, recharged_plast - self._live_spent_plast)
        energy.v_surge_reserve = max(
            0.0, min(self.SURGE_CAP, snap.v_surge_snap + rec_surge)
        )

        regime_after = energy.current_regime(nt)
        post_cvi = energy.cvi(nt)
        raw_commit = (
            f"{snap.state_sha256}:{energy.v_cognitive:.6f}:"
            f"{energy.v_plasticity:.6f}:{rem_ok}"
        )
        commit_hash = hashlib.sha256(raw_commit.encode()).hexdigest()

        return SleepRecoveryReport(
            epoch_id=snap.epoch_id,
            nrem_efficiency=round(nrem_eff, 4),
            rem_completed=rem_ok,
            pruned_synapses=pruned_syn,
            promoted_habits=promoted_hab,
            entropy_after=round(entropy_after, 4),
            post_cvi=round(post_cvi, 4),
            unlocked_from_torpor=(
                regime_after != CognitiveRegime.PROTECTIVE_TORPOR
            ),
            commit_sha256=commit_hash,
        )


def build_homeostasis_telemetry(
    energy: EnergyHomeostasis,
    nt: NeurotransmitterPool,
    synaptic_entropy: float = 0.0,
    base_lif_v_th: float = 0.55,
) -> HomeostasisTelemetry:
    regime = energy.current_regime(nt)
    cvi_val = energy.cvi(nt)
    eff_th = energy.effective_lif_threshold(base_lif_v_th, nt)
    return {
        "rails": {
            "v_vital": round(energy.v_vital, 4),
            "v_cognitive": round(energy.v_cognitive, 4),
            "v_plasticity": round(energy.v_plasticity, 4),
            "v_surge_reserve": round(energy.v_surge_reserve, 4),
        },
        "cvi": round(cvi_val, 4),
        "regime": regime.value,
        "torpor_locked": energy.torpor_locked,
        "synaptic_entropy": round(max(0.0, min(1.0, synaptic_entropy)), 4),
        "affective_vitality": round(nt.affective_vitality(), 4),
        "lif_threshold_delta": round(max(0.0, eff_th - base_lif_v_th), 4),
        "degraded_mode": regime in {
            CognitiveRegime.BIOROBOT_REFLEX,
            CognitiveRegime.PROTECTIVE_TORPOR,
        },
    }


_PRESSURE_CHANNELS = ("da", "ne", "gaba", "sht")
# Экспериментальные периоды полураспада в секундах.
_DAY_HALF_LIFE = 120 * 60
_RESPITE_HALF_LIFE = 30 * 60


@dataclass(slots=True)
class ScopeHomeostasisState:
    energy: EnergyHomeostasis = field(default_factory=EnergyHomeostasis)
    energy_budget: PersonEnergyBudget = field(default_factory=PersonEnergyBudget)
    priors: EpistemicPriorEngine = field(
        default_factory=lambda: EpistemicPriorEngine(clutter_capacity=20.0)
    )
    sleep_coord: HomeostaticSleepCoordinator = field(
        default_factory=HomeostaticSleepCoordinator
    )
    nt_override: NeurotransmitterPool | None = None
    sleep_epoch: int = 0
    trivia_seq: int = 0
    last_gate_code: str = "NOMINAL"
    last_commit_sha256: str = ""
    # Когда последний раз начислялось восстановление (unix-время); None — ещё не начислялось.
    recovered_at: float | None = None
    respite_until: float | None = None
    respite_version: int = 0
    held_intention: str | None = None
    return_action: str = "pending"
    return_origin: str = "unknown"
    return_turn: int = -1
    return_at: float | None = None
    # Имя канала -> (уровень до конфликта, оставшееся фактическое смещение).
    pressure_terms: dict[str, tuple[float, float]] = field(default_factory=dict)

    def _active_terms(self) -> dict[str, tuple[float, float]]:
        """Не откатываем внешние изменения или замену override."""
        nt = self.nt_override
        if nt is None:
            return {}
        return {
            name: (base, shift)
            for name, (base, shift) in self.pressure_terms.items()
            if math.isclose(getattr(nt, name), base + shift, rel_tol=0, abs_tol=1e-12)
        }

    def resting_at(self, now: float) -> bool:
        return self.respite_until is not None and now < self.respite_until

    @property
    def pressure(self) -> float:
        return max((abs(shift) for _, shift in self._active_terms().values()), default=0.0)

    def _track_pressure(self, nt: NeurotransmitterPool, bases: Mapping[str, float]) -> None:
        self.pressure_terms = {
            name: (base, getattr(nt, name) - base)
            for name, base in bases.items()
            if getattr(nt, name) != base
        }

    def _decay_pressure(self, last: float, now: float) -> None:
        until = self.respite_until if self.respite_until is not None else last
        rest = max(0.0, min(now, until) - last)
        factor = 0.5 ** (rest / _RESPITE_HALF_LIFE + (now - last - rest) / _DAY_HALF_LIFE)
        nt = self.nt_override
        self.pressure_terms = self._active_terms()
        if nt is None:
            return
        for name, (base, shift) in list(self.pressure_terms.items()):
            shift *= factor
            if abs(shift) < 1e-12:
                del self.pressure_terms[name]
                shift = 0.0
            else:
                self.pressure_terms[name] = (base, shift)
            setattr(nt, name, base + shift)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recovered_at": self.recovered_at,
            "respite_until": self.respite_until,
            "respite_version": self.respite_version,
            "held_intention": self.held_intention,
            "return_action": self.return_action,
            "return_origin": self.return_origin,
            "return_turn": self.return_turn,
            "return_at": self.return_at,
            "pressure_terms": {name: list(pair) for name, pair in self._active_terms().items()},
            "energy": self.energy.to_dict(),
            "energy_budget": self.energy_budget.to_dict(),
            "priors": self.priors.to_dict(),
            "sleep_coord": self.sleep_coord.to_dict(),
            "nt_override": (
                self.nt_override.to_mapping(full_precision=True)
                if self.nt_override is not None
                else None
            ),
            "sleep_epoch": self.sleep_epoch,
            "trivia_seq": self.trivia_seq,
            "last_gate_code": self.last_gate_code,
            "last_commit_sha256": self.last_commit_sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ScopeHomeostasisState:
        nt_raw = raw.get("nt_override")
        terms = raw.get("pressure_terms")
        pressure_terms: dict[str, tuple[float, float]] = {}
        if isinstance(terms, Mapping):
            for name in _PRESSURE_CHANNELS:
                pair = terms.get(name)
                if isinstance(pair, (tuple, list)) and len(pair) == 2:
                    base, shift = pair
                    if isinstance(base, (int, float)) and isinstance(shift, (int, float)):
                        if 0 <= base <= 1 and 0 < abs(shift) <= 1:
                            pressure_terms[name] = (base, shift)
        return cls(
            pressure_terms=pressure_terms,
            respite_until=(float(raw["respite_until"]) if isinstance(raw.get("respite_until"), (int, float)) else None),
            respite_version=int(raw.get("respite_version", 0)),
            held_intention=raw["held_intention"] if isinstance(raw.get("held_intention"), str) else None,
            return_action=str(raw.get("return_action", "pending")),
            return_origin=str(raw.get("return_origin", "unknown")),
            return_turn=int(raw.get("return_turn", -1)),
            return_at=float(raw["return_at"]) if isinstance(raw.get("return_at"), (int, float)) else None,
            energy=EnergyHomeostasis.from_dict(
                raw.get("energy", {})
                if isinstance(raw.get("energy"), Mapping)
                else {}
            ),
            energy_budget=PersonEnergyBudget.from_dict(
                raw.get("energy_budget", {})
                if isinstance(raw.get("energy_budget"), Mapping)
                else {}
            ),
            priors=EpistemicPriorEngine.from_dict(
                raw.get("priors", {})
                if isinstance(raw.get("priors"), Mapping)
                else {}
            ),
            sleep_coord=HomeostaticSleepCoordinator.from_dict(
                raw.get("sleep_coord", {})
                if isinstance(raw.get("sleep_coord"), Mapping)
                else {}
            ),
            nt_override=(
                NeurotransmitterPool.from_mapping(nt_raw)
                if isinstance(nt_raw, Mapping)
                else None
            ),
            sleep_epoch=int(raw.get("sleep_epoch", 0)),
            trivia_seq=int(raw.get("trivia_seq", 0)),
            last_gate_code=str(raw.get("last_gate_code", "NOMINAL")),
            last_commit_sha256=str(raw.get("last_commit_sha256", "")),
            recovered_at=(float(raw["recovered_at"]) if isinstance(raw.get("recovered_at"), (int, float)) else None),
        )


# ADR-0006: восстановление когнитивного ресурса по прошедшему времени.
DAY_RECOVERY_PER_HOUR = 0.06
DAY_RECOVERY_CAP = 0.65
MAX_RECOVERY_HOURS = 12.0


class PersistentHomeostasisManager:
    """Потокобезопасный менеджер гомеостаза с персистентностью в SQLite / Postgres."""

    def __init__(self, store: Any = None, *, clock: Any = None) -> None:
        self._store = store
        self._clock = clock
        self._locks: dict[str, TaskLock] = {}
        self._fallback_mem: dict[str, dict[str, Any]] = {}
        self._active_sleep_scopes: set[str] = set()

    def _now_ts(self) -> float:
        return float(self._clock.now_utc().timestamp()) if self._clock is not None else time.time()

    def _recover(self, st: ScopeHomeostasisState, nt: NeurotransmitterPool, *, is_quiet: bool) -> None:
        self.recover_at(st, nt, now=self._now_ts(), is_quiet=is_quiet)

    @staticmethod
    def recover_at(
        st: ScopeHomeostasisState, nt: NeurotransmitterPool, *, now: float, is_quiet: bool
    ) -> None:
        """Начисляет восстановление за время с прошлого начисления (ADR-0006).

        В тихие часы — ночная ставка (+0.12/ч до 0.78), иначе дневная (+0.06/ч до 0.65).
        Реплика ночью идёт по дневной ставке: пока персонаж разговаривает, он не отдыхает.
        Меняет только переданное состояние. За раз учитывает до 12 часов для энергии.
        """
        last = st.recovered_at
        if last is not None and now <= last:
            return
        st.recovered_at = now
        if last is None:
            return
        dt_hours = min(MAX_RECOVERY_HOURS, (now - last) / 3600.0)
        if is_quiet:
            # Для сравнения применяем то же ночное правило к уровню без конфликта.
            # Иначе последующая дневная разрядка могла бы отменить эффект ночи.
            bases = {
                name: _quiet_level(name, base, dt_hours)
                for name, (base, _) in st._active_terms().items()
            }
            st.sleep_coord.tick_quiet_hours(st.energy, nt, dt_hours=dt_hours)
            st._track_pressure(nt, bases)
        else:
            if st.pressure_terms:
                st._decay_pressure(last, now)
            if st.energy.v_cognitive < DAY_RECOVERY_CAP:
                st.energy.v_cognitive = min(DAY_RECOVERY_CAP, st.energy.v_cognitive + DAY_RECOVERY_PER_HOUR * dt_hours)
        st.energy.current_regime(nt)  # снимает торпор, если ресурс вернулся

    def _lock_for(self, scope_id: str) -> TaskLock:
        """Allow a single ingest task to hold the lock across recovery and spending."""
        lk = self._locks.get(scope_id)
        if lk is None:
            lk = TaskLock()
            self._locks[scope_id] = lk
        return lk

    async def load_state(self, scope_id: str) -> ScopeHomeostasisState:
        getter = getattr(self._store, "get_homeostasis_state", None)
        if callable(getter):
            raw = await getter(scope_id)
            if isinstance(raw, Mapping):
                return ScopeHomeostasisState.from_dict(raw)
            return ScopeHomeostasisState()
        mem = self._fallback_mem.get(scope_id)
        if mem is not None:
            return ScopeHomeostasisState.from_dict(mem)
        return ScopeHomeostasisState()

    async def save_state(
        self, scope_id: str, state: ScopeHomeostasisState
    ) -> None:
        payload = state.to_dict()
        saver = getattr(self._store, "save_homeostasis_state", None)
        if callable(saver):
            await saver(scope_id, payload)
        else:
            self._fallback_mem[scope_id] = payload

    async def reset_scope(self, scope_id: str) -> ScopeHomeostasisState:
        async with self._lock_for(scope_id):
            fresh = ScopeHomeostasisState()
            await self.save_state(scope_id, fresh)
            return fresh

    async def prepare_ingest_gate(
        self, scope_id: str, chem_dict: Mapping[str, float] | None = None
    ) -> tuple[bool, CognitiveRegime]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(
                chem_dict or {}
            )
            self._recover(st, nt, is_quiet=False)
            regime = st.energy.current_regime(nt)
            allow_llm = regime in {
                CognitiveRegime.FULL_AGENCY,
                CognitiveRegime.ECONOMY_FOCUS,
            }
            if not allow_llm:
                st.last_gate_code = f"DEFERRED_{regime.value.upper()}"
            await self.save_state(scope_id, st)
            return allow_llm, regime

    async def decision_signals(
        self, scope_id: str, chem_dict: Mapping[str, float]
    ) -> dict[str, Any]:
        """Режим мышления и ГАМК скоупа для решения; только чтение, ничего не сохраняет."""
        return self.signals_from_state(await self.load_state(scope_id), chem_dict)

    @staticmethod
    def signals_from_state(st: ScopeHomeostasisState, chem_dict: Mapping[str, float]) -> dict[str, Any]:
        nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)
        # current_regime() может взвести torpor_locked; это копия из стора, и она не сохраняется.
        regime = st.energy.current_regime(nt)
        return {"regime": regime.value, "gaba": round(nt.gaba, 4)}

    async def record_ingest_step(
        self,
        *,
        scope_id: str,
        stim_map: Mapping[str, float],
        chem_dict: Mapping[str, float],
        used_llm: bool,
        causal_id: str = "",
        daytime_recovery: bool = False,
    ) -> tuple[float, float, dict[str, Any]]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)

            conflict_lvl = max(
                float(stim_map.get("sensor_conflict", 0.0)),
                float(stim_map.get("conflict", 0.0)),
            )
            if conflict_lvl >= 0.65:
                bases: dict[str, float] = {}
                if daytime_recovery:
                    # Прошлое время относится только к предыдущим импульсам.
                    self._recover(st, nt, is_quiet=False)
                    previous = st._active_terms()
                    bases = {
                        name: previous[name][0] if name in previous else getattr(nt, name)
                        for name in _PRESSURE_CHANNELS
                    }
                cid = causal_id or f"conflict_{round(conflict_lvl, 3)}"
                accepted = st.energy.inject_nociception(
                    NociceptivePulse(
                        source_id=scope_id,
                        causal_hash=cid,
                        intensity=conflict_lvl,
                    ),
                    nt,
                )
                st.nt_override = nt
                if accepted and daytime_recovery:
                    st._track_pressure(nt, bases)
                st.last_gate_code = (
                    "NOCICEPTIVE_PAIN_SPIKE"
                    if accepted
                    else "NOCICEPTIVE_DEDUP_BLOCKED"
                )

            v_cog_before = st.energy.v_cognitive
            v_plast_before = st.energy.v_plasticity
            entropy = st.priors.synaptic_entropy()

            if used_llm:
                ok_c, reg = st.energy.gate_and_consume(
                    OpKind.COGNITIVE_SYNTH, 0.035, nt, entropy
                )
                if not ok_c:
                    # ADR-0006: реплика оценивается и в усталости, и её цена списывается
                    # всегда, иначе разговор с уставшей больше не утомлял бы её.
                    st.energy.v_cognitive = max(
                        0.0, st.energy.v_cognitive - 0.035 * (1.0 + 0.5 * max(0.0, min(1.0, entropy)))
                    )
                st.energy.gate_and_consume(
                    OpKind.PLASTICITY_HEBB, 0.015, nt, entropy
                )
                if conflict_lvl < 0.65:
                    st.last_gate_code = (
                        "COGNITIVE_CONSUMED"
                        if ok_c
                        else f"DEFERRED_{reg.value.upper()}"
                    )
            else:
                st.energy.gate_and_consume(
                    OpKind.HABIT_GREEN, 0.005, nt, entropy
                )
                if conflict_lvl < 0.65 and st.energy.current_regime(nt) in {
                    CognitiveRegime.BIOROBOT_REFLEX,
                    CognitiveRegime.PROTECTIVE_TORPOR,
                }:
                    st.last_gate_code = (
                        f"DEFERRED_{st.energy.current_regime(nt).value.upper()}"
                    )

            dcog = max(0.0, v_cog_before - st.energy.v_cognitive)
            dplast = max(0.0, v_plast_before - st.energy.v_plasticity)
            if scope_id in self._active_sleep_scopes and (dcog > 0 or dplast > 0):
                st.sleep_coord.record_live_drain_during_sleep(dcog, dplast)

            await self.save_state(scope_id, st)
            tm = self._format_telemetry(st, nt, llm_deferred=(not used_llm and st.energy.current_regime(nt) in {CognitiveRegime.BIOROBOT_REFLEX, CognitiveRegime.PROTECTIVE_TORPOR}))
            return st.energy.v_cognitive, st.energy.v_plasticity, tm

    async def record_heartbeat(
        self,
        *,
        scope_id: str,
        chem_dict: Mapping[str, float],
        is_quiet: bool,
    ) -> dict[str, Any]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)
            self._recover(st, nt, is_quiet=is_quiet)
            if is_quiet and st.nt_override is not None:
                st.nt_override = nt
            await self.save_state(scope_id, st)
            regime = st.energy.current_regime(nt)
            degraded = regime in {
                CognitiveRegime.BIOROBOT_REFLEX,
                CognitiveRegime.PROTECTIVE_TORPOR,
            }
            return self._format_telemetry(st, nt, llm_deferred=degraded)

    async def register_seed_priors(
        self, scope_id: str, prior_weights: Mapping[str, float]
    ) -> None:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            for key, weight in prior_weights.items():
                is_brake = float(weight) <= -0.85
                auth = 1.0 if is_brake else max(0.1, min(0.95, abs(float(weight))))
                st.priors.register_prior(
                    str(key),
                    authority_trust=auth,
                    is_hard_invariant=is_brake,
                )
            await self.save_state(scope_id, st)

    async def run_sleep_epoch(
        self,
        scope_id: str,
        *,
        chem_dict: Mapping[str, float] | None = None,
        interrupted_by_crisis: bool = False,
    ) -> tuple[SleepRecoveryReport, dict[str, Any]]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(
                chem_dict or {}
            )
            st.sleep_epoch += 1
            snap = st.sleep_coord.begin_sleep_epoch(
                st.sleep_epoch,
                st.energy,
                nt,
                st.priors.synaptic_entropy(),
            )
            rep = st.sleep_coord.commit_sleep_cycle(
                snap,
                st.energy,
                nt,
                st.priors,
                interrupted_by_crisis=interrupted_by_crisis,
            )
            st.nt_override = nt
            # Сон заменяет дневные значения. Не разворачиваем результат REM.
            st.pressure_terms = {} if rep.rem_completed else st._active_terms()
            st.last_commit_sha256 = rep.commit_sha256
            st.last_gate_code = (
                "REM_CONSOLIDATED"
                if rep.rem_completed
                else "NREM_ONLY_HIGH_NE"
            )
            await self.save_state(scope_id, st)
            return rep, self._format_telemetry(st, nt, llm_deferred=False)

    async def get_telemetry(
        self,
        scope_id: str,
        *,
        chem_dict: Mapping[str, float],
        is_quiet: bool = False,
    ) -> dict[str, Any]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)
            if is_quiet and st.nt_override is None:
                self._recover(st, nt, is_quiet=True)
                await self.save_state(scope_id, st)
            return self.telemetry_from_state(st, nt)

    def telemetry_from_state(
        self, st: ScopeHomeostasisState, nt: NeurotransmitterPool,
    ) -> dict[str, Any]:
        degraded = st.energy.current_regime(nt) in {
            CognitiveRegime.BIOROBOT_REFLEX,
            CognitiveRegime.PROTECTIVE_TORPOR,
        }
        return self._format_telemetry(st, nt, llm_deferred=degraded)

    async def apply_sandbox_cognitive_load(
        self, scope_id: str, chem_dict: Mapping[str, float]
    ) -> tuple[bool, CognitiveRegime]:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)
            for _ in range(3):
                st.trivia_seq += 1
                st.priors.register_prior(
                    f"clutter_{st.trivia_seq}", authority_trust=0.52
                )
            ok_gate, reg = st.energy.gate_and_consume(
                OpKind.COGNITIVE_SYNTH,
                0.16,
                nt,
                st.priors.synaptic_entropy(),
            )
            st.nt_override = nt
            st.last_gate_code = (
                "COGNITIVE_CONSUMED"
                if ok_gate
                else f"DEFERRED_{reg.value.upper()}"
            )
            await self.save_state(scope_id, st)
            return ok_gate, reg

    async def apply_sandbox_nociceptive_shock(
        self,
        scope_id: str,
        chem_dict: Mapping[str, float],
        causal_id: str,
    ) -> bool:
        async with self._lock_for(scope_id):
            st = await self.load_state(scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(chem_dict)
            surge_before = st.energy.v_surge_reserve
            accepted = st.energy.inject_nociception(
                NociceptivePulse("sandbox_nociceptor", causal_id, 0.88), nt
            )
            if accepted and surge_before == 0.0:
                st.energy.v_cognitive = max(0.0, st.energy.v_cognitive - 0.12)
                st.energy.v_plasticity = max(0.0, st.energy.v_plasticity - 0.15)
            st.nt_override = nt
            if not accepted:
                st.last_gate_code = "NOCICEPTIVE_DEDUP_BLOCKED"
            elif st.energy.v_surge_reserve < surge_before:
                st.last_gate_code = "NOCICEPTIVE_SURGE_FIRED"
            else:
                st.last_gate_code = "NOCICEPTIVE_PAIN_SPIKE"
            await self.save_state(scope_id, st)
            return accepted

    def _format_telemetry(
        self,
        st: ScopeHomeostasisState,
        nt: NeurotransmitterPool,
        *,
        llm_deferred: bool,
    ) -> dict[str, Any]:
        base = build_homeostasis_telemetry(
            energy=st.energy,
            nt=nt,
            synaptic_entropy=st.priors.synaptic_entropy(),
        )
        return {
            **base,
            "sleep_epoch": st.sleep_epoch,
            "rem_debt_epochs": st.sleep_coord.rem_debt_epochs,
            "last_gate_code": st.last_gate_code,
            "last_commit_sha256": st.last_commit_sha256,
            "llm_deferred_low_voltage": llm_deferred,
        }
