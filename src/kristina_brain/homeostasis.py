from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypedDict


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


@dataclass(slots=True)
class NeurotransmitterPool:
    da: float = 0.50
    ne: float = 0.20
    sht: float = 0.60
    ox: float = 0.50
    gaba: float = 0.30

    @classmethod
    def from_mapping(cls, data: Mapping[str, float]) -> NeurotransmitterPool:
        return cls(
            da=float(data.get("DA", data.get("da", 0.50))),
            ne=float(data.get("NE", data.get("ne", 0.20))),
            sht=float(data.get("5HT", data.get("sht", 0.60))),
            ox=float(data.get("OX", data.get("ox", 0.50))),
            gaba=float(data.get("GABA", data.get("gaba", 0.30))),
        )

    def to_mapping(self) -> dict[str, float]:
        return {
            "DA": round(self.da, 4),
            "NE": round(self.ne, 4),
            "5HT": round(self.sht, 4),
            "OX": round(self.ox, 4),
            "GABA": round(self.gaba, 4),
        }

    def affective_vitality(self) -> float:
        raw = (self.sht + 0.5 * (self.da + self.ox)) / (1.0 + self.ne)
        return max(0.0, min(1.0, raw))


@dataclass(slots=True)
class NociceptivePulse:
    source_id: str
    causal_hash: str
    intensity: float
    is_invariant_breach: bool = False
    timestamp: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class EnergyHomeostasis:
    v_vital: float = 1.00
    v_cognitive: float = 1.00
    v_plasticity: float = 1.00
    v_surge_reserve: float = 0.20

    torpor_locked: bool = False
    torpor_wake_hysteresis: float = 0.45
    dedup_window_sec: float = 30.0
    _pain_dedup: dict[tuple[str, str], float] = field(default_factory=dict)

    def cvi(self, nt: NeurotransmitterPool) -> float:
        score = (
            0.50 * self.v_cognitive
            + 0.25 * self.v_plasticity
            + 0.25 * nt.affective_vitality()
        )
        return max(0.0, min(1.0, score))

    def current_regime(self, nt: NeurotransmitterPool) -> CognitiveRegime:
        score = self.cvi(nt)
        if score < 0.15:
            self.torpor_locked = True
            return CognitiveRegime.PROTECTIVE_TORPOR

        if self.torpor_locked:
            if score >= self.torpor_wake_hysteresis:
                self.torpor_locked = False
            else:
                return CognitiveRegime.PROTECTIVE_TORPOR

        if score >= 0.70:
            return CognitiveRegime.FULL_AGENCY
        if score >= 0.40:
            return CognitiveRegime.ECONOMY_FOCUS
        return CognitiveRegime.BIOROBOT_REFLEX

    def effective_lif_threshold(
        self, base_v_th: float, nt: NeurotransmitterPool
    ) -> float:
        fatigue_gap = max(0.0, 0.75 - self.v_cognitive)
        return base_v_th + 0.35 * fatigue_gap + 0.25 * nt.gaba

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


class EpistemicPriorEngine:
    REJECT_TRUST_FLOOR: float = 0.35
    HABIT_TRUST_THRESHOLD: float = 0.82
    HABIT_MIN_CONFIRMATIONS: int = 5
    ARCHIVE_RETENTION_FLOOR: float = 0.25

    def __init__(self, clutter_capacity: float = 20.0) -> None:
        self.priors: dict[str, PriorRecord] = {}
        self.clutter_capacity = max(1.0, clutter_capacity)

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
    ) -> tuple[bool, str, float]:
        rec = self.priors[prior_id]
        if rec.archived:
            return False, "archived_pruned", 0.0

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
            gain = pain_pulse.intensity if pain_pulse is not None else reward_rpe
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
                rec.retention *= 0.60
                if rec.retention < self.ARCHIVE_RETENTION_FLOOR:
                    rec.archived = True
                    pruned += 1
                    rec.used_in_epoch = False
                    continue

            if (
                rem_completed
                and not rec.promoted_to_habit
                and rec.contradictions == 0
                and rec.confirmations >= self.HABIT_MIN_CONFIRMATIONS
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


class HomeostaticSleepCoordinator:
    SURGE_CAP: float = 0.20

    def __init__(self) -> None:
        self._live_spent_cog: float = 0.0
        self._live_spent_plast: float = 0.0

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
        nt.ne = max(0.15, nt.ne * (0.80**dt_hours))
        nt.gaba = max(0.25, min(0.60, nt.gaba))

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
        nrem_eff = 1.0 / (1.0 + 1.4 * max(0.0, nt.ne - 0.30))
        nt.ne = max(0.08, nt.ne * (1.0 - 0.65 * nrem_eff))
        nt.sht = min(1.0, nt.sht + 0.30 * nrem_eff)
        nt.gaba = 0.30

        rem_ok = (not interrupted_by_crisis) and (nt.ne <= 0.40)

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
    """Формирует JSON-срез шин питания для /neuro-studio/api/live/{scope_id}."""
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
