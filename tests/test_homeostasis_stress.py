from __future__ import annotations

import json

import pytest

from kristina_brain.homeostasis import (
    CognitiveRegime,
    EnergyHomeostasis,
    EpistemicPriorEngine,
    HomeostaticSleepCoordinator,
    NeurotransmitterPool,
    NociceptivePulse,
    OpKind,
    build_homeostasis_telemetry,
)


def test_positive_outcome_is_not_amplified_by_a_pain_pulse() -> None:
    """A pain pulse on a POSITIVE outcome must not boost trust growth.

    The positive branch used to take the pulse's intensity as the gain
    multiplier (a mirror copy-paste of the negative branch); Phase B 2026-12-10.
    """
    with_pulse = EpistemicPriorEngine()
    with_pulse.register_prior("x", authority_trust=0.5)
    without = EpistemicPriorEngine()
    without.register_prior("x", authority_trust=0.5)
    pain = NociceptivePulse(source_id="s", causal_hash="h", intensity=0.9)
    with_pulse.record_outcome("x", reward_rpe=0.8, pain_pulse=pain)
    without.record_outcome("x", reward_rpe=0.8, pain_pulse=None)
    assert with_pulse.priors["x"].trust_weight == pytest.approx(without.priors["x"].trust_weight)
    assert with_pulse.priors["x"].confirmations == without.priors["x"].confirmations == 1


def test_burnout_into_honest_biorobot_and_vital_isolation() -> None:
    energy = EnergyHomeostasis(v_cognitive=0.36, v_plasticity=0.24)
    nt = NeurotransmitterPool(da=0.20, ne=0.85, sht=0.25, ox=0.20, gaba=0.45)

    assert energy.current_regime(nt) == CognitiveRegime.BIOROBOT_REFLEX
    assert energy.effective_lif_threshold(0.50, nt) > 0.50

    ok_synth, reg = energy.gate_and_consume(OpKind.COGNITIVE_SYNTH, 0.05, nt)
    ok_proactive, _ = energy.gate_and_consume(OpKind.PROACTIVE_INTENT, 0.04, nt)
    assert not ok_synth and reg == CognitiveRegime.BIOROBOT_REFLEX
    assert not ok_proactive

    ok_habit, _ = energy.gate_and_consume(OpKind.HABIT_GREEN, 0.012, nt)
    ok_vital, _ = energy.gate_and_consume(OpKind.VITAL_INVARIANT, 0.10, nt)
    assert ok_habit is True
    assert ok_vital is True
    assert energy.v_vital == 1.0


def test_nociception_ddos_shield_and_no_microsleep_adrenaline_exploit() -> None:
    energy = EnergyHomeostasis(
        v_cognitive=0.22, v_plasticity=0.30, v_surge_reserve=0.20
    )
    nt = NeurotransmitterPool()
    sleep_coord = HomeostaticSleepCoordinator()

    accepted = [
        energy.inject_nociception(
            NociceptivePulse(
                "guest_404", "ac_leak_v1", 0.85, timestamp=1000.0 + i * 0.1
            ),
            nt,
        )
        for i in range(50)
    ]
    assert sum(accepted) == 1
    assert energy.v_surge_reserve == pytest.approx(0.08)

    energy.v_cognitive = 0.20
    assert energy.inject_nociception(
        NociceptivePulse("sensor_b2", "smoke_alert", 0.90, timestamp=1010.0), nt
    )
    assert energy.v_surge_reserve == pytest.approx(0.0)

    sleep_coord.tick_quiet_hours(energy, nt, dt_hours=4.0)
    assert energy.v_surge_reserve == 0.0

    snap = sleep_coord.begin_sleep_epoch(1, energy, nt, synaptic_entropy=0.3)
    rep = sleep_coord.commit_sleep_cycle(
        snap, energy, nt, interrupted_by_crisis=True
    )
    assert rep.rem_completed is False
    assert energy.v_surge_reserve == 0.0


def test_stress_insomnia_and_torpor_hysteresis_anti_chatter() -> None:
    energy = EnergyHomeostasis(
        v_cognitive=0.05, v_plasticity=0.10, v_surge_reserve=0.0
    )
    nt = NeurotransmitterPool(da=0.10, ne=0.95, sht=0.10, ox=0.10, gaba=0.30)
    sleep_coord = HomeostaticSleepCoordinator()

    assert energy.current_regime(nt) == CognitiveRegime.PROTECTIVE_TORPOR
    assert energy.torpor_locked is True

    sleep_coord.tick_quiet_hours(energy, nt, dt_hours=1.5)
    assert 0.15 < energy.cvi(nt) < 0.45
    assert energy.current_regime(nt) == CognitiveRegime.PROTECTIVE_TORPOR

    nt.ne = 0.95
    snap1 = sleep_coord.begin_sleep_epoch(1, energy, nt, synaptic_entropy=0.5)
    rep1 = sleep_coord.commit_sleep_cycle(snap1, energy, nt)
    assert rep1.rem_completed is False

    snap2 = sleep_coord.begin_sleep_epoch(
        2, energy, nt, synaptic_entropy=rep1.entropy_after
    )
    rep2 = sleep_coord.commit_sleep_cycle(snap2, energy, nt)
    assert rep2.rem_completed is True
    assert rep2.unlocked_from_torpor is True
    assert energy.v_surge_reserve > 0.0


def test_mvcc_concurrent_live_drain_conservation_of_energy() -> None:
    energy = EnergyHomeostasis(v_cognitive=0.60, v_plasticity=0.60)
    nt = NeurotransmitterPool(ne=0.20)
    sleep_coord = HomeostaticSleepCoordinator()

    snap = sleep_coord.begin_sleep_epoch(10, energy, nt, synaptic_entropy=0.2)
    ok, _ = energy.gate_and_consume(
        OpKind.COGNITIVE_SYNTH, 0.25, nt, synaptic_entropy=0.0
    )
    assert ok is True
    sleep_coord.record_live_drain_during_sleep(dcog=0.25)

    sleep_coord.commit_sleep_cycle(snap, energy, nt)
    assert energy.v_cognitive == pytest.approx(0.75, abs=1e-6)


def test_ontogeny_epistemic_falsification_and_trivia_pruning() -> None:
    energy = EnergyHomeostasis()
    nt = NeurotransmitterPool()
    priors = EpistemicPriorEngine(clutter_capacity=20.0)
    sleep_coord = HomeostaticSleepCoordinator()

    priors.register_prior("drydock_no_pii", is_hard_invariant=True)
    priors.register_prior("bad_adult_advice", authority_trust=0.85)
    priors.register_prior(
        "childhood_stove_burn", authority_trust=0.90, nociceptive_tag=True
    )
    for idx in range(25):
        priors.register_prior(f"uni_trivia_{idx}", authority_trust=0.55)

    assert priors.synaptic_entropy() == pytest.approx(1.0)

    pain = NociceptivePulse("upsell_flow", "angry_guest", 0.90, timestamp=50.0)
    energy.inject_nociception(pain, nt)
    new_trust = priors.record_outcome(
        "bad_adult_advice", reward_rpe=-0.90, pain_pulse=pain
    )
    assert new_trust < priors.REJECT_TRUST_FLOOR

    ok_bad, reason, _ = priors.execute_rule(
        "bad_adult_advice", "day", energy, nt
    )
    assert not ok_bad and reason == "rejected_low_trust"
    assert priors.priors["drydock_no_pii"].trust_weight == 1.0

    for ep in range(1, 4):
        snap = sleep_coord.begin_sleep_epoch(
            ep, energy, nt, priors.synaptic_entropy()
        )
        sleep_coord.commit_sleep_cycle(snap, energy, nt, priors)

    assert all(priors.priors[f"uni_trivia_{i}"].archived for i in range(25))
    assert priors.priors["childhood_stove_burn"].archived is False
    assert priors.synaptic_entropy() < 0.15


def test_rem_habit_compilation_day_evening_isolation_and_decompile() -> None:
    energy = EnergyHomeostasis()
    nt = NeurotransmitterPool(ne=0.20)
    priors = EpistemicPriorEngine()
    sleep_coord = HomeostaticSleepCoordinator()

    priors.register_prior(
        "quiet_vip_checkin", authority_trust=0.70, context_slot="evening"
    )

    synth_costs: list[float] = []
    for _ in range(5):
        ok, mode, spent = priors.execute_rule(
            "quiet_vip_checkin", "evening", energy, nt
        )
        assert ok and mode == "cognitive_synth"
        synth_costs.append(spent)
        priors.record_outcome("quiet_vip_checkin", reward_rpe=0.80)

    snap = sleep_coord.begin_sleep_epoch(
        1, energy, nt, priors.synaptic_entropy()
    )
    rep = sleep_coord.commit_sleep_cycle(snap, energy, nt, priors)
    assert rep.promoted_habits == 1

    ok_eve, mode_eve, habit_spent = priors.execute_rule(
        "quiet_vip_checkin", "evening", energy, nt
    )
    ok_day, mode_day, _ = priors.execute_rule(
        "quiet_vip_checkin", "day", energy, nt
    )
    assert ok_eve and mode_eve == "habit_green"
    assert habit_spent < synth_costs[0] / 6.0
    assert ok_day and mode_day == "cognitive_synth"

    crisis = NociceptivePulse(
        "vip_room", "wrong_tier_script", intensity=0.80, timestamp=200.0
    )
    priors.record_outcome("quiet_vip_checkin", reward_rpe=-0.80, pain_pulse=crisis)
    assert priors.priors["quiet_vip_checkin"].promoted_to_habit is False


def test_neuro_studio_telemetry_schema_and_5ht_mapping() -> None:
    nt = NeurotransmitterPool.from_mapping(
        {"DA": 0.25, "NE": 0.80, "5HT": 0.30, "OX": 0.20, "GABA": 0.50}
    )
    energy = EnergyHomeostasis(v_cognitive=0.30, v_plasticity=0.28)
    payload = build_homeostasis_telemetry(energy, nt, synaptic_entropy=0.42)

    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["regime"] == "biorobot_reflex"
    assert decoded["degraded_mode"] is True
    assert decoded["rails"]["v_vital"] == 1.0
    assert decoded["lif_threshold_delta"] > 0.0
    assert nt.to_mapping()["5HT"] == 0.30


def test_v141_wilson_noise_dedup_gc_rem_debt_and_rehydrate() -> None:
    energy = EnergyHomeostasis(dedup_window_sec=10.0, max_dedup_entries=8)
    nt = NeurotransmitterPool(ne=1.0, sht=0.20)
    priors = EpistemicPriorEngine()
    sleep_coord = HomeostaticSleepCoordinator()

    # 1. При 8-10% шуме (9 успехов, 1 отказ) навык всё равно компилируется по Уилсону
    priors.register_prior("evening_herbal_tea", authority_trust=0.76, context_slot="evening")
    for _ in range(9):
        priors.record_outcome("evening_herbal_tea", reward_rpe=0.80)
    priors.record_outcome("evening_herbal_tea", reward_rpe=-0.25, pain_pulse=None)

    # 2. 4 дня подряд NE=1.0: на 3-ю ночь срабатывает rem_debt_epochs и открывает REM
    rem_history: list[bool] = []
    for ep in range(1, 5):
        nt.ne = 1.0
        s = sleep_coord.begin_sleep_epoch(ep, energy, nt, priors.synaptic_entropy())
        r = sleep_coord.commit_sleep_cycle(s, energy, nt, priors)
        rem_history.append(r.rem_completed)
    assert any(rem_history) is True
    assert priors.priors["evening_herbal_tea"].promoted_to_habit is True

    # 3. TTL/LRU-очистка _pain_dedup не даёт словарю пухнуть бесконечно
    for i in range(30):
        energy.inject_nociception(
            NociceptivePulse(f"src_{i}", "burst", 0.5, timestamp=100.0 + i * 5.0), nt
        )
    assert len(energy._pain_dedup) <= 8

    # 4. Реанимация сезонного правила из холодного архива
    priors.register_prior("winter_ski_dryer", authority_trust=0.80)
    priors.priors["winter_ski_dryer"].archived = True
    energy.v_cognitive = 0.90
    ok_reh, mode_reh, _ = priors.execute_rule(
        "winter_ski_dryer", "evening", energy, nt, rehydrate_archived=True
    )
    assert ok_reh is True and mode_reh == "rehydrated_cognitive_synth"
    assert priors.priors["winter_ski_dryer"].archived is False
