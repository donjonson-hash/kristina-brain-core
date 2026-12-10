"""Contract: one bus event, one truth across its exports (bridge harmonization).

Regression pack for the seams found in the 2026-12-10 alignment review:
  * AMBER finding vs firewall envelope disagreed on (source, confidence),
    so the same event landed in two different conformal zones;
  * the RED envelope flipped the bus's upsell_blocked True -> False;
  * gaba_brake_active was derived from severity and missed the ELEVATED
    (GABA >= 0.55 without crisis) brake;
  * signal_strength was synthesized (0.03/0.85) instead of passed through;
  * two Merit ports emitted different dict shapes ("owed" key).
"""

from __future__ import annotations

from typing import Any

from kristina_brain.drydock_bridge import (
    BridgeMeritVerdict,
    build_firewall_guard_payload,
    bus_result_to_shipit_finding,
    evaluate_bus_merit,
)
from kristina_brain.drydock_math import MERIT_OWED, MeritReason, MeritVerdict, canonical_digest
from kristina_brain.homeostasis import CognitiveRegime
from kristina_brain.subagent_bus import (
    BusDispatchResult,
    ConformalRiskZone,
    IncidentSeverity,
    SubAgentHopTrace,
    SubAgentRole,
    _seal_hop,
)

_SCOPE, _EVENT = "saas:t1", "ev1"


def _res(
    zone: ConformalRiskZone,
    path: str,
    decision: str = "SOME_ACTION",
    *,
    severity: IncidentSeverity = IncidentSeverity.NONE,
    gaba: bool = False,
    strength: float = 0.5,
    upsell_blocked: bool = True,
) -> BusDispatchResult:
    motor = zone == ConformalRiskZone.GREEN and path != "thalamus_noise_gate"
    # Настоящая печать квитанции: export-функции требуют валидной цепочки.
    rolling = canonical_digest({"scope_id": _SCOPE, "event_id": _EVENT})
    step = _seal_hop(rolling, 1, SubAgentRole.THALAMUS, "v_vital", 0.0, "TEST_HOP")
    final = canonical_digest(
        {
            "chain_tip": step,
            "incident_severity": severity.value,
            "risk_zone": zone.value,
            "decision": decision,
            "upsell_blocked": upsell_blocked,
            "motor_output_allowed": motor,
        }
    )
    return BusDispatchResult(
        scope_id=_SCOPE,
        event_id=_EVENT,
        risk_zone=zone,
        incident_severity=severity,
        action_conformal_zone=zone,
        selected_path=path,
        decision=decision,
        upsell_blocked=upsell_blocked,
        motor_output_allowed=motor,
        llm_called=False,
        total_voltage_spent=0.0,
        total_tokens_used=0,
        regime_after=CognitiveRegime.FULL_AGENCY,
        response_text="",
        hops=(
            SubAgentHopTrace(
                hop=1,
                agent=SubAgentRole.THALAMUS,
                rail_used="v_vital",
                voltage_spent=0.0,
                tokens_used=0,
                latency_ms=0.0,
                verdict="TEST_HOP",
                step_sha256=step,
            ),
        ),
        bus_receipt_sha256=final,
        gaba_brake_active=gaba,
        signal_strength=strength,
    )


SHAPES: list[tuple[str, BusDispatchResult]] = [
    ("red veto", _res(ConformalRiskZone.RED, "drydock_red_veto",
                      "VETOED_CRISIS_PROTOCOL_ENFORCED",
                      severity=IncidentSeverity.CRITICAL, gaba=True, strength=0.95)),
    ("green synth", _res(ConformalRiskZone.GREEN, "pfc_cognitive_synth",
                         strength=0.75)),
    ("amber defer", _res(ConformalRiskZone.AMBER, "low_voltage_defer",
                         "DEFER_LOW_VOLTAGE", gaba=True, strength=0.4)),
    ("amber falsified prior", _res(ConformalRiskZone.AMBER, "epistemic_prior_veto",
                                   "REJECTED_FALSIFIED_PRIOR", strength=0.4)),
    ("noise gate", _res(ConformalRiskZone.GREEN, "thalamus_noise_gate",
                        "IGNORE_SUBTHRESHOLD_NOISE", strength=0.02)),
]


def test_finding_and_firewall_envelope_agree_on_source_and_confidence() -> None:
    """One event must not export two (source, confidence) truths."""
    for name, res in SHAPES:
        finding = bus_result_to_shipit_finding(res)
        envelope = build_firewall_guard_payload(res)
        assert (finding["source"], finding["confidence"]) == (
            envelope["source"],
            envelope["confidence"],
        ), name


def test_red_envelope_reports_the_veto_as_blocked() -> None:
    """RED is a fired veto: upsell_blocked must follow the bus (True), never False."""
    red = SHAPES[0][1]
    assert red.upsell_blocked is True
    envelope = build_firewall_guard_payload(red)
    assert envelope["upsell_blocked"] is True


def test_gaba_brake_active_follows_the_bus_not_the_severity() -> None:
    """ELEVATED (GABA >= 0.55 without crisis) is a real brake; the old envelope missed it."""
    elevated_brake = _res(
        ConformalRiskZone.GREEN,
        "pfc_cognitive_synth",
        severity=IncidentSeverity.ELEVATED,
        gaba=True,
    )
    assert build_firewall_guard_payload(elevated_brake)["gaba_brake_active"] is True
    calm = _res(ConformalRiskZone.GREEN, "pfc_cognitive_synth", gaba=False)
    assert build_firewall_guard_payload(calm)["gaba_brake_active"] is False


def test_signal_strength_is_passed_through_not_synthesized() -> None:
    for name, res in SHAPES:
        envelope = build_firewall_guard_payload(res)
        assert envelope["signal_strength"] == res.signal_strength, name


def test_merit_dict_shape_is_shipit_form_in_both_ports() -> None:
    for cls, verdict in (
        (BridgeMeritVerdict, evaluate_bus_merit(SHAPES[2][1])),
        (
            MeritVerdict,
            MeritVerdict(MERIT_OWED, (MeritReason("code", "detail", True),)),
        ),
    ):
        payload: dict[str, Any] = verdict.as_dict()
        assert set(payload.keys()) == {"conclusion", "reasons"}, cls.__name__
