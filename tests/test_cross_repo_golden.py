"""Cross-repo golden CI: brain-core's shipit export must match the frozen corpus.

The corpus is a MIRROR of shipit's
tests/scan/conformal/agent_runtime_crc_golden_24.json (24 zero-PII cases).
Both repositories enforce the same bytes: shipit through its golden test
(zones, gate, chain), brain-core here (chain, finding export, corpus
integrity) — so a divergence in either exporter fails CI WITHOUT needing
the other repository checked out. When goldens are regenerated, update BOTH
copies in one synchronized change (MATHSPEC.md §15).

Reconstruction note: the corpus stores bundles (outputs), not the input
BusDispatchResult. Each record carries enough to rebuild a result whose
export must reproduce the stored bundle exactly: zone/selected_path from
the record, severity/regime/upsell/motor/llm from zero_pii_metrics, and
bus_receipt_sha256 from client_runtime.evidence_sha256.
"""

from __future__ import annotations

import json
from pathlib import Path

from kristina_brain.drydock_bridge import (
    build_shipit_runtime_chain,
    bus_result_to_shipit_finding,
    shipit_digest,
)
from kristina_brain.homeostasis import CognitiveRegime
from kristina_brain.subagent_bus import (
    BusDispatchResult,
    ConformalRiskZone,
    IncidentSeverity,
)

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "agent_runtime_crc_golden_24.json"
BUNDLE_CORE = ("client_runtime", "client_runtime_chain", "conformal_finding", "merit")

# Merit contract of the corpus (MATHSPEC §12.2): what each zone is billed as.
MERIT_BY_ZONE = {"green": "delivered", "amber": "owed", "red": "delivered"}


def _load_corpus() -> dict:
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    expected = payload.pop("golden_sha256")
    assert shipit_digest(payload) == expected, "corpus self-integrity broken"
    assert payload["count"] == 24 == len(payload["records"])
    return payload


def _replay(record: dict) -> BusDispatchResult:
    """Rebuild the BusDispatchResult whose export produced this golden bundle."""
    bundle = record["bundle"]
    rt = bundle["client_runtime"]
    m = rt["zero_pii_metrics"]
    return BusDispatchResult(
        scope_id="saas:golden",
        event_id=rt["run_id"],
        risk_zone=ConformalRiskZone(record["action_conformal_zone"]),
        incident_severity=IncidentSeverity(m["incident_severity"]),
        action_conformal_zone=ConformalRiskZone(record["action_conformal_zone"]),
        selected_path=record["selected_path"],
        decision="GOLDEN_REPLAY",
        upsell_blocked=bool(m["upsell_blocked"]),
        motor_output_allowed=bool(m["motor_output_allowed"]),
        llm_called=bool(m["llm_called"]),
        total_voltage_spent=float(m["total_voltage_spent"]),
        total_tokens_used=int(m["total_tokens_used"]),
        regime_after=CognitiveRegime(m["regime_after"]),
        response_text="",
        hops=(),
        bus_receipt_sha256=rt["evidence_sha256"],
    )


def test_corpus_matches_the_current_exporter() -> None:
    """Every golden bundle must be exactly what today's exporter emits."""
    payload = _load_corpus()
    for rec in payload["records"]:
        bundle = rec["bundle"]
        rt = bundle["client_runtime"]
        stored_chain = bundle["client_runtime_chain"]
        engine_version = stored_chain["tasks"][0]["source"]["engine_version"]

        # 1. Chain: byte-identical 4-step receipt chain.
        rebuilt_chain = build_shipit_runtime_chain(rt, engine_version=engine_version)
        assert rebuilt_chain == stored_chain, rec["selected_path"]

        # 2. Finding: the harmonized (source, confidence) contract holds for
        #    every branch (Phase A: one event, one truth).
        finding = bus_result_to_shipit_finding(_replay(rec))
        assert finding == bundle["conformal_finding"], rec["selected_path"]

        # 3. Merit conclusion follows the documented zone contract.
        assert bundle["merit"]["conclusion"] == MERIT_BY_ZONE[rec["action_conformal_zone"]]
        assert set(bundle["merit"].keys()) == {"conclusion", "reasons"}


def test_bundle_core_shape_and_zero_pii_canaries() -> None:
    raw = GOLDEN.read_text(encoding="utf-8")
    for canary in ("PASS_SE_99887766", "+467", "vip.guest.canary", "CARD_4111"):
        assert canary not in raw
    payload = _load_corpus()
    for rec in payload["records"]:
        assert set(rec["bundle"].keys()) == set(BUNDLE_CORE) | {"bundle_sha256"}
        assert rec["bundle"]["client_runtime_chain"]["project_code_executed"] is False
