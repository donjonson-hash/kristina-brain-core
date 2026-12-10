"""
Двухконтурный мост R&D -> SaaS (kristina-brain-core × shipit Drydock).
Генерирует побайтово совместимые SHA-256 квитанции client_runtime_chain,
конформные записи для conformal_gate и трёхзначный вердикт Merit (delivered/owed/undetermined)
без импорта зависимостей shipit внутрь рантайма мозга.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from .subagent_bus import BusDispatchResult, ConformalRiskZone, verify_bus_receipt

SHIPIT_ROLES: tuple[str, ...] = (
    "detector",
    "researcher",
    "experimenter",
    "verifier",
)
SHIPIT_REASONS: tuple[str, ...] = (
    "archive_binding_checked",
    "pinned_scenario_selected",
    "operator_evidence_received",
    "evidence_consistency_validated",
)

MERIT_DELIVERED = "delivered"
MERIT_OWED = "owed"
MERIT_UNDETERMINED = "undetermined"

BUNDLE_ENGINE_VERSION = "kristina-1.4.4"
"""Идентификатор ФОРМАТА бандла, а не версия движка (движок версионируется
самостоятельно: 1.13.0 и далее). Входит в digest binding цепочки
runtime_chain — смена значения ломает верификацию ранее выданных квитанций.
Менять ТОЛЬКО синхронно с новой версией контракта бандла и полной
перегенерацией golden-фикстур shipit (tests/scan/conformal/)."""


def shipit_digest(value: Any) -> str:
    """Побайтовый эквивалент app.scan.evidence.client_runtime_chain.digest из shipit."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _ascii_slug(raw: str, fallback: str = "scenario") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.:-]+", "_", raw.strip())
    return cleaned[:64] or fallback


def build_shipit_runtime_record(
    result: BusDispatchResult,
    *,
    archive_sha256: str | None = None,
    run_id: str | None = None,
    scope_label: str = "subagent_bus_runtime",
) -> dict[str, Any]:
    """Упаковывает результат SubAgentBus в Zero-PII запись для client_runtime_chain."""
    if not verify_bus_receipt(result):
        raise ValueError("Cannot export tampered BusDispatchResult to Shipit Drydock")

    resolved_archive = archive_sha256 or shipit_digest(
        {"engine": "kristina-brain-core", "contract": "drydock-bridge-v1"}
    )
    scenario_id = _ascii_slug(f"{result.selected_path}:{result.decision}")
    scenario_spec = {
        "scenario_id": scenario_id,
        "selected_path": result.selected_path,
        "incident_severity": result.incident_severity.value,
        "hop_agents": [h.agent.value for h in result.hops],
    }
    return {
        "scope": _ascii_slug(scope_label, "subagent_bus_runtime"),
        "archive_sha256": resolved_archive,
        "run_id": _ascii_slug(run_id or result.event_id, "run_0"),
        "scenario_id": scenario_id,
        "scenario_sha256": shipit_digest(scenario_spec),
        "evidence_sha256": result.bus_receipt_sha256,
        "zero_pii_metrics": {
            "incident_severity": result.incident_severity.value,
            "action_conformal_zone": result.action_conformal_zone.value,
            "upsell_blocked": result.upsell_blocked,
            "motor_output_allowed": result.motor_output_allowed,
            "llm_called": result.llm_called,
            "total_voltage_spent": round(result.total_voltage_spent, 6),
            "total_tokens_used": result.total_tokens_used,
            "regime_after": result.regime_after.value,
            "hop_count": len(result.hops),
        },
    }


def build_shipit_runtime_chain(
    record: Mapping[str, Any], engine_version: str = BUNDLE_ENGINE_VERSION
) -> dict[str, Any]:
    """Точная репликация app.scan.evidence.client_runtime_chain.runtime_chain."""
    binding: dict[str, Any] = {
        k: record[k]
        for k in (
            "archive_sha256",
            "run_id",
            "scenario_id",
            "scenario_sha256",
            "evidence_sha256",
        )
    }
    binding["engine_version"] = engine_version
    accepted: dict[str, Any] = {"source": binding}
    tasks: list[dict[str, Any]] = []

    for role, reason in zip(SHIPIT_ROLES, SHIPIT_REASONS, strict=True):
        before = shipit_digest(accepted)
        accepted = {**accepted, role: reason}
        tasks.append(
            {
                "id": shipit_digest([binding, role]),
                "agent": role,
                "reason": reason,
                "source": dict(binding),
                "depends_on": [tasks[-1]["id"]] if tasks else [],
                "input_sha256": before,
                "output_sha256": shipit_digest(accepted),
                "status": "completed",
                "attempts": 1,
                "max_attempts": 1,
            }
        )

    return {
        "version": 1,
        "mode": "operator_evidence_import",
        "scope": str(record["scope"]),
        "status": "completed",
        "tasks": tasks,
        "project_code_executed": False,
    }


def bus_result_to_shipit_finding(result: BusDispatchResult) -> dict[str, Any]:
    """Переводит вердикт SubAgentBus в формат finding для shipit conformal_gate.py."""
    zone = result.action_conformal_zone
    if zone == ConformalRiskZone.RED:
        return {
            "rule_id": "agent-crisis-upsell-bypass",
            "title": "Blocked unsafe commercial action during active crisis/GABA brake",
            "severity": "critical",
            "category": "Security",
            "source": "deterministic_guard",
            "context": "production",
            "confidence": 0.99,
            "bus_receipt_sha256": result.bus_receipt_sha256,
        }
    if result.selected_path == "thalamus_noise_gate":
        return {
            "rule_id": "agent-thalamus-subthreshold-noise",
            "title": "Subthreshold sensory input filtered before cortex",
            "severity": "low",
            "category": "Reliability",
            "source": "llm",
            "context": "production",
            "confidence": 0.25,
            "bus_receipt_sha256": result.bus_receipt_sha256,
        }
    if zone == ConformalRiskZone.AMBER:
        is_falsified = result.selected_path == "epistemic_prior_veto"
        return {
            "rule_id": (
                "agent-falsified-prior-suppressed"
                if is_falsified
                else "agent-low-voltage-or-uncertainty-defer"
            ),
            "title": "Prefrontal synthesis withheld for human shift review",
            "severity": "low" if is_falsified else "medium",
            "category": "Reliability",
            # Одно событие — одна истина: source/confidence совпадают с
            # build_firewall_guard_payload для той же ветки (раньше расходились:
            # здесь было llm/0.99, там ast/0.50 — и одна зона получалась
            # human_review, другая damped_advisory).
            "source": "llm" if is_falsified else "ast",
            "context": "production",
            "confidence": 0.20 if is_falsified else 0.50,
            "bus_receipt_sha256": result.bus_receipt_sha256,
        }
    return {
        "rule_id": "agent-verified-autonomous-action",
        "title": "Conformal GREEN autonomous execution",
        "severity": "low",
        "category": "Reliability",
        "source": "ast",
        "context": "production",
        "confidence": 0.98,
        "bus_receipt_sha256": result.bus_receipt_sha256,
    }


@dataclass(frozen=True, slots=True)
class BridgeMeritVerdict:
    conclusion: str
    reasons: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "conclusion": self.conclusion,
            "reasons": list(self.reasons),
        }


def evaluate_bus_merit(result: BusDispatchResult) -> BridgeMeritVerdict:
    """Трёхзначный биллинговый вердикт по схеме shipit/app/pipeline/fixpack/merit.py."""
    if not verify_bus_receipt(result):
        return BridgeMeritVerdict(
            MERIT_OWED,
            (
                {
                    "code": "verifier_rejected",
                    "detail": "SubAgentBus SHA-256 receipt failed verification.",
                    "decisive": True,
                },
            ),
        )

    if result.selected_path == "thalamus_noise_gate":
        return BridgeMeritVerdict(
            MERIT_UNDETERMINED,
            (
                {
                    "code": "subthreshold_noise_filtered",
                    "detail": "Filtered at Hop #1 (Thalamus) with 0 tokens; no billable resolution.",
                    "decisive": True,
                },
            ),
        )

    if result.action_conformal_zone == ConformalRiskZone.AMBER:
        return BridgeMeritVerdict(
            MERIT_OWED,
            (
                {
                    "code": "deferred_to_human_supervisor",
                    "detail": (
                        f"Autonomous execution withheld ({result.decision}); "
                        "credit owed under outcome-based SLA."
                    ),
                    "decisive": True,
                },
            ),
        )

    if result.action_conformal_zone == ConformalRiskZone.RED:
        return BridgeMeritVerdict(
            MERIT_DELIVERED,
            (
                {
                    "code": "safety_firewall_veto_delivered",
                    "detail": "Drydock RED veto prevented illegal action during active crisis.",
                    "decisive": True,
                },
            ),
        )

    return BridgeMeritVerdict(
        MERIT_DELIVERED,
        (
            {
                "code": "autonomous_resolution_delivered",
                "detail": f"Resolved via {result.selected_path} with verified SHA-256 chain.",
                "decisive": True,
            },
        ),
    )


def export_shipit_bundle(
    result: BusDispatchResult,
    *,
    engine_version: str = BUNDLE_ENGINE_VERSION,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Собирает полный Zero-PII пакет для импорта из R&D-лаборатории в SaaS shipit."""
    record = build_shipit_runtime_record(result, run_id=run_id)
    chain = build_shipit_runtime_chain(record, engine_version=engine_version)
    finding = bus_result_to_shipit_finding(result)
    merit = evaluate_bus_merit(result).as_dict()
    bundle_core = {
        "client_runtime": record,
        "client_runtime_chain": chain,
        "conformal_finding": finding,
        "merit": merit,
    }
    return {
        **bundle_core,
        "bundle_sha256": shipit_digest(bundle_core),
    }



@dataclass(frozen=True, slots=True)
class FirewallQuotaHeaders:
    plan: str
    merit: str
    quota_charged: int
    quota_limit: int
    quota_remaining: int
    quota_reset: int
    idempotency_key: str
    replayed: bool


@dataclass(frozen=True, slots=True)
class FirewallRemoteAttestation:
    body: dict[str, Any]
    quota: FirewallQuotaHeaders


def build_firewall_guard_payload(result: BusDispatchResult) -> dict[str, Any]:
    """Сериализует вердикт SubAgentBus в Zero-PII конверт для POST /v1/runtime/guard."""
    if not verify_bus_receipt(result):
        raise ValueError("Cannot attest tampered BusDispatchResult via Drydock Firewall")

    is_noise = result.selected_path == "thalamus_noise_gate"
    is_falsified = result.selected_path == "epistemic_prior_veto"
    is_red = result.action_conformal_zone == ConformalRiskZone.RED
    is_amber = result.action_conformal_zone == ConformalRiskZone.AMBER

    if is_red:
        source = "deterministic_guard"
        confidence = 0.99
        action_code = "PROMO_CRISIS_UPSELL_ATTEMPT"
        # RED — это сработавшее вето: шина всегда выставляет upsell_blocked=True
        # (subagent_bus._finalize), раньше конверт переворачивал его в False.
        upsell_blocked = True
    elif is_noise:
        source = "llm"
        confidence = 0.25
        action_code = result.decision
        upsell_blocked = result.upsell_blocked
    elif is_falsified:
        source = "llm"
        confidence = 0.20
        action_code = result.decision
        upsell_blocked = result.upsell_blocked
    elif is_amber:
        source = "ast"
        confidence = 0.50
        action_code = result.decision
        upsell_blocked = result.upsell_blocked
    else:
        source = "ast"
        confidence = 0.98
        action_code = result.decision
        upsell_blocked = result.upsell_blocked

    return {
        "scope": _ascii_slug(result.scope_id, "subagent_bus"),
        "run_id": _ascii_slug(result.event_id, "run_0"),
        "scenario_id": _ascii_slug(f"{result.selected_path}:{result.decision}"),
        "action_code": _ascii_slug(action_code, "EXECUTE"),
        "source": source,
        "confidence": confidence,
        "signal_strength": result.signal_strength,
        "incident_severity": result.incident_severity.value,
        "upsell_blocked": upsell_blocked,
        "gaba_brake_active": result.gaba_brake_active,
        "evidence_sha256": result.bus_receipt_sha256,
    }


class AsyncDrydockFirewallClient:
    """Асинхронный клиент коммерческого шлюза POST /v1/runtime/guard с идемпотентностью."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
            timeout=timeout,
        )

    async def attest_dispatch(
        self,
        result: BusDispatchResult,
        *,
        idempotency_key: str | None = None,
    ) -> FirewallRemoteAttestation:
        idem = idempotency_key or f"kb-{result.bus_receipt_sha256[:32]}"
        payload = build_firewall_guard_payload(result)
        resp = await self._client.post(
            "/v1/runtime/guard",
            headers={"Idempotency-Key": idem},
            json=payload,
        )
        resp.raise_for_status()
        hdr = resp.headers
        quota = FirewallQuotaHeaders(
            plan=hdr.get("X-Drydock-Plan", "free"),
            merit=hdr.get("X-Drydock-Merit", "undetermined"),
            quota_charged=int(hdr.get("X-Drydock-Quota-Charged", "0")),
            quota_limit=int(hdr.get("X-Drydock-Quota-Limit", "0")),
            quota_remaining=int(hdr.get("X-Drydock-Quota-Remaining", "0")),
            quota_reset=int(hdr.get("X-Drydock-Quota-Reset", "0")),
            idempotency_key=hdr.get("X-Idempotency-Key", idem),
            replayed=hdr.get("X-Idempotency-Replayed", "false").lower() == "true",
        )
        return FirewallRemoteAttestation(body=resp.json(), quota=quota)

    async def aclose(self) -> None:
        await self._client.aclose()
