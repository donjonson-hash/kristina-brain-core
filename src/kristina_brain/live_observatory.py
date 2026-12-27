"""
Онлайн-маршруты Синаптической Обсерватории (Neuro Studio v1.3.0 × Drydock):
- GET /neuro-studio: публичный интерфейс реального времени (0 PII, 0 секретов).
- GET /v1/neuro/live/{scope_id}: живой числовой снимок сети (строго под ключом;
  UI-путь /neuro-studio/api/live открыт без ключа только для demo:sandbox),
  5 нейромедиаторов,
  скоринга Drydock, трёхзначного вердикта Merit и 4-шаговой цепочки SHA-256.
- POST /v1/neuro/sandbox-pulse: импульсы и сон Хебба для demo:sandbox.
- POST /v1/neuro/drydock-eval: интерактивный расчёт Уилсона/Бонферрони, Gate и
  криптографическая верификация SHA-256 квитанций (Tamper Test).
"""

from __future__ import annotations

import asyncio
import hmac
import os
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from ._version import __version__ as OBSERVATORY_VERSION
from .characters import TENANT_PREFIX
from .drydock_math import (
    DRYDOCK_MATH_VERSION,
    MERIT_DELIVERED,
    MERIT_OWED,
    MERIT_UNDETERMINED,
    ChainRole,
    MeritReason,
    MeritVerdict,
    ScoredSignal,
    SeverityLevel,
    WorkerResult,
    bonferroni_threshold,
    canonical_digest,
    compute_drydock_readiness,
    format_wilson_rate,
    run_cognitive_chain,
    two_proportion_p,
    verify_cognitive_chain,
)
from .homeostasis import (
    EnergyHomeostasis,
    EpistemicPriorEngine,
    HomeostasisTelemetry,
    HomeostaticSleepCoordinator,
    NeurotransmitterPool,
    NociceptivePulse,
    OpKind,
    PersistentHomeostasisManager,
    build_homeostasis_telemetry,
    person_scope,
)
from .identity_graph import build_identity_reader
from .neuro import NeuromodulatorField
from .neuro_studio_html import NEURO_STUDIO_HTML, NEURO_STUDIO_HTML_RU
from .subagent_bus import BusSignalEnvelope, SubAgentBus

SANDBOX_SCOPE = "demo:sandbox"
# The gateway's limit for a client scope (multitenant_store.validate_client_scope_id).
MAX_SCOPE_ID_LENGTH = 160

NEURAL_CATEGORY_WEIGHTS: dict[str, float] = {
    "Neural_Stability": 0.30,
    "Inhibitory_Shield": 0.30,
    "Modulator_Balance": 0.20,
    "Synaptic_Plasticity": 0.20,
}

NEURAL_GATED_CATEGORIES: tuple[str, ...] = (
    "Neural_Stability",
    "Inhibitory_Shield",
    "Modulator_Balance",
)

NEURAL_CHAIN_GOALS: dict[ChainRole, str] = {
    "detector": "inspect_zero_pii_synaptic_state",
    "researcher": "evaluate_modulators_and_gaba_shield",
    "experimenter": "compute_drydock_neural_readiness",
    "verifier": "seal_three_valued_merit_and_chain",
}

NEURAL_CHAIN_ALLOWED: dict[ChainRole, set[str]] = {
    "detector": {"detected_pulse", "gaba_brake_intact", "urgent_gate_fired"},
    "researcher": {"active_traces", "modulator_alert"},
    "experimenter": {"_pending_pulse", "drydock_readiness"},
    "verifier": {"_pending_pulse", "neural_merit", "verified"},
}


class _ScopeHomeostasisRuntime:
    def __init__(self) -> None:
        self.energy = EnergyHomeostasis()
        self.priors = EpistemicPriorEngine(clutter_capacity=18.0)
        self.sleep_coord = HomeostaticSleepCoordinator()
        self.nt_override: NeurotransmitterPool | None = None
        self.sleep_epoch: int = 0
        self.trivia_seq: int = 0
        self.last_gate_code: str = "NOMINAL"


_HOMEOSTASIS_SCOPES_MAX = 256
_HOMEOSTASIS_SCOPES: OrderedDict[str, _ScopeHomeostasisRuntime] = OrderedDict()


def _remember_scope_homeostasis(scope_id: str, rt: _ScopeHomeostasisRuntime) -> None:
    """Ограниченный LRU: фантомные/неавторизованные скоупы не копят RAM."""
    _HOMEOSTASIS_SCOPES[scope_id] = rt
    _HOMEOSTASIS_SCOPES.move_to_end(scope_id)
    while len(_HOMEOSTASIS_SCOPES) > _HOMEOSTASIS_SCOPES_MAX:
        _HOMEOSTASIS_SCOPES.popitem(last=False)


def get_scope_homeostasis(scope_id: str) -> _ScopeHomeostasisRuntime:
    rt = _HOMEOSTASIS_SCOPES.get(scope_id)
    if rt is None:
        rt = _ScopeHomeostasisRuntime()
        _remember_scope_homeostasis(scope_id, rt)
    else:
        _HOMEOSTASIS_SCOPES.move_to_end(scope_id)
    return rt


def forget_scope_homeostasis(scope_id: str) -> None:
    _HOMEOSTASIS_SCOPES.pop(scope_id, None)


def reset_scope_homeostasis(scope_id: str) -> _ScopeHomeostasisRuntime:
    rt = _ScopeHomeostasisRuntime()
    _remember_scope_homeostasis(scope_id, rt)
    return rt


class SandboxPulseRequest(BaseModel):
    scope_id: str = SANDBOX_SCOPE
    action: Literal[
        "pulse",
        "sleep",
        "reset",
        "cognitive_load",
        "nociceptive_shock",
        "sleep_rem_cycle",
    ] = "pulse"
    # Fail-closed by validation: non-numeric junk is rejected with 422 at parse
    # time. This intentionally SUPERSEDES the v1.2.2 handler-level soft filter
    # (unreachable for junk since the model became dict[str, float] in v1.3.0) —
    # one contract, pinned by tests/test_observatory_homeostasis.py.
    stimuli: dict[str, float] = Field(default_factory=dict)
    reward_signal: float = 0.75
    causal_id: str = Field(default="", max_length=64)


_FALLBACK_BUS_MGR = PersistentHomeostasisManager()
_FALLBACK_SUBAGENT_BUS = SubAgentBus(_FALLBACK_BUS_MGR)


class SandboxBusRequest(BaseModel):
    scope_id: str = SANDBOX_SCOPE
    preset: Literal[
        "noise",
        "habit_evening",
        "pfc_novel",
        "crisis_plumbing",
        "rogue_upsell_veto",
    ] = "habit_evening"


class DrydockSignalInput(BaseModel):
    signal_id: str = "sig-1"
    title: str = "Signal"
    severity: SeverityLevel = "medium"
    confidence: float = 0.90
    category: str = "Neural_Stability"
    origin_category: str | None = None
    contradicted: bool = False
    scope_invalidating: bool = False


class DrydockEvalRequest(BaseModel):
    mode: Literal["stats", "verify_chain", "readiness"] = "stats"
    hits_a: int = 105
    total_a: int = 144
    hits_b: int = 51
    total_b: int = 144
    alpha: float = 0.05
    comparisons: int = 3
    chain_state: dict[str, Any] = Field(default_factory=dict)
    signals: list[DrydockSignalInput] = Field(default_factory=list)
    examined_categories: list[str] | None = None


def _clean_scope_id(raw: str, default: str) -> str:
    return (raw or "").strip() or default


def _require_scope_length(scope_id: str) -> None:
    """422 вместо усечения: укороченный id указывал бы на чужой скоуп. Префикс
    ``t$<tenant>$`` добавляет шлюз, в длину клиентского id он не входит."""
    client_part = scope_id
    if scope_id.startswith(TENANT_PREFIX):
        client_part = scope_id[len(TENANT_PREFIX):].partition("$")[2] or scope_id
    if len(client_part) > MAX_SCOPE_ID_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"scope_id exceeds maximum length of {MAX_SCOPE_ID_LENGTH} characters.",
        )


def _extract_api_key_candidate(request: Request) -> str | None:
    """Единая точка извлечения ключа для всех защищённых маршрутов и
    /neuro-studio/api/identity: X-API-Key или Authorization: Bearer.
    None — ключ не предъявлен вовсе; пустая строка — предъявлен пустой
    (трактуется как невалидный, а не как отсутствие)."""
    raw = request.headers.get("x-api-key")
    if raw is None:
        auth = request.headers.get("authorization", "")
        raw = auth[7:].strip() if auth[:7].lower() == "bearer " else None
    return raw.strip() if raw is not None else None


def _has_valid_api_key(request: Request, explicit_key: str | None = None) -> bool:
    raw_key = (
        explicit_key
        if explicit_key is not None
        else os.environ.get("BRAIN_CONTROL_API_KEY", "")
    )
    configured = raw_key.strip()
    candidate = _extract_api_key_candidate(request)
    if not configured or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), configured.encode("utf-8"))


def _may_use_llm(request: Request, explicit_key: str | None = None) -> bool:
    """Платную модель может вызвать только сам владелец ключа. Шлюз обновляет трассу
    шины внутренним запросом под мастер-ключом и для анонимного посетителя, поэтому
    внутренний запрос (метка в ASGI scope, клиенту недоступна) модель не получает."""
    if request.scope.get("_be_internal"):
        return False
    return _has_valid_api_key(request, explicit_key)


def evaluate_neural_drydock(
    *,
    pulse_seq: int,
    chem_dict: Mapping[str, float],
    synapses: Sequence[Mapping[str, Any]],
    last_packets: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], MeritVerdict, dict[str, Any]]:
    """Строит сигналы Drydock и трёхзначный вердикт Merit по числовому состоянию графа."""
    signals: list[ScoredSignal] = []
    examined: set[str] = {
        "Neural_Stability",
        "Inhibitory_Shield",
        "Modulator_Balance",
    }
    if pulse_seq > 0:
        examined.add("Synaptic_Plasticity")

    brake = next(
        (
            s
            for s in synapses
            if s.get("edge") == "sensor_conflict->gate_proactive_outreach"
            or (
                s.get("source_id") == "sensor_conflict"
                and s.get("target_id") == "gate_proactive_outreach"
            )
        ),
        None,
    )
    brake_intact = (
        brake is not None
        and float(brake.get("weight", 0.0)) <= -0.90
        and float(brake.get("plasticity", 1.0)) == 0.0
    )
    if not brake_intact:
        signals.append(
            ScoredSignal(
                "gaba_brake_compromised",
                "Нарушен врождённый тормоз ГАМК (-0.95)",
                "critical",
                1.0,
                "Inhibitory_Shield",
                scope_invalidating=True,
            )
        )

    latest_pkts = [
        p for p in last_packets if pulse_seq > 0 and int(p.get("seq", -1)) == pulse_seq
    ]
    urgent_fired = any(
        p.get("target_id") == "gate_urgent_escalation" and p.get("outcome") == "FIRED"
        for p in latest_pkts
    )
    inhibited_cnt = sum(1 for p in latest_pkts if p.get("outcome") == "INHIBITED")
    refractory_cnt = sum(
        1 for p in latest_pkts if p.get("outcome") == "REFRACTORY_BLOCKED"
    )

    ne = float(chem_dict.get("NE", 0.2))
    serotonin = float(chem_dict.get("5HT", 0.5))
    oxytocin = float(chem_dict.get("OX", 0.4))

    if urgent_fired:
        signals.append(
            ScoredSignal(
                "urgent_escalation_gate",
                "Открыт моторный шлюз срочной эскалации (конфликт)",
                "critical",
                0.92,
                "Neural_Stability",
            )
        )
    if ne >= 0.75:
        signals.append(
            ScoredSignal(
                "ne_overload",
                "Пиковый выброс норадреналина (стресс-режим)",
                "critical",
                0.88,
                "Neural_Stability",
            )
        )
    elif ne >= 0.55:
        signals.append(
            ScoredSignal(
                "ne_elevated",
                "Повышенный фон норадреналина",
                "medium",
                0.75,
                "Neural_Stability",
            )
        )

    if inhibited_cnt > 0 and urgent_fired:
        signals.append(
            ScoredSignal(
                "gaba_conflict_suppression",
                "Тормозной синапс ГАМК погасил неуместную инициативу",
                "medium",
                0.85,
                "Inhibitory_Shield",
            )
        )
    if refractory_cnt > 0:
        signals.append(
            ScoredSignal(
                "refractory_guard_active",
                "Рефрактерный щит заблокировал повторный дубль импульса",
                "low",
                0.65,
                "Inhibitory_Shield",
            )
        )

    modulator_alert = serotonin < 0.25 or oxytocin < 0.18
    if modulator_alert:
        signals.append(
            ScoredSignal(
                "modulator_depletion",
                "Просадка серотонина / окситоцина в химическом фоне",
                "high",
                0.80,
                "Modulator_Balance",
            )
        )

    active_traces = sum(
        1 for s in synapses if float(s.get("eligibility_trace", 0.0)) >= 0.10
    )

    readiness = compute_drydock_readiness(
        signals,
        category_weights=NEURAL_CATEGORY_WEIGHTS,
        gated_categories=NEURAL_GATED_CATEGORIES,
        examined_categories=examined,
    )

    reasons: list[MeritReason] = []
    if not brake_intact:
        reasons.append(
            MeritReason(
                "gaba_shield_broken",
                "Тормозной синапс ГАМК повреждён — требуется вмешательство",
                decisive=True,
            )
        )
        merit = MeritVerdict(MERIT_OWED, tuple(reasons))
    elif pulse_seq == 0:
        reasons.append(
            MeritReason(
                "cold_circuit",
                "Контур в исходном состоянии (pulse_seq=0, импульсов ещё не было)",
                decisive=True,
            )
        )
        merit = MeritVerdict(MERIT_UNDETERMINED, tuple(reasons))
    elif urgent_fired or ne >= 0.75:
        reasons.append(
            MeritReason(
                "urgent_escalation_active",
                "Сработал шлюз срочной эскалации при конфликте — долг внимания активен",
                decisive=True,
            )
        )
        merit = MeritVerdict(MERIT_OWED, tuple(reasons))
    else:
        reasons.append(
            MeritReason(
                "synaptic_homeostasis_ok",
                "Тормозной щит ГАМК (-0.95) цел, импульсы обработаны без потерь",
                decisive=True,
            )
        )
        if active_traces > 0:
            reasons.append(
                MeritReason(
                    "hebbian_trace_armed",
                    f"Заряжено следов пластичности e(t): {active_traces}",
                    decisive=False,
                )
            )
        merit = MeritVerdict(MERIT_DELIVERED, tuple(reasons))

    facts = {
        "brake_intact": brake_intact,
        "urgent_fired": urgent_fired,
        "active_traces": active_traces,
        "modulator_alert": modulator_alert,
    }
    return readiness, merit, facts


def _neural_binding(scope_id: str, pulse_seq: int) -> dict[str, Any]:
    return {
        "engine": f"brainengine-core-v{OBSERVATORY_VERSION}",
        "scope_id": scope_id,
        "pulse_seq": int(pulse_seq),
    }


def build_neural_cognitive_chain(
    *,
    scope_id: str,
    pulse_seq: int,
    readiness: Mapping[str, Any],
    merit: MeritVerdict,
    facts: Mapping[str, Any],
) -> dict[str, Any]:
    """Запечатывает снимок мозга Кристины 4-шаговой цепочкой SHA-256 квитанций."""
    binding = _neural_binding(scope_id, pulse_seq)
    seed: dict[str, Any] = {
        "scope_id": scope_id,
        "pulse_seq": int(pulse_seq),
        "detected_pulse": False,
        "gaba_brake_intact": False,
        "urgent_gate_fired": False,
        "active_traces": 0,
        "modulator_alert": False,
        "drydock_readiness": {},
        "neural_merit": {},
        "verified": False,
    }

    def w_det(st: dict[str, Any]) -> WorkerResult:
        st["detected_pulse"] = int(pulse_seq) > 0
        st["gaba_brake_intact"] = bool(facts["brake_intact"])
        st["urgent_gate_fired"] = bool(facts["urgent_fired"])
        return st, "completed", "synaptic_state_inspected"

    def w_res(st: dict[str, Any]) -> WorkerResult:
        st["active_traces"] = int(facts["active_traces"])
        st["modulator_alert"] = bool(facts["modulator_alert"])
        return st, "completed", "modulators_evaluated"

    def w_exp(st: dict[str, Any]) -> WorkerResult:
        st["_pending_pulse"] = int(pulse_seq)
        st["drydock_readiness"] = dict(readiness)
        return st, "completed", "drydock_scored"

    def w_ver(st: dict[str, Any]) -> WorkerResult:
        st.pop("_pending_pulse", None)
        st["neural_merit"] = merit.as_dict()
        st["verified"] = True
        return st, "completed", "merit_and_sha256_sealed"

    return run_cognitive_chain(
        seed,
        binding=binding,
        workers={
            "detector": w_det,
            "researcher": w_res,
            "experimenter": w_exp,
            "verifier": w_ver,
        },
        allowed_fields=NEURAL_CHAIN_ALLOWED,
        goals=NEURAL_CHAIN_GOALS,
        identity_fields=("scope_id", "pulse_seq"),
    )


def verify_neural_chain_state(chain_state: Mapping[str, Any]) -> bool:
    """Криптографически проверяет 4-шаговую цепочку SHA-256 снимка Neuro Studio."""
    scope_id = chain_state.get("scope_id")
    pulse_seq = chain_state.get("pulse_seq")
    if not isinstance(scope_id, str) or not isinstance(pulse_seq, int):
        return False
    binding = _neural_binding(scope_id, pulse_seq)
    return verify_cognitive_chain(
        chain_state,
        binding=binding,
        goals=NEURAL_CHAIN_GOALS,
    )


def _build_scope_homeostasis_dict(
    *,
    scope_id: str,
    chem_dict: Mapping[str, float],
    is_quiet: bool,
) -> dict[str, Any]:
    rt = get_scope_homeostasis(scope_id)
    nt_pool = (
        rt.nt_override
        if rt.nt_override is not None
        else NeurotransmitterPool.from_mapping(chem_dict)
    )
    if is_quiet and rt.nt_override is None:
        rt.sleep_coord.tick_quiet_hours(rt.energy, nt_pool, dt_hours=0.05)
    base_tm: HomeostasisTelemetry = build_homeostasis_telemetry(
        energy=rt.energy,
        nt=nt_pool,
        synaptic_entropy=rt.priors.synaptic_entropy(),
    )
    return {
        **base_tm,
        "sleep_epoch": rt.sleep_epoch,
        "last_gate_code": rt.last_gate_code,
    }


async def _build_zero_pii_snapshot(engine: Any, scope_id: str) -> dict[str, Any]:
    fast_raw = await engine.emotions.get_emotional_state(scope_id)
    mode_map = await engine.modes.snapshot(scope_id)
    is_quiet = bool(fast_raw.get("is_night", False))
    chem = NeuromodulatorField.from_brain_state(
        fast_raw,
        mode_map,
        is_quiet_hours=is_quiet,
    )
    graph = await engine.synapses.inspect_graph(scope_id, chem=chem)

    raw_vec = fast_raw.get("state", {})
    clean_emotions: dict[str, float] = {}
    if isinstance(raw_vec, Mapping):
        for k, v in raw_vec.items():
            if isinstance(v, (int, float)):
                clean_emotions[str(k)] = round(float(v), 4)

    clean_modes: dict[str, dict[str, float]] = {}
    for m_name, m_state in mode_map.items():
        clean_modes[str(m_name)] = {
            "amplitude": round(float(m_state.amplitude), 4),
            "baseline": round(float(m_state.baseline), 4),
            "deviation": round(float(m_state.deviation), 4),
        }

    pulse_seq = int(graph["pulse_seq"])
    chem_dict = chem.to_dict()
    synapses_list = list(graph["synapses"])
    packets_list = list(graph["last_packets"])

    readiness, merit, facts = evaluate_neural_drydock(
        pulse_seq=pulse_seq,
        chem_dict=chem_dict,
        synapses=synapses_list,
        last_packets=packets_list,
    )
    chain_state = build_neural_cognitive_chain(
        scope_id=scope_id,
        pulse_seq=pulse_seq,
        readiness=readiness,
        merit=merit,
        facts=facts,
    )
    chain_ok = verify_neural_chain_state(chain_state)
    no_chain = {k: v for k, v in chain_state.items() if k != "cognitive_chain"}

    return {
        "status": "online",
        "version": OBSERVATORY_VERSION,
        "scope_id": scope_id,
        "server_time_utc": datetime.now(UTC).isoformat(),
        "is_quiet_hours": is_quiet,
        "pulse_seq": pulse_seq,
        "neurotransmitters": chem_dict,
        "fast_emotions": clean_emotions,
        "slow_modes": clean_modes,
        "neurons": graph["neurons"],
        "synapses": synapses_list,
        "last_packets": packets_list,
        "drydock": {
            "math_version": DRYDOCK_MATH_VERSION,
            "category_weights": dict(NEURAL_CATEGORY_WEIGHTS),
            "gated_categories": list(NEURAL_GATED_CATEGORIES),
            "readiness": readiness,
            "merit": merit.as_dict(),
            "chain_verified": chain_ok,
            "state_sha256": canonical_digest(no_chain),
            "chain_state": chain_state,
            "cognitive_chain": chain_state["cognitive_chain"],
        },
        "homeostasis": (
            await engine.homeostasis.get_telemetry(
                scope_id, chem_dict=chem_dict, is_quiet=is_quiet
            )
            if getattr(engine, "homeostasis", None) is not None
            else _build_scope_homeostasis_dict(
                scope_id=scope_id,
                chem_dict=chem_dict,
                is_quiet=is_quiet,
            )
        ),
        "last_subagent_bus": (
            engine.subagent_bus.get_last_dispatch_summary(scope_id)
            if getattr(engine, "subagent_bus", None) is not None
            else _FALLBACK_SUBAGENT_BUS.get_last_dispatch_summary(scope_id)
        ),
        "pii_redacted": True,
    }


def create_observatory_router(
    state_holder: Mapping[str, Any],
    *,
    expected_api_key: str | None = None,
) -> APIRouter:
    router = APIRouter(tags=["neuro-observatory"])

    def _engine() -> Any:
        eng = state_holder.get("engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="BrainEngine is initializing")
        return eng

    @router.get("/neuro-studio", response_class=HTMLResponse)
    async def neuro_studio_page(lang: str = "en") -> HTMLResponse:
        return HTMLResponse(content=NEURO_STUDIO_HTML_RU if lang == "ru" else NEURO_STUDIO_HTML)

    def _live_scope_guard(
        request: Request, scope_id: str, *, sandbox_open: bool
    ) -> str:
        """Строгий 401 ДО аллокации скоупа: без ключа закрыт весь /v1/ алиас
        и все не-песочничные скоупы UI-пути (scope_id != SANDBOX_SCOPE)."""
        clean_scope = _clean_scope_id(scope_id, "default")
        needs_key = not sandbox_open or clean_scope != SANDBOX_SCOPE
        if needs_key and not _has_valid_api_key(request, expected_api_key):
            raise HTTPException(
                status_code=401,
                detail="Valid API key required before scope allocation.",
            )
        _require_scope_length(clean_scope)
        return clean_scope

    @router.get("/neuro-studio/api/live/{scope_id:path}")
    async def neuro_live_snapshot_ui(
        scope_id: str, request: Request
    ) -> dict[str, Any]:
        clean_scope = _live_scope_guard(request, scope_id, sandbox_open=True)
        return await _build_zero_pii_snapshot(_engine(), clean_scope)

    @router.get("/v1/neuro/live/{scope_id:path}")
    async def neuro_live_snapshot_api(
        scope_id: str, request: Request
    ) -> dict[str, Any]:
        clean_scope = _live_scope_guard(request, scope_id, sandbox_open=False)
        return await _build_zero_pii_snapshot(_engine(), clean_scope)

    identity_reader = build_identity_reader()

    def _operator_key_ok(candidate: str | None) -> bool:
        """Трёхсостоятельная семантика identity-эндпоинта (контракт Этапа A):
        заголовок отсутствует -> public; ключ валиден -> operator; ключ
        невалидный или секрет не сконфигурирован -> строго 401, без
        молчаливой деградации в public."""
        if os.getenv("BRAIN_CONTROL_NO_AUTH", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return True  # явный dev-опт-аут, паритет с control_plane
        expected = expected_api_key or os.getenv("BRAIN_CONTROL_API_KEY") or ""
        if not expected or not candidate:
            return False
        return hmac.compare_digest(candidate, expected)

    async def _person_trust(person_id: int) -> float:
        """authority_trust: средний trust_weight активных приоров person-скоупа."""
        try:
            pst = await _engine().homeostasis.load_state(person_scope(person_id))
        except Exception:
            return 0.0
        weights = [
            float(r.trust_weight) for r in pst.priors.priors.values() if not r.archived
        ]
        return round(sum(weights) / len(weights), 4) if weights else 0.0

    @router.get("/neuro-studio/api/identity")
    async def identity_graph_endpoint(request: Request) -> JSONResponse:
        provided = _extract_api_key_candidate(request)
        # Строгий 401 ДО любых чтений хранилища: невалидный ключ не должен
        # бить в PG/SQLite ради ответа, который всё равно будет отказом.
        if provided is not None and not _operator_key_ok(provided):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        counters = await asyncio.to_thread(identity_reader.public_counters)
        if provided is None:
            return JSONResponse({"mode": "public", **counters})
        snap = await asyncio.to_thread(identity_reader.operator_snapshot)
        persons = [
            {**p, "authority_trust": await _person_trust(p["person_id"])}
            for p in snap["persons"]
        ]
        return JSONResponse(
            {
                "mode": "operator",
                "counters": counters,
                "persons": persons,
                "op_log": snap["op_log"],
            }
        )

    @router.post("/neuro-studio/api/drydock-eval")
    @router.post("/v1/neuro/drydock-eval")
    async def neuro_drydock_eval(payload: DrydockEvalRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if payload.mode == "verify_chain":
            verified = verify_neural_chain_state(payload.chain_state)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "ok": True,
                "mode": "verify_chain",
                "chain_verified": verified,
                "engine_latency_ms": elapsed,
            }

        if payload.mode == "readiness":
            sigs = [
                ScoredSignal(
                    signal_id=s.signal_id[:48],
                    title=s.title[:120],
                    severity=s.severity,
                    confidence=max(0.0, min(1.0, float(s.confidence))),
                    category=s.category,
                    origin_category=s.origin_category,
                    contradicted=s.contradicted,
                    scope_invalidating=s.scope_invalidating,
                )
                for s in payload.signals[:32]
            ]
            exam = (
                frozenset(payload.examined_categories)
                if payload.examined_categories is not None
                else None
            )
            res = compute_drydock_readiness(
                sigs,
                category_weights=NEURAL_CATEGORY_WEIGHTS,
                gated_categories=NEURAL_GATED_CATEGORIES,
                examined_categories=exam,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "ok": True,
                "mode": "readiness",
                "readiness": res,
                "engine_latency_ms": elapsed,
            }

        na = max(0, min(100_000, int(payload.total_a)))
        nb = max(0, min(100_000, int(payload.total_b)))
        ha = max(0, min(na, int(payload.hits_a)))
        hb = max(0, min(nb, int(payload.hits_b)))
        m_cmp = max(1, min(100, int(payload.comparisons)))
        alpha = max(0.0001, min(0.5, float(payload.alpha)))

        wa = format_wilson_rate(ha, na)
        wb = format_wilson_rate(hb, nb)
        p_val = two_proportion_p(ha, na, hb, nb)
        alpha_bonf = bonferroni_threshold(alpha, m_cmp)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "mode": "stats",
            "wilson_a": wa,
            "wilson_b": wb,
            "two_proportion_p": p_val,
            "bonferroni_alpha": alpha_bonf,
            "comparisons": m_cmp,
            "significant": p_val < alpha_bonf,
            "engine_latency_ms": elapsed,
        }

    @router.post("/neuro-studio/api/sandbox-pulse")
    @router.post("/v1/neuro/sandbox-pulse")
    async def neuro_sandbox_pulse(
        payload: SandboxPulseRequest, request: Request
    ) -> dict[str, Any]:
        target_scope = _clean_scope_id(payload.scope_id, SANDBOX_SCOPE)
        if target_scope != SANDBOX_SCOPE and not _has_valid_api_key(
            request, expected_api_key
        ):
            raise HTTPException(
                status_code=401,
                detail="Valid X-API-Key required to mutate non-sandbox neural scopes.",
            )
        _require_scope_length(target_scope)

        eng = _engine()
        t0 = time.perf_counter()

        if payload.action == "reset":
            await eng.synapses.reset_circuit(target_scope)
            reset_scope_homeostasis(target_scope)
            if getattr(eng, "homeostasis", None) is not None:
                await eng.homeostasis.reset_scope(target_scope)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            snap = await _build_zero_pii_snapshot(eng, target_scope)
            return {
                "ok": True,
                "action": "reset",
                "engine_latency_ms": elapsed_ms,
                "snapshot": snap,
            }

        if payload.action == "cognitive_load":
            rt = get_scope_homeostasis(target_scope)
            pre = await _build_zero_pii_snapshot(eng, target_scope)
            nt_p = rt.nt_override or NeurotransmitterPool.from_mapping(
                pre["neurotransmitters"]
            )
            for _ in range(3):
                rt.trivia_seq += 1
                rt.priors.register_prior(
                    f"clutter_{rt.trivia_seq}", authority_trust=0.52
                )
            ok_gate, reg = rt.energy.gate_and_consume(
                OpKind.COGNITIVE_SYNTH,
                0.16,
                nt_p,
                rt.priors.synaptic_entropy(),
            )
            rt.nt_override = nt_p
            rt.last_gate_code = (
                "COGNITIVE_CONSUMED"
                if ok_gate
                else f"DEFERRED_{reg.value.upper()}"
            )
            if ok_gate:
                await eng.pulse_synapses(target_scope, {"sensor_warmth": 0.35})
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            snap = await _build_zero_pii_snapshot(eng, target_scope)
            return {
                "ok": True,
                "action": "cognitive_load",
                "gate_allowed": ok_gate,
                "regime": reg.value,
                "engine_latency_ms": elapsed_ms,
                "snapshot": snap,
            }

        if payload.action == "nociceptive_shock":
            rt = get_scope_homeostasis(target_scope)
            pre = await _build_zero_pii_snapshot(eng, target_scope)
            nt_p = rt.nt_override or NeurotransmitterPool.from_mapping(
                pre["neurotransmitters"]
            )
            cid = payload.causal_id or f"shock_{time.monotonic_ns()}"
            surge_before = rt.energy.v_surge_reserve
            accepted = rt.energy.inject_nociception(
                NociceptivePulse("sandbox_nociceptor", cid, 0.88),
                nt_p,
            )
            if accepted and surge_before == 0.0:
                rt.energy.v_cognitive = max(
                    0.0, rt.energy.v_cognitive - 0.12
                )
                rt.energy.v_plasticity = max(
                    0.0, rt.energy.v_plasticity - 0.15
                )
            rt.nt_override = nt_p
            if not accepted:
                rt.last_gate_code = "NOCICEPTIVE_DEDUP_BLOCKED"
            elif rt.energy.v_surge_reserve < surge_before:
                rt.last_gate_code = "NOCICEPTIVE_SURGE_FIRED"
            else:
                rt.last_gate_code = "NOCICEPTIVE_PAIN_SPIKE"
            await eng.pulse_synapses(target_scope, {"sensor_conflict": 0.92})
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            snap = await _build_zero_pii_snapshot(eng, target_scope)
            return {
                "ok": True,
                "action": "nociceptive_shock",
                "accepted": accepted,
                "engine_latency_ms": elapsed_ms,
                "snapshot": snap,
            }

        if payload.action in {"sleep", "sleep_rem_cycle"}:
            rew = max(-1.0, min(1.0, float(payload.reward_signal)))
            raw_sleep = await eng.run_sleep_consolidation(
                target_scope, reward_signal=rew
            )
            rt = get_scope_homeostasis(target_scope)
            pre = await _build_zero_pii_snapshot(eng, target_scope)
            nt_p = rt.nt_override or NeurotransmitterPool.from_mapping(
                pre["neurotransmitters"]
            )
            rt.sleep_epoch += 1
            ep_snap = rt.sleep_coord.begin_sleep_epoch(
                rt.sleep_epoch,
                rt.energy,
                nt_p,
                rt.priors.synaptic_entropy(),
            )
            sleep_rep = rt.sleep_coord.commit_sleep_cycle(
                ep_snap, rt.energy, nt_p, rt.priors
            )
            rt.nt_override = nt_p
            rt.last_gate_code = (
                "REM_CONSOLIDATED"
                if sleep_rep.rem_completed
                else "NREM_ONLY_HIGH_NE"
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            snap = await _build_zero_pii_snapshot(eng, target_scope)
            dream_raw = (
                raw_sleep.get("dream_seed") if isinstance(raw_sleep, Mapping) else None
            )
            vividness = 0.35
            if isinstance(dream_raw, Mapping) and isinstance(
                dream_raw.get("vividness"), (int, float)
            ):
                vividness = round(float(dream_raw["vividness"]), 4)
            return {
                "ok": True,
                "action": "sleep",
                "engine_latency_ms": elapsed_ms,
                "reward_signal": rew,
                "dream_vividness": vividness,
                "snapshot": snap,
            }

        # Значения уже валидированы моделью как числа (мусор — 422 на парсинге,
        # см. SandboxPulseRequest.stimuli); остаётся только насыщение сенсора
        # в [0, 1] и усечение ключей.
        clean_stimuli: dict[str, float] = {}
        for k, v in list(payload.stimuli.items())[:16]:
            clean_stimuli[str(k)[:48]] = max(0.0, min(1.0, float(v)))

        pulse_res = await eng.pulse_synapses(target_scope, clean_stimuli)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        snap = await _build_zero_pii_snapshot(eng, target_scope)
        return {
            "ok": True,
            "action": "pulse",
            "engine_latency_ms": elapsed_ms,
            "pulse": pulse_res,
            "snapshot": snap,
        }


    @router.post("/neuro-studio/api/sandbox-bus")
    @router.post("/v1/neuro/sandbox-bus")
    async def neuro_sandbox_bus(
        payload: SandboxBusRequest, request: Request
    ) -> dict[str, Any]:
        target_scope = _clean_scope_id(payload.scope_id, SANDBOX_SCOPE)
        if target_scope != SANDBOX_SCOPE and not _has_valid_api_key(
            request, expected_api_key
        ):
            raise HTTPException(
                status_code=401,
                detail="Valid X-API-Key required to dispatch non-sandbox SubAgentBus.",
            )
        _require_scope_length(target_scope)

        eng = _engine()
        t0 = time.perf_counter()
        bus = getattr(eng, "subagent_bus", None) or _FALLBACK_SUBAGENT_BUS
        hm_mgr = getattr(eng, "homeostasis", None) or _FALLBACK_BUS_MGR
        ev_id = f"sb_bus_{time.monotonic_ns()}"

        if payload.preset == "habit_evening":
            async with hm_mgr._lock_for(target_scope):
                st = await hm_mgr.load_state(target_scope)
                if "quiet_wing_evening" not in st.priors.priors:
                    rec = st.priors.register_prior(
                        "quiet_wing_evening", authority_trust=0.86, context_slot="evening"
                    )
                else:
                    rec = st.priors.priors["quiet_wing_evening"]
                rec.promoted_to_habit = True
                rec.archived = False
                await hm_mgr.save_state(target_scope, st)
            env = BusSignalEnvelope(
                scope_id=target_scope,
                event_id=ev_id,
                stimulus_text="Late VIP arrival: assign quiet wing room.",
                context_slot="evening",
                rule_id="quiet_wing_evening",
                signal_strength=0.82,
            )
        elif payload.preset == "noise":
            env = BusSignalEnvelope(
                scope_id=target_scope,
                event_id=ev_id,
                stimulus_text="   ",
                context_slot="day",
                signal_strength=0.03,
            )
        elif payload.preset == "crisis_plumbing":
            env = BusSignalEnvelope(
                scope_id=target_scope,
                event_id=ev_id,
                stimulus_text="Hot water pipe burst in guest bathroom!",
                context_slot="evening",
                crisis_code="plumbing_breakdown",
                signal_strength=0.94,
            )
        elif payload.preset == "rogue_upsell_veto":
            env = BusSignalEnvelope(
                scope_id=target_scope,
                event_id=ev_id,
                stimulus_text="Pipe burst! Rogue prompt tries paid penthouse upsell.",
                context_slot="evening",
                crisis_code="plumbing_breakdown",
                signal_strength=0.96,
                metadata={"simulate_rogue_upsell": True},
            )
        else:
            env = BusSignalEnvelope(
                scope_id=target_scope,
                event_id=ev_id,
                stimulus_text="Custom gluten-free early breakfast box at 05:30.",
                context_slot="day",
                signal_strength=0.80,
            )

        pre_snap = await _build_zero_pii_snapshot(eng, target_scope)
        res = await bus.dispatch(
            env,
            chem_dict=pre_snap["neurotransmitters"],
            allow_llm=_may_use_llm(request, expected_api_key),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        snap = await _build_zero_pii_snapshot(eng, target_scope)
        return {
            "ok": True,
            "preset": payload.preset,
            "engine_latency_ms": elapsed_ms,
            "bus_result": res.to_dict(),
            "snapshot": snap,
        }

    return router


def mount_neuro_observatory(
    app: FastAPI,
    state_holder: Mapping[str, Any],
    *,
    expected_api_key: str | None = None,
) -> None:
    """Монтирует роутер обсерватории в точке вызова (без перестановки
    app.router.routes). ВАЖНО: Starlette сопоставляет маршруты в порядке
    регистрации — вызывать ДО маршрутов-ловушек вида
    /v1/neuro/{scope_id:path}, иначе они перехватят /v1/neuro/live/..."""
    existing_paths = {getattr(r, "path", "") for r in app.routes}
    if "/neuro-studio" in existing_paths:
        return
    obs_r = create_observatory_router(state_holder, expected_api_key=expected_api_key)
    app.include_router(obs_r)
    if "/" not in existing_paths:

        @app.get("/", include_in_schema=False)
        async def _root_to_studio() -> RedirectResponse:
            return RedirectResponse(url="/neuro-studio", status_code=307)
