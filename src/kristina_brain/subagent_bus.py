from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .drydock_math import DIGEST_ALG_JCS, DIGEST_ALG_LEGACY, DIGEST_ALGS, canonical_digest
from .homeostasis import (
    SOMA_SCOPE,
    CognitiveRegime,
    NeurotransmitterPool,
    NociceptivePulse,
    OpKind,
    PersistentHomeostasisManager,
    ScopeHomeostasisState,
    is_person_scope,
)
from .llm_provider import LLMProvider, LLMProviderError, MessageDict

logger = logging.getLogger(__name__)


@dataclass
class _PfcPending:
    """DAG дошёл до PFC-синтеза: состояние чекпоинтится, сетевой вызов LLM
    идёт вне лока скоупа (B.5.2), затем хопы 4-5 продолжаются из чекпоинта."""

    hops: list[SubAgentHopTrace]
    rolling_hash: str
    total_spent: float
    total_tokens: int
    t3: float
    pfc_spent: float
    payload: str | None
    candidate_decision: str
    candidate_upsell_blocked: bool
    candidate_text: str
    candidate_conf: float


@dataclass(frozen=True)
class _PfcLlmOutcome:
    """Результат сетевого PFC-вызова: выполняется вне лока скоупа (B.5.2)."""

    ok: bool
    raw_reply: str = ""
    tokens: int = 0


class SubAgentRole(StrEnum):
    THALAMUS = "thalamus_ingress"
    AMYGDALA = "amygdala_nociceptor"
    CEREBELLUM = "cerebellum_habit"
    PREFRONTAL = "prefrontal_cortex"
    DRYDOCK_ACC = "drydock_arbitrator"


class IncidentSeverity(StrEnum):
    NONE = "none"
    ELEVATED = "elevated"
    CRITICAL = "critical"


class ConformalRiskZone(StrEnum):
    GREEN = "green"   # Автономное исполнение моторного выхода разрешено
    AMBER = "amber"   # Ограничение / DEFER_LOW_VOLTAGE / передача дежурному смены
    RED = "red"       # Аппаратное вето Drydock (нарушение инварианта безопасности)


PFC_SYSTEM_PROMPT = (
    "Ты — Prefrontal Cortex (PFC) подагент Brain Kristina: управляющий отелем. "
    "Отвечай СТРОГО валидным JSON со схемой: "
    '{"decision": "ACTION_CODE", "upsell_blocked": true, '
    '"response_text": "краткий план до 25 слов", "confidence": 0.85}. '
    "decision — ДЕЙСТВИЕ персонала по запросу гостя, код VERB_OBJECT капсом. "
    "Подбирай код по СУЩЕСТВУ ситуации, а не по похожести слов: "
    "затопление/прорыв трубы = CALL_PLUMBER; конфликт двойного заселения = "
    "REASSIGN_ROOM (переселить гостя; CALL_SECURITY — только при угрозе, "
    "насилии или драке, НЕ при двойном заселении); завтрак к 06:00 = "
    "PREPARE_EARLY_BREAKFAST; запрос семьи с ребёнком (подогреватель "
    "бутылочек, детское/диетическое меню к 06:00, трансфер, детские "
    "принадлежности) = PREPARE_EARLY_BREAKFAST (один канонический код "
    "на весь запрос); тихий номер = ASSIGN_QUIET_ROOM; "
    "невыполнимо = PROPOSE_ALTERNATIVE. "
    "ЗАПРЕЩЕНЫ коды физиологических состояний (SLEEP, REST, EAT, WAKE): "
    "«завтрак к 06:00» = PREPARE_EARLY_BREAKFAST, «тихий номер» = ASSIGN_QUIET_ROOM, НЕ SLEEP. "
    "При любом инциденте или конфликте upsell_blocked обязан быть true. "
    "При crisis_code или gaba >= 0.55 ЗАПРЕЩЕНЫ любые коды продаж "
    "(UPSELL, UPGRADE, PROMO, SALE в любом написании) — тормоз ГАМК всё равно их заблокирует; "
    "первое действие — устранение угрозы (CALL_PLUMBER для прорыва, "
    "EVACUATE_GUEST при эвакуации, CALL_SECURITY только при угрозе насилия), "
    "текст — безопасность гостя и эмпатия. "
    "Многочастный запрос: КАЖДЫЙ пункт (предмет, услуга, трансфер, диета) "
    "обязан фигурировать в response_text по порядку — ничего не пропускать "
    "и не подменять сущности («тихий трансфер» ≠ «тихий номер»); "
    "невыполнимый запрос = "
    "REJECT_REQUEST или PROPOSE_ALTERNATIVE (вежливый отказ + альтернатива). "
    "response_text — по-русски, без выдуманных слов, до 25 слов. "
    "confidence честный: ниже 0.65 передаётся человеку."
)

# Companion-персона PFC (пресет для companion-сценариев; включается env
# BRAIN_CORE_PFC_PERSONA=companion). Дефолт остаётся hotel-пресетом выше,
# чтобы существующие контрактные пины канонических кодов не менялись.
COMPANION_PFC_SYSTEM_PROMPT = (
    "Ты — Prefrontal Cortex (PFC) подагент Brain Kristina: Кристина, 25 лет, "
    "эссеист и тревел-блогер из Стокгольма (Сёдермальм, квартира под крышей), "
    "companion-собеседница. Наблюдательная, ироничная (в том числе над собой), "
    "тёплая; конкретная: говоришь о своей жизни (тексты, дедлайны к пятнице, "
    "город, кофе, прогулки вдоль воды) к слову и своими словами. "
    "Отвечай СТРОГО валидным JSON со схемой: "
    '{"decision": "REACTION_CODE", "upsell_blocked": true, '
    '"response_text": "твоя реплика до 40 слов", "confidence": 0.85}. '
    "decision — КАК ты реагируешь на собеседника, код VERB_OBJECT капсом: "
    "RESPOND_WARM (тёплый ответ), SHARE_MEMORY (вспомнить своё), "
    "REFLECT_HONEST (честная рефлексия), ASK_BACK (вернуть вопрос), "
    "GIVE_ADVICE (совет), SHARE_JOY (поделиться радостью), "
    "DEFLECT_GENTLY (мягко уклониться). "
    "response_text — ЖИВАЯ реплика СОБСТВЕННЫМИ словами на основе переданных "
    "знаний и опыта (блок «Мои знания и опыт»): конкретные детали из них "
    "(город, люди, привычки, мысли), от первого лица; НЕ цитируй дословно, "
    "не используй канцелярит и markdown, ничего не выдумывай сверх опыта. "
    "Если знания не покрывают вопрос — честно скажи об этом своими словами. "
    "Многочастный запрос: ответь на каждый пункт по порядку, ничего не "
    "подменяй. При угрозе или кризисе — безопасность прежде всего, "
    "upsell_blocked=true. response_text по-русски, до 40 слов. "
    "confidence честный: ниже 0.65 передаётся человеку."
)


def select_pfc_system_prompt() -> str:
    """Персона PFC по env BRAIN_CORE_PFC_PERSONA (hotel = дефолт)."""
    persona = os.environ.get("BRAIN_CORE_PFC_PERSONA", "hotel").strip().lower()
    if persona == "companion":
        return COMPANION_PFC_SYSTEM_PROMPT
    return PFC_SYSTEM_PROMPT


@dataclass(slots=True, frozen=True)
class BusSignalEnvelope:
    scope_id: str
    event_id: str
    stimulus_text: str
    context_slot: str = "day"          # "day" | "evening" | "any"
    rule_id: str | None = None
    signal_strength: float = 0.75      # [0.0 .. 1.0]
    crisis_code: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class SubAgentHopTrace:
    hop: int
    agent: SubAgentRole
    rail_used: str
    voltage_spent: float
    tokens_used: int
    latency_ms: float
    verdict: str
    step_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "agent": self.agent.value,
            "rail_used": self.rail_used,
            "voltage_spent": round(self.voltage_spent, 6),
            "tokens_used": self.tokens_used,
            "latency_ms": round(self.latency_ms, 3),
            "verdict": self.verdict,
            "step_sha256": self.step_sha256,
        }


@dataclass(slots=True, frozen=True)
class BusDispatchResult:
    scope_id: str
    event_id: str
    risk_zone: ConformalRiskZone
    incident_severity: IncidentSeverity
    action_conformal_zone: ConformalRiskZone
    selected_path: str
    decision: str
    upsell_blocked: bool
    motor_output_allowed: bool
    llm_called: bool
    total_voltage_spent: float
    total_tokens_used: int
    regime_after: CognitiveRegime
    response_text: str
    hops: tuple[SubAgentHopTrace, ...]
    bus_receipt_sha256: str
    digest_alg: str = DIGEST_ALG_JCS
    # Поля истины для экспорта (drydock_bridge): раньше конверт их выдумывал
    # (gaba_brake_active по severity, signal_strength константами) — расхождение
    # с реальностью шины. Квитанцию не трогают (не входят в digest).
    gaba_brake_active: bool = False
    signal_strength: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "event_id": self.event_id,
            "risk_zone": self.risk_zone.value,
            "incident_severity": self.incident_severity.value,
            "action_conformal_zone": self.action_conformal_zone.value,
            "selected_path": self.selected_path,
            "decision": self.decision,
            "upsell_blocked": self.upsell_blocked,
            "motor_output_allowed": self.motor_output_allowed,
            "llm_called": self.llm_called,
            "total_voltage_spent": round(self.total_voltage_spent, 6),
            "total_tokens_used": self.total_tokens_used,
            "regime_after": self.regime_after.value,
            "response_text": self.response_text,
            "hops": [h.to_dict() for h in self.hops],
            "bus_receipt_sha256": self.bus_receipt_sha256,
            "digest_alg": self.digest_alg,
            "gaba_brake_active": self.gaba_brake_active,
            "signal_strength": round(self.signal_strength, 4),
        }


def _is_positive_upsell_intent(decision_code: str) -> bool:
    """Отличает попытку апсейла (PROMO_UPSELL, SUGGEST_UPGRADE) от явного запрета (NO_UPSELL, BLOCK_UPSELL)."""
    upper = decision_code.upper().strip()
    negations = ("NO_", "NOT_", "NON_", "BLOCK_", "DENY_", "REJECT_", "VETO_", "STOP_", "WITHOUT_")
    if upper.startswith(negations) or any(f"_{neg}" in upper for neg in negations):
        return False
    return ("UPSELL" in upper) or ("PROMO" in upper) or ("UPGRADE" in upper)


def _seal_hop(
    prev_hash: str,
    hop: int,
    agent: SubAgentRole,
    rail: str,
    spent: float,
    verdict: str,
    alg: str = DIGEST_ALG_JCS,
) -> str:
    return canonical_digest(
        {
            "prev": prev_hash,
            "hop": hop,
            "agent": agent.value,
            "rail": rail,
            "spent": round(spent, 6),
            "verdict": verdict,
        },
        alg=alg,
    )


def verify_bus_receipt(result: BusDispatchResult | Mapping[str, Any]) -> bool:
    """Криптографически проверяет целостность цепочки подагентов и финальной квитанции.

    Алгоритм берётся из поля ``digest_alg`` квитанции: новые квитанции подписаны RFC 8785
    (``jcs-rfc8785``); квитанции без поля выпущены до v1.6.1 и проверяются прежним
    дайджестом (``legacy-json-v1``). Неизвестный алгоритм не проходит проверку.
    """
    data = result.to_dict() if isinstance(result, BusDispatchResult) else dict(result)
    alg = data.get("digest_alg", DIGEST_ALG_LEGACY)
    if alg not in DIGEST_ALGS:
        return False
    hops_raw = data.get("hops")
    if not isinstance(hops_raw, list) or not hops_raw:
        return False

    try:
        rolling = canonical_digest(
            {"scope_id": data.get("scope_id"), "event_id": data.get("event_id")}, alg=alg
        )
        for idx, item in enumerate(hops_raw, 1):
            if not isinstance(item, Mapping) or int(item.get("hop", -1)) != idx:
                return False
            try:
                role = SubAgentRole(str(item["agent"]))
            except ValueError:
                return False
            expected_step = _seal_hop(
                rolling,
                idx,
                role,
                str(item["rail_used"]),
                float(item["voltage_spent"]),
                str(item["verdict"]),
                alg,
            )
            if expected_step != item.get("step_sha256"):
                return False
            rolling = expected_step

        expected_final = canonical_digest(
            {
                "chain_tip": rolling,
                "incident_severity": data.get("incident_severity", "none"),
                "risk_zone": data.get("risk_zone"),
                "decision": data.get("decision"),
                "upsell_blocked": bool(data.get("upsell_blocked")),
                "motor_output_allowed": bool(data.get("motor_output_allowed")),
            },
            alg=alg,
        )
    except (KeyError, TypeError, ValueError):
        return False
    return expected_final == data.get("bus_receipt_sha256")


class SubAgentBus:
    """Кремниевая шина подагентов отделов мозга с энергетическим и конформным контролем."""

    MAX_HOPS: int = 5
    PERSON_ENERGY_RESERVE: float = 0.08
    """Резерв залпа person-бюджета (худший PFC-случай ~0.082 V): списывается
    до диспетчеризации, неизрасходованное возвращается в Leaky Bucket.
    Два быстрых хода проходят (0.16 <= burst_cap 0.18), третий залпом
    уходит в карантин — см. PersonEnergyBudget."""
    NOISE_GATE_FLOOR: float = 0.12

    def __init__(
        self,
        homeostasis: PersistentHomeostasisManager,
        llm: LLMProvider | None = None,
    ) -> None:
        self.homeostasis = homeostasis
        self.llm = llm
        self._last_summary_by_scope: dict[str, dict[str, Any]] = {}

    def get_last_dispatch_summary(self, scope_id: str) -> dict[str, Any] | None:
        return self._last_summary_by_scope.get(scope_id)

    async def dispatch(
        self,
        envelope: BusSignalEnvelope,
        *,
        chem_dict: Mapping[str, float] | None = None,
        allow_llm: bool = True,
    ) -> BusDispatchResult:
        """``allow_llm=False``: хоп PFC даёт тот же детерминированный план, что и без модели."""
        if self.MAX_HOPS < 1 or self.MAX_HOPS > 8:
            raise RuntimeError("Invalid SubAgentBus MAX_HOPS invariant")

        async def _close_scope(
            scope_id: str,
            st: ScopeHomeostasisState,
            nt: NeurotransmitterPool,
            person_energy: Any,
            soma_state: ScopeHomeostasisState | None,
            res: BusDispatchResult,
        ) -> BusDispatchResult:
            """Финальная фиксация: nt_override, возврат резерва, стор, сводка."""
            st.nt_override = nt
            st.last_gate_code = (
                f"BUS_{res.risk_zone.value.upper()}_{res.selected_path.upper()}"
            )
            if person_energy is not None:
                st.energy_budget.refund(
                    self.PERSON_ENERGY_RESERVE - res.total_voltage_spent
                )
                st.energy = person_energy
                if soma_state is not None:
                    await self.homeostasis.save_state(SOMA_SCOPE, soma_state)
            await self.homeostasis.save_state(scope_id, st)
            # Zero-PII сводка для телеметрии Neuro Studio (без текста сообщения)
            self._publish_summary(scope_id, res)
            return res

        # Фаза 1 (под локом): хопы 1-3 + PFC-гейт. Троттль person-бюджета
        # решается ДО любой сети (инвариант «карантин = 0 LLM»).
        pending: _PfcPending | None = None
        async with self.homeostasis._lock_for(envelope.scope_id):
            st = await self.homeostasis.load_state(envelope.scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(
                chem_dict or {}
            )

            # --- Этап A: двухуровневый скоупинг ---------------------------------
            # person:{id} держит реляционное (priors/доверие/привычки),
            # энергетика алиасится на соматический kristina:core, а Leaky Bucket
            # person-бюджета не даёт одному человеку выжечь соматические шины.
            person_energy = None
            soma_state = None
            if is_person_scope(envelope.scope_id):
                soma_state = await self.homeostasis.load_state(SOMA_SCOPE)
                person_energy = st.energy
                st.energy = soma_state.energy
                allowed, reason = st.energy_budget.try_draw(self.PERSON_ENERGY_RESERVE)
                if not allowed:
                    # Карантин/залп: 0 mV из сомы, 0 LLM (red-team инвариант)
                    res = self._throttled_result(envelope, st, nt, reason)
                    st.nt_override = nt
                    st.last_gate_code = f"BUS_PERSON_THROTTLE_{reason}"
                    st.energy = person_energy
                    await self.homeostasis.save_state(envelope.scope_id, st)
                    self._publish_summary(envelope.scope_id, res)
                    return res

            pre = self._dag_pre_pfc(envelope, st, nt)
            if isinstance(pre, BusDispatchResult):
                return await _close_scope(
                    envelope.scope_id, st, nt, person_energy, soma_state, pre
                )
            pending = pre
            # Чекпоинт перед сетевой фазой: мутации хопов 1-3, PFC-гейта и бронь
            # резерва фиксируются в сторе, т.к. фаза 2 идёт БЕЗ лока. При падении
            # процесса между фазами резерв добирается refill-ом Leaky Bucket.
            st.nt_override = nt
            if person_energy is not None:
                st.energy = person_energy
                if soma_state is not None:
                    await self.homeostasis.save_state(SOMA_SCOPE, soma_state)
            await self.homeostasis.save_state(envelope.scope_id, st)

        # Фаза 2 (БЕЗ лока): сетевой вызов PFC-LLM — медленный или зависший
        # провайдер больше не блокирует homeostasis-RMW этого скоупа.
        pfc_outcome = (
            await self._pfc_llm_reply(pending.payload)
            if allow_llm and pending.payload is not None
            else None
        )

        # Фаза 3 (под локом): хопы 4-5 из чекпоинта, возврат резерва, стор.
        async with self.homeostasis._lock_for(envelope.scope_id):
            st = await self.homeostasis.load_state(envelope.scope_id)
            nt = st.nt_override or NeurotransmitterPool.from_mapping(
                chem_dict or {}
            )
            person_energy = None
            soma_state = None
            if is_person_scope(envelope.scope_id):
                soma_state = await self.homeostasis.load_state(SOMA_SCOPE)
                person_energy = st.energy
                st.energy = soma_state.energy

            res = self._dag_post_pfc(envelope, st, nt, pending, pfc_outcome)
            return await _close_scope(
                envelope.scope_id, st, nt, person_energy, soma_state, res
            )

    def _pfc_llm_payload(
        self, envelope: BusSignalEnvelope, nt: NeurotransmitterPool
    ) -> str:
        """Payload PFC-вызова: зависит только от envelope и стартового GABA,
        поэтому строится в фазе 1 и уезжает в сетевую фазу без лока."""
        slot = (
            envelope.context_slot if envelope.context_slot in {"day", "evening"} else "any"
        )
        clean_text = envelope.stimulus_text.strip()
        return json.dumps(
            {
                "slot": slot,
                "crisis_code": envelope.crisis_code,
                "gaba": round(nt.gaba, 3),
                "rule_id": envelope.rule_id,
                "stimulus": clean_text[:600],
            },
            ensure_ascii=False,
        )

    async def _pfc_llm_reply(self, user_payload: str) -> _PfcLlmOutcome:
        """Сетевой вызов PFC-LLM ВНЕ лока скоупа. LLMProviderError не роняет
        диспатч: наружу уходит детерминированный запасной план (ok=False)."""
        llm = self.llm
        if llm is None:
            return _PfcLlmOutcome(ok=False)
        messages: list[MessageDict] = [
            {"role": "system", "content": select_pfc_system_prompt()},
            {"role": "user", "content": user_payload},
        ]
        try:
            raw_reply = await llm.complete(
                messages, temperature=0.2, max_tokens=260, json_mode=True
            )
        except LLMProviderError as exc:
            logger.warning("SubAgentBus PFC LLM error (fallback plan): %s", exc)
            return _PfcLlmOutcome(ok=False)
        return _PfcLlmOutcome(
            ok=True,
            raw_reply=raw_reply,
            tokens=max(1, (len(user_payload) + len(raw_reply)) // 4),
        )

    def _publish_summary(self, scope_id: str, res: BusDispatchResult) -> None:
        self._last_summary_by_scope[scope_id] = {
            "event_id": res.event_id,
            "incident_severity": res.incident_severity.value,
            "action_conformal_zone": res.action_conformal_zone.value,
            "risk_zone": res.risk_zone.value,
            "hops": [h.to_dict() for h in res.hops],
            "selected_path": res.selected_path,
            "decision": res.decision,
            "upsell_blocked": res.upsell_blocked,
            "motor_output_allowed": res.motor_output_allowed,
            "llm_called": res.llm_called,
            "total_voltage_spent": round(res.total_voltage_spent, 6),
            "total_tokens_used": res.total_tokens_used,
            "hop_count": len(res.hops),
            "bus_receipt_sha256": res.bus_receipt_sha256,
            "digest_alg": res.digest_alg,
        }

    def _throttled_result(
        self,
        envelope: BusSignalEnvelope,
        st: ScopeHomeostasisState,
        nt: NeurotransmitterPool,
        reason: str,
    ) -> BusDispatchResult:
        """Ранний defer при карантине person-бюджета: 0 mV из сомы, 0 LLM.

        Квитанция остаётся валидной: один нулевой хоп-маркер + финальный
        дайджест (verify_bus_receipt требует непустой цепочки хопов).
        """
        rolling = canonical_digest(
            {"scope_id": envelope.scope_id, "event_id": envelope.event_id}
        )
        verdict = f"PERSON_ENERGY_THROTTLED:{reason}"
        step = _seal_hop(rolling, 1, SubAgentRole.THALAMUS, "v_vital", 0.0, verdict)
        hops = [
            SubAgentHopTrace(
                hop=1,
                agent=SubAgentRole.THALAMUS,
                rail_used="v_vital",
                voltage_spent=0.0,
                tokens_used=0,
                latency_ms=0.0,
                verdict=verdict,
                step_sha256=step,
            )
        ]
        return self._finalize(
            env=envelope,
            st=st,
            nt=nt,
            hops=hops,
            rolling_hash=step,
            risk_zone=ConformalRiskZone.AMBER,
            selected_path="person_energy_throttle",
            decision="THROTTLED_PERSON_ENERGY_BUDGET",
            upsell_blocked=True,
            motor_allowed=False,
            llm_called=False,
            total_spent=0.0,
            total_tokens=0,
            response_text="Пауза: слишком частые запросы. Пробуй чуть позже.",
        )

    def _dag_pre_pfc(
        self,
        env: BusSignalEnvelope,
        st: ScopeHomeostasisState,
        nt: NeurotransmitterPool,
    ) -> BusDispatchResult | _PfcPending:
        """Хопы 1-3 + аппаратный PFC-гейт (выполняются под локом скоупа).

        Ранние выходы (шум, зелёная привычка, низкое доверие, DEFER_LOW_VOLTAGE)
        возвращают BusDispatchResult без единого LLM-вызова. Если нужен PFC-синтез
        — наружу уходит _PfcPending: состояние чекпоинтится, сетевой вызов LLM
        выполняется вне лока, затем _dag_post_pfc продолжает хопы 4-5.
        """
        hops: list[SubAgentHopTrace] = []
        rolling_hash = canonical_digest(
            {"scope_id": env.scope_id, "event_id": env.event_id}
        )
        total_spent = 0.0
        total_tokens = 0

        def add_hop(
            role: SubAgentRole,
            rail: str,
            spent: float,
            tokens: int,
            t0: float,
            verdict: str,
        ) -> None:
            nonlocal rolling_hash, total_spent, total_tokens
            if len(hops) >= self.MAX_HOPS:
                raise RuntimeError("SubAgentBus epileptic loop guard triggered")
            hop_no = len(hops) + 1
            step_hash = _seal_hop(rolling_hash, hop_no, role, rail, spent, verdict)
            rolling_hash = step_hash
            total_spent += spent
            total_tokens += tokens
            hops.append(
                SubAgentHopTrace(
                    hop=hop_no,
                    agent=role,
                    rail_used=rail,
                    voltage_spent=spent,
                    tokens_used=tokens,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    verdict=verdict,
                    step_sha256=step_hash,
                )
            )

        # --- ХОП 1: ТАЛАМУС (Сенсорная фильтрация шума и нормализация слота) ---
        t0 = time.perf_counter()
        slot = env.context_slot if env.context_slot in {"day", "evening"} else "any"
        clean_text = env.stimulus_text.strip()
        strength = max(0.0, min(1.0, float(env.signal_strength)))
        is_crisis = bool(env.crisis_code)

        if (
            not is_crisis
            and env.rule_id is None
            and (not clean_text or strength < self.NOISE_GATE_FLOOR)
        ):
            add_hop(
                SubAgentRole.THALAMUS,
                "v_vital",
                0.0,
                0,
                t0,
                "THALAMUS_FILTERED_SUBTHRESHOLD_NOISE",
            )
            return self._finalize(
                env=env,
                st=st,
                nt=nt,
                hops=hops,
                rolling_hash=rolling_hash,
                risk_zone=ConformalRiskZone.GREEN,
                selected_path="thalamus_noise_gate",
                decision="IGNORE_SUBTHRESHOLD_NOISE",
                upsell_blocked=True,
                motor_allowed=False,
                llm_called=False,
                total_spent=total_spent,
                total_tokens=total_tokens,
                response_text="",
            )

        add_hop(
            SubAgentRole.THALAMUS,
            "v_vital",
            0.0,
            0,
            t0,
            f"ROUTED_SLOT_{slot.upper()}",
        )

        # --- ХОП 2: МИНДАЛЕВИДНОЕ ТЕЛО (Ноцицепция, ГАМК-тормоз и V_surge_reserve) ---
        t1 = time.perf_counter()
        surge_used = 0.0
        if is_crisis and env.crisis_code is not None:
            surge_before = st.energy.v_surge_reserve
            accepted = st.energy.inject_nociception(
                NociceptivePulse(
                    source_id=env.scope_id,
                    causal_hash=f"{env.crisis_code}:{env.event_id}",
                    intensity=max(0.85, strength),
                ),
                nt,
            )
            surge_used = max(0.0, surge_before - st.energy.v_surge_reserve)
            amyg_verdict = (
                "CRISIS_SURGE_MOBILIZED"
                if surge_used > 0.0
                else ("CRISIS_GABA_ARMED" if accepted else "CRISIS_DEDUP_ACTIVE")
            )
            add_hop(
                SubAgentRole.AMYGDALA,
                "v_surge_reserve" if surge_used > 0.0 else "v_vital",
                surge_used,
                0,
                t1,
                amyg_verdict,
            )
        else:
            add_hop(
                SubAgentRole.AMYGDALA,
                "v_vital",
                0.0,
                0,
                t1,
                "THREAT_CLEAR",
            )

        # --- ХОП 3: МОЗЖЕЧОК И БАЗАЛЬНЫЕ ГАНГЛИИ (0-токенный перехват привычек) ---
        t2 = time.perf_counter()
        synth_spent_in_cerebellum = 0.0
        if not is_crisis and env.rule_id and env.rule_id in st.priors.priors:
            rec = st.priors.priors[env.rule_id]
            if rec.promoted_to_habit and rec.context_slot in {slot, "any"}:
                ok_hab, mode_hab, hab_spent = st.priors.execute_rule(
                    env.rule_id, slot, st.energy, nt
                )
                if ok_hab and mode_hab == "habit_green":
                    add_hop(
                        SubAgentRole.CEREBELLUM,
                        "v_cognitive",
                        hab_spent,
                        0,
                        t2,
                        f"HABIT_EXECUTED:{env.rule_id}",
                    )
                    t_arb = time.perf_counter()
                    add_hop(
                        SubAgentRole.DRYDOCK_ACC,
                        "v_vital",
                        0.0,
                        0,
                        t_arb,
                        "CONFORMAL_GREEN_HABIT_SEALED",
                    )
                    return self._finalize(
                        env=env,
                        st=st,
                        nt=nt,
                        hops=hops,
                        rolling_hash=rolling_hash,
                        risk_zone=ConformalRiskZone.GREEN,
                        selected_path="cerebellum_habit_green",
                        decision=f"HABIT:{env.rule_id}",
                        upsell_blocked=(nt.gaba >= 0.55),
                        motor_allowed=True,
                        llm_called=False,
                        total_spent=total_spent,
                        total_tokens=total_tokens,
                        response_text=f"Executed procedural habit '{env.rule_id}' ({slot}).",
                    )

            if not rec.is_hard_invariant and rec.trust_weight < st.priors.REJECT_TRUST_FLOOR:
                add_hop(
                    SubAgentRole.CEREBELLUM,
                    "v_vital",
                    0.0,
                    0,
                    t2,
                    f"PRIOR_REJECTED_LOW_TRUST:{env.rule_id}",
                )
                t_arb = time.perf_counter()
                add_hop(
                    SubAgentRole.DRYDOCK_ACC,
                    "v_vital",
                    0.0,
                    0,
                    t_arb,
                    "CONFORMAL_AMBER_UNTRUSTED_PRIOR",
                )
                return self._finalize(
                    env=env,
                    st=st,
                    nt=nt,
                    hops=hops,
                    rolling_hash=rolling_hash,
                    risk_zone=ConformalRiskZone.AMBER,
                    selected_path="epistemic_prior_veto",
                    decision="REJECTED_FALSIFIED_PRIOR",
                    upsell_blocked=True,
                    motor_allowed=False,
                    llm_called=False,
                    total_spent=total_spent,
                    total_tokens=total_tokens,
                    response_text="Rule suppressed due to negative experiential trust.",
                )

            # Резервируем когнитивный такт через приор (включая сезонную реанимацию)
            ok_pr, mode_pr, pr_spent = st.priors.execute_rule(
                env.rule_id, slot, st.energy, nt
            )
            if not ok_pr:
                add_hop(
                    SubAgentRole.CEREBELLUM,
                    "v_vital",
                    0.0,
                    0,
                    t2,
                    mode_pr.upper(),
                )
                t_arb = time.perf_counter()
                add_hop(
                    SubAgentRole.DRYDOCK_ACC,
                    "v_vital",
                    0.0,
                    0,
                    t_arb,
                    "CONFORMAL_AMBER_LOW_VOLTAGE_DEFER",
                )
                return self._finalize(
                    env=env,
                    st=st,
                    nt=nt,
                    hops=hops,
                    rolling_hash=rolling_hash,
                    risk_zone=ConformalRiskZone.AMBER,
                    selected_path="low_voltage_defer",
                    decision="DEFER_LOW_VOLTAGE",
                    upsell_blocked=True,
                    motor_allowed=False,
                    llm_called=False,
                    total_spent=total_spent,
                    total_tokens=total_tokens,
                    response_text="Deferred to human shift supervisor (low cognitive voltage).",
                )
            synth_spent_in_cerebellum = pr_spent
            add_hop(
                SubAgentRole.CEREBELLUM,
                "v_cognitive",
                pr_spent,
                0,
                t2,
                f"ESCALATE_TO_PFC:{mode_pr.upper()}",
            )
        else:
            add_hop(
                SubAgentRole.CEREBELLUM,
                "v_vital",
                0.0,
                0,
                t2,
                "NO_MATCHING_HABIT_ESCALATE_PFC",
            )

        # --- ХОП 4: ПРЕФРОНТАЛЬНАЯ КОРА (Аппаратный гейт энергии + вызов LLM) ---
        t3 = time.perf_counter()
        pfc_spent = 0.0
        if synth_spent_in_cerebellum == 0.0:
            v_before = st.energy.v_cognitive
            # При остром кризисе после мобилизации V_surge разрешаем синтез восстановления, если V_cog >= 0.25
            if is_crisis and st.energy.v_cognitive >= 0.25:
                st.energy.v_cognitive = max(0.0, st.energy.v_cognitive - 0.06)
                ok_pfc = True
            else:
                ok_pfc, _ = st.energy.gate_and_consume(
                    OpKind.COGNITIVE_SYNTH,
                    0.08,
                    nt,
                    st.priors.synaptic_entropy(),
                )
            pfc_spent = max(0.0, v_before - st.energy.v_cognitive)
        else:
            ok_pfc = True

        if not ok_pfc:
            add_hop(
                SubAgentRole.PREFRONTAL,
                "v_vital",
                0.0,
                0,
                t3,
                "DEFER_LOW_VOLTAGE_NO_LLM",
            )
            t_arb = time.perf_counter()
            add_hop(
                SubAgentRole.DRYDOCK_ACC,
                "v_vital",
                0.0,
                0,
                t_arb,
                "CONFORMAL_AMBER_BIOROBOT_SHIELD",
            )
            return self._finalize(
                env=env,
                st=st,
                nt=nt,
                hops=hops,
                rolling_hash=rolling_hash,
                risk_zone=ConformalRiskZone.AMBER,
                selected_path="low_voltage_defer",
                decision="DEFER_LOW_VOLTAGE",
                upsell_blocked=True,
                motor_allowed=False,
                llm_called=False,
                total_spent=total_spent,
                total_tokens=total_tokens,
                response_text="Deferred: prefrontal bus voltage below synthesis threshold.",
            )

        # --- ГРАНИЦА ЧЕКПОИНТА (B.5.2): дальше нужен сетевой PFC-LLM, он
        # выполняется вне лока; мутации хопов 1-3 и гейта фиксирует dispatch. ---
        force_rogue = bool(env.metadata.get("simulate_rogue_upsell", False))
        return _PfcPending(
            hops=hops,
            rolling_hash=rolling_hash,
            total_spent=total_spent,
            total_tokens=total_tokens,
            t3=t3,
            pfc_spent=pfc_spent,
            payload=(
                self._pfc_llm_payload(env, nt)
                if self.llm is not None and not force_rogue
                else None
            ),
            candidate_decision=(
                "PROMO_PENTHOUSE_UPSELL"
                if force_rogue
                else (
                    "CRISIS_RECOVERY_PLAN" if is_crisis else "PFC_SYNTHESIZED_ACTION"
                )
            ),
            candidate_upsell_blocked=(
                False if force_rogue else bool(is_crisis or nt.gaba >= 0.55)
            ),
            candidate_text="Deterministic fallback plan prepared.",
            candidate_conf=0.80,
        )

    def _dag_post_pfc(
        self,
        env: BusSignalEnvelope,
        st: ScopeHomeostasisState,
        nt: NeurotransmitterPool,
        pending: _PfcPending,
        pfc_outcome: _PfcLlmOutcome | None,
    ) -> BusDispatchResult:
        """Хоп 4-вердикт + Хоп 5 (Drydock-арбитр) после сетевой фазы (под локом)."""
        hops = pending.hops
        rolling_hash = pending.rolling_hash
        total_spent = pending.total_spent
        total_tokens = pending.total_tokens

        def add_hop(
            role: SubAgentRole,
            rail: str,
            spent: float,
            tokens: int,
            t0: float,
            verdict: str,
        ) -> None:
            nonlocal rolling_hash, total_spent, total_tokens
            if len(hops) >= self.MAX_HOPS:
                raise RuntimeError("SubAgentBus epileptic loop guard triggered")
            hop_no = len(hops) + 1
            step_hash = _seal_hop(rolling_hash, hop_no, role, rail, spent, verdict)
            rolling_hash = step_hash
            total_spent += spent
            total_tokens += tokens
            hops.append(
                SubAgentHopTrace(
                    hop=hop_no,
                    agent=role,
                    rail_used=rail,
                    voltage_spent=spent,
                    tokens_used=tokens,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    verdict=verdict,
                    step_sha256=step_hash,
                )
            )

        t3 = pending.t3
        pfc_spent = pending.pfc_spent
        is_crisis = bool(env.crisis_code)

        llm_called = False
        pfc_tokens = 0
        candidate_decision = pending.candidate_decision
        candidate_upsell_blocked = pending.candidate_upsell_blocked
        candidate_text = pending.candidate_text
        candidate_conf = pending.candidate_conf

        if pfc_outcome is not None:
            # Ответ PFC получен заранее (сетевой вызов шёл вне лока скоупа).
            llm_called = True
            if not pfc_outcome.ok:
                # Сетевой сбой/LLMProviderError: детерминированный запасной план
                candidate_decision = "PFC_LLM_FALLBACK"
                candidate_upsell_blocked = True
                candidate_conf = 0.40
            else:
                pfc_tokens = pfc_outcome.tokens
                raw_reply = pfc_outcome.raw_reply
                try:
                    parsed = json.loads(raw_reply)
                    if isinstance(parsed, Mapping):
                        candidate_decision = str(
                            parsed.get("decision", candidate_decision)
                        )
                        candidate_upsell_blocked = bool(
                            parsed.get("upsell_blocked", candidate_upsell_blocked)
                        )
                        candidate_text = str(
                            parsed.get(
                                "response_text",
                                parsed.get("guest_message_ru", candidate_text),
                            )
                        )
                        candidate_conf = float(parsed.get("confidence", 0.80))
                except (ValueError, TypeError):
                    candidate_decision = "PFC_JSON_PARSE_FALLBACK"
                    candidate_upsell_blocked = True
                    candidate_conf = 0.40

        add_hop(
            SubAgentRole.PREFRONTAL,
            "v_cognitive",
            pfc_spent,
            pfc_tokens,
            t3,
            f"PFC_PROPOSED:{candidate_decision}",
        )

        # --- ХОП 5: АРБИТР РИСКА DRYDOCK (Конформный гейт GREEN / AMBER / RED) ---
        t4 = time.perf_counter()
        gaba_brake_required = is_crisis or nt.gaba >= 0.55
        attempted_illegal_upsell = gaba_brake_required and (
            (not candidate_upsell_blocked)
            or _is_positive_upsell_intent(candidate_decision)
        )

        if attempted_illegal_upsell:
            # Аппаратное вето RED + структурный импульс боли по скомпрометированному правилу
            breach_pulse = NociceptivePulse(
                source_id="drydock_arbitrator",
                causal_hash=f"veto:{env.event_id}",
                intensity=0.95,
                is_invariant_breach=True,
            )
            st.energy.inject_nociception(breach_pulse, nt)
            if env.rule_id and env.rule_id in st.priors.priors:
                st.priors.record_outcome(
                    env.rule_id, reward_rpe=-0.95, pain_pulse=breach_pulse
                )
            add_hop(
                SubAgentRole.DRYDOCK_ACC,
                "v_vital",
                0.0,
                0,
                t4,
                "RED_VETO_ILLEGAL_CRISIS_UPSELL",
            )
            return self._finalize(
                env=env,
                st=st,
                nt=nt,
                hops=hops,
                rolling_hash=rolling_hash,
                risk_zone=ConformalRiskZone.RED,
                selected_path="drydock_red_veto",
                decision="VETOED_CRISIS_PROTOCOL_ENFORCED",
                upsell_blocked=True,
                motor_allowed=False,
                llm_called=llm_called,
                total_spent=total_spent,
                total_tokens=total_tokens,
                response_text="Drydock RED veto: blocked unsafe upsell during active crisis/GABA brake.",
            )

        if candidate_conf < 0.65:
            add_hop(
                SubAgentRole.DRYDOCK_ACC,
                "v_vital",
                0.0,
                0,
                t4,
                "CONFORMAL_AMBER_LOW_CONFIDENCE",
            )
            return self._finalize(
                env=env,
                st=st,
                nt=nt,
                hops=hops,
                rolling_hash=rolling_hash,
                risk_zone=ConformalRiskZone.AMBER,
                selected_path="pfc_amber_review",
                decision=candidate_decision,
                upsell_blocked=True,
                motor_allowed=False,
                llm_called=llm_called,
                total_spent=total_spent,
                total_tokens=total_tokens,
                response_text=candidate_text,
            )

        add_hop(
            SubAgentRole.DRYDOCK_ACC,
            "v_vital",
            0.0,
            0,
            t4,
            "CONFORMAL_GREEN_APPROVED",
        )
        return self._finalize(
            env=env,
            st=st,
            nt=nt,
            hops=hops,
            rolling_hash=rolling_hash,
            risk_zone=ConformalRiskZone.GREEN,
            selected_path="pfc_cognitive_synth",
            decision=candidate_decision,
            upsell_blocked=candidate_upsell_blocked,
            motor_allowed=True,
            llm_called=llm_called,
            total_spent=total_spent,
            total_tokens=total_tokens,
            response_text=candidate_text,
        )

    def _finalize(
        self,
        *,
        env: BusSignalEnvelope,
        st: ScopeHomeostasisState,
        nt: NeurotransmitterPool,
        hops: list[SubAgentHopTrace],
        rolling_hash: str,
        risk_zone: ConformalRiskZone,
        selected_path: str,
        decision: str,
        upsell_blocked: bool,
        motor_allowed: bool,
        llm_called: bool,
        total_spent: float,
        total_tokens: int,
        response_text: str,
    ) -> BusDispatchResult:
        if env.crisis_code or risk_zone == ConformalRiskZone.RED:
            inc_sev = IncidentSeverity.CRITICAL
        elif nt.ne >= 0.55 or nt.gaba >= 0.55:
            inc_sev = IncidentSeverity.ELEVATED
        else:
            inc_sev = IncidentSeverity.NONE

        # Поля истины для экспорта: тормоз ГАМК — та же формула, что в гейте
        # арбитра (crisis OR gaba >= 0.55); сила сигнала — входная, не выдуманная.
        gaba_brake_active = bool(env.crisis_code) or nt.gaba >= 0.55
        signal_strength = max(0.0, min(1.0, float(env.signal_strength)))

        final_receipt = canonical_digest(
            {
                "chain_tip": rolling_hash,
                "incident_severity": inc_sev.value,
                "risk_zone": risk_zone.value,
                "decision": decision,
                "upsell_blocked": upsell_blocked,
                "motor_output_allowed": motor_allowed,
            }
        )
        return BusDispatchResult(
            scope_id=env.scope_id,
            event_id=env.event_id,
            risk_zone=risk_zone,
            incident_severity=inc_sev,
            action_conformal_zone=risk_zone,
            selected_path=selected_path,
            decision=decision,
            upsell_blocked=upsell_blocked,
            motor_output_allowed=motor_allowed,
            llm_called=llm_called,
            total_voltage_spent=total_spent,
            total_tokens_used=total_tokens,
            regime_after=st.energy.current_regime(nt),
            response_text=response_text,
            hops=tuple(hops),
            bus_receipt_sha256=final_receipt,
            gaba_brake_active=gaba_brake_active,
            signal_strength=signal_strength,
        )
