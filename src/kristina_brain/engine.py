"""
Главный оркестратор-фасад BrainEngine (v0.5.0).
Объединяет предоценку стимула, двухшкальное состояние (7 быстрых + 12 медленных мод),
якоря мира собеседника (WorldStateAnchor), пересечение двух часовых поясов (DualClockGate),
физиологический ритм ответа (ResponsePacingEngine) и приватную shadow-телеметрию.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

from . import outreach
from ._locks import ScopeGate, drop_idle
from .appraisal import Appraisal, CognitiveAppraiser
from .artifacts import CreativeArtifact
from .autonomy import (
    AutonomousDecision,
    DecisionEngine,
    DesireEngine,
    ShadowDecisionReport,
    evaluate_with_shadow,
)
from .characters import compose_profile, is_default_id, profile_to_dict, tenant_default_id, validate_sheet
from .clock import ClockProvider, FixedClock, SystemClock
from .dialogue import (
    apply_assistant_turn,
    apply_user_turn,
    dialogue_proactive_block_reason,
    empty_dialogue_state,
    is_repeated_question,
)
from .emotions import REACTION_DELTAS, AsyncEmotionalCore, EmotionalEvent, validate_game_hour
from .episodes import tags
from .erasure import ScopeErasureStore
from .expectations import ExpectationMemory
from .goals import ExperienceGoals
from .governor import (
    AutonomyBrake,
    BrakeSignal,
    BrakeSummary,
    DialogueBrake,
    DriftSchema,
    GateBrake,
    Governor,
    HomeostasisBrake,
    Intervention,
    collect_brakes,
    governance_trace,
    inherit_traits,
    maladaptation_reset,
)
from .homeostasis import SOMA_SCOPE, CognitiveRegime, PersistentHomeostasisManager, ScopeHomeostasisState
from .intentions import DurableIntentionEngine
from .learning import (
    IGNORED_REWARD,
    LearningState,
    outreach_multiplier,
    reply_reward,
)
from .llm_provider import LLMProvider
from .memory import UnifiedMemory, validate_tick
from .memory_pause import register_decline
from .modes import AsyncOrganismModes, OrganismProjection
from .neuro import DEFAULT_SYNAPSE_WEIGHTS, NeuromodulatorField, SynapticGraphEngine
from .pacing import ResponsePacingEngine
from .preview import PolicySnapshot, PreviewRequest, PreviewVariant
from .priors import ColdStartPrior, PriorProvider
from .profile import DEFAULT_PROFILE, PersonaProfile
from .prospective import ProspectiveMemory
from .provenance import MemoryInterpretation, MemoryJournal, MemorySource
from .reappraisal import reconsider
from .reflection import claim_signal
from .revisit import focus, revisit
from .routing import question_cues, sense, stage
from .scene import SceneMemory
from .shadow import AsyncShadowTelemetryStore
from .sleep import SleepConsolidationWorker
from .state_store import (
    AtomicIngestStore,
    ProactiveContact,
    ProactiveContactStore,
    ProactiveScheduleRecord,
    SnapshotStore,
    StateStore,
)
from .subagent_bus import BusDispatchResult, BusSignalEnvelope, SubAgentBus
from .world import WorldStateAnchor

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

URGENT_GATE = "gate_urgent_escalation"
CREATIVE_GATE = "gate_creative_imagination"

# How long a retry waits for another worker's appraisal. Shorter than a client's own
# timeout, because the lease of a killed worker outlives any request.
APPRAISAL_WAIT_SECONDS = 5.0


class IngestRetryError(RuntimeError):
    """Nothing was applied. Send the same event_id again later."""


def _gate_active(last_fired: datetime | None, now: datetime, window: timedelta) -> bool:
    """Гейт активен, если срабатывал в пределах окна (окно 0 = выключено)."""
    if last_fired is None or window <= timedelta(0):
        return False
    return timedelta(0) <= now - last_fired < window


def _latest(known: datetime | None, at: datetime) -> datetime:
    return at if known is None else max(known, at)


def _contact_gap(schedule: ProactiveScheduleRecord, at: datetime) -> float:
    last = schedule.last_user_activity
    return max(0.0, (at - last).total_seconds() / 3600) if last else 4.0


def _dual_clock(anchor: WorldStateAnchor, profile: PersonaProfile, at: datetime) -> dict[str, Any]:
    return anchor.format_dual_clock_context(
        utc_now=at, agent_tz=profile.timezone, agent_city_label=profile.locale_city_label,
        language=profile.language, counterparty_quiet_hours=profile.counterparty_night_hours,
    )


def _decision_data(decision: AutonomousDecision, profile: PersonaProfile) -> dict[str, Any]:
    return {
        **dataclasses.asdict(decision),
        "policy_mode": "slow_modes_enabled" if profile.enable_slow_modes_in_decisions else "baseline_fast_only",
    }


# ADR-0006: усталость (режим гомеостаза) для клиента — уровень и строка для промпта.
FATIGUE_LEVELS = {
    "full_agency": "rested",
    "economy_focus": "steady",
    "biorobot_reflex": "tired",
    "torpor": "exhausted",
}
_FATIGUE_TEXT = {
    "en": {
        "rested": "Energy: rested.",
        "steady": "Energy: steady.",
        "tired": "Energy: tired — keep replies shorter and quieter, no extra initiative.",
        "exhausted": "Energy: worn out — short, gentle replies, no new topics.",
    },
    "ru": {
        "rested": "Энергия: отдохнувшая.",
        "steady": "Энергия: ровная.",
        "tired": "Энергия: устала — отвечай короче и тише, без лишней инициативы.",
        "exhausted": "Энергия: вымотана — коротко, мягко, без новых тем.",
    },
}


def fatigue_from_telemetry(telemetry: Mapping[str, Any] | None, language: str = "en") -> dict[str, Any] | None:
    """Усталость из телеметрии гомеостаза: {"level", "for_llm", "v_cognitive"} или None."""
    if not isinstance(telemetry, Mapping):
        return None
    level = FATIGUE_LEVELS.get(str(telemetry.get("regime") or ""), "steady")
    rails = telemetry.get("rails")
    v_cognitive = rails.get("v_cognitive") if isinstance(rails, Mapping) else None
    texts = _FATIGUE_TEXT.get(language, _FATIGUE_TEXT["en"])
    return {"level": level, "for_llm": texts[level], "v_cognitive": v_cognitive}


# Причины не беспокоить непрошеным сообщением: тишина, а не слабый импульс (см. _silence_reason).
SILENCE_REASONS = frozenset({"wants_space", "quiet_hours", "counterparty_quiet_hours", "user_requested_space"})


def _uses_scope(
    *names: str,
) -> Callable[[Callable[P, Coroutine[Any, Any, R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Mark a public operation that writes to the scopes in these arguments, see ``erase_scope``."""

    def wrap(method: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        signature = inspect.signature(method)

        @functools.wraps(method)
        async def run(*args: P.args, **kwargs: P.kwargs) -> R:
            call = signature.bind(*args, **kwargs)
            call.apply_defaults()
            engine: BrainEngine = call.arguments["self"]
            scopes = [call.arguments[name] for name in names]
            async with engine._scope_gate.use(*scopes):
                if affect_scope := call.arguments.get("affect_scope"):
                    affect = engine._affect_scope(scopes[0], affect_scope)
                    if affect != scopes[0]:
                        engine._affect_users.setdefault(affect, set()).add(scopes[0])
                return await method(*args, **kwargs)

        return run

    return wrap


class BrainEngine:
    """Единая точка входа в автономный «мозг» агента (без зависимости от мессенджера)."""

    def __init__(
        self,
        store: StateStore,
        *,
        llm: LLMProvider | None = None,
        profile: PersonaProfile = DEFAULT_PROFILE,
        clock: ClockProvider | None = None,
        prior_provider: PriorProvider | None = None,
    ) -> None:
        self.store = store
        self._expectation_memory = ExpectationMemory(store)
        self._goals = ExperienceGoals(self._expectation_memory)
        self._scene_memory = SceneMemory(self._expectation_memory)
        self.profile = profile
        self.clock: ClockProvider = clock or SystemClock(profile.timezone)
        self._memory = UnifiedMemory(self._expectation_memory, self.clock)
        self._journal = MemoryJournal(store, self.clock)
        self._prospective = ProspectiveMemory(self._expectation_memory, self.clock)
        self.llm = llm

        self.emotions = AsyncEmotionalCore(store, profile=profile, clock=self.clock)
        self.modes = AsyncOrganismModes(
            store,
            clock=self.clock,
            custom_specs=profile.custom_modes,
        )
        self.appraiser = CognitiveAppraiser(llm, profile=profile, clock=self.clock) if llm is not None else None
        self.desire_engine = DesireEngine()
        self.decision_engine = DecisionEngine(
            threshold=profile.proactive_threshold,
            cooldown=timedelta(seconds=profile.proactive_cooldown_seconds),
        )
        self.pacing_engine = ResponsePacingEngine(
            min_delay_seconds=profile.pacing_min_delay_seconds,
            max_delay_seconds=profile.pacing_max_delay_seconds,
        )
        self.intentions = DurableIntentionEngine(store, clock=self.clock)
        self.prior_provider = prior_provider
        self.synapses = SynapticGraphEngine(store, clock=self.clock)
        # Лестница регулятора поведения (MATHSPEC §11) — по одному Governor на агента
        # (affect-скоуп = душа). Состояние in-memory: дрейф/отзывчивость сбрасываются
        # при рестарте движка (персистентность — отдельным инкрементом).
        self._governors: dict[str, Governor] = {}
        self.sleep_worker = SleepConsolidationWorker(store, self.synapses, self.modes, clock=self.clock)
        self.shadow_telemetry = AsyncShadowTelemetryStore(store)
        self.homeostasis = PersistentHomeostasisManager(store, clock=self.clock)
        self.sleep_worker.homeostasis = self.homeostasis
        self._warned_legacy_appraiser = False
        # character id -> (parent profile, stored sheet, effective profile)
        self._character_cache: dict[str, tuple[PersonaProfile, dict[str, Any], PersonaProfile]] = {}
        self.subagent_bus = SubAgentBus(self.homeostasis, llm=llm)
        self._scope_gate = ScopeGate()
        self._affect_users: dict[str, set[str]] = {}  # shared affect -> scopes seen using it

    def apply_profile(self, profile: PersonaProfile) -> None:
        """Горячее обновление профиля без пересоздания движка (PUT /v1/profile).
        PersonaProfile — frozen-данные, поэтому обновляются все ссылки и
        скаляры, захваченные компонентами при __init__."""
        self.profile = profile
        self.emotions.profile = profile
        if self.appraiser is not None:
            self.appraiser.profile = profile
        self.decision_engine.threshold = float(profile.proactive_threshold)
        self.decision_engine.cooldown = timedelta(
            seconds=profile.proactive_cooldown_seconds
        )
        # characters inherit from the engine profile: their cached effective profiles are stale now
        self._forget_characters()

    async def profile_for(self, scope_id: str, *, affect_scope: str | None = None) -> PersonaProfile:
        """Характер, с которым ядро обрабатывает ``scope_id`` (ADR-0003).

        Персонаж scope → персонаж его души (``affect_scope``) → характер тенанта
        по умолчанию (``__default__`` в пространстве тенанта) → профиль движка.
        """
        profile = await self._base_profile_for(scope_id, affect_scope)
        return await self._scene_profile(scope_id, profile)

    async def _scene_profile(self, scope_id: str, profile: PersonaProfile) -> PersonaProfile:
        if not profile.scene_clock or profile.clock != "wall":
            return profile
        # A location belongs to the pair, even when several pairs share one affect scope.
        # Cache only the sheet. Another worker can move the pair or clear its memory.
        reader = getattr(self.store, "get_scene_timezone", None)
        if reader is None:
            state = await self.store.get_expectation_state(scope_id) or {}
            zone = state.get("scene", {}).get("agent_timezone")
        else:
            zone = await reader(scope_id)
        if not zone or zone == profile.timezone:
            return profile
        return dataclasses.replace(profile, timezone=zone, locale_city_label=zone)

    async def _base_profile_for(self, scope_id: str, affect_scope: str | None) -> PersonaProfile:
        character_id = await self.store.get_scope_character(scope_id)
        if character_id is None and affect_scope and affect_scope != scope_id:
            character_id = await self.store.get_scope_character(affect_scope)
        if character_id is not None:
            return await self._character_profile(character_id)
        return await self._character_profile(tenant_default_id(scope_id))

    async def _character_profile(self, character_id: str) -> PersonaProfile:
        """Эффективный профиль персонажа (его лист поверх родителя); без листа — родитель.

        Another worker can edit, delete or rebind a character, so the stored sheet is read
        every time and only the composed profile is cached. Compare the sheet, not ``rev``:
        a deleted and recreated character starts from revision 1 again.
        """
        parent = (
            self.profile
            if is_default_id(character_id)
            else await self._character_profile(tenant_default_id(character_id))
        )
        record = await self.store.get_character(character_id)
        if record is None:
            return parent
        sheet = record["sheet"]
        cached = self._character_cache.get(character_id)
        if cached is not None and cached[0] is parent and cached[1] == sheet:
            return cached[2]
        profile = compose_profile(parent, sheet, character_id=character_id)
        if len(self._character_cache) >= 4096:
            self._character_cache.pop(next(iter(self._character_cache)))
        self._character_cache[character_id] = (parent, sheet, profile)
        return profile

    def _forget_characters(self) -> None:
        self._character_cache.clear()

    async def set_character(self, character_id: str, sheet: Mapping[str, Any]) -> dict[str, Any]:
        """Создаёт или заменяет лист характера; неверный лист не сохраняется (ValueError)."""
        cid = character_id.strip()
        if not cid:
            raise ValueError("character_id must not be empty")
        parent = (
            self.profile if is_default_id(cid) else await self._character_profile(tenant_default_id(cid))
        )
        effective = compose_profile(parent, sheet, character_id=cid)
        rev = await self.store.put_character(cid, validate_sheet(sheet))
        self._forget_characters()
        return {"character_id": cid, "rev": rev, "effective": profile_to_dict(effective)}

    async def get_character(self, character_id: str) -> dict[str, Any] | None:
        record = await self.store.get_character(character_id)
        if record is None:
            return None
        effective = await self._character_profile(character_id)
        return {
            "character_id": character_id,
            "sheet": record["sheet"],
            "rev": record["rev"],
            "effective": profile_to_dict(effective),
        }

    @_uses_scope("source_scope_id", "target_scope_id")
    async def inherit_character_line(
        self,
        source_scope_id: str,
        target_scope_id: str,
        *,
        alpha: float,
        threshold: float,
        prior: Mapping[str, float] | None = None,
        pressure: float = 0.0,
        character_id: str | None = None,
    ) -> dict[str, Any]:
        """Линия персонажа: новый инстанс наследует выученное поведение предка (MATHSPEC §11).

        Черты дрейфа предка смешиваются с приором среды
        (``child = α·parent + (1−α)·prior`` — ``inherit_traits``), затем сбрасываются
        плохо приспособленные (``maladaptation_reset``: ``max|t|·P > θ_r`` →
        ``t ← residual·t``). ``threshold`` (θ_r) выставляется относительно ``α`` —
        диапазон после наследования им ограничен (инвентарь калибровки, Фаза 0).
        Только агенты/NPC.
        """
        if source_scope_id == target_scope_id:
            raise ValueError("source and target must differ")
        src = await self.store.get_governor_state(source_scope_id)
        src_agent = (src or {}).get("agents", {}).get(source_scope_id)
        if not src_agent:
            raise ValueError(f"source agent {source_scope_id!r} has no learned state to inherit")
        parent_traits = {str(k): float(v) for k, v in (src_agent.get("drift") or {}).items()}
        child_traits = inherit_traits(parent_traits, dict(prior or {}), alpha=alpha)
        child_traits, did_reset = maladaptation_reset(child_traits, pressure, threshold=threshold)
        if not child_traits:
            raise ValueError("inheritance produced no traits to store")
        # Выученные веса синапсов наследуются тем же α (приор среды — свежий шаблон
        # DEFAULT_SYNAPSE_WEIGHTS); сброс плохо приспособленных относится к чертам
        # дрейфа выше. Веса сеются при создании контура ребёнка (свежий инстанс).
        parent_weights = await self.synapses.synapse_weights(source_scope_id)
        child_weights = inherit_traits(parent_weights, dict(DEFAULT_SYNAPSE_WEIGHTS), alpha=alpha)
        gov = Governor(DriftSchema(name=target_scope_id, axes=tuple(sorted(child_traits))))
        gov.observe(target_scope_id, drift_delta=child_traits)
        self._governors[target_scope_id] = gov
        await self.store.save_governor_state(target_scope_id, gov.export_state())
        await self.synapses.ensure_circuit(target_scope_id, initial_synapse_overrides=child_weights)
        if character_id is not None:
            await self.bind_scope(target_scope_id, character_id)
        stored = gov.export_state()["agents"][target_scope_id]["drift"]
        return {
            "source": source_scope_id,
            "target": target_scope_id,
            "alpha": alpha,
            "drift": stored,
            "maladaptation_reset": did_reset,
            "synapse_weights": await self.synapses.synapse_weights(target_scope_id),
        }

    @_uses_scope("scope_id")
    async def reset_maladapted_traits(
        self, scope_id: str, *, pressure: float, threshold: float
    ) -> dict[str, Any]:
        """Сброс плохо приспособленных черт агента (``maladaptation_reset``, MATHSPEC §11)."""
        saved = await self.store.get_governor_state(scope_id)
        agent = (saved or {}).get("agents", {}).get(scope_id)
        if saved is None or not agent:
            raise ValueError(f"agent {scope_id!r} has no learned state")
        traits = {str(k): float(v) for k, v in (agent.get("drift") or {}).items()}
        new_traits, did_reset = maladaptation_reset(traits, pressure, threshold=threshold)
        agent["drift"] = new_traits
        await self.store.save_governor_state(scope_id, saved)
        gov = self._governors.get(scope_id)
        if gov is not None:
            gov.import_state(saved)
        return {"scope_id": scope_id, "drift": new_traits, "maladaptation_reset": did_reset}

    async def effective_character_profile(self, character_id: str) -> PersonaProfile:
        """Эффективный характер персонажа (без листа — его родитель по каскаду)."""
        return await self._character_profile(character_id)

    async def delete_character(self, character_id: str) -> bool:
        deleted = await self.store.delete_character(character_id)
        self._forget_characters()
        return deleted

    @_uses_scope("scope_id")
    async def bind_scope(self, scope_id: str, character_id: str) -> None:
        """Привязывает scope к персонажу; неизвестный персонаж — ValueError."""
        if await self.store.get_character(character_id) is None:
            raise ValueError(f"Unknown character {character_id!r}")
        await self.store.bind_scope_character(scope_id, character_id)
        self._forget_characters()

    async def _ensure_binding(self, target_scope: str, character_id: str | None) -> None:
        if character_id is None:
            return
        if await self.store.get_scope_character(target_scope) != character_id:
            await self.bind_scope(target_scope, character_id)

    def _decision(self, profile: PersonaProfile) -> DecisionEngine:
        if profile is self.profile:
            return self.decision_engine
        return DecisionEngine(
            threshold=profile.proactive_threshold,
            cooldown=timedelta(seconds=profile.proactive_cooldown_seconds),
        )

    async def _governor_for(self, affect: str, profile: PersonaProfile) -> Governor:
        """One Governor per agent (affect scope = the soul); the drift schema is fixed at first use.

        The persisted snapshot (``brain_governor_states``) is loaded on first access
        and saved after every mutation, so drift and responsiveness survive restarts.
        """
        gov = self._governors.get(affect)
        if gov is None:
            gov = Governor(DriftSchema(name=affect, axes=tuple(profile.governor_axes)))
            saved = await self.store.get_governor_state(affect)
            if saved is not None:
                gov.import_state(saved)
            self._governors[affect] = gov
        return gov

    async def _governor_persist(self, affect: str) -> None:
        gov = self._governors.get(affect)
        if gov is not None:
            await self.store.save_governor_state(affect, gov.export_state())

    def _pacing(self, profile: PersonaProfile) -> ResponsePacingEngine:
        if profile is self.profile:
            return self.pacing_engine
        return ResponsePacingEngine(
            min_delay_seconds=profile.pacing_min_delay_seconds,
            max_delay_seconds=profile.pacing_max_delay_seconds,
        )

    async def _assess(
        self, user_input: str, history: Sequence[Mapping[str, Any]], profile: PersonaProfile
    ) -> Appraisal | None:
        """Оценка реплики с характером scope; совместима с подключёнными оценщиками
        без параметра ``profile`` (продукты подменяют ``engine.appraiser``)."""
        appraiser = self.appraiser
        assert appraiser is not None
        if profile is self.profile:
            return await appraiser.assess_event(user_input, history=history)
        try:
            params = list(inspect.signature(appraiser.assess_event).parameters.values())
        except (TypeError, ValueError):
            params = []
        if any(p.name == "profile" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
            return await appraiser.assess_event(user_input, history=history, profile=profile)
        if not self._warned_legacy_appraiser:
            self._warned_legacy_appraiser = True
            logger.warning(
                "Appraiser %s has no 'profile' parameter: characters share the engine's appraisal prompt",
                type(appraiser).__name__,
            )
        return await appraiser.assess_event(user_input, history=history)

    async def start(self) -> None:
        await self.store.initialize()

    async def shutdown(self) -> None:
        if self.llm is not None:
            await self.llm.aclose()
        await self.store.close()

    async def get_world_context(self, scope_id: str = "default") -> dict[str, Any]:
        profile = await self.profile_for(scope_id)
        utc_now = self.clock.now_utc()
        anchor: WorldStateAnchor = await self.store.get_world_anchor(scope_id)
        dual = anchor.format_dual_clock_context(
            utc_now=utc_now,
            agent_tz=profile.timezone,
            agent_city_label=profile.locale_city_label,
            language=profile.language,
            counterparty_quiet_hours=profile.counterparty_night_hours,
        )
        return {
            "scope_id": scope_id,
            "counterparty_location": anchor.counterparty_location,
            "counterparty_timezone": anchor.counterparty_timezone,
            "environment_cues": list(anchor.environment_cues),
            "updated_at": anchor.updated_at.isoformat() if anchor.updated_at else None,
            **({"agent_timezone": profile.timezone} if profile.scene_clock and profile.clock == "wall" else {}),
            **dual,
        }

    async def _commit_dialogue(self, scope_id: str, updated: dict[str, Any]) -> bool:
        # Older, third-party stores can still serve ordinary dialogue without expectations.
        if not hasattr(self.store, "commit_dialogue_state"):
            await self.store.save_dialogue_state(scope_id, updated)
            return True
        return await self.store.commit_dialogue_state(
            scope_id, updated, expected_revision=int(updated["revision"]) - 1
        )

    async def _record_observation(
        self, scope_id: str, event_id: str, user_input: str, at: datetime, signals: dict[str, Any] | None,
    ) -> dict[str, Any]:
        for _ in range(8):
            state = await self.store.get_dialogue_state(scope_id)
            updated = apply_user_turn(state, event_id=event_id, user_input=user_input, at=at)
            stage(updated, "observation", signals)
            if await self._commit_dialogue(scope_id, updated):
                return updated
        raise RuntimeError("Could not commit observation after concurrent dialogue changes")

    async def _lock_components(self, stack: AsyncExitStack, scope_id: str, affect: str) -> None:
        # Follow sleep's lock order. Always acquire component locks before the connection.
        await stack.enter_async_context(self.synapses._lock_for(scope_id))
        await stack.enter_async_context(self.modes.scope_lock(affect))
        await stack.enter_async_context(self.emotions._lock_for(affect))
        await stack.enter_async_context(self.homeostasis._lock_for(scope_id))

    async def _ingest_profile(
        self, scope_id: str, affect_scope: str | None, character_id: str | None,
    ) -> PersonaProfile:
        # Resolve a proposed binding without changing it or caching it as committed.
        if character_id is None:
            return await self.profile_for(scope_id, affect_scope=affect_scope)
        if await self.store.get_character(character_id) is None:
            raise ValueError(f"Unknown character {character_id!r}")
        if self._affect_scope(scope_id, affect_scope) != scope_id:
            character_id = await self.store.get_scope_character(scope_id) or character_id
        return await self._scene_profile(scope_id, await self._character_profile(character_id))

    @asynccontextmanager
    async def _appraisal_claim(self, store: AtomicIngestStore, ev: EmotionalEvent) -> AsyncIterator[bool]:
        """Only coordinate external calls. The permanent receipt lives in the ingest transaction."""
        owner = uuid4().hex
        delay = 0.01
        deadline = time.monotonic() + APPRAISAL_WAIT_SECONDS
        try:
            while True:
                status = await store.try_claim_appraisal(ev.session_sha256, ev.event_id, ev.input_sha256, owner)
                if status != "busy":
                    break
                if time.monotonic() >= deadline:
                    raise IngestRetryError("This event is being appraised by another worker; retry it later")
                await asyncio.sleep(delay)
                delay = min(0.25, delay * 2)
            if status not in ("duplicate", "claimed"):
                raise RuntimeError("Invalid appraisal claim result")
            yield status == "claimed"
        finally:
            # Includes cancellation while the database was granting the lease.
            try:
                await asyncio.shield(store.release_appraisal(ev.session_sha256, ev.event_id, owner))
            except Exception:
                logger.warning("Appraisal cleanup failed; lease will expire", exc_info=True)

    @asynccontextmanager
    async def _legacy_reservation(self, ev: EmotionalEvent) -> AsyncIterator[None]:
        """Preserve the pre-A1 retry contract for third-party stores without a unit of work."""
        try:
            yield
        except BaseException:
            try:
                await asyncio.shield(self.store.release_event(ev.session_sha256, ev.event_id))
            except BaseException:
                pass
            raise

    async def _duplicate_ingest(
        self, scope_id: str, event_id: str, affect_scope: str | None,
    ) -> dict[str, Any]:
        affect = self._affect_scope(scope_id, affect_scope)
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        return {
            "scope_id": scope_id,
            "event_id": event_id,
            "event_applied": False,
            "duplicate": True,
            "mode_event_applied": False,
            "appraisal": None,
            "fast_state": await self.emotions.get_emotional_state(affect, profile=profile),
            "neural_pulse": None,
            "response_pacing": None,
            "world_anchor": None,
            "dialogue_state": None,
            "scheduled_intention_id": None,
            "dominant_modes": [],
            "homeostasis": None,
            "fatigue": None,
            "governance": governance_trace(
                surface="ingest",
                decision_reason="duplicate",
                brakes=[BrakeSignal("idempotency", True, reason="duplicate")],
                # No module brake constrains event application (ADR-0006):
                # idempotency above is store mechanics, reported in the trace.
                brake_summary=collect_brakes([]),
            ),
        }

    @_uses_scope("scope_id")
    async def ingest_message(
        self,
        *,
        scope_id: str,
        event_id: str,
        user_input: str,
        history: Sequence[Mapping[str, Any]] = (),
        explicit_appraisal: Appraisal | None = None,
        affect_scope: str | None = None,
        character_id: str | None = None,
        game_hour: float | None = None,
        memory_cues: list[str] | None = None,
        memory_tick: int | None = None,
    ) -> dict[str, Any]:
        """Применяет реплику собеседника.

        ``affect_scope`` — «одна душа»: быстрые эмоции и 12 мод живут в этом скоупе
        (например, ``kristina:core``), общем для всех собеседников, а расписание,
        мир, диалог, синапсы, гомеостаз и обучение остаются в ``scope_id`` человека.
        Без него всё состояние живёт в ``scope_id``, как раньше.
        """
        labels = tags(memory_cues)
        validate_tick(memory_tick)
        utc_now = self.clock.now_utc()
        if game_hour is not None:
            game_hour = validate_game_hour(game_hour)
        affect = self._affect_scope(scope_id, affect_scope)
        ev = EmotionalEvent.from_message(scope_id, event_id, user_input)
        appraisal = explicit_appraisal
        needs_model = appraisal is None and self.appraiser is not None
        atomic = self.store if isinstance(self.store, AtomicIngestStore) else None
        async with AsyncExitStack() as stack:
            if atomic is not None:
                # Never hold a database transaction or component lock across model I/O.
                if needs_model:
                    if not await stack.enter_async_context(self._appraisal_claim(atomic, ev)):
                        return await self._duplicate_ingest(scope_id, event_id, affect_scope)
                    candidate = await self._ingest_profile(scope_id, affect_scope, character_id)
                    appraisal = await self._assess(user_input, history, candidate)

                await self._lock_components(stack, scope_id, affect)
                if character_id is not None:
                    stack.callback(self._forget_characters)
                await stack.enter_async_context(atomic.ingest_transaction(scope_id, affect))

            reserved = await self.store.try_reserve_event(
                (ev.session_sha256, ev.event_id, ev.input_sha256, utc_now.isoformat())
            )
            if not reserved:
                return await self._duplicate_ingest(scope_id, event_id, affect_scope)
            if atomic is None:
                await stack.enter_async_context(self._legacy_reservation(ev))

            profile = await self._ingest_profile(scope_id, affect_scope, character_id)
            if atomic is not None and needs_model and profile != candidate:
                raise IngestRetryError("Character profile changed during appraisal; retry the event")
            await self._ensure_binding(affect, character_id)
            if game_hour is not None and profile.clock == "game":
                await self.emotions.set_game_hour(affect, game_hour, profile=profile)
            await self.homeostasis.prepare_ingest_gate(scope_id)
            if atomic is None and needs_model:
                appraisal = await self._assess(user_input, history, profile)
            _hm_used_llm = appraisal is not None

            reaction = appraisal.reaction if appraisal else "neutral"
            intensity = appraisal.intensity if appraisal else 0.35
            reflection = appraisal.reflection if appraisal else None

            schedule = await self.store.get_proactive_schedule(scope_id)
            hours_since = (
                max(0.0, (utc_now - schedule.last_user_activity).total_seconds() / 3600.0)
                if schedule.last_user_activity
                else 0.0
            )

            if affect != scope_id:
                # Одиночество души считается от последнего контакта с кем угодно.
                hours_since = await self._hours_since_any_contact(affect, utc_now)
            fast_state = await self.emotions.evolve(
                affect,
                context={"hours_since_contact": hours_since},
                reaction=reaction,
                intensity=intensity,
                reflection=reflection,
                # журнал emotional_message_events уже пополнен ранним резервом
                event=None,
                profile=profile,
            )

            mode_applied = await self.modes.apply_message_event(
                scope_id=affect,
                session_sha256=ev.session_sha256,
                event_id=ev.event_id,
                input_sha256=ev.input_sha256,
                kinds=[reaction],
                at=utc_now,
                custom_specs=profile.custom_modes,
            )

            # Обновляем якорь физического мира собеседника, если в реплике обнаружены локация/таймзона/детали окружения
            anchor = await self.store.get_world_anchor(scope_id)
            if fast_state.get("event_applied", False) and appraisal is not None:
                if appraisal.detected_location or appraisal.detected_timezone or appraisal.environment_cue:
                    anchor = anchor.merge_signal(
                        location=appraisal.detected_location,
                        timezone_name=appraisal.detected_timezone,
                        environment_cue=appraisal.environment_cue,
                        at=utc_now,
                    )
                    await self.store.upsert_world_anchor(anchor)

            scheduled_intention = None
            if (
                fast_state.get("event_applied", False)
                and appraisal is not None
                and appraisal.interest_action == "open"
                and appraisal.intensity >= 0.6
            ):
                scheduled_intention = await self.intentions.schedule(
                    scope_id=scope_id,
                    source_event_id=event_id,
                    kind="topic_followup",
                    topic=appraisal.topic,
                    plan={"source_quote": appraisal.source_quote, "reaction": appraisal.reaction},
                )

            learning_outcome: dict[str, Any] | None = None
            if profile.adaptive_learning and fast_state.get("event_applied", False):
                learning_outcome = await self._evaluate_contact(
                    scope_id, schedule, utc_now, profile=profile, reply=(reaction, intensity),
                )

            if fast_state.get("event_applied", False) and affect != scope_id:
                await self._touch_affect_contact(affect, utc_now)

            if fast_state.get("event_applied", False):
                # utc_now precedes the model call: a quicker event or a claim may be newer.
                await self.store.upsert_proactive_schedule(
                    ProactiveScheduleRecord(
                        scope_id=scope_id,
                        last_user_activity=_latest(schedule.last_user_activity, utc_now),
                        last_proactive_at=schedule.last_proactive_at,
                        next_opportunity_at=_latest(
                            schedule.next_opportunity_at,
                            utc_now + timedelta(seconds=profile.proactive_cooldown_seconds),
                        ),
                        proactive_count_24h=schedule.proactive_count_24h,
                        recent_intentions=schedule.recent_intentions,
                    )
                )

            dual_clock = anchor.format_dual_clock_context(
                utc_now=utc_now,
                agent_tz=profile.timezone,
                agent_city_label=profile.locale_city_label,
                language=profile.language,
                counterparty_quiet_hours=profile.counterparty_night_hours,
            )
            recent_intentions_list = await self.intentions.list_for_scope(scope_id, limit=3)
            intention_line = self.intentions.format_prompt_context(recent_intentions_list)
            artifacts = await self.store.list_artifacts(scope_id, limit=1)
            artifact_line = artifacts[0].format_for_prompt() if artifacts else ""
            extra_lines = [x for x in (dual_clock["prompt_line"], intention_line, artifact_line) if x]
            if extra_lines:
                fast_state = dict(fast_state)
                fast_state["for_llm"] = f"{fast_state['for_llm']} {' '.join(extra_lines)}"

            mode_snap = await self.modes.snapshot(affect, custom_specs=profile.custom_modes)
            chem = NeuromodulatorField.from_brain_state(
                fast_state,
                mode_snap,
                is_quiet_hours=bool(fast_state["is_night"] or dual_clock["counterparty_is_night"]),
            )
            stim_map: dict[str, float] = {}
            if reaction == "warmth":
                stim_map["sensor_warmth"] = intensity
            elif reaction == "curiosity":
                stim_map["sensor_curiosity"] = intensity
            elif reaction in ("frustration", "concern"):
                stim_map["sensor_conflict"] = intensity
            _vc, _vp, _hm_telemetry = await self.homeostasis.record_ingest_step(
                scope_id=scope_id,
                stim_map=stim_map,
                chem_dict=chem.to_dict(),
                used_llm=_hm_used_llm,
                causal_id=event_id,
            )
            chem = chem.with_homeostasis(v_cognitive=_vc, v_plasticity=_vp)
            neural_pulse = await self.synapses.propagate_stimuli(stim_map, chem, scope_id=scope_id, at=utc_now)
            pacing = self._pacing(profile).calculate(fast_state, user_input_length=len(user_input))
            dominant_modes = await self.modes.dominant(affect, limit=3, custom_specs=profile.custom_modes)

            _event_applied = bool(fast_state.get("event_applied", False))
            _gov_brakes = [
                BrakeSignal("idempotency", fired=False),
                BrakeSignal(
                    "event_applied",
                    fired=not _event_applied,
                    reason=None if _event_applied else "skipped",
                ),
                BrakeSignal("llm_appraisal", fired=_hm_used_llm, value=_hm_used_llm),
            ]
            governance = governance_trace(
                surface="ingest",
                decision_reason=None if _event_applied else "skipped",
                brakes=_gov_brakes,
                # No module brake constrains event application (ADR-0006).
                brake_summary=collect_brakes([]),
            )
            result: dict[str, Any] = {
                "scope_id": scope_id,
                "event_id": event_id,
                "event_applied": bool(fast_state.get("event_applied", False)),
                "mode_event_applied": mode_applied,
                "appraisal": {
                    "reaction": appraisal.reaction,
                    "intensity": appraisal.intensity,
                    "topic": appraisal.topic,
                    "interest_action": appraisal.interest_action,
                    "reflection": appraisal.reflection,
                    "detected_location": appraisal.detected_location,
                    "detected_timezone": appraisal.detected_timezone,
                    "environment_cue": appraisal.environment_cue,
                }
                if appraisal
                else None,
                "fast_state": fast_state,
                "neural_pulse": neural_pulse,
                "response_pacing": {
                    "delay_seconds": pacing.delay_seconds,
                    "verbosity_hint": pacing.verbosity_hint,
                    "sensory_curiosity_high": pacing.sensory_curiosity_high,
                    "mood": pacing.mood,
                },
                "world_anchor": {
                    "counterparty_location": anchor.counterparty_location,
                    "counterparty_timezone": anchor.counterparty_timezone,
                    "environment_cues": list(anchor.environment_cues),
                    **dual_clock,
                },
                "scheduled_intention_id": scheduled_intention.intention_id if scheduled_intention else None,
                "dominant_modes": [
                    {"name": m.name, "amplitude": m.amplitude, "baseline": m.baseline, "deviation": m.deviation}
                    for m in dominant_modes
                ],
                "homeostasis": _hm_telemetry,
                "fatigue": fatigue_from_telemetry(_hm_telemetry, profile.language),
                "learning_outcome": learning_outcome,
                "governance": governance,
            }
            # Cues trigger recall of prior knowledge, never evidence about the new input.
            routing = profile.memory_routing
            if (profile.memory_neurons or routing or profile.memory_coordinator) and _event_applied:
                result["memory"] = await self._memory.recall(
                    scope_id, cues=labels, tick=memory_tick, automatic=True, chem=chem,
                    coordinated=profile.memory_coordinator, reappraise=profile.memory_reappraisal,
                    routing=routing, inferred=question_cues(user_input) if routing else None,
                )
            # Only a completed ingest can become evidence. Publish it as the final write.
            signals = sense(user_input, labels, reaction=reaction) if routing else None
            if profile.memory_reflection and signals is not None:
                if claim := claim_signal(scope_id, user_input, subject=profile.memory_desire):
                    signals["claim"] = claim
            if (profile.memory_reappraisal and signals is not None and reaction in {"warmth", "frustration"}
                    and type(intensity) in (int, float) and 0 <= intensity <= 1):
                signals["valence"] = intensity if reaction == "warmth" else -intensity
            dialogue = (
                await self._record_observation(scope_id, event_id, user_input, utc_now, signals)
                if _event_applied
                else await self.store.get_dialogue_state(scope_id) or empty_dialogue_state()
            )
            result["dialogue_state"] = {k: v for k, v in dialogue.items() if k != "_memory_signals"}
            return result

    async def preview_proactive(
        self,
        scope_id: str = "default",
        *,
        variants: list[dict[str, Any]] | None = None,
        memory_cues: list[str] | None = None,
        game_hour: float | None = None,
        affect_scope: str | None = None,
    ) -> dict[str, Any]:
        """Compare outreach policies on one snapshot. No ticks, reservations or transport."""
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        request = PreviewRequest.model_validate(
            {"game_hour": game_hour, "memory_cues": memory_cues, **({"variants": variants} if variants is not None else {})}
        )
        labels = tags(request.memory_cues)
        if not isinstance(self.store, SnapshotStore):
            raise RuntimeError("preview requires read_snapshot support")
        affect = self._affect_scope(scope_id, affect_scope)
        async with self.store.read_snapshot():
            as_of = self.clock.now_utc()
            # Resolve character inheritance and scene time with private, initially
            # empty caches. This reader borrows the connection and never owns it.
            reader = BrainEngine(self.store, profile=self.profile, clock=FixedClock(as_of))
            frame = await reader._policy_snapshot(scope_id, affect, as_of, request.game_hour)
            reading = None
            if frame.profile.memory_reappraisal:
                # All variants reconsider the same evidence known now, including future projections.
                fast = reader.emotions.project_state(
                    affect, frame.fast, at=as_of, profile=frame.profile,
                    hours_since_contact=_contact_gap(frame.affect_schedule, as_of),
                )
                modes = reader.modes.project_states(frame.modes, at=as_of, custom_specs=frame.profile.custom_modes)
                field = NeuromodulatorField.from_brain_state(
                    fast, modes, is_quiet_hours=bool(fast["is_night"] or _dual_clock(
                        frame.anchor, frame.profile, as_of,
                    )["counterparty_is_night"]),
                )
                energy = (await reader.homeostasis.load_state(scope_id)).energy
                packet = await reader._memory.recall(
                    scope_id, cues=labels, automatic=True, routing=True, coordinated=True, reappraise=True,
                    chem=field.with_homeostasis(v_cognitive=energy.v_cognitive, v_plasticity=energy.v_plasticity),
                )
                reading = packet["reappraisal"]
                if frame.profile.memory_revisit:
                    reading = await focus(self.store, scope_id, packet, frame.dialogue, as_of)

        # No open transaction, model, live engine caches or further I/O per variant.
        return {
            "scope_id": scope_id, "preview": True, "as_of": as_of.isoformat(),
            "variants": [reader._project_variant(affect, frame, item, reading) for item in request.variants],
        }

    async def _policy_snapshot(
        self, scope_id: str, affect: str, as_of: datetime, game_hour: float | None,
    ) -> PolicySnapshot:
        profile = await self.profile_for(scope_id, affect_scope=affect)
        schedule = await self.store.get_proactive_schedule(scope_id)
        shared = schedule if scope_id == affect else await self.store.get_proactive_schedule(affect)
        fast = await self.store.load_fast_state(affect)
        if game_hour is not None and profile.clock == "game":
            fast = {**(fast or {}), "game_clock": {"hour": game_hour, "at": as_of.isoformat()}}
        multiplier = None
        fired: dict[str, datetime | None] = {}
        if profile.adaptive_learning or profile.neural_gates_in_decisions:
            neurons, synapses, _ = await self.synapses._load_circuit(scope_id, at=as_of)
            if profile.adaptive_learning:
                multiplier = outreach_multiplier(
                    {k: v.weight for k, v in synapses.items()}, DEFAULT_SYNAPSE_WEIGHTS, profile.learning_max_outreach_shift
                )
            if profile.neural_gates_in_decisions:
                fired = {k: v.last_fired_at for k, v in neurons.items() if v.kind == "motor_gate"}
        return PolicySnapshot(
            as_of=as_of, profile=profile, schedule=schedule, affect_schedule=shared,
            anchor=await self.store.get_world_anchor(scope_id),
            dialogue=await self.store.get_dialogue_state(scope_id),
            fast=fast, modes=await self.store.load_modes(affect), fired=fired, multiplier=multiplier,
            homeostasis=await self.store.get_homeostasis_state(scope_id) if profile.homeostasis_in_decisions else None,
            governor=await self.store.get_governor_state(affect) if profile.governor_in_decisions else None,
        )

    def _project_variant(
        self, affect: str, frame: PolicySnapshot, variant: PreviewVariant, reading: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        at = frame.as_of + timedelta(hours=variant.hours_ahead)
        profile = dataclasses.replace(
            frame.profile, **variant.model_dump(exclude={"name", "hours_ahead"}, exclude_none=True),
        )
        hours = _contact_gap(frame.schedule, at)
        fast = self.emotions.project_state(
            affect, frame.fast, at=at, profile=profile, hours_since_contact=_contact_gap(frame.affect_schedule, at),
        )
        modes = self.modes.project_states(frame.modes, at=at, custom_specs=profile.custom_modes)
        projection = self.modes.projection_from(modes)
        dual = _dual_clock(frame.anchor, profile, at)
        signals = None
        if profile.homeostasis_in_decisions:
            chem = NeuromodulatorField.from_brain_state(fast, modes, is_quiet_hours=bool(fast["is_night"]))
            state = ScopeHomeostasisState.from_dict(frame.homeostasis) if frame.homeostasis else ScopeHomeostasisState()
            signals = self.homeostasis.signals_from_state(state, chem.to_dict())
        report, gates, drive = self._policy_report(
            profile, frame.schedule, fast, projection, dual, at, hours, frame.multiplier, frame.fired, signals,
        )
        governor = None
        if profile.governor_in_decisions:
            governor = Governor(DriftSchema(name=affect, axes=tuple(profile.governor_axes)))
            if frame.governor is not None:
                governor.import_state(frame.governor)
        decision, silence, _, intervention = self._govern_outreach(
            profile, affect, report, fast, projection, dual, at, hours,
            dialogue_proactive_block_reason(frame.dialogue, at), gates, drive, governor,
        )
        detail = None
        if reading is not None:
            decision, detail = reconsider(decision, report, profile, reading, at=at)
        return {
            **({"memory": {"reappraisal": detail}} if detail is not None else {}),
            "name": variant.name, "hours_ahead": variant.hours_ahead, "at": at.isoformat(),
            "proactive_threshold": profile.proactive_threshold,
            "enable_slow_modes_in_decisions": profile.enable_slow_modes_in_decisions,
            "effective_decision": _decision_data(decision, profile),
            "silence_reason": silence,
            "baseline": dataclasses.asdict(report.baseline),
            "shadow": dataclasses.asdict(report.shadow),
            "governor_intervention": intervention["intervention"] if intervention else None,
        }

    def _policy_report(
        self, profile: PersonaProfile, schedule: ProactiveScheduleRecord, fast_state: dict[str, Any],
        projection: OrganismProjection, dual_clock: dict[str, Any], utc_now: datetime,
        hours_since_contact: float, multiplier: float | None, fired: Mapping[str, datetime | None],
        signals: dict[str, Any] | None,
    ) -> tuple[ShadowDecisionReport, dict[str, Any], dict[str, Any]]:
        """Shared, side-effect free policy for both the live tick and a projected decision."""
        ctx = {
            "hours_since_contact": hours_since_contact,
            "last_proactive": schedule.last_proactive_at,
            "proactive_count_24h": outreach.attempts(schedule, utc_now),
            "is_night": fast_state["is_night"],
            "counterparty_is_night": dual_clock["counterparty_is_night"],
        }

        if multiplier is not None:
            ctx["learned_outreach_multiplier"] = multiplier

        neural_gates: dict[str, Any] = {"enabled": bool(profile.neural_gates_in_decisions)}
        if profile.neural_gates_in_decisions:
            urgent_at = fired.get(URGENT_GATE)
            creative_at = fired.get(CREATIVE_GATE)
            urgent_hold = _gate_active(
                urgent_at, utc_now, timedelta(hours=profile.urgent_gate_hold_hours)
            )
            creative_active = _gate_active(
                creative_at, utc_now, timedelta(hours=profile.creative_gate_window_hours)
            )
            share_boost = profile.creative_gate_share_boost if creative_active else 0.0
            ctx["urgent_gate_active"] = urgent_hold
            ctx["creative_gate_share_boost"] = share_boost
            neural_gates.update(
                urgent_hold=urgent_hold,
                urgent_last_fired_at=urgent_at.isoformat() if urgent_at else None,
                creative_active=creative_active,
                creative_last_fired_at=creative_at.isoformat() if creative_at else None,
                share_boost=share_boost,
            )

        homeostatic_drive: dict[str, Any] = {"enabled": bool(profile.homeostasis_in_decisions)}
        if signals is not None:
            hold_reason: str | None = None
            if signals["regime"] == CognitiveRegime.PROTECTIVE_TORPOR.value:
                hold_reason = "homeostatic_torpor"
            elif signals["regime"] == CognitiveRegime.BIOROBOT_REFLEX.value:
                hold_reason = "homeostatic_biorobot"
            elif signals["gaba"] >= profile.gaba_outreach_brake:
                hold_reason = "gaba_brake"
            if hold_reason is not None:
                ctx["homeostatic_hold_reason"] = hold_reason
            homeostatic_drive.update(signals, hold_reason=hold_reason)

        report: ShadowDecisionReport = evaluate_with_shadow(
            self.desire_engine,
            self._decision(profile),
            fast_state,
            projection,
            context=ctx,
            now=utc_now,
        )

        return report, neural_gates, homeostatic_drive

    def _govern_outreach(
        self, profile: PersonaProfile, affect: str, report: ShadowDecisionReport, fast_state: dict[str, Any],
        projection: OrganismProjection, dual_clock: dict[str, Any], utc_now: datetime, hours_since_contact: float,
        dialogue_block: str | None, neural_gates: dict[str, Any], homeostatic_drive: dict[str, Any],
        governor: Governor | None,
    ) -> tuple[AutonomousDecision, str, BrakeSummary, dict[str, Any] | None]:
        effective: AutonomousDecision = (
            report.shadow if profile.enable_slow_modes_in_decisions else report.baseline
        )
        silence = self._silence_reason(
            profile,
            dialogue_block=dialogue_block,
            decision_reason=effective.reason,
            fast_state=fast_state,
            counterparty_is_night=bool(dual_clock["counterparty_is_night"]),
            hours_since_contact=hours_since_contact,
            projection=projection,
            now=utc_now,
        )
        if dialogue_block is not None and effective.action == "message":
            effective = AutonomousDecision(
                action="none",
                intention=None,
                score=0.0,
                reason=dialogue_block,
            )

        # Unified brake seam (ADR-0008 step 1): the module verdicts this decision
        # consulted, aggregated through collect_brakes. Built before the send
        # commit below because the §11 ladder consumes it (step 2).
        _gov_verdicts = [
            HomeostasisBrake(
                homeostatic_drive.get("hold_reason"), gaba=homeostatic_drive.get("gaba")
            ).evaluate(),
            DialogueBrake(dialogue_block).evaluate(),
            GateBrake(bool(neural_gates.get("urgent_hold", False))).evaluate(),
            AutonomyBrake(effective.action, effective.reason).evaluate(),
        ]
        _gov_summary = collect_brakes(_gov_verdicts)
        # Лестница §11 за флагом тенанта (ADR-0008 шаг 2): составное решение —
        # лестница дрейфа × пол тормозов (dominant_level).
        governor_decision: dict[str, Any] | None = None
        if governor is not None:
            gd = governor.decide(
                affect, dominant_level=_gov_summary.dominant_level
            )
            governor_decision = {
                "intervention": gd.intervention.value,
                "axis": gd.axis,
                "drift": gd.drift,
                "max_tokens": gd.max_tokens,
                "allowed_tools": list(gd.allowed_tools),
                "hint": gd.hint,
                "receipt_sha256": gd.receipt_sha256,
            }
            # Политика PAUSE (§11: агент приостановлен): приостановленный агент
            # не пишет первым — отправка удерживается до спада дрейфа.
            if gd.intervention is Intervention.PAUSE and effective.action == "message":
                effective = AutonomousDecision(
                    action="none",
                    intention=None,
                    score=0.0,
                    reason="governor_pause",
                )

        return effective, silence, _gov_summary, governor_decision

    @_uses_scope("scope_id")
    async def heartbeat_tick(
        self,
        scope_id: str = "default",
        *,
        commit_proactive_send: bool = False,
        affect_scope: str | None = None,
        character_id: str | None = None,
        game_hour: float | None = None,
        memory_cues: list[str] | None = None,
        memory_tick: int | None = None,
        quiet_attention: Callable[[dict[str, Any], dict[str, Any], datetime], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Решает, писать ли первым. commit_proactive_send резервирует попытку.

        Даже без резерва это рабочий такт. Для сравнения используйте preview_proactive.
        После отправки передайте reservation_id и квитанцию в confirm_proactive_delivery.
        """
        labels = tags(memory_cues)
        validate_tick(memory_tick)
        utc_now = self.clock.now_utc()
        if game_hour is not None:
            game_hour = validate_game_hour(game_hour)
        affect = self._affect_scope(scope_id, affect_scope)
        # character_id belongs to the soul when there is one (one soul, many relationships)
        await self._ensure_binding(affect, character_id)
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        if game_hour is not None and profile.clock == "game":
            await self.emotions.set_game_hour(affect, game_hour, profile=profile)
        schedule = await self.store.get_proactive_schedule(scope_id)
        anchor = await self.store.get_world_anchor(scope_id)
        dialogue_state = await self.store.get_dialogue_state(scope_id)
        dialogue_block = dialogue_proactive_block_reason(dialogue_state, utc_now)

        hours_since_contact = _contact_gap(schedule, utc_now)
        affect_hours = (
            hours_since_contact
            if affect == scope_id
            else await self._hours_since_any_contact(affect, utc_now)
        )
        fast_state = await self.emotions.evolve(
            affect,
            context={"hours_since_contact": affect_hours},
            profile=profile,
        )
        projection = await self.modes.project(affect, at=utc_now, custom_specs=profile.custom_modes)
        dual_clock = _dual_clock(anchor, profile, utc_now)
        multiplier = None
        learning: dict[str, Any] = {"enabled": bool(profile.adaptive_learning)}
        if profile.adaptive_learning:
            learning["outcome"] = await self._evaluate_ignored_outcome(scope_id, utc_now, profile=profile)
            weights = await self.synapses.synapse_weights(scope_id)
            multiplier = outreach_multiplier(
                weights, DEFAULT_SYNAPSE_WEIGHTS, profile.learning_max_outreach_shift
            )
            learning["outreach_multiplier"] = multiplier

        fired = await self.synapses.gate_last_fired(scope_id) if profile.neural_gates_in_decisions else {}
        signals = None
        if profile.homeostasis_in_decisions:
            hb_chem = NeuromodulatorField.from_brain_state(
                fast_state, await self.modes.snapshot(affect, custom_specs=profile.custom_modes), is_quiet_hours=bool(fast_state.get("is_night"))
            )
            signals = await self.homeostasis.decision_signals(scope_id, hb_chem.to_dict())

        # Attention can wake up on a quiet tick. It has no permission to send a
        # message, consume a slot or confer eligibility on a world action.
        memory: dict[str, Any] | None = None
        if profile.memory_neurons or profile.memory_routing or profile.memory_coordinator:
            modes = await self.modes.snapshot_readonly(affect, at=utc_now, custom_specs=profile.custom_modes)
            field = NeuromodulatorField.from_brain_state(
                fast_state, modes, is_quiet_hours=bool(fast_state["is_night"] or dual_clock["counterparty_is_night"]),
            )
            energy = (await self.homeostasis.load_state(scope_id)).energy
            field = field.with_homeostasis(v_cognitive=energy.v_cognitive, v_plasticity=energy.v_plasticity)
            rest = None
            if profile.memory_revisit and not commit_proactive_send and not labels and memory_tick is None:
                rest = await revisit(
                    self.store, scope_id, utc_now, mood=fast_state["state"] if profile.memory_desire else None,
                    priority=profile.memory_priority, criteria=profile.memory_criteria, pause=profile.memory_pause,
                    timing=profile.memory_timing, habit=profile.memory_habit, preference=profile.memory_preference,
                    values=profile.memory_values,
                )
            memory = await self._memory.recall(
                scope_id, cues=labels, tick=memory_tick, automatic=True, chem=field, routing=profile.memory_routing,
                coordinated=profile.memory_coordinator, reappraise=profile.memory_reappraisal,
            )
            if profile.memory_revisit:
                if rest is not None:
                    if profile.memory_desire:
                        summary = rest.pop("desire", {
                            "status": "defer" if rest["status"] == "defer" else "none",
                            "reason": rest.get("reason", "no_memory"),
                        })
                        stale = rest.pop("desire_revision", memory["revision"]) != memory["revision"]
                        if stale:
                            summary = {"status": "defer", "reason": "changed_revision"}
                        memory["desire"] = summary
                        if profile.memory_priority:
                            choice = rest.pop("priority", summary)
                            memory["priority"] = summary if stale else choice
                    memory["revisit"] = rest
                memory["reappraisal"] = await focus(self.store, scope_id, memory, dialogue_state, utc_now)

            # Optional host attention stays inside the offline turn, before the policy decision.
            if quiet_attention and not commit_proactive_send and not labels and memory_tick is None:
                await quiet_attention(memory, fast_state, utc_now)

        report, neural_gates, homeostatic_drive = self._policy_report(
            profile, schedule, fast_state, projection, dual_clock, utc_now, hours_since_contact, multiplier, fired, signals,
        )

        await self.shadow_telemetry.record_once(
            kind="proactive",
            scope=scope_id,
            opportunity_at=utc_now,
            observed_at=utc_now,
            projection=projection,
            report=report,
        )

        governor = await self._governor_for(affect, profile) if profile.governor_in_decisions else None
        effective, silence, _gov_summary, governor_decision = self._govern_outreach(
            profile, affect, report, fast_state, projection, dual_clock, utc_now, hours_since_contact,
            dialogue_block, neural_gates, homeostatic_drive, governor,
        )
        if governor is not None:
            await self._governor_persist(affect)

        expected_revision = None
        if profile.memory_reappraisal and memory is not None:
            # Reconsider only the proposal that survived all existing gates. Nothing is reserved yet.
            expected_revision = memory["revision"]
            effective, memory["reappraisal"] = reconsider(
                effective, report, profile, memory["reappraisal"], at=utc_now,
            )

        reservation_id = None
        if commit_proactive_send and effective.action == "message":
            slot = await self._reserve_outreach(
                scope_id, affect, effective.intention or "talk", profile, utc_now, expected_revision=expected_revision,
                expected_dialogue=(dialogue_state or {}).get("revision", 0) if profile.memory_revisit else None,
            )
            if slot["claimed"]:
                reservation_id = slot["reservation_id"]
            else:
                effective = AutonomousDecision(action="none", intention=None, score=0.0, reason=slot["reason"])

        if profile.memory_pause and memory is not None and commit_proactive_send:
            reading = memory["reappraisal"]
            status = "no_proposal" if effective.reason in {"impulse_too_weak", "no_desire", "wants_space"} else "blocked"
            receipt: dict[str, Any] = {"status": status, "reason": effective.reason}
            if reading["control"] == "message" and reading["changed"]:
                if reading["choice"] == "decline" and effective.reason == "memory_decline":
                    receipt = await register_decline(
                        self.store, scope_id, affect, utc_now, memory, (dialogue_state or {}).get("revision", 0),
                        self._decision(profile).max_proactive_per_24h,
                    )
                else:
                    receipt = {"status": "undecided", "reason": effective.reason}
            elif reading["control"] == "message":
                receipt = {"status": "reserved" if reservation_id else "blocked", "reason": effective.reason}
            memory["priority"] = {"status": "defer", "reason": "outreach_tick", "pause": {"silence": receipt}}

        for_llm = fast_state["for_llm"]
        if dual_clock["prompt_line"]:
            for_llm = f"{for_llm} {dual_clock['prompt_line']}"

        _hb_hm = await self.homeostasis.record_heartbeat(
            scope_id=scope_id,
            chem_dict={},
            is_quiet=bool(fast_state.get('is_night', False)),
        )
        fatigue = fatigue_from_telemetry(_hb_hm, profile.language)
        if fatigue is not None and fatigue["level"] in ("tired", "exhausted"):
            for_llm = f"{for_llm} {fatigue['for_llm']}"
        if profile.adaptive_learning and bool(fast_state.get("is_night", False)):
            learning["auto_sleep"] = await self._maybe_auto_sleep(
                scope_id, utc_now, affect_scope=affect, profile=profile
            )
        _gov_brakes = [
            BrakeSignal(
                "homeostasis",
                homeostatic_drive.get("hold_reason") is not None,
                reason=homeostatic_drive.get("hold_reason"),
            ),
            BrakeSignal("dialogue_block", dialogue_block is not None, reason=dialogue_block),
            BrakeSignal(
                "neural_gate_urgent",
                bool(neural_gates.get("urgent_hold", False)),
                value=bool(neural_gates.get("urgent_hold", False)),
            ),
            BrakeSignal(
                "neural_gate_creative",
                bool(neural_gates.get("creative_active", False)),
                value=bool(neural_gates.get("creative_active", False)),
            ),
            BrakeSignal("decision_hold", effective.action == "none", reason=effective.reason),
        ]
        governance = governance_trace(
            surface="heartbeat",
            decision_reason=effective.reason,
            brakes=_gov_brakes,
            brake_summary=_gov_summary,
        )
        return {
            "scope_id": scope_id,
            **({"memory": memory} if memory is not None else {}),
            **({"reservation_id": reservation_id} if reservation_id else {}),
            "effective_decision": _decision_data(effective, profile),
            "world_clock": dual_clock,
            "silence_reason": silence,
            "shadow_comparison": {
                "decision_changed": report.decision_changed,
                "max_abs_score_delta": report.max_abs_score_delta,
                "baseline_action": report.baseline.action,
                "shadow_action": report.shadow.action,
                "shifted_modes": list(projection.shifted_modes),
            },
            "fast_state_for_llm": for_llm,
            "mood": self._pacing(profile).calculate(fast_state).mood,
            "homeostasis": _hb_hm,
            "fatigue": fatigue,
            "learning": learning,
            "neural_gates": neural_gates,
            "homeostatic_drive": homeostatic_drive,
            "governance": governance,
            "governor_decision": governor_decision,
        }

    def _contacts(self) -> ProactiveContactStore:
        if not isinstance(self.store, ProactiveContactStore):
            raise RuntimeError("proactive reservations require a transactional ProactiveContactStore")
        return self.store

    async def _reserve_outreach(
        self, scope: str, affect: str, intention: str, profile: PersonaProfile, at: datetime,
        *, expected_revision: int | None = None, expected_dialogue: int | None = None,
    ) -> dict[str, Any]:
        contacts = self._contacts()
        async with contacts.ingest_transaction(scope, affect):
            # Recheck under the same lock as incoming messages and other claims.
            if expected_revision is not None:
                current = await self.store.get_expectation_state(scope) or {}
                if current.get("rev", 0) != expected_revision:
                    return {"scope_id": scope, "claimed": False, "reason": "memory_revision_changed"}
            dialogue = await self.store.get_dialogue_state(scope)
            if expected_dialogue is not None and (dialogue or {}).get("revision", 0) != expected_dialogue:
                return {"scope_id": scope, "claimed": False, "reason": "dialogue_revision_changed"}
            block = dialogue_proactive_block_reason(dialogue, at)
            if block is not None:
                return {"scope_id": scope, "claimed": False, "reason": block}
            schedule = await self.store.get_proactive_schedule(scope)
            if outreach.attempts(schedule, at) >= self._decision(profile).max_proactive_per_24h:
                return {"scope_id": scope, "claimed": False, "reason": "daily_limit"}
            claimed = await self.store.try_claim_proactive_slot(
                scope, claimed_at=at,
                next_opportunity_at=at + timedelta(seconds=profile.proactive_cooldown_seconds),
                cutoff_24h=at - timedelta(hours=24),
                recent_intentions=(*schedule.recent_intentions[-9:], intention),
            )
            if not claimed:
                return {"scope_id": scope, "claimed": False, "reason": "cooldown"}
            await outreach.supersede_pending(contacts, scope)
            key = uuid4().hex
            await contacts.save_proactive_contact(ProactiveContact(scope, key, affect, "pending", at))
            return {"scope_id": scope, "claimed": True, "reason": "claimed", "reservation_id": key}

    @_uses_scope("scope_id")
    async def cancel_proactive_slot(self, scope_id: str, *, reservation_id: str) -> dict[str, Any]:
        """Close a failed attempt without refunding the attempt limit or teaching the engine."""
        contacts = self._contacts()
        async with contacts.ingest_transaction(scope_id, scope_id):
            contact = await outreach.reservation(contacts, scope_id, reservation_id)
            if contact.status not in ("pending", "cancelled"):
                raise ValueError(f"reservation is {contact.status}")
            applied = contact.status == "pending"
            if applied:
                await contacts.save_proactive_contact(dataclasses.replace(contact, status="cancelled"))
            return {
                "scope_id": scope_id, "reservation_id": reservation_id,
                "applied": applied, "duplicate": not applied,
            }

    @_uses_scope("scope_id")
    async def confirm_proactive_delivery(
        self, scope_id: str, *, reservation_id: str, delivery_id: str, affect_scope: str | None = None,
    ) -> dict[str, Any]:
        """Accept the transport receipt for an existing reservation, once per scope."""
        outreach.check_id(reservation_id, "reservation_id")
        outreach.check_id(delivery_id, "delivery_id")
        return await self.record_external_proactive(
            scope_id, reservation_id=reservation_id, delivery_id=delivery_id, affect_scope=affect_scope,
        )

    @_uses_scope("scope_id")
    async def record_external_proactive(
        self,
        scope_id: str,
        *,
        intention: str | None = None,
        affect_scope: str | None = None,
        reservation_id: str | None = None,
        delivery_id: str | None = None,
    ) -> dict[str, Any]:
        """Report a message already delivered by the product, including shadow mode.

        Supply a stable delivery_id on retries. Legacy calls without IDs have no
        transport identity and are separate assertions of delivery on each call.
        """
        contacts = self._contacts()
        affect = self._affect_scope(scope_id, affect_scope)
        if reservation_id is not None:
            if delivery_id is None:
                raise ValueError("delivery_id required with reservation_id")
            # Read only the immutable lock key here. Revalidate state inside the transaction.
            if affect_scope is None:
                affect = (await outreach.reservation(contacts, scope_id, reservation_id)).affect_scope
        async with AsyncExitStack() as stack:
            await self._lock_components(stack, scope_id, affect)
            await stack.enter_async_context(contacts.ingest_transaction(scope_id, affect))
            now = self.clock.now_utc()
            schedule = await self.store.get_proactive_schedule(scope_id)
            contact, new_slot = await outreach.resolve_receipt(
                contacts, schedule, scope=scope_id, affect=affect, at=now,
                reservation_id=reservation_id, delivery_id=delivery_id,
            )
            if contact.status == "delivered":
                return outreach.receipt_result(contact, schedule, applied=False)
            profile = await self.profile_for(scope_id, affect_scope=affect)
            if new_slot:
                schedule = dataclasses.replace(
                    schedule, last_proactive_at=now,
                    next_opportunity_at=now + timedelta(seconds=profile.proactive_cooldown_seconds),
                    proactive_count_24h=outreach.attempts(schedule, now) + 1,
                    recent_intentions=(*schedule.recent_intentions[-9:], intention or "talk"),
                )
                await self.store.upsert_proactive_schedule(schedule)
            contact = dataclasses.replace(
                contact, status="delivered", delivered_at=now, delivery_id=delivery_id or uuid4().hex,
                outcome=None if profile.adaptive_learning else "disabled",
            )
            await contacts.save_proactive_contact(contact)
            if profile.adaptive_learning:
                hours = (
                    max(0.0, (now - schedule.last_user_activity).total_seconds() / 3600.0)
                    if schedule.last_user_activity else 4.0
                )
                fast = await self.emotions.get_emotional_state(affect, profile=profile)
                vec = fast.get("state", fast)
                await self.pulse_synapses(
                    scope_id, affect_scope=affect,
                    stimuli={
                        "sensor_silence_window": min(1.0, 0.5 + hours / 24.0),
                        "sensor_warmth": float(vec.get("happiness", 0.5)),
                    },
                )
            return outreach.receipt_result(contact, schedule, applied=True)

    # --- Общая душа (affect_scope) -------------------------------------------------

    @staticmethod
    def _affect_scope(scope_id: str, affect_scope: str | None) -> str:
        cleaned = (affect_scope or "").strip()
        return cleaned or scope_id

    async def _hours_since_any_contact(self, affect: str, at: datetime) -> float:
        """Часы с последнего сообщения кого угодно (журнал контактов души)."""
        rec = await self.store.get_proactive_schedule(affect)
        if rec.last_user_activity is None:
            return 4.0
        return max(0.0, (at - rec.last_user_activity).total_seconds() / 3600.0)

    async def _touch_affect_contact(self, affect: str, at: datetime) -> None:
        rec = await self.store.get_proactive_schedule(affect)
        await self.store.upsert_proactive_schedule(
            dataclasses.replace(rec, scope_id=affect, last_user_activity=_latest(rec.last_user_activity, at))
        )

    # --- Замкнутая петля самообучения (learning.py) -------------------------------

    async def _update_learning_state(
        self, scope_id: str, mutate: Callable[[LearningState], bool]
    ) -> LearningState | None:
        """CAS read-modify-write; mutate возвращает False, если менять нечего."""
        for _ in range(8):
            raw = await self.store.get_learning_state(scope_id)
            rev = int(raw.get("rev", 0)) if raw else 0
            state = LearningState.from_dict(raw)
            if not mutate(state):
                return None
            if await self.store.commit_learning_state(scope_id, state.to_dict(), expected_rev=rev):
                return state
        logger.warning("learning state for %s: CAS contention, update skipped", scope_id)
        return None

    async def _evaluate_contact(
        self, scope_id: str, schedule: ProactiveScheduleRecord, at: datetime, *,
        profile: PersonaProfile, reply: tuple[str, float] | None,
    ) -> dict[str, Any] | None:
        """Called inside the ingest or timeout transaction, never from a schedule alone."""
        if not isinstance(self.store, ProactiveContactStore):
            return None
        contact = await self.store.get_proactive_contact(scope_id, delivered_only=True)
        if contact is None or contact.outcome is not None or contact.delivered_at is None:
            return None
        delivered_at = contact.delivered_at
        if at < delivered_at or (schedule.last_user_activity and schedule.last_user_activity > delivered_at):
            return None
        elapsed = at - delivered_at
        window = profile.learning_reply_window_hours
        if elapsed >= timedelta(hours=window):
            if schedule.last_user_activity and schedule.last_user_activity > contact.reserved_at:
                # The person wrote between the send and its receipt. That may have been the
                # answer, so calling this contact ignored would teach a false experience.
                await self.store.save_proactive_contact(dataclasses.replace(contact, outcome="disabled"))
                return None
            outcome, reward = "ignored", IGNORED_REWARD
        elif reply is not None:
            outcome, reward = "replied", reply_reward(*reply, elapsed.total_seconds() / 3600, window)
        else:
            return None

        def mutate(st: LearningState) -> bool:
            st.record(delivered_at, outcome, reward, at)
            return True

        state = await self._update_learning_state(scope_id, mutate)
        if state is None:
            raise RuntimeError("could not commit proactive outcome")
        await self.store.save_proactive_contact(dataclasses.replace(contact, outcome=outcome))
        return {"outcome": outcome, "reward": reward, "pending_rewards": state.reward_count}

    async def _evaluate_ignored_outcome(
        self, scope_id: str, at: datetime, *, profile: PersonaProfile,
    ) -> dict[str, Any] | None:
        if not isinstance(self.store, ProactiveContactStore):
            return None
        async with self.store.ingest_transaction(scope_id, scope_id):
            schedule = await self.store.get_proactive_schedule(scope_id)
            return await self._evaluate_contact(scope_id, schedule, at, profile=profile, reply=None)

    async def _maybe_auto_sleep(
        self, scope_id: str, at: datetime, *, affect_scope: str | None = None, profile: PersonaProfile
    ) -> dict[str, Any] | None:
        """Сон в тихие часы агента не чаще раза в learning_auto_sleep_interval_hours.

        Слот сна захватывается CAS-записью, поэтому из параллельных heartbeat'ов
        (в том числе разных воркеров) спит ровно один. Награда — средняя по исходам
        с прошлого сна; при сбое консолидации она возвращается в копилку.
        """
        interval = timedelta(hours=profile.learning_auto_sleep_interval_hours)
        claimed: dict[str, Any] = {}

        def claim(st: LearningState) -> bool:
            if st.last_auto_sleep_at is not None and at - datetime.fromisoformat(st.last_auto_sleep_at) < interval:
                return False
            claimed.update(
                previous_sleep_at=st.last_auto_sleep_at,
                reward=st.mean_reward,
                reward_sum=st.reward_sum,
                reward_count=st.reward_count,
            )
            st.last_auto_sleep_at = at.isoformat()
            st.reward_sum = 0.0
            st.reward_count = 0
            return True

        if await self._update_learning_state(scope_id, claim) is None:
            return None
        try:
            report = await self.run_sleep_consolidation(
                scope_id, reward_signal=float(claimed["reward"]), affect_scope=affect_scope
            )
        except Exception:
            logger.exception("auto sleep consolidation failed for %s; rewards restored", scope_id)

            def restore(st: LearningState) -> bool:
                st.reward_sum += float(claimed["reward_sum"])
                st.reward_count += int(claimed["reward_count"])
                st.last_auto_sleep_at = claimed["previous_sleep_at"]
                return True

            await self._update_learning_state(scope_id, restore)
            return {"ran": False, "error": "consolidation_failed"}
        return {
            "ran": True,
            "reward_signal": claimed["reward"],
            "outcomes_used": claimed["reward_count"],
            "synapses_adjusted": report["synapses_adjusted"],
            "synapse_deltas": report["synapse_deltas"],
            "modes_drifted": report["modes_drifted"],
            # Full consolidation report (dream seed, baseline drift, homeostasis): clients that
            # tell the night's dream use it instead of running a second sleep of their own.
            "report": report,
        }

    async def get_learning_status(self, scope_id: str) -> dict[str, Any]:
        """Наблюдаемость петли: копилка наград, последние исходы, текущий множитель."""
        profile = await self.profile_for(scope_id)
        raw = await self.store.get_learning_state(scope_id)
        state = LearningState.from_dict(raw)
        weights = await self.synapses.synapse_weights(scope_id)
        return {
            "scope_id": scope_id,
            "enabled": bool(profile.adaptive_learning),
            "pending_reward_mean": state.mean_reward,
            "pending_outcomes": state.reward_count,
            "last_auto_sleep_at": state.last_auto_sleep_at,
            "recent_outcomes": state.recent_outcomes,
            "outreach_multiplier": outreach_multiplier(
                weights, DEFAULT_SYNAPSE_WEIGHTS, profile.learning_max_outreach_shift
            ),
        }

    async def expectations(self, scope_id: str) -> dict[str, Any]:
        """Ожидания и наблюдённые исходы конкретной пары агент–собеседник."""
        return await self._expectation_memory.read(scope_id)

    @_uses_scope("scope_id")
    async def open_expectation(
        self,
        scope_id: str,
        *,
        expectation_id: str,
        key: str,
        source_event_id: str,
        prediction: float | None = None,
        delivered_reply_id: str | None = None,
    ) -> dict[str, Any]:
        """Зафиксировать прогноз на последнем входящем событии, до появления результата."""
        return await self._expectation_memory.open(
            scope_id,
            expectation_id=expectation_id,
            key=key,
            source_event_id=source_event_id,
            prediction=prediction,
            delivered_reply_id=delivered_reply_id,
        )

    @_uses_scope("scope_id")
    async def resolve_expectation(
        self, scope_id: str, *, expectation_id: str, outcome_event_id: str, outcome: str,
    ) -> dict[str, Any]:
        """Связать наблюдение с открытым ожиданием. Неопределённость оставляет его открытым."""
        profile = await self.profile_for(scope_id)
        return await self._expectation_memory.resolve(
            scope_id, expectation_id=expectation_id, outcome_event_id=outcome_event_id, outcome=outcome,
            reflect_at=self.clock.now_utc() if profile.memory_reflection else None,
        )

    @_uses_scope("scope_id")
    async def clear_expectations(self, scope_id: str) -> dict[str, Any]:
        """Забыть ожидания, историю, счётчики, производные цели и память сцены только этой пары."""
        return await self._expectation_memory.clear(scope_id)

    async def erase_scope(self, scope_id: str, *, affect_scope: str | None = None) -> dict[str, Any]:
        """Delete everything stored about one person, at that person's request.

        Not the character forgetting: its memory stays protected from manipulation, and
        ``clear_expectations`` keeps receipts for that reason. A human's request to delete
        their own data takes precedence, so no row, receipt or cache of this exact scope remains.

        Operations already running in this engine finish first and are erased with the rest.
        Later ones wait and start a new history. State in an ``affect_scope`` shared with
        other people is never deleted: ``retained_shared`` lists it with its row counts.
        Its recent reflections carry no author, so they can still mention this person.
        Affects are known from this engine's calls and stored contacts. Name any other one.
        """
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        if not isinstance(self.store, ScopeErasureStore):
            raise RuntimeError("erasure requires a store with erase_scope")
        async with self._scope_gate.close(scope_id):
            affects = {affect for affect, users in self._affect_users.items() if scope_id in users}
            affects.add(self._affect_scope(scope_id, affect_scope))
            shared = scope_id == SOMA_SCOPE or bool(self._affect_users.get(scope_id))
            try:
                async with AsyncExitStack() as stack:
                    # Components can also be called directly, past the gate.
                    await self._lock_components(stack, scope_id, scope_id)
                    erased = await self.store.erase_scope(scope_id, affect_scopes=affects, shared=shared)
            finally:
                # Even a cancelled call may have committed. The caches reload from the store.
                self._forget_scope(scope_id, shared=shared)
        total = sum(erased.deleted.values())
        logger.info("scope erased: %d rows, %d shared affects retained", total, len(erased.retained))
        return {
            "scope_id": scope_id,
            "erased": total > 0,
            "deleted": dict(erased.deleted),
            "retained_shared": [
                {"affect_scope": affect, "tables": dict(tables)} for affect, tables in erased.retained.items()
            ],
        }

    def _forget_scope(self, scope_id: str, *, shared: bool) -> None:
        if not shared:  # Another person's operation may be holding this instance.
            self._governors.pop(scope_id, None)
        for affect in [a for a, users in self._affect_users.items() if scope_id in users]:
            self._affect_users[affect].discard(scope_id)
            if not self._affect_users[affect]:
                del self._affect_users[affect]
        self._forget_characters()
        self.homeostasis._fallback_mem.pop(scope_id, None)
        self.subagent_bus._last_summary_by_scope.pop(scope_id, None)
        for locks in (
            self.emotions._scope_locks, self.modes._scope_locks, self.synapses._scope_locks, self.homeostasis._locks,
        ):
            drop_idle(locks, scope_id)

    async def scene_memory(self, scope_id: str) -> dict[str, Any]:
        """Read facts, alias candidates and unconfirmed leads for one relationship."""
        return await self._scene_memory.read(scope_id)

    @_uses_scope("scope_id")
    async def observe_scene(
        self, scope_id: str, *, event_id: str, source: str, facts: list[dict[str, str | None]],
        cues: list[str] | None = None, episode_id: str | None = None, agent_timezone: str | None = None,
    ) -> dict[str, Any]:
        """Record a current observation or, with an episode ID, evidence about the past."""
        return await self._scene_memory.observe(
            scope_id, event_id=event_id, source=source, facts=facts, cues=cues, episode_id=episode_id,
            agent_timezone=agent_timezone,
        )

    @_uses_scope("scope_id")
    async def record_memory_source(self, scope_id: str, *, source: MemorySource) -> dict[str, Any]:
        """Register an immutable reference to the latest observation or delivered reply."""
        profile = await self.profile_for(scope_id)
        return await self._journal.record(
            scope_id, source, reflect=profile.memory_reflection, revisit=profile.memory_revisit,
        )

    @_uses_scope("scope_id")
    async def interpret_memory(
        self, scope_id: str, *, interpretation: MemoryInterpretation,
    ) -> dict[str, Any]:
        """Append a version in a single memory zone. Never establishes scene evidence."""
        return await self._journal.interpret(scope_id, interpretation)

    async def memory_source(self, scope_id: str, *, source_id: str) -> dict[str, Any]:
        """Read the original source, its interpretations and retained linked plans."""
        return await self._journal.lookup(scope_id, source_id)

    async def recall_memory(
        self, scope_id: str, *, cues: list[str] | None = None,
        probe: list[dict[str, str]] | None = None, limit: int = 7, episode_id: str | None = None,
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve a bounded working set and independently check facts about a single encounter."""
        profile = await self.profile_for(scope_id)
        return await self._memory.recall(
            scope_id, cues=cues, probe=probe, limit=limit, episode_id=episode_id, tick=tick,
            routing=profile.memory_routing, coordinated=profile.memory_coordinator, reappraise=profile.memory_reappraisal,
        )

    @_uses_scope("scope_id")
    async def remember_intention(
        self, scope_id: str, *, intention_id: str, reply_id: str, topic: str, target: dict[str, str],
        cues: list[str] | None = None, not_before: datetime | None = None, not_before_tick: int | None = None,
        requires: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Anchor a personal intention to an accepted reply. No job or message is queued."""
        return await self._prospective.remember(
            scope_id, intention_id=intention_id, reply_id=reply_id, topic=topic, target=target, cues=cues,
            not_before=not_before, not_before_tick=not_before_tick, requires=requires,
        )

    @_uses_scope("scope_id")
    async def resolve_intention_memory(
        self, scope_id: str, *, intention_id: str, event_id: str, outcome: str,
    ) -> dict[str, Any]:
        """Withdraw an intention or close it against a new observation of the target."""
        return await self._prospective.resolve(scope_id, intention_id=intention_id, event_id=event_id, outcome=outcome)

    @_uses_scope("scope_id")
    async def record_dream(
        self, scope_id: str, *, reply_id: str, facts: list[dict[str, str | None]],
        cues: list[str] | None = None,
    ) -> dict[str, Any]:
        """Remember imagery from an accepted reply without creating an inbound observation."""
        return await self._memory.dream(scope_id, reply_id=reply_id, facts=facts, cues=cues)

    async def goals(self, scope_id: str) -> dict[str, Any]:
        """Read the current goal and recent decisions without dispatching work."""
        return await self._goals.read(scope_id)

    @_uses_scope("scope_id")
    async def consider_goals(
        self, scope_id: str, *, event_id: str, tick: int, opportunities: list[dict[str, Any]],
        effect_command_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconsider a world snapshot. Planning alone never issues a command."""
        return await self._goals.decide(
            scope_id, event_id, tick, opportunities, effect_command_id=effect_command_id
        )

    @_uses_scope("scope_id")
    async def claim_goal(
        self, scope_id: str, *, goal_id: str, event_id: str, tick: int, opportunities: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Recheck the goal against a new observation and reserve at most one step."""
        return await self._goals.claim(scope_id, goal_id, event_id, tick, opportunities)

    @_uses_scope("scope_id")
    async def record_goal_step(
        self, scope_id: str, *, command_id: str, event_id: str, executed: bool,
    ) -> dict[str, Any]:
        """Acknowledge execution. Only a later world observation can establish success."""
        return await self._goals.record(scope_id, command_id, event_id, executed)

    @_uses_scope("scope_id")
    async def record_assistant_reply(
        self,
        *,
        scope_id: str,
        reply_id: str,
        reply_text: str,
        is_proactive: bool = False,
        pause_hours: float | None = None,
        memory_cues: list[str] | None = None,
        declared_action: str | None = None,
    ) -> dict[str, Any]:
        """
        Проверяет кандидат ответа/проактивного пинга на повтор уже заданного вопроса
        и фиксирует ход агента в эпизодическом состоянии диалога.

        ``declared_action`` — поступок, о котором говорит реплика, по мнению приложения.
        Если он расходится с записанным выбором ``goals()``, реплика отклоняется. Сам текст
        ядро не понимает: без ``declared_action`` проверки нет.
        """
        utc_now = self.clock.now_utc()
        state = await self.store.get_dialogue_state(scope_id) or empty_dialogue_state()
        repeated = is_repeated_question(reply_text, state)
        if repeated:
            return {
                "accepted": False,
                "reason": "repeated_question",
                "pending_question": state.get("pending_question"),
            }
        decision: dict[str, Any] = {}
        if declared_action is not None:
            goal = (await self._goals.read(scope_id))["active"] or {}
            decided = goal.get("first_step")
            if decided != declared_action:
                return {
                    "accepted": False,
                    "reason": "contradicts_decision" if decided else "no_decision",
                    "decided_action": decided,
                }
            decision = {"goal_id": goal["goal_id"]}
        labels = tags(memory_cues)
        profile = await self.profile_for(scope_id)
        updated = apply_assistant_turn(
            state,
            reply_id=reply_id,
            reply_text=reply_text,
            at=utc_now,
            is_proactive=is_proactive,
        )
        signals = sense(reply_text, labels) if profile.memory_routing else None
        if signals is not None and profile.memory_revisit:
            signals["recorded_at"] = utc_now.isoformat()
        stage(updated, "reply", signals)
        if pause_hours is not None and pause_hours > 0:
            updated["pause_until"] = (utc_now + timedelta(hours=pause_hours)).isoformat()
        if not await self._commit_dialogue(scope_id, updated):
            # Never attach a reply prepared for the previous turn to a newer observation.
            return {"accepted": False, "reason": "stale_dialogue"}
        return {
            "accepted": True,
            "reason": "recorded",
            "pending_question": updated.get("pending_question"),
            "proactive_since_user": updated.get("proactive_since_user", 0),
            **decision,
        }

    @_uses_scope("scope_id")
    async def apply_drift_event(
        self,
        scope_id: str,
        drift_delta: Mapping[str, float],
        *,
        affect_scope: str | None = None,
    ) -> dict[str, Any]:
        """Явное событие дрейфа поведения агента (MATHSPEC §11: вход — события, не текст).

        Только агенты/NPC. Оси обязаны входить в фиксированную схему профиля, значения —
        быть конечными (инвариант «без NaN»); накопленное состояние зажимает в [-1, 1]
        ядро ``Governor``.
        """
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        if not profile.governor_in_decisions:
            raise RuntimeError("Governor is disabled (profile.governor_in_decisions is False)")
        if not drift_delta:
            raise ValueError("drift_delta must not be empty")
        for axis, delta in drift_delta.items():
            if axis not in profile.governor_axes:
                raise ValueError(f"unknown drift axis {axis!r}; schema axes: {list(profile.governor_axes)}")
            if not math.isfinite(float(delta)):
                raise ValueError(f"drift delta for {axis!r} must be finite")
        affect = self._affect_scope(scope_id, affect_scope)
        gov = await self._governor_for(affect, profile)
        gov.observe(affect, drift_delta=dict(drift_delta))
        await self._governor_persist(affect)
        return {"applied": True, "agent": affect}

    @_uses_scope("scope_id")
    async def record_governor_feedback(
        self, scope_id: str, *, improved: bool, affect_scope: str | None = None
    ) -> dict[str, Any]:
        """Отзывчивость агента на прошлое вмешательство: EMA ρ и ACI-калибровка порогов (§11)."""
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        if not profile.governor_in_decisions:
            raise RuntimeError("Governor is disabled (profile.governor_in_decisions is False)")
        affect = self._affect_scope(scope_id, affect_scope)
        gov = await self._governor_for(affect, profile)
        gov.feedback(affect, improved=bool(improved))
        await self._governor_persist(affect)
        return {"recorded": True, "improved": bool(improved)}

    @_uses_scope("scope_id")
    async def request_governor_guidance(self, scope_id: str, *, affect_scope: str | None = None) -> dict[str, Any]:
        """Явный запрос подсказки: открывает hint-канал для следующего решения (§11)."""
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        if not profile.governor_in_decisions:
            raise RuntimeError("Governor is disabled (profile.governor_in_decisions is False)")
        affect = self._affect_scope(scope_id, affect_scope)
        gov = await self._governor_for(affect, profile)
        gov.request_guidance(affect)
        await self._governor_persist(affect)
        return {"requested": True}

    def _silence_reason(
        self,
        profile: PersonaProfile,
        *,
        dialogue_block: str | None,
        decision_reason: str | None,
        fast_state: Mapping[str, Any],
        counterparty_is_night: bool,
        hours_since_contact: float,
        projection: Any,
        now: datetime,
    ) -> str:
        """Почему сейчас нельзя беспокоить непрошеным сообщением, или '' — можно.

        Тишина: собеседник просил паузу, ночь у персонажа или у собеседника, персонажу нужна
        дистанция. Слабый импульс, кулдаун и суточный лимит тишиной не считаются: они про
        спонтанную инициативу. Кулдаун и лимит проверяются раньше дистанции и могут её
        скрыть, поэтому дистанция пересчитывается на чистом контексте, без них.
        """
        if dialogue_block == "user_requested_space":
            return "user_requested_space"
        if decision_reason in SILENCE_REASONS:
            return str(decision_reason)
        if bool(fast_state.get("is_night")):
            return "quiet_hours"
        if counterparty_is_night:
            return "counterparty_quiet_hours"
        clean: dict[str, Any] = {"hours_since_contact": hours_since_contact}
        if profile.enable_slow_modes_in_decisions:
            clean["organism_projection"] = projection
        desires = self.desire_engine.calculate(fast_state, clean)
        decision = self._decision(profile).decide(desires, {}, now=now)
        return "wants_space" if decision.reason == "wants_space" else ""

    async def fatigue_state(self, scope_id: str) -> dict[str, Any]:
        """Гомеостаз scope и усталость для клиента; только чтение (без начисления восстановления)."""
        profile = await self.profile_for(scope_id)
        telemetry = await self.homeostasis.get_telemetry(scope_id, chem_dict={})
        return {"homeostasis": telemetry, "fatigue": fatigue_from_telemetry(telemetry, profile.language)}

    @_uses_scope("scope_id")
    async def claim_proactive_slot(self, scope_id: str, *, intention: str = "event") -> dict[str, Any]:
        """Слот для сообщения, которое клиент решил отправить сам (напоминание о событии собеседника).

        Импульс не проверяется, но общие правила соблюдаются: не писать, пока ждём ответа или
        собеседник просил паузу, суточный лимит и кулдаун — те же, что у обычных первых сообщений.
        Тишину (ночь, дистанцию) клиент проверяет по ``silence_reason`` из ``heartbeat_tick``.
        """
        utc_now = self.clock.now_utc()
        profile = await self.profile_for(scope_id)
        return await self._reserve_outreach(scope_id, scope_id, intention.strip()[:32] or "event", profile, utc_now)

    @_uses_scope("scope_id")
    async def apply_experience(
        self,
        *,
        scope_id: str,
        reaction: str,
        intensity: float = 0.5,
        reflection: str | None = None,
        mode_deltas: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Событие собственной жизни персонажа (новость близкого, удача в работе): без реплики собеседника.

        Сдвигает быстрые эмоции на ``reaction`` и амплитуды мод на ``mode_deltas``. Ни диалог,
        ни одиночество, ни расписание проактивности не трогает: это не разговор.
        Неизвестная реакция или мода, сдвиг вне [-1, 1] — ``ValueError``, ничего не меняется.
        """
        if reaction not in REACTION_DELTAS:
            raise ValueError(f"reaction must be one of {sorted(REACTION_DELTAS)}, got {reaction!r}")
        intensity = float(intensity)
        if not 0.0 <= intensity <= 1.0:
            raise ValueError(f"intensity must be within [0, 1], got {intensity}")
        deltas = {str(k): float(v) for k, v in (mode_deltas or {}).items()}
        for name, delta in deltas.items():
            if not -1.0 <= delta <= 1.0:
                raise ValueError(f"mode delta for {name!r} must be within [-1, 1], got {delta}")
        profile = await self.profile_for(scope_id)
        changed: list[str] = []
        if deltas:
            async with self.modes.scope_lock(scope_id):
                snapshot = await self.modes.relax_unlocked(scope_id, custom_specs=profile.custom_modes)
                unknown = sorted(set(deltas) - set(snapshot))
                if unknown:
                    raise ValueError(f"unknown modes: {unknown}")
                rows = []
                for name, delta in deltas.items():
                    st = snapshot[name]
                    rows.append(
                        {
                            "name": name,
                            "baseline": st.baseline,
                            "amplitude": min(1.0, max(0.0, st.amplitude + delta)),
                            "phase": st.phase,
                            "half_life_hours": st.half_life_hours,
                            "updated_at": st.updated_at.isoformat(),
                        }
                    )
                await self.store.upsert_modes_atomic(scope_id, rows)
                changed = list(deltas)
        # hours_since_contact=0: an event in the character's own life is not a pause in a conversation.
        fast_state = await self.emotions.evolve(
            scope_id,
            context={"hours_since_contact": 0.0},
            reaction=reaction,
            intensity=intensity,
            reflection=(reflection or "").strip()[:300] or None,
            profile=profile,
        )
        return {"scope_id": scope_id, "fast_state": fast_state, "modes_changed": changed}

    @_uses_scope("scope_id")
    async def complete_intention(
        self,
        *,
        scope_id: str,
        intention_id: str,
        result: Mapping[str, Any] | None = None,
        status: str = "completed",
        reason: str | None = None,
    ) -> bool:
        """Закрывает активное намерение этого scope; чужое или уже закрытое — False."""
        return await self.intentions.complete(
            intention_id,
            result=dict(result or {}),
            status=status,
            reason=reason,
            scope_id=scope_id,
            only_active=True,
        )

    @_uses_scope("scope_id")
    async def save_artifact(
        self,
        *,
        scope_id: str,
        artifact_id: str,
        title: str,
        excerpt: str,
        status_note: str = "черновик в работе",
    ) -> CreativeArtifact:
        art = CreativeArtifact(
            artifact_id=artifact_id.strip(),
            scope_id=scope_id.strip(),
            title=title.strip(),
            excerpt=excerpt.strip(),
            status_note=status_note.strip(),
            updated_at=self.clock.now_utc(),
        )
        await self.store.upsert_artifact(art)
        return art

    async def get_artifacts(self, scope_id: str = "default", *, limit: int = 5) -> list[CreativeArtifact]:
        return await self.store.list_artifacts(scope_id, limit=limit)

    @_uses_scope("scope_id")
    async def initialize_scope_with_prior(
        self,
        scope_id: str,
        metadata: Mapping[str, Any],
    ) -> ColdStartPrior:
        """Применяет внешний плагин PriorProvider (например, для холодного старта гостя отеля)."""
        profile = await self.profile_for(scope_id)
        if self.prior_provider is None:
            raise RuntimeError("No PriorProvider configured on this BrainEngine")
        now = self.clock.now_utc()
        prior = self.prior_provider.compute_prior(scope_id, metadata)
        snap = await self.modes.relax_to_baseline(scope_id, at=now, custom_specs=profile.custom_modes)
        updates = []
        for mode_name, offset in prior.initial_mode_offsets.items():
            if mode_name in snap:
                st = snap[mode_name]
                clamped_amp = max(0.0, min(1.0, round(st.baseline + float(offset), 4)))
                updates.append(
                    {
                        "name": mode_name,
                        "baseline": st.baseline,
                        "amplitude": clamped_amp,
                        "phase": st.phase,
                        "half_life_hours": st.half_life_hours,
                        "updated_at": now.isoformat(),
                    }
                )
        if updates:
            await self.store.upsert_modes_atomic(scope_id, updates)
        await self.synapses.ensure_circuit(
            scope_id,
            initial_synapse_overrides=prior.initial_synapse_weights,
            at=now,
        )
        return prior

    @_uses_scope("scope_id")
    async def pulse_synapses(
        self,
        scope_id: str,
        stimuli: Mapping[str, float],
        *,
        affect_scope: str | None = None,
    ) -> dict[str, Any]:
        """Прямой субсимвольный импульс в синаптическую сеть без вызова LLM (<1 мс)."""
        utc_now = self.clock.now_utc()
        affect = self._affect_scope(scope_id, affect_scope)
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        fast = await self.emotions.get_emotional_state(affect, profile=profile)
        mode_snap = await self.modes.snapshot(affect, custom_specs=profile.custom_modes)
        world = await self.get_world_context(scope_id)
        chem = NeuromodulatorField.from_brain_state(
            fast,
            mode_snap,
            is_quiet_hours=bool(fast["is_night"] or world["counterparty_is_night"]),
        )
        _p_st = await self.homeostasis.load_state(scope_id)
        chem = chem.with_homeostasis(
            v_cognitive=_p_st.energy.v_cognitive,
            v_plasticity=_p_st.energy.v_plasticity,
        )
        return await self.synapses.propagate_stimuli(stimuli, chem, scope_id=scope_id, at=utc_now)

    @_uses_scope("scope_id")
    async def run_sleep_consolidation(
        self,
        scope_id: str = "default",
        *,
        reward_signal: float = 0.0,
        affect_scope: str | None = None,
    ) -> dict[str, Any]:
        """Запускает ночное обучение синапсов Хебба, дрейф baseline и синтез семени сна DreamSeed.

        С ``affect_scope`` (общая душа) сон человека учит только его синапсы: дрейф
        характера и семя сна относятся к душе и идут её собственным сном
        (`run_sleep_consolidation(affect_scope)`), а не сном каждого собеседника.
        """
        utc_now = self.clock.now_utc()
        affect = self._affect_scope(scope_id, affect_scope)
        profile = await self.profile_for(scope_id, affect_scope=affect_scope)
        fast = await self.emotions.get_emotional_state(affect, profile=profile)
        mode_snap = await self.modes.snapshot(affect, custom_specs=profile.custom_modes)
        chem = NeuromodulatorField.from_brain_state(fast, mode_snap, is_quiet_hours=True)
        await self._memory.sleep(scope_id)
        # A limit of 0 mutes the learned shift. It must not erase what was learned.
        shift = profile.learning_max_outreach_shift if profile.adaptive_learning else 0.0
        rep = await self.sleep_worker.consolidate(
            scope_id,
            reward_signal=reward_signal,
            chem=chem,
            at=utc_now,
            include_modes=affect == scope_id,
            custom_specs=profile.custom_modes,
            max_outreach_shift=shift or None,
        )
        return {
            "scope_id": rep.scope_id,
            "consolidated_at": rep.consolidated_at.isoformat(),
            "synapses_adjusted": rep.synapses_adjusted,
            "homeostasis": await self.homeostasis.get_telemetry(
                scope_id, chem_dict=chem.to_dict()
            ),
            "synapse_deltas": rep.synapse_deltas,
            "modes_drifted": rep.modes_drifted,
            "baseline_deltas": rep.baseline_deltas,
            "dream_seed": {
                "dominant_themes": list(rep.dream_seed.dominant_themes),
                "sensory_fragments": list(rep.dream_seed.sensory_fragments),
                "creative_draft_bridge": rep.dream_seed.creative_draft_bridge,
                "vividness": rep.dream_seed.vividness,
            }
            if rep.dream_seed
            else None,
        }

    @_uses_scope("scope_id")
    async def dispatch_subagents(
        self,
        *,
        scope_id: str = "default",
        event_id: str,
        stimulus_text: str,
        context_slot: str = "day",
        rule_id: str | None = None,
        signal_strength: float = 0.75,
        crisis_code: str | None = None,
    ) -> BusDispatchResult:
        """Маршрутизирует сигнал через кремниевую шину подагентов отделов мозга."""
        profile = await self.profile_for(scope_id)
        fast = await self.emotions.get_emotional_state(scope_id, profile=profile)
        mode_snap = await self.modes.snapshot(scope_id, custom_specs=profile.custom_modes)
        chem = NeuromodulatorField.from_brain_state(
            fast, mode_snap, is_quiet_hours=bool(fast.get("is_night", False))
        )
        env = BusSignalEnvelope(
            scope_id=scope_id,
            event_id=event_id,
            stimulus_text=stimulus_text,
            context_slot=context_slot,
            rule_id=rule_id,
            signal_strength=signal_strength,
            crisis_code=crisis_code,
        )
        return await self.subagent_bus.dispatch(env, chem_dict=chem.to_dict())
