"""One opt-in, fixed-clock interaction from a private appraisal to a verified return."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING

from ._interaction_guard import Stamp, snapshot
from .clock import FixedClock
from .expectations import _validate_ids, needs_evidence_review
from .image_affect import Contribution, Feeling, Judge, State, _apply, _contributions, _project, _Pulse
from .image_feedback import _feedback
from .image_value import Revisit, _Attention, _revisit
from .image_value import _Trace as _ImageTrace
from .imagination import AspirationContext, Budget, Preview, _preview, _Trail
from .initiative import Observation, Window, WorkTrace, inspect_window, start_window
from .intention_cost import Assessment, CostStudy, Prices, _evidence, begin_cost_study
from .interaction_context import Context as Context
from .interaction_context import Perspective, read_context
from .private_intention import DWELL, HORIZON, STEP, Reading
from .recovery_choice import Actor, _commit_recovery, request_recovery
from .respite import RespiteView, preview_respite
from .return_to_work import ReturnView, _commit_return, preview_return, request_return
from .scene_preferences import EnergyTransfer, SceneStudy, VisualTransfer

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .interaction_context import Selection
    from .value_conflicts import Plan


@dataclass(frozen=True, slots=True, repr=False)
class ForecastLink:
    """Host meaning: a particular observed expectation is the named binary condition."""
    expectation_id: str
    source_id: str
    condition: str
    yes: str
    no: str

    def __post_init__(self) -> None:
        _validate_ids(expectation=self.expectation_id, source=self.source_id, condition=self.condition,
                      positive=self.yes, negative=self.no)
        if self.yes == self.no:
            raise ValueError("expected two distinct futures")


@dataclass(frozen=True, slots=True, repr=False)
class Settings:
    context: Context = field(default_factory=Context)
    prices: Prices = Prices()
    link: ForecastLink | None = None
    seed: int = 0
    aspiration: AspirationContext | None = None
    continuous_imagination: bool = False
    imagination_budget: Budget = Budget()
    selective_imagination: bool = False
    compose_imagery: bool = False
    value_imagery: bool = False
    image_feedback: bool = False
    affective_revisit: bool = False
    timed_revisit: bool = False
    detail_study: SceneStudy | VisualTransfer | EnergyTransfer | None = None

    @property
    def uses_value(self) -> bool:
        return self.value_imagery or self.image_feedback or self.affective_revisit or self.timed_revisit

    @property
    def uses_composition(self) -> bool:
        return self.compose_imagery or self.uses_value

    @property
    def uses_trail(self) -> bool:
        return self.continuous_imagination or self.selective_imagination or self.uses_composition

    def __post_init__(self) -> None:
        if self.detail_study is not None and (type(self.detail_study) not in (SceneStudy, VisualTransfer, EnergyTransfer)
                                              or not self.uses_composition):
            raise ValueError("detail preferences require a scene study and enabled composition")
        if not isinstance(self.imagination_budget, Budget):
            raise ValueError("expected a sandbox budget")
        if any(type(flag) is not bool for flag in (self.continuous_imagination, self.selective_imagination, self.compose_imagery,
                                                      self.value_imagery, self.image_feedback, self.affective_revisit,
                                                      self.timed_revisit)):
            raise ValueError("expected a boolean continuity switch")


@dataclass(frozen=True, slots=True)
class Risk:
    proposal: str = field(repr=False)
    blocked: float
    # Those remaining viable under some but not all completions are not impossible.
    uncertain: float


@dataclass(frozen=True, slots=True)
class Outlook:
    original: float
    probability: float
    revised: bool
    risks: tuple[Risk, ...]


@dataclass(frozen=True, slots=True)
class Frame:
    at: datetime
    status: str
    return_status: str
    perspective: Perspective | None = field(default=None, repr=False)
    recovery: RespiteView | None = field(default=None, repr=False)
    imagination: Preview | None = field(default=None, repr=False)
    reading: Reading | None = field(default=None, repr=False)
    assessment: Assessment | None = field(default=None, repr=False)
    outlook: Outlook | None = field(default=None, repr=False)
    work: Observation | None = field(default=None, repr=False)
    outreach: str | None = None
    thought_step: str | None = None
    revisit: Revisit | None = field(default=None, repr=False)


def _outlook(
    view: Perspective, link: ForecastLink, original: float, row: Reading, study: CostStudy,
) -> Outlook:
    assert view.future is not None
    plan = row.intention
    revised = None
    if plan and (plan.expectation_id, plan.source_id) == (link.expectation_id, link.source_id):
        revised = study.forecast(row)
    p = original if revised is None else revised[1]
    risks = []
    for option in view.future.options:
        branches = {x.future: x for x in option.outcomes}
        pair = ((p, branches[link.yes]), (1 - p, branches[link.no]))
        blocked = sum(weight for weight, path in pair if not path.possible)
        uncertain = sum(weight for weight, path in pair if path.possible and not path.safe)
        risks.append(Risk(option.proposal.key, blocked, uncertain))
    return Outlook(original, p, revised is not None, tuple(risks))


def _brief(frame: Frame, context: str) -> str:
    """Only structured summaries cross into an explicitly requested private choice."""
    perspective, rest = frame.perspective, frame.recovery
    if not perspective or not rest or not isinstance(context, str):
        raise ValueError("expected current context")
    parts = [context, f"Запас сил {rest.cognitive:.2f}, напряжение {rest.pressure:.2f}."]
    if perspective.future:
        parts.append(f"Действующих обязательств по вопросу {len(perspective.future.prior)}.")
    if perspective.values:
        parts.append(f"Допустимых планов по ценностям {len(perspective.values.result.possible)}.")
    if perspective.doubt and perspective.doubt.entries:
        parts.append("В истории есть собственные сомнения.")
    if frame.imagination and frame.imagination.wish:
        parts.append("Вспомнилось ранее высказанное желание. Оно не создаёт обязательств.")
    if frame.reading and frame.reading.intention:
        parts.append("Есть внутреннее намерение пересмотреть прогноз.")
    if frame.outlook:
        parts.append(f"Оценка вероятности условия {frame.outlook.probability:.3f}. Это предположение.")
        for risk in frame.outlook.risks:
            parts.append(f"Вариант {risk.proposal}, вероятность отсутствия допустимого пути {risk.blocked:.3f}.")
    return "\n".join(parts)


@dataclass(frozen=True, slots=True, repr=False)
class _PendingEpisode:
    """Only exclusions, prior visits and the current topic's sustained interest."""
    trail: _Trail
    leader: str | None = None
    credit: float = 0.0


class Interaction:
    """One relationship and one break. Reading never implicitly requests a choice."""

    def __init__(self, brain: BrainEngine, scope: str, observer: str, settings: Settings, stamp: Stamp) -> None:
        self._brain, self._store = brain, brain.store
        self._scope, self._observer = scope, observer
        study = settings.detail_study
        self._preferred_details = study._freeze_details(brain, scope, observer, stamp) if study else frozenset()
        self._settings = replace(settings, detail_study=None) if study else settings
        self._stamp = stamp
        self._session = brain._imagination_session
        self._lock = asyncio.Lock()
        self._study: CostStudy | None = None
        self._trail: _Trail | None = _Trail() if settings.uses_trail else None
        self._images: tuple[_ImageTrace, ...] = ()
        self._pulses: tuple[_Pulse, ...] = ()
        self._judging = False
        self._window: Window | None = None
        self._ticket: ReturnView | None = None
        self._closed = False
        self._runner: asyncio.Task[str] | None = None
        self._remaining_episodes = 0
        self._past_episodes = _Trail()
        self._pending_episode: _PendingEpisode | None = None
        self._original: float | None = None
        self._initial: Frame
        self._last: Frame

    @property
    def initial(self) -> Frame:
        return self._initial

    @classmethod
    async def open(cls, brain: BrainEngine, scope: str, observer: str, settings: Settings) -> Interaction:
        if not isinstance(brain.clock, FixedClock) or not scope.strip():
            raise ValueError("expected isolated fixed-clock relationship")
        _validate_ids(observer=observer)
        stamp = await snapshot(brain, scope)
        if stamp.owner not in (None, observer) or not (await brain.profile_for(scope)).memory_routing:
            raise ValueError("memory routing and matching observer required")
        rest = await preview_respite(brain, scope)
        if not rest.enabled or rest.active:
            raise ValueError("open before a voluntary daytime pause")
        view = await read_context(brain, scope, observer, settings.context)
        cycle = cls(brain, scope, observer, settings, stamp)
        if settings.link:
            cycle._original = await cycle._validate_link(settings.link, view)
        dream = await cycle._imagine()
        task = await preview_return(brain, scope)
        await cycle._require(stamp)
        cycle._last = cycle._initial = Frame(stamp.at, "active", task.status, view, rest, dream)
        return cycle

    async def _validate_link(self, link: ForecastLink, view: Perspective) -> float:
        if view.future is None or view.future.status != "ok":
            raise ValueError("forecast needs verified future scenarios")
        scenarios = {f.key: f for f in view.future.question.futures}
        if (link.yes not in scenarios or link.no not in scenarios
                or link.condition not in scenarios[link.yes].yes or link.condition not in scenarios[link.no].no):
            raise ValueError("mismatched condition or future branches")
        memory = await self._store.get_expectation_state(self._scope) or {}
        item = next((i for i in memory.get("pending", []) if i["expectation_id"] == link.expectation_id), None)
        entry = await self._store.get_memory_entry(self._scope, link.source_id)
        s = self._stamp
        if (item is None or not entry or item["key"] != link.condition or needs_evidence_review(memory)
                or item.get("delivered_reply_id") is not None
                or not memory.get("scene_cleared_at", 0) < item["source_revision"] <= s.turn
                or _evidence(item, "source", {link.source_id: entry}, self._observer, s.at) is None):
            raise ValueError("forecast needs a current observed source for this condition")
        return float(item["prediction"])

    async def _imagine(self, trail: _Trail | None = None, *, interest_only: bool = False) -> Preview:
        link = None
        if (trail and self._settings.image_feedback and self._images and self._pulses
                and self._images[-1].source is self._last.imagination and self._pulses[-1].at == self._last.at
                and self._brain.clock.now_utc() - self._last.at == STEP):
            stamp = replace(self._stamp, at=self._brain.clock.now_utc())
            before = _project(self._brain, self._scope, stamp, self._pulses[:-1])
            after = _project(self._brain, self._scope, stamp, self._pulses)
            parent = self._images[-1]
            link = (parent.source, _feedback(parent.image.key, before, after, len(self._images)))
        return await _preview(self._brain, self._scope, observer_id=self._observer, seed=self._settings.seed,
                              aspiration=self._settings.aspiration, budget=self._settings.imagination_budget,
                              trail=trail, selective=self._settings.selective_imagination or self._settings.uses_composition,
                              compose=self._settings.uses_composition, link=link, preferred_details=self._preferred_details,
                              interest_only=interest_only, daytime_only=self._pending_episode is not None)

    def _check_owner(self) -> None:
        if self._runner is not None and self._runner is not asyncio.current_task():
            raise ValueError("background observation owns this interaction")

    async def _require(self, stamp: Stamp) -> None:
        self._check_owner()
        if (self._closed or self._session is not self._brain._imagination_session
                or self._store is not self._brain.store or not isinstance(self._brain.clock, FixedClock)
                or stamp != await snapshot(self._brain, self._scope)):
            raise ValueError("stale interaction")

    async def recover(self, actor: Actor, *, context: str = "") -> Frame:
        """Explicit call only. Wait outside transactions and recheck inside the write."""
        async with self._lock:
            before, stamp = self._last, self._stamp
            if before.status not in ("active", "resting"):
                raise ValueError("recovery choice outside its window")
            await self._require(stamp)
        choice = await request_recovery(self._brain, self._scope, actor, context=_brief(before, context))
        async with self._lock:
            if self._last is not before or choice.before != before.recovery:
                raise ValueError("superseded recovery choice")
            await self._require(stamp)
            if choice.action == "abstain":
                return before
            pause = await _commit_recovery(self._brain, self._scope, choice, expected=stamp)
            self._closed = True
            after = await snapshot(self._brain, self._scope)
            if (replace(after, physiology=stamp.physiology) != stamp
                    or pause != await preview_respite(self._brain, self._scope)):
                raise ValueError("interaction changed after recovery")
            self._stamp = after
            if not pause.active:
                self._last = Frame(after.at, choice.action, (await preview_return(self._brain, self._scope)).status,
                                   before.perspective, pause)
                return self._last
            self._study = await begin_cost_study(self._brain, pause, observer_id=self._observer,
                                                 prices=self._settings.prices)
            if pause.voluntary_return and after.job and after.draft and after.job.due_at > pause.as_of:
                self._window = await start_window(self._brain, self._scope)
            self._closed = False
            return await self._read()

    async def observe(self) -> Frame:
        async with self._lock:
            self._check_owner()
            if self._closed or self._study is None:
                raise ValueError("no open post-rest observation")
            return await self._read()

    async def _check_image_frame(self, frame: Frame) -> None:
        if not self._settings.uses_value or frame is not self._last:
            raise ValueError("expected the current private image frame")
        await self._require(self._stamp)

    async def image_state(self, frame: Frame) -> State:
        """Read private affect and its no-reaction control at exactly the same time."""
        async with self._lock:
            await self._check_image_frame(frame)
            return _project(self._brain, self._scope, self._stamp, self._pulses)

    async def image_contributions(self, frame: Frame) -> tuple[Contribution, ...]:
        """Current private effects in creation order. Unrated images have no row, neutral ones do."""
        async with self._lock:
            await self._check_image_frame(frame)
            if not self._pulses:
                return ()
            full = _project(self._brain, self._scope, self._stamp, self._pulses)
            return _contributions(full, self._pulses)

    async def appraise_image(self, frame: Frame, judge: Judge) -> State:
        """One explicit appraisal per new scene. Never reappraise a return or variation."""
        async with self._lock:
            await self._check_image_frame(frame)
            if not self._images or self._images[-1].source is not frame.imagination:
                raise ValueError("expected the original formation frame")
            if self._pulses and self._pulses[-1].at == frame.at:
                return _project(self._brain, self._scope, self._stamp, self._pulses)
            if self._judging:
                raise ValueError("appraisal in progress")
            image = self._images[-1].image
            self._judging = True
        try:
            feeling = await judge(image)
            if type(feeling) is not Feeling:
                raise ValueError("expected an image feeling")
            async with self._lock:
                await self._check_image_frame(frame)
                before = _project(self._brain, self._scope, self._stamp, self._pulses)
                pulses = (*self._pulses, _apply(before, feeling))
                result = _project(self._brain, self._scope, self._stamp, pulses)
                self._pulses = pulses
                return result
        finally:
            self._judging = False

    def _end(self, at: datetime, reason: str) -> Frame:
        self._closed = True
        self._preferred_details = frozenset()
        self._pending_episode = None
        self._past_episodes = _Trail()
        self._trail = None
        self._images = ()
        self._pulses = ()
        if self._last.revisit:
            self._last.revisit._superseded.set()
        self._last = Frame(at, reason, "unavailable")
        return self._last

    async def _reflect(self, now: datetime) -> Frame:
        # A gap ends the minute-by-minute study irrevocably. Only a bounded,
        # read-only comparison survives, with no work or decision capability.
        if (now - self._stamp.at) % STEP:
            raise ValueError("expected monotonic whole minutes from pause end")
        with_affect = self._settings.affective_revisit or self._settings.timed_revisit
        attention = None
        if self._runner is not None:
            attention = self._last.revisit._attention if self._last.revisit else _Attention()
        result = await _revisit(self._brain, self._scope, self._observer, self._images, now,
                                self._stamp.turn, self._settings.imagination_budget.milliseconds,
                                pulses=self._pulses if with_affect else (), timed=self._settings.timed_revisit,
                                attention=attention)
        end = await snapshot(self._brain, self._scope)
        if (self._session is not self._brain._imagination_session or self._brain.store is not self._store
                or end != replace(self._stamp, at=now) or self._brain.clock.now_utc() != now):
            return self._end(now, "stale")
        if result.status == "returned" and self._remaining_episodes:
            # Carry exclusions and topic visits, never the first episode’s reward.
            visits = tuple(t.source.interest.selected.topic for t in self._images
                           if t.source.interest and t.source.interest.selected and t.source.interest.selected.topic)
            self._past_episodes = _Trail(
                visits=self._past_episodes.visits + visits,
                images=self._past_episodes.images.union(t.image.key for t in self._images),
            )
            self._pending_episode = _PendingEpisode(self._past_episodes)
            self._remaining_episodes -= 1
        if result.status in ("returned", "expired", "incomplete"):
            self._images = ()
        self._stamp, self._trail, self._window = end, None, None
        self._closed = result.status == "spent" and self._pending_episode is None
        if result.status in ("spent", "expired", "incomplete"):
            self._pulses = ()
        if self._last.revisit:
            self._last.revisit._superseded.set()
        self._last = Frame(now, "reflecting", "unavailable", revisit=result)
        return self._last

    async def _next_episode(self, now: datetime, state: _PendingEpisode) -> Frame:
        """The old cost study is over. No synthetic rest, new input, work or outreach."""
        trail = state.trail
        opening = not trail.path
        view = await self._imagine(trail, interest_only=opening)
        if opening and view.status == "quiet":
            lead = view.interest.selected if view.interest else None
            credit = 0.0
            if lead:
                credit = lead.score + (state.credit if state.leader == lead.source_id else 0.0)
            state = _PendingEpisode(trail, lead.source_id if lead else None, credit)
            if lead and credit >= DWELL / STEP:
                view = await self._imagine(trail)
                if view.status == "imagined" and (not view.interest or view.interest.selected != lead):
                    return self._end(now, "stale")
        expected = replace(self._stamp, at=now)
        if (self._session is not self._brain._imagination_session or self._brain.store is not self._store
                or await snapshot(self._brain, self._scope) != expected or self._brain.clock.now_utc() != now):
            return self._end(now, "stale")
        self._stamp = expected
        if opening and view.status == "quiet":
            self._pending_episode = state
            self._last = Frame(now, "between", "unavailable", imagination=view, thought_step="between")
            return self._last
        following, step = trail.advance(view)
        if view.composition and view.composition.status in ("incomplete", "budget"):
            step, following = "unavailable", None
        elif view.composition and view.composition.image:
            image = view.composition.image
            if image.key in trail.images:
                return self._end(now, "stale")
            self._images += (_ImageTrace(now, image, view),)
        elif opening and view.status == "imagined":
            step, following = "exhausted", None
        self._pending_episode = _PendingEpisode(following) if following else None
        self._last = Frame(now, "episode", "unavailable", imagination=view, thought_step=step)
        return self._last

    async def _read(self) -> Frame:
        brain, scope, study = self._brain, self._scope, self._study
        assert study is not None
        now = brain.clock.now_utc()
        if (self._session is not brain._imagination_session
                or brain.store is not self._store or not isinstance(brain.clock, FixedClock)
                or now < self._stamp.at or replace(self._stamp, at=now) != await snapshot(brain, scope)):
            return self._end(now, "stale")
        if self._last.at == now and (self._runner is not None or self._last.reading is not None or self._last.revisit is not None):
            return self._last
        until = self._last.recovery.until if self._last.recovery else None
        gap = now - self._stamp.at > STEP
        if self._runner is not None and gap:
            return self._end(now, "stale")
        if self._pending_episode and (not self._last.revisit or self._last.revisit.status == "spent"):
            return await self._next_episode(now, self._pending_episode)
        reflecting = self._runner is not None and self._last.thought_step == "ended"
        if self._last.revisit is not None or (self._images and (reflecting or (until and (gap or now - until > HORIZON)))):
            return await self._reflect(now)
        row = await study.observe(brain)
        if row.status in ("closed", "stale"):
            return self._end(now, row.status)
        rest = await preview_respite(brain, scope)
        task = await preview_return(brain, scope)
        work = await inspect_window(brain, self._window) if self._window else None
        view = self._initial.perspective
        assert view is not None
        dream = None
        trail, step = self._trail, None
        outreach = None
        outlook = None
        if not rest.active:
            # Association is never promoted to an expectation, message or job.
            if not self._settings.uses_trail:
                dream = await self._imagine()
            elif trail is None:
                dream, step = Preview("quiet", self._settings.seed), "quiet"
            else:
                dream = await self._imagine(trail)
                trail, step = trail.advance(dream)
            # The private worker has no outreach decision to make, even as a preview.
            if self._runner is None:
                policy = await brain.preview_proactive(scope)
                outreach = policy["variants"][0]["effective_decision"]["action"]
            if self._settings.link and self._original is not None:
                outlook = _outlook(view, self._settings.link, self._original, row, study)
        end = await snapshot(brain, scope)
        if (self._session is not brain._imagination_session or brain.store is not self._store
                or end != replace(self._stamp, at=now) or rest.as_of != now or task.as_of != now
                or row.impulse.at != now or (work and work.at != now)):
            return self._end(now, "stale")
        # Publish the step only with the validated frame, even after a failed read and retry.
        frame = Frame(now, row.status, task.status, view, rest, dream, row, study.assessment(row),
                      outlook, work, outreach, step)
        if self._settings.uses_value and dream and dream.composition and dream.composition.image:
            self._images += (_ImageTrace(now, dream.composition.image, dream),)
        self._stamp, self._last, self._trail = end, frame, trail
        return frame

    async def prepare_selection(
        self, frame: Frame, *, selected_index: int, plan: Plan, condition_id: str,
        delivery_id: str, input_source_id: str | None = None,
    ) -> Selection:
        """Bind the host's explicit mapping for this scene. Does not record a delivery."""
        from .interaction_context import prepare_selection

        async with self._lock:
            if frame is not self._last or frame.perspective is None or frame.status == "resting":
                raise ValueError("expected a current awake frame")
            await self._require(self._stamp)
            selected = await prepare_selection(
                self._brain, self._scope, self._observer, self._settings.context, frame.perspective,
                selected_index=selected_index, plan=plan, condition_id=condition_id, delivery_id=delivery_id,
                input_source_id=input_source_id,
            )
            await self._require(self._stamp)
            return selected

    async def decide_return(self, frame: Frame, actor: Actor, *, context: str = "") -> ReturnView:
        """A separate, explicitly prompted decision. No private state is a work ticket."""
        async with self._lock:
            if (frame is not self._last or not frame.reading or frame.status == "resting"
                    or frame.return_status not in ("pending", "later", "switch", "ready")):
                raise ValueError("expected a current post-rest frame with a task")
            stamp = self._stamp
            await self._require(stamp)
        plan = await request_return(self._brain, self._scope, actor, context=_brief(frame, context))
        async with self._lock:
            if frame is not self._last or not stamp.job or plan.before.intention_id != stamp.job.intention_id:
                raise ValueError("superseded task choice")
            await self._require(stamp)
            ticket = await _commit_return(self._brain, self._scope, plan, expected=stamp)
            if plan.action != "abstain":
                self._trail = None
                self._images = ()
                self._pulses = ()
                self._ticket = ticket
                self._closed = True
            return ticket

    async def verify_work(self, trace: WorkTrace) -> Observation:
        """Reconcile just the original draft with the host's claim and save receipts."""
        if (self._window is None or not self._ticket or self._ticket.status != "ready"
                or trace.ready != self._ticket or self._brain.store is not self._store):
            raise ValueError("no matching work receipt")
        return await inspect_window(self._brain, self._window, trace=trace)
