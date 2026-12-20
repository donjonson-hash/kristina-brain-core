"""Bounded, host-started background observation on a dedicated sandbox clock."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from datetime import datetime

from .clock import FixedClock
from .composition import Image
from .image_affect import Judge
from .interaction import Interaction
from .private_intention import STEP

_owners: dict[FixedClock, asyncio.Task[str]] = {}


@dataclass(frozen=True, slots=True)
class Tick:
    minute: int
    kind: str
    image: int | None = None
    basis: str | None = None
    episode: int = 1
    interest_reason: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Run:
    task: asyncio.Task[str]
    _log: list[Tick] = field(repr=False)

    @property
    def events(self) -> tuple[Tick, ...]:
        """A passive snapshot. No scene keys, source references or language-model output."""
        return tuple(self._log)


def start(
    cycle: Interaction, *, minutes: int, judge: Judge | None = None, interval_seconds: float = 0.0,
    second_episode: bool = False, episode_limit: int | None = None,
) -> Run:
    """Take over an accepted pause. The caller owns the judge timeout and awaits/cancels the task."""
    clock = cycle._brain.clock
    if type(second_episode) is not bool:
        raise ValueError("expected a boolean second-episode switch")
    if episode_limit is None:
        episode_limit = 2 if second_episode else 1
    elif second_episode or type(episode_limit) is not int or not 1 <= episode_limit <= 3:
        raise ValueError("use either second_episode=True or an episode limit from 1 to 3")
    if type(minutes) is not int or not 1 <= minutes <= 540:
        raise ValueError("expected 1 to 540 model minutes")
    if not math.isfinite(interval_seconds) or interval_seconds < 0:
        raise ValueError("expected a nonnegative finite tick interval")
    if (not isinstance(clock, FixedClock) or not cycle._settings.timed_revisit
            or cycle._runner is not None or clock in _owners or cycle._closed or cycle._lock.locked()
            or cycle._study is None or cycle._last.status != "resting" or cycle._judging
            or clock.now_utc() != cycle._stamp.at):
        raise ValueError("expected an unowned timed sandbox during a pause")
    log: list[Tick] = []
    task = asyncio.get_running_loop().create_task(
        _drive(cycle, clock, clock.now_utc(), minutes, judge, interval_seconds, log),
        name="private-imagery",
    )
    _owners[clock] = cycle._runner = task
    cycle._remaining_episodes = episode_limit - 1

    def release(done: asyncio.Task[str]) -> None:
        # Also runs if cancelled before the first tick. Never make a partial run resumable.
        if _owners.get(clock) is done:
            del _owners[clock]
        cycle._end(clock.now_utc(), "closed")
        cycle._runner = None

    task.add_done_callback(release)
    return Run(task, log)


async def _drive(
    cycle: Interaction, clock: FixedClock, began: datetime, minutes: int,
    judge: Judge | None, interval: float, log: list[Tick],
) -> str:
    images: list[Image] = []
    episode = 1
    offset = 0
    for minute in range(1, minutes + 1):
        await asyncio.sleep(interval)
        if cycle._brain.clock is not clock or clock.now_utc() != began + (minute - 1) * STEP:
            return "stale"
        at = clock.advance(minutes=1)
        frame = await cycle.observe()
        if (frame.status in ("closed", "stale") or frame.at != at
                or cycle._brain.clock is not clock or clock.now_utc() != at):
            return "stale"
        view, result = frame.imagination, frame.revisit
        if frame.work or (frame.reading and frame.reading.intention) or frame.outreach == "message":
            return "interrupted"
        if result:
            if result.status == "returned":
                if (result.selected_at != at or not await result.is_current(
                        cycle._brain, cycle._scope, observer_id=cycle._observer)):
                    return "stale"
                index, = [i for i, image in enumerate(images, start=offset) if image is result.image]
                log.append(Tick(minute, "returned", index, result.basis, episode))
            else:
                log.append(Tick(minute, result.status, episode=episode))
                if result.status == "spent" and not cycle._closed:
                    offset += len(images)
                    images.clear()
                    continue
                if result.status in ("timeout", "incomplete", "expired", "spent"):
                    return result.status
        elif view and view.composition and view.composition.image:
            image = view.composition.image
            if offset and not images:
                episode += 1
            if judge is not None:
                try:
                    await cycle.appraise_image(frame, judge)
                except ValueError:
                    # A concurrent change invalidates the pending rating. Malformed ratings still fail.
                    try:
                        await cycle._require(cycle._stamp)
                    except ValueError:
                        return "stale"
                    raise
            if cycle._brain.clock is not clock or clock.now_utc() != at:
                return "stale"
            log.append(Tick(minute, "developed" if frame.thought_step == "develop" else "formed", offset + len(images),
                            episode=episode))
            images.append(image)
        else:
            kind = frame.thought_step or frame.status
            reason = view.interest.reason if view and view.interest else None
            log.append(Tick(minute, kind, episode=episode, interest_reason=reason))
            if kind in ("exhausted", "timeout", "stopped", "unavailable", "disabled"):
                return kind
            if kind == "ended" and not images:
                return "quiet"
    return "elapsed"
