"""One private recovery decision. The caller owns the actor and any private journal."""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING

from .respite import RespiteView, _commit_respite, preview_respite

if TYPE_CHECKING:
    from ._interaction_guard import Stamp
    from .engine import BrainEngine
    from .llm_provider import LLMProvider

Actor = Callable[[str], Awaitable[str]]
MAX_AGE = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class RecoveryChoice:
    before: RespiteView
    action: str
    minutes: int = 0
    method: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.before.enabled or type(self.minutes) is not int:
            raise ValueError("invalid choice")
        actions = ("resume", "abstain") if self.before.active else ("continue", "switch", "pause", "abstain")
        if self.action not in actions:
            raise ValueError("choice does not apply to this state")
        if self.action == "pause":
            if not 1 <= self.minutes <= 60:
                raise ValueError("invalid duration")
        elif self.minutes != 0:
            raise ValueError("duration applies only to a pause")
        if self.method is not None and (
            self.action not in ("switch", "pause") or not isinstance(self.method, str)
            or not self.method.strip() or len(self.method) > 240 or not self.method.isprintable()
        ):
            raise ValueError("invalid private description")


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


def _parse(view: RespiteView, reply: str) -> RecoveryChoice:
    if not isinstance(reply, str) or len(reply) > 4096:
        raise ValueError("invalid recovery response")
    try:
        data = json.loads(reply, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("invalid recovery response") from None
    if not isinstance(data, dict) or not isinstance(data.get("action"), str):
        raise ValueError("missing recovery action")
    required = {"action", "minutes"} if data["action"] == "pause" else {"action"}
    if data["action"] in ("pause", "switch") and isinstance(data.get("method"), str):
        required.add("method")
    if set(data) != required:
        raise ValueError("unexpected recovery fields")
    return RecoveryChoice(view, data["action"], data.get("minutes", 0), data.get("method"))


def model_actor(provider: LLMProvider) -> Actor:
    """Use only the caller-supplied provider. The host handles timeouts and shutdown."""
    async def complete(prompt: str) -> str:
        return await provider.complete([{"role": "user", "content": prompt}], json_mode=True, max_tokens=256)

    return complete


async def request_recovery(
    brain: BrainEngine, scope_id: str, actor: Actor, *, context: str, rotation: int = 0,
) -> RecoveryChoice:
    """Read first, then ask once outside the transaction. No implicit action on failure."""
    if not isinstance(context, str) or len(context) > 4000:
        raise ValueError("invalid recovery context")
    view = await preview_respite(brain, scope_id)
    if not view.enabled:
        raise ValueError("daytime recovery is disabled")
    options = [
        "continue — продолжить текущее занятие",
        "pause — сделать перерыв для отдыха",
        "switch — переключиться на другое дело",
    ]
    if view.active:
        options = ["resume — закончить текущую паузу досрочно"]
    options.append("abstain — оставить всё как есть и воздержаться от решения")
    if rotation:
        offset = rotation % len(options)
        options = options[offset:] + options[:offset]
    prompt = (
        f"{context}\nКак ты поступишь сейчас? Любой из вариантов допустим.\n"
        + "\n".join(options)
        + "\nОтветь одним объектом JSON. В поле action укажи код варианта."
    )
    if not view.active:
        prompt += (
            " Только для pause укажи minutes от 1 до 60 целым числом. "
            "Для pause и switch можешь добавить method — одной строкой до 240 знаков своими словами, "
            "чем ты хочешь заняться. Можно оставить это при себе."
        )
    return _parse(view, await actor(prompt))


async def commit_recovery(brain: BrainEngine, scope_id: str, plan: RecoveryChoice) -> RespiteView:
    """Apply one fresh choice. Method text is never persisted, interpreted or executed."""
    return await _commit_recovery(brain, scope_id, plan)


async def _commit_recovery(
    brain: BrainEngine, scope_id: str, plan: RecoveryChoice, *, expected: Stamp | None = None,
) -> RespiteView:
    if scope_id != plan.before.scope_id:
        raise ValueError("wrong recovery scope")
    if plan.action == "abstain":
        return await preview_respite(brain, scope_id)
    minutes = None if plan.action in ("continue", "switch") else plan.minutes
    return await _commit_respite(brain, scope_id, plan.before, minutes=minutes, max_age=MAX_AGE, expected=expected)
