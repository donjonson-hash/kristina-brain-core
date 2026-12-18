"""One optional clarification after an unresolved forecast miss. No dispatch or belief writes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from .authoring import _before, _values
from .authoring_ru import _clean
from .clarification_ru import Reading, read_support
from .consequences import Row, _group
from .dialogue import dialogue_proactive_block_reason, is_repeated_question
from .expectations import _validate_ids
from .forecast_review import ForecastReview, review_forecast
from .reading_change import _eligible, _key
from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

Status = Literal["ask", "waiting", "answered", "direct", "skip", "expired", "unverified", "stale"]
Next = Literal["discuss", "listen", "step_back", "stop", "drop_assumption", "hold"]
_QUESTION = "Как мне сейчас лучше тебя поддержать?"
_SCENE, _BIND, _QUESTION_KEY = "cl1.s.", "cl1.b.", "cl1.q."
_REPLY, _VALUE, _ORIGIN, _CLOSED = "cl1.r.", "cl1.v.", "cl1.o.", "cl1.x."
_LIMIT = 0.20
_OPEN = re.compile(
    r"(?:мне (?:стало |сейчас )?(?:обидно|тяжело|не по себе|грустно|больно)(?: от этих слов)?|"
    r"я (?:ожидал[а]?|ждал[а]?) (?:от тебя )?(?:чего-то )?другого|"
    r"мне (?:сейчас )?нужна (?:твоя )?поддержка|мне не хватает поддержки)"
)
_NEXT: dict[Reading, Next] = {
    "together": "discuss", "listen": "listen", "space": "step_back", "decline": "stop",
    "correction": "drop_assumption", "unclear": "hold",
}


def response_cues(
    scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, delivery_id: str, text: str,
) -> list[str]:
    """Append to the initial observation's cues. Use alone on the answer to the question."""
    _validate_ids(delivery_id=delivery_id, scene_id=scene_id)
    scene = _key(scope_id, _group(scope_id, observer_id, partner_id, context_id) + "/" + scene_id)
    value: str = read_support(text)
    if value == "unclear" and isinstance(text, str) and len(text) <= 320 and _OPEN.fullmatch(_clean(text).strip(" .!")):
        value = "open"
    cues = [_REPLY + _key(scope_id, delivery_id), _VALUE + value, _ORIGIN + scene]
    if value != "open":
        cues.append(_CLOSED + scene)
    return cues


@dataclass(frozen=True, slots=True)
class Clarification:
    status: Status
    revision: int
    turn: int
    sources: tuple[str, ...] = ()
    reading: Reading | None = None
    next_step: Next = "hold"
    question: str | None = None
    scene: str = field(default="", repr=False)
    binding: str = field(default="", repr=False)

    @property
    def candidate_reply(self) -> str | None:
        """A scene-local application of the answer, never an instruction to send."""
        return {
            "discuss": "Давай вместе разберём варианты. Решение за тобой.",
            "listen": "Я рядом. Слушаю.",
            "drop_assumption": "Спасибо за поправку. Я неверно тебя поняла.",
        }.get(self.next_step)

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
        scene_id: str, delivery_id: str,
    ) -> bool:
        if self.status not in ("ask", "waiting", "direct", "answered"):
            return False
        return self == await preview_clarification(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            scene_id=scene_id, delivery_id=delivery_id,
        )


def question_cues(scope_id: str, view: Clarification, *, delivery_id: str, text: str) -> list[str]:
    """Use only after rechecking the preview, for the exact delivered question."""
    _validate_ids(delivery_id=delivery_id)
    if view.status != "ask" or view.question != text or text != _QUESTION:
        raise ValueError("no matching clarification to register")
    return [_SCENE + view.scene, _BIND + view.binding, _QUESTION_KEY + _key(scope_id, delivery_id)]


def _observed(row: Row, observer: str, partner: str) -> bool:
    source = row["source"]
    required = {"associative", "semantic", "episodic"}
    latest = {n["zone"]: n for n in row["interpretations"]}
    return bool(
        source["channel"] == "observation" and source["kind"] in ("observed", "confirmed")
        and source["observer_id"] == observer and source["author_id"] == partner
        and required.issubset(active_zones(row))
        and all(latest[z].get("router_version") == 1 and latest[z]["source_revision"] == source["revision"]
                for z in required)
    )


def _value(row: Row, key: str, scene: str) -> str | None:
    values = _values(row, _VALUE)
    if _values(row, _REPLY) != {key} or _values(row, _ORIGIN) != {scene} or len(values) != 1:
        return None
    value = values.pop()
    return value if value in _NEXT or value == "open" else None


def _latest(row: Row, dialogue: Row) -> bool:
    return bool(row["revision"] == dialogue.get("revision") == dialogue.get("last_user_revision")
                and row["event_id"] == dialogue.get("last_user_event_id"))


async def _read(
    brain: BrainEngine, scope: str, observer: str, partner: str, scene: str, receipt: str,
    review: ForecastReview, dialogue: Row, *, history: bool = False,
) -> Clarification:
    turn = int(dialogue.get("revision", 0))
    identity = (review.revision, turn)
    invalid = Clarification("unverified", *identity)
    skip = Clarification("skip", *identity)
    expired = Clarification("expired", *identity)
    if review.status != "ok" or not review.diagnosis or not review.evidence:
        return invalid
    latest = review.evidence[-1]
    origin = latest.response_source_id
    entries = await brain.store.find_memory_entries(scope, (), source_ids=[origin], limit=1)
    if not entries or not _observed(entries[0], observer, partner):
        return invalid
    anchor = entries[0]["source"]
    value = _value(entries[0], _key(scope, receipt), scene)
    if not value:
        return skip
    binding = _key(scope, "/".join((scene, review.binding, origin, str(anchor["revision"]), _QUESTION)))
    if value != "open":
        if not history and not _latest(anchor, dialogue):
            return expired
        reading = cast(Reading, value)
        return Clarification("direct", *identity, (origin,), reading, _NEXT[reading], scene=scene, binding=binding)
    if (not review.prediction or review.diagnosis.hypothesis != "uncertain"
            or latest.response not in ("objection", "other")
            or getattr(review.prediction, latest.response) > _LIMIT):
        return skip
    questions = await brain.store.find_memory_entries(scope, [_SCENE + scene], limit=2)
    if not questions:
        if history:
            return skip
        if not _latest(anchor, dialogue):
            return expired
        if await brain.store.find_memory_entries(scope, [_CLOSED + scene], limit=1):
            return skip
        if (dialogue_proactive_block_reason(dialogue, brain.clock.now_utc())
                or is_repeated_question(_QUESTION, dialogue)):
            return skip
        return Clarification("ask", *identity, (origin,), question=_QUESTION, scene=scene, binding=binding)
    if len(questions) != 1 or not _eligible(questions[0], observer):
        return invalid
    q = questions[0]
    sent = q["source"]
    link = _key(scope, sent["delivery_id"])
    if (_values(q, _SCENE) != {scene} or _values(q, _BIND) != {binding}
            or _values(q, _QUESTION_KEY) != {link} or sent["revision"] != anchor["revision"] + 1
            or not _before(anchor, sent) or _values(q, "cf1.g.")):
        return invalid
    sources = (origin, sent["source_id"])
    if turn == sent["revision"] and dialogue.get("last_reply_id") == sent["event_id"]:
        return Clarification("waiting", *identity, sources, scene=scene, binding=binding)
    if not history and turn != sent["revision"] + 1:
        return expired
    answers = await brain.store.find_memory_entries(scope, [_REPLY + link], limit=2)
    if history and not answers:
        return skip
    if len(answers) != 1 or not _observed(answers[0], observer, partner):
        return invalid
    answer = answers[0]
    incoming = answer["source"]
    value = _value(answer, link, scene)
    if (not value or incoming["revision"] != sent["revision"] + 1 or not _before(sent, incoming)
            or (not history and not _latest(incoming, dialogue))
            or _values(answer, "cf1.g.")):
        return invalid
    reading = cast(Reading, value if value != "open" else "unclear")
    return Clarification("answered", *identity, (*sources, incoming["source_id"]), reading, _NEXT[reading],
                         scene=scene, binding=binding)


async def preview_clarification(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, delivery_id: str,
) -> Clarification:
    """Interpret only the live exchange. An unanswered question never generates a reminder."""
    group = _group(scope_id, observer_id, partner_id, context_id)
    scene = _key(scope_id, group + "/" + scene_id)
    review = await review_forecast(
        brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
        scene_id=scene_id, delivery_id=delivery_id,
    )
    dialogue = await brain.store.get_dialogue_state(scope_id) or {}
    result = await _read(brain, scope_id, observer_id, partner_id, scene, delivery_id, review, dialogue)
    if (review.status == "ok" and (
        (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0) != review.revision
        or (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0) != result.turn
        or not (await brain.profile_for(scope_id)).memory_routing
    )):
        return Clarification("stale", review.revision, result.turn)
    return result
