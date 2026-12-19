"""Opt-in personal conclusions, isolated from forecasts and goal selection."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from .authoring import _before, _values
from .authoring_ru import _IMAGINE, _clean
from .expectations import _validate_ids
from .reading_change import _eligible, _key, _signature
from .reading_stance_ru import _HEDGE, _OTHER_VOICE
from .routing import _reading

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .provenance import MemorySource
    from .state_store import StateStore

Row = dict[str, Any]
State = Literal["insufficient", "supported", "contested", "revised", "withdrawn"]
Side = Literal["affirm", "deny", "withdraw", "conflict"]
_MEMBER = "@conviction.member"
_TOPIC = "@conviction.topic."
_SIDE = "@conviction.side."
_EPISODE = "@conviction.episode."
_REPORT = "@conviction.report."
_VIA = "@conviction.via."
_TARGET = "@conviction.target."
_REPEAT = "@conviction.repeat."
_LIMIT = 128
_LESSON = re.compile(
    r"^(?:(?:тогда|так|теперь|поэтому|после этого|в итоге) )?я (?:снова |тогда |теперь |наконец |еще раз )?"
    r"(?:поняла|осознала|увидела|заметила|убедилась(?: в том)?|решила|сделала вывод|пришла к выводу|усвоила),? что (.+)$"
)
_BARRIER = re.compile(r"^я (?:отказываюсь от (?:убеждения|вывода)|больше не считаю|отзываю свой вывод),? что (.+)$")
_EXCEPTION = re.compile(r"^я поступила вопреки (?:своему )?убеждению,? что (.+)$")
_EXCLUDE = re.compile(
    r"[?«»“”\";:]|\b(?:якобы|вроде|будто|придумала(?! (?:финал|название|сюжет|мелодию)\b)|фантазирую|выдумала|если|бы|по мнению|говорят|"
    r"героиня|персонаж|планировала|хотела|собиралась|планирую|завтра|хочу|в рассказе|в романе|в книге)\b"
)
_UNCERTAIN = re.compile(
    r"\b(?:всегда ли|иногда|возможно|скорее|может|только|всегда|никогда|совсем|всякий|обязательно|"
    r"по-прежнему|часто|редко|просто|каждый|все|везде|однако|кроме|безусловно|вовсе|лишь|ли|ни|"
    r"вчера|сегодня|сейчас|мне|мое|моя|я|он|она|его|ее|ты|но|или|бывает)\b"
)
_PREDICATE = re.compile(r"(?:[а-я-]+(?:ет|ит|ат|ят|ут|ют|ется|ится|ются|атся|ятся)|это|нужн[аоы]?|важн[аоы]?)$")


def _claim(scope: str, value: str) -> tuple[str, Side] | None:
    """Keep the entire proposition. Negation is narrow and attached to a predicate."""
    value = _clean(value).strip(" .!")
    if (not 3 <= len(value) <= 160 or _UNCERTAIN.search(value) or _HEDGE.search(value)
            or _EXCLUDE.search(value) or _OTHER_VOICE.search(value)):
        return None
    value = re.sub(r" (?:—|–|-) (?:это )?", " означает ", value)
    words = value.split()
    if not 2 <= len(words) <= 16 or not all(re.fullmatch(r"[а-я-]+", w) for w in words):
        return None
    polarity: Side = "affirm"
    if "не" in words:
        idx = words.index("не")
        if idx == 0 or words.count("не") != 1 or idx + 1 >= len(words) or not _PREDICATE.fullmatch(words[idx + 1]):
            return None
        words.pop(idx)
        polarity = "deny"
    if not any(_PREDICATE.fullmatch(w) for w in words[1:]):
        return None
    return _key(scope, " ".join(words)), polarity


_NOT_EXPERIENCE = re.compile(
    r"\b(?:не|ни|повторила|повторяла|повторяю|пересказ\w*|помню|вспомнила|могла|мечтала|мечтаю|надеялась|намеревалась|"
    r"обещала|думала|считала|решила|верила|делала вид|планировала|собиралась|"
    r"вывод\w*|убеждени\w*|утверждени\w*|принцип\w*|фразу|эту мысль|свои слова|те же слова)\b"
)
_MODIFIER = re.compile(
    r"\bя (?:(?:от (?:волнения|страха|радости|усталости)|по совету [а-я]+|в одиночку|заново|заранее|молча|сама|снова|вновь|вдруг|"
    r"случайно|сначала|впервые|внимательно|подробно|наскоро|быстро|медленно|спокойно|лично|"
    r"недавно|тогда|вчера|сегодня|утром|вечером|ночью|днем|наконец) )+"
)


def _event_text(line: str) -> str:
    line = re.sub(r"^(?:наутро|на следующий день|накануне) ", "", line)
    line = re.sub(r" (?:вчера|сегодня|утром|вечером|ночью|днем)$", "", line)
    return _MODIFIER.sub("я ", line)


def _episode(scope: str, line: str) -> str | None:
    # Challenging someone else's conclusion is itself an action.
    checked = re.sub(r"\b(оспорила|проверила|обсудила) вывод ", r"\1 аргумент ", line)
    if _HEDGE.search(line) or _NOT_EXPERIENCE.search(checked) or re.search(r"\bя (?:поняла|осознала|убедилась)\b", line):
        return None
    # A real observation may inspire a fictional image. Only use the
    # preceding observation as evidence, never the invented continuation.
    observed = _event_text(line).partition(" и придумала ")[0]
    # Asking about someone's preference is an action by the speaker.
    # Keep the entire question complement, including the other person's role.
    if re.fullmatch(r"я спросила у [а-я-]+, (?:куда|что|как|когда) [а-я -]{3,120}", observed):
        return _key(scope, observed)
    signature = _signature(scope, observed, event=True)
    return signature.removeprefix("@experience.") if signature else None


def _repeat(scope: str, line: str) -> str:
    # Veto only. Never retrieve a particular experience by unordered words.
    words = re.findall(r"[а-я0-9-]+", _event_text(line))
    return _key(scope, " ".join(sorted(words[words.index("я") + 1:])))


def infer(scope: str, text: str) -> Row:
    """Pass hashes and closed tags only. A bare opinion is never independent evidence."""
    if len(text) > 1024:
        return {}
    body = _clean(text).rstrip(".!")
    voice = re.sub(r"\bя предложила (?!что\b)", "я ", body)
    voice = voice.replace("я спросила у ", "я уточнила у ")
    context = re.sub(r"\bи придумала (?=[а-я])", "и создала ", body)
    if _EXCLUDE.search(context) or _IMAGINE.search(re.sub(r"\bвоображение\b", "", body)) or _OTHER_VOICE.search(voice):
        return {}
    barrier = _BARRIER.fullmatch(body)
    if barrier:
        key = _claim(scope, barrier[1])
        return {"topic": key[0], "side": "withdraw", "target": key[1]} if key else {}
    lines = re.split(r"[.!] +", body)
    if len(lines) > 2:
        return {}
    link = len(lines) == 1
    if link:
        parts = re.split(r", (?:потому что|так как) ", body)
        if len(parts) != 2:
            event = _episode(scope, body)
            return {"report": event} if event else {}
        lesson, experience = parts
    else:
        experience, lesson = lines
    match = _LESSON.fullmatch(lesson)
    conflict = _EXCEPTION.fullmatch(lesson)
    selected = match or conflict
    if not selected:
        return {}
    event = _episode(scope, experience)
    key = _claim(scope, selected[1])
    if not event or not key:
        return {}
    return {
        "topic": key[0], "side": "conflict" if conflict else key[1], "target": key[1],
        "event": event, "link": link, "repeat": _repeat(scope, experience),
    }


async def attach(
    store: StateStore, scope: str, source: Row, hints: Row, cues: list[str], notes: list[Row], now: datetime,
) -> None:
    """Register evidence inside the same source CAS, without writing to prediction counts."""
    if hints.get("report"):
        cues.append(_REPORT + hints["report"])
    else:
        if hints.get("link"):
            # The previous reading experiment can supply an existing episode.
            event = hints["event"]
            rows = await store.find_memory_entries(scope, [_REPORT + event, "@experience." + event], limit=2)
            if len(rows) != 1 or not _eligible(rows[0], source["observer_id"]) or not _before(rows[0]["source"], source):
                return
            cues.append(_VIA + rows[0]["source"]["source_id"])
        if hints.get("event"):
            cues.extend((_EPISODE + hints["event"], _REPEAT + hints["repeat"]))
        cues.append(_TARGET + hints["target"])
        cues.extend((_MEMBER, _TOPIC + hints["topic"], _SIDE + hints["side"]))
    if not any(n["zone"] == "associative" for n in notes):
        notes.append(_reading(source, "associative", "linked-cues", len(notes) + 1, now))


@dataclass(frozen=True, slots=True)
class Ground:
    """The delivered conclusion and its episode, sometimes the same source."""

    statement: MemorySource
    experience: MemorySource | None
    side: Side
    state: State


@dataclass(frozen=True, slots=True)
class Conviction:
    topic: str
    state: State
    current: MemorySource | None
    history: tuple[Ground, ...]


@dataclass(frozen=True, slots=True)
class Convictions:
    status: Literal["ok", "disabled", "incomplete", "stale"]
    scope_id: str
    revision: int
    items: tuple[Conviction, ...] = ()

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        if self.status != "ok" or self.scope_id != scope_id or not (await brain.profile_for(scope_id)).memory_routing:
            return False
        state = await brain.store.get_expectation_state(scope_id) or {}
        return bool(state.get("rev", 0) == self.revision)


def _source(row: Row) -> MemorySource:
    from .provenance import MemorySource

    return MemorySource.model_validate({k: row["source"][k] for k in MemorySource.model_fields})


def _fold(topic: str, rows: list[Row], reports: dict[str, Row], observer: str) -> Conviction | None:
    seen: set[str] = set()
    history: list[Ground] = []
    active: Side | None = None
    current: MemorySource | None = None
    state: State = "insufficient"
    streak: Side | None = None
    count = 0
    revised = False
    boundary = 0
    for row in rows:
        statement = _source(row)
        sides = _values(row, _SIDE)
        if len(sides) != 1:
            continue
        side = cast(Side, sides.pop())
        event: MemorySource | None = None
        if side in ("conflict", "withdraw") and (active or streak) not in _values(row, _TARGET):
            continue
        if side == "withdraw":
            state, active, current, streak, count, revised = "withdrawn", None, None, None, 0, False
            boundary = row["source"]["revision"]
        elif side in ("affirm", "deny", "conflict"):
            keys = _values(row, _EPISODE)
            if len(keys) != 1:
                continue
            via = _values(row, _VIA)
            if len(via) > 1:
                continue
            episode = reports.get(next(iter(via))) if via else row
            if via and (not episode or not _eligible(episode, observer)
                        or episode["source"]["revision"] <= boundary or not _before(episode["source"], row["source"])):
                continue
            assert episode is not None
            event = _source(episode)
            ids = {"episode:" + keys.pop(), "delivery:" + str(event.delivery_id), "event:" + event.event_id,
                   "delivery:" + str(statement.delivery_id), "event:" + statement.event_id}
            ids.update("repeat:" + key for key in _values(row, _REPEAT))
            if not seen.isdisjoint(ids):
                continue
            seen.update(ids)
            if side != "conflict":
                count = count + 1 if streak == side else 1
                streak = side
                if count >= 2:
                    revised = revised or (active is not None and side != active)
                    active, current = side, statement
                    state = "revised" if revised else "supported"
                elif active is not None:
                    state, current = "contested", None
                else:
                    state = "insufficient"
        else:
            continue
        history.append(Ground(statement, event, side, state))
    return Conviction(topic, state, current, tuple(history)) if history else None


async def discover_convictions(brain: BrainEngine, scope_id: str, *, observer_id: str) -> Convictions:
    """Discover patterns without a supplied claim. A partial history cannot justify a position."""
    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    _validate_ids(observer_id=observer_id)
    if not (await brain.profile_for(scope_id)).memory_routing:
        return Convictions("disabled", scope_id, 0)
    state = await brain.store.get_expectation_state(scope_id) or {}
    rev = state.get("rev", 0)
    groups: dict[str, list[Row]] = defaultdict(list)
    via: set[str] = set()
    if state.get("source_heads", {}).get("observer_id") == observer_id:
        rows = await brain.store.find_memory_entries(scope_id, [_MEMBER], limit=_LIMIT + 1)
        if len(rows) > _LIMIT:
            return Convictions("incomplete", scope_id, rev)
        for row in reversed(rows):
            topics = _values(row, _TOPIC)
            if len(topics) == 1 and _eligible(row, observer_id):
                groups[topics.pop()].append(row)
                via.update(_values(row, _VIA))
    reports = {}
    if via:
        found = await brain.store.find_memory_entries(scope_id, (), source_ids=sorted(via), limit=len(via))
        reports = {r["source"]["source_id"]: r for r in found}
    items = tuple(item for topic, group in groups.items() if (item := _fold(topic, group, reports, observer_id)))
    result = Convictions("ok", scope_id, rev, items)
    return result if await result.is_current(brain, scope_id) else Convictions("stale", scope_id, rev)
