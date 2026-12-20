"""Experimental attribution of a new reading to a separately delivered personal episode."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .authoring import Meaning, _active, _before, _values, recall_meaning
from .authoring_ru import _ENDING, _IMAGINE, _WORK, _split
from .reading_stance_ru import _HEDGE, _OTHER_VOICE
from .routing import _reading, active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .provenance import MemorySource
    from .state_store import StateStore

Row = dict[str, Any]
_WHY = re.compile(
    r"\b(?:почему|из-за чего|что (?:именно )?(?:изменило|заставило|повлияло|побудило)|по какой причине|"
    r"какое (?:событие|переживание) (?:изменило|повлияло|заставило))\b"
)
_VIEW_WORD = re.compile(
    r"\b(?:понима\w*|поняла|мнени\w*|смысл\w*|прочтен\w*|тракт\w*|взгляд\w*|переосмысл\w*|"
    r"отношени\w*|значи\w*|видишь|читаешь|воспринима\w*|интерпрет\w*)\b"
)
_REASON = re.compile(
    r"\b(?:потому,? что|так как|из-за(?: того,? что)?|благодаря(?: тому,? что)?|"
    r"причина в том,? что|к (?:такому|этому|новому) пониманию меня привело то,? что|"
    r"(?:и )?(?:именно )?поэтому|(?:и )?это (?:изменило|заставило|побудило)|"
    r"заставил[аои]? меня|изменил[аои]? (?:мое понимание|мой взгляд|для меня смысл))\b"
)
_UNSAFE = re.compile(
    r"\b(?:если|не|нет|ни|бы|якобы|будто|вроде|выдумал\w*|придумал\w*|хотела|планировала|"
    r"показалось|показался|представил\w*|наверное|может|вряд ли|допустим|по словам|собиралась|"
    r"гипотез\w*|фантаз\w*|по-прежнему|как прежде|как и раньше|все так же|без изменений)\b|[?«»“”\"]"
)
_OWNER = re.compile(r"\b(?:для меня|я (?:теперь |сейчас |иначе )?(?:вижу|понимаю|поняла|считаю|читаю))\b")
_CHANGE = re.compile(r"\bя (?:изменила|поменяла|пересмотрела) (?:свое )?(?:мнение|понимание|отношение)\b")
_TIME = re.compile(r"^(?:(?:вчера|сегодня|однажды|утром|вечером|днем|ночью|тогда|потом|недавно|"
                   r"в (?:понедельник|среду|четверг|пятницу|субботу|воскресенье)|во вторник) )+")
_EVENT = "@experience."
_VIEW = "@view-content."
_LINK = "@because."


def _key(scope: str, value: str) -> str:
    return hashlib.sha256((scope + "\0" + value).encode()).hexdigest()[:32]


def _signature(scope: str, phrase: str, *, event: bool) -> str | None:
    """Compare a bounded ordered clause. Preserve direction, quantities and actor order."""
    phrase = _TIME.sub("", phrase.strip(" .,!—"))
    if event and not phrase.startswith("я "):
        return None
    phrase = re.sub(r"^(?:именно )?(?:я )?(?:сама )?", "", phrase)
    phrase = _TIME.sub("", phrase)
    if re.search(r"[.!?;:]|\b(?:она|он|они|ей|ему|мы|но|зато)\b", phrase):
        return None
    # A nominal reference can invert the order of an object and its location.
    # Keep the action; a mere mention of a similar object is insufficient.
    phrase = re.sub(r"^(?:эта )?находка (.+?) (на [а-я]+)$", r"нашла \2 \1", phrase)
    phrase = re.sub(r"^(?:эта )?находка ", "нашла ", phrase)
    phrase = re.sub(r"^(?:эта )?встреча (?:с|со) ", "встретила ", phrase)
    phrase = re.sub(r"^вернулась (в [а-я]+ [а-я]+) и (нашла .+)$", r"\2 \1", phrase)
    phrase = re.sub(r"^(.+?), котор\w+ я нашла (.+)$", r"нашла \2 \1", phrase)
    if not re.match(r"^[а-я-]+ла(?:сь)? ", phrase):
        return None
    words = re.findall(r"[а-яa-z0-9-]+", phrase)
    if not 2 <= len(words) <= 24 or any(w in {"я", "мне"} for w in words):
        return None
    # The surface case of an observed participant can change between
    # "видела бегунью, которая ..." and "видела, как бегунья ...".
    if words[0] in {"увидела", "видела", "услышала", "слышала"}:
        # Keep grammatical roles in ordinary reported observations. Only
        # normalize the object of a relative clause into a subject.
        for i, word in enumerate(words):
            if i > 1 and word == "которая":
                words[i - 1] = re.sub("ю$", "я", re.sub("у$", "а", words[i - 1]))
        words = [w for w in words if w not in {"как", "которая"}]
        if len(words) < 3:
            return None
        return _EVENT + _key(scope, " ".join(words))
    if not any(len(w) >= 3 for w in words[1:]):
        return None
    return _EVENT + _key(scope, " ".join(_ENDING.sub("", w) for w in words))


def _reason(body: str) -> tuple[str, str] | None:
    """Keep only explicit links. 'After' and 'when' by themselves do not qualify."""
    markers = list(_REASON.finditer(body))
    if len(markers) != 1:
        return None
    m = markers[0]
    left, right = body[:m.start()].strip(" ,.—"), body[m.end():].strip(" ,.—")
    if m[0].startswith(("причина", "к ")):
        return right, left
    if m[0].startswith(("потому", "так как", "из-за", "благодаря")):
        clause = re.split(r"[.!;]", left)[-1].strip()
        if _OWNER.search(clause) or _CHANGE.search(clause) or clause == "все изменилось":
            if re.search(r"[,;] (?:и )?(?:я|он|она|мы|они|геро\w*)\b", clause):
                return None
            episode, _, followup = right.partition(". ")
            if followup and not _OWNER.search(followup):
                return None
            return episode, followup or left
        if left not in {"", "именно"}:
            return None
        parts = re.split(r"[,!.] ?(?=(?:теперь |сейчас |для меня |я ))", right, maxsplit=1)
        return (parts[0], parts[1]) if len(parts) == 2 else None
    if "заставил" in m[0] and not _VIEW_WORD.search(right.partition(".")[0]):
        return None
    return left, right


def signals(scope: str, text: str, hints: Row | None) -> Row:
    """Ephemeral turn analysis. Only scoped hashes reach the dialogue state."""
    if len(text) > 4096:
        return {}
    body, titles = _split(text)
    body = " ".join(body.split())
    if _IMAGINE.search(body) or _OTHER_VOICE.search(body) or _UNSAFE.search(body) or _HEDGE.search(body):
        return {}
    if not hints:
        # A physical object can itself be a creative work. Only allow
        # handling it when no act of writing or fictitious scene is present.
        context = body
        if re.search(r"\b(?:нашла|отдала|принесла|забрала|передала)\b", body):
            context = re.sub(r"\b(?:рукопис[ьи]|рисунки|рисунок|открытк[иу]|книг[иу])\b", "", body)
        if titles or _WORK.search(context):
            return {}
        key = _signature(scope, body, event=True)
        return {"event": key} if key else {}
    if hints["kind"] != "rethink" or not hints.get("personal") or len(set(titles)) != 1:
        return {}
    link = _reason(body)
    reading = link[1] if link else body
    if not _OWNER.search(reading):
        return {}
    content = re.split(r"\b(?:означает|значит|символизирует|про)\b|[–—]", reading)[-1]
    content = re.split(r"[.!;]", content)[0].strip(" ,")
    if not content or len(content) > 180:
        return {}
    content = re.sub(r"^(?:только|лишь|прежде всего) ", "", content)
    result: Row = {"view": _VIEW + _key(scope, content)}
    if link:
        key = _signature(scope, link[0], event=False)
        if key:
            result["reason"] = key
    return result


def _eligible(entry: Row, observer: str) -> bool:
    source = entry["source"]
    required = {"episodic", "autobiographical", "associative"}
    last = {n["zone"]: n for n in entry["interpretations"]}
    return bool(
        source["author_id"] == source["observer_id"] == observer
        and source["channel"] == "reply" and source["kind"] == "statement" and source.get("delivery_id")
        and not source.get("work_revision") and required.issubset(active_zones(entry))
        and all(last[z].get("router_version") == 1 and last[z]["source_revision"] == source["revision"]
                for z in required)
    )


async def attach(
    store: StateStore, scope: str, source: Row, signals: Row, cues: list[str], notes: list[Row], now: datetime,
) -> None:
    """Called in the source CAS loop. Never displace an existing creative basis."""
    if signals.get("event"):
        cues.append(signals["event"])
        if not any(n["zone"] == "associative" for n in notes):
            notes.append(_reading(source, "associative", "linked-cues", len(notes) + 1, now))
        return
    roots = [c.removeprefix("@meaning.") for c in cues if c.startswith("@meaning.")]
    if not signals.get("view") or len(roots) != 1:
        return
    cues.append(signals["view"])
    reason = signals.get("reason")
    if not reason:
        return
    root = roots[0]
    observer = source["observer_id"]
    prior = await store.find_memory_entries(scope, ["@meaning." + root, "@suspended." + root], limit=1)
    if not prior or not _active(prior[0], observer, "rethink", root):
        return
    previous = prior[0]
    if not _values(previous, _VIEW) or signals["view"] in previous["cues"]:
        return
    rows = await store.find_memory_entries(scope, [reason], limit=9)
    if len(rows) > 8:
        return
    matches = [row for row in rows if _before(previous["source"], row["source"]) and _before(row["source"], source)]
    if len(matches) == 1 and _eligible(matches[0], observer):
        cues.append(_LINK + matches[0]["source"]["source_id"])


@dataclass(frozen=True, slots=True)
class ReadingChange(Meaning):
    """A reason the writer gave. This makes no claim about objective causation."""

    experience: MemorySource | None = None


def asks_why(question: str) -> bool:
    if len(question) > 512 or not question.rstrip().endswith("?"):
        return False
    body, _ = _split(question)
    return bool(_WHY.search(body) and _VIEW_WORD.search(body))


async def recall_reading_change(
    brain: BrainEngine, scope_id: str, *, observer_id: str, question: str,
) -> ReadingChange:
    """Return the opening, previous reading, reported experience and latest reading together or none."""
    from .provenance import MemorySource

    if not asks_why(question):
        return ReadingChange("pass", scope_id, 0)
    body, titles = _split(question)
    if (len(titles) != 1 or _IMAGINE.search(body) or _UNSAFE.search(body.rstrip("?")) or not re.search(r"\b(?:ты|тебя|тебе|тво\w+)\b", body)
            or re.search(r"\b(?:геро\w*|редактор\w*|читател\w*|подруг\w*|автор\w*|его|ее|их|я|меня|мой|сочини|напиши|придумай|переписала)\b", body)):
        return ReadingChange("pass", scope_id, 0)
    view = await recall_meaning(
        brain, scope_id, observer_id=observer_id, question=f"Что для тебя значит «{titles[0]}»?",
    )
    rev = view.revision
    if view.status != "candidate":
        return ReadingChange(view.status, scope_id, rev)
    missing = ReadingChange("unavailable", scope_id, rev)
    if not view.first or not view.previous or not view.latest:
        return missing
    rows = await brain.store.find_memory_entries(scope_id, (), source_ids=[view.latest.source_id], limit=1)
    latest = rows[0] if rows else None
    refs = _values(latest, _LINK) if latest else set()
    if len(refs) != 1:
        return missing
    episode = await brain.store.get_memory_entry(scope_id, refs.pop())
    previous = await brain.store.get_memory_entry(scope_id, view.previous.source_id)
    if (not previous or not episode or not latest or not _eligible(episode, observer_id)
            or not _before(previous["source"], episode["source"]) or not _before(episode["source"], latest["source"])):
        return missing
    event = MemorySource.model_validate({k: episode["source"][k] for k in MemorySource.model_fields})
    if not await view.is_current(brain, scope_id):
        return ReadingChange("stale", scope_id, rev)
    return ReadingChange(
        "candidate", scope_id, rev, view.first, view.latest, view.previous, view.via,
        view.latest_confidence, view.previous_confidence, event, turn=view.turn,
    )
