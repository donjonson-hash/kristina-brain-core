"""Offline host example for a narrowly scoped Russian question about an earlier draft.

The host resolves exact text from its own journal. No prose crosses the core
interface. Nothing here changes a reply, appends a fact or sends a message.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from kristina_brain import BrainEngine, MemorySource
from kristina_brain.source_monitor import monitor_sources

_DETAIL = re.compile(r"\b(?:скольк\w*|числ\w*|количеств\w*|цифр\w*|како(?:й|е|го|му|м|ю)|какая|какую|какие|каких)\b")
_EARLY = re.compile(
    r"\b(?:перв\w*|впервые|изначаль\w*|сначала|поначалу|сперва|начальн\w*|начинал\w*|начале|"
    r"ранн\w*|раньше|исходн\w*|тогда\w*|до (?:того|прав\w*|передел\w*|измен\w*)|"
    r"с котор\w* (?:ты )?начал\w*|когда ты только (?:что )?(?:написала|начала|придумала|показала|закончила|набросала))\b"
)
_INITIAL = re.compile(
    r"\b(?:перв\w*|впервые|изначаль\w*|вначале|сначала|поначалу|исходн\w*|сперва|начальн\w*|ранн\w*|"
    r"начинал\w*|задумала|я начала|только (?:что )?(?:написала|набросала|закончила|придумала))\b"
)
# An author introducing a sketch can establish the earlier side of a change
# even when the first version was not called "the first version" at the time.
_COMPOSITION = re.compile(
    r"\b(?:я (?:набросала|записала|придумала|написала|закончила|дописала|сочинила)|"
    r"черновик\w*|набросок|наброске|замысел)\b"
)
_EDIT = re.compile(
    r"\b(?:поздн\w*|теперь|правк\w*|переписа\w*|исправ\w*|поменял\w*|передела\w*|вместо|"
    r"дорисова\w*|дополни\w*|перерисова\w*|редактир\w*|обновил\w*|сократи\w*|заменил\w*|измени\w*|добавил\w*|убрал\w*|уменьшил\w*|"
    r"заново|вычитал\w*|переработа\w*|отредактир\w*|в этой (?:версии|редакции)|"
    r"(?:по)?(?:меньше|больше|короче|длиннее)|увеличил\w*|(?:нов\w*|втор\w*) (?:редакци\w*|верс\w*|вариант\w*|текст\w*|финал\w*))\b"
)
_DREAM = re.compile(r"\b(?:присни\w*|сни(?:л|т)\w*|сон|сне|сна)\b")
# Possessives in the question identify the reader. In a registered reply
# they identify the writer. Do not run this rule against the writer's text.
_READER_OR_CREATIVE = re.compile(
    r"\b(?:моего|моей|моем|моих|моя|мою|моим|мо[её]|мои|"
    r"придумай|сочини\w*|представь|пофантазируй)\b"
)
_WEAK = re.compile(
    r"\b(?:кажется|наверное|если|возможно|предположим|будто|наверняка|"
    r"в пересказе|по словам|помню|вспомнил\w*|уверен\w*|говорил\w*|пересказ\w*|по памяти|не было|не писала)\b"
)
_GENERIC = re.compile(
    r"^(?:перв|позд|пото|изна|само|скол|было|были|была|меня|тебя|тебе|толь|помн|реда|писа|напи|"
    r"тогд|сказ|гово|нача|вари|расс|черн|коли|сцен|числ|верс|кото|пере|тепе|когд|упом|текс|посл|"
    r"снач|твой|тво|сво|исхо|прав|исто|заду|глав|набр|эпиз|изме|ранн|сооб|бесе|прои|опи[сш]|"
    r"впер|того|стоя|счет|назв|запи|друг|тако|пора|пред|буде|очен|равн|обра|точн|стар|теми|наше|рань|разг|пока|этот|этом)"
)
_NO_SOURCE = (
    "В проверенных сообщениях нет однозначной цитаты до правки. "
    "Искомая деталь не установлена. Пересказ, новая редакция и сон её не подтверждают. "
    "Рукопись недоступна."
)


@dataclass(frozen=True)
class DraftResult:
    status: Literal["pass", "stale", "ambiguous", "unavailable", "visible", "quote"]
    excerpt: str | None = None

    def context(self) -> dict[str, str]:
        if self.status == "quote" and self.excerpt:
            return {"Мои слова до правки. Цитата из переписки без сверки с рукописью": self.excerpt}
        if self.status in {"ambiguous", "unavailable"}:
            return {"Что известно о первой версии": _NO_SOURCE}
        return {}


def _clean(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def _topics(text: str) -> set[str]:
    # Account for the fleeting vowel before the suffix in forms such as ложек / ложки.
    return {
        re.sub(r"(?<=[бвгджзклмнпрстфхцчшщ])[ео]к$", "к", word)[:4]
        for word in re.findall("[а-яa-z]{4,}", text) if not _GENERIC.match(word)
    }


def lookup_text(question: str) -> str:
    """Supply candidate word forms to the host cue encoder, within its existing limit."""
    # Only the query expands. Never rewrite the original or derive its quantity.
    words = [w for w in re.findall("[а-я]{4,}", _clean(question)) if not _GENERIC.match(w)]
    variants = []
    for word in words:
        if word.endswith(("ых", "их")):
            variants.append(word[:-1] + "е")
        elif word.endswith(("ов", "ев")) and len(word) > 4:
            variants.extend([word[:-2], word[:-2] + "ы"])
        elif word.endswith(("ц", "т", "н", "р", "л")):
            variants.append(word + "ы")
    return " ".join([*words, *variants, question])


def early_question(question: str) -> bool:
    q = _clean(question)
    return bool(
        len(q) <= 512 and "?" in q and _EARLY.search(q) and _DETAIL.search(q)
        and not _DREAM.search(q) and not _READER_OR_CREATIVE.search(q)
        and not re.search(
            r"\b(?:перв\w* слов\w*|перв\w* раз (?:мы|ты) (?:увидел|встретил)\w*|"
            r"поздн\w*|исправленн\w*|в итоге|после прав\w*)\b", q,
        )
    )


async def inspect_draft(
    brain: BrainEngine, scope: str, *, observer_id: str, question: str, cues: list[str],
    resolve: Callable[[MemorySource], tuple[str, bool] | None],
) -> DraftResult:
    """Resolve each own statement to (exact host text, present in recent window)."""
    if not early_question(question):
        return DraftResult("pass")
    snapshot = await monitor_sources(brain, scope, observer_id=observer_id, cues=cues)
    if snapshot.status != "ok":
        return DraftResult(snapshot.status)
    question_words = _topics(_clean(question))
    texts: dict[str, tuple[str, bool]] = {}
    edits: set[str] = set()
    statements: set[str] = set()
    titles = set(re.findall("«([^»]+)»", _clean(question)))
    for ref in snapshot.sources:
        source = ref.source
        if source.kind != "statement":
            continue
        row = resolve(source)
        if not row or not row[0].strip():
            return DraftResult("stale")
        text = _clean(row[0])
        if not question_words.intersection(_topics(text)):
            continue
        if _DREAM.search(text) or _WEAK.search(text):
            continue
        # Keep an author's introduction only when a separate assertion follows.
        # The subject must occur in the assertion, not just in the question.
        intro, mark, assertion = text.partition("?")
        if mark and (
            not re.match(r"^(?:знаешь|хочешь узнать|рассказать тебе)\b", intro)
            or "?" in assertion or not assertion.endswith((".", "!"))
            or not _COMPOSITION.search(intro)
            or not question_words.intersection(_topics(assertion))
        ):
            continue
        changed = bool(_EDIT.search(text))
        initial = bool(_INITIAL.search(text) or (not changed and _COMPOSITION.search(text)))
        if initial and changed:
            return DraftResult("ambiguous")
        if initial or changed:
            titles.update(re.findall("«([^»]+)»", text))
            texts[source.source_id] = row
            (statements if initial else edits).add(source.source_id)
    if not await snapshot.is_current(brain, scope):
        return DraftResult("stale")
    if len(titles) > 1 or any(f"«{name}»" not in _clean(t) for name in titles for t, _ in texts.values()):
        return DraftResult("ambiguous")
    decision = snapshot.before_edit(statements=statements, edits=edits)
    if decision.status != "quote":
        return DraftResult(decision.status)
    if decision.source_id is None:
        return DraftResult("unavailable")
    original, visible = texts[decision.source_id]
    edit = texts[next(iter(edits))][0]
    if not question_words.intersection(_topics(_clean(original)), _topics(_clean(edit))):
        return DraftResult("ambiguous")
    if visible:
        return DraftResult("visible")
    if len(original) > 240:
        return DraftResult("unavailable")
    return DraftResult("quote", original)
