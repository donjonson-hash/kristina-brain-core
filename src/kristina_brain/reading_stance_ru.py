"""Evidence about how a writer qualifies a reading, never a probability of truth."""
from __future__ import annotations

import re
from typing import Literal

Stance = Literal["tentative", "unresolved", "factual"]

_HEDGE = re.compile(
    r"\b(?:кажется|казалось бы|возможно|вероятно|наверное|наверно|может быть|может(?=,)|пожалуй|по-моему|"
    r"предполагаю|думаю, может|не уверена|не до конца уверена|не совсем уверена|не знаю|"
    r"сомневаюсь|не могу (?:понять|решить|сказать)|склоняюсь|допускаю|могу ошибаться|"
    r"похоже|не берусь|не исключаю|не понимаю|отказываюсь|пока не|отзываю|отрекаюсь|отменяю|беру (?:свои )?слова обратно|беру назад)\b"
)
_OTHER_VOICE = re.compile(
    r"\b(?:по (?:ее|его|их) мнению|по словам|со слов|сказал\w*|говори\w*|прошепта\w*|"
    r"шепч\w*|утвержда\w*|считает|спросил\w*|предложил\w*|написал мне|"
    r"(?:редактор\w*|сестр\w*|подруг\w*|критик\w*|читател\w*|персонаж\w*|геро\w*|мама|она|он)"
    r" (?:теперь |тоже |мне )?(?:полага\w*|дума\w*|пишет|прочита\w*|решил\w*|уверен\w*|"
    r"сомнева\w*|не уверен\w*|ответил\w*|сказал\w*|сочл\w*|предположил\w*)|"
    r"(?:ей|ему|им|редактору|сестре|героине) кажется)\b|[:«»]|(?:^|[.!?] )[—–-] "
)
_FACT = re.compile(
    r"\b(?:помню|памят\w*|вспомни\w*|припомни\w*|перепутала|сколько|"
    r"(?:в|из) (?:сам\w* )?(?:перв\w*|исходн\w*|ранн\w*|первоначальн\w*) (?:текст\w*|вариант\w*|"
    r"редакци\w*|верс\w*|черновик\w*)|был[аио]? ли|кто именно|на какой странице|"
    r"изначально|в оригинале|я (?:тогда )?(?:написала|назвала|поменяла|переписала|заменила))\b|\d"
)
_DOUBT = re.compile(
    r"\b(?:не (?:совсем |до конца |так )?уверена|сомневаюсь|не знаю|"
    r"больше не (?:вижу|читаю|считаю|думаю|согласна|верю|принимаю|разделяю|понимаю)|"
    r"не понимаю|не могу (?:решить|понять|сказать)|отказываюсь|отзываю|отрекаюсь|отменяю|беру (?:свои )?слова обратно|беру назад|"
    r"уже не (?:считаю|понимаю|вижу)|не берусь|пока не (?:знаю|понимаю|решила))\b"
)
_MEANING = re.compile(
    r"\b(?:смысл\w*|значит|означа\w*|толкован\w*|трактовк\w*|прочтени\w*|"
    r"понимани\w*|интерпретаци\w*|оценк\w*|вывод\w*|объяснени\w*|взгляд\w*|"
    r"поняла|понимала|понимаю|переосмыслила|вижу|увидела|слышу|"
    r"о чем|про что|для меня|как (?:понимать|читать|воспринимать))\b"
)
_READING = re.compile(
    r"\b(?:для меня|лично мне|я (?:теперь |скорее |сейчас |иначе )?(?:вижу|понимаю|слышу|читаю|"
    r"считаю|разглядела|увидела|воспринимаю)|(?:это|там) (?:скорее |все же )?(?:про|о|об)|"
    r"смысл\w*|означа\w*|символ\w*|воплоща\w*|склоняюсь|не исключаю|"
    r"в этом (?:жесте|поступке|отказе)|кажется мне|скорее (?:про|о|об)|все-таки (?:про|о|об))\b|[—–-] (?:скорее |все же )?(?:про|о|об)\b"
)


def reading_stance(body: str, *, work: bool) -> Stance | None:
    """Separate tentative readings, explicit loss of a reading and doubts about events."""
    # A negative construction such as "I no longer get angry" is not
    # a hedge. Only an actual retraction can open a gap between readings.
    body = re.sub(r"\bне сомневаюсь\b", "", body)
    hedge = _HEDGE.search(body) or _DOUBT.search(body)
    if not hedge or _OTHER_VOICE.search(body) or re.search(r"\b(?:если бы|будь я|если я|если вдруг)\b", body):
        return None
    if "?" in body:
        # A rhetorical question following an independent reading is not its source.
        body = body.rsplit(".", 1)[0] if body.endswith("?") and "." in body else body
        if "?" in body or not _HEDGE.search(body):
            return None
    if _FACT.search(body):
        return "factual"
    doubt = _DOUBT.search(body)
    if hedge.start() > 0 and re.search(r"[.!] ", body[:hedge.start()]) and not doubt:
        before, _, clause = body[:hedge.start()].rpartition(". ")
        if _READING.search(before) and not re.search(r"\b(?:мне|пожалуй|я|теперь)\b", clause):
            return None
    if doubt:
        rest = body[doubt.end():]
        # "I am not sure, but I now see ..." still expresses a view.
        alternative = re.search(r"(?:,\s*(?:но|однако|зато)|[.!] (?:но|теперь))\s+", rest)
        if re.search(r"[.!] (?:для меня|я (?:теперь|сейчас)|теперь я)\b", rest) and not _HEDGE.search(rest):
            return None
        if alternative and _READING.search(rest[alternative.end():]):
            return "tentative"
        if _MEANING.search(body) or (work and re.search(r"\b(?:больше не|прежн\w*|раньше|верно ли)\b", body)):
            return "unresolved"
        return None
    if _READING.search(body):
        return "tentative"
    # Distinguish "the story is about ..." from "in the story about
    # ... the letter lay on the bench". A location alone is not a view.
    claim = body[hedge.end():].lstrip(" ,")
    if work and re.match(
        r"(?:что )?(?:этот |эта |это |весь |вся |мой |моя )?(?:рассказ|повесть|сказка|пьеса|"
        r"новелла|миниатюра|роман|история|стихотворение|текст|он|она|оно)? *(?:про|об|о) ", claim,
    ):
        return "tentative"
    return None
