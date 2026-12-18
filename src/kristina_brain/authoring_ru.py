"""Narrow Russian language cues. Return discardable hypotheses, never a verified edit."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

Kind = Literal["create", "edit", "recall", "rethink", "imagine", "other"]

_TITLE = re.compile(r'«([^«»]{1,100})»|“([^“”]{1,100})”|"([^"]{1,100})"')
_WORK = re.compile(
    r"\b(?:роман|повест|рассказ|текст|сюжет|сцен|пьес|новелл|очерк|стих|поэм|сказк|сказоч|"
    r"заметк|глав|эпизод|пролог|сборник|миниатюр|сценари|комикс|зарисовк|песн|баллад|финал|"
    r"эссе|чернов|вариант|наброс|эскиз|действи|абзац|рукопис|главк|верси|редакци|макет|"
    r"радиопьес|постановк|завязк|повествовани|вступлени|детектив|комеди|драм|притч|мультфильм|"
    r"фильм|проект|спектакл|либретто|квест|раскадровк|диалог|книг|книжк|геро[йя]|"
    r"рисунк|рисунок|иллюстрац|картин|серии|сериал|открытк|обложк|плакат|монолог|афиш|портрет)\w*\b"
)
_EARLY = re.compile(
    r"\b(?:перв\w*|изначал\w*|вначале|сначала|сперва|поначалу|исходн\w*|первоначал\w*|"
    r"начальн\w*|начинал\w*|ранн\w*|впервые|в самом начале|до (?:того|прав\w*|передел\w*|"
    r"измен\w*|пересмотр\w*|переработ\w*|редакт\w*|перепис\w*)|с котор\w* (?:ты )?начал\w*|"
    r"когда (?:ты )?только (?:что )?(?:поделил\w*|написал\w*|начал\w*|придумал\w*|показал\w*|набросал\w*|сочинил\w*|рассказал\w*))\b"
)
_IMAGINE = re.compile(
    r"\b(?:снил\w*|снится|снятся|присни\w*|во сне|сон|сон про|сном|сна|сне|привидел\w*|"
    r"вообраз\w*|воображ\w*|вот бы|размечтал\w*|представляю|представила|представь(?:те)?|помечта\w*|фантазир\w*|"
    r"а что если|а если бы|если бы|будь у меня|допустим|я бы|могла бы|\w+ла бы)\b"
)
_RETHINK = re.compile(
    r"\b(?:переосмысл\w*|переоцени\w*|теперь (?:я )?(?:вижу|слышу|читаю|думаю|понимаю|мне кажется|для меня)|"
    r"иначе (?:смотрю|вижу|слышу|читаю|понимаю)|по[ -]другому|по[ -]новому|другой смысл|"
    r"до меня (?:только )?(?:сейчас |теперь )?дошло|мне теперь (?:кажется|видится|слышится)|раньше (?:я |мне )?(?:думал|казал|видел|считал)\w*|"
    r"(?:сейчас|теперь) (?:я )?(?:мне кажется|слышу|для меня|иначе|вижу в)|мне открыл\w*|поняла|вдруг (?:увидела|поняла|осознала)|оказалось,? что|"
    r"дело (?:было )?не в|не (?:про|о) .{1,80},? а (?:про|о))\b"
)
_RECALL = re.compile(
    r"\b(?:помню|помнишь|помнится|запомнил\w*|вспомни\w*|вспомина\w*|припомн\w*|по памяти|в памяти|воспоминани\w*|"
    r"не забыла|не перепутаю|рассказывала|говорила|тогда|когда-то|кажется|точно|уверена|ручаюсь|"
    r"могу поклясться|клянусь|была уверена|могу ошибаться|мерещится|память не изменяет)\b"
)
_EDIT = re.compile(
    r"\b(?:переписала|переработала|переделала|пересобрала|перерисовала|дорисовала|пересмотрела|"
    r"села править|переименовала|переставила|перемонтировала|передвинула|переиначила|отредактировала|поправила|подправила|исправила|вычеркнула|зачеркнула|"
    r"сократила|поменяла|заменила|изменила|правила|вырезала|добавила|убрала|расширила|"
    r"перенесла|выкинула|вернула|вставила|дополнила|обновила|срезала|"
    r"сделала правк\w*|внесла правк\w*|заново (?:написала|нарисовала|сочинила|записала|создала|набросала)|после прав\w*|(?:поздн\w*|нов\w*|втор\w*) "
    r"(?:редакци\w*|верс\w*|вариант\w*|финал\w*))\b"
)
_CREATE = re.compile(
    r"\b(?:написала|сочинила|набросала|придумала|наметила|начала|закончила|сделала|дописала|"
    r"нарисовала|накидала|записала|набрала|создала|задумала|села писать|пишу|рисую|работаю над|"
    r"делаю|взялась за|затеяла|села за|сочиняю|появилась идея|родил\w*|готов\w*|завела)\b"
)
_REJECT = re.compile(
    r"\b(?:хочу|планирую|собираюсь|буду|собиралась|попросил\w*|предложил\w*|сказал\w*|"
    r"посоветовал\w*|по словам|чуж\w*|не (?:стала|успела|решилась|трогала|меняла|правила|писала|"
    r"написала|переписала|придумала|поменяла|исправила|закончила|переделала|добавила|убрала)|"
    r"(?:она|сестра|подруга|редактор) \w*ла)\b"
)
_EDIT_ACTION = re.compile(
    r"\b(?:вычеркнула|переписала|отредактировала|переименовала|зачеркнула|подправила|"
    r"перерисовала|переработала|(?:поменяла|заменила) (?:имя|фамилию|язык|название))\b"
)
_RECOLLECTION = re.compile(r"\b(?:помню|помнится|припомн\w*|вспомни\w*|вспомина\w*|запомнила|по памяти)\b")
# Ignore common stems and digits when looking for subjects shared across messages.
_COMMON = re.compile(
    r"^(?:перв|изна|снач|нача|рань|впер|исхо|реда|тогд|позд|пото|нако|кото|сего|толь|"
    r"како|кака|каки|скол|вспо|помн|сейчас|тепе|очен|само|самы|был|мне|свои|этом|этой|этот|"
    r"меня|тебя|тебе|мое|тво|сво|писа|напи|сказ|гово|начи|пере|пока|когда|стоя|оста|ново|"
    r"колич|числ|вмес|прид|страниц|запи|назв|преж|друг|дела|стал|тако|сдел|спер|один|одна|"
    r"две|три|четы|пять|шест|семь|восе|девя|деся|двад|боль|мень|снов|вече|почт|знак|очен)"
)


def _split(text: str) -> tuple[str, list[str]]:
    clean = " ".join(text.casefold().replace("ё", "е").split())
    clean = re.sub(r"„([^„“]{1,100})“", r"«\1»", clean)
    titles = [m[1] or m[2] or m[3] for m in _TITLE.finditer(clean)]
    return _TITLE.sub(" ", clean), titles


# A title may change case in natural Russian prose. Only try a second, whole-title
# key when exact matching failed. Preserve order, short words and punctuation.
_ENDING = re.compile(
    r"(?<=[а-я]{3})(?:ого|его|ому|ему|ыми|ими|ая|яя|ий|ый|ой|ей|ое|ее|ые|ие|ую|юю|ом|ем|"
    r"ым|им|ых|их|ам|ям|ах|ях|ов|ев|а|я|о|е|у|ю|ы|и|ь)\b"
)


def _keys(scope: str, body: str, titles: list[str]) -> dict[str, Any]:
    def key(word: str) -> str:
        return hashlib.sha256((scope + "\0" + word).encode()).hexdigest()[:32]

    words = [
        re.sub(r"(?<=[бвгджзклмнпрстфхцчшщ])[ео]к$", "к", w)[:4]
        for w in re.findall(r"[а-яa-z]{4,}", body)
        if not any(p.match(w) for p in (_COMMON, _WORK, _CREATE, _EDIT))
    ]
    # An explicit subject is stronger than shared incidental words like "pages".
    about = re.search(r"\b(?:про|о|об) ([а-яa-z]{4,})\b", body)
    return {
        "about": key(about[1][:4]) if about and not _COMMON.match(about[1]) else None,
        "titles": sorted({key(x) for x in titles})[:2],
        "form": key(_ENDING.sub("", titles[0])) if titles else None,
        "subjects": [key(x) for x in dict.fromkeys(words)][:16],
    }


def _classify(body: str, titled: bool) -> Kind:
    if re.search(r"\b(?:по памяти|насколько (?:я )?помню)\b", body) and not re.search(r"\b(?:сон|сне|снил\w*)\b", body):
        return "recall"
    if _IMAGINE.search(body):
        return "imagine"
    creative = titled or bool(_WORK.search(body))
    negated = any(
        re.search(r"\bне (?:\w+ ){0,2}$", body[:m.start()]) for rule in (_CREATE, _EDIT) for m in rule.finditer(body)
    )
    # Rereading is evidence of a new interpretation only when there is a change of view.
    if creative and not _EDIT.search(body) and re.search(
        r"\b(?:перечитала|перечла|прочла|прочитала|перечитыва\w*)\b", body,
    ):
        if _RETHINK.search(body) or re.search(r"\b(?:подумала|увидела|осознала|показалось|заметила)\b", body):
            return "rethink"
        if not _RECALL.search(body):
            return "other"
    if _RETHINK.search(body) and (negated or _REJECT.search(body) or not _EDIT.search(body)):
        return "rethink"
    if _RECOLLECTION.search(body) or (_RECALL.search(body) and (creative or _EARLY.search(body))):
        return "recall"
    if negated or _REJECT.search(body) or "?" in body:
        return "other"
    if re.search(r"\b(?:заменила|перенесла|сдвинула) .{1,50} (?:на|в|за|из|под) ", body):
        # With no writing vocabulary, require subject overlap before linking it.
        return "edit"
    if _EDIT.search(body) and (
        creative or _EDIT_ACTION.search(body) or re.search(r"\b(?:теперь|вместо|заново|стало|остал\w*)\b", body)
    ):
        return "edit"
    if creative and (_CREATE.search(body) or _EARLY.search(body) or re.search(r"\bу меня нов\w* ", body)):
        return "create"
    if creative and re.search(r"\b(?:теперь|после изменений)\b", body):
        return "edit"
    return "other"


def infer(scope: str, text: str) -> dict[str, Any] | None:
    """Only hashes and closed-vocabulary tags survive the dialogue turn."""
    if not text.strip() or len(text) > 4096:
        return None
    body, titles = _split(text)
    kind = _classify(body, bool(titles))
    if kind == "other" or len(set(titles)) > 1:
        return None
    return {
        "needs_topic": kind == "edit" and not (titles or _WORK.search(body) or _EDIT_ACTION.search(body)),
        "kind": kind, "retrospective": bool(_EARLY.search(body)),
        "implicit_edit": kind == "edit" and bool(_EDIT_ACTION.search(body)) and not _WORK.search(body),
        **_keys(scope, body, titles),
    }


def opening_query(scope: str, question: str) -> dict[str, Any] | None:
    """Stay out of questions about the reader, recent versions, invented details and dreams."""
    if len(question) > 512 or "?" not in question:
        return None
    body, titles = _split(question)
    if (
        not _EARLY.search(body) or _IMAGINE.search(body)
        or re.search(r"\b(?:мой|моей|моего|моем|мои|моим|моих|мое|моя|мою|я (?:\w+ ){0,2}(?:написал|придумал|начал|сочинил)\w*|придумай|сочини|поздн\w*|текущ\w*|"
                     r"последн\w* (?:вариант|верси|редакци|черновик|текст|правк)\w*|в итоге|после прав\w*|перв\w* (?:слов|сообщени|встреч)\w*)\b", body)
    ):
        return None
    return _keys(scope, body, titles)
