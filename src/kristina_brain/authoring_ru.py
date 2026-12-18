"""Narrow Russian language cues. Return discardable hypotheses, never a verified edit."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

from .event_roles_ru import deed_keys, event_roles, own_meaning, seeks_meaning
from .reading_stance_ru import reading_stance

Kind = Literal["create", "edit", "recall", "rethink", "imagine", "other"]

_TITLE = re.compile(r'«([^«»]{1,100})»|“([^“”]{1,100})”|"([^"]{1,100})"')
_WORK = re.compile(
    r"\b(?:роман|повест|рассказ|истори(?:я|и|ю|ей|й)\b|скетч|юмореск|считалк|басн|легенд|текст|сюжет|сцен|пьес|новелл|очерк|стих|поэм|сказк|сказоч|"
    r"заметк|глав|эпизод|пролог|сборник|миниатюр|сценари|комикс|зарисовк|песн|баллад|финал|"
    r"эссе|чернов|вариант|наброс|эскиз|действи|абзац|рукопис|главк|верси|редакци|макет|"
    r"радиопьес|постановк|завязк|повествовани|вступлени|детектив|комеди|драм|притч|мультфильм|"
    r"фильм|проект|спектакл|либретто|квест|раскадровк|диалог|книг|книжк|геро[йя]|"
    r"рисунк|рисунок|иллюстрац|картин|серии|сериал|открытк|обложк|плакат|монолог|афиш|портрет)\w*\b"
)
# Only use the reporting clause. A genre mentioned in the plot can
# describe something a character reads.
_GENRE = re.compile(
    r"\b(рассказ|очерк|роман|басн|сказк|легенд|стих|притч|пьес|новелл|поэм|повест|миниатюр|баллад)\w*\b"
)
_UNNAMED = re.compile(r", (?:(?:пока|еще) )?не (?:придумала|выбрала|подобрала) (?:названи[ея]|заголовок)(?=[.!?]|$)")


_EARLY = re.compile(
    r"\b(?:перв\w*|изначал\w*|вначале|сначала|сперва|поначалу|исходн\w*|первоначал\w*|"
    r"начальн\w*|начинал\w*|ранн\w*|впервые|в самом начале|до (?:того|прав\w*|передел\w*|"
    r"измен\w*|пересмотр\w*|переработ\w*|редакт\w*|перепис\w*)|с котор\w* (?:ты )?начал\w*|"
    r"когда (?:ты )?только (?:что )?(?:поделил\w*|написал\w*|начал\w*|придумал\w*|показал\w*|набросал\w*|сочинил\w*|рассказал\w*))\b"
)
_IMAGINE = re.compile(
    r"\b(?:снил\w*|снится|снятся|присни\w*|во сне|сон|сон про|(?<!перед )сном|сна|сне|привидел\w*|"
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
    r"(?:закончила|завершила) (?:править|переписывать|редактировать)|села править|переименовала|переставила|перемонтировала|передвинула|переиначила|сменила|отредактировала|поправила|подправила|исправила|вычеркнула|зачеркнула|"
    r"сократила|поменяла|заменила|изменила|правила|вырезала|добавила|убрала|расширила|"
    r"перенесла|выкинула|вернула|вставила|дополнила|обновила|срезала|"
    r"сделала правк\w*|внесла правк\w*|заново (?:написала|нарисовала|сочинила|записала|создала|набросала)|после прав\w*|(?:поздн\w*|нов\w*|втор\w*) "
    r"(?:редакци\w*|верс\w*|вариант\w*|финал\w*))\b"
)
_CREATE = re.compile(
    r"\b(?:(?:до|на)печатала (?:еще од(?:ин|н[оу])|нов\w*|друг\w*)|написала|сочинила|набросала|придумала|наметила|начала|закончила|сделала|дописала|"
    r"нарисовала|накидала|записала|набрала|создала|задумала|завершила|успела (?:написать|сочинить|закончить)|сложила (?:еще одну |новую )?(?:стихи|басню|песню|балладу)|села писать|пишу|рисую|работаю над|"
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
    r"меня|тебя|тебе|мое|тво|сво|писа|напи|сказ|гово|начи|пере(?!прав\w*|ул\w*|езд\w*)|пока|когда|стоя|оста|ново|"
    r"колич|числ|вмес|прид|страниц|запи|назв|преж|друг|дела|стал|тако|сдел|спер|один|одна|"
    r"две|три|четы|пять|шест|семь|восе|девя|деся|двад|боль|мень|снов|вече|почти|знак|очен)"
)


def _clean(text: str) -> str:
    clean = " ".join(text.casefold().replace("ё", "е").split())
    return re.sub(r"„([^„“]{1,100})“", r"«\1»", clean)


def _split(text: str) -> tuple[str, list[str]]:
    clean = _clean(text)
    titles = [m[1] or m[2] or m[3] for m in _TITLE.finditer(clean)]
    return _TITLE.sub(" ", clean), titles


# A title may change case in natural Russian prose. Only try a second, whole-title
# key when exact matching failed. Preserve order, short words and punctuation.
_ENDING = re.compile(
    r"(?<=[а-я]{3})(?:ого|его|ому|ему|ыми|ими|ая|яя|ий|ый|ой|ей|ое|ее|ые|ие|ую|юю|ом|ем|"
    r"ым|им|ых|их|ам|ям|ах|ях|ов|ев|а|я|о|е|у|ю|ы|и|ь)\b"
)


# These families expand lookup only. Keep the existing stored form, including
# older aliases and conflict markers. Never apply this to a character or a prop.
_TITLE_FAMILIES = (
    "один одна одно одни одного одной одному одну одним одних одними одном",
    "два две двух двум двумя",
    "три трех трем тремя",
    "четыре четырех четырем четырьмя",
    "пять пяти пятью",
    "шесть шести шестью",
    "семь семи",  # семью may also refer to a family
    "восемь восьми восемью восьмью",
    "девять девяти девятью",
    "десять десяти десятью",
    "алый алая алое алые алого алому алым алом алой алую алых алыми",
    "злой злая злое злые злого злому злым злом злую злых злыми",
    "лед льда льду льдом льде",
    "сон сна сну сном сне сны снов снам снами снах",
    "день дня дню днем дне дни дней дням днями днях",
    "огонь огня огню огнем огне огни огней огням огнями огнях",
    "ветер ветра ветру ветром ветре ветры ветров ветрам ветрами ветрах",
    "камень камня камню камнем камне камни камней камням камнями камнях",
    "орел орла орлу орлом орле орлы орлов орлам орлами орлах",
    "окно окна окну окном окне окон окнам окнами окнах",
    "письмо письма письму письмом письме писем письмам письмами письмах",
    "сердце сердца сердцу сердцем сердец сердцам сердцами сердцах",
    # Only attested alternations. In e.g. поток the vowel is stable.
    *(
        f"{noun} " + " ".join(noun[:-2] + ending for ending in ("ка", "ку", "ком", "ке", "ки", "ков", "кам", "ками", "ках"))
        for noun in (
            "переулок", "замок", "островок", "лепесток", "песок", "листок", "горшок", "платок", "узелок",
            "цветок", "замочек", "листочек", "цветочек", "платочек",
        )
    ),
)
_MAX_TITLE_FORMS = 64
_TITLE_VARIANTS = {
    word: tuple(dict.fromkeys(_ENDING.sub("", variant) for variant in family.split()))
    for family in _TITLE_FAMILIES for word in family.split()
}


def _title_forms(title: str) -> list[str]:
    """Enumerate whole legacy keys, keeping punctuation, order and other words intact."""
    forms = [""]
    for token in re.split(r"(\b[а-я]+\b)", title):
        variants = _TITLE_VARIANTS.get(token)
        if not variants:
            stem = _ENDING.sub("", token)
            variants = (stem, token[:-3]) if re.fullmatch(r"[а-я]{3,}[ая]ми", token) else (stem,)
        if len(forms) * len(variants) > _MAX_TITLE_FORMS:
            # Don't select from a truncated shortlist.
            return []
        forms = [prefix + part for prefix in forms for part in variants]
    return forms


# A second, stricter channel than four-letter subject prefixes. Drop common
# connective words and verb forms. Repeated variants of one detail count once.
_LIGHT = re.compile(
    r"^(?:(?:после|вместо|почти|пока|потом|если|чтобы|всего|года|году|годы|куда|даже|котор\w*|"
    r"сво\w*|наш\w*|больше|всегда|опять|назад|снова|уже|сразу|только|наконец|там|еще|"
    r"сдела\w*|теперь|тоже|тогда|вчера|немного|сегодня|сейчас|младш\w*|старш\w*|нов\w*|"
    r"сам\w*|одн(?:ой|ою|у|ом|им|ого)|весь|кажд\w*|так\w*|двух|трех|четыр\w*|несколько|правк\w*|конец|конц(?:а|у|е|ом|ы|ов|ах)?|последн\w*|"
    r"строк\w*|строч\w*|назв\w*|загол\w*|поряд\w*|назвал\w*)|\w+(?:ется|ются|лась|лись|ает|ают|ит|ят|ить|ать))$"
)


_SHORT_STOP = frozenset((
    "она они это его ему нее ней нем эту вам нам вот мой моя мое сам раз еще что где тут как был над под "
    "две два три кто тот тем тех так для про все чем без при лет или уже нет оно нас вас там эти "
    "даю дам той том обе них изо вне обо ими всю наш ваш"
).split())
_PLURAL = re.compile(r"(?<=[а-я]{3})(?:ами|ями)$")
_MODIFIER = re.compile(r"(?:ой|ый|ий|ая|ое|ую|юю|ом|ем|ей|ых|их|ого|его|ые|ие)$")


def _detail(word: str) -> str:
    # Preserve a longer stem so near-identical prefixes need not denote one detail.
    stem = _PLURAL.sub("", word) if _PLURAL.search(word) else _ENDING.sub("", word)
    return re.sub(r"(?<=[бвгджзклмнпрстфхцчшщ])[ео]к$", "к", stem)[:7]


def _keys(scope: str, body: str, titles: list[str]) -> dict[str, Any]:
    def key(word: str) -> str:
        return hashlib.sha256((scope + "\0" + word).encode()).hexdigest()[:32]

    def ignore(word: str) -> bool:
        return any(p.match(word) for p in (_COMMON, _WORK, _CREATE, _EDIT))

    tokens = [
        w
        for w in re.findall(r"[а-яa-z]{4,}", body)
        if not ignore(w)
    ]
    words = [re.sub(r"(?<=[бвгджзклмнпрстфхцчшщ])[ео]к$", "к", w)[:4] for w in tokens]
    # Index a short noun only as a detail. Pronouns and conjunctions
    # must not create subject votes, especially when two works overlap.
    details = dict.fromkeys(
        _detail(w) for w in re.findall(r"[а-яa-z]{3,}", body)
        if not ignore(w) and not _LIGHT.match(w)
        and (len(w) >= 4 or w not in _SHORT_STOP)
    )
    # An explicit subject is stronger than shared incidental words like "pages".
    about = re.search(r"\b(?:про|о|об) ([а-яa-z]{4,})\b", body)
    part = bool(about and re.search(r"\b(?:ремарк|строк|строф|абзац|фрагмент|сцен)\w* $", body[:about.start()]))
    if not about:
        about = re.search(r"\b(?:сцену|эпизод|главу) (?:в|на) ([а-яa-z]{4,})\b", body)
    # A modifier can precede the distinguishing noun. Keep both as
    # alternatives for the same subject, never as two votes for it.
    focus: list[str] = []
    if about and (_WORK.fullmatch(about[1]) or about[1] in {"него", "ней", "них", "нем"}):
        about = None
    # "I reconsidered the driver's act. For me it is about freedom."
    # The named doer precedes the appraisal. Keep both sentences for
    # corroboration, but do not seek a story about "freedom".
    act = re.search(r"\bпоступ(?:ок|ке|к[ау]) ([а-я]{4,})\b", body)
    if not act and re.search(r"\b(?:понимаю|вижу|читаю|воспринимаю)\b", body):
        act = re.search(r"\bистори(?:ю|и) ([а-я]{4,})\b", body)
    if act and (not about or (act.end() < about.start() and re.search(r"[.!]", body[act.end():about.start()]))):
        about = act
    if about and not ignore(about[1]):
        focus.append(key(_detail(about[1])))
        if _MODIFIER.search(about[1]) or about[1].endswith(("ние", "нии", "ке")):
            following = re.match(r" ([а-я]{3,})\b", body[about.end():])
            if following and following[1] not in _SHORT_STOP and not ignore(following[1]):
                focus.append(key(_detail(following[1])))
    genres = set(_GENRE.findall(re.split(r"[.!?]", body, maxsplit=1)[0]))
    return {
        "genre": key(next(iter(genres))) if len(genres) == 1 else None,
        "focus": focus,
        "about_detail": key(_detail(about[1])) if about and not ignore(about[1]) else None,
        "deed": deed_keys(body, lambda w: _ENDING.sub("", w), key) if not titles else {},
        "roles": event_roles(body, stem=lambda w: _ENDING.sub("", w), ignore=ignore, key=key),
        "part": part,
        "details": [key(x) for x in details][:16],
        "about": key(about[1][:4]) if about and not _COMMON.match(about[1]) else None,
        "titles": sorted({key(x) for x in titles})[:2],
        "form": key(_ENDING.sub("", titles[0])) if titles else None,
        "forms": [key(x) for x in _title_forms(titles[0])] if titles else [],
        "subjects": [key(x) for x in dict.fromkeys(words)][:16],
    }


# Restrict evidence for authorship to the reporting clause. The plot may
# contain dreams, recollections, dialogue or a character editing something.
_STORY_START = re.compile(
    r"[.!]|\b(?:про|о том|об этом)\b|,\s*(?:как|где|в котор\w*|котор\w*|что)\b"
)
_FINISHED = re.compile(
    r"\b(?:написала|сочинила|набросала|закончила|создала|записала|завершила|сложила|придумала|успела (?:написать|сочинить|закончить))\b"
)
_ELLIPSIS = re.compile(r"^(?:а )?(?:еще я|я еще) (?:написала|сочинила), как\b")


def _author_clause(body: str, titled: bool) -> str:
    boundary = _STORY_START.search(body)
    if not boundary:
        return body
    lead = body[:boundary.start()].strip()
    plot = body[boundary.end():]
    if not (_FINISHED.search(lead) and (titled or _WORK.search(lead))):
        return body
    # A past reaction after an explicit first draft is commentary on it.
    # It does not make the entire delivery a recollection.
    if not _IMAGINE.search(plot):
        plot = re.sub(r"(?:^|[.!] )я тогда (?:думала|считала|завидовала|восхищалась|верила)\b[^.!?]*[.!]?$", "", plot)
    # A later first-person qualification, or a question about a hypothetical
    # work, cannot be discarded just to obtain a clean opening.
    if "?" in body or re.search(
        r"\b(?:я|мне|мы|мной|наш|наша|на самом деле|оказалось|только во сне|лишь во сне)\b", plot,
    ):
        return body
    return lead


def _classify(body: str, titled: bool) -> Kind:
    if re.search(r"\b(?:по памяти|насколько (?:я )?помню)\b", body) and not re.search(r"\b(?:сон|сне|снил\w*)\b", body):
        return "recall"
    if _IMAGINE.search(body):
        return "imagine"
    creative = titled or bool(_WORK.search(body))
    negated = any(
        re.search(r"\bне (?:\w+ ){0,2}$", body[:m.start()]) for rule in (_CREATE, _EDIT) for m in rule.finditer(body)
    )
    # A guess about the original is still a recollection, even if it starts
    # like a personal interpretation ("сейчас мне кажется ...").
    if (re.search(r"\bмне (?:сейчас |теперь )?кажется\b", body)
            and (_EARLY.search(body) or re.search(r"\bс (?:самого )?начала\b", body))):
        return "recall"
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
    if negated or _REJECT.search(body) or "?" in body or re.search(
        r"\b(?:отложила|не дошли|не стала|передумала|хотела бы|(?:героиня|персонаж|читательница) (?:сама )?\w*ла)\b", body,
    ):
        return "other"
    if re.search(r"\b(?:заменила|перенесла|сдвинула) .{1,50} (?:на|в|за|из|под) ", body):
        # With no writing vocabulary, require subject overlap before linking it.
        return "edit"
    if creative and re.search(r"\bдописала (?:\w+ ){0,2}(?:строфу|абзац|сцену|строку|главу) к\b", body):
        return "edit"
    if creative and re.search(r"\b(?:в другом|в другой|в еще одном|в еще одной) \w+ (?:я )?описала\b", body):
        return "create"
    if _EDIT.search(body) and (
        creative or _EDIT_ACTION.search(body) or re.search(r"\b(?:теперь|вместо|заново|стало|остал\w*)\b", body)
    ):
        return "edit"
    if _ELLIPSIS.search(body):
        return "create"
    if creative and (_CREATE.search(body) or _EARLY.search(body) or re.search(r"\bу меня нов\w* ", body)):
        return "create"
    # An editor's comment containing "now" cannot establish a revision.
    if re.search(r"\b(?:редактор\w*|сестра|подруга|критик\w*|читател\w*) (?:мне )?(?:отвеча\w*|пишет|думает|считает|говорит)\b", body):
        return "other"
    if creative and re.search(r"\b(?:теперь|после изменений)\b", body):
        return "edit"
    return "other"


_RENAME = re.compile(
    r"\b(?:переименовала|(?:изменила|поменяла|сменила) (?:у .{1,45} )?(?:название|заголовок)|"
    r"(?:дала|получил\w*) (?:\w+ ){0,3}новое (?:название|имя)|(?:теперь|отныне) (?:\w+ ){0,3}"
    r"(?:носит название|называется|зовется|назвала|называю)|новое название)\b"
)


def _rename(scope: str, text: str, body: str, titles: list[str]) -> dict[str, Any] | None:
    # Remove the quoted words before matching direction. Never rely on sorted title hashes.
    if len(titles) not in (1, 2) or len(set(titles)) != len(titles):
        return None
    if (_IMAGINE.search(body) or _REJECT.search(body) or _RECOLLECTION.search(body)
            or re.search(r"\b(?:не|если|может|вроде|кажется|наверное|возможно|надо|стоит|думала|хотела|редактор)\b|[?§]", body)):
        return None
    marked = _TITLE.sub("§", _clean(text))
    before, *parts = marked.split("§")
    # A boat or a character can get a new name inside a book as well.
    work = r"(?:рассказ[ау]?|роман[ау]?|истори\w*|повест\w*|пьес\w*|текст[ау]?|сказк\w*|очерк[ау]?|стих\w*|книг\w*|новелл\w*|его|ее)"
    if "переименовала" in before and not re.search(
        rf"\bпереименовала (?:{work} )?(?:из |в )?$", before,
    ):
        return None
    if len(titles) == 2:
        between = parts[0].strip(" ,—–-:")
        forward = _RENAME.search(before) and between in {"в", "на", "теперь", ""}
        follows = re.fullmatch(
            r"(?:(?:я |у меня )?(?:теперь |отныне )?(?:переименовала в|называется|зовется|называю|назвала|"
            r"носит название|получил\w* новое название|дала новое название))", between,
        )
        retitled = re.search(rf"\bдала {work} $", before) and between in {"другое название", "новое название"}
        if not forward and not follows and not retitled:
            return None
    elif "переименовала" in before and not before.endswith(" в "):
        return None
    elif not _RENAME.search(before) or re.search(r"\b(?:именем|имя|героя|героини|персонажа)\b", before):
        return None
    old = _keys(scope, body, titles[:-1])
    new = _keys(scope, "", titles[-1:])
    return {
        **old, "alias": {"title": new["titles"][0], "form": new["form"], "forms": new["forms"]},
        "kind": "edit", "needs_topic": False, "retrospective": False, "implicit_edit": False,
    }


# The verb alone is ambiguous. Retain any independent edit elsewhere
# in the message and normalize only changes that concern the author's view.
_VIEW_CHANGE = re.compile(
    r"\b(?:(?:пересмотрела|изменила|поменяла|сменила) (?:свое |свой |свои |мой |мое )?"
    r"(?:отношение к|взгляд(?: на)?|мнение(?: о)?|взгляды на|понимание|прочтение|восприятие|трактовку)"
    r"|мысленно (?:поменяла|изменила|пересмотрела))\b"
)


# A refusal to make an edit must not mask an independently expressed
# interpretation. Other edits in the same turn keep their normal priority.
_UNCHANGED = re.compile(
    r"\bне (?:поправила|переписала|исправила|изменила|поменяла|заменила|вычеркнула|добавила)\b"
    r"|\b(?:в точности )?как (?:я )?написала\b"
)
_APPRAISAL = re.compile(
    r"[.!] (?=(?:а |но )?(?:(?:для меня|мне|я|сама|теперь|сейчас|вдруг|сегодня|перечитала|прочитала|"
    r"поняла|осознала|ни одной|ни строчки)\b))"
)


def _scene(body: str, personal: bool) -> str:
    """Prefer the passage naming the work when the next sentence evaluates it."""
    for boundary in _APPRAISAL.finditer(body):
        scene, rest = body[:boundary.start()], body[boundary.end():]
        if not _WORK.search(scene) or not re.search(r"\b(?:с|со|где|в котором|в которой|про|о|об|как) \w+", scene):
            continue
        if personal or re.search(r"\b(?:по-прежнему|все так же|как и прежде)\b", rest):
            return scene
    return body


def infer(scope: str, text: str) -> dict[str, Any] | None:
    """Only hashes and closed-vocabulary tags survive the dialogue turn."""
    if not text.strip() or len(text) > 4096:
        return None
    body, titles = _split(text)
    # A writer can assert a new reading while withholding its cause.
    # Retain the complete delivery as evidence, including the qualification.
    head, sep, tail = body.partition(". ")
    if (sep and titles and own_meaning(head) and re.fullmatch(
        r"(?:я (?:пока )?не (?:понимаю|знаю),? почему (?:я )?(?:изменила|поменяла|пересмотрела) (?:свое )?мнение"
        r"|может быть,? причина в [^.!?]+, но я не уверена)[.!]?", tail,
    )):
        body = head
    body = _VIEW_CHANGE.sub("переосмыслила", body)
    if _UNCHANGED.search(body) and own_meaning(body) and not _IMAGINE.search(body):
        body = _UNCHANGED.sub("без изменений", body)
    lead = _author_clause(body, bool(titles))
    if not titles and _FINISHED.search(lead):
        # "I wrote a story, I haven't chosen a title" only negates naming.
        lead = _UNNAMED.sub("", lead)
    kind = _classify(lead, bool(titles))
    # A return to a particular gesture can omit the work noun. A
    # first-person contrast alone must never create a free-standing reading.
    named_work = bool(titles or _WORK.search(body))
    implicit_view = kind == "other" and not named_work and bool(re.search(
        r"\b(?:я иначе (?:услышала|увидела|поняла)|(?:а |но )?теперь (?:его|ее|их) (?:жест|поступок)|"
        r"для меня|я (?:понимаю|вижу|читаю|слышу))\b", body,
    ))
    personal = (own_meaning(body) and not _IMAGINE.search(body) and not _RECOLLECTION.search(body)
                and not _EDIT.search(body) and (kind != "create" or not _CREATE.search(lead))
                and (named_work or kind == "rethink" or implicit_view))
    stance = reading_stance(body, work=named_work)
    if _IMAGINE.search(body) or _RECOLLECTION.search(body) or kind == "create" or _EDIT.search(body):
        # A hypothetical reading is not a stance. A guess about an edit
        # cannot establish a delivered revision.
        if stance == "factual" and kind == "edit" and not _IMAGINE.search(body):
            kind = "recall"
        stance = None
    if stance == "factual":
        personal = False
        kind = "recall"
    if stance in ("tentative", "unresolved"):
        personal = True
    if personal:
        kind = "rethink"
    else:
        implicit_view = False
    renaming = _RENAME.search(lead) or re.search(r"\bдала .{0,50}другое название\b", body)
    if titles and renaming and kind not in ("imagine", "recall", "rethink"):
        return _rename(scope, text, body, titles)
    if kind == "other" or len(set(titles)) > 1:
        return None
    # A replacement points away from its old contents. The new object can
    # already belong to another draft, so it must not vote for the predecessor.
    # Only use this directional shortcut for an unambiguous delimiter.
    previous = re.match(r"(.{0,160}?\b(?:заменила|поменяла)\b[^.?!]{1,100}?)\s+на\s+", body)
    association = body
    if not titles and (personal or kind == "edit"):
        association = _scene(body, personal)
    if not titles and (implicit_view or (personal and re.match(r"(?:теперь )?для меня ", association))):
        # "For me the acorns in the case mean a memory of home."
        # The object of the evaluation precedes the abstract explanation.
        association = re.split(r"\b(?:означа\w*|значит|значат)\b| [—–] ", association, maxsplit=1)[0]
    if personal and not titles:
        # The explanation may introduce a different topic ("... о страхе").
        # Link through the clause naming the work, not the emotion that follows.
        description, _, explanation = body.partition(".")
        if explanation and _WORK.search(description) and re.search(r"\bсмысл\w*\b", description):
            association = description
    if (kind == "edit" and previous and not titles
            and len(re.findall(r"\bна\b", body.split(".")[0])) == 1
            and not re.match(r"\w+(?:е|ах|ях) в (?:рассказ|текст|новелл|повест|сцен)\w*", body[previous.end():])):
        association = previous[1] + ". " + body[previous.end():].partition(".")[2]
    return {
        "scene": association != body and (personal or kind == "edit"),
        "replacement": bool(re.search(r"\b(?:заменила|поменяла)\b|[.!?] теперь\b", body)),
        "single_sentence": not re.search(r"[.!?] +\S", association),
        "personal": personal,
        "stance": stance,
        "needs_context": bool(_ELLIPSIS.search(body) and not titles and not _WORK.search(body)),
        "needs_topic": implicit_view or (kind == "edit" and not (titles or _WORK.search(body) or _EDIT_ACTION.search(body))),
        "implicit_view": implicit_view,
        "kind": kind, "retrospective": bool(_EARLY.search(lead)),
        "implicit_edit": kind == "edit" and bool(_EDIT_ACTION.search(body)) and not _WORK.search(body),
        **_keys(scope, association, titles),
    }


def opening_query(scope: str, question: str) -> dict[str, Any] | None:
    """Stay out of questions about the reader, recent versions, invented details and dreams."""
    if len(question) > 512 or "?" not in question:
        return None
    body, titles = _split(question)
    if (
        not _EARLY.search(body) or _IMAGINE.search(body)
        or re.search(r"\b(?:мой|моей|моего|моем|моему|мои|моим|моих|мое|моя|мою|у меня|я (?:\w+ ){0,2}(?:написал|придумал|начал|сочинил|закончил|вложил|сделал|записал|дал)\w*|придумай|сочини|поздн\w*|текущ\w*|"
                     r"последн\w* (?:вариант|верси|редакци|черновик|текст|правк)\w*|в итоге|после прав\w*|перв\w* (?:слов|сообщени|встреч)\w*)\b", body)
    ):
        return None
    return _keys(scope, body, titles)


def meaning_query(scope: str, question: str) -> dict[str, Any] | None:
    """Only accept a reader asking how the author interprets her own work."""
    if len(question) > 512 or "?" not in question:
        return None
    body, titles = _split(question)
    # Questions about what was written can also start with "о чём".
    if _EARLY.search(body) and re.search(r"\b(?:о чем|про что) (?:ты )?(?:на)?писала\b", body):
        return None
    if not seeks_meaning(body) or _IMAGINE.search(body):
        return None
    return {**_keys(scope, body, titles), "personal": True}
