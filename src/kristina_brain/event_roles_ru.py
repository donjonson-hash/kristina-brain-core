"""Small Russian event cues for the optional authoring reader. No stored words."""

from __future__ import annotations

import re
from collections.abc import Callable

# These are hints for short, predominantly active-voice sentences. A person
# mentioned inside a noun phrase is not necessarily the person doing the action.
_PERSON = re.compile(
    r"(?:ник|ниц|чик|он|ор|арш|иц|ок|енк|щиц|щик|ист|истк|тель|тельниц|арь|ар|ир|ажир|ант|ент|тор|ер|кин|их|ач|"
    r"врач|повар|мастер|отец|отц|мать|сын|дочь|дочер|брат|сестр|дет|ребенок|ребенк|"
    r"дед|внук|внучк|дочк|бабушк|девочк|девушк|юнош|женщин|мужчин|малыш|хозяин|хозяйк|друг|подруг|сосед|соседк)$"
)
_VERB = re.compile(r"(?<=[а-я]{3})(?:ает|яют|ует|ит|ет|ут|ют|ат|ят|ал|ала|али|ил|ила|или|ел|ела|ели|л|ла|ли)(?:ся|сь)?$")
_ADJECTIVE = re.compile(
    r"(?:ого|его|ему|ому|ыми|ими|ая|яя|ое|ее|ый|ий|ую|юю|ых|их|ые|ие|ущей|ющей|авшей|ившей|ой|ым|им)$"
)
_PREP = {"в", "во", "из", "на", "под", "над", "за", "при", "через", "около", "возле", "после", "перед"}
_SKIP = set((
    "я ты где кто что чья чей кого кем как когда чего чем какую почему к кому мне он она него ней нем нее их "
    "там здесь они тот эту это этой этом этим его же сам сама еще именно самое него вовсе ли мне нас тогда "
    "пришлось теперь сегодня вчера завтра вечером утром ночью днем только черновик потом опять вместо рядом один одну одно оба две три четыре пять "
    "вторую другое второй рукопись вариант история истории новую другой сначала есть по уже тоже "
    "пока сама самый самой во время если даже будто сразу сейчас прямо для про без вдоль свою вместе нашелся"
).split())


def event_roles(
    body: str, *, stem: Callable[[str], str], ignore: Callable[[str], bool], key: Callable[[str], str],
) -> dict[str, str]:
    """Capture at most one fingerprint per role from a short narrative."""
    words = re.findall(r"[а-я]+|[.?!]", body)[:96]
    slots: dict[str, str] = {}
    # In "X учится у Y" the grammatical subject is the learner. Use the
    # same direction as "Y учит X". Do not use a single name to guess the other.
    lesson = re.search(
        r"\b(?:(?P<source>[а-я]{3,}) учит (?P<student>[а-я]{3,})|(?P<learner>[а-я]{3,})(?:, котор\w+)? учи(?:тся|лся|лась)(?: [а-я]+){0,3}? у (?P<tutor>[а-я]{3,})"
        r"|у (?P<from>[а-я]{3,}) учи(?:тся|лся|лась) (?P<who>[а-я]{3,})"
        r"|урок (?P<to>[а-я]{3,}) да(?:ет|вал|вала) (?P<by>[а-я]{3,}))\b", body,
    )
    if lesson:
        tutor = lesson["source"] or lesson["tutor"] or lesson["from"] or lesson["by"]
        learner = lesson["student"] or lesson["learner"] or lesson["who"] or lesson["to"]
        if all(_PERSON.search(stem(x)) for x in (tutor, learner)):
            slots.update(actor=stem(tutor), action="уч", item=stem(learner))
    focus = location = False
    acted = False
    topic = None
    for index, word in enumerate(words):
        if word in {".", "?", "!"}:
            focus = location = acted = False
            continue
        if word in {"о", "об", "про"}:
            focus, location = True, False
            continue
        if index and words[index - 1] in _PREP and word in {"чем", "чего", "кого", "что", "ней", "нем", "этом"}:
            location = False
            continue
        if word in _PREP:
            focus, location = False, True
            continue
        if word in {"него", "нее", "ней", "нем", "этом", "них", "чем", "что", "том", "то"} or ignore(word):
            focus = location = False
            continue
        if len(word) < 3 or word in _SKIP or _ADJECTIVE.search(word):
            continue
        root = stem(word)
        if len(root) < 3:
            continue
        if location:
            slots.setdefault("setting", root)
        elif focus:
            topic = root
            if _PERSON.search(root):
                slots.setdefault("actor", root)
        elif "actor" not in slots and (not acted or root == word) and _PERSON.search(root):
            slots["actor"] = root
        elif _VERB.search(word) and not (index and words[index - 1] in {"ты", "я"}):
            acted = True
            slots.setdefault("action", _VERB.sub("", word))
        elif acted:
            slots.setdefault("item", root)
        focus = location = False
    if topic:
        slots.setdefault("actor", topic)
    # A question may give the learner first, e.g. "про ... которая учится у".
    if not lesson and re.search(r"\bуч(?:ится|илась|ился)\b", body):
        slots.pop("actor", None)
    return {slot: key(value) for slot, value in slots.items()}


# Do not promote an interpretation from a character, a reader or an editor
# to an autobiographical statement just because the work's title matches.
_OWN = re.compile(
    r"\b(?:для меня|лично мне|мой собственный|я (?:только |теперь |наконец |вдруг |сегодня |сейчас |впервые ){0,3}"
    r"(?:поняла|осознала|переосмыслила|вижу|увидела|понимаю|читаю|услышала|чувствую|слышу|смотрю|думаю)|"
    r"мне (?:вдруг |теперь |наконец )?(?:открыл\w*|стало ясно)|до меня дошло|"
    r"теперь (?:я )?(?:вижу|слышу|читаю|понимаю)|мне лично|я (?:вдруг |впервые )?разглядела|"
    r"(?:(?<=^)|(?<=[.,!]))\s*(?:переосмыслила|поняла|осознала))\b"
)
_FOREIGN = re.compile(
    r"\b(?:шепч\w*|отвеча\w*|прошепта\w*|произнес\w*|спросил\w*|сказал\w*|прочитал\w* мне|говори\w*|по словам|по мнению|считает|полагает|уверяет|"
    r"как будто|собираюсь|предложил\w*|подсказал\w*|посоветовал\w*|планирую|хочу|хотела|буду|"
    r"не (?:совсем |до конца )?(?:поняла|понимаю|знаю|осознала|уверена|могу)|"
    r"(?:возможно|наверное|пожалуй|полусне)|не для меня)\b"
)
_MEANING = re.compile(
    r"\b(?:смысл\w*|значи\w*|означа\w*|важ\w*|про что|о чем|об этом|открылось|поня\w*|понима\w*|"
    r"переосмысл\w*|осозна\w*|видишь|увидел\w*|восприн\w*|воспринима\w*|"
    r"смотришь|читаешь|слышишь|чувствуешь|отношени\w*|для тебя)\b"
)


def own_meaning(body: str) -> bool:
    if re.search(r"(?:^|\s)[–—-] (?:я|теперь|для меня)\b|\b(?:геро\w*|персонаж\w*|редактор\w*)[^.!?]{0,60}:", body):
        return False
    return bool(
        _OWN.search(body) and not _FOREIGN.search(body) and "?" not in body
        and re.search(r"\b(?:понима\w*|поняла|переосмысл\w*|осознала|теперь|значи\w*|смысл\w*|"
                      r"вижу|увидел\w*|разглядела|иначе|по-другому|по-новому|дошло|открыл\w*|про|о|об)\b", body)
    )


def seeks_meaning(body: str) -> bool:
    if re.search(r"\bдля (?!тебя\b|себя\b)\w+|\b(?:редактор\w*|персонаж\w*|героини|героя) (?:считает|думает)\b", body):
        return False
    return bool(
        _MEANING.search(body) and re.search(r"\b(?:ты|тебя|тебе|твой|твоя|твое|тво[ие]\w*|теперь|сейчас|лично)\b", body)
        and not re.search(r"\b(?:я|меня|мне|мо[йеияю]\w*|придумай|представь|напиши|сколько|назови|цитат\w*)\b", body)
    )
