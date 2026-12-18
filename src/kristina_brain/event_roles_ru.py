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


# For a recurring character, the direction and polarity of a concrete
# action matter. Accept only an adjacent actor and a finite verb or a
# relative clause. Never combine an actor and an action across sentences.
_DEED = re.compile(
    r"\b(?P<who>[а-я]{3,})(?:,? котор(?:ый|ая|ые))? (?P<no>(?:(?:никогда|больше|так и|вовсе|уже) )?не )?"
    r"(?P<verb>[а-я]{3,}?)(?:ает|ают|ал[аи]?|ит|ят|ил[аи]?|яет|ял[аи]?|ует|овал[аи]?)\b"
)


def deed_keys(body: str, stem: Callable[[str], str], key: Callable[[str], str]) -> dict[str, str]:
    """One unambiguous subject-action pair for comparing untitled works."""
    pairs = set()
    for match in _DEED.finditer(body):
        who = stem(match["who"])
        if match["who"] in _SKIP or not (_PERSON.search(who) or _PERSON.search(match["who"])):
            continue
        pairs.add((who, bool(match["no"]), match["verb"]))
    if len(pairs) != 1:
        return {}
    actor, negative, verb = pairs.pop()
    return {
        "actor": key(actor), "action": key(f"{actor}:{int(negative)}:{verb}"),
        "opposite": key(f"{actor}:{int(not negative)}:{verb}"),
    }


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
    r"\b(?:шепч\w*|отвеча(?:ла?|ет|ют|ли)|прошепта\w*|произнес\w*|спросил\w*|сказал\w*|прочитал\w* мне|говори\w*|по словам|по мнению|считает|полагает|уверяет|"
    r"как будто|собираюсь|предложил\w*|подсказал\w*|посоветовал\w*|планирую|хочу|хотела|буду|"
    r"не (?:совсем |до конца )?(?:поняла|понимаю|знаю|осознала|уверена|могу|вижу|слышу|чувствую|переосмыслила)|"
    r"(?:возможно|наверное|пожалуй|полусне)|не для меня|(?:она|подруга|мама|героиня|редактор) переосмыслила|по (?:его|ее|их) мнению|со слов|если бы|могла бы|кажется|хотелось бы)\b"
)
_MEANING = re.compile(
    r"\b(?:смысл\w*|значи\w*|означа\w*|важ\w*|про что|о чем|об этом|открылось|поня\w*|понима\w*|"
    r"переосмысл\w*|осозна\w*|видишь|увидел\w*|восприн\w*|воспринима\w*|"
    r"думаешь (?:о|об)|оцениваешь|относишься к|смотришь|читаешь|вкладываешь|находишь|слышишь|чувствуешь|отношени\w*|для тебя)\b"
)


# The same speaker can contrast two readings in one utterance. Keep the
# complete statement as evidence, without inventing a separate earlier event.
_PAST_VIEW = re.compile(
    r"\b(?:раньше|тогда|когда-то|поначалу|сперва|прежде|сначала|долго)\b"
)
_FRESH_VIEW = re.compile(
    r"\b(?:теперь|сейчас|сегодня|впервые|вдруг|иначе|по-новому|по-другому|со временем|с годами)\b"
)
_SELF_READING = re.compile(
    r"\b(?:я|для меня) (?:совсем |вдруг |заново |теперь |сейчас |впервые |иначе |снова |по-новому |по-другому ){0,3}"
    r"(?:читаю|услышала|слышу|увидела|вижу|разглядела|узнала|понимаю|поняла|"
    r"прочла|прочитала|перечитала|прочитываю|воспринимаю|чувствую|нашла|узнаю|переосмыслила)\b"
)
_INTERPRETATION = re.compile(
    r"\b(?:смысл\w*|значи\w*|означа\w*|понима\w*|поняла|осознала|переосмысл\w*|"
    r"как (?:сво\w*|собственн\w*|признание|попытк\w*)|свой|сво[еюяи]\w*|собственн\w*|для меня|в ней|в нем|в них)\b"
)


# "Nothing changed in the text" is compatible with a different
# interpretation. Keep the veto for "my opinion is still the same".
_STABLE_TEXT = re.compile(
    r"\b(?:в (?:самом )?тексте (?:все )?|(?:текст|слова|строки|строчки) )по-прежнему\b"
    r"|\bпо-прежнему (?:описан\w*|написан\w*|напечатан\w*)\b"
)
_NEW_READING = re.compile(
    r"\b(?:(?:сейчас|сегодня|теперь) для меня|для меня (?:теперь|сейчас)|"
    r"(?:^|(?<=[.!] ))(?:я )?(?:перечитала|перечла|прочитала|прочла) и (?:я )?(?:поняла|осознала))\b"
)


def own_meaning(body: str) -> bool:
    # A reply inside the described event is different from a reply
    # introducing the evaluation. Retain every other attribution guard.
    voice = body
    if re.search(r"\b(?:теперь|сейчас|сегодня) я (?:слышу|вижу) в\b", body) and ":" not in body:
        voice = re.sub(r", котор(?:ому|ой|ым) отвечает [а-я ]+[.!]?$", "", body)
    if "?" in body or _FOREIGN.search(voice) or re.search(
        r"(?:^|\s)[–—-] (?:я|теперь|для меня)\b|\b(?:геро\w*|персонаж\w*|редактор\w*|читател\w*)[^.!?]{0,60}:"
        r"|\b(?:она|он|сестра|подруга|мама|редактор\w*|героиня) (?:теперь |вдруг )?(?:поняла?|решила?|увидела?|счита\w*|пишет)\b",
        body,
    ):
        return False
    if re.match(r"^(?:а |но )?если (?:я|вдруг)\b", body) or re.search(
        r"\b(?:опечатк\w*|пунктуаци\w*|орфограф\w*|по-прежнему|как и прежде)\b", _STABLE_TEXT.sub("", body),
    ):
        return False
    if re.search(r"\b(?:перечитала|перечла)\b[^.!?]*[.!] (?:теперь|сегодня|сейчас) я (?:слышу|вижу) в\b", body):
        return True
    if re.search(
        r"\b(?:для меня\b[^.!?]{0,120}(?:означа\w*|знач\w*|[—–] )|"
        r"я (?:читаю|понимаю)\b[^.!?]{0,100}\bкак (?:признание|попытку|вызов|символ|знак))", body,
    ):
        return True
    if _NEW_READING.search(body):
        return True
    # An earlier reading alone, or the fact of rereading, says nothing
    # about what this work means to its author now.
    past = _PAST_VIEW.search(body)
    change = _FRESH_VIEW.search(body)
    # "I heard ... in ..." can be literal. Require a contrast with the
    # writer's own earlier understanding when no explicit meaning is stated.
    if past and change and re.search(
        r"\bя (?:впервые|теперь|вдруг|сейчас) (?:услышала|увидела) в \w+ \w+", body,
    ) and re.match(r" я (?:видела|слышала|думала|считала|понимала)\b", body[past.end():]):
        return True
    if past and not change and not re.search(r"\b(?:поняла|осознала|переосмыслила)\b", body):
        # A new first-person reading can follow a past view in a second
        # sentence without an explicit "now".
        _, _, current = body[past.end():].partition(".")
        return bool(_SELF_READING.search(current) and re.search(r"\b(?:собственн\w*|смысл\w*|для меня)\b", current))
    if past and change and past.end() < change.start() and re.search(r"\bя\b", body[:change.start()]):
        # The subject of a coordinated clause may remain implicit.
        if re.match(r" (?:разглядела|увидела|услышала|вижу|читаю|слышу|понимаю)\b", body[change.end():]):
            return bool(_INTERPRETATION.search(body[change.end():]))
    if re.search(r"\b(?:читаю|прочитала|прочла|перечитала)\b", body):
        if not _INTERPRETATION.search(body) or not re.search(
            r"\b(?:как|смысл\w*|значи\w*|увидела|услышала|узнала|поняла|осознала|иначе|по-новому|для меня)\b", body,
        ):
            return False
    if re.search(
        r"(?:^|[.!] )(?:сама )?(?:вдруг|теперь|сейчас) (?:вижу|увидела|слышу|услышала) "
        r"в (?:ней|нем|них|этом) (?:сво\w*|собственн\w*|попытк\w*)\b", body,
    ) and re.search(r"\b(?:я|мне|сама)\b", body):
        return True
    if _SELF_READING.search(body) and _INTERPRETATION.search(body) and change:
        return True
    return bool(
        _OWN.search(body)
        and re.search(r"\b(?:понима\w*|поняла|переосмысл\w*|осознала|теперь|значи\w*|смысл\w*|"
                      r"вижу|увидел\w*|разглядела|иначе|по-другому|по-новому|дошло|открыл\w*|про|о|об)\b", body)
    )


def seeks_meaning(body: str) -> bool:
    if re.search(r"\bдля (?:редактора|героини|героя|персонажа|читателя|меня|него|нее|них)\b", body):
        return False
    # "What does the letter for the sailor mean to you?" names a recipient.
    # A second perspective marker referring to a critic is still a veto.
    if re.search(r"\b(?:редактор\w*|персонаж\w*|героини|героя) (?:считает|думает)\b", body):
        return False
    if not re.search(r"\bкакой смысл ты\b", body) and re.search(r"\bдля (?!тебя\b|себя\b)\w+", body) and not re.search(
        r"\bдля тебя\b.+\b(?:про|о|об) \w+ для \w+", body,
    ):
        return False
    return bool(
        _MEANING.search(body) and re.search(r"\b(?:ты|тебя|тебе|твой|твоя|твое|тво[ие]\w*|теперь|сейчас|лично)\b", body)
        and not re.search(r"\b(?:я|меня|мне|мо[йеияю]\w*|придумай|представь|напиши|сколько|назови|цитат\w*)\b", body)
    )
