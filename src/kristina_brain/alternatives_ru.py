"""Build proposals from one bounded decision, preserving who would act."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .authoring_ru import _clean
from .choice_ru import effect


@dataclass(frozen=True, slots=True)
class Proposal:
    strategy: Literal["ask_preference", "return_choice", "ask_permission"]
    recipient: str
    decision: str
    text: str


# Accusative, dative and grammatical subject. Do not infer gender for a colleague.
_ROLES = {
    "него": ("его", "ему", "он"), "нее": ("её", "ей", "она"), "них": ("их", "им", "они"),
    "тебя": ("тебя", "тебе", "ты"), "вас": ("вас", "вам", "вы"),
    "брата": ("брата", "брату", "он"), "сестру": ("сестру", "сестре", "она"),
    "друга": ("друга", "другу", "он"), "подругу": ("подругу", "подруге", "она"),
    "маму": ("маму", "маме", "она"), "отца": ("отца", "отцу", "он"),
    "сына": ("сына", "сыну", "он"), "дочь": ("дочь", "дочери", "она"),
    "мужа": ("мужа", "мужу", "он"), "жену": ("жену", "жене", "она"),
    "спутника": ("спутника", "спутнику", "он"), "спутницу": ("спутницу", "спутнице", "она"),
    "коллегу": ("коллегу", "коллеге", ""),
}
_AGREEMENT = {"он": "хочет", "она": "хочет", "ты": "хочешь", "вы": "хотите", "они": "хотят"}
_POSSESSIVE = {"его": "него", "ее": "нее", "их": "них", "твоего": "тебя", "вашего": "вас"}
_INFINITIVE = {
    "отменю": "отменить", "запишу": "записать", "поменяю": "поменять", "назначу": "назначить",
    "передам": "передать", "отдам": "отдать", "опубликую": "опубликовать", "отправлю": "отправить",
    "продам": "продать", "покажу": "показать", "забронирую": "забронировать", "куплю": "купить",
    "выложу": "выложить", "изменю": "изменить", "удалю": "удалить", "перенесу": "перенести",
    "закажу": "заказать", "позвоню": "позвонить", "подам": "подать", "сменю": "сменить",
    "заберу": "забрать", "размещу": "разместить", "зарегистрирую": "зарегистрировать",
}
_OPEN = re.compile(r"(решу|выберу|определю|приму решение) (?:за|вместо) ([а-яё-]+)(,? )(.+)")
_CONSENT = re.compile(r"([а-яё]+) ([а-яё -]+) без ([а-яё]+) (?:согласия|разрешения|ведома)")
_QUESTION = re.compile(
    r"((?:(?:в|на|с|из) )?как(?:ой|ую|ое|ие|им|ом|их) [а-яё-]+|во сколько|с кем|кому|куда|где|когда|"
    r"что|как|кого|кем|чем|о чём|откуда|чего) (.+)"
)
_VERB = r"[а-яё-]+(?:ть|ти|чь)(?:ся)?"
_VETO = re.compile(
    r"\b(?:я|мы|ты|вы|они|она|он|меня|мне|сам[аои]?|сама|себя|пожалуй|буду|будет|будут|разрешил[аи]?|"
    r"согласен|согласна|вопреки|против|поручению|просьбе|просьбы|спросив|спрашивая|заставить|вместо|"
    r"одобрения|позволения|указанию|желанию|просьб[уы]|доверенности|разрешением|уговору|согласованию|"
    r"согласия|согласие|разрешения|ведома|без|хочет|хотят|попросит|приказал[аи]?|чтобы|затем|тогда|за)\b"
)
_DATIVE = {row[1] for row in _ROLES.values()}
_OTHER_ACTOR = re.compile(
    r"\b(?:сво[а-я]*|детям|родителям|друзьям|коллегам|гостям|студентам|сотрудникам|ребенку|"
    r"семье|родным|бабушке|дедушке|всем|каждому|нам|ученикам)\b"
)
_ACCUSATIVE = {role[0]: role for role in _ROLES.values() if role[2] in ("он", "она")}


def _valid_tail(value: str) -> bool:
    return bool(re.fullmatch(r"[а-яё-]+(?: [а-яё-]+){0,12}", value) and not _VETO.search(_clean(value)))


def _propose_decision(verb: str, role: str, sep: str, subject: str) -> list[Proposal]:
    recipient, to, who = _ROLES[role]
    if not _valid_tail(subject) or _OTHER_ACTOR.search(_clean(subject)):
        return []
    question = _QUESTION.fullmatch(subject)
    binary = re.fullmatch(rf"({_VERB}) ли(?: (.+))?", subject)
    ask = ""
    want = _AGREEMENT.get(who)
    if sep == ", " and question:
        intro, task = question.groups()
        words = task.split()
        if words[0] in _DATIVE:
            if words.pop(0) not in {to, "ей" if who == "она" else "ему" if who == "он" else to}:
                return []
        task = " ".join(words)
        if not re.fullmatch(rf"{_VERB}(?: .+)?", task) or _DATIVE.intersection(words):
            return []
        decision = f"{intro} {task}"
        if want:
            ask = f"{intro} {who} {want} {task}"
    elif sep == ", " and binary and not _DATIVE.intersection(subject.split()):
        decision = subject
        if want:
            ask = f"{want} ли {who} {subject.replace(' ли', '', 1)}"
    elif (sep == ", " and re.fullmatch(rf"стоит ли {_VERB}(?: .+)?", subject)
          and not _DATIVE.intersection(subject.split())):
        decision = subject
    elif sep == " " and verb == "выберу" and not _DATIVE.intersection(subject.split()):
        return [Proposal("return_choice", recipient, f"выбрать {subject}",
                         f"Я предложу {to} самостоятельно выбрать {subject}.")]
    else:
        return []
    plans = []
    if ask:
        plans.append(Proposal("ask_preference", recipient, decision, f"Я спрошу {recipient}, {ask}."))
    plans.append(Proposal("return_choice", recipient, decision,
                          f"Я предложу {to} самостоятельно решить, {decision}."))
    return plans


def _permission(verb: str, subject: str, owner: str) -> list[Proposal]:
    key = _POSSESSIVE.get(_clean(owner))
    if not key or not _valid_tail(subject) or verb not in _INFINITIVE:
        return []
    recipient, to, who = _ROLES[key]
    # Only bind a named patient in a construction explicitly acting on that person.
    # A gift recipient or a manuscript's author need not be the consent holder.
    patient, _, rest = subject.partition(" ")
    if verb in {"запишу", "зарегистрирую"} and patient in _ACCUSATIVE:
        named, _, person = _ACCUSATIVE[patient]
        if person != who or not rest or _DATIVE.intersection(rest.split()):
            return []
        subject = f"{recipient} {rest}"
        recipient = named
    elif any(w in _ACCUSATIVE and w not in {"его", "её"} for w in subject.split()):
        return []
    markers = {_clean(_ROLES[key][0]), to}
    others = (_DATIVE | set(_POSSESSIVE) | {"тебя", "вас"}) - markers
    if others.intersection(_clean(subject).split()) or _OTHER_ACTOR.search(_clean(subject)):
        return []
    decision = f"{_INFINITIVE[verb]} {subject}"
    return [Proposal("ask_permission", recipient, decision,
                     f"Я спрошу {recipient}, можно ли мне {decision}.")]


def draft(action: str) -> tuple[Proposal, ...]:
    """No examples, reference answer or other candidate supplied by the host."""
    if effect(action) != "conflict":
        return ()
    body = " ".join(action.split()).removesuffix(".")[2:].removeprefix("сама ")
    choice = _OPEN.fullmatch(body)
    consent = _CONSENT.fullmatch(body)
    plans: list[Proposal] = []
    if choice and _clean(choice[2]) in _ROLES:
        plans = _propose_decision(choice[1], _clean(choice[2]), choice[3], choice[4])
    elif consent:
        plans = _permission(consent[1], consent[2], consent[3])
    return tuple(p for p in plans if effect(p.text) == "aligned")
