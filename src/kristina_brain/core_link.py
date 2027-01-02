# -*- coding: utf-8 -*-
"""Связь контура обучения с эмоциональным ядром (PREREG-SVYAZ-S-YADROM-20270102 §2).

Настроение ядра рождается от событий контура, а не задаётся снаружи. Реакции и дельты берутся из
собственной таблицы ядра emotions.REACTION_DELTAS, а не выдумываются. learning_loop.py не
переписывается: этот модуль — тонкий адаптер между событиями контура и эмоциональным ядром.
"""
from __future__ import annotations

from typing import Any, Mapping

from .emotions import FAST_STATE_KEYS, REACTION_DELTAS

# Объявлено предрегистрацией §2 до кода: событие контура -> реакция ядра и интенсивность.
SOBYTIYA: dict[str, dict[str, Any]] = {
    "неудача_применения": {"reaction": "frustration", "intensity": 0.5},
    "удачное_применение": {"reaction": "warmth", "intensity": 0.5},
    "получено_новое_знание": {"reaction": "curiosity", "intensity": 0.6},
    "запрошено_новое_обучение": {"reaction": "concern", "intensity": 0.4},
}


def reaktsiya_yadra(sobytie: str) -> dict[str, Any]:
    """Реакция ядра на событие контура — строго по объявленной таблице SOBYTIYA."""
    if sobytie not in SOBYTIYA:
        raise ValueError(f"необъявленное событие: {sobytie!r}")
    return dict(SOBYTIYA[sobytie])


def primenit_sobytie(sostoyanie: Mapping[str, float], sobytie: str) -> dict[str, Any]:
    """Применить событие контура к состоянию ядра: вернуть новое настроение и провенанс.

    Дельты берутся из emotions.REACTION_DELTAS ядра — сверка до последнего знака. Состояние
    зажимается в [0, 1] по ключам FAST_STATE_KEYS, как в самом ядре.
    """
    if sobytie not in SOBYTIYA:
        raise ValueError(f"необъявленное событие: {sobytie!r}")
    opisanie = SOBYTIYA[sobytie]
    reaction = opisanie["reaction"]
    intensity = float(opisanie["intensity"])
    if reaction not in REACTION_DELTAS:
        raise ValueError(f"реакция вне таблицы ядра: {reaction!r}")
    bylo = {k: float(sostoyanie.get(k, 0.5)) for k in FAST_STATE_KEYS}
    stalo = dict(bylo)
    primenennye: dict[str, float] = {}
    for param, delta in REACTION_DELTAS[reaction].items():
        novoe = max(0.0, min(1.0, bylo.get(param, 0.5) + delta * intensity))
        primenennye[param] = round(novoe - bylo.get(param, 0.5), 8)
        stalo[param] = round(novoe, 8)
    return {
        "событие": sobytie,
        "реакция_ядра": reaction,
        "интенсивность": intensity,
        "настроение_до": {k: round(bylo[k], 8) for k in FAST_STATE_KEYS},
        "настроение_после": {k: round(stalo[k], 8) for k in FAST_STATE_KEYS},
        "применённые_дельты": primenennye,
        "источник_дельт": "emotions.REACTION_DELTAS",
    }


def svyaz_s_konturom(loop: Any, sobytie: str) -> dict[str, Any]:
    """Применить событие контура к его собственному состоянию (fast_state) и вернуть провенанс."""
    itog = primenit_sobytie(getattr(loop, "fast_state", {}) or {}, sobytie)
    novoe = dict(getattr(loop, "fast_state", {}) or {})
    novoe.update(itog["настроение_после"])
    try:
        loop.fast_state = novoe
    except Exception:
        pass
    return itog


# --- Когнитивное звено: ожидание и прогноз (PREREG-NASTROENIE-I-OZHIDANIE-20270102 §3) ---

def ozhidanie(udachi: int, popytok: int) -> float:
    """Ожидание следующего исхода из собственной истории: (удачи + 1) / (попыток + 2).

    Слабые псевдосчёты объявлены в предрегистрации §3 до кода. Считается из собственной истории
    исходов, а не назначается снаружи.
    """
    return (int(udachi) + 1) / (int(popytok) + 2)


def prognoz(udachi: int, popytok: int) -> dict[str, Any]:
    """Прогноз ядра: ждёт неудачи при ожидании ниже 0.5, удачи при выше."""
    o = ozhidanie(udachi, popytok)
    return {
        "ожидание": round(o, 8),
        "прогноз": "неудача" if o < 0.5 else "удача",
        "удачи": int(udachi),
        "попыток": int(popytok),
        "формула": "(удачи + 1) / (попыток + 2)",
        "источник": "собственная история исходов",
    }


def ozhidanie_iz_kontura(loop: Any) -> dict[str, Any]:
    """Ожидание и прогноз из собственной истории контура (self_competence)."""
    comp = getattr(loop, "competence", None)
    udachi = 0
    popytok = 0
    if comp is not None:
        popytok = int(comp.attempts())
        udachi = sum(1 for h in (getattr(comp, "history", []) or []) if h.get("success"))
    return prognoz(udachi, popytok)


# --- Цель, намерение и память (PREREG-CEL-NAMERENIE-PAMYAT-20270102 §2) ---

def tsel_iz_potrebnosti(potrebnost_otkryta: bool, tema: str, shag: int) -> dict[str, Any] | None:
    """Цель рождается из потребности, открытой собственной неудачной попыткой.

    По образцу ядра DurableIntention (kind, topic, status, plan, result, reason) — форма ядра,
    а не выдуманная. Без открытой потребности цель не возникает.
    """
    if not potrebnost_otkryta:
        return None
    return {
        "id": f"goal-{tema}-{shag}",
        "scope_id": "learning-loop",
        "source_event_id": f"need-{shag}",
        "kind": "topic_research",
        "topic": tema,
        "status": "active",
        "plan": {"шаг_рождения": shag, "основание": "неудачная собственная попытка"},
        "result": None,
        "reason": "потребность открыта собственной неудачной попыткой",
        "источник_формы": "DurableIntention ядра",
    }


def namerenie_tseli(tsel: Mapping[str, Any] | None, shag: int) -> dict[str, Any] | None:
    """Устойчивое намерение довести обучение до результата — по образцу DurableIntention ядра."""
    if tsel is None:
        return None
    return {
        "intention_id": f"int-{tsel['topic']}-{shag}",
        "scope_id": tsel["scope_id"],
        "source_event_id": tsel["source_event_id"],
        "kind": tsel["kind"],
        "topic": tsel["topic"],
        "status": "active",
        "создано_на_шаге": shag,
        "срок_шагов": 45,
        "результат": None,
        "источник_формы": "DurableIntention ядра",
    }


def zakryt_namerenie(namerenie: Mapping[str, Any] | None, uspeh: bool, shag: int) -> dict[str, Any] | None:
    """Намерение закрывается результатом, а не словом."""
    if namerenie is None:
        return None
    itog = dict(namerenie)
    if uspeh:
        itog["status"] = "resolved"
        itog["результат"] = {"исход": "удача", "шаг": shag}
    else:
        itog["status"] = "active"
        itog["результат"] = {"исход": "неудача", "шаг": shag}
    return itog


def vospominanie(sobytie: str, shag: int, ishod: bool, tema: str) -> dict[str, Any]:
    """Воспоминание об опыте с источником и исходом."""
    return {
        "событие": sobytie,
        "шаг": shag,
        "исход": "удача" if ishod else "неудача",
        "тема": tema,
        "источник": "собственный опыт контура",
    }


def pamyat_dobavit(pamyat: list[dict[str, Any]], zapis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Память: добавить запись опыта и вернуть список воспоминаний."""
    itog = list(pamyat)
    itog.append(dict(zapis))
    return itog


# --- Гомеостаз ядра в контуре (PREREG-GOMEOSTAZ-20270102 §2) ---

def konstanty_sna() -> dict[str, Any]:
    """Сверить константы правила сна контура с правилом гомеостаза ядра.

    Правило объявлено в двух местах: learning_loop.py и homeostasis.py ядра. Они сверяются здесь
    между собой, и число расхождений называется, а не подразумевается.
    """
    from . import homeostasis as gm
    from . import learning_loop as ll
    para = [
        ("удержание применённого", getattr(ll, "SLEEP_RESTORE", None), 0.15),
        ("база угасания", getattr(ll, "SLEEP_LOSS_BASE", None), 0.40),
        ("масштаб подтверждений", getattr(ll, "SLEEP_LOSS_CONFIRM_SCALE", None), 1.5),
        ("порог архива", getattr(ll, "ARCHIVE_RETENTION_FLOOR", None),
         gm.EpistemicPriorEngine.ARCHIVE_RETENTION_FLOOR),
    ]
    rashozhdeniya = [dict(параметр=ime, kontur=nashi, yadro=yadro) for ime, nashi, yadro in para
                     if nashi is None or yadro is None or abs(float(nashi) - float(yadro)) > 1e-9]
    return dict(сверено=len(para), расхождений=len(rashozhdeniya), детали=rashozhdeniya,
                константы=dict(контур=dict(restore=getattr(ll, "SLEEP_RESTORE", None),
                                           loss=getattr(ll, "SLEEP_LOSS_BASE", None),
                                           scale=getattr(ll, "SLEEP_LOSS_CONFIRM_SCALE", None),
                                           floor=getattr(ll, "ARCHIVE_RETENTION_FLOOR", None)),
                               ядро=dict(restore=0.15, loss=0.40, scale=1.5,
                                         floor=gm.EpistemicPriorEngine.ARCHIVE_RETENTION_FLOOR)))


def son_cherez_gomeostaz(loop: Any, rem_completed: bool = True) -> dict[str, Any]:
    """Сон контура по правилу гомеостаза ядра.

    Состояние контура (удержание знания по знакам) прогоняется по тем же правилам, что
    EpistemicPriorEngine.consolidate_and_prune ядра: применённое +0.15, неиспользуемое
    × (1 - 0.40/(1 + 1.5 * подтверждений)), ниже порога архива — архив. Вызов самого
    consolidate_and_prune к состоянию контура неприменим (он работает с priors ядра, а не со
    словарём контура), и это объявлено прямо, а не подменено молча.
    """
    from . import homeostasis as gm
    porog = gm.EpistemicPriorEngine.ARCHIVE_RETENTION_FLOOR
    retention = dict(getattr(loop, "retention", {}) or {})
    confirmations = dict(getattr(loop, "confirmations", {}) or {})
    used = set(getattr(loop, "used_since_sleep", set()) or set())
    itog: dict[str, Any] = {"состояние_до": dict(retention), "архив": [], "удержано": {}}
    for key in sorted(retention):
        value = float(retention[key])
        if key in used:
            value = min(1.0, value + 0.15)
        else:
            value *= 1.0 - 0.40 / (1.0 + 1.5 * float(confirmations.get(key, 0)))
        if value < porog:
            itog["архив"].append(key)
        else:
            itog["удержано"][key] = round(value, 8)
    itog["правило_ядра"] = "EpistemicPriorEngine.consolidate_and_prune (применённое +0.15, угасание, порог архива %s)" % porog
    itog["прямой_вызов_неприменим"] = "consolidate_and_prune работает с priors ядра, а не со словарём контура; правило воспроизведено, константы сверены"
    try:
        loop.retention = dict(itog["удержано"])
        loop.used_since_sleep = set()
    except Exception:
        pass
    return itog


def sostoyanie_gomeostaza() -> dict[str, Any]:
    """Прочитать доступное состояние гомеостаза ядра (режим и нейромедиаторы, если доступны)."""
    from . import homeostasis as gm
    svedeniya: dict[str, Any] = {"модуль": "homeostasis"}
    try:
        pool = gm.NeurotransmitterPool()
        svedeniya["нейромедиаторы"] = pool.to_mapping() if hasattr(pool, "to_mapping") else None
        svedeniya["витальность"] = pool.affective_vitality() if hasattr(pool, "affective_vitality") else None
    except Exception as exc:
        svedeniya["нейромедиаторы"] = f"недоступны: {exc}"
    svedeniya["режимы"] = [str(r) for r in getattr(gm, "CognitiveRegime", [])] or None
    return svedeniya


# --- Нейромедиаторы от прожитого (PREREG-NEIROMEDIATORY-OT-PROZHITOGO-20270102 §2) ---

IZMENENIYA_OT_SOBYTIY: dict[str, dict[str, float]] = {
    "неудача_применения": {"DA": -0.10, "NE": 0.10},
    "удачное_применение": {"DA": 0.10, "5HT": 0.05, "OX": 0.05},
    "получено_новое_знание": {"DA": 0.05, "NE": -0.05},
    "запрошено_новое_обучение": {"NE": 0.05, "OX": 0.05},
}


def obnovit_pul(pul: Mapping[str, float], sobytie: str) -> dict[str, Any]:
    """Обновить пул нейромедиаторов ядра по событию контура — правила объявлены до кода."""
    bylo = {k: float(v) for k, v in dict(pul).items()}
    stalo = dict(bylo)
    izmeneniya: dict[str, float] = {}
    for k, delta in IZMENENIYA_OT_SOBYTIY.get(sobytie, {}).items():
        novoe = max(0.0, min(1.0, bylo.get(k, 0.5) + delta))
        izmeneniya[k] = round(novoe - bylo.get(k, 0.5), 8)
        stalo[k] = round(novoe, 8)
    return dict(событие=sobytie, пул_до=bylo, пул_после=stalo, применённые_изменения=izmeneniya,
                правила_объявлены="PREREG-NEIROMEDIATORY-OT-PROZHITOGO-20270102 §2")


def znacheniya_po_umolchaniyu() -> dict[str, float]:
    """Пул нейромедиаторов ядра по умолчанию — из homeostasis.NeurotransmitterPool."""
    from . import homeostasis as gm
    return gm.NeurotransmitterPool().to_mapping()


# --- Порог и сила подкрепления от нейромедиаторов (PREREG-POROG-I-PODKREPLENIE-20270102 §2) ---

VES_POROGA: float = 0.10


def porog_soversheniya(pul: Mapping[str, float]) -> dict[str, Any]:
    """Порог совершения действия сдвигается нейромедиаторами — объявлено до кода.

    Дофамин выше 0.5 снижает порог (действовать легче), ниже повышает. Норадреналин выше 0.35
    повышает порог для apply_skill и снижает для ask_helper. Серотонин ниже 0.25 повышает порог
    для всех действий, кроме паузы. При значениях по умолчанию сдвига нет.
    """
    nt = {str(k).upper(): float(v) for k, v in dict(pul).items()}
    da = nt.get("DA", 0.50); ne = nt.get("NE", 0.20); sht = nt.get("5HT", nt.get("SHT", 0.60))
    bazovyy = 0.5
    sdvigi = {
        "apply_skill": -VES_POROGA * (da - 0.5) + (VES_POROGA * (ne - 0.35) if ne > 0.35 else 0.0),
        "ask_helper": (VES_POROGA * (0.35 - ne) if ne > 0.35 else 0.0),
        "pause": 0.0,
    }
    if sht < 0.25:
        for k in sdvigi:
            if k != "pause":
                sdvigi[k] += VES_POROGA
    porogi = {k: round(max(0.0, min(1.0, bazovyy + v)), 8) for k, v in sdvigi.items()}
    return dict(базовый_порог=bazovyy, пороги=porogi, сдвиги={k: round(v, 8) for k, v in sdvigi.items()},
                нейромедиаторы=dict(DA=da, NE=ne, **{"5HT": sht}), вес=VES_POROGA)


def sila_podkrepleniya(pul: Mapping[str, float]) -> dict[str, Any]:
    """Сила подкрепления от опыта: множитель от 0.5 до 1.5, середина 1.0 — объявлено до кода."""
    nt = {str(k).upper(): float(v) for k, v in dict(pul).items()}
    da = nt.get("DA", 0.50); ne = nt.get("NE", 0.20)
    udacha = 1.0 + 1.0 * max(-0.5, min(0.5, (da - 0.5)))
    neudacha = 1.0 + 1.0 * max(-0.5, min(0.5, (ne - 0.35)))
    return dict(множитель_удачи=round(udacha, 8), множитель_неудачи=round(neudacha, 8),
                середина=1.0, диапазон=(0.5, 1.5),
                нейромедиаторы=dict(DA=da, NE=ne))


# --- Режимы ядра в контуре (PREREG-REZHIMY-I-PRYAMOE-VLIYANIE-20270102 §2) ---

REZHIMY_YADRA: dict[str, dict[str, float]] = {
    "full_agency":     {"порог": 1.0, "предпочтение_паузы": 0.0, "рефлекс": 0.0},
    "economy_focus":   {"порог": 1.0, "предпочтение_паузы": 0.15, "рефлекс": 0.0},
    "biorobot_reflex": {"порог": 1.0, "предпочтение_паузы": 0.0, "рефлекс": 1.0},
    "torpor":          {"порог": 2.0, "предпочтение_паузы": 0.25, "рефлекс": 0.0},
}


def vliyanie_rezhima(rezhim: str) -> dict[str, Any]:
    """Вклад режима ядра в поведение контура — правила объявлены до кода."""
    if rezhim not in REZHIMY_YADRA:
        raise ValueError(f"необъявленный режим: {rezhim!r}")
    pravila = dict(REZHIMY_YADRA[rezhim])
    return dict(режим=rezhim, правила=pravila, источник="homeostasis.CognitiveRegime ядра")


def rezhim_yadra_dlya_kontura() -> dict[str, Any]:
    """Прочитать доступные режимы ядра из homeostasis.CognitiveRegime."""
    from . import homeostasis as gm
    rezhimy = [str(r) for r in getattr(gm, "CognitiveRegime", [])]
    return dict(режимы_ядра=rezhimy, объявленные_правила=sorted(REZHIMY_YADRA))
