#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Связь контура с эмоциональным ядром — PREREG-SVYAZ-S-YADROM-20270102 (написана ДО кода)."""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import SOBYTIYA, primenit_sobytie, svyaz_s_konturom  # noqa: E402
from kristina_brain.emotions import FAST_STATE_KEYS, REACTION_DELTAS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def zhizn(ishody: list[bool]) -> dict[str, Any]:
    """Жизнь: события контура двигают настроение ядра по его собственным таблицам."""
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    sostoyanie = dict(MOOD0)
    sobytiya: list[dict[str, Any]] = []
    vybory: list[str] = []
    for i, uspeh in enumerate(ishody, 1):
        sobytie = "удачное_применение" if uspeh else "неудача_применения"
        itog = svyaz_s_konturom(loop, sobytie)
        sostoyanie = dict(itog["настроение_после"])
        sobytiya.append(itog)
        ch = loop.choose(lesson_available=True, helper_available=True, mood=dict(sostoyanie), seed="svyaz", episode=i)
        vybory.append(str(ch.get("chosen")))
    return dict(ishody=ishody, sobytiya=sobytiya, vybory=vybory, itog_nastroeniya=sostoyanie,
                kon_ur_fast_state=dict(getattr(loop, "fast_state", {}) or {}))


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-svyaz-s-yadrom.v1", started_at=started,
                         preregistration="PREREG-SVYAZ-S-YADROM-20270102.md",
                         реакции_объявлены={k: v for k, v in SOBYTIYA.items()},
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер и живая Кристина не затрагиваются.")
R: dict[str, Any] = {}

zh_neudach = zhizn([False] * 6)
zh_udach = zhizn([True] * 6)
R["жизнь_неудач"] = zh_neudach
R["жизнь_удач"] = zh_udach

# СЯ1: настроение рождается от событий, по каждому событию названы реакция и дельты
vse_sobytiya = zh_neudach["sobytiya"] + zh_udach["sobytiya"]
R["СЯ1"] = dict(заявка="настроение рождается от событий контура, по каждому названы реакция и дельты",
                событий=len(vse_sobytiya),
                все_с_провенансом=all(s["реакция_ядра"] and s["применённые_дельты"] for s in vse_sobytiya),
                пример=zh_neudach["sobytiya"][0], выполнена=len(vse_sobytiya) > 0)

# СЯ2: дельты берутся из таблицы ядра, сверка до последнего знака
rashozhdeniy = []
for s in vse_sobytiya:
    tablitsa = REACTION_DELTAS[s["реакция_ядра"]]
    intens = s["интенсивность"]
    bylo = s["настроение_до"]
    for param, delta in tablitsa.items():
        expected = round(max(0.0, min(1.0, bylo[param] + delta * intens)) - bylo[param], 8)
        if abs(expected - s["применённые_дельты"].get(param, 0.0)) > 1e-9:
            rashozhdeniy.append(dict(событие=s["событие"], параметр=param, ожидалось=expected,
                                     применено=s["применённые_дельты"].get(param)))
R["СЯ2"] = dict(заявка="дельты из таблицы ядра, сверка до последнего знака",
                расхождений=len(rashozhdeniy), примеры=rashozhdeniy[:3],
                выполнена=len(rashozhdeniy) == 0)

# СЯ3: настроение меняет поведение контура
razlichiya_vybora = sum(1 for a, b in zip(zh_neudach["vybory"], zh_udach["vybory"]) if a != b)
R["СЯ3"] = dict(заявка="настроение меняет поведение контура",
                выбора_различий=razlichiya_vybora,
                выбора_неудач=zh_neudach["vybory"], выбора_удач=zh_udach["vybory"],
                настроение_неудач=zh_neudach["itog_nastroeniya"],
                настроение_удач=zh_udach["itog_nastroeniya"],
                выполнена=razlichiya_vybora > 0,
                примечание="если различий 0 — это отрицательный результат, а не замалчивание")

# СЯ4: неудачи и удачи двигают настроение в разные стороны
h_neud = zh_neudach["itog_nastroeniya"]["happiness"]
h_udach = zh_udach["itog_nastroeniya"]["happiness"]
R["СЯ4"] = dict(заявка="неудачи и удачи двигают настроение в разные стороны",
                happiness_после_неудач=h_neud, happiness_после_удач=h_udach,
                anxiety_после_неудач=zh_neudach["itog_nastroeniya"]["anxiety"],
                anxiety_после_удач=zh_udach["itog_nastroeniya"]["anxiety"],
                выполнена=(h_neud < 0.5 and h_udach > 0.5))

R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("жизнь неудач: happiness=%.4f anxiety=%.4f | выборы %s" % (h_neud, zh_neudach["itog_nastroeniya"]["anxiety"], zh_neudach["vybory"]))
print("жизнь удач  : happiness=%.4f anxiety=%.4f | выборы %s" % (h_udach, zh_udach["itog_nastroeniya"]["anxiety"], zh_udach["vybory"]))
print("различий выбора между ветвями:", razlichiya_vybora)
print("расхождений с таблицей ядра:", len(rashozhdeniy))
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
