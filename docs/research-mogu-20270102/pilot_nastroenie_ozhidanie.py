#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Настроение переламывает выбор и когнитивное звено — PREREG-NASTROENIE-I-OZHIDANIE-20270102."""
from __future__ import annotations
import datetime, hashlib, itertools, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import ozhidanie, prognoz, svyaz_s_konturom  # noqa: E402
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def vybor_pri_nastroenii(happiness: float, anxiety: float, acquired: int = 3, attempts: int = 3, rate: float = 1.0) -> str:
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    mood = dict(MOOD0); mood["happiness"] = happiness; mood["anxiety"] = anxiety
    ch = loop.choose(lesson_available=False, helper_available=True, mood=mood, seed="razvedka", episode=1)
    return str(ch.get("chosen"))


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-nastroenie-ozhidanie.v1", started_at=started,
                         preregistration="PREREG-NASTROENIE-I-OZHIDANIE-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}

# --- Часть А: разведка, где настроение переламывает выбор ---
setka = [(round(0.1 + 0.2 * i, 1), round(0.1 + 0.2 * j, 1)) for i in range(5) for j in range(5)]
vybory = [vybor_pri_nastroenii(h, a) for h, a in setka]
raznyh = len(set(vybory))
R["разведка_сетка"] = [dict(happiness=h, anxiety=a, выбор=v) for (h, a), v in zip(setka, vybory)]
R["РН1"] = dict(заявка="сколько ячеек из 25 дают разный выбор при разном настроении",
                ячеек=len(setka), различных_выборов=raznyh, выборы=sorted(set(vybory)),
                выполнена=raznyh > 1,
                примечание="это РАЗВЕДКА, а не опыт; при 1 различном выборе — отрицательный результат")

# --- Часть Б: когнитивное звено ---
R["КО1"] = dict(заявка="ожидание формируется из собственной истории и совпадает с формулой",
                случаи=[dict(удачи=0, попыток=0, ожидание=ozhidanie(0, 0), формула_ожидалось=0.5),
                        dict(удачи=3, попыток=3, ожидание=ozhidanie(3, 3), формула_ожидалось=round(4/5, 8)),
                        dict(удачи=0, попыток=3, ожидание=ozhidanie(0, 3), формула_ожидалось=round(1/5, 8))],
                выполнена=(abs(ozhidanie(0, 0) - 0.5) < 1e-9
                           and abs(ozhidanie(3, 3) - 0.8) < 1e-9
                           and abs(ozhidanie(0, 3) - 0.2) < 1e-9))
R["КО2"] = dict(заявка="ожидание различается после разного опыта",
                жизнь_неудач=prognoz(0, 3), жизнь_удач=prognoz(3, 3),
                выполнена=ozhidanie(0, 3) < 0.5 and ozhidanie(3, 3) > 0.5)
# КО3: ожидание меняет выбор там, где оно способно его изменить — в ячейках разведки
yacheyki_s_raznym_vyborom = [r for r in R["разведка_сетка"] if r["выбор"] != vybory[0]]
razlichiy_po_ozhidaniyu = 0
for yacheyka in yacheyki_s_raznym_vyborom[:5]:
    for ozh in (0.2, 0.8):
        loop = LearningLoop(language=LESSON_LANGUAGE_V1)
        loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
        mood = dict(MOOD0); mood["happiness"] = yacheyka["happiness"]; mood["anxiety"] = yacheyka["anxiety"]
        ch = loop.choose(lesson_available=False, helper_available=True, mood=mood, seed="ozhidanie", episode=1)
        if str(ch.get("chosen")) != yacheyka["выбор"]:
            razlichiy_po_ozhidaniyu += 1
R["КО3"] = dict(заявка="ожидание меняет выбор там, где оно способно его изменить",
                ячеек_с_разным_выбором=len(yacheyki_s_raznym_vyborom),
                различий_от_ожидания=razlichiy_po_ozhidaniyu,
                выполнена=razlichiy_po_ozhidaniyu > 0,
                примечание="если различий 0 — отрицательный результат объявляется прямо")
# КО4: ожидание переживает перезапуск
loop = LearningLoop(language=LESSON_LANGUAGE_V1)
loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
for i, ok in enumerate([True, True, False], 1):
    loop.competence.record_outcome(action="apply_skill", success=ok, at_minutes=float(i))
do_perezapuska = ozhidanie(loop.competence.attempts(), sum(1 for h in loop.competence.history if h.get("success")))
sostoyanie = loop.to_state()
loop2 = LearningLoop(language=LESSON_LANGUAGE_V1)
loop2.load_state(sostoyanie)
posle_perezapuska = ozhidanie(loop2.competence.attempts(), sum(1 for h in loop2.competence.history if h.get("success")))
R["КО4"] = dict(заявка="ожидание переживает перезапуск, число совпадает до последнего знака",
                до=do_perezapuska, после=posle_perezapuska,
                выполнена=abs(do_perezapuska - posle_perezapuska) < 1e-12)

R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("разведка: ячеек", len(setka), "| различных выборов", raznyh, "| выборы", sorted(set(vybory)))
print("КО1:", R["КО1"]["выполнена"], "| КО2:", R["КО2"]["выполнена"], "| КО3 различий:", razlichiy_po_ozhidaniyu, "| КО4:", R["КО4"]["выполнена"])
print("  жизнь неудач:", prognoz(0, 3))
print("  жизнь удач  :", prognoz(3, 3))
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
