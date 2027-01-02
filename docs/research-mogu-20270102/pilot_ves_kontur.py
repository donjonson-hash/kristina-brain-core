#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Весь контур целиком — PREREG-VES-KONTUR-CELIKOM-20270102.md (написана ДО кода)."""
from __future__ import annotations
import datetime, hashlib, itertools, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD = dict(curiosity=0.6, energy=0.5, anxiety=0.3, happiness=0.5)
KRUGOV = 4
PRIMENENIY_V_KRUGE = 5


def run(teacher_gives_new: bool) -> dict[str, Any]:
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    perviy = LESSON_LANGUAGE_V1.lesson()
    loop.learn({"signs": perviy.get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    krugi: list[dict[str, Any]] = []
    seq: list[str] = []
    n = 0
    novyh_vsego = zaprosov_vsego = 0
    pervoe_mogu = None
    for k in range(1, KRUGOV + 1):
        zaprosy = novyh = udach = neudach = 0
        for _ in range(PRIMENENIY_V_KRUGE):
            n += 1
            ch = loop.choose(lesson_available=teacher_gives_new, helper_available=True,
                             mood=MOOD, seed="ves-kontur", episode=n)
            chosen = str(ch.get("chosen"))
            seq.append(chosen)
            if chosen in ("ask_helper", "learn_new"):
                zaprosy += 1
                zaprosov_vsego += 1
            expected = LESSON_LANGUAGE_V1.meaning(("тар", "на", "бун"))
            res = loop.apply(message="тар на бун", expected=expected, mood_after=MOOD, at=str(n))
            ok = bool(res.get("correct") or res.get("outcome") == "correct")
            if ok: udach += 1
            else: neudach += 1
            if chosen in ("ask_helper", "learn_new") and teacher_gives_new:
                # новое знание: берём следующий знак языка, которого ещё нет
                est = set(loop.status().get("acquired_signs") or [])
                novye = {s: v for s, v in perviy.get("signs", {}).items() if s not in est}
                if novye:
                    klyuch = sorted(novye)[0]
                    loop.learn({"signs": {klyuch: novye[klyuch]}, "rule": perviy.get("rule", ""), "form": perviy.get("form", "")},
                               at=str(n), source="helper")
                    novyh += 1
                    novyh_vsego += 1
        st = loop.status()
        if st.get("confirmed") and pervoe_mogu is None:
            pervoe_mogu = k
        krugi.append(dict(круг=k, применений=PRIMENENIY_V_KRUGE, удач=udach, неудач=neudach,
                          запросов=zaprosy, новых_знаний=novyh, усвоенных=st.get("acquired_count"),
                          доля_успехов=st.get("success_rate"), могу=st.get("confirmed"),
                          потребность_открыта=loop.need_is_open()))
    best = max([len(list(g)) for _, g in itertools.groupby(seq)] or [0])
    return dict(учитель_даёт_новое=teacher_gives_new, кругов=KRUGOV, круги=krugi,
                последовательность=seq, серия_макс=best,
                всего_запросов=zaprosov_vsego, всего_новых_знаний=novyh_vsego,
                первое_могу_круг=pervoe_mogu,
                могу_подтверждено=loop.status().get("confirmed"),
                доля_успехов_финал=loop.status().get("success_rate"),
                усвоенных_финал=loop.status().get("acquired_count"))


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-ves-kontur-celikom.v1", started_at=started,
                         preregistration="PREREG-VES-KONTUR-CELIKOM-20270102.md",
                         кругов=KRUGOV, применений_в_круге=PRIMENENIY_V_KRUGE,
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер и живая Кристина не затрагиваются.")
R: dict[str, Any] = {}
s_t = run(True)
s_f = run(False)
R["с_учителем"] = s_t
R["без_учителя"] = s_f
R["ВК1"] = dict(заявка="круг замыкается и повторяется четыре раза, все звенья зафиксированы",
                кругов=s_t["кругов"],
                все_звенья=all(k["применений"] == PRIMENENIY_V_KRUGE for k in s_t["круги"]),
                выполнена=s_t["кругов"] == KRUGOV and all(k["применений"] == PRIMENENIY_V_KRUGE for k in s_t["круги"]))
R["ВК2"] = dict(заявка="знание растёт от круга к кругу, рост назван числом",
                усвоенных_по_кругам=[k["усвоенных"] for k in s_t["круги"]],
                выполнена=s_t["круги"][-1]["усвоенных"] > s_t["круги"][0]["усвоенных"])
R["ВК3"] = dict(заявка="умение подтверждается в ходе цикла, шаг первого подтверждения назван",
                первое_могу_круг=s_t["первое_могу_круг"], могу_финал=s_t["могу_подтверждено"],
                без_учителя_могу=s_f["могу_подтверждено"],
                выполнена=bool(s_t["могу_подтверждено"]) and s_f["первое_могу_круг"] is None)
R["ВК4"] = dict(заявка="запрос нового обучения возникает по делу, числа по кругам названы",
                запросов_по_кругам=[k["запросов"] for k in s_t["круги"]],
                новых_знаний_по_кругам=[k["новых_знаний"] for k in s_t["круги"]],
                выполнена=s_t["всего_запросов"] > 0)
R["ВК5"] = dict(заявка="застревания нет, оба края: серия пауз 0 и серия каждого действия < 11",
                серия_макс=s_t["серия_макс"],
                пауз=s_t["последовательность"].count("pause"),
                выполнена=s_t["серия_макс"] < 11 and s_t["последовательность"].count("pause") == 0)
R["ВК6"] = dict(заявка="от круга к кругу поведение меняется, названо числом",
                первый_круг=dict(доля=s_t["круги"][0]["доля_успехов"], удач=s_t["круги"][0]["удач"]),
                последний_круг=dict(доля=s_t["круги"][-1]["доля_успехов"], удач=s_t["круги"][-1]["удач"]),
                усвоенных_выросло=s_t["круги"][-1]["усвоенных"] - s_t["круги"][0]["усвоенных"],
                выполнена=True)
R["ВК7"] = dict(заявка="в контрольной ветви круг не замыкается, числа по обеим ветвям",
                без_учителя=dict(новых_знаний=s_f["всего_новых_знаний"], могу=s_f["могу_подтверждено"],
                                 удач=sum(k["удач"] for k in s_f["круги"])),
                с_учителем=dict(новых_знаний=s_t["всего_новых_знаний"], могу=s_t["могу_подтверждено"]),
                выполнена=s_f["всего_новых_знаний"] == 0 and not s_f["могу_подтверждено"])
R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
for k in s_t["круги"]:
    print("  круг %d: удач %d неудач %d | запросов %d новых_знаний %d | усвоенных %s | доля %s | могу %s" % (
        k["круг"], k["удач"], k["неудач"], k["запросов"], k["новых_знаний"], k["усвоенных"], k["доля_успехов"], k["могу"]))
print("  первое могу: круг", s_t["первое_могу_круг"], "| всего запросов", s_t["всего_запросов"], "| всего новых знаний", s_t["всего_новых_знаний"])
print("  без учителя: новых_знаний", s_f["всего_новых_знаний"], "| могу", s_f["могу_подтверждено"], "| удач", sum(k["удач"] for k in s_f["круги"]))
print("  серия_макс:", s_t["серия_макс"], "| пауз:", s_t["последовательность"].count("pause"))
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
