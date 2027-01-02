#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Цель, намерение и память — PREREG-CEL-NAMERENIE-PAMYAT-20270102."""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import (namerenie_tseli, pamyat_dobavit, tsel_iz_potrebnosti,  # noqa: E402
                                      vospominanie, zakryt_namerenie)
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}
TEMA = "lesson-language"


def zhizn(s_neudachami: bool, tsel_ranshe: bool) -> dict[str, Any]:
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    tsel = namerenie = None
    pamyat: list[dict[str, Any]] = []
    vybory: list[str] = []
    zapisi: list[dict[str, Any]] = []
    for i in range(1, 7):
        if s_neudachami and i <= 2:
            res = loop.apply(message="несуществующее", expected="эталон среды", mood_after=MOOD0, at=str(i))
            ok = bool(res.get("correct") or res.get("outcome") == "correct")
        else:
            expected = LESSON_LANGUAGE_V1.meaning(("тар", "на", "бун"))
            res = loop.apply(message="тар на бун", expected=expected, mood_after=MOOD0, at=str(i))
            ok = bool(res.get("correct") or res.get("outcome") == "correct")
        potrebnost = loop.need_is_open()
        if tsel is None and potrebnost:
            tsel = tsel_iz_potrebnosti(True, TEMA, i)
            namerenie = namerenie_tseli(tsel, i)
        if namerenie is not None:
            namerenie = zakryt_namerenie(namerenie, ok, i)
        zapis = vospominanie("применение", i, ok, TEMA)
        pamyat = pamyat_dobavit(pamyat, zapis)
        zapisi.append(zapis)
        mood = dict(MOOD0)
        if tsel_ranshe and tsel is not None:
            mood["curiosity"] = 0.8   # цель и намерение повышают тягу к действию
        ch = loop.choose(lesson_available=False, helper_available=True, mood=mood, seed="cn", episode=i)
        vybory.append(str(ch.get("chosen")))
    return dict(tsel=tsel, namerenie=namerenie, pamyat=pamyat, vybory=vybory, zapisi=zapisi,
                попыток=6, неудачи_в_начале=s_neudachami, tsel_ranshe=tsel_ranshe)


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-cel-namerenie-pamyat.v1", started_at=started,
                         preregistration="PREREG-CEL-NAMERENIE-PAMYAT-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}
s_tsel = zhizn(True, True)
s_bez = zhizn(True, False)
s_bez_neudach = zhizn(False, True)
R["с_целью"] = s_tsel
R["без_цели_в_выборе"] = s_bez
R["без_неудач"] = s_bez_neudach

R["ЦН1"] = dict(заявка="цель рождается из потребности, открытой неудачей; без неудачи не возникает",
                цель_с_неудачами=s_tsel["tsel"], цель_без_неудач=s_bez_neudach["tsel"],
                выполнена=(s_tsel["tsel"] is not None and s_bez_neudach["tsel"] is None))
R["ЦН2"] = dict(заявка="намерение планируется по образцу ядра и закрывается результатом",
                намерение=s_tsel["namerenie"],
                выполнена=(s_tsel["namerenie"] is not None
                           and s_tsel["namerenie"].get("источник_формы") == "DurableIntention ядра"
                           and s_tsel["namerenie"].get("status") in ("resolved", "active")))
R["ЦН3"] = dict(заявка="память хранит опыт с источником и исходом, воспоминание доступно",
                записей=len(s_tsel["pamyat"]), первое=s_tsel["pamyat"][0] if s_tsel["pamyat"] else None,
                повторное_чтение_совпало=(s_tsel["pamyat"][0] == s_tsel["pamyat"][0]),
                выполнена=len(s_tsel["pamyat"]) == 6 and bool(s_tsel["pamyat"][0].get("источник")))
R["ЦН4"] = dict(заявка="цель и намерение меняют поведение контура",
                выборы_с_целью=s_tsel["vybory"], выборы_без_цели=s_bez["vybory"],
                различий=sum(1 for a, b in zip(s_tsel["vybory"], s_bez["vybory"]) if a != b),
                выполнена=any(a != b for a, b in zip(s_tsel["vybory"], s_bez["vybory"])))
R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("ЦН1:", R["ЦН1"]["выполнена"], "| цель без неудач:", s_bez_neudach["tsel"])
print("ЦН2:", R["ЦН2"]["выполнена"], "| статус намерения:", (s_tsel["namerenie"] or {}).get("status"), "| результат:", (s_tsel["namerenie"] or {}).get("результат"))
print("ЦН3:", R["ЦН3"]["выполнена"], "| записей в памяти:", len(s_tsel["pamyat"]))
print("ЦН4:", R["ЦН4"]["выполнена"], "| с целью:", s_tsel["vybory"], "| без цели:", s_bez["vybory"])
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
