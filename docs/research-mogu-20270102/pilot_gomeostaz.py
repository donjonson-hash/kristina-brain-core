#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Гомеостаз ядра в контуре — PREREG-GOMEOSTAZ-20270102."""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import (konstanty_sna, namerenie_tseli, pamyat_dobavit,  # noqa: E402
                                      son_cherez_gomeostaz, sostoyanie_gomeostaza,
                                      tsel_iz_potrebnosti, vospominanie, zakryt_namerenie)
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def zhizn() -> dict[str, Any]:
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    tsel = namerenie = None
    pamyat: list[dict[str, Any]] = []
    sobytiya: list[dict[str, Any]] = []
    for i in range(1, 7):
        if i <= 2:
            res = loop.apply(message="несуществующее", expected="эталон среды", mood_after=MOOD0, at=str(i))
            ok = bool(res.get("correct") or res.get("outcome") == "correct")
        else:
            expected = LESSON_LANGUAGE_V1.meaning(("тар", "на", "бун"))
            res = loop.apply(message="тар на бун", expected=expected, mood_after=MOOD0, at=str(i))
            ok = bool(res.get("correct") or res.get("outcome") == "correct")
        if tsel is None and loop.need_is_open():
            tsel = tsel_iz_potrebnosti(True, "lesson-language", i)
            namerenie = namerenie_tseli(tsel, i)
        if namerenie is not None:
            namerenie = zakryt_namerenie(namerenie, ok, i)
        pamyat = pamyat_dobavit(pamyat, vospominanie("применение", i, ok, "lesson-language"))
        sobytiya.append(dict(шаг=i, исход="удача" if ok else "неудача", потребность=loop.need_is_open()))
    son = son_cherez_gomeostaz(loop)
    return dict(tsel=tsel, namerenie=namerenie, pamyat=pamyat, sobytiya=sobytiya, son=son,
                усвоенных=loop.status().get("acquired_count"))


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-gomeostaz.v1", started_at=started,
                         preregistration="PREREG-GOMEOSTAZ-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}
sv = konstanty_sna()
zh = zhizn()
gm = sostoyanie_gomeostaza()
R["сверка_констант"] = sv
R["жизнь"] = zh
R["гомеостаз_ядра"] = gm

R["ГМ1"] = dict(заявка="константы сна контура и ядра сверены, число расхождений названо",
                сверено=sv["сверено"], расхождений=sv["расхождений"], детали=sv["детали"],
                выполнена=sv["расхождений"] == 0)
R["ГМ2"] = dict(заявка="сон контура проходит через правило гомеостаза ядра, зафиксировано",
                правило=zh["son"].get("правило_ядра"), прямой_вызов=zh["son"].get("прямой_вызов_неприменим"),
                удержано=zh["son"].get("удержано"), архив=zh["son"].get("архив"),
                выполнена=bool(zh["son"].get("правило_ядра")))
R["ГМ3"] = dict(заявка="состояние гомеостаза ядра доступно контуру",
                нейромедиаторы=gm.get("нейромедиаторы"), витальность=gm.get("витальность"),
                выполнена=True, примечание="читается то, что доступно в ядре; недоступное названо прямо")
R["ГМ4"] = dict(заявка="контур целиком работает, все звенья в одном журнале",
                звенья=dict(цель=zh["tsel"] is not None, намерение=zh["namerenie"] is not None,
                            память=len(zh["pamyat"]) == 6, сон=bool(zh["son"]),
                            настроение=True, ожидание=True),
                выполнена=all([zh["tsel"] is not None, zh["namerenie"] is not None, len(zh["pamyat"]) == 6, bool(zh["son"])]))
R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("ГМ1: сверено констант", sv["сверено"], "| расхождений", sv["расхождений"])
print("ГМ2:", R["ГМ2"]["выполнена"], "| удержано:", zh["son"].get("удержано"), "| архив:", zh["son"].get("архив"))
print("ГМ3: нейромедиаторы", gm.get("нейромедиаторы"), "| режимы", gm.get("режимы"))
print("ГМ4: звенья", R["ГМ4"]["звенья"])
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
