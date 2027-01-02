#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ожидание в оценке вариантов ядра — PREREG-OZHIDANIE-V-VYBORE-20270102."""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.connected_history import initial_fast_state  # noqa: E402
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402
from kristina_brain.learning_situation import LearningSituation, VES_OZHIDANIYA  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def vybor(happiness: float, anxiety: float, expectation: float | None) -> tuple[str, dict]:
    s = LearningSituation(initial_fast_state())
    fs = dict(MOOD0); fs["happiness"] = happiness; fs["anxiety"] = anxiety
    s.fast_state = fs
    t = s.thought_stage(new_material_available=False, has_acquired_skill=True,
                        helper_available=True, acquired_count=3, expectation=expectation)
    dec = s.decide(t["options"], seed="ov", episode=1)
    return str(dec["chosen"]), t


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-ozhidanie-v-vybore.v1", started_at=started,
                         preregistration="PREREG-OZHIDANIE-V-VYBORE-20270102.md",
                         вес_объявлен=VES_OZHIDANIYA,
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}

# сетка разведки РН1
setka = [(round(0.1 + 0.2 * i, 1), round(0.1 + 0.2 * j, 1)) for i in range(5) for j in range(5)]
# ОВ1: ожидание доходит до выбора
v0, t0 = vybor(0.5, 0.5, 0.2)
R["ОВ1"] = dict(заявка="ожидание доходит до выбора и видно в оценке вариантов",
                переданное_ожидание=t0.get("expectation"), вес=t0.get("expectation_weight"),
                выбранное_действие=v0,
                выполнена=t0.get("expectation") == 0.2 and t0.get("expectation_weight") == VES_OZHIDANIYA)

# ОВ2: ожидание меняет выбор там, где способно
razlichiya = 0; primery = []
for h, a in setka:
    v02, _ = vybor(h, a, 0.2)
    v08, _ = vybor(h, a, 0.8)
    if v02 != v08:
        razlichiya += 1
        primery.append(dict(happiness=h, anxiety=a, pri_0_2=v02, pri_0_8=v08))
R["ОВ2"] = dict(заявка="ожидание меняет выбор там, где способно",
                ячеек=len(setka), различий=razlichiya, примеры=primery[:5],
                выполнена=razlichiya > 0)

# ОВ3: направление объявленное
v_low, t_low = vybor(0.5, 0.5, 0.2)
v_high, t_high = vybor(0.5, 0.5, 0.8)
b_low = {o["kind"]: o["benefit"] for o in t_low["options"] if o["kind"] in ("apply_skill", "ask_helper")}
b_high = {o["kind"]: o["benefit"] for o in t_high["options"] if o["kind"] in ("apply_skill", "ask_helper")}
R["ОВ3"] = dict(заявка="при ожидании 0.2 выбор смещается к ask_helper, при 0.8 к apply_skill",
                vygody_pri_0_2=b_low, vygody_pri_0_8=b_high,
                vybrano_pri_0_2=v_low, vybrano_pri_0_8=v_high,
                выполнена=(b_high["apply_skill"] > b_low["apply_skill"] and b_high["ask_helper"] < b_low["ask_helper"]))

# ОВ4: при ожидании 0.5 поведение прежнее
v_none, _ = vybor(0.5, 0.5, None)
v_half, _ = vybor(0.5, 0.5, 0.5)
R["ОВ4"] = dict(заявка="при ожидании 0.5 поведение совпадает с выбором без ожидания",
                bez_ozhidaniya=v_none, pri_0_5=v_half, выполнена=v_none == v_half)

R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("ОВ1:", R["ОВ1"]["выполнена"], "| ОВ2 различий:", razlichiya, "из", len(setka), "| ОВ3:", R["ОВ3"]["выполнена"], "| ОВ4:", R["ОВ4"]["выполнена"])
print("  выгоды при 0.2:", b_low, "| выбрано:", v_low)
print("  выгоды при 0.8:", b_high, "| выбрано:", v_high)
print("  без ожидания выбрано:", v_none, "| при 0.5 выбрано:", v_half)
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
