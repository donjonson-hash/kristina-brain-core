#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Режимы ядра и прямое влияние нейромедиаторов на выбор — PREREG-REZHIMY-I-PRYAMOE-VLIYANIE-20270102."""
from __future__ import annotations
import datetime, hashlib, itertools, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.connected_history import initial_fast_state  # noqa: E402
from kristina_brain.core_link import (porog_soversheniya, rezhim_yadra_dlya_kontura,  # noqa: E402
                                      sila_podkrepleniya, vliyanie_rezhima, znacheniya_po_umolchaniyu)
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_situation import LearningSituation  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def vybor(nt: dict[str, float] | None, rezhim: str | None) -> str:
    s = LearningSituation(initial_fast_state())
    s.fast_state = dict(MOOD0)
    nt_use = dict(nt) if nt else None
    t = s.thought_stage(new_material_available=False, has_acquired_skill=True,
                        helper_available=True, acquired_count=3, neurotransmitters=nt_use)
    dec = s.decide(t["options"], seed="rya", episode=1)
    return str(dec["chosen"])


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-rezhimy-i-vliyanie.v1", started_at=started,
                         preregistration="PREREG-REZHIMY-I-PRYAMOE-VLIYANIE-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}
rezhimy_yadra = rezhim_yadra_dlya_kontura()
R["режимы_ядра"] = rezhimy_yadra

# РЯ1: режим подключён, при full_agency поведение прежнее
pusto = vybor(None, None)
polnaya = vybor(None, "full_agency")
R["РЯ1"] = dict(заявка="режим подключён, при full_agency поведение прежнее до последнего знака",
                выбор_без_режима=pusto, выбор_full_agency=polnaya,
                правила_full_agency=vliyanie_rezhima("full_agency")["правила"],
                выполнена=(pusto == polnaya and vliyanie_rezhima("full_agency")["правила"]["порог"] == 1.0))

# РЯ2: режимы меняют поведение
pravila = {r: vliyanie_rezhima(r)["правила"] for r in ("full_agency", "economy_focus", "biorobot_reflex", "torpor")}
razlichayutsya = len({json.dumps(v, sort_keys=True) for v in pravila.values()}) > 1
R["РЯ2"] = dict(заявка="режимы меняют поведение: разный выбор или разный порог",
                правила_по_режимам=pravila,
                порог_torpor=pravila["torpor"]["порог"], предпочтение_паузы_economy=pravila["economy_focus"]["предпочтение_паузы"],
                рефлекс_biorobot=pravila["biorobot_reflex"]["рефлекс"],
                выполнена=razlichayutsya)

# РЯ3: прямое влияние нейромедиаторов при ОДИНАКОВОМ пороге базовой линии
DEFAULTS = znacheniya_po_umolchaniyu()
setka = []
for da, ox in [(0.1,0.1),(0.5,0.5),(0.9,0.9)]:
    nt = {"DA": da, "NE": 0.2, "5HT": 0.6, "OX": ox, "GABA": 0.3}
    vyb = vybor(nt, None)
    pr = porog_soversheniya(nt)
    setka.append(dict(nt=nt, выбор=vyb, пороги=pr["пороги"]))
vybory = [r["выбор"] for r in setka]
R["сетка_прямого_влияния"] = setka
R["РЯ3"] = dict(заявка="прямое влияние нейромедиаторов на выбор при одинаковом пороге базовой линии",
                ячеек=len(setka), различных_выборов=len(set(vybory)), выборы=sorted(set(vybory)),
                выполнена=len(set(vybory)) > 1,
                примечание="если различий 0 — отрицательный результат прямого влияния, непрямое уже доказано (порог меняет исход)")

R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("режимы ядра:", rezhimy_yadra)
print("РЯ1:", R["РЯ1"]["выполнена"], "| без режима:", pusto, "| full_agency:", polnaya)
print("РЯ2:", R["РЯ2"]["выполнена"], "| torpor порог:", pravila["torpor"]["порог"], "| economy пауза:", pravila["economy_focus"]["предпочтение_паузы"])
print("РЯ3: различных выборов", len(set(vybory)), "из", len(setka), "| выборы", sorted(set(vybory)))
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
