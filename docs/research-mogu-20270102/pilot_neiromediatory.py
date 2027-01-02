#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Нейромедиаторная модель в контуре — PREREG-NEIROMEDIATORY-20270102."""
from __future__ import annotations
import datetime, hashlib, itertools, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.connected_history import initial_fast_state  # noqa: E402
from kristina_brain.homeostasis import NeurotransmitterPool  # noqa: E402
from kristina_brain.learning_situation import LearningSituation, VES_NEIROMEDIATORA  # noqa: E402

DEFAULTS = {"DA": 0.50, "NE": 0.20, "5HT": 0.60, "OX": 0.50, "GABA": 0.30}


def vybor(nt: dict[str, float] | None, happiness: float = 0.5, anxiety: float = 0.5) -> tuple[str, dict]:
    s = LearningSituation(initial_fast_state())
    fs = {k: 0.5 for k in ("curiosity", "energy", "anxiety", "happiness", "loneliness", "creativity", "irritation")}
    fs["happiness"] = happiness; fs["anxiety"] = anxiety
    s.fast_state = fs
    t = s.thought_stage(new_material_available=False, has_acquired_skill=True,
                        helper_available=True, acquired_count=3, neurotransmitters=nt)
    dec = s.decide(t["options"], seed="nm", episode=1)
    return str(dec["chosen"]), t


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-neiromediatory.v1", started_at=started,
                         preregistration="PREREG-NEIROMEDIATORY-20270102.md",
                         вес_объявлен=VES_NEIROMEDIATORA,
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}

pool = NeurotransmitterPool()
znacheniya = pool.to_mapping()
R["нейромедиаторы_ядра"] = znacheniya
R["витальность_ядра"] = pool.affective_vitality()

# НМ1: нейромедиаторы подключены, вклады названы
v0, t0 = vybor(znacheniya)
R["НМ1"] = dict(заявка="нейромедиаторы подключены к выбору, вклады названы",
                нейромедиаторы_ядра=znacheniya, в_журнале=t0.get("neurotransmitters"),
                вес=t0.get("neurotransmitter_weight"), выбранное=v0,
                выполнена=t0.get("neurotransmitters") is not None and t0.get("neurotransmitter_weight") == VES_NEIROMEDIATORA)

# НМ2: сетка, где нейромедиаторы меняют выбор
setka = []
for da, ne, sht, ox, gaba in [(0.2,0.2,0.6,0.5,0.3),(0.8,0.2,0.6,0.5,0.3),(0.5,0.1,0.6,0.5,0.3),
                              (0.5,0.5,0.6,0.5,0.3),(0.5,0.2,0.2,0.5,0.3),(0.5,0.2,0.6,0.2,0.3),
                              (0.5,0.2,0.6,0.8,0.3),(0.5,0.2,0.6,0.5,0.1),(0.5,0.2,0.6,0.5,0.5)]:
    nt = {"DA": da, "NE": ne, "5HT": sht, "OX": ox, "GABA": gaba}
    v, t = vybor(nt)
    setka.append(dict(nt=nt, выбор=v, выгоды={o["kind"]: o["benefit"] for o in t["options"] if o["kind"] in ("apply_skill","ask_helper","pause")}))
vybory = [r["выбор"] for r in setka]
R["сетка"] = setka
R["НМ2"] = dict(заявка="нейромедиаторы меняют выбор там, где способны",
                ячеек=len(setka), различных_выборов=len(set(vybory)), выборы=sorted(set(vybory)),
                выполнена=len(set(vybory)) > 1)

# НМ3: направление объявленное
nizkiy_sht = vybor({"DA":0.5,"NE":0.2,"5HT":0.2,"OX":0.5,"GABA":0.5})[0]
vysokiy_ox = vybor({"DA":0.5,"NE":0.2,"5HT":0.6,"OX":0.8,"GABA":0.3})[0]
vysokiy_da = vybor({"DA":0.8,"NE":0.2,"5HT":0.6,"OX":0.5,"GABA":0.3})[0]
R["НМ3"] = dict(заявка="направление объявленное: низкий 5HT и высокий GABA к pause, высокий OX к ask_helper, высокий DA к apply_skill",
                при_низком_5HT_и_высоком_GABA=nizkiy_sht, при_высоком_OX=vysokiy_ox, при_высоком_DA=vysokiy_da,
                выполнена=(nizkiy_sht == "pause" and vysokiy_ox == "ask_helper" and vysokiy_da == "apply_skill"))

# НМ4: при значениях по умолчанию поведение прежнее
v_none, _ = vybor(None)
v_def, _ = vybor(DEFAULTS)
R["НМ4"] = dict(заявка="при значениях по умолчанию поведение прежнее до последнего знака",
                без_нейромедиаторов=v_none, по_умолчанию=v_def, выполнена=v_none == v_def)

R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("нейромедиаторы ядра:", znacheniya, "| витальность:", round(pool.affective_vitality(), 4))
print("НМ1:", R["НМ1"]["выполнена"], "| НМ2: различных выборов", len(set(vybory)), "из", len(setka), "| выборы", sorted(set(vybory)))
print("НМ3:", R["НМ3"]["выполнена"], "| низкий 5HT+высокий GABA:", nizkiy_sht, "| высокий OX:", vysokiy_ox, "| высокий DA:", vysokiy_da)
print("НМ4:", R["НМ4"]["выполнена"], "| без нейромедиаторов:", v_none, "| по умолчанию:", v_def)
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
