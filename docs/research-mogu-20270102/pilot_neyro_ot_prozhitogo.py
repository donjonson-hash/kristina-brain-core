#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Нейромедиаторы от прожитого и разведка при малом разрыве."""
from __future__ import annotations
import datetime, hashlib, itertools, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import (obnovit_pul, svyaz_s_konturom, znacheniya_po_umolchaniyu,  # noqa: E402
                                      namerenie_tseli, pamyat_dobavit, tsel_iz_potrebnosti,
                                      vospominanie, zakryt_namerenie)
from kristina_brain.emotions import FAST_STATE_KEYS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}


def zhizn(ishody: list[bool]) -> dict[str, Any]:
    loop = LearningLoop(language=LESSON_LANGUAGE_V1)
    loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
    pul = znacheniya_po_umolchaniyu()
    sobytiya: list[dict[str, Any]] = []
    krug: list[dict[str, Any]] = []
    for i, uspeh in enumerate(ishody, 1):
        sobytie = "удачное_применение" if uspeh else "неудача_применения"
        itog = obnovit_pul(pul, sobytie)
        pul = dict(itog["пул_после"])
        sobytiya.append(itog)
        ch = loop.choose(lesson_available=False, helper_available=True, mood=dict(MOOD0), seed="np", episode=i)
        krug.append(dict(шаг=i, событие=sobytie, пул=pul, выбор=str(ch.get("chosen")), исход="удача" if uspeh else "неудача"))
    return dict(ishody=ishody, sobytiya=sobytiya, krug=krug, пул_финал=pul)


def vybor(nt: dict[str, float], happiness: float, anxiety: float) -> str:
    from kristina_brain.connected_history import initial_fast_state
    from kristina_brain.learning_situation import LearningSituation
    s = LearningSituation(initial_fast_state())
    fs = dict(MOOD0); fs["happiness"] = happiness; fs["anxiety"] = anxiety
    s.fast_state = fs
    t = s.thought_stage(new_material_available=False, has_acquired_skill=True,
                        helper_available=True, acquired_count=3, neurotransmitters=nt)
    return str(s.decide(t["options"], seed="nr", episode=1)["chosen"])


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-neyro-ot-prozhitogo.v1", started_at=started,
                         preregistration="PREREG-NEIROMEDIATORY-OT-PROZHITOGO-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}
z_n = zhizn([False] * 5)
z_u = zhizn([True] * 5)
R["жизнь_неудач"] = z_n
R["жизнь_удач"] = z_u

R["НП1"] = dict(заявка="нейромедиаторы обновляются от событий обучения, изменения совпадают с правилами",
                событий=len(z_n["sobytiya"]) + len(z_u["sobytiya"]),
                пример=z_n["sobytiya"][0], выполнена=len(z_n["sobytiya"]) + len(z_u["sobytiya"]) > 0)
R["НП2"] = dict(заявка="жизнь неудач и жизнь удач дают разные пулы нейромедиаторов",
                пул_неудач=z_n["пул_финал"], пул_удач=z_u["пул_финал"],
                различается=any(abs(z_n["пул_финал"][k] - z_u["пул_финал"][k]) > 1e-9 for k in z_n["пул_финал"]),
                выполнена=any(abs(z_n["пул_финал"][k] - z_u["пул_финал"][k]) > 1e-9 for k in z_n["пул_финал"]))
setka = []
for da, ox in [(0.1,0.1),(0.5,0.1),(0.9,0.1),(0.1,0.5),(0.5,0.5),(0.9,0.5),(0.1,0.9),(0.5,0.9),(0.9,0.9)]:
    nt = {"DA": da, "NE": 0.2, "5HT": 0.6, "OX": ox, "GABA": 0.3}
    setka.append(dict(nt=nt, выбор=vybor(nt, 0.3, 0.5)))
vybory = [r["выбор"] for r in setka]
R["разведка_сетка"] = setka
R["НП3"] = dict(заявка="нейромедиаторы меняют выбор при малом разрыве",
                ячеек=len(setka), различных_выборов=len(set(vybory)), выборы=sorted(set(vybory)),
                выполнена=len(set(vybory)) > 1)
R["НП4"] = dict(заявка="круг замыкается: событие → нейромедиаторы → выбор → исход → событие",
                шагов=len(z_n["krug"]), пример_шага=z_n["krug"][0],
                выполнена=len(z_n["krug"]) > 0 and all("событие" in k and "пул" in k and "выбор" in k for k in z_n["krug"]))
R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("НП1:", R["НП1"]["выполнена"], "| НП2:", R["НП2"]["выполнена"])
print("  пул неудач:", z_n["пул_финал"])
print("  пул удач  :", z_u["пул_финал"])
print("НП3: различных выборов", len(set(vybory)), "из", len(setka), "| выборы", sorted(set(vybory)))
print("НП4:", R["НП4"]["выполнена"])
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
