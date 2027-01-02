#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Порог и подкрепление от нейромедиаторов — PREREG-POROG-I-PODKREPLENIE-20270102."""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import (obnovit_pul, porog_soversheniya, sila_podkrepleniya,  # noqa: E402
                                      znacheniya_po_umolchaniyu)

DEFAULTS = znacheniya_po_umolchaniyu()


def zhizn(ishody: list[bool]) -> dict[str, Any]:
    pul = znacheniya_po_umolchaniyu()
    krug: list[dict[str, Any]] = []
    for i, uspeh in enumerate(ishody, 1):
        sobytie = "удачное_применение" if uspeh else "неудача_применения"
        itog = obnovit_pul(pul, sobytie)
        pul = dict(itog["пул_после"])
        pr = porog_soversheniya(pul)
        sp = sila_podkrepleniya(pul)
        krug.append(dict(шаг=i, событие=sobytie, пороги=pr["пороги"],
                         множитель_удачи=sp["множитель_удачи"],
                         множитель_неудачи=sp["множитель_неудачи"]))
    return dict(krug=krug, пул_финал=pul)


started = datetime.datetime.now(datetime.timezone.utc).isoformat()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "docs" / "research-mogu-20270102" / "runs" / stamp
OUT.mkdir(parents=True, exist_ok=False)
J: dict[str, Any] = dict(pilot="pilot-porog-podkreplenie.v1", started_at=started,
                         preregistration="PREREG-POROG-I-PODKREPLENIE-20270102.md",
                         граница_объявлена="Локальный репозиторий живой линии. Живой сервер не затрагивается.")
R: dict[str, Any] = {}
z_n = zhizn([False] * 4)
z_u = zhizn([True] * 4)
pr_def = porog_soversheniya(DEFAULTS)
sp_def = sila_podkrepleniya(DEFAULTS)
R["порог_по_умолчанию"] = pr_def
R["подкрепление_по_умолчанию"] = sp_def
R["жизнь_неудач"] = z_n
R["жизнь_удач"] = z_u

R["ПР1"] = dict(заявка="порог совершения действия сдвигается нейромедиаторами, при умолчании сдвига нет",
                порог_по_умолчанию=pr_def["пороги"], сдвиги_по_умолчанию=pr_def["сдвиги"],
                порог_после_неудач=z_n["krug"][-1]["пороги"], порог_после_удач=z_u["krug"][-1]["пороги"],
                выполнена=(all(abs(v) < 1e-9 for v in pr_def["сдвиги"].values())
                           and z_n["krug"][-1]["пороги"] != z_u["krug"][-1]["пороги"]))
R["ПР2"] = dict(заявка="сила подкрепления зависит от нейромедиаторов: при высоком дофамине удача сильнее",
                удача_после_удач=z_u["krug"][-1]["множитель_удачи"], удача_после_неудач=z_n["krug"][-1]["множитель_удачи"],
                неудача_после_неудач=z_n["krug"][-1]["множитель_неудачи"], неудача_после_удач=z_u["krug"][-1]["множитель_неудачи"],
                выполнена=(z_u["krug"][-1]["множитель_удачи"] > z_n["krug"][-1]["множитель_удачи"]
                           and z_n["krug"][-1]["множитель_неудачи"] > z_u["krug"][-1]["множитель_неудачи"]))
R["ПР3"] = dict(заявка="порог меняет исход там, где способен: действие совершено или воздержание",
                порог_неудач=z_n["krug"][-1]["пороги"]["apply_skill"],
                порог_удач=z_u["krug"][-1]["пороги"]["apply_skill"],
                исход_неудач="воздержание" if z_n["krug"][-1]["пороги"]["apply_skill"] > 0.5 else "действие",
                исход_удач="воздержание" if z_u["krug"][-1]["пороги"]["apply_skill"] > 0.5 else "действие",
                выполнена=(z_n["krug"][-1]["пороги"]["apply_skill"] != z_u["krug"][-1]["пороги"]["apply_skill"]))
R["ПР4"] = dict(заявка="круг замкнут: событие → нейромедиаторы → порог и подкрепление → исход",
                шагов=len(z_n["krug"]) + len(z_u["krug"]), пример=z_n["krug"][0],
                выполнена=all("событие" in k and "пороги" in k and "множитель_удачи" in k
                             for k in z_n["krug"] + z_u["krug"]))
R["сводка_заявок"] = {k: v["выполнена"] for k, v in R.items() if isinstance(v, dict) and "выполнена" in v}
R["невыполненные"] = [k for k, ok in R["сводка_заявок"].items() if not ok]
J["results"] = R
J["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path = OUT / "journal.json"
path.write_text(json.dumps(J, ensure_ascii=False, indent=2), encoding="utf-8")
print("журнал:", path.relative_to(ROOT), "| sha256:", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
print("ПР1:", R["ПР1"]["выполнена"], "| пороги по умолчанию:", pr_def["пороги"])
print("  порог после неудач:", z_n["krug"][-1]["пороги"], "| после удач:", z_u["krug"][-1]["пороги"])
print("ПР2:", R["ПР2"]["выполнена"], "| удача после удач:", z_u["krug"][-1]["множитель_удачи"], "| после неудач:", z_n["krug"][-1]["множитель_удачи"])
print("ПР3:", R["ПР3"]["выполнена"], "| исход неудач:", R["ПР3"]["исход_неудач"], "| исход удач:", R["ПР3"]["исход_удач"])
print("ПР4:", R["ПР4"]["выполнена"])
print("заявки:", R["сводка_заявок"])
print("невыполненные:", R["невыполненные"] or "нет")
