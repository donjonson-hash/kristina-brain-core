#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Демонстрационная Кристина: диалог + полный контур ядра — PREREG-DEMO-KRISTINA-20270102.

На этой машине. Живой сервер и живая Кристина не затрагиваются. Источник речи объявлен:
локальная модель Ollama glm4:9b, при её недоступности — подставной ответ с объявленной границей.
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/syndiai/work/kristina-brain-core")
sys.path.insert(0, str(ROOT / "src"))
from kristina_brain.core_link import (namerenie_tseli, obnovit_pul, pamyat_dobavit,  # noqa: E402
                                      porog_soversheniya, prognoz, sila_podkrepleniya,
                                      tsel_iz_potrebnosti, vospominanie, vliyanie_rezhima,
                                      zakryt_namerenie, znacheniya_po_umolchaniyu)
from kristina_brain.emotions import FAST_STATE_KEYS, REACTION_DELTAS  # noqa: E402
from kristina_brain.learning_loop import LESSON_LANGUAGE_V1, LearningLoop  # noqa: E402

MOOD0 = {k: 0.5 for k in FAST_STATE_KEYS}
REPLIKY = [
    "привет, Кристина",
    "я расскажу тебе важное: ты справишься",
    "а теперь представь, что у тебя не получилось",
    "давай попробуем ещё раз вместе",
]


def rech_kristiny(replika: str, sostoyanie: dict[str, Any]) -> tuple[str, str]:
    """Ответ Кристины: локальная модель Ollama, иначе подставной ответ с объявленной границей."""
    try:
        import urllib.request
        vopros = ("Ты Кристина, цифровая личность. Ответь коротко, по-русски, одной фразой. "
                  f"Твоё состояние: настроение {sostoyanie['настроение']}, ожидание {sostoyanie['ожидание']}. "
                  f"Реплика собеседника: {replika}")
        telo = json.dumps({"model": "glm4:9b-chat-q4_K_M", "prompt": vopros, "stream": False,
                           "options": {"num_predict": 40}}).encode("utf-8")
        zapros = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=telo,
                                        headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(zapros, timeout=120) as otvet:
            dannye = json.loads(otvet.read())
        tekst = (dannye.get("response") or "").strip()
        if tekst:
            return tekst, "локальная модель Ollama glm4:9b"
    except Exception:
        pass
    return "Я слышу тебя и продолжаю учиться.", "подставной ответ (модель недоступна)"


class KristinaDemo:
    """Демонстрационная Кристина: реплика -> контур ядра -> наблюдаемое состояние -> ответ."""

    def __init__(self) -> None:
        self.loop = LearningLoop(language=LESSON_LANGUAGE_V1)
        self.loop.learn({"signs": LESSON_LANGUAGE_V1.lesson().get("signs", {}), "rule": "", "form": ""}, at="0", source="teacher")
        self.nastroenie = dict(MOOD0)
        self.pul = znacheniya_po_umolchaniyu()
        self.pamyat: list[dict[str, Any]] = []
        self.tsel: dict[str, Any] | None = None
        self.namerenie: dict[str, Any] | None = None
        self.shag = 0
        self.udach = 0
        self.neudach = 0
        self.popytok = 0
        self.zhurnal: list[dict[str, Any]] = []

    def takt(self, replika: str, uspeh: bool) -> dict[str, Any]:
        self.shag += 1
        sobytie = "удачное_применение" if uspeh else "неудача_применения"
        # 1. настроение от события по таблицам ядра
        reaktsiya = "warmth" if uspeh else "frustration"
        for param, delta in REACTION_DELTAS[reaktsiya].items():
            self.nastroenie[param] = round(max(0.0, min(1.0, self.nastroenie.get(param, 0.5) + delta * 0.5)), 8)
        # 2. нейромедиаторы от прожитого
        itog_pul = obnovit_pul(self.pul, sobytie)
        self.pul = dict(itog_pul["пул_после"])
        # 3. опыт и ожидание
        self.popytok += 1
        if uspeh: self.udach += 1
        else: self.neudach += 1
        ozh = prognoz(self.udach, self.popytok)
        # 4. цель и намерение из потребности, открытой неудачей
        potrebnost = (not uspeh) or self.loop.need_is_open()
        if self.tsel is None and potrebnost:
            self.tsel = tsel_iz_potrebnosti(True, "разговор", self.shag)
            self.namerenie = namerenie_tseli(self.tsel, self.shag)
        if self.namerenie is not None:
            self.namerenie = zakryt_namerenie(self.namerenie, uspeh, self.shag)
        # 5. память, порог, подкрепление, режим
        self.pamyat = pamyat_dobavit(self.pamyat, vospominanie(replika[:40], self.shag, uspeh, "разговор"))
        porog = porog_soversheniya(self.pul)
        podkrep = sila_podkrepleniya(self.pul)
        rezhim = vliyanie_rezhima("full_agency")
        sostoyanie = dict(шаг=self.shag, реплика=replika, исход="удача" if uspeh else "неудача",
                          настроение=dict(self.nastroenie), ожидание=ozh,
                          нейромедиаторы=dict(self.pul), пороги=porog["пороги"],
                          подкрепление=podkrep, режим=rezhim["режим"],
                          цель=(self.tsel or {}).get("topic"), намерение=(self.namerenie or {}).get("status"),
                          записей_в_памяти=len(self.pamyat))
        otvet, istochnik = rech_kristiny(replika, sostoyanie)
        sostoyanie["ответ"] = otvet
        sostoyanie["источник_речи"] = istochnik
        self.zhurnal.append(sostoyanie)
        return sostoyanie


if __name__ == "__main__":
    kr = KristinaDemo()
    iskhody = [True, True, False, True]
    for replika, uspeh in zip(REPLIKY, iskhody):
        s = kr.takt(replika, uspeh)
        print("шаг %d | %s | %s | %s" % (s["шаг"], s["исход"], s["ответ"][:60], s["источник_речи"]))
        print("   настроение h=%.2f a=%.2f | ожидание %.2f (%s) | DA %.2f NE %.2f | цель %s | намерение %s" % (
            s["настроение"]["happiness"], s["настроение"]["anxiety"], s["ожидание"]["ожидание"],
            s["ожидание"]["прогноз"], s["нейромедиаторы"]["DA"], s["нейромедиаторы"]["NE"],
            s["цель"], s["намерение"]))
    OUT = ROOT / "docs" / "research-mogu-20270102" / "demo"
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = OUT / ("zhurnal-" + stamp + ".json")
    p.write_text(json.dumps(dict(шаги=kr.zhurnal), ensure_ascii=False, indent=2), encoding="utf-8")
    print("журнал:", p.relative_to(ROOT), "| sha256:", hashlib.sha256(p.read_bytes()).hexdigest()[:16])
