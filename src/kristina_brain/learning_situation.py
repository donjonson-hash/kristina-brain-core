"""Ситуация выбора обучения (Learning-With-Teacher, §6), проведённая через
цепочку «эмоция → желание → мысль → действие».

Опора на существующие механизмы ядра, без выдумывания API:
- эмоция   — REACTION_DELTAS из emotions.py (те же сдвиги 7 параметров);
- желание  — motivation.wish_from_need() от ПЕРЕЖИТОЙ потребности;
- мысль    — оценка вариантов с ИМЕНОВАННЫМИ вкладами (как в day02_choice.candidates);
- действие — выбор по правилу ничьей day02_choice.select() и исполнение.

Объявленные заранее инженерные правила этой ситуации (не «возникшее предпочтение»):
- затраты действий COST объявлены до прогона и не подбираются под результат;
- вклад desire_addition добавляется только вариантам, объявленным как действие
  в области открытой потребности; это правило разработчика, и оно названо так же,
  как LINK_WEIGHT в протоколе Lack-First;
- обратная связь учителя НЕ меняет эмоциональное состояние (проверяется).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Mapping

from .autonomous.day02_choice import select as core_select
from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .motivation import sat, wish_from_need

VERSION = "learning-situation.v2"
SECTION = "lesson-language"

# Затраты действий объявлены заранее (аналог day02_choice.COST).
COST: dict[str, float] = {
    "apply_skill": 0.03,   # применить освоенное
    "ask_helper": 0.06,    # запросить содержание у помощника (внешний источник)
    "learn_new": 0.08,     # изучить новое
    "do_other": 0.02,      # заняться другим
    "pause": 0.0,
}
# Варианты, объявленные как действие в области открытой потребности.
NEED_LINKED_ACTIONS: tuple[str, ...] = ("apply_skill", "learn_new")
ACTION_LABEL: dict[str, str] = {
    "apply_skill": "применить освоенное",
    "ask_helper": "запросить содержание у помощника",
    "learn_new": "изучить новое",
    "do_other": "заняться другим",
    "pause": "пауза",
}

# Тяга узнать новое растёт из усвоенного (цель Дона «научить Кристину учиться»,
# предрегистрация PREREG-LEARN-TO-LEARN.md §3 и §4). Обе константы объявлены ДО прогона
# и по его итогам НЕ меняются.
# K_LEARN_NEW — сколько усвоенных единиц считается полным основанием для тяги к новому.
# Привязано к материалу одного урока учителя: три знака «тар, на, бун».
K_LEARN_NEW: float = 3.0
# W0 — доля тяги к новому, не зависящая от усвоенного. Не ноль намеренно: при W0 = 0
# тяга к новому при пустом усвоенном обнулилась бы, а это путь, который Дон отклонил.
W0_LEARN_NEW: float = 0.25

# Объявлено предрегистрацией PREREG-OZHIDANIE-V-VYBORE-20270102 §2 до кода: вклад ожидания в выгоду.
# Ожидание — отдельная величина со своим смыслом (слово Дона 2 января 2027), в настроение не
# подмешивается. При ожидании 0.5 вклад равен нулю и поведение прежнее до последнего знака.
VES_OZHIDANIYA: float = 0.10

# Объявлено предрегистрацией PREREG-NEIROMEDIATORY-20270102 §2 до кода: вклады нейромедиаторов в
# выгоду действия, как отдельные величины, не подмешиваемые в настроение (слово Дона 2 января).
# При значениях по умолчанию (DA 0.50, NE 0.20, 5HT 0.60, OX 0.50, GABA 0.30) все вклады нулевые и
# поведение ядра совпадает с прежним до последнего знака.
VES_NEIROMEDIATORA: float = 0.10


def apply_reaction(fast_state: dict[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    """Эмоция: сдвиг 7 параметров по REACTION_DELTAS ядра (как emotions.evolve)."""
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    for key in FAST_STATE_KEYS:
        d = deltas.get(key, 0.0)
        fast_state[key] = max(0.0, min(1.0, fast_state.get(key, 0.5) + intensity * d))
    return fast_state


def mood_view(fast_state: Mapping[str, Any]) -> dict[str, Any]:
    """Срез состояния, который видят контуры желания и оценки (как в ядре)."""
    return {
        "curiosity": float(fast_state.get("curiosity", 0.5)),
        "energy": float(fast_state.get("energy", 0.5)),
        "anxiety": float(fast_state.get("anxiety", 0.5)),
        "happiness": float(fast_state.get("happiness", 0.5)),
    }


class LearningSituation:
    """Одна ситуация выбора обучения с полной записью оснований."""

    def __init__(self, fast_state: Mapping[str, Any], *, need_id_prefix: str = "need") -> None:
        self.fast_state = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
        self.vocab = None
        self.need: dict[str, Any] | None = None
        self._need_seq = 0
        self._need_prefix = need_id_prefix
        self.log: list[dict[str, Any]] = []
        self.recognized_deficit: bool = False
        self.observed_basis: list[str] = []

    # --- 1. эмоция ----------------------------------------------------------
    def emotion_stage(self, reaction: str, intensity: float) -> dict[str, Any]:
        before = dict(self.fast_state)
        apply_reaction(self.fast_state, reaction, intensity)
        rec = {
            "stage": "emotion", "reaction": reaction, "intensity": intensity,
            "before": {k: round(v, 6) for k, v in before.items()},
            "after": {k: round(v, 6) for k, v in self.fast_state.items()},
        }
        self.log.append(rec)
        return rec

    # --- 2. наблюдаемый исход неудачной собственной попытки -> потребность --
    def observe_failed_attempt(self, *, message: str, unknown_signs: list[str], at: str,
                               acquired_count: int) -> dict[str, Any]:
        """Потребность открывается ТОЛЬКО по наблюдаемому исходу неудачной
        собственной попытки (правило ядра, day02_choice.record_attempt) И ТОЛЬКО
        при непустом усвоенном (премиса Дона, предрегистрация
        PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md).

        acquired_count — число усвоенных единиц: записи словаря знаков плюс
        усвоенные слова опыта ядра. Параметр обязательный, значения по умолчанию
        нет намеренно: вызов без него обязан упасть, а не пройти молча со старым
        поведением.

        При пустом усвоенном не открывается ни потребность, ни признание дефицита:
        чтобы осознать «я не знаю знак X», нужно хоть что-то знать.
        """
        opened = False
        blocked_reason = None
        if not unknown_signs:
            blocked_reason = "незнакомых знаков нет"
        elif acquired_count <= 0:
            blocked_reason = "усвоенное пусто"
        else:
            self._need_seq += 1
            self.need = {
                "id": f"{self._need_prefix}-{self._need_seq}",
                "section": SECTION,
                "opened_at": at,
                "attempt_source": "own_failed_parse",
                "failed_kind": "parse_unknown_signs",
                "acquired_count_at_open": acquired_count,
                "resolved": False,
                "resolved_by": None,
            }
            self.recognized_deficit = True
            opened = True
            self.observed_basis.append(
                f"наблюдаемый исход: сообщение «{message}» не разобрано, неизвестные обозначения: "
                + ", ".join(unknown_signs)
                + f"; усвоенных единиц: {acquired_count}"
            )
        rec = {
            "stage": "need", "message": message, "unknown_signs": list(unknown_signs),
            "acquired_count": acquired_count,
            "need_opened": opened, "need_blocked_reason": blocked_reason,
            "need": dict(self.need) if self.need else None,
            "recognized_deficit": self.recognized_deficit,
        }
        self.log.append(rec)
        return rec

    def confirm_competence(self, *, at: str, uid: str) -> dict[str, Any]:
        """Подтверждение компетенции закрывает потребность ЭТОЙ области."""
        closed = False
        if self.need and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = uid
            closed = True
        rec = {"stage": "need_close", "at": at, "uid": uid, "need_closed": closed,
               "need": dict(self.need) if self.need else None}
        self.log.append(rec)
        return rec

    # --- 3. желание ---------------------------------------------------------
    def desire_stage(self) -> dict[str, Any]:
        wish = wish_from_need(self.need, mood_view(self.fast_state))
        rec = {"stage": "desire", "wish": dict(wish)}
        self.log.append(rec)
        return rec

    # --- 4. мысль: варианты с именованными вкладами -------------------------
    def thought_stage(self, *, new_material_available: bool, has_acquired_skill: bool,
                      helper_available: bool, acquired_count: int,
                      expectation: float | None = None,
                      neurotransmitters: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Оценка вариантов с именованными вкладами.

        acquired_count — число усвоенных единиц: записи словаря знаков плюс усвоенные слова
        опыта ядра. Параметр обязательный, значения по умолчанию нет намеренно: вызов без
        него обязан упасть, а не пройти молча со старым поведением.

        Тяга узнать новое (learn_new) растёт из усвоенного (PREREG-LEARN-TO-LEARN.md §3):
            base(learn_new) = exploration * (W0 + (1 - W0) * sat(acquired_count / K_LEARN_NEW))
        Остальные действия считаются как прежде.
        """
        mood = mood_view(self.fast_state)
        curiosity, energy, anxiety, happiness = (mood[k] for k in ("curiosity", "energy", "anxiety", "happiness"))
        exploration = curiosity * energy * (1 - anxiety)
        familiar = (1 - curiosity) * energy * (1 - anxiety) * happiness
        # Множитель тяги к новому из усвоенного. Объявлен заранее, по итогам не меняется.
        acquired_pull = sat(acquired_count / K_LEARN_NEW)
        learn_new_factor = W0_LEARN_NEW + (1.0 - W0_LEARN_NEW) * acquired_pull

        wish = wish_from_need(self.need, mood)
        wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0

        eligibility = {
            "apply_skill": bool(has_acquired_skill),
            "ask_helper": bool(helper_available),
            "learn_new": bool(new_material_available),
            "do_other": True,
            "pause": True,
        }
        options: list[dict[str, Any]] = []
        for action in ACTION_LABEL:
            if not eligibility[action]:
                # Вариант недоступен. Отсутствие попытки не означает отказ.
                options.append(dict(
                    id=f"{action}:{SECTION}", kind=action, subject=SECTION,
                    label=ACTION_LABEL[action], eligible=False,
                    benefit=0.0, nominal=COST[action], net=0.0,
                    basis="недоступен в этой ситуации",
                    contributions=dict(base_benefit=0.0, desire_addition=0.0,
                                       cost=COST[action]),
                ))
                continue
            if action == "apply_skill":
                base = familiar + 0.5 * exploration
            elif action == "learn_new":
                # Тяга узнать новое питается усвоенным: чем больше усвоено, тем сильнее.
                base = exploration * learn_new_factor
            elif action == "ask_helper":
                base = 0.5 * familiar + 0.25 * exploration
            elif action == "do_other":
                base = familiar * 0.5
            else:  # pause
                base = 0.0
            desire_addition = wish_score if action in NEED_LINKED_ACTIONS else 0.0
            ozhidanie_vklad = 0.0
            if expectation is not None:
                o = max(0.0, min(1.0, float(expectation)))
                if action == "apply_skill":
                    ozhidanie_vklad = VES_OZHIDANIYA * (o - 0.5)
                elif action == "ask_helper":
                    ozhidanie_vklad = -VES_OZHIDANIYA * (o - 0.5)
            neyro_vklad = 0.0
            if neurotransmitters:
                nt = {str(k).upper(): float(v) for k, v in dict(neurotransmitters).items()}
                da = nt.get("DA", 0.50); ne = nt.get("NE", 0.20)
                sht = nt.get("5HT", nt.get("SHT", 0.60)); ox = nt.get("OX", 0.50); gaba = nt.get("GABA", 0.30)
                if action == "apply_skill":
                    neyro_vklad += VES_NEIROMEDIATORA * (da - 0.5)
                elif action == "learn_new":
                    neyro_vklad += 0.5 * VES_NEIROMEDIATORA * (da - 0.5)
                elif action == "ask_helper":
                    neyro_vklad += VES_NEIROMEDIATORA * (ne - 0.2) + VES_NEIROMEDIATORA * (ox - 0.5)
                elif action == "pause":
                    neyro_vklad += VES_NEIROMEDIATORA * (ne - 0.2) + VES_NEIROMEDIATORA * (gaba - 0.3)
                    if sht < 0.25:
                        neyro_vklad += VES_NEIROMEDIATORA
            benefit = base + desire_addition + ozhidanie_vklad + neyro_vklad
            net = benefit - COST[action]
            basis = "база состояния" + (" + желание от пережитой потребности" if desire_addition else "")
            contrib = dict(base_benefit=round(base, 8),
                           desire_addition=round(desire_addition, 8),
                           cost=COST[action])
            if action == "learn_new":
                basis = (basis + " + тяга к новому из усвоенного"
                         + f" (усвоенных единиц {acquired_count}, множитель {round(learn_new_factor, 8)})")
                contrib["acquired_count"] = acquired_count
                contrib["acquired_pull"] = round(acquired_pull, 8)
                contrib["learn_new_factor"] = round(learn_new_factor, 8)
            options.append(dict(
                id=f"{action}:{SECTION}", kind=action, subject=SECTION,
                label=ACTION_LABEL[action], eligible=True,
                benefit=round(benefit, 8), nominal=COST[action], net=round(net, 8),
                basis=basis,
                contributions=contrib,
            ))
        rec = {
            "stage": "thought", "wish_status": wish.get("status"), "wish_score": round(wish_score, 8),
            "acquired_count": acquired_count,
            "learn_new_factor": round(learn_new_factor, 8),
            "learn_new_from_acquired": round(learn_new_factor - W0_LEARN_NEW, 8),
            "expectation": (None if expectation is None else round(max(0.0, min(1.0, float(expectation))), 8)),
            "expectation_weight": VES_OZHIDANIYA,
            "neurotransmitters": (None if neurotransmitters is None else dict(neurotransmitters)),
            "neurotransmitter_weight": VES_NEIROMEDIATORA,
            "eligibility": eligibility, "options": options,
        }
        self.log.append(rec)
        return rec

    # --- 5. решение (то же правило ничьей, что в ядре) ----------------------
    def decide(self, options: list[dict[str, Any]], *, seed: str, episode: int) -> dict[str, Any]:
        choice, reason = core_select(options, seed, episode)
        rec = {
            "stage": "decision",
            "chosen": (choice or {}).get("kind"),
            "chosen_id": (choice or {}).get("id"),
            "reason": reason,
        }
        self.log.append(rec)
        return rec

    # --- обратная связь учителя НЕ меняет состояние -------------------------
    def apply_teacher_feedback(self, text: str) -> dict[str, Any]:
        before = dict(self.fast_state)
        rec = {
            "stage": "teacher_feedback", "text": text,
            "mood_unchanged": before == dict(self.fast_state),
            "note": "обратная связь сообщает результат попытки и не меняет эмоциональное состояние",
        }
        self.log.append(rec)
        return rec

    def state_view(self) -> dict[str, Any]:
        return {k: round(v, 6) for k, v in self.fast_state.items()}
