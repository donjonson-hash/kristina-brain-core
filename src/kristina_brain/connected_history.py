"""Связная история: от нехватки до ценности, возникшей из опыта.

Соединяет три ранее разрозненные части реальными потоками данных:
1) учебный язык и усвоенный навык (lesson_language, acquired_vocab, skill_executor);
2) потребность, желание и выбор действия (learning_situation, motivation);
3) ценность дела из измеренного эффекта попыток и возврат (experienced_value).

Опора на существующие модули ядра и сборки, без выдумывания API.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .acquired_vocab import AcquiredVocab
from .experienced_value import ExperiencedMatter, measure_effect
from .learning_situation import LearningSituation
from .lesson_language import (
    ALL_SIGNS,
    message,
    reference_meaning,
    teaching_material,
)
from .motivation import ActionInitiationGate, GateParams, initial_state
from .skill_executor import execute

VERSION = "connected-history.v1"

SECTION = "lesson-language"


def initial_fast_state() -> dict[str, Any]:
    return dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.3,
                loneliness=0.2, creativity=0.5, irritation=0.4)


class ConnectedHistory:
    """Одна история: нехватка → желание → выбор → урок → применение → успех → ценность."""

    def __init__(self, *, subject: str = "история", cost: float = 0.05) -> None:
        self.subject = subject
        self.cost = cost
        self.fast_state = initial_fast_state()
        self.vocab = AcquiredVocab()
        self.situation = LearningSituation(self.fast_state, need_id_prefix="ch-need")
        self.motiv = initial_state()
        self.gate = ActionInitiationGate(GateParams())
        self.matter = ExperiencedMatter(subject=subject, fast_state=self.fast_state)
        self.steps: list[dict[str, Any]] = []
        self.need: dict[str, Any] | None = None
        self.need_closed_by: str | None = None
        self.attempts = 0
        self.closing_history: list[dict[str, Any]] = []

    # --- шаг 0: учитель даёт первый материал ПО СВОЕЙ ИНИЦИАТИВЕ -------------
    def teacher_initiative_lesson(self, *, at_minutes: float,
                                  combo: tuple[str, str, str] = ("тар", "на", "бун")) -> dict[str, Any]:
        """Первое знание приходит от учителя, а не из потребности ядра.

        Премиса Дона: «Знания у Кристины не могут появиться из ниоткуда, только учитель
        может дать ей новые знания, из которых у неё должна возникнуть потребность
        запросить новые знания самостоятельно». Поэтому первый шаг истории — инициатива
        учителя, а не ответ на запрос: `initiative = "teacher"`,
        `requested_by_need = False`.

        Материал объявлен заранее в PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md §6: знаки
        одного учебного сочетания, БЕЗ правила составления сообщения. Так усвоенное
        становится непустым, а нехватка нового сохраняется.
        """
        material = teaching_material()
        signs = {s: material["signs"][s] for s in combo if s in material["signs"]}
        report = self.vocab.apply_lesson({"signs": signs}, lesson_id=f"ch-init-{self.subject}",
                                         at=str(at_minutes))
        rec: dict[str, Any] = {
            "step": "teacher_initiative_lesson", "at_minutes": at_minutes,
            "initiative": "teacher", "requested_by_need": False,
            "combo": list(combo), "signs_given": sorted(signs),
            "rule_given": False,
            "acquired": report, "vocab": self.vocab.stats(),
            "note": "инициатива учителя, не ответ на потребность ядра",
        }
        self.steps.append(rec)
        return rec

    # --- шаг 1: предъявлено сообщение с незнакомым обозначением ---------------
    def present_unknown_message(self, *, combo: tuple[str, str, str], at_minutes: float) -> dict[str, Any]:
        msg = message(combo)
        # Эталонный разбор вычислим только если все знаки известны языку;
        # для незнакомого обозначения эталона не существует — и это честный факт.
        expect = reference_meaning(combo) if all(s in ALL_SIGNS for s in combo) else None
        attempt = execute(self.vocab, msg, expect_meaning=expect)
        failed = not attempt["correct"]
        acquired_count = int(self.vocab.stats().get("entries_total", 0))
        rec: dict[str, Any] = {
            "step": "present_unknown_message", "at_minutes": at_minutes,
            "message": msg, "expected": expect,
            "executor_outcome": attempt["outcome"],
            "unknown_signs": attempt["unknown_signs"],
            "correct": attempt["correct"],
            "acquired_count": acquired_count,
        }
        if failed:
            # Наблюдаемый исход неудачной собственной попытки открывает потребность —
            # но только при непустом усвоенном (премиса Дона).
            need_rec = self.situation.observe_failed_attempt(
                message=msg, unknown_signs=attempt["unknown_signs"],
                at=str(at_minutes), acquired_count=acquired_count)
            self.need = dict(self.situation.need) if self.situation.need else None
            if self.need is not None:
                self.attempts += 1
        rec["need_opened"] = self.need is not None
        rec["need_blocked_reason"] = need_rec.get("need_blocked_reason") if failed else "попытка удачна"
        rec["need"] = dict(self.need) if self.need else None
        self.steps.append(rec)
        return rec

    # --- шаг 2: желание и выбор действия -------------------------------------
    def desire_and_choice(self, *, lesson_available: bool, has_skill: bool,
                          at_minutes: float) -> dict[str, Any]:
        self.situation.fast_state = dict(self.fast_state)
        desire = self.situation.desire_stage()
        wish = desire["wish"]
        wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0
        thought = self.situation.thought_stage(new_material_available=lesson_available,
                                               has_acquired_skill=has_skill,
                                               helper_available=True,
                                               acquired_count=int(self.vocab.stats().get("entries_total", 0)))
        decision = self.situation.decide(thought["options"], seed=f"ch:{self.subject}", episode=1)
        rec = {"step": "desire_and_choice", "at_minutes": at_minutes,
               "wish_status": wish.get("status"), "wish_reason": wish.get("reason"),
               "wish_score": round(wish_score, 8),
               "chosen": decision["chosen"], "choose_reason": decision["reason"],
               "eligibility": thought["eligibility"]}
        self.steps.append(rec)
        return rec

    # --- шаг 3: урок и усвоение ----------------------------------------------
    def take_lesson(self, *, at_minutes: float) -> dict[str, Any]:
        material = teaching_material()
        report = self.vocab.apply_lesson(material, lesson_id=f"ch-{self.subject}",
                                         at=str(at_minutes))
        rec = {"step": "take_lesson", "at_minutes": at_minutes, "acquired": report,
               "vocab": self.vocab.stats()}
        self.steps.append(rec)
        return rec

    def hide_acquired(self, *, at_minutes: float) -> dict[str, Any]:
        ok = self.vocab.hide_acquired()
        rec = {"step": "hide_acquired", "at_minutes": at_minutes, "hidden": ok,
               "vocab": self.vocab.stats()}
        self.steps.append(rec)
        return rec

    # --- шаг 4: применение усвоенного навыка к новому сообщению --------------
    def apply_skill_to_new_message(self, *, combo: tuple[str, str, str], at_minutes: float) -> dict[str, Any]:
        msg = message(combo)
        expect = reference_meaning(combo)
        attempt = execute(self.vocab, msg, expect_meaning=expect)
        success = bool(attempt["correct"])
        self.attempts += 1
        closed_need = False
        if success and self.need is not None and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = "confirm_competence"
            self.need_closed_by = "confirm_competence"
            closed_need = True
            self.situation.confirm_competence(at=str(at_minutes), uid="ch-skill")
        rec = {"step": "apply_skill", "at_minutes": at_minutes, "message": msg,
               "expected": expect, "answer": attempt.get("answer"),
               "correct": success, "executor_outcome": attempt["outcome"],
               "need_closed_by_skill": closed_need, "need_open": bool(self.need and not self.need.get("resolved"))}
        self.steps.append(rec)
        return rec

    # --- шаг 5: измеренный эффект попытки -> ценность дела -------------------
    def record_effect(self, *, delta: Mapping[str, float], at_minutes: float,
                      action: str, outcome: str, closed_need: bool) -> dict[str, Any]:
        after = dict(self.fast_state)
        for k, d in delta.items():
            after[k] = max(0.0, min(1.0, float(after.get(k, 0.5)) + d))
        effect = measure_effect(self.fast_state, after)
        self.fast_state = after
        self.matter.fast_state = dict(after)
        self.matter.effects.append(effect)
        self.matter.closing_history.append({"action": action, "closed_need": bool(closed_need)})
        self.closing_history.append({"action": action, "closed_need": bool(closed_need)})
        rec = {"step": "record_effect", "at_minutes": at_minutes, "action": action,
               "outcome": outcome, "effect": effect,
               "matter_value_from_experience": self.matter.value(),
               "need_open": bool(self.need and not self.need.get("resolved"))}
        self.steps.append(rec)
        return rec

    # --- шаг 5: обобщённая попытка с объявленным эффектом и подтверждением ----
    def perform_attempt(self, *, at_minutes: float, combo: tuple[str, str, str],
                        delta: Mapping[str, float], outcome: str,
                        confirm_competence: bool) -> dict[str, Any]:
        """Попытка с объявленной дельтой измеренного эффекта и объявленным флагом
        подтверждения компетенции (нужно для сценария частичного успеха)."""
        msg = message(combo)
        expect = reference_meaning(combo) if all(s in ALL_SIGNS for s in combo) else None
        attempt = execute(self.vocab, msg, expect_meaning=expect)
        correct = bool(attempt["correct"])
        self.attempts += 1
        closed_need = False
        if correct and confirm_competence and self.need is not None and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = "confirm_competence"
            self.need_closed_by = "confirm_competence"
            closed_need = True
        effect_rec = self.record_effect(delta=delta, at_minutes=at_minutes,
                                        action="apply_skill", outcome=outcome,
                                        closed_need=closed_need)
        rec = {"step": "perform_attempt", "at_minutes": at_minutes, "message": msg,
               "correct": correct, "executor_outcome": attempt["outcome"],
               "outcome_declared": outcome, "competence_confirmed": bool(confirm_competence and correct),
               "need_closed": closed_need, "need_open": self.need_is_open(),
               "effect": effect_rec["effect"], "matter_value": self.value()}
        self.steps.append(rec)
        return rec

    # --- шаг 6: попытка, где компетенцию подтверждает САМО ядро -------------
    def perform_attempt_self_confirmed(self, *, at_minutes: float, combo: tuple[str, str, str],
                                        delta: Mapping[str, float], outcome: str,
                                        competence: Any = None) -> dict[str, Any]:
        """Флаг подтверждения компетенции извне НЕ передаётся: решение принимает ядро
        по собственной истории исходов (SelfCompetence)."""
        msg = message(combo)
        expect = reference_meaning(combo) if all(s in ALL_SIGNS for s in combo) else None
        attempt = execute(self.vocab, msg, expect_meaning=expect)
        correct = bool(attempt["correct"])
        self.attempts += 1
        decision = None
        closed_need = False
        if competence is not None:
            # Поправка А1: в историю ядра идёт ОБЪЯВЛЕННЫЙ исход попытки,
            # а не правильность разбора — это разные вещи.
            competence.record_outcome(action="apply_skill", success=(outcome == "success"),
                                   at_minutes=at_minutes)
            decision = competence.decide()
            if decision["decision_confirm"] and self.need is not None and not self.need.get("resolved"):
                self.need["resolved"] = True
                self.need["resolved_by"] = "core_own_outcome_history"
                self.need_closed_by = "core_own_outcome_history"
                closed_need = True
        effect_rec = self.record_effect(delta=delta, at_minutes=at_minutes,
                                        action="apply_skill", outcome=outcome,
                                        closed_need=closed_need)
        rec = {"step": "perform_attempt_self_confirmed", "at_minutes": at_minutes,
               "message": msg, "correct": correct, "executor_outcome": attempt["outcome"],
               "outcome_declared": outcome, "core_competence_decision": decision,
               "need_closed": closed_need, "need_open": self.need_is_open(),
               "effect": effect_rec["effect"], "matter_value": self.value()}
        self.steps.append(rec)
        return rec

    def value(self) -> float:
        return self.matter.value()

    def need_is_open(self) -> bool:
        return bool(self.need and not self.need.get("resolved"))

    def learned_closing(self) -> list[str]:
        from .experienced_value import learned_closing_actions
        return learned_closing_actions(self.closing_history)

    def summary(self) -> dict[str, Any]:
        return {
            "subject": self.subject, "cost": self.cost,
            "attempts": self.attempts,
            "value_from_experience": self.value(),
            "need_opened": self.need is not None,
            "need_resolved": bool(self.need and self.need.get("resolved")),
            "need_closed_by": self.need_closed_by,
            "learned_closing_actions": self.learned_closing(),
            "vocab": self.vocab.stats(),
            "steps": [s["step"] for s in self.steps],
        }
