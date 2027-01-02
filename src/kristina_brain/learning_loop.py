"""Цикл обучения: нет знаний → знание → применение → результат → опыт → запрос нового знания.

Один законченный контур на правилах проекта (редакция 2027-01-02). Без языковой модели.

(1) Умение — доля успехов по собственной истории исходов; подтверждается самим ядром
    (``self_competence``: не меньше 3 попыток и доля успехов не ниже 0,6). Без знаний
    исполнитель не отвечает, попытка не записывается, умение остаётся нулевым.
(2) Знание — записи словаря «знак → значение» и правило составления (``acquired_vocab``).
    Первое знание даёт учитель по своей инициативе, а не по запросу.
(3) Применение — разбор сообщения языком. Исход: ``correct``, ``wrong``, ``unknown_signs``,
    ``refrained`` или ``unverified`` (ответ дан, но среда не сообщила эталон).
(4) Опыт — история исходов; потребность закрывается первым подтверждённым успехом;
    измеренный эффект попытки на состояние даёт ценность дела из опыта (``experienced_value``).
(5) Запрос — потребность открывается только неудачной собственной попыткой и только при
    непустом усвоенном. Выбор действия — максимум ``net`` по формулам
    ``learning_situation.thought_stage`` (те же константы: стоимости, W0, K_LEARN_NEW).
(6) Сон — удержание неиспользуемого знания по правилу априорных правил гомеостаза
    (``homeostasis.EpistemicPriorEngine.consolidate_and_prune``); неактивное знание архивируется.

Состояние сериализуется в JSON и переживает перезапуск. Язык обучения описывает ``SignLanguage``;
учебный язык первого урока — ``LESSON_LANGUAGE_V1`` из ``lesson_language``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .acquired_vocab import AcquiredVocab
from .autonomous.day02_choice import select as core_select
from .connected_history import initial_fast_state
from .emotions import FAST_STATE_KEYS
from .experienced_value import average_value, measure_effect
from .learning_situation import (
    ACTION_LABEL,
    COST,
    K_LEARN_NEW,
    NEED_LINKED_ACTIONS,
    W0_LEARN_NEW,
    mood_view,
)
from .lesson_language import ALL_SIGNS, MESSAGE_FORM, RULE_TEXT, TEACHING_COMBOS
from .motivation import sat, wish_from_need
from .self_competence import SelfCompetence

VERSION = "learning-loop.v1"

OUTCOME_CORRECT = "correct"  # разбор совпал с наблюдаемым исходом
OUTCOME_WRONG = "wrong"  # разбор дан, но не совпал
OUTCOME_UNKNOWN_SIGNS = "unknown_signs"  # в сообщении есть неизученные обозначения
OUTCOME_REFRAINED = "refrained"  # форма не разбирается или правило не усвоено
OUTCOME_UNVERIFIED = "unverified"  # ответ дан, эталона нет: попытка не оценивается

SCORED_OUTCOMES: frozenset[str] = frozenset({OUTCOME_CORRECT, OUTCOME_WRONG})
FAILED_OUTCOMES: frozenset[str] = frozenset({OUTCOME_WRONG, OUTCOME_UNKNOWN_SIGNS, OUTCOME_REFRAINED})

APPLY_SKILL = "apply_skill"
LEARN_NEW = "learn_new"
NEED_CLOSED_BY = "confirm_competence"

# Сон: константы правила priors гомеостаза (homeostasis.py, consolidate_and_prune).
SLEEP_RESTORE = 0.15  # удержание знания, применённого с последнего сна
SLEEP_LOSS_BASE = 0.40
SLEEP_LOSS_CONFIRM_SCALE = 1.5  # удержание *= 1 - 0.40 / (1 + 1.5 * подтверждений)
ARCHIVE_RETENTION_FLOOR = 0.25  # ниже — знание архивируется

RULE_KEY = "<rule>"  # ключ правила в удержании и подтверждениях
HISTORY_LIMIT = 64


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass(frozen=True)
class SignLanguage:
    """Формальный язык обучения: знаки, их значения, порядок слотов и правило составления."""

    name: str
    slots: tuple[str, ...]
    signs: Mapping[str, str]
    rule: str
    teaching: tuple[tuple[str, ...], ...]
    form: str = ""
    joiner: str = " — "

    def parse(self, text: str) -> tuple[str, ...] | None:
        """Сообщение — ровно столько знаков через пробел, сколько слотов. Иначе None."""
        parts = text.strip().split()
        return tuple(parts) if len(parts) == len(self.slots) else None

    def compose(self, values: Sequence[str]) -> str:
        """Ответ из значений знаков — в том же порядке, что и эталонный смысл."""
        return self.joiner.join(values)

    def meaning(self, combo: Sequence[str]) -> str:
        """Эталонный смысл сообщения по таблице знаков."""
        return self.compose([self.signs[s] for s in combo])

    def lesson(self) -> dict[str, Any]:
        """Полный материал урока: знаки, правило, форма и примеры."""
        return {
            "signs": dict(self.signs),
            "rule": self.rule,
            "form": self.form or " — ".join(self.slots),
            "examples": [{"message": " ".join(c), "meaning": self.meaning(c)} for c in self.teaching],
        }

    def check(self) -> dict[str, Any]:
        """Объявленные до запуска ограничения на учебный и проверочный набор."""
        taught = {s for c in self.teaching for s in c}
        return {
            "signs_total": len(self.signs),
            "teaching_covers_every_sign": taught == set(self.signs),
            "teaching_messages_well_formed": all(len(c) == len(self.slots) for c in self.teaching),
            "rule_present": bool(self.rule),
        }


LESSON_LANGUAGE_V1 = SignLanguage(
    name="lesson-language.v1",
    slots=("subject", "relation", "place"),
    signs=ALL_SIGNS,
    rule=RULE_TEXT,
    teaching=TEACHING_COMBOS,
    form=MESSAGE_FORM,
)


class LearningLoop:
    """Состояние одного навыка (одной области) и переходы цикла обучения."""

    def __init__(
        self,
        *,
        language: SignLanguage = LESSON_LANGUAGE_V1,
        section: str | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> None:
        self.language = language
        self.section = section or language.name
        self.vocab = AcquiredVocab()
        self.competence = SelfCompetence(section=self.section)
        self.fast_state: dict[str, float] = initial_fast_state()
        self.need: dict[str, Any] | None = None
        self.need_seq = 0
        self.retention: dict[str, float] = {}
        self.confirmations: dict[str, int] = {}
        self.used_since_sleep: set[str] = set()
        self.effects: list[dict[str, Any]] = []
        self.lessons: list[dict[str, Any]] = []
        self.choices: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.pending_request = False
        if state is not None:
            self.load_state(state)

    # --- показатели -------------------------------------------------------------

    @property
    def acquired_count(self) -> int:
        """K: число усвоенных единиц (записи словаря)."""
        return len(self.vocab.entries)

    @property
    def learn_new_factor(self) -> float:
        """P(K) = W0 + (1 - W0) * sat(K / K_LEARN_NEW): тяга к новому растёт из усвоенного."""
        return W0_LEARN_NEW + (1.0 - W0_LEARN_NEW) * sat(self.acquired_count / K_LEARN_NEW)

    def attempts(self) -> int:
        return self.competence.attempts()

    def success_rate(self) -> float:
        """A = s / n; 0.0, пока попыток не было."""
        return self.competence.success_rate()

    def confirmed(self) -> bool:
        """«Умеешь»: ядро подтвердило компетенцию по собственной истории."""
        return self.competence.confirmed

    def need_is_open(self) -> bool:
        need = self.need
        return need is not None and not bool(need["resolved"])

    def observe_mood(self, mood: Mapping[str, float]) -> None:
        """Принять текущее состояние персонажа (7 быстрых осей; пропущенные сохраняются)."""
        self.fast_state = {
            k: _clamp01(float(mood.get(k, self.fast_state.get(k, 0.5)))) for k in FAST_STATE_KEYS
        }

    # --- шаги 1, 3, 4: применение, результат, опыт ---------------------------------

    def apply(
        self,
        message: str,
        *,
        expected: str | None = None,
        mood: Mapping[str, float] | None = None,
        mood_after: Mapping[str, float] | None = None,
        at: str = "",
    ) -> dict[str, Any]:
        """Применить усвоенное к сообщению. ``expected`` — наблюдаемый смысл (эталон среды).

        Без ``expected`` попытка ``unverified``: она не считается ни успехом, ни неудачей.
        ``mood_after`` — состояние после попытки; с ним измеряется эффект и ценность дела.
        """
        if mood is not None:
            self.observe_mood(mood)
        combo = self.language.parse(message)
        record: dict[str, Any] = {
            "message": message,
            "at": at,
            "parsed": list(combo) if combo is not None else None,
            "answer": None,
            "expected": expected,
            "unknown_signs": [],
            "outcome": None,
            "reason": None,
        }
        if combo is None:
            record["outcome"], record["reason"] = OUTCOME_REFRAINED, "форма сообщения не разбирается"
        else:
            unknown = [s for s in combo if not self.vocab.knows_sign(s)]
            record["unknown_signs"] = unknown
            if unknown:
                record["outcome"] = OUTCOME_UNKNOWN_SIGNS
                record["reason"] = "неизвестные обозначения: " + ", ".join(unknown)
            elif not self.vocab.has_rule():
                record["outcome"], record["reason"] = OUTCOME_REFRAINED, "правило составления не усвоено"
            else:
                values = [self.vocab.lookup(s) for s in combo]
                answer = self.language.compose([v for v in values if v is not None])
                record["answer"] = answer
                if expected is None:
                    record["outcome"] = OUTCOME_UNVERIFIED
                    record["reason"] = "среда не сообщила эталон — попытка не оценивается"
                elif answer == expected:
                    record["outcome"] = OUTCOME_CORRECT
                else:
                    record["outcome"], record["reason"] = OUTCOME_WRONG, "разбор не совпал с наблюдаемым исходом"

        outcome = str(record["outcome"])
        decision: dict[str, Any] | None = None
        if outcome in SCORED_OUTCOMES:
            success = outcome == OUTCOME_CORRECT
            self.competence.record_outcome(
                action=APPLY_SKILL, success=success, at_minutes=float(self.attempts() + 1)
            )
            decision = self.competence.decide()
            assert combo is not None  # scored attempts always carry a parsed message
            self.used_since_sleep.update(s for s in combo if self.vocab.knows_sign(s))
            self.used_since_sleep.add(RULE_KEY)
            if success:
                for sign in (*combo, RULE_KEY):
                    self.confirmations[sign] = self.confirmations.get(sign, 0) + 1

        need_opened = need_closed = False
        need = self.need
        if outcome in FAILED_OUTCOMES and self.acquired_count > 0 and not self.need_is_open():
            self.need_seq += 1
            self.need = {
                "id": f"loop-need-{self.need_seq}",
                "section": self.section,
                "opened_at": at,
                "attempt_source": "own_failed_attempt",
                "failed_kind": outcome,
                "acquired_count_at_open": self.acquired_count,
                "resolved": False,
                "resolved_by": None,
            }
            need_opened = True
        elif outcome == OUTCOME_CORRECT and need is not None and not need["resolved"]:
            need["resolved"] = True
            need["resolved_by"] = NEED_CLOSED_BY
            need_closed = True

        effect: dict[str, Any] | None = None
        if mood_after is not None:
            after = {
                k: _clamp01(float(mood_after.get(k, self.fast_state.get(k, 0.5)))) for k in FAST_STATE_KEYS
            }
            effect = measure_effect(self.fast_state, after)
            self.fast_state = after
            self.effects = [*self.effects[-(HISTORY_LIMIT - 1):], effect]

        record.update(
            attempts=self.attempts(),
            success_rate=self.success_rate(),
            confirmed=decision is not None and bool(decision["decision_confirm"]),
            acquired_count=self.acquired_count,
            need_opened=need_opened,
            need_closed=need_closed,
            need_open=self.need_is_open(),
            effect=effect,
        )
        self.history = [*self.history[-(HISTORY_LIMIT - 1):], dict(record)]
        return dict(record)

    # --- шаг 2: получить знание -----------------------------------------------------

    def learn(self, lesson: Mapping[str, Any], *, at: str = "", source: str = "lesson") -> dict[str, Any]:
        """Усвоить материал урока: знаки и правило.

        Инициатива «need», если перед этим выбор действия был ``learn_new`` и потребность
        открыта; иначе «teacher» — учитель дал знание по своей инициативе. Знаки вне алфавита
        языка не усваиваются и перечисляются в ``ignored_signs``.
        """
        signs = {str(k): str(v) for k, v in dict(lesson.get("signs") or {}).items()}
        ignored = sorted(s for s in signs if s not in self.language.signs)
        material: dict[str, Any] = {
            "signs": {k: v for k, v in signs.items() if k not in ignored},
            "rule": lesson.get("rule"),
            "form": lesson.get("form"),
        }
        if not material["signs"] and not material["rule"]:
            raise ValueError("lesson carries neither signs nor rule")
        requested = self.pending_request and self.need_is_open()
        rule_was_known = self.vocab.has_rule()
        fresh = [s for s in material["signs"] if not self.vocab.knows_sign(s)]
        lesson_id = f"loop-lesson-{len(self.lessons) + 1}"
        acquired = self.vocab.apply_lesson(material, lesson_id=lesson_id, at=at, source=source)
        for sign in fresh:
            self.retention[sign] = 1.0
        if acquired["rule_saved"] and not rule_was_known:
            self.retention[RULE_KEY] = 1.0
        report = {
            "lesson_id": lesson_id,
            "at": at,
            "initiative": "need" if requested else "teacher",
            "requested_by_need": requested,
            "signs_given": sorted(material["signs"]),
            "ignored_signs": ignored,
            "rule_given": bool(acquired["rule_saved"]),
            "signs_saved": int(acquired["signs_saved"]),
            "acquired_count": self.acquired_count,
        }
        self.lessons = [*self.lessons[-(HISTORY_LIMIT - 1):], dict(report)]
        self.pending_request = False
        return dict(report)

    # --- шаг 5: потребность и запрос нового знания -----------------------------------

    def evaluate(
        self,
        *,
        lesson_available: bool,
        helper_available: bool,
        mood: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Оценка вариантов с именованными вкладами — формулы ``learning_situation.thought_stage``."""
        if mood is not None:
            self.observe_mood(mood)
        view = mood_view(self.fast_state)
        curiosity, energy, anxiety, happiness = (view[k] for k in ("curiosity", "energy", "anxiety", "happiness"))
        exploration = curiosity * energy * (1 - anxiety)
        familiar = (1 - curiosity) * energy * (1 - anxiety) * happiness
        acquired_count = self.acquired_count
        factor = self.learn_new_factor
        wish = wish_from_need(self.need, view)
        wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0
        eligibility = {
            APPLY_SKILL: self.vocab.has_rule(),
            "ask_helper": bool(helper_available),
            LEARN_NEW: bool(lesson_available),
            "do_other": True,
            "pause": True,
        }
        options: list[dict[str, Any]] = []
        for action in ACTION_LABEL:
            cost = COST[action]
            option: dict[str, Any] = {
                "id": f"{action}:{self.section}",
                "kind": action,
                "eligible": eligibility[action],
                "benefit": 0.0,
                "cost": cost,
                "net": 0.0,
            }
            if eligibility[action]:
                if action == APPLY_SKILL:
                    base = familiar + 0.5 * exploration
                elif action == LEARN_NEW:
                    base = exploration * factor
                elif action == "ask_helper":
                    base = 0.5 * familiar + 0.25 * exploration
                elif action == "do_other":
                    base = familiar * 0.5
                else:  # pause
                    base = 0.0
                benefit = base + (wish_score if action in NEED_LINKED_ACTIONS else 0.0)
                option.update(benefit=round(benefit, 8), net=round(benefit - cost, 8))
            options.append(option)
        return {
            "options": options,
            "exploration": round(exploration, 8),
            "familiar": round(familiar, 8),
            "acquired_count": acquired_count,
            "learn_new_factor": round(factor, 8),
            "wish": dict(wish),
            "wish_score": round(wish_score, 8),
            "need_open": self.need_is_open(),
        }

    def choose(
        self,
        *,
        lesson_available: bool,
        helper_available: bool,
        mood: Mapping[str, float] | None = None,
        seed: str | None = None,
        episode: int = 1,
    ) -> dict[str, Any]:
        """Решение: максимум ``net``; при ничьей — симметричная жеребьёвка по хешу (правило ядра)."""
        decision = self.evaluate(lesson_available=lesson_available, helper_available=helper_available, mood=mood)
        options = decision["options"]
        choice, reason = core_select(options, seed or f"loop:{self.section}", episode)
        chosen = str((choice or {}).get("kind") or "pause")
        self.pending_request = chosen == LEARN_NEW
        decision.update(chosen=chosen, reason=reason, episode=episode)
        summary = {
            k: decision[k] for k in ("chosen", "reason", "episode", "wish_score", "acquired_count", "learn_new_factor")
        }
        self.choices = [*self.choices[-(HISTORY_LIMIT - 1):], summary]
        return decision

    # --- шаг 6: сон и удержание знания -----------------------------------------------

    def sleep(self) -> dict[str, Any]:
        """Ночь без применения снижает удержание знания; применённое — восстанавливает.

        Правило priors гомеостаза: применённое — ``min(1, r + 0.15)``; иначе
        ``r *= 1 - 0.40 / (1 + 1.5 * подтверждений)``; ниже 0.25 — архив.
        """
        archived: list[str] = []
        kept: dict[str, float] = {}
        for key in sorted(self.retention):
            value = self.retention[key]
            if key in self.used_since_sleep:
                value = min(1.0, value + SLEEP_RESTORE)
            else:
                value *= 1.0 - SLEEP_LOSS_BASE / (1.0 + SLEEP_LOSS_CONFIRM_SCALE * self.confirmations.get(key, 0))
            if value < ARCHIVE_RETENTION_FLOOR:
                archived.append(key)
                self.retention.pop(key)
                self.confirmations.pop(key, None)
            else:
                value = round(value, 6)
                self.retention[key] = value
                kept[key] = value
        for key in archived:
            if key == RULE_KEY:
                self.vocab.rule = None
                self.vocab.rule_source = None
            else:
                self.vocab.entries.pop(key, None)
        self.used_since_sleep.clear()
        return {
            "archived": archived,
            "retention": kept,
            "acquired_count": self.acquired_count,
            "has_rule": self.vocab.has_rule(),
        }

    # --- сводка и состояние ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Срез цикла: K, n, s/n, подтверждение, потребность, тяга к новому, ценность из опыта."""
        history = self.competence.history
        return {
            "section": self.section,
            "language": self.language.name,
            "acquired_count": self.acquired_count,
            "has_rule": self.vocab.has_rule(),
            "retention": round(sum(self.retention.values()), 6),
            "attempts": self.attempts(),
            "successes": sum(1 for h in history if h["success"]),
            "success_rate": self.success_rate(),
            "confirmed": self.confirmed(),
            "need_open": self.need_is_open(),
            "need": dict(self.need) if self.need is not None else None,
            "learn_new_factor": round(self.learn_new_factor, 8),
            "pending_request": self.pending_request,
            "value_from_experience": average_value(self.effects),
            "lessons": len(self.lessons),
            "choices": len(self.choices),
        }

    def to_state(self) -> dict[str, Any]:
        """JSON-совместимое состояние (только dict, list, str, числа, bool, None)."""
        return {
            "version": VERSION,
            "language": self.language.name,
            "section": self.section,
            "vocab": self.vocab.to_state(),
            "competence": {
                "history": [dict(h) for h in self.competence.history],
                "confirmed": self.competence.confirmed,
                "confirmed_at_attempt": self.competence.confirmed_at_attempt,
            },
            "fast_state": dict(self.fast_state),
            "need": dict(self.need) if self.need is not None else None,
            "need_seq": self.need_seq,
            "retention": dict(sorted(self.retention.items())),
            "confirmations": dict(sorted(self.confirmations.items())),
            "used_since_sleep": sorted(self.used_since_sleep),
            "effects": [dict(e) for e in self.effects],
            "lessons": [dict(x) for x in self.lessons],
            "choices": [dict(x) for x in self.choices],
            "history": [dict(x) for x in self.history],
            "pending_request": self.pending_request,
        }

    def load_state(self, raw: Mapping[str, Any]) -> None:
        """Восстановить состояние. Другая версия или другой язык — ``ValueError``."""
        if not isinstance(raw, Mapping) or raw.get("version") != VERSION:
            found = raw.get("version") if isinstance(raw, Mapping) else None
            raise ValueError(f"unsupported learning loop state version: {found!r}")
        if str(raw.get("language")) != self.language.name:
            raise ValueError(f"state belongs to language {raw.get('language')!r}, not {self.language.name!r}")
        self.section = str(raw.get("section") or self.section)
        if not self.vocab.load_state(raw.get("vocab") or {}):
            raise ValueError("vocab state is invalid")
        self.competence = SelfCompetence(section=self.section)
        for row in (raw.get("competence") or {}).get("history") or []:
            self.competence.record_outcome(
                action=str(row.get("action", APPLY_SKILL)),
                success=bool(row["success"]),
                at_minutes=float(row.get("at_minutes", 0.0)),
            )
            self.competence.decide()
        self.fast_state = {
            k: _clamp01(float((raw.get("fast_state") or {}).get(k, self.fast_state.get(k, 0.5))))
            for k in FAST_STATE_KEYS
        }
        need = raw.get("need")
        self.need = dict(need) if isinstance(need, Mapping) else None
        self.need_seq = int(raw.get("need_seq", 0))
        retention: Mapping[str, Any] = raw.get("retention") or {}
        confirmations: Mapping[str, Any] = raw.get("confirmations") or {}
        self.retention = {str(k): float(v) for k, v in retention.items()}
        self.confirmations = {str(k): int(v) for k, v in confirmations.items()}
        self.used_since_sleep = {str(s) for s in raw.get("used_since_sleep") or []}
        self.effects = [dict(e) for e in raw.get("effects") or []]
        self.lessons = [dict(x) for x in raw.get("lessons") or []]
        self.choices = [dict(x) for x in raw.get("choices") or []]
        self.history = [dict(x) for x in raw.get("history") or []]
        self.pending_request = bool(raw.get("pending_request", False))

    @classmethod
    def from_state(
        cls, raw: Mapping[str, Any], *, language: SignLanguage = LESSON_LANGUAGE_V1
    ) -> LearningLoop:
        """Цикл из сохранённого состояния (после перезапуска)."""
        loop = cls(language=language)
        loop.load_state(raw)
        return loop
