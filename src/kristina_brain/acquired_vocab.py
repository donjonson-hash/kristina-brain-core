"""Носитель усвоенных знаний: словарь соответствий знак → значение с происхождением.

Требование документа Learning-With-Teacher §3: «Перед реализацией нужно найти
в коде конкретный путь от материала урока к изменению, которое использует
исполнитель». Разведка 30.12.2026 показала, что в ядре такого пути для НОВОГО
материала нет: PLACE_WORDS зашит разработчиком, card()/example()/catalogue()
разбирают три фиксированных формата. Поэтому носитель реализуется здесь.

Честное именование (документ §3): импорт подготовленного правила называется
ПЕРЕДАЧЕЙ ПРАВИЛА. Самостоятельное выведение нового правила этим модулем
не реализуется и не заявляется.

Происхождение хранится отдельно от значения: слова учителя — сведения из
внешнего источника, они не становятся личным воспоминанием.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

VERSION = "acquired-vocab.v1"

SOURCE_LESSON = "lesson"          # получено из урока (внешний источник)
SOURCE_ANSWER = "given_answer"    # получено как готовый ответ без объяснения
SOURCE_NONE = "none"              # ничего не получено


class AcquiredVocab:
    """Усвоенные соответствия и правило составления сообщения."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}   # знак -> {value, source, lesson_id, at}
        self.rule: str | None = None
        self.rule_source: str | None = None
        self.form: str | None = None
        self.lesson_id: str | None = None
        # снимок для контроля §5 п.5: скрыть приобретённое, затем вернуть
        self._hidden: dict[str, dict[str, Any]] | None = None
        self._hidden_rule: tuple[str | None, str | None, str | None] | None = None

    # --- усвоение -----------------------------------------------------------
    def apply_lesson(self, material: Mapping[str, Any], *, lesson_id: str, at: str,
                     source: str = SOURCE_LESSON) -> dict[str, Any]:
        """Усвоить соответствия и правило из учебного материала.

        Возвращает отчёт о том, что именно сохранено (абсолютные числа).
        """
        saved = 0
        for sign, value in (material.get("signs") or {}).items():
            self.entries[sign] = {
                "value": value, "source": source,
                "lesson_id": lesson_id, "at": at,
            }
            saved += 1
        rule = material.get("rule")
        if rule:
            self.rule = rule
            self.rule_source = source
        self.form = material.get("form") or self.form
        self.lesson_id = lesson_id
        return {"signs_saved": saved, "rule_saved": bool(rule), "form_saved": bool(self.form)}

    def apply_answers_only(self, answers: Mapping[str, str], *, lesson_id: str, at: str) -> dict[str, Any]:
        """Ветвь «готовые ответы»: сохранены конкретные ответы, но не правило.

        Ключ — знаковое сообщение целиком, значение — готовый разбор.
        """
        saved = 0
        for msg, meaning in answers.items():
            self.entries[msg] = {
                "value": meaning, "source": SOURCE_ANSWER,
                "lesson_id": lesson_id, "at": at,
            }
            saved += 1
        self.lesson_id = lesson_id
        return {"answers_saved": saved, "rule_saved": False}

    # --- извлечение и применение -------------------------------------------
    def lookup(self, sign: str) -> str | None:
        """Значение знака. None — обозначение неизвестно."""
        row = self.entries.get(sign)
        return row["value"] if row else None

    def knows_sign(self, sign: str) -> bool:
        return sign in self.entries

    def has_rule(self) -> bool:
        return bool(self.rule)

    def unknown_signs(self, combo: tuple[str, str, str]) -> list[str]:
        return [s for s in combo if not self.knows_sign(s)]

    # --- контроль приобретённого (документ §5 п.5) -------------------------
    def hide_acquired(self) -> bool:
        """Скрыть приобретённые соответствия и правило, сохранив их копию."""
        if self._hidden is not None:
            return False
        self._hidden = {k: dict(v) for k, v in self.entries.items()}
        self._hidden_rule = (self.rule, self.rule_source, self.form)
        self.entries = {}
        self.rule = None
        self.rule_source = None
        self.form = None
        return True

    def restore_acquired(self) -> bool:
        """Вернуть скрытое. False, если скрытия не было."""
        if self._hidden is None:
            return False
        self.entries = self._hidden
        self.rule, self.rule_source, self.form = self._hidden_rule or (None, None, None)
        self._hidden = None
        self._hidden_rule = None
        return True

    @property
    def is_hidden(self) -> bool:
        return self._hidden is not None

    # --- сериализация (переживает перезапуск) -------------------------------
    def to_state(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "entries": {k: dict(v) for k, v in self.entries.items()},
            "rule": self.rule,
            "rule_source": self.rule_source,
            "form": self.form,
            "lesson_id": self.lesson_id,
        }

    def load_state(self, data: Mapping[str, Any]) -> bool:
        if not isinstance(data, Mapping) or not isinstance(data.get("entries"), Mapping):
            return False
        self.entries = {k: dict(v) for k, v in data["entries"].items()}
        self.rule = data.get("rule")
        self.rule_source = data.get("rule_source")
        self.form = data.get("form")
        self.lesson_id = data.get("lesson_id")
        self._hidden = None
        self._hidden_rule = None
        return True

    # --- сводка для отчёта --------------------------------------------------
    def stats(self) -> dict[str, Any]:
        by_source: dict[str, int] = {}
        for row in self.entries.values():
            by_source[row["source"]] = by_source.get(row["source"], 0) + 1
        return {
            "entries_total": len(self.entries),
            "by_source": by_source,
            "has_rule": self.has_rule(),
            "rule_source": self.rule_source,
            "lesson_id": self.lesson_id,
            "is_hidden": self.is_hidden,
        }
