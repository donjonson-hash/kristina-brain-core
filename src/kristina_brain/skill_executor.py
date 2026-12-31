"""Исполнитель навыка: применение усвоенных соответствий к новому случаю.

Документ Learning-With-Teacher §5 п.2: «Отключить вызовы LLM в проверяемой
цепочке: разбор задания, применение навыка и оценка результата выполняются
локально». Этот модуль полностью локальный и детерминированный.

Раздельно учитываются (документ §5 п.3): правильность, ошибки, неизвестные
обозначения и воздержание от ответа.
"""
from __future__ import annotations

from typing import Any

from .acquired_vocab import AcquiredVocab
from .lesson_language import parse_message, reference_meaning

VERSION = "skill-executor.v1"

OUTCOME_CORRECT = "correct"                 # верно применено соответствие
OUTCOME_WRONG = "wrong"                     # разбор дан, но неверен
OUTCOME_UNKNOWN_SIGNS = "unknown_signs"     # есть неизвестные обозначения
OUTCOME_REFRAINED = "refrained"             # воздержание: правила/знаний нет


def execute(vocab: AcquiredVocab, message: str, *, expect_meaning: str | None = None) -> dict[str, Any]:
    """Применить усвоенные знания к сообщению. Локально, без LLM.

    Возвращает запись попытки: что за сообщение, что ответил исполнитель,
    какие обозначения неизвестны, чем закончилось.
    """
    combo = parse_message(message)
    record: dict[str, Any] = {
        "message": message,
        "parsed": list(combo) if combo else None,
        "answer": None,
        "unknown_signs": [],
        "outcome": None,
        "correct": False,
        "expect": expect_meaning,
    }
    if combo is None:
        record["outcome"] = OUTCOME_REFRAINED
        record["reason"] = "форма сообщения не разбирается"
        return record

    unknown = vocab.unknown_signs(combo)
    record["unknown_signs"] = unknown

    # Ветвь «готовые ответы»: правило не усвоено, но конкретный ответ сохранён.
    if not unknown and vocab.has_rule():
        s, r, p = combo
        answer = f"{vocab.lookup(s)} — {vocab.lookup(r)} — {vocab.lookup(p)}"
        record["answer"] = answer
    elif not unknown and not vocab.has_rule():
        saved = vocab.lookup(message)
        if saved is not None:
            record["answer"] = saved
            record["answer_source"] = "saved_answer"
        else:
            record["outcome"] = OUTCOME_REFRAINED
            record["reason"] = "правило составления не усвоено, готового ответа нет"
            return record
    else:
        record["outcome"] = OUTCOME_UNKNOWN_SIGNS
        record["reason"] = "неизвестные обозначения: " + ", ".join(unknown)
        return record

    if expect_meaning is not None:
        record["correct"] = (record["answer"] == expect_meaning)
        record["outcome"] = OUTCOME_CORRECT if record["correct"] else OUTCOME_WRONG
    else:
        record["outcome"] = OUTCOME_CORRECT
        record["correct"] = True
    return record


def evaluate(vocab: AcquiredVocab, combos: tuple[tuple[str, str, str], ...],
             *, reference: bool = True) -> dict[str, Any]:
    """Прогнать набор сочетаний и вернуть абсолютные числа (документ §7)."""
    rows = []
    counts = {OUTCOME_CORRECT: 0, OUTCOME_WRONG: 0, OUTCOME_UNKNOWN_SIGNS: 0, OUTCOME_REFRAINED: 0}
    unknown_total = 0
    for c in combos:
        msg = " ".join(c)
        expect = reference_meaning(c) if reference else None
        rec = execute(vocab, msg, expect_meaning=expect)
        rows.append(rec)
        counts[rec["outcome"]] += 1
        unknown_total += len(rec["unknown_signs"])
    return {
        "attempts": len(combos),
        "correct": counts[OUTCOME_CORRECT],
        "wrong": counts[OUTCOME_WRONG],
        "unknown_signs": counts[OUTCOME_UNKNOWN_SIGNS],
        "refrained": counts[OUTCOME_REFRAINED],
        "unknown_sign_occurrences": unknown_total,
        "rows": rows,
    }
