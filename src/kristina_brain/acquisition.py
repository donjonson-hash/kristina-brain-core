"""Каналы усвоения: из текста учителя и самостоятельно из наблюдений.

Закрывает два разрыва, найденных при разборе прогона 30.12.2026.

Разрыв 1. В первом пилоте ветвь «урок» усваивала соответствия из СТРУКТУРИРОВАННОГО
материала, а не из текста объяснения учителя. То есть живое объяснение LLM было
записано, но каналом усвоения не являлось. Здесь появляется разбор текста учителя.

Разрыв 2. Документ Learning-With-Teacher §5 требует в ветви «без урока» проверять
«исходные возможности и возможное самостоятельное усвоение». Механизма
самостоятельного усвоения в сборке не было — ветвь показывала только исходные
возможности. Здесь появляется самостоятельное усвоение из наблюдений.

Честное именование (документ §4 и §3):
- порядок разбора и алгоритм сопоставления написаны РАЗРАБОТЧИКОМ;
- в ходе обучения приобретаются конкретные соответствия, а не алгоритм;
- усвоение из текста учителя — это ПЕРЕДАЧА правила и соответствий внешним
  источником; самостоятельное усвоение из наблюдений — ВЫВЕДЕНИЕ соответствий
  из совместной встречаемости знака и наблюдаемого предмета.
"""
from __future__ import annotations

import re
from typing import Any

VERSION = "acquisition.v1"

SOURCE_TEACHER_TEXT = "teacher_text"      # усвоено из текста объяснения учителя
SOURCE_SELF_OBSERVED = "self_observed"    # выведено из наблюдений среды
SOURCE_LESSON_STRUCTURED = "lesson"       # усвоено из структурированного материала

_PAIR_RE = re.compile(r"^\s*[-*]?\s*\**([^*\n]+?)\**\s*[—–-]\s*\**([^*\n]+?)\**\s*$")
_RULE_HINT = "состоит из"


# --- 1. усвоение из текста учителя ------------------------------------------
def parse_teacher_text(text: str) -> dict[str, Any]:
    """Извлечь из объяснения учителя пары «знак — значение» и правило.

    Разбор намеренно простой и детерминированный: разработчик задаёт форму
    разбора, учитель даёт содержание. Ничего не додумывается: если пара не
    разобралась, она не попадает в усвоенное.
    """
    signs: dict[str, str] = {}
    rule_lines: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _PAIR_RE.match(line)
        if m:
            left, right = m.group(1).strip(" *"), m.group(2).strip(" *")
            # отбрасываем примеры разбора сообщений: слева три слова через пробел
            if len(left.split()) == 1 and left and right and left not in signs:
                signs[left] = right
                continue
        if _RULE_HINT in line.lower():
            rule_lines.append(line.strip(" *"))
    return {
        "signs": signs,
        "rule": " ".join(rule_lines) if rule_lines else None,
        "parsed_signs": len(signs),
        "rule_found": bool(rule_lines),
    }


def acquire_from_teacher_text(vocab: Any, text: str, *, lesson_id: str, at: str,
                              source: str = SOURCE_TEACHER_TEXT) -> dict[str, Any]:
    """Усвоить соответствия и правило ИЗ ТЕКСТА объяснения учителя."""
    parsed = parse_teacher_text(text)
    saved = 0
    for sign, value in parsed["signs"].items():
        vocab.entries[sign] = {"value": value, "source": source, "lesson_id": lesson_id, "at": at}
        saved += 1
    if parsed["rule"]:
        vocab.rule = parsed["rule"]
        vocab.rule_source = source
    vocab.lesson_id = lesson_id
    return {
        "signs_saved": saved,
        "rule_saved": bool(parsed["rule"]),
        "rule_text": parsed["rule"],
        "unparsed_lines_note": "усвоено только то, что разобрано из текста учителя",
    }


# --- 2. самостоятельное усвоение из наблюдений -----------------------------
def split_meaning(meaning: str) -> list[str]:
    """Разбор наблюдения среды на составляющие: «кувшин — на поверхности — полка»."""
    return [p.strip() for p in re.split(r"\s*[—–]\s*", meaning) if p.strip()]


class SelfAcquirer:
    """Выведение соответствий из совместной встречаемости знака и наблюдения.

    Ядру показывают сообщение (тройка знаков) и одновременное наблюдение среды
    (предмет, отношение, место в значениях). Соответствия не сообщаются.
    Выведение по позициям: если знак в позиции i устойчиво встречается с одним и
    тем же значением, соответствие считается выведенным; при противоречии знак
    помечается спорным и не усваивается.
    """

    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []
        self.votes: dict[str, dict[str, int]] = {}     # знак -> значение -> число наблюдений
        self.disputed: dict[str, dict[str, int]] = {}  # знак -> значение -> число (при противоречии)

    def observe(self, message: str, observed_meaning: str) -> dict[str, Any]:
        parts = message.strip().split()
        meanings = split_meaning(observed_meaning)
        rec = {"message": message, "observed_meaning": observed_meaning,
               "signs": parts, "meaning_parts": meanings, "used": False}
        if len(parts) == 3 and len(meanings) == 3:
            for sign, val in zip(parts, meanings, strict=True):
                self.votes.setdefault(sign, {})
                self.votes[sign][val] = self.votes[sign].get(val, 0) + 1
            rec["used"] = True
        self.observations.append(rec)
        return rec

    def infer(self) -> dict[str, Any]:
        signs: dict[str, str] = {}
        disputed: dict[str, dict[str, int]] = {}
        for sign, counts in self.votes.items():
            if len(counts) == 1:
                signs[sign] = next(iter(counts))
            else:
                disputed[sign] = dict(counts)
        self.disputed = disputed
        return {
            "signs": signs,
            "disputed": disputed,
            "observations_used": sum(1 for o in self.observations if o["used"]),
            "observations_total": len(self.observations),
        }

    def acquire(self, vocab: Any, *, lesson_id: str, at: str) -> dict[str, Any]:
        """Перенести выведенные соответствия в носитель усвоения."""
        inferred = self.infer()
        saved = 0
        for sign, value in inferred["signs"].items():
            vocab.entries[sign] = {"value": value, "source": SOURCE_SELF_OBSERVED,
                                   "lesson_id": lesson_id, "at": at}
            saved += 1
        vocab.lesson_id = lesson_id
        return {
            "signs_saved": saved,
            "rule_saved": False,
            "rule_note": "правило составления сообщения из наблюдений НЕ выводится: "
                         "наблюдения дают соответствия знаков, но не порядок слов",
            "disputed": inferred["disputed"],
            "observations_used": inferred["observations_used"],
        }
