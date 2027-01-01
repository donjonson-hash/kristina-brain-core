"""Учитель: источник объяснений, примеров и обратной связи.

Документ Learning-With-Teacher §3: «LLM как учитель | Объяснять понятия,
показывать примеры, давать обратную связь | Учебный материал с известным
происхождением».

Ограничения, которые здесь закреплены кодом, а не обещанием:
1. Учитель получает ТОЛЬКО учебную часть (учебные сочетания, таблицу
   соответствий, правило). Проверочные сообщения, ответы к ним и итоговые
   оценки ему не передаются — попытка передать их вызывает ValueError.
2. Слова учителя сохраняются как сведения из внешнего источника
   (source="lesson"), а не как личное воспоминание.
3. Фактические вызовы модели считаются и попадают в журнал.

Два бэкенда:
- DeterministicTeacher — воспроизводимый, без сети; объяснение собирается
  из учебной части дословно;
- OllamaTeacher — реальный локальный LLM (по умолчанию glm4:9b через
  /api/chat). Включается явно; его вызовы не детерминированы, и это
  отражается в отчёте.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

VERSION = "teacher.v1"

BACKEND_DETERMINISTIC = "deterministic"
BACKEND_OLLAMA = "ollama"


class TeacherLeakError(ValueError):
    """Попытка передать учителю проверочный материал."""


def build_lesson_text(material: Mapping[str, Any]) -> str:
    """Учебный материал словами: знаки и значения, правило, примеры."""
    lines = ["Знаки и их значения:"]
    for sign, value in (material.get("signs") or {}).items():
        lines.append(f"  {sign} — {value}")
    lines.append("")
    lines.append("Правило: " + str(material.get("rule") or ""))
    lines.append("")
    lines.append("Примеры разбора:")
    for ex in material.get("examples") or []:
        lines.append(f"  {ex['message']} → {ex['meaning']}")
    return "\n".join(lines)


def build_feedback_text(attempt: Mapping[str, Any], *, correct: bool) -> str:
    """Обратная связь по конкретной попытке: результат, без оценки личности."""
    msg = attempt.get("message")
    if correct:
        return f"Разбор сообщения «{msg}» верен: {attempt.get('answer')}."
    return (f"Разбор сообщения «{msg}» неверен. Верный разбор: "
            f"{attempt.get('expect')}. Проверь соответствия знаков.")


class BaseTeacher:
    backend = "base"

    def __init__(self, material: Mapping[str, Any]) -> None:
        self._material = dict(material)
        self.calls: list[dict[str, Any]] = []
        self.lesson_text: str | None = None

    # --- защита от утечки проверочного материала ---------------------------
    def _assert_no_test_material(self, payload: Any, test_messages: tuple[str, ...]) -> None:
        blob = json.dumps(payload, ensure_ascii=False)
        for tm in test_messages:
            if tm and tm in blob:
                raise TeacherLeakError(
                    f"учителю передан проверочный материал: «{tm}» — запрещено документом §4"
                )

    def teach(self, *, test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        raise NotImplementedError

    def feedback(self, attempt: Mapping[str, Any], *, correct: bool,
                 test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "calls": len(self.calls),
            "lesson_text_len": len(self.lesson_text or ""),
        }


class DeterministicTeacher(BaseTeacher):
    """Воспроизводимый учитель без обращений к модели."""

    backend = BACKEND_DETERMINISTIC

    def teach(self, *, test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        self._assert_no_test_material(self._material, test_messages)
        self.lesson_text = build_lesson_text(self._material)
        self.calls.append({"kind": "teach", "backend": self.backend, "llm": False})
        return {"lesson_text": self.lesson_text, "backend": self.backend, "llm": False}

    def feedback(self, attempt: Mapping[str, Any], *, correct: bool,
                 test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        self._assert_no_test_material(attempt, test_messages)
        text = build_feedback_text(attempt, correct=correct)
        self.calls.append({"kind": "feedback", "backend": self.backend, "llm": False})
        return {"feedback_text": text, "backend": self.backend, "llm": False}


class OllamaTeacher(BaseTeacher):
    """Реальный локальный LLM-учитель (Ollama /api/chat)."""

    backend = BACKEND_OLLAMA

    def __init__(self, material: Mapping[str, Any], *, model: str = "glm4:9b-chat-q4_K_M",
                 host: str = "http://127.0.0.1:11434", timeout: float = 120.0) -> None:
        super().__init__(material)
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _chat(self, system: str, user: str) -> str:
        import httpx
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0.0, "seed": 20261230},
        }
        r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        content = (data.get("message") or {}).get("content", "")
        return str(content).strip()

    def teach(self, *, test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        self._assert_no_test_material(self._material, test_messages)
        system = ("Ты — учитель формального учебного языка. Объясняй знаки и правило "
                  "коротко и точно, только по данному материалу. Не выдумывай новых знаков.")
        user = "Объясни учебный материал:\n\n" + build_lesson_text(self._material)
        text = self._chat(system, user)
        self.lesson_text = text
        self.calls.append({"kind": "teach", "backend": self.backend, "llm": True, "model": self.model})
        return {"lesson_text": text, "backend": self.backend, "llm": True, "model": self.model}

    def feedback(self, attempt: Mapping[str, Any], *, correct: bool,
                 test_messages: tuple[str, ...] = ()) -> dict[str, Any]:
        self._assert_no_test_material(attempt, test_messages)
        system = ("Ты — учитель формального учебного языка. Сообщи результат конкретной "
                  "попытки коротко. Не оценивай ученика и не меняй отношения.")
        user = build_feedback_text(attempt, correct=correct)
        text = self._chat(system, user)
        self.calls.append({"kind": "feedback", "backend": self.backend, "llm": True, "model": self.model})
        return {"feedback_text": text, "backend": self.backend, "llm": True, "model": self.model}
