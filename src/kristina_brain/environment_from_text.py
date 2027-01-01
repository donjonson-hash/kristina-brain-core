"""Свойства события среды вычисляются ядром из текста и его собственной истории.

Среда присылает ТЕКСТ. Ядро само вычисляет наблюдаемые свойства события:
- новизна — доля значимых слов текста, которых нет в собственном опыте ядра;
- уместность — доля значимых слов, совпавших с областью открытой потребности;
- valence — по объявленным маркерам полярности;
- интенсивность — по числу значимых слов;
- соответствие норме — по объявленным маркерам нарушения.

Значимые слова извлекает функция ядра `topic_matching.significant_words`.
Объявленные правила вычисления названы здесь и в предрегистрации до прогона.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .experienced_value import measure_effect
from .perception import AppraisalVector, map_appraisal_to_reaction
from .topic_matching import significant_words

VERSION = "environment-from-text.v1"

# Объявленные маркеры полярности и нарушения (правило разработчика, названо до прогона).
POSITIVE_MARKERS = ("хорошо", "важно", "получилось", "удалось", "нравится", "ценно")
NEGATIVE_MARKERS = ("плохо", "не удалось", "сломалось", "ошибка", "не получается", "обидно")
VIOLATION_MARKERS = ("нельзя", "нарушено", "вопреки", "запрещено")

OPEN_NEED_SECTION = "lesson-language"


@dataclass
class CoreExperience:
    """Собственная история тем ядра и его открытая потребность."""
    known_words: set[str] = field(default_factory=set)
    need_open: bool = True
    need_section_words: tuple[str, ...] = ("знак", "обозначение", "сообщение")

    def learn_from(self, text: str) -> None:
        self.known_words |= set(significant_words(text))

    def close_need(self) -> None:
        self.need_open = False


def _valence(text: str) -> float:
    low = text.lower()
    pos = sum(1 for m in POSITIVE_MARKERS if m in low)
    neg = sum(1 for m in NEGATIVE_MARKERS if m in low)
    if pos and not neg:
        return 0.5
    if neg and not pos:
        return -0.5
    if pos and neg:
        return 0.0
    return 0.0


def event_from_text(text: str, experience: CoreExperience) -> dict[str, Any]:
    """Вычисляет наблюдаемые свойства события из текста среды и истории ядра."""
    words = set(significant_words(text))
    known = experience.known_words
    new_words = {w for w in words if w not in known}
    novelty = (len(new_words) / len(words)) if words else 0.0

    need_words = set(experience.need_section_words)
    if experience.need_open and words:
        relevance = len(words & need_words) / len(words)
    else:
        relevance = 0.0

    valence_hint = _valence(text)
    intensity = min(1.0, len(words) / 4.0)          # объявленное правило
    low = text.lower()
    norm_fit = -0.3 if any(m in low for m in VIOLATION_MARKERS) else 0.1   # объявленное правило

    return {
        "text": text, "significant_words": sorted(words), "new_words": sorted(new_words),
        "novelty": round(novelty, 8), "relevance": round(relevance, 8),
        "valence_hint": valence_hint, "intensity": round(intensity, 8), "norm_fit": norm_fit,
        "need_open": experience.need_open, "known_words_count": len(known),
    }


def react_to_text(fast_state: Mapping[str, Any], text: str, experience: CoreExperience) -> dict[str, Any]:
    """Полная цепочка: текст среды -> свойства, вычисленные ядром -> реакция -> эффект."""
    props = event_from_text(text, experience)
    ap = AppraisalVector(
        novelty=props["novelty"], relevance=props["relevance"],
        controllability=0.5, certainty=0.5, norm_fit=props["norm_fit"],
        valence_hint=props["valence_hint"], intensity=props["intensity"],
    ).normalized()
    verdict = map_appraisal_to_reaction(ap)          # правило ядра
    reaction, intensity = verdict["reaction"], float(verdict["intensity"])
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    after = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
    for k in FAST_STATE_KEYS:
        after[k] = max(0.0, min(1.0, after[k] + intensity * float(deltas.get(k, 0.0))))
    effect = measure_effect(fast_state, after)
    return {
        "event_properties_computed_by_core": props,
        "reaction_from_core_rule": reaction,
        "intensity_from_core_rule": intensity,
        "rule_reason": verdict["reason"],
        "effect": effect,
        "state_after": {k: round(v, 6) for k, v in after.items()},
    }
