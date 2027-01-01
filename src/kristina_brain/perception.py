"""Двухпоточный вход Brain Core: смысловой поток + аффективный поток (механизм 1).

Взято из разбора brain_core_proto.py (REVIEW-BRAIN-CORE-PROTO.md, 30.12.2026) по решению
Дона. Ключевое ограничение ревью соблюдено: вторая модель аффекта НЕ заводится — аффективный
поток конвертируется в reaction/intensity СУЩЕСТВУЮЩЕГО ядра (словарь emotions.REACTION_DELTAS:
curiosity/warmth/concern/frustration/neutral) и применяется через evolve(), а не через PAD.

Смысловой поток (topics, claims) сохраняет то, о чём было входящее; аффективный поток
(AppraisalVector) — как оно было оценено. Оба потока обязательны: только смысл даёт
«эмоциональное, но пустое ядро», только аффект — «калькулятор без содержания».

Маппинг appraisal -> reaction объявлен явно (REACTION_MAP) и является инженерным правилом,
а не приобретённым знанием. Модельное время не используется; детерминизм при тех же входах.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Row = dict[str, Any]

VERSION = "perception.dual-stream.v1"

# Словарь реакций — emotions.REACTION_DELTAS (те же строки, не новые).
REACTIONS = ("curiosity", "warmth", "concern", "frustration", "neutral")


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _clamp11(x: float) -> float:
    return max(-1.0, min(1.0, float(x)))


@dataclass(frozen=True)
class AppraisalVector:
    """Аффективный поток: 7-мерная оценка входящего (контракт данных, не модель аффекта)."""
    novelty: float = 0.0
    relevance: float = 0.0
    controllability: float = 0.5
    certainty: float = 0.5
    norm_fit: float = 0.0
    valence_hint: float = 0.0
    intensity: float = 0.0

    def normalized(self) -> AppraisalVector:
        return AppraisalVector(
            novelty=_clamp01(self.novelty),
            relevance=_clamp01(self.relevance),
            controllability=_clamp01(self.controllability),
            certainty=_clamp01(self.certainty),
            norm_fit=_clamp11(self.norm_fit),
            valence_hint=_clamp11(self.valence_hint),
            intensity=_clamp01(self.intensity),
        )


@dataclass(frozen=True)
class Claim:
    """Смысловое утверждение: тема, знак (как claim_negative в reflection), оценка, краткость."""
    topic: str
    negative: bool = False
    valence: float = 0.0      # [-1, 1]
    summary: str = ""


@dataclass(frozen=True)
class PerceptionInput:
    """Двухпоточный вход: смысл + аффективная оценка."""
    raw_text: str
    source: str = "dialogue"          # "dialogue" | "book" | "system"
    topics: tuple[str, ...] = ()
    claims: tuple[Claim, ...] = ()
    appraisal: AppraisalVector = field(default_factory=AppraisalVector)
    is_question: bool = False
    has_challenge: bool = False

    def __post_init__(self) -> None:
        if not str(self.raw_text).strip():
            raise ValueError("raw_text must be non-empty")
        if self.source not in ("dialogue", "book", "system"):
            raise ValueError("source must be dialogue, book or system")


# Объявленное инженерное правило маппинга аффективного потока в словарь реакций ядра.
# Порядок правил важен и зафиксирован; это правило разработчика, не результат обучения.
REACTION_MAP_VERSION = "reaction-map.v1"


def map_appraisal_to_reaction(appraisal: AppraisalVector) -> Row:
    """AppraisalVector -> {reaction, intensity, reason} для emotions.evolve(reaction=, intensity=).

    Возвращает reaction из словаря emotions.REACTION_DELTAS и intensity в [0, 1].
    """
    ap = appraisal.normalized()
    if ap.intensity <= 0.05 and abs(ap.valence_hint) <= 0.05 and ap.novelty <= 0.1:
        return dict(reaction="neutral", intensity=0.0, reason="low_salience")
    if ap.valence_hint > 0.15:
        if ap.novelty >= 0.5 or ap.relevance >= 0.6:
            return dict(reaction="curiosity", intensity=_clamp01(ap.intensity), reason="positive_novel")
        return dict(reaction="warmth", intensity=_clamp01(ap.intensity), reason="positive_familiar")
    if ap.valence_hint < -0.15:
        if ap.intensity >= 0.6 or ap.norm_fit < -0.2:
            return dict(reaction="frustration", intensity=_clamp01(ap.intensity), reason="negative_strong")
        return dict(reaction="concern", intensity=_clamp01(ap.intensity), reason="negative_uncertain")
    if ap.novelty >= 0.4:
        return dict(reaction="curiosity", intensity=_clamp01(max(ap.intensity, 0.3)), reason="novel_neutral")
    if ap.norm_fit < -0.2:
        return dict(reaction="concern", intensity=_clamp01(max(ap.intensity, 0.2)), reason="norm_violation")
    return dict(reaction="neutral", intensity=_clamp01(ap.intensity), reason="neutral_default")


def ingest_perception(
    perception: PerceptionInput,
    *,
    apply_emotion: Callable[[str, float], Any] | None = None,
) -> Row:
    """Принимает двухпоточный вход и раскладывает его по существующим контрактам ядра.

    apply_emotion — колбэк вида (reaction, intensity) -> результат emotions.evolve(...).
    Внедряется вызывающей стороной (dependency injection), чтобы модуль не тянул store и
    не заводил собственной аффективной модели. Если колбэк не передан, возвращается только
    объявленный маппинг — его можно применить позже.

    Возвращает отчёт: смысловой поток (сколько тем и утверждений), аффективный поток
    (какая реакция объявлена) и флаги входа. Решение о действии/речи здесь НЕ принимается.
    """
    if not isinstance(perception, PerceptionInput):
        raise TypeError("perception must be PerceptionInput")
    reaction = map_appraisal_to_reaction(perception.appraisal)
    applied = None
    if apply_emotion is not None:
        applied = apply_emotion(reaction["reaction"], reaction["intensity"])
    topics = tuple(t for t in perception.topics if str(t).strip())
    claims = tuple(c for c in perception.claims if str(c.topic).strip())
    return dict(
        version=VERSION,
        source=perception.source,
        meaning=dict(
            raw_text=perception.raw_text,
            topics=list(topics),
            claim_count=len(claims),
            claims=[dict(topic=c.topic, negative=bool(c.negative), valence=_clamp11(c.valence),
                         summary=c.summary) for c in claims],
            is_question=bool(perception.is_question),
            has_challenge=bool(perception.has_challenge),
        ),
        affect=dict(
            appraisal=dict(vars(perception.appraisal.normalized())),
            reaction=reaction["reaction"],
            intensity=reaction["intensity"],
            reaction_reason=reaction["reason"],
            applied=applied,
            applied_to="emotions.evolve" if apply_emotion is not None else None,
            reaction_map_version=REACTION_MAP_VERSION,
        ),
    )
