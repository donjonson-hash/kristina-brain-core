"""Честное сопоставление тем для противоречий (инкремент 2, решение Дона 30.12.2026).

Проблема, установленная прогоном 30.12.2026: один и тот же предмет в двух репликах LLM называет
разными темами («система» в первой, «обратная связь» во второй) -> ключи не совпадают ->
противоречие не детектируется.

Правила объявлены в PREREG-TOPIC-MATCHING-AND-PERSISTENCE.md ДО прогонов и применяются строго
в этом порядке (подгонка после прогона запрещена):

  M1 — точное совпадение нормализованного ключа (lowercase, ё->е, удаление пунктуации,
       схлопывание пробелов) -> match_kind="exact";
  M2 — семантическая близость эмбеддингов (nomic-embed-text, локальный Ollama); текст сравнения
       "<тема>: <summary>"; косинус >= 0.80 (порог объявлен до измерения) -> match_kind="semantic"
       с числом сходства в провенансе; эмбеддинги недоступны -> "embedding_unavailable";
  M3 — якорь по словам: НЕ МЕНЕЕ ДВУХ общих значимых слов (длина >= 4, объявленный список
       стоп-слов) между текстами утверждений -> match_kind="word_anchor" (бинарно, стемминг
       НЕ применяется; редакция правил v2 от 30.12.2026, решение Дона, предрегистрация
       PREREG-TOPIC-MATCHING-v2.md);
  иначе -> новая тема, match_kind="new".

Сопоставление тем — инженерное правило, не приобретённое знание. LLM-выделение тем нестабильно —
это объявленное ограничение, а не дефект данного модуля.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

Row = dict[str, Any]

VERSION = "topic-matching.v3"
MATCHING_RULES_VERSION = "topic-matching-rules.prereg-20261230-v3"

# Порог семантического сопоставления — объявлен в предрегистрации ДО измерений.
SEMANTIC_THRESHOLD = 0.80

# M3 (якорь по словам): минимум общих значимых слов — 2 (редакция правил v2, предрегистрация
# PREREG-TOPIC-MATCHING-v2.md, решение Дона 30.12.2026). Было: достаточно одного слова, и это
# сливало разные темы с общим оценочным словом («Память важна» / «Безопасность важна» ->
# общее «важна»). Порог объявлен количественно и ДО прогона, не завязан на конкретные слова.
MIN_SHARED_WORDS = 2
EMBEDDINGS_MODEL_DEFAULT = "nomic-embed-text"
EMBEDDINGS_HOST_DEFAULT = "http://127.0.0.1:11434"

# Объявленный в предрегистрации список стоп-слов для правила M3.
STOP_WORDS = frozenset({
    "и", "в", "на", "с", "по", "для", "не", "что", "как", "это", "а", "но", "из", "у", "о",
    "от", "до", "при", "за", "под", "над", "без", "про", "через", "между", "или", "же", "бы",
    "ли", "если", "то", "так", "вот", "там", "тут", "здесь", "есть", "был", "была", "было",
    "быть", "будет", "нет", "да", "ну", "ни", "делает", "является", "можно", "нужно", "очень",
    "всегда", "иногда", "часто",
})

_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")


def normalize_key(key: str) -> str:
    """M1: lowercase, ё->е, удаление пунктуации, схлопывание пробелов.

    Нестроковой или пустой вход — громкая ValueError: молчаливое приведение None к строке
    «none» давало ложное совпадение с темой «none» (находка ТМ-4 глубокого код-ревью).
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"normalize_key: ожидается непустая строка, получено {key!r}")
    s = key.lower().replace("ё", "е")
    words = _WORD_RE.findall(s)
    return " ".join(words)


def significant_words(text: str) -> set[str]:
    """Значимые слова текста для правила M3: длина >= 4, не стоп-слова, нормализованные."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"significant_words: ожидается непустая строка, получено {text!r}")
    words = _WORD_RE.findall(text.lower().replace("ё", "е"))
    return {w for w in words if len(w) >= 4 and w not in STOP_WORDS}


def word_anchor_match(text_a: str, text_b: str) -> bool:
    """M3: истинно, если тексты утверждений делят НЕ МЕНЕЕ MIN_SHARED_WORDS значимых слов.

    Редакция v2 правил (предрегистрация PREREG-TOPIC-MATCHING-v2.md): раньше достаточно было
    одного общего слова, и разные темы с общим оценочным словом («важна») сливались.
    """
    return len(significant_words(text_a) & significant_words(text_b)) >= MIN_SHARED_WORDS


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Косинусная близость. NaN/inf во входе -> громкая ValueError, а не NaN в результате
    (иначе NaN попадал бы в провенанс и в JSON журнала — находка ТМ-3 глубокого код-ревью)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    for vec in (a, b):
        for x in vec:
            if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError(f"cosine: нечисловое или нечисловое-значение в векторе: {x!r}")
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingsClient:
    """Эмбеддинги через локальный Ollama (/api/embeddings). Модель и хост — из окружения.

    BRAIN_EMBEDDINGS_MODEL (по умолчанию nomic-embed-text), BRAIN_EMBEDDINGS_HOST
    (по умолчанию http://127.0.0.1:11434). Ошибки не маскируются: вызывающая сторона
    получает исключение и фиксирует match_kind="embedding_unavailable".
    """

    def __init__(self, *, model: str | None = None, host: str | None = None, timeout: float = 20.0,
                 max_cache_size: int = 2048) -> None:
        self.model = model or os.getenv("BRAIN_EMBEDDINGS_MODEL", EMBEDDINGS_MODEL_DEFAULT).strip()
        host_value: str = host or os.getenv("BRAIN_EMBEDDINGS_HOST", EMBEDDINGS_HOST_DEFAULT) or EMBEDDINGS_HOST_DEFAULT
        self.host = host_value.strip().rstrip("/")
        self.timeout = timeout
        self.max_cache_size = max(1, int(max_cache_size))
        self._cache: dict[str, list[float]] = {}

    async def embed(self, text: str) -> list[float]:
        key = hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.host}/api/embeddings",
                                     json={"model": self.model, "prompt": text})
            resp.raise_for_status()
            body = resp.json()
        vec = body.get("embedding")
        if not isinstance(vec, list) or not vec:
            raise RuntimeError(f"embeddings: невалидный ответ Ollama ({self.model})")
        out = [float(x) for x in vec]
        if len(self._cache) >= self.max_cache_size:
            # Простейшее вытеснение: ограниченный кэш, чтобы память не росла в длинных прогонах
            # (находка ТМ-6 глубокого код-ревью 30.12.2026).
            self._cache.clear()
        self._cache[key] = out
        return out


@dataclass
class TopicMatch:
    """Результат сопоставления темы с ранее усвоенным (провенанс для beliefs и журнала)."""
    matched_key: str | None
    match_kind: str                 # exact | semantic | word_anchor | new | embedding_unavailable
    similarity: float | None = None # только для semantic
    matched_text: str | None = None
    rules_version: str = MATCHING_RULES_VERSION
    unavailable_reason: str | None = None   # причина недоступности M2 (для провенанса)
    # Подтверждено ли сопоставление как основание для вердикта «противоречие» (правило v3,
    # PREREG-TOPIC-MATCHING-v3.md): exact и word_anchor подтверждены; semantic — только если
    # дополнительно сработал якорь по словам; new/embedding_unavailable — не подтверждены.
    confirmed: bool = False

    def to_dict(self) -> Row:
        return dict(matched_key=self.matched_key, match_kind=self.match_kind,
                    similarity=self.similarity,   # единая точность: без округления (ТМ-7)
                    matched_text=self.matched_text, rules_version=self.rules_version,
                    unavailable_reason=self.unavailable_reason, confirmed=self.confirmed)


async def match_topic(
    *,
    new_key: str,
    new_text: str,
    belief_texts: Mapping[str, str],
    embeddings: EmbeddingsClient | None = None,
    threshold: float = SEMANTIC_THRESHOLD,
) -> TopicMatch:
    """Сопоставляет тему нового утверждения с ранее усвоенными темами одного scope.

    belief_texts: {key: "<тема>: <summary утверждения>"} — тексты прежних beliefs.
    Порядок правил M1 -> M2 -> M3 -> new строго соответствует предрегистрации.
    """
    norm_new = normalize_key(new_key)
    # --- M1: точное совпадение нормализованного ключа ---
    for key, text in belief_texts.items():
        if normalize_key(key) == norm_new:
            return TopicMatch(matched_key=key, match_kind="exact", matched_text=text, confirmed=True)

    # --- M2: семантическая близость эмбеддингов ---
    embedding_unavailable = False
    unavailable_reason: str | None = None
    if embeddings is not None and belief_texts:
        try:
            new_vec = await embeddings.embed(new_text)
            best_key: str | None = None
            best_sim = -1.0
            for key, text in belief_texts.items():
                sim = cosine(new_vec, await embeddings.embed(text))
                if sim > best_sim:
                    best_sim, best_key = sim, key
            if best_key is not None and best_sim >= threshold:
                matched_text = belief_texts[best_key]
                # Правило v3 (решение Дона 30.12.2026): семантическое сопоставление объединяет
                # beliefs, но само по себе противоречия не создаёт. Подтверждением для вердикта
                # «противоречие» служит дополнительный якорь по словам (M3).
                confirmed = word_anchor_match(new_text, matched_text)
                return TopicMatch(matched_key=best_key, match_kind="semantic",
                                  similarity=best_sim, matched_text=matched_text, confirmed=confirmed)
        except (httpx.HTTPError, httpx.TimeoutException, RuntimeError) as exc:
            # Суженный except: транспортные сбои и сбои сервиса эмбеддингов (находка ТМ-5
            # глубокого код-ревью 30.12.2026). Раньше широкий except маскировал дефекты кода
            # (TypeError/KeyError) под «недоступность эмбеддингов» без следа.
            embedding_unavailable = True
            unavailable_reason = f"{type(exc).__name__}: {exc}"
    elif embeddings is None and belief_texts:
        embedding_unavailable = True   # клиент не передан: семантическое правило неприменимо
        unavailable_reason = "embeddings client not provided"

    # --- M3: якорь по словам ---
    for key, text in belief_texts.items():
        if word_anchor_match(new_text, text):
            return TopicMatch(matched_key=key, match_kind="word_anchor", matched_text=text, confirmed=True)

    if embedding_unavailable and belief_texts:
        return TopicMatch(matched_key=None, match_kind="embedding_unavailable",
                          unavailable_reason=unavailable_reason)
    return TopicMatch(matched_key=None, match_kind="new")
