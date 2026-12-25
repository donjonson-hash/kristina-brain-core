"""A small closed grammar for reported locations. Never contributes a room observation."""
from __future__ import annotations

import hashlib
import re
from typing import Any

Row = dict[str, Any]
ITEMS = {"book": ("книга", "книгу"), "map": ("карта", "карту"), "letter": ("письмо", "письмо")}
PLACES = {"shelf": ("на полке", "на полку"), "drawer": ("в ящике", "в ящик"), "table": ("на столе", "на стол")}


def digest(phrase: str) -> str:
    return hashlib.sha256(phrase.encode()).hexdigest()


def grammar() -> dict[str, tuple[str, str, bool]]:
    rules = {}
    for subject, (noun, obj) in ITEMS.items():
        for place, (where, destination) in PLACES.items():
            for verb in ("находится ", "лежит ", "стоит ", ""):
                for phrase in (f"{noun} {verb}{where}", f"{where} {verb}{noun}"):
                    rules[phrase] = (subject, place, False)
            for move in ("переложили", "перенесли", "положили", "поставили"):
                for phrase in (f"{obj} {move} {destination}", f"{move} {obj} {destination}"):
                    rules[phrase] = (subject, place, True)
    return rules


RULES = grammar()
BY_HASH = {digest(k): v for k, v in RULES.items()}


def parse(text: str) -> tuple[list[str], list[str], set[str]]:
    """Keep lexical hashes for compatibility. Only whole declarative clauses license a claim."""
    parts, claims, other = [], [], set()
    for match in re.finditer(r"([^.!?…\n]+)([.!?…\n]*)", text.casefold()):
        raw, end = match.groups()
        words = re.findall(r"[^\W_]+", raw)
        if not words:
            continue
        key = digest(" ".join(words))
        parts.append(key)
        if "?" not in end and "…" not in end and " ".join(raw.split()) in RULES:
            claims.append(key)
        else:
            other.add(key)
    return parts, claims, other


class Memory:
    def __init__(self) -> None:
        self.locations: dict[str, str] = {}
        self.history: list[Row] = []
        self.editions: set[tuple[str, tuple[str, ...]]] = set()

    def apply(self, document: str, claims: list[str]) -> tuple[list[Row], bool]:
        """Reading an unchanged account again cannot repeat its past movements."""
        sequence = tuple(BY_HASH[key] for key in claims)
        edition = document, tuple(claims)
        if edition in self.editions:
            return [], True
        self.editions.add(edition)
        facts = []
        for subject, place, moved in sequence:
            previous = self.locations.get(subject)
            if previous is None:
                status = "new"
            elif previous == place:
                status = "confirmed"
            elif moved:
                status = "changed"
            else:
                status = "conflict"
            if status != "conflict":
                self.locations[subject] = place
            facts.append(dict(subject=subject, place=place, status=status, previous=previous,
                              current=self.locations[subject]))
        return facts, False
