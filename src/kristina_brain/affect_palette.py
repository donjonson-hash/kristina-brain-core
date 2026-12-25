"""Read-only reaction coefficients for offline replay.

The five families use the local fast and slow tables. The 25 specific profiles
retain the names and weights of the experimental robot palette at 094d071.
https://github.com/donjonson-hash/brain-core-embodiment-lab/blob/094d071c52240bc98581b9cf51656e4e6af42a59/src/kristina_brain/scene_reactions.py
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .affect_shadow import Assessment
from .emotions import REACTION_DELTAS
from .modes import EVENT_KIND_DELTAS


@dataclass(frozen=True, slots=True)
class Profile:
    label: str
    family: str
    fast: Mapping[str, float]
    slow: Mapping[str, float]

    def __post_init__(self) -> None:
        # Copy before wrapping so an update to a source table cannot affect replay.
        object.__setattr__(self, "fast", MappingProxyType(dict(self.fast)))
        object.__setattr__(self, "slow", MappingProxyType(dict(self.slow)))


def _base(name: str, label: str) -> Profile:
    return Profile(label, name, REACTION_DELTAS[name], EVENT_KIND_DELTAS[name])


PALETTE: Mapping[str, Profile] = MappingProxyType(
    {
        "neutral": _base("neutral", "нейтрально"),
        "curiosity": _base("curiosity", "любопытство"),
        "warmth": _base("warmth", "тепло"),
        "concern": _base("concern", "беспокойство"),
        "frustration": _base("frustration", "фрустрация"),
        "surprise": Profile(
            "удивление",
            "curiosity",
            {"curiosity": 0.08, "energy": 0.08},
            {"creativity_357": 0.03, "agency_exec": 0.02},
        ),
        "confusion": Profile(
            "растерянность",
            "concern",
            {"curiosity": 0.07, "anxiety": 0.06, "energy": -0.04},
            {"self_critique": 0.04, "crisis_957": 0.02},
        ),
        "wariness": Profile(
            "настороженность",
            "concern",
            {"anxiety": 0.08, "curiosity": 0.06, "happiness": -0.02},
            {"withdrawal_147": 0.04, "self_critique": 0.02},
        ),
        "fear": Profile(
            "страх",
            "concern",
            {"anxiety": 0.16, "energy": 0.03, "happiness": -0.07, "curiosity": -0.03},
            {"crisis_957": 0.08, "withdrawal_147": 0.04},
        ),
        "shock": Profile(
            "потрясение",
            "concern",
            {"anxiety": 0.17, "energy": -0.07, "curiosity": -0.06, "happiness": -0.09},
            {"crisis_957": 0.10, "social_overload": 0.05},
        ),
        "anger": Profile(
            "гнев",
            "frustration",
            {"irritation": 0.18, "energy": 0.06, "happiness": -0.08},
            {"social_overload": 0.08, "crisis_957": 0.05},
        ),
        "shame": Profile(
            "стыд",
            "concern",
            {"anxiety": 0.08, "happiness": -0.08, "loneliness": 0.05},
            {"self_critique": 0.08, "withdrawal_147": 0.06},
        ),
        "sadness": Profile(
            "грусть",
            "concern",
            {"happiness": -0.10, "energy": -0.04, "loneliness": 0.04},
            {"withdrawal_147": 0.03, "empathy_963": 0.02},
        ),
        "grief": Profile(
            "горе утраты",
            "concern",
            {"happiness": -0.15, "energy": -0.08, "loneliness": 0.08, "anxiety": 0.03},
            {"crisis_957": 0.07, "withdrawal_147": 0.05, "empathy_963": 0.03},
        ),
        "disappointment": Profile(
            "разочарование",
            "frustration",
            {"happiness": -0.08, "energy": -0.03, "irritation": 0.04},
            {"withdrawal_147": 0.04, "self_critique": 0.03},
        ),
        "relief": Profile(
            "облегчение",
            "warmth",
            {"anxiety": -0.15, "irritation": -0.05, "happiness": 0.06},
            {"crisis_957": -0.08, "social_overload": -0.04},
        ),
        "hope": Profile(
            "надежда",
            "curiosity",
            {"happiness": 0.07, "curiosity": 0.06, "energy": 0.04, "anxiety": -0.03},
            {"agency_exec": 0.04, "crisis_957": -0.03},
        ),
        "joy": Profile(
            "радость",
            "warmth",
            {"happiness": 0.16, "energy": 0.08, "creativity": 0.04, "anxiety": -0.04},
            {"creativity_357": 0.05, "crisis_957": -0.04},
        ),
        "gratitude": Profile(
            "благодарность",
            "warmth",
            {"happiness": 0.10, "loneliness": -0.09, "anxiety": -0.04},
            {"empathy_963": 0.06, "withdrawal_147": -0.05},
        ),
        "compassion": Profile(
            "сострадание",
            "warmth",
            {"anxiety": 0.03, "happiness": -0.02, "loneliness": -0.04},
            {"empathy_963": 0.09, "withdrawal_147": -0.02},
        ),
        "affection": Profile(
            "нежность",
            "warmth",
            {"happiness": 0.11, "loneliness": -0.12, "irritation": -0.06},
            {"empathy_963": 0.07, "withdrawal_147": -0.06},
        ),
        "pride": Profile(
            "гордость",
            "warmth",
            {"happiness": 0.12, "energy": 0.06, "anxiety": -0.03},
            {"agency_exec": 0.06, "validation_need": -0.03},
        ),
        "interest": Profile(
            "интерес",
            "curiosity",
            {"curiosity": 0.12, "energy": 0.03, "creativity": 0.04},
            {"creativity_357": 0.03, "aesthetic_drive": 0.03},
        ),
        "apprehension": Profile(
            "опасение",
            "concern",
            {"anxiety": 0.09, "happiness": -0.03, "energy": -0.02},
            {"crisis_957": 0.03, "withdrawal_147": 0.02},
        ),
        "irritation": Profile(
            "раздражение",
            "frustration",
            {"irritation": 0.11, "energy": -0.02, "happiness": -0.04},
            {"social_overload": 0.04, "withdrawal_147": 0.03},
        ),
        "guilt": Profile(
            "чувство вины",
            "concern",
            {"anxiety": 0.09, "happiness": -0.08, "energy": -0.03},
            {"self_critique": 0.08, "empathy_963": 0.04},
        ),
        "regret": Profile(
            "сожаление",
            "concern",
            {"happiness": -0.07, "energy": -0.03, "anxiety": 0.03},
            {"self_critique": 0.05, "withdrawal_147": 0.01},
        ),
        "moral_conflict": Profile(
            "нравственный конфликт",
            "concern",
            {"anxiety": 0.08, "happiness": -0.04, "curiosity": 0.03, "energy": -0.04},
            {"self_critique": 0.06, "crisis_957": 0.03},
        ),
        "embarrassment": Profile(
            "смущение",
            "concern",
            {"anxiety": 0.05, "happiness": -0.03, "loneliness": 0.02},
            {"self_critique": 0.03, "withdrawal_147": 0.03},
        ),
        "remorse": Profile(
            "раскаяние",
            "concern",
            {"anxiety": 0.07, "happiness": -0.11, "energy": -0.05},
            {"self_critique": 0.09, "empathy_963": 0.07},
        ),
    }
)


def resolve(part: Assessment) -> str | None:
    """Preserve specific labels before aliases, with the legacy target rule for frustration."""
    if part.raw is not None:
        name = part.raw.lower()
        if name in PALETTE and not (name == "frustration" and part.aimed_at_self is False):
            return name
    return part.final
