"""Character sheets: a character per persona (ADR-0003).

The brain's architecture is shared; each character has its own temperament. A sheet
is a *partial* ``PersonaProfile``: fields it does not set are inherited, in order,
from the character of the bound soul (``affect_scope``), the tenant default
(``__default__`` in the scope's tenant namespace) and finally the engine profile.

``template`` starts a sheet from a vertical pack (``game_npc``, ``ai_companion``,
``b2b_csm``) instead of the parent; the sheet's own fields still win.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from .packs import load_vertical_pack
from .profile import BigFiveTraits, PersonaProfile

DEFAULT_CHARACTER_ID = "__default__"
TENANT_PREFIX = "t$"
TEMPLATE_KEY = "template"
SHEET_FIELDS = frozenset(f.name for f in dataclasses.fields(PersonaProfile)) | {TEMPLATE_KEY}
_TRAIT_FIELDS = frozenset(f.name for f in dataclasses.fields(BigFiveTraits))


def profile_to_dict(profile: PersonaProfile) -> dict[str, Any]:
    """Full, JSON-safe dict that ``PersonaProfile.from_dict`` turns back into an equal profile."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(profile):
        value = getattr(profile, f.name)
        if f.name == "traits":
            value = value.to_dict()
        elif f.name == "custom_modes":
            value = {k: {"baseline": v.baseline, "half_life_hours": v.half_life_hours} for k, v in value.items()}
        elif isinstance(value, tuple):
            value = list(value)
        out[f.name] = value
    return out


def tenant_default_id(scope_or_character_id: str) -> str:
    """``__default__`` in the same tenant namespace (``t$<tenant>$``) as the given id."""
    raw = scope_or_character_id
    if raw.startswith(TENANT_PREFIX):
        end = raw.find("$", len(TENANT_PREFIX))
        if end > 0:
            return raw[: end + 1] + DEFAULT_CHARACTER_ID
    return DEFAULT_CHARACTER_ID


def is_default_id(character_id: str) -> bool:
    return character_id == tenant_default_id(character_id)


def validate_sheet(sheet: Mapping[str, Any]) -> dict[str, Any]:
    """Shape check of a sheet (field names, traits keys, template name); values are checked on compose."""
    if not isinstance(sheet, Mapping):
        raise ValueError("A character sheet must be an object")
    unknown = sorted(set(sheet) - SHEET_FIELDS)
    if unknown:
        raise ValueError(f"Unknown character fields: {unknown}")
    traits = sheet.get("traits")
    if traits is not None:
        if not isinstance(traits, Mapping) or set(traits) - _TRAIT_FIELDS:
            raise ValueError(f"traits must only contain {sorted(_TRAIT_FIELDS)}")
    template = sheet.get(TEMPLATE_KEY)
    if template is not None:
        load_vertical_pack(str(template))  # raises ValueError for an unknown pack
    return dict(sheet)


def compose_profile(parent: PersonaProfile, sheet: Mapping[str, Any], *, character_id: str) -> PersonaProfile:
    """The effective profile of a character: ``sheet`` over ``parent`` (or over its template)."""
    clean = validate_sheet(sheet)
    template = clean.pop(TEMPLATE_KEY, None)
    base = load_vertical_pack(str(template)) if template is not None else parent
    merged = profile_to_dict(base)
    for key, value in clean.items():
        if key == "traits":
            merged["traits"] = {**merged["traits"], **dict(value)}
        elif key == "custom_modes" and isinstance(value, Mapping):
            merged["custom_modes"] = {**merged["custom_modes"], **{str(k): dict(v) for k, v in value.items()}}
        else:
            merged[key] = value
    if "persona_id" not in clean:
        merged["persona_id"] = character_id
    try:
        return PersonaProfile.from_dict(merged)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid character sheet: {exc}") from exc
