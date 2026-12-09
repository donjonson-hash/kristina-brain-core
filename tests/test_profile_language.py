"""Profile language: state lines for LLMs are English by default, Russian on request."""

from __future__ import annotations

import dataclasses
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.profile import DEFAULT_PROFILE, PersonaProfile

CYRILLIC = re.compile("[А-Яа-яЁё]")
NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _where(location: str, tz: str) -> Appraisal:
    return Appraisal(
        reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection="",
        detected_location=location, detected_timezone=tz, environment_cue="rain",
    )


async def _lines(tmp_path: Path, profile: PersonaProfile) -> dict[str, Any]:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / f"{profile.language}.db"), profile=profile,
                      clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        res = await eng.ingest_message(scope_id="u:1", event_id="e1", user_input="hi",
                                       explicit_appraisal=_where("Tokyo", "Asia/Tokyo"))
        tick = await eng.heartbeat_tick("u:1")
        state = await eng.emotions.get_emotional_state("u:1", profile=profile)
        return {"for_llm": state["for_llm"], "mood": state["mood_description"],
                "world": res["world_anchor"]["prompt_line"], "tick_for_llm": tick["fast_state_for_llm"]}
    finally:
        await eng.shutdown()


def test_language_defaults_to_english_and_is_validated() -> None:
    assert DEFAULT_PROFILE.language == "en"
    base = {"persona_id": "p", "display_name": "P", "timezone": "UTC"}
    assert PersonaProfile.from_dict(base).language == "en"
    assert PersonaProfile.from_dict({**base, "language": "ru"}).language == "ru"
    with pytest.raises(ValueError):
        dataclasses.replace(DEFAULT_PROFILE, language="de")


@pytest.mark.asyncio
async def test_english_profile_gives_english_state_lines(tmp_path: Path) -> None:
    lines = await _lines(tmp_path, DEFAULT_PROFILE)
    assert lines["for_llm"].startswith("Local time (UTC): 2026-12-01 12:00 (day). Mood: energy=")
    assert lines["world"].startswith("The other person's world: Tokyo (Asia/Tokyo), their local time 2026-12-01 21:00")
    assert "Their surroundings: rain." in lines["world"]
    for text in lines.values():
        assert not CYRILLIC.search(str(text)), text


@pytest.mark.asyncio
async def test_russian_profile_keeps_russian_state_lines(tmp_path: Path) -> None:
    lines = await _lines(tmp_path, dataclasses.replace(DEFAULT_PROFILE, language="ru"))
    assert lines["for_llm"].startswith("Локальное время (UTC)")
    assert lines["world"].startswith("Контекст мира собеседника: Tokyo")
    assert CYRILLIC.search(lines["mood"])


def test_tenant_chooses_language_through_its_default_character(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    with TestClient(app) as c:
        t = {"X-API-Key": c.post("/v1/admin/tenants", headers={"X-API-Key": "k"},
                                 json={"tenant_id": "acme"}).json()["api_key"]}
        ingest = {"scope_id": "u:1", "event_id": "e1", "user_input": "hi"}
        assert c.post("/v1/ingest", headers=t, json=ingest).status_code == 200
        assert c.get("/v1/state/u:1", headers=t).json()["fast_state"]["for_llm"].startswith("Local time")

        assert c.put("/v1/characters/__default__", headers=t, json={"language": "ru"}).status_code == 200
        assert c.get("/v1/state/u:1", headers=t).json()["fast_state"]["for_llm"].startswith("Локальное время")
        assert c.put("/v1/characters/__default__", headers=t, json={"language": "fr"}).status_code == 422
