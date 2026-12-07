"""RFC 8785 receipts: interop with the BrainEngine SDK and backward compatibility.

`tests/fixtures/legacy_receipts_v1_6_0.json` holds a SubAgentBus receipt and a cognitive
chain produced by the pre-RFC-8785 code (commit 5889419, v1.6.0) with Cyrillic text and
small floats, so it exercises every place where the old digest differed.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from kristina_brain.drydock_math import (
    DIGEST_ALG_JCS,
    DIGEST_ALG_LEGACY,
    ChainRole,
    WorkerResult,
    canonical_digest,
    run_cognitive_chain,
    verify_cognitive_chain,
)
from kristina_brain.engine import BrainEngine
from kristina_brain.jcs import jcs_canonicalize
from kristina_brain.llm_provider import MessageDict
from kristina_brain.state_store import AsyncSQLiteStateStore
from kristina_brain.subagent_bus import verify_bus_receipt

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "legacy_receipts_v1_6_0.json").read_text(encoding="utf-8")
)

# Digest of this object computed independently with the `rfc8785` reference library.
INTEROP_OBJECT = {
    "scope_id": "отель:101",
    "decision": "APOLOGY_QUIET_ROOM",
    "p_value": 3.2e-07,
    "spent": 3.5e-05,
    "n": 10.0,
    "דּ": 1,
    "\U0001f600": 2,
}
INTEROP_CANONICAL = (
    '{"decision":"APOLOGY_QUIET_ROOM","n":10,"p_value":3.2e-7,"scope_id":"отель:101",'
    '"spent":0.000035,"\U0001f600":2,"דּ":1}'
)
INTEROP_SHA256 = "747f1ce5d3d8450987aff368463c1cd3cb7f9679348a9d770ac220d9fdac2494"

ROLES: tuple[ChainRole, ...] = ("detector", "researcher", "experimenter", "verifier")


class _CyrillicPFC:
    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        return (
            '{"decision": "APOLOGY_QUIET_ROOM", "upsell_blocked": true, "confidence": 0.9,'
            ' "response_text": "Приносим извинения, переселим вас в тихий номер."}'
        )

    async def aclose(self) -> None:
        return None


# -- canonical digest -------------------------------------------------------------------


def test_default_digest_is_rfc8785() -> None:
    assert jcs_canonicalize(INTEROP_OBJECT) == INTEROP_CANONICAL
    assert canonical_digest(INTEROP_OBJECT) == INTEROP_SHA256


def test_legacy_digest_is_still_available_and_differs() -> None:
    legacy = canonical_digest(INTEROP_OBJECT, alg=DIGEST_ALG_LEGACY)
    assert legacy != INTEROP_SHA256
    with pytest.raises(ValueError):
        canonical_digest(INTEROP_OBJECT, alg="sha1-whatever")


@pytest.mark.skipif(importlib.util.find_spec("brainengine") is None, reason="BrainEngine SDK not installed")
def test_digest_matches_brainengine_sdk() -> None:
    from brainengine import jcs_sha256 as sdk_jcs_sha256

    for obj in (INTEROP_OBJECT, FIXTURE["bus_receipt"], FIXTURE["chain"]["state"]):
        assert canonical_digest(obj) == sdk_jcs_sha256(obj)


# -- SubAgentBus receipts ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_bus_receipts_are_rfc8785_and_verify(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "jcs.db"), llm=_CyrillicPFC())
    await eng.start()
    try:
        res = await eng.dispatch_subagents(
            scope_id="отель:101",
            event_id="ev_новый_1",
            stimulus_text="Гость жалуется на шум за стеной",
            signal_strength=0.9,
        )
    finally:
        await eng.shutdown()
    data = res.to_dict()
    assert data["digest_alg"] == DIGEST_ALG_JCS
    assert verify_bus_receipt(res) is True
    assert verify_bus_receipt(json.loads(json.dumps(data, ensure_ascii=False))) is True  # JSON round trip

    relabeled = dict(data, digest_alg=DIGEST_ALG_LEGACY)
    assert verify_bus_receipt(relabeled) is False
    assert verify_bus_receipt({k: v for k, v in data.items() if k != "digest_alg"}) is False
    tampered = deepcopy(data)
    tampered["upsell_blocked"] = not tampered["upsell_blocked"]
    assert verify_bus_receipt(tampered) is False


def test_legacy_bus_receipt_without_digest_alg_still_verifies() -> None:
    legacy = deepcopy(FIXTURE["bus_receipt"])
    assert "digest_alg" not in legacy
    assert verify_bus_receipt(legacy) is True

    assert verify_bus_receipt(dict(legacy, digest_alg=DIGEST_ALG_JCS)) is False  # cannot be upgraded by a label
    tampered = deepcopy(legacy)
    tampered["decision"] = "PROMO_UPSELL_SPA"
    assert verify_bus_receipt(tampered) is False


@pytest.mark.parametrize(
    "garbage",
    [
        {"digest_alg": "md5", "hops": [{}]},
        {"digest_alg": DIGEST_ALG_JCS, "hops": [{"hop": 1, "agent": "thalamus_ingress"}]},
        {"hops": [{"hop": "x"}]},
        {"hops": "nope"},
        {},
    ],
)
def test_malformed_receipts_fail_closed(garbage: dict[str, Any]) -> None:
    assert verify_bus_receipt(garbage) is False


# -- cognitive chain -------------------------------------------------------------------


def _step(st: dict[str, Any]) -> WorkerResult:
    st["step"] = int(st["step"]) + 1
    st["note"] = "шаг " + str(st["step"])
    return st, "completed", "ok"


def test_new_chain_is_version_2_and_verifies() -> None:
    binding = {"scope_id": "отель:101", "pipeline": "дрейдок"}
    goals: dict[ChainRole, str] = {r: "цель " + r for r in ROLES}
    state = run_cognitive_chain(
        {"scope_id": "отель:101", "step": 0, "note": "", "p_value": 3.2e-07},
        binding=binding,
        workers=dict.fromkeys(ROLES, _step),
        allowed_fields={r: {"step", "note"} for r in ROLES},
        goals=goals,
    )
    assert state["cognitive_chain"]["version"] == 2
    assert verify_cognitive_chain(state, binding=binding, goals=goals) is True
    roundtrip = json.loads(json.dumps(state, ensure_ascii=False))
    assert verify_cognitive_chain(roundtrip, binding=binding, goals=goals) is True

    downgraded = deepcopy(state)
    downgraded["cognitive_chain"]["version"] = 1
    assert verify_cognitive_chain(downgraded, binding=binding, goals=goals) is False


def test_legacy_v1_chain_still_verifies() -> None:
    chain = FIXTURE["chain"]
    state, binding, goals = deepcopy(chain["state"]), chain["binding"], chain["goals"]
    assert state["cognitive_chain"]["version"] == 1
    assert verify_cognitive_chain(state, binding=binding, goals=goals) is True

    state["note"] = "подмена"
    assert verify_cognitive_chain(state, binding=binding, goals=goals) is False
    upgraded = deepcopy(chain["state"])
    upgraded["cognitive_chain"]["version"] = 2
    assert verify_cognitive_chain(upgraded, binding=binding, goals=goals) is False


@pytest.mark.parametrize("version", [0, 3, True, "2", None])
def test_unknown_chain_versions_fail(version: Any) -> None:
    state = deepcopy(FIXTURE["chain"]["state"])
    state["cognitive_chain"]["version"] = version
    assert verify_cognitive_chain(state, binding=FIXTURE["chain"]["binding"], goals=FIXTURE["chain"]["goals"]) is False


def test_uncanonicalizable_chain_state_fails_instead_of_raising() -> None:
    state = deepcopy(FIXTURE["chain"]["state"])
    state["cognitive_chain"]["version"] = 2
    state["bad"] = {1: "non-string key"}
    assert verify_cognitive_chain(state, binding=FIXTURE["chain"]["binding"], goals=FIXTURE["chain"]["goals"]) is False
