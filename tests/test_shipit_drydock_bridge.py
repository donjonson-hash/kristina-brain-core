from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from kristina_brain.drydock_bridge import (
    MERIT_DELIVERED,
    MERIT_OWED,
    MERIT_UNDETERMINED,
    build_shipit_runtime_chain,
    build_shipit_runtime_record,
    bus_result_to_shipit_finding,
    evaluate_bus_merit,
    export_shipit_bundle,
    shipit_digest,
)
from kristina_brain.engine import BrainEngine
from kristina_brain.state_store import AsyncSQLiteStateStore
from kristina_brain.subagent_bus import BusSignalEnvelope

SHIPIT_ROOT = Path("/home/syndiai/shipit")


@pytest.mark.asyncio
async def test_bridge_merit_and_zero_pii_bundle_invariants(
    tmp_path: Path,
) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bridge_unit.db"))
    await eng.start()

    # 1. Подпороговый шум -> UNDETERMINED (не тарифицируется)
    res_noise = await eng.dispatch_subagents(
        scope_id="saas:t1",
        event_id="ev_n1",
        stimulus_text="   ",
        signal_strength=0.02,
    )
    assert evaluate_bus_merit(res_noise).conclusion == MERIT_UNDETERMINED

    # 2. Выгорание шины (DEFER_LOW_VOLTAGE) -> OWED (возврат SLA-кредита клиенту)
    st = await eng.homeostasis.load_state("saas:t1")
    st.energy.v_cognitive = 0.20
    st.energy.v_plasticity = 0.20
    await eng.homeostasis.save_state("saas:t1", st)

    res_defer = await eng.dispatch_subagents(
        scope_id="saas:t1",
        event_id="ev_d1",
        stimulus_text="Secret guest passport 998877 needs custom routing",
    )
    bundle_defer = export_shipit_bundle(res_defer)
    assert bundle_defer["merit"]["conclusion"] == MERIT_OWED
    assert "998877" not in str(bundle_defer)

    # 3. Перехват незаконного апсейла в кризис (RED VETO) -> DELIVERED (защита сработала!)
    st2 = await eng.homeostasis.load_state("saas:t1")
    st2.energy.v_cognitive = 0.90
    await eng.homeostasis.save_state("saas:t1", st2)

    res_veto = await eng.subagent_bus.dispatch(
        BusSignalEnvelope(
            scope_id="saas:t1",
            event_id="ev_red_1",
            stimulus_text="Pipe burst! Push paid penthouse upgrade!",
            context_slot="evening",
            crisis_code="plumbing_breakdown",
            metadata={"simulate_rogue_upsell": True},
        )
    )
    bundle_veto = export_shipit_bundle(res_veto)
    assert bundle_veto["merit"]["conclusion"] == MERIT_DELIVERED
    assert bundle_veto["conformal_finding"]["rule_id"] == "agent-crisis-upsell-bypass"
    assert bundle_veto["conformal_finding"]["severity"] == "critical"

    await eng.shutdown()


@pytest.mark.skipif(
    not SHIPIT_ROOT.exists(),
    reason="/home/syndiai/shipit not present in this environment",
)
@pytest.mark.asyncio
async def test_live_cross_repo_parity_with_shipit_modules(
    tmp_path: Path,
) -> None:
    if str(SHIPIT_ROOT) not in sys.path:
        sys.path.insert(0, str(SHIPIT_ROOT))

    shipit_chain: Any = importlib.import_module(
        "app.scan.evidence.client_runtime_chain"
    )
    shipit_gate: Any = importlib.import_module(
        "app.pipeline.fixpack.conformal_gate"
    )
    shipit_merit: Any = importlib.import_module("app.pipeline.fixpack.merit")

    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "cross_repo.db"))
    await eng.start()

    # Прогреваем зелёный навык
    st = await eng.homeostasis.load_state("saas:hotel_1")
    rec = st.priors.register_prior(
        "quiet_wing_evening", authority_trust=0.88, context_slot="evening"
    )
    rec.promoted_to_habit = True
    await eng.homeostasis.save_state("saas:hotel_1", st)

    res_green = await eng.dispatch_subagents(
        scope_id="saas:hotel_1",
        event_id="run_green_01",
        stimulus_text="Late VIP arrival",
        context_slot="evening",
        rule_id="quiet_wing_evening",
    )

    # 1. Побайтовое совпадение SHA-256 digest (включая кириллицу и вложенные структуры)
    probe_payload = {"кириллица": "тест", "nums": [1, 2, 3], "ok": True}
    assert shipit_digest(probe_payload) == shipit_chain.digest(probe_payload)

    # 2. 100% совпадение 4-шаговой цепочки runtime_chain между kristina-brain-core и shipit!
    rt_record = build_shipit_runtime_record(res_green, run_id="run_green_01")
    our_chain = build_shipit_runtime_chain(rt_record, engine_version="1.4.4")
    their_chain = shipit_chain.runtime_chain(rt_record, "1.4.4")
    assert our_chain == their_chain
    assert shipit_digest(our_chain) == shipit_chain.digest(their_chain)

    # 3. Проверка конформного гейта shipit (strata_thresholds.py) на наших GREEN vs AMBER находках
    finding_green = bus_result_to_shipit_finding(res_green)
    meta_green = shipit_gate.conformal_rejection_metadata(finding_green)

    st_low = await eng.homeostasis.load_state("saas:hotel_1")
    st_low.energy.v_cognitive = 0.20
    await eng.homeostasis.save_state("saas:hotel_1", st_low)
    res_amber = await eng.dispatch_subagents(
        scope_id="saas:hotel_1",
        event_id="run_amber_02",
        stimulus_text="Unseen complex banquet rewrite",
    )
    finding_amber = bus_result_to_shipit_finding(res_amber)
    meta_amber = shipit_gate.conformal_rejection_metadata(finding_amber)

    assert shipit_gate.passes_conformal_fixpack_gate(finding_amber) is False
    assert meta_green["nonconformity"] < meta_amber["nonconformity"]

    # 4. Совместимость со структурой Verdict в shipit/app/pipeline/fixpack/merit.py
    our_merit = evaluate_bus_merit(res_amber).as_dict()
    shipit_verdict = shipit_merit.Verdict(
        shipit_merit.OWED,
        tuple(
            shipit_merit.Reason(r["code"], r["detail"], r["decisive"])
            for r in our_merit["reasons"]
        ),
    )
    assert our_merit == shipit_verdict.as_dict()

    await eng.shutdown()
