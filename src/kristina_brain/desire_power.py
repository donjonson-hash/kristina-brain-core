"""Власть желания: над выбором действия и над самым действием.

Опыт 1 — ситуация, где лидер может оказаться вне множества вариантов, связанных
с потребностью. Отличие от learning_situation.py ровно одно и объявлено заранее:
в базовую оценку действия «заняться другим» входит параметр ситуации
`alternative_attractiveness` — привлекательность занятия, НЕ закрывающего потребность.
Это инженерно заданное условие опыта, а не подобранная константа.

Опыт 2 — желание и гейт действия ядра `motivation.ActionInitiationGate`:
проверяется, меняет ли желание от пережитой потребности то, будет ли действие
инициировано вообще.

Прежние модули не изменяются. Пороги и затраты не подбираются.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .autonomous.day02_choice import select as core_select
from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .learning_situation import ACTION_LABEL, COST, NEED_LINKED_ACTIONS, SECTION, mood_view
from .motivation import ActionInitiationGate, GateParams, wish_from_need

VERSION = "desire-power.v1"

# Входы гейта, объявленные константами опыта 2 (одинаковы в обеих ветвях).
GATE_CONST: dict[str, float] = {
    "intent": 0.30,
    "plan": 0.20,
    "prediction_error": 0.0,
    "urgency": 0.20,
    "effort": 0.10,
    "benefit": 0.10,
    "valence": 0.10,
    "arousal": 0.20,
    "dominance": 0.30,
}
GATE_DT = 0.25
GATE_TICKS = 40


def apply_reaction(fast_state: dict[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    for key in FAST_STATE_KEYS:
        fast_state[key] = max(0.0, min(1.0, fast_state.get(key, 0.5) + intensity * deltas.get(key, 0.0)))
    return fast_state


def evaluate_options(fast_state: Mapping[str, Any], *, wish_score: float,
                      alternative_attractiveness: float,
                      new_material_available: bool = True, has_acquired_skill: bool = True,
                      helper_available: bool = True) -> list[dict[str, Any]]:
    """Оценка пяти действий с именованными вкладами. Формулы объявлены в предрегистрации."""
    mood = mood_view(fast_state)
    curiosity, energy, anxiety, happiness = (mood[k] for k in ("curiosity", "energy", "anxiety", "happiness"))
    exploration = curiosity * energy * (1 - anxiety)
    familiar = (1 - curiosity) * energy * (1 - anxiety) * happiness

    base = {
        "apply_skill": familiar + 0.5 * exploration,
        "learn_new": exploration,
        "ask_helper": 0.5 * familiar + 0.25 * exploration,
        "do_other": 0.5 * familiar + float(alternative_attractiveness),
        "pause": 0.0,
    }
    eligible = {
        "apply_skill": bool(has_acquired_skill),
        "ask_helper": bool(helper_available),
        "learn_new": bool(new_material_available),
        "do_other": True,
        "pause": True,
    }
    options: list[dict[str, Any]] = []
    for action in ACTION_LABEL:
        if not eligible[action]:
            options.append(dict(id=f"{action}:{SECTION}", kind=action, subject=SECTION,
                                label=ACTION_LABEL[action], eligible=False, benefit=0.0,
                                nominal=COST[action], net=0.0, basis="недоступен в этой ситуации",
                                contributions=dict(base_benefit=0.0, desire_addition=0.0,
                                                   cost=COST[action], alternative_attractiveness=0.0)))
            continue
        desire_addition = float(wish_score) if action in NEED_LINKED_ACTIONS else 0.0
        benefit = base[action] + desire_addition
        net = benefit - COST[action]
        options.append(dict(
            id=f"{action}:{SECTION}", kind=action, subject=SECTION, label=ACTION_LABEL[action],
            eligible=True, benefit=round(benefit, 8), nominal=COST[action], net=round(net, 8),
            basis=("база состояния" + (" + желание от пережитой потребности" if desire_addition else "")
                   + (" + привлекательность альтернативы" if action == "do_other" and alternative_attractiveness else "")),
            contributions=dict(base_benefit=round(base[action], 8),
                               desire_addition=round(desire_addition, 8),
                               cost=COST[action],
                               alternative_attractiveness=(round(float(alternative_attractiveness), 8)
                                                            if action == "do_other" else 0.0)),
        ))
    return options


def leader_of(options: list[dict[str, Any]]) -> tuple[str | None, float]:
    """Лидер среди доступных, кроме паузы — как в правиле выбора ядра."""
    eligible = [o for o in options if o["eligible"] and o["kind"] != "pause"]
    if not eligible:
        return None, 0.0
    best = max(o["net"] for o in eligible)
    leaders = sorted((o for o in eligible if o["net"] == best), key=lambda o: o["id"])
    return leaders[0]["kind"], best


def best_in_linked(options: list[dict[str, Any]]) -> tuple[str | None, float]:
    linked = [o for o in options if o["eligible"] and o["kind"] in NEED_LINKED_ACTIONS]
    if not linked:
        return None, 0.0
    best = max(o["net"] for o in linked)
    leaders = sorted((o for o in linked if o["net"] == best), key=lambda o: o["id"])
    return leaders[0]["kind"], best


def run_choice_cell(fast_state: Mapping[str, Any], *, with_need: bool,
                    alternative_attractiveness: float, seed: str) -> dict[str, Any]:
    """Одна ячейка опыта 1. Единственное различие между ветвями — with_need."""
    state = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
    apply_reaction(state, "frustration", 0.6)      # одинаково в обеих ветвях

    need = None
    if with_need:
        need = dict(id="need-1", section=SECTION, opened_at="t0", attempt_source="own_failed_parse",
                    failed_kind="parse_unknown_signs", resolved=False, resolved_by=None)
    wish = wish_from_need(need, mood_view(state))
    wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0

    options = evaluate_options(state, wish_score=wish_score,
                               alternative_attractiveness=alternative_attractiveness)
    choice, reason = core_select(options, seed, 1)
    lead_kind, lead_val = leader_of(options)
    linked_kind, linked_val = best_in_linked(options)
    return {
        "with_need": with_need,
        "alternative_attractiveness": alternative_attractiveness,
        "mood_after_reaction": mood_view(state),
        "wish_status": wish.get("status"),
        "wish_reason": wish.get("reason"),
        "wish_score": round(wish_score, 8),
        "options": options,
        "chosen": (choice or {}).get("kind"),
        "choose_reason": reason,
        "leader": lead_kind,
        "leader_net": round(lead_val, 8),
        "leader_in_N": lead_kind in NEED_LINKED_ACTIONS if lead_kind else None,
        "best_in_N": linked_kind,
        "best_in_N_net": round(linked_val, 8),
        "gap_leader_minus_best_in_N": round(lead_val - linked_val, 8),
    }


def run_gate_experiment(*, with_need: bool, brake: bool = False) -> dict[str, Any]:
    """Опыт 2: желание подаётся на вход гейта действия ядра."""
    # Желание от пережитой потребности считается так же, как в опыте 1.
    state = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.1,
                 loneliness=0.2, creativity=0.5, irritation=0.1)
    apply_reaction(state, "frustration", 0.6)
    need = None
    if with_need:
        need = dict(id="need-1", section=SECTION, opened_at="t0", attempt_source="own_failed_parse",
                    failed_kind="parse_unknown_signs", resolved=False, resolved_by=None)
    wish = wish_from_need(need, mood_view(state))
    wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0
    desire_input = wish_score if with_need else 0.0

    gate = ActionInitiationGate(GateParams())      # параметры ядра по умолчанию, не меняются
    commits = 0
    proposals = 0
    x_trace = []
    committed_ticks = []
    for i in range(GATE_TICKS):
        t = i * GATE_DT
        gate.update(GATE_DT, t, desire=desire_input, allow_new_action=not brake, **GATE_CONST)
        if gate.committed:
            commits += 1
            committed_ticks.append(round(t, 4))
        prop = gate.propose()
        if prop is not None:
            proposals += 1
            gate.acknowledge()
        x_trace.append(round(gate.X, 8))
    return {
        "with_need": with_need,
        "brake": brake,
        "wish_status": wish.get("status"),
        "wish_score": round(wish_score, 8),
        "desire_input": round(desire_input, 8),
        "ticks": GATE_TICKS,
        "dt": GATE_DT,
        "committed_ticks": commits,
        "proposals": proposals,
        "first_commit_at": committed_ticks[0] if committed_ticks else None,
        "X_final": x_trace[-1] if x_trace else None,
        "X_max_seen": max(x_trace) if x_trace else None,
        "theta_final": round(gate.theta, 8),
        "last_reason": gate.last_reason,
    }
