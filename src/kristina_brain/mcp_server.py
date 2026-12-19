"""
Встроенный легковесный MCP-сервер (Model Context Protocol, JSON-RPC 2.0 поверх stdio)
без внешних тяжеловесных зависимостей.
Позволяет одной строкой конфига подключить BrainEngine к Hermes Agent (~/.hermes/config.yaml),
Claude Desktop, Cursor или любому MCP-совместимому агентному рантайму.

Инструменты (tools):
- brain_get_state: получить вектор 7 быстрых эмоций, 3 доминирующие медленные моды и строку контекста для LLM.
- brain_ingest_event: применить входящее событие с идемпотентностью по event_id.
- brain_preview_proactive: сравнить варианты решения без рабочего такта и отправки.
- brain_decide_proactive: выполнить такт политики проактивности/тишины и записать shadow-телеметрию.
- brain_confirm_proactive_delivery: подтвердить доставку по квитанции транспорта.
- brain_cancel_proactive_slot: закрыть резерв после отмены отправки.
- brain_shadow_summary: получить сводку расхождений ShadowDecisionReport без PII.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from pydantic import Field

from ._version import __version__
from .appraisal import Appraisal
from .drydock_bridge import export_shipit_bundle
from .engine import BrainEngine
from .homeostasis import NeurotransmitterPool, NociceptivePulse
from .llm_provider import FailoverLLMProvider, LLMProvider, OllamaChatProvider
from .packs import load_vertical_pack
from .postgres_store import create_state_store
from .preview import PreviewRequest
from .profile import DEFAULT_PROFILE, PersonaProfile
from .subagent_bus import verify_bus_receipt


class _PreviewArguments(PreviewRequest):
    scope_id: str = Field(default="default", pattern=r"\S")


MCP_TOOLS_SCHEMA = [
    {
        "name": "brain_get_state",
        "description": "Read fast 7-axis emotional state, top 3 slow organism modes, and prompt modulation text for a scope_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
            },
        },
    },
    {
        "name": "brain_ingest_event",
        "description": "Idempotently apply a user/environment event to fast emotions, 12 slow modes, and activity timers.",
        "inputSchema": {
            "type": "object",
            "required": ["scope_id", "event_id", "user_input"],
            "properties": {
                "scope_id": {"type": "string"},
                "event_id": {"type": "string"},
                "user_input": {"type": "string"},
                "reaction": {
                    "type": "string",
                    "enum": ["curiosity", "warmth", "concern", "frustration", "neutral"],
                },
                "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
                "reflection": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "brain_preview_proactive",
        "description": "Compare outreach decisions on one read-only snapshot. No live tick, reservation or delivery.",
        "inputSchema": _PreviewArguments.model_json_schema(),
    },
    {
        "name": "brain_decide_proactive",
        "description": "Run a live tick. commit_proactive_send reserves a slot. Use brain_preview_proactive for experiments.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "commit_proactive_send": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "brain_confirm_proactive_delivery",
        "description": "Confirm delivery using a real transport receipt. Retry with the same reservation_id and delivery_id.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["scope_id", "reservation_id", "delivery_id"],
            "properties": {
                "scope_id": {"type": "string", "minLength": 1},
                "reservation_id": {"type": "string", "minLength": 1, "maxLength": 256},
                "delivery_id": {"type": "string", "minLength": 1, "maxLength": 256},
            },
        },
    },
    {
        "name": "brain_cancel_proactive_slot",
        "description": "Close a reservation when sending was cancelled or delivery definitively failed.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["scope_id", "reservation_id"],
            "properties": {
                "scope_id": {"type": "string", "minLength": 1},
                "reservation_id": {"type": "string", "minLength": 1, "maxLength": 256},
            },
        },
    },
    {
        "name": "brain_get_world_context",
        "description": "Return counterparty physical location, resolved IANA timezone, dual-clock offset, and sensory environment cues.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
            },
        },
    },
    {
        "name": "brain_record_reply",
        "description": "Validate an outgoing assistant reply against repeated-question guard and record open questions / proactive turn count.",
        "inputSchema": {
            "type": "object",
            "required": ["scope_id", "reply_id", "reply_text"],
            "properties": {
                "scope_id": {"type": "string"},
                "reply_id": {"type": "string"},
                "reply_text": {"type": "string"},
                "is_proactive": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "brain_schedule_intention",
        "description": "Schedule a durable background intention for a scope_id if no active intention is currently running.",
        "inputSchema": {
            "type": "object",
            "required": ["scope_id", "source_event_id", "kind", "topic"],
            "properties": {
                "scope_id": {"type": "string"},
                "source_event_id": {"type": "string"},
                "kind": {"type": "string"},
                "topic": {"type": "string"},
                "ttl_minutes": {"type": "integer", "minimum": 1, "maximum": 10080, "default": 45},
            },
        },
    },
    {
        "name": "brain_list_intentions",
        "description": "List durable background intentions and their statuses for a scope_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
        },
    },
    {
        "name": "brain_save_artifact",
        "description": "Save or update a persistent creative draft/project artifact so the agent quotes consistent excerpts across weeks.",
        "inputSchema": {
            "type": "object",
            "required": ["scope_id", "artifact_id", "title", "excerpt"],
            "properties": {
                "scope_id": {"type": "string"},
                "artifact_id": {"type": "string"},
                "title": {"type": "string"},
                "excerpt": {"type": "string"},
                "status_note": {"type": "string", "default": "черновик в работе"},
            },
        },
    },
    {
        "name": "brain_list_artifacts",
        "description": "List saved creative drafts and project artifacts for a scope_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
        },
    },
    {
        "name": "brain_pulse_synapses",
        "description": "Fire deterministic non-LLM sensory stimuli into the synaptic network and return neurotransmitter levels and opened motor gates.",
        "inputSchema": {
            "type": "object",
            "required": ["scope_id", "stimuli"],
            "properties": {
                "scope_id": {"type": "string"},
                "stimuli": {"type": "object"},
            },
        },
    },
    {
        "name": "brain_sleep_consolidate",
        "description": "Run nightly Hebbian synaptic plasticity, slow baseline drift, and REM dream-seed extraction for a scope_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "reward_signal": {"type": "number", "minimum": -1.0, "maximum": 1.0, "default": 0.0},
            },
        },
    },
    {
        "name": "brain_shadow_summary",
        "description": "Return aggregated A/B divergence metrics between fast-only baseline and 12 slow organism modes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_hours": {"type": "integer", "minimum": 1, "maximum": 720, "default": 24},
            },
        },
    },
    {
        "name": "brain_subagent_dispatch",
        "description": "Route a stimulus through the 5-region SubAgentBus (Thalamus -> Amygdala -> Cerebellum -> PFC -> Drydock Arbitrator) with 3-rail energy gating and SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "event_id": {"type": "string"},
                "stimulus_text": {"type": "string"},
                "context_slot": {"type": "string", "enum": ["day", "evening", "any"], "default": "day"},
                "rule_id": {"type": "string"},
                "signal_strength": {"type": "number", "default": 0.75},
                "crisis_code": {"type": "string"},
            },
            "required": ["event_id", "stimulus_text"],
        },
    },
    {
        "name": "brain_homeostasis_status",
        "description": "Inspect or reset persistent 3-rail voltage homeostasis (V_vital, V_cognitive, V_plasticity, V_surge_reserve), CVI, regime, and last SubAgentBus summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "action": {"type": "string", "enum": ["inspect", "reset"], "default": "inspect"},
            },
        },
    },
    {
        "name": "brain_manage_priors",
        "description": "Register epistemic priors, record experiential outcomes (RPE + nociceptive pain), or list compiled day/evening habits for a scope.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "operation": {"type": "string", "enum": ["list", "register", "record_outcome"], "default": "list"},
                "prior_id": {"type": "string"},
                "authority_trust": {"type": "number", "default": 0.78},
                "context_slot": {"type": "string", "enum": ["day", "evening", "any"], "default": "any"},
                "is_hard_invariant": {"type": "boolean", "default": False},
                "reward_rpe": {"type": "number", "default": 0.8},
                "pain_intensity": {"type": "number", "default": 0.0},
                "causal_hash": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "brain_export_shipit_bundle",
        "description": "Run SubAgentBus and export a Zero-PII Shipit Drydock SaaS bundle (4-role client_runtime_chain, conformal finding, and 3-valued Merit).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope_id": {"type": "string", "default": "default"},
                "event_id": {"type": "string"},
                "stimulus_text": {"type": "string"},
                "context_slot": {"type": "string", "enum": ["day", "evening", "any"], "default": "day"},
                "rule_id": {"type": "string"},
                "crisis_code": {"type": "string"},
            },
            "required": ["event_id", "stimulus_text"],
        },
    },
    {
        "name": "brain_verify_bus_receipt",
        "description": "Cryptographically verify the 5-hop SHA-256 receipt of a SubAgentBus dispatch payload.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dispatch_payload": {"type": "object"},
            },
            "required": ["dispatch_payload"],
        },
    },
]


class BrainMCPServer:
    """Асинхронный обработчик JSON-RPC 2.0 запросов протокола MCP."""

    def __init__(self, engine: BrainEngine) -> None:
        self.engine = engine

    async def handle_rpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        # Notifications (без id) не требуют ответа
        if req_id is None:
            return None

        try:
            result: dict[str, Any]
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "serverInfo": {
                        "name": "kristina-brain-core",
                        "version": __version__,
                    },
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS_SCHEMA}
            elif method == "tools/call":
                tool_name = params.get("name")
                args = params.get("arguments") or {}
                try:
                    payload = await self._dispatch_tool(str(tool_name), args)
                except Exception as exc:
                    # Ошибка инструмента — уровень тула, а не протокола:
                    # result с isError=True (спецификация MCP, B.5.2).
                    result = {
                        "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                        "isError": True,
                    }
                else:
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    }
            elif method == "ping":
                result = {}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    async def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "brain_subagent_dispatch":
            scope_id = str(args.get("scope_id") or "default")
            res = await self.engine.dispatch_subagents(
                scope_id=scope_id,
                event_id=str(args["event_id"]),
                stimulus_text=str(args.get("stimulus_text", "")),
                context_slot=str(args.get("context_slot") or "day"),
                rule_id=str(args["rule_id"]) if args.get("rule_id") else None,
                signal_strength=float(args.get("signal_strength", 0.75)),
                crisis_code=str(args["crisis_code"]) if args.get("crisis_code") else None,
            )
            return res.to_dict()

        if name == "brain_homeostasis_status":
            scope_id = str(args.get("scope_id") or "default")
            if args.get("action") == "reset":
                await self.engine.homeostasis.reset_scope(scope_id)
            tm = await self.engine.homeostasis.get_telemetry(scope_id, chem_dict={})
            st = await self.engine.homeostasis.load_state(scope_id)
            compiled = [
                k for k, r in st.priors.priors.items() if r.promoted_to_habit and not r.archived
            ]
            return {
                "scope_id": scope_id,
                "homeostasis": tm,
                "compiled_habits": compiled,
                "active_priors_count": sum(1 for r in st.priors.priors.values() if not r.archived),
                "archived_priors_count": sum(1 for r in st.priors.priors.values() if r.archived),
                "last_subagent_bus": self.engine.subagent_bus.get_last_dispatch_summary(scope_id),
            }

        if name == "brain_manage_priors":
            scope_id = str(args.get("scope_id") or "default")
            op = str(args.get("operation") or "list")
            async with self.engine.homeostasis._lock_for(scope_id):
                st = await self.engine.homeostasis.load_state(scope_id)
                if op == "register":
                    pid = str(args["prior_id"])
                    rec = st.priors.register_prior(
                        pid,
                        authority_trust=float(args.get("authority_trust", 0.78)),
                        context_slot=str(args.get("context_slot") or "any"),
                        is_hard_invariant=bool(args.get("is_hard_invariant", False)),
                    )
                    await self.engine.homeostasis.save_state(scope_id, st)
                    return {"scope_id": scope_id, "registered": rec.to_dict()}
                if op == "record_outcome":
                    pid = str(args["prior_id"])
                    pain_val = float(args.get("pain_intensity", 0.0))
                    pulse: NociceptivePulse | None = None
                    if pain_val > 0.0:
                        nt = st.nt_override or NeurotransmitterPool()
                        pulse = NociceptivePulse(
                            source_id=scope_id,
                            causal_hash=str(args.get("causal_hash") or f"mcp_pain_{pid}"),
                            intensity=pain_val,
                        )
                        st.energy.inject_nociception(pulse, nt)
                        st.nt_override = nt
                    trust = st.priors.record_outcome(
                        pid,
                        reward_rpe=float(args.get("reward_rpe", 0.8)),
                        pain_pulse=pulse,
                    )
                    await self.engine.homeostasis.save_state(scope_id, st)
                    return {
                        "scope_id": scope_id,
                        "prior_id": pid,
                        "trust_weight": round(trust, 4),
                        "record": st.priors.priors[pid].to_dict(),
                    }
                return {
                    "scope_id": scope_id,
                    "synaptic_entropy": round(st.priors.synaptic_entropy(), 4),
                    "priors": {k: v.to_dict() for k, v in st.priors.priors.items()},
                }

        if name == "brain_export_shipit_bundle":
            scope_id = str(args.get("scope_id") or "default")
            bus_res = await self.engine.dispatch_subagents(
                scope_id=scope_id,
                event_id=str(args["event_id"]),
                stimulus_text=str(args.get("stimulus_text", "")),
                context_slot=str(args.get("context_slot") or "day"),
                rule_id=str(args["rule_id"]) if args.get("rule_id") else None,
                crisis_code=str(args["crisis_code"]) if args.get("crisis_code") else None,
            )
            return export_shipit_bundle(bus_res, run_id=str(args["event_id"]))

        if name == "brain_verify_bus_receipt":
            payload = args.get("dispatch_payload")
            valid = verify_bus_receipt(payload) if isinstance(payload, dict) else False
            return {"valid": valid}

        if name == "brain_get_state":
            scope_id = str(args.get("scope_id", "default"))
            fast = await self.engine.emotions.get_emotional_state(scope_id)
            dom = await self.engine.modes.dominant(scope_id, limit=3)
            return {
                "fast_state": fast,
                "dominant_slow_modes": [
                    {"name": m.name, "amplitude": m.amplitude, "baseline": m.baseline, "deviation": m.deviation}
                    for m in dom
                ],
            }

        if name == "brain_ingest_event":
            scope_id = str(args["scope_id"])
            event_id = str(args["event_id"])
            user_input = str(args["user_input"])
            explicit_reaction = args.get("reaction")
            appraisal = (
                Appraisal(
                    reaction=str(explicit_reaction),
                    intensity=float(args.get("intensity", 0.5)),
                    source_quote=user_input[:100],
                    interest_action="keep",
                    topic="mcp_event",
                    reflection=str(args.get("reflection", "")),
                )
                if explicit_reaction is not None or self.engine.appraiser is None
                else None
            )
            return await self.engine.ingest_message(
                scope_id=scope_id,
                event_id=event_id,
                user_input=user_input,
                explicit_appraisal=appraisal,
            )

        if name == "brain_preview_proactive":
            preview_args = _PreviewArguments.model_validate(args)
            return await self.engine.preview_proactive(
                preview_args.scope_id, **preview_args.model_dump(exclude={"scope_id"}, exclude_unset=True),
            )

        if name == "brain_decide_proactive":
            scope_id = str(args.get("scope_id", "default"))
            commit = args.get("commit_proactive_send", False)
            if not isinstance(commit, bool):
                raise ValueError("commit_proactive_send must be a boolean")
            return await self.engine.heartbeat_tick(scope_id, commit_proactive_send=commit)

        if name in ("brain_confirm_proactive_delivery", "brain_cancel_proactive_slot"):
            confirm = name == "brain_confirm_proactive_delivery"
            fields = {"scope_id", "reservation_id", "delivery_id"} if confirm else {"scope_id", "reservation_id"}
            if args.keys() != fields or not all(isinstance(v, str) and v.strip() for v in args.values()):
                raise ValueError(f"Expected non-empty strings for {sorted(fields)}")
            if confirm:
                return await self.engine.confirm_proactive_delivery(
                    args["scope_id"], reservation_id=args["reservation_id"], delivery_id=args["delivery_id"],
                )
            return await self.engine.cancel_proactive_slot(args["scope_id"], reservation_id=args["reservation_id"])

        if name == "brain_get_world_context":
            scope_id = str(args.get("scope_id", "default"))
            return await self.engine.get_world_context(scope_id)

        if name == "brain_record_reply":
            return await self.engine.record_assistant_reply(
                scope_id=str(args["scope_id"]),
                reply_id=str(args["reply_id"]),
                reply_text=str(args["reply_text"]),
                is_proactive=bool(args.get("is_proactive", False)),
            )

        if name == "brain_schedule_intention":
            created = await self.engine.intentions.schedule(
                scope_id=str(args["scope_id"]),
                source_event_id=str(args["source_event_id"]),
                kind=str(args["kind"]),
                topic=str(args["topic"]),
                ttl_minutes=int(args.get("ttl_minutes", 45)),
            )
            return {
                "scheduled": created is not None,
                "intention_id": created.intention_id if created else None,
                "status": created.status if created else "busy_or_duplicate",
            }

        if name == "brain_list_intentions":
            items = await self.engine.intentions.list_for_scope(
                str(args.get("scope_id", "default")),
                limit=int(args.get("limit", 10)),
            )
            return {
                "intentions": [
                    {
                        "intention_id": it.intention_id,
                        "kind": it.kind,
                        "topic": it.topic,
                        "status": it.status,
                        "due_at": it.due_at.isoformat(),
                        "result": it.result,
                        "reason": it.reason,
                    }
                    for it in items
                ]
            }

        if name == "brain_save_artifact":
            saved = await self.engine.save_artifact(
                scope_id=str(args["scope_id"]),
                artifact_id=str(args["artifact_id"]),
                title=str(args["title"]),
                excerpt=str(args["excerpt"]),
                status_note=str(args.get("status_note", "черновик в работе")),
            )
            return {
                "artifact_id": saved.artifact_id,
                "title": saved.title,
                "status_note": saved.status_note,
                "updated_at": saved.updated_at.isoformat(),
            }

        if name == "brain_list_artifacts":
            arts = await self.engine.get_artifacts(
                str(args.get("scope_id", "default")),
                limit=int(args.get("limit", 5)),
            )
            return {
                "artifacts": [
                    {
                        "artifact_id": a.artifact_id,
                        "title": a.title,
                        "excerpt": a.excerpt,
                        "status_note": a.status_note,
                        "updated_at": a.updated_at.isoformat(),
                    }
                    for a in arts
                ]
            }

        if name == "brain_pulse_synapses":
            raw_stim = args.get("stimuli") or {}
            stim_clean = {str(k): float(v) for k, v in raw_stim.items()} if isinstance(raw_stim, dict) else {}
            return await self.engine.pulse_synapses(str(args["scope_id"]), stim_clean)

        if name == "brain_sleep_consolidate":
            return await self.engine.run_sleep_consolidation(
                str(args.get("scope_id", "default")),
                reward_signal=float(args.get("reward_signal", 0.0)),
            )

        if name == "brain_shadow_summary":
            hours = int(args.get("window_hours", 24))
            return await self.engine.shadow_telemetry.summary(window_hours=hours)

        raise ValueError(f"Unknown tool: {name}")


def parse_request_line(line_str: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Разбор строки JSON-RPC: (request, None) либо (None, error-ответ -32700/-32600).

    Битая строка не убивает stdio-процесс (B.5.2): ошибка уходит ответом,
    цикл чтения продолжает работу.
    """
    try:
        req = json.loads(line_str)
    except ValueError as exc:  # включая json.JSONDecodeError
        return None, {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Parse error: {exc}"},
        }
    if not isinstance(req, dict):
        return None, {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request"},
        }
    return req, None


async def run_stdio_server() -> None:
    db_path = os.getenv("BRAIN_CORE_DB", "kristina_state.db")
    profile_path = os.getenv("BRAIN_CORE_PROFILE_JSON")
    pack_name = os.getenv("BRAIN_CORE_PACK")
    if profile_path:
        profile = PersonaProfile.from_json_file(profile_path)
    elif pack_name:
        profile = load_vertical_pack(pack_name)
    else:
        profile = DEFAULT_PROFILE
    store = create_state_store(db_path)
    ollama_model = os.getenv("BRAIN_CORE_OLLAMA_MODEL")
    ollama_host = os.getenv("BRAIN_CORE_OLLAMA_HOST", "http://127.0.0.1:11434")
    llm: LLMProvider | None = None
    if ollama_model:
        models = [m.strip() for m in ollama_model.split(",") if m.strip()]
        providers = [OllamaChatProvider(model=m, host=ollama_host, think=False) for m in models]
        llm = providers[0] if len(providers) == 1 else FailoverLLMProvider(providers)
    engine = BrainEngine(store, llm=llm, profile=profile)
    await engine.start()
    server = BrainMCPServer(engine)

    loop = asyncio.get_running_loop()
    try:
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line_str = line.strip()
            if not line_str:
                continue
            req, parse_error = parse_request_line(line_str)
            if parse_error is not None:
                sys.stdout.write(json.dumps(parse_error, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = await server.handle_rpc(req or {})
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        await engine.shutdown()


def main() -> None:
    asyncio.run(run_stdio_server())


if __name__ == "__main__":
    main()
