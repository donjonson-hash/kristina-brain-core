"""
Commercial Cloud Control Plane MVP (v1.1.0) — FastAPI REST Gateway, Signed Webhooks & Live Dashboard.
Запускается командой `brain-core-cloud` (требует `pip install 'kristina-brain-core[cloud]'`).

Возможности платного контура ($29 Starter / $149 Pro):
- Защита эндпоинтов через API-ключ с константным временем сравнения (hmac.compare_digest).
- Визуализация всех 12 медленных мод (baseline vs amplitude vs deviation) и 7 быстрых эмоций.
- Аналитика ROI Shadow Telemetry без PII (доля скорректированных и предотвращённых касаний).
- Горячее редактирование параметров PersonaProfile (порог, кулдаун, таймзона, тумблер 12 мод) без деплоя.
- Подписанные исходящие вебхуки (HMAC-SHA256) для проактивных триггеров.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import socket
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from ._version import __version__
from .clock import ClockProvider
from .emotions import REACTION_DELTAS
from .engine import BrainEngine, IngestRetryError
from .expectations import ExpectationConflict
from .forecast_service import ForecastError, ForecastService, ForecastStore
from .ingest import IngestEvent, Intensity
from .intentions import TERMINAL_INTENTION_STATUSES
from .live_observatory import forget_scope_homeostasis, mount_neuro_observatory
from .llm_provider import FailoverLLMProvider, LLMProvider, OllamaChatProvider
from .postgres_store import create_state_store
from .preview import PreviewRequest
from .profile import DEFAULT_PROFILE, PersonaProfile
from .provenance import MemoryInterpretation, MemorySource, ObservationKind
from .state_store import StateStore

logger = logging.getLogger(__name__)

# PUT /v1/profile changes are kept as a character sheet under this id. The empty tenant
# name cannot exist, and the gateway answers 403 to every tenant id that starts with "t$".
ENGINE_PROFILE_ID = "t$$engine_profile"

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BrainEngine × Drydock — Cloud Control Plane</title>
<style>
  :root {
    --bg: #0B0F17; --panel: #111827; --border: #1F2937; --text: #F3F4F6;
    --muted: #9CA3AF; --accent: #3B82F6; --teal: #14B8A6; --warn: #F59E0B; --danger: #EF4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; padding: 28px 36px; line-height: 1.5; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }
  h1 { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  .badge { font-family: ui-monospace, monospace; font-size: 12px; padding: 4px 10px; border: 1px solid var(--teal); color: var(--teal); border-radius: 999px; }
  .toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  input, select, button { background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 8px 12px; border-radius: 6px; font-size: 13px; }
  button { background: var(--accent); border-color: var(--accent); font-weight: 600; cursor: pointer; }
  button.secondary { background: var(--panel); border-color: var(--border); }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px; }
  .kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 28px; font-weight: 700; margin-top: 6px; font-family: ui-monospace, monospace; }
  .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; margin-bottom: 24px; }
  h2 { font-size: 15px; font-weight: 600; margin-bottom: 14px; color: #E5E7EB; }
  .bar-row { display: grid; grid-template-columns: 155px 1fr 110px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 13px; }
  .bar-track { height: 9px; background: #1F2937; border-radius: 5px; position: relative; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 5px; }
  .bar-fill.pos { background: var(--teal); }
  .bar-fill.neg { background: var(--danger); }
  .mono { font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); text-align: right; }
  .form-row { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
  .form-row input[type="text"] { flex: 1; min-width: 200px; }
  pre { background: #070A10; border: 1px solid var(--border); border-radius: 6px; padding: 12px; font-size: 12px; overflow-x: auto; color: #D1D5DB; max-height: 220px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>BrainEngine × Drydock · Cloud Control Plane</h1>
    <div style="font-size:13px;color:var(--muted)">12 Slow Organism Modes · Dual-Clock Quiet Hours · PII-Free Shadow A/B ROI</div>
  </div>
  <div class="toolbar">
    <input id="apiKey" type="password" placeholder="API Key (if enabled)" style="width:170px">
    <input id="scopeId" type="text" value="demo:sandbox" placeholder="scope_id" style="width:180px">
    <button onclick="refreshAll()">Refresh Telemetry</button>
    <button class="secondary" onclick="triggerHeartbeat()">Run Live Heartbeat</button>
    <span class="badge" id="versionBadge">v1.1.0</span>
  </div>
</header>

<section class="kpis">
  <div class="card"><div class="kpi-label">Shadow Evaluations (24h)</div><div class="kpi-val" id="kpiObs">0</div></div>
  <div class="card"><div class="kpi-label">12-Mode Decision Lift</div><div class="kpi-val" id="kpiRate" style="color:var(--teal)">0.0%</div></div>
  <div class="card"><div class="kpi-label">Prevented / Flipped Actions</div><div class="kpi-val" id="kpiFlips" style="color:var(--warn)">0</div></div>
  <div class="card"><div class="kpi-label">Avg Max |Δ| Impulse</div><div class="kpi-val" id="kpiDelta">0.0000</div></div>
</section>

<section class="grid-2">
  <div class="card">
    <h2>12 Slow Organism Modes (Amplitude vs Baseline)</h2>
    <div id="modesContainer"></div>
  </div>
  <div class="card">
    <h2>7 Fast Affective Axes & Counterparty World Clock</h2>
    <div id="fastContainer"></div>
    <div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border);font-size:13px" id="worldBox"></div>
  </div>
</section>

<section class="grid-2">
  <div class="card">
    <h2>Live Events</h2>
    <div class="form-row">
      <input id="simText" type="text" value="Пишу из Унаватуны со Шри-Ланки, 50 метров до океана!">
      <select id="simReaction">
        <option value="">Auto LLM Appraisal</option>
        <option value="warmth">warmth</option>
        <option value="curiosity">curiosity</option>
        <option value="concern">concern</option>
        <option value="frustration">frustration</option>
        <option value="neutral">neutral</option>
      </select>
      <button onclick="sendSimEvent()">Record Live Event</button>
    </div>
    <pre id="simOutput">Ready.</pre>
  </div>
  <div class="card">
    <h2>Live Policy Tuning (Zero-Deploy PersonaProfile)</h2>
    <div class="form-row">
      <label style="font-size:13px;color:var(--muted)">Threshold <input id="profThresh" type="number" step="0.02" min="0.1" max="0.99" value="0.62" style="width:80px"></label>
      <label style="font-size:13px;color:var(--muted)">Cooldown (s) <input id="profCool" type="number" step="300" min="0" value="7200" style="width:95px"></label>
      <label style="font-size:13px;color:var(--muted)"><input id="profSlow" type="checkbox" checked> Enable 12 Slow Modes</label>
      <button onclick="previewPolicy()">Preview Threshold &amp; Modes</button>
      <button class="secondary" onclick="saveProfile()">Apply Live Policy</button>
    </div>
    <div id="previewOutput" aria-live="polite" style="font-size:13px;color:var(--muted)">
      Preview compares both policies on one snapshot. Cooldown changes require applying the policy.
    </div>
    <pre id="profileOutput">Loading profile...</pre>
  </div>
</section>

<script>
function headers() {
  const h = { "Content-Type": "application/json" };
  const k = document.getElementById("apiKey").value.trim();
  if (k) h["X-API-Key"] = k;
  return h;
}
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}
function renderBars(container, rows) {
  container.textContent = "";
  for (const r of rows) {
    const row = el("div", "bar-row");
    row.appendChild(el("span", "", r.label));
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill" + (r.cls ? " " + r.cls : ""));
    fill.style.width = r.pct + "%";
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("span", "mono", r.value));
    container.appendChild(row);
  }
}
async function refreshAll() {
  const scope = encodeURIComponent(document.getElementById("scopeId").value.trim() || "default");
  const [stRes, roiRes, prRes] = await Promise.all([
    fetch(`/v1/state/${scope}`, { headers: headers() }),
    fetch(`/v1/shadow/roi?window_hours=24`, { headers: headers() }),
    fetch(`/v1/profile`, { headers: headers() })
  ]);
  if (roiRes.ok) {
    const roi = await roiRes.json();
    document.getElementById("kpiObs").textContent = roi.summary.observations;
    document.getElementById("kpiRate").textContent = (roi.summary.decision_changed_rate * 100).toFixed(1) + "%";
    document.getElementById("kpiFlips").textContent = roi.summary.action_changed_count;
    document.getElementById("kpiDelta").textContent = roi.summary.avg_max_abs_delta.toFixed(4);
  }
  if (stRes.ok) {
    const st = await stRes.json();
    renderBars(document.getElementById("modesContainer"), st.modes.map(m => ({
      label: m.name,
      pct: Math.round(m.amplitude * 100),
      cls: m.deviation > 0.02 ? "pos" : (m.deviation < -0.02 ? "neg" : ""),
      value: `${m.amplitude.toFixed(2)} (${m.deviation >= 0 ? "+" : ""}${m.deviation.toFixed(2)})`,
    })));
    const fv = st.fast_state.state;
    renderBars(document.getElementById("fastContainer"), Object.keys(fv).map(k => ({
      label: k,
      pct: Math.round(fv[k] * 100),
      cls: "",
      value: fv[k].toFixed(2),
    })));
    const w = st.world_context;
    document.getElementById("worldBox").textContent = w.counterparty_timezone
      ? `Counterparty: ${w.counterparty_location || "-"} (${w.counterparty_timezone}, offset ${w.offset_hours_diff >= 0 ? "+" : ""}${w.offset_hours_diff}h, night=${w.counterparty_is_night})`
      : "Counterparty world clock: not detected yet.";
  }
  if (prRes.ok) {
    const pr = await prRes.json();
    document.getElementById("profThresh").value = pr.proactive_threshold;
    document.getElementById("profCool").value = pr.proactive_cooldown_seconds;
    document.getElementById("profSlow").checked = pr.enable_slow_modes_in_decisions;
    document.getElementById("profileOutput").textContent = JSON.stringify(pr, null, 2);
  }
}
async function sendSimEvent() {
  const scope = document.getElementById("scopeId").value.trim() || "default";
  const text = document.getElementById("simText").value;
  const react = document.getElementById("simReaction").value || null;
  const body = { scope_id: scope, event_id: "sim-" + Date.now(), user_input: text, reaction: react };
  const res = await fetch("/v1/ingest", { method: "POST", headers: headers(), body: JSON.stringify(body) });
  document.getElementById("simOutput").textContent = JSON.stringify(await res.json(), null, 2);
  await refreshAll();
}
async function triggerHeartbeat() {
  const scope = encodeURIComponent(document.getElementById("scopeId").value.trim() || "default");
  const res = await fetch(`/v1/heartbeat/${scope}`, { method: "POST", headers: headers(), body: JSON.stringify({ commit_proactive_send: false }) });
  document.getElementById("simOutput").textContent = JSON.stringify(await res.json(), null, 2);
  await refreshAll();
}
async function previewPolicy() {
  const scope = encodeURIComponent(document.getElementById("scopeId").value.trim() || "default");
  const output = document.getElementById("previewOutput");
  const draft = {
    name: "Draft",
    proactive_threshold: document.getElementById("profThresh").valueAsNumber,
    enable_slow_modes_in_decisions: document.getElementById("profSlow").checked
  };
  if (!Number.isFinite(draft.proactive_threshold)) {
    output.textContent = "Enter a threshold for the draft.";
    return;
  }
  output.textContent = "Comparing decisions…";
  try {
    const res = await fetch(`/v1/preview/${scope}`, {
      method: "POST", headers: headers(), body: JSON.stringify({variants: [{name: "Current"}, draft]})
    });
    const data = await res.json();
    if (!res.ok) {
      output.textContent = "Preview failed · " + JSON.stringify(data.detail);
      return;
    }
    output.textContent = "";
    output.appendChild(el("div", "", `Preview · ${data.scope_id} · ${data.as_of}`));
    for (const {name, effective_decision: d} of data.variants) {
      output.appendChild(el("div", "", `${name} · ${d.action} · ${d.reason}`));
    }
  } catch {
    output.textContent = "Preview unavailable.";
  }
}
async function saveProfile() {
  const body = {
    proactive_threshold: parseFloat(document.getElementById("profThresh").value),
    proactive_cooldown_seconds: parseInt(document.getElementById("profCool").value, 10),
    enable_slow_modes_in_decisions: document.getElementById("profSlow").checked
  };
  const res = await fetch("/v1/profile", { method: "PUT", headers: headers(), body: JSON.stringify(body) });
  document.getElementById("profileOutput").textContent = JSON.stringify(await res.json(), null, 2);
  await refreshAll();
}
refreshAll();
</script>
</body>
</html>
"""


class ProfilePatchRequest(BaseModel):
    """Тело PUT /v1/profile. Битые типы/значения -> 422 вместо 500;
    неизвестные поля игнорируются (как и раньше)."""

    timezone: str | None = None
    proactive_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    proactive_cooldown_seconds: int | None = Field(default=None, ge=0)
    enable_slow_modes_in_decisions: bool | None = None
    adaptive_learning: bool | None = None
    learning_reply_window_hours: float | None = Field(default=None, ge=0.5, le=168.0)
    learning_auto_sleep_interval_hours: float | None = Field(default=None, ge=1.0, le=168.0)
    learning_max_outreach_shift: float | None = Field(default=None, ge=0.0, le=0.5)
    neural_gates_in_decisions: bool | None = None
    memory_neurons: StrictBool | None = None
    memory_routing: StrictBool | None = None
    memory_coordinator: StrictBool | None = None
    memory_reappraisal: StrictBool | None = None
    memory_reflection: StrictBool | None = None
    memory_revisit: StrictBool | None = None
    memory_desire: StrictBool | None = None
    memory_priority: StrictBool | None = None
    memory_criteria: StrictBool | None = None
    memory_pause: StrictBool | None = None
    memory_timing: StrictBool | None = None
    memory_habit: StrictBool | None = None
    memory_preference: StrictBool | None = None
    memory_values: StrictBool | None = None
    scene_clock: StrictBool | None = None
    urgent_gate_hold_hours: float | None = Field(default=None, ge=0.0, le=72.0)
    creative_gate_window_hours: float | None = Field(default=None, ge=0.25, le=72.0)
    creative_gate_share_boost: float | None = Field(default=None, ge=0.0, le=0.5)
    homeostasis_in_decisions: bool | None = None
    gaba_outreach_brake: float | None = Field(default=None, ge=0.2, le=1.0)


MemoryTick = Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)]


class MemoryStimulus(BaseModel):
    memory_cues: list[str] | None = Field(default=None, max_length=16)
    memory_tick: MemoryTick | None = None


class IngestRequest(MemoryStimulus, IngestEvent):
    """POST /v1/ingest. The HTTP intensity default applies only to explicit reactions."""

    intensity: Intensity = 0.6
    character_id: str | None = Field(default=None, max_length=160)
    game_hour: float | None = None


class ReplyRequest(BaseModel):
    """Тело POST /v1/reply/{scope_id}: ход агента в диалоге (ответ или проактивное сообщение)."""

    reply_id: str = Field(min_length=1, max_length=200)
    reply_text: str = Field(min_length=1, max_length=8000)
    memory_cues: list[str] | None = Field(default=None, max_length=16)
    is_proactive: bool = False
    pause_hours: float | None = Field(default=None, gt=0.0, le=168.0)


class ExperienceRequest(BaseModel):
    """Тело POST /v1/experience/{scope_id}: событие собственной жизни персонажа."""

    reaction: str
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    reflection: str | None = Field(default=None, max_length=300)
    mode_deltas: dict[str, float] = Field(default_factory=dict, max_length=12)

    @field_validator("reaction")
    @classmethod
    def _known_reaction(cls, value: str) -> str:
        if value not in REACTION_DELTAS:
            raise ValueError(f"reaction must be one of {sorted(REACTION_DELTAS)}, got {value!r}")
        return value


class OpenExpectationRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    expectation_id: str
    key: str
    source_event_id: str
    prediction: float | None = None
    delivered_reply_id: str | None = None


class ResolveExpectationRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    expectation_id: str
    outcome_event_id: str
    outcome: Literal["occurred", "did_not_occur", "unknown", "withdrawn"]


class SceneFact(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    subject: str
    relation: str
    value: str | None
    replaces: str = Field(default_factory=str, min_length=1, max_length=96)


class MemoryRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    cues: list[str] | None = Field(default=None, max_length=16)


class ObserveSceneRequest(MemoryRequest):
    event_id: str
    episode_id: str | None = None
    agent_timezone: str | None = Field(default=None, max_length=96)
    source: ObservationKind
    facts: list[SceneFact] = Field(min_length=1, max_length=16)


class MemoryTriple(BaseModel):
    """Утверждение для поиска или сна. Исправления разрешены только при наблюдении сцены."""

    model_config = ConfigDict(strict=True, extra="forbid")

    subject: str
    relation: str
    value: str


class RecallMemoryRequest(MemoryRequest):
    episode_id: str | None = None
    tick: MemoryTick | None = None
    probe: list[MemoryTriple] | None = Field(default=None, min_length=1, max_length=8)
    limit: int = Field(default=7, ge=1, le=16)


class LookupMemorySourceRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    source_id: str


class RecordDreamRequest(MemoryRequest):
    reply_id: str
    facts: list[MemoryTriple] = Field(min_length=1, max_length=16)


class RememberIntentionRequest(MemoryRequest):
    intention_id: str
    reply_id: str
    topic: str
    target: MemoryTriple
    not_before: datetime | None = None
    not_before_tick: MemoryTick | None = None
    requires: list[MemoryTriple] | None = Field(default=None, min_length=1, max_length=8)

    @field_validator("not_before", mode="before")
    @classmethod
    def _absolute_time(cls, value: object) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
                if parsed.tzinfo is not None:
                    return parsed.astimezone(UTC)
            except (ValueError, OverflowError):
                pass
        raise ValueError("not_before must be an ISO 8601 date and time with a timezone")


class ResolveIntentionMemoryRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    intention_id: str
    event_id: str
    outcome: Literal["completed", "withdrawn"]


class GoalObservationRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    event_id: str
    tick: int = Field(ge=0)
    opportunities: list[dict[str, Any]]


class ConsiderGoalsRequest(GoalObservationRequest):
    effect_command_id: str | None = None


class ClaimGoalRequest(GoalObservationRequest):
    goal_id: str


class RecordGoalStepRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    command_id: str
    event_id: str
    executed: bool


class ProactiveClaimRequest(BaseModel):
    """Тело POST /v1/proactive/claim/{scope_id}: слот для сообщения, которое клиент решил отправить сам."""

    intention: str = Field(default="event", min_length=1, max_length=32)


class ProactiveReservationRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    reservation_id: str = Field(min_length=1, max_length=256)


class ProactiveConfirmationRequest(ProactiveReservationRequest):
    delivery_id: str = Field(min_length=1, max_length=256)


class IntentionClaimRequest(BaseModel):
    """Тело POST /v1/intentions/claim/{scope_id}."""

    run_ttl_minutes: int = Field(default=15, ge=1, le=120)


class IntentionCompleteRequest(BaseModel):
    """Тело POST /v1/intentions/complete/{scope_id}."""

    intention_id: str = Field(min_length=1, max_length=64)
    status: str = "completed"
    result: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = Field(default=None, max_length=200)

    @field_validator("status")
    @classmethod
    def _terminal(cls, value: str) -> str:
        if value not in TERMINAL_INTENTION_STATUSES:
            raise ValueError(f"status must be one of {sorted(TERMINAL_INTENTION_STATUSES)}, got {value!r}")
        return value

    @field_validator("result")
    @classmethod
    def _small(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(value, ensure_ascii=False)) > 4000:
            raise ValueError("result must serialize to at most 4000 characters")
        return value


class SleepRequest(BaseModel):
    """Тело POST /v1/sleep/{scope_id}: битые типы -> 422 вместо 500."""

    reward_signal: float = 0.0


class HeartbeatRequest(MemoryStimulus):
    """Тело POST /v1/heartbeat/{scope_id}. webhook_url здесь намеренно
    отсутствует: цель вебхука — только серверный конфиг/env (SSRF-гейт)."""

    commit_proactive_send: StrictBool = Field(
        default=False, description="Run a live tick. True permits a reservation and configured webhook. Use /v1/preview for experiments."
    )
    character_id: str | None = Field(default=None, max_length=160)
    # Игровой час [0, 24) для персонажей с clock="game"; остальные его игнорируют.
    game_hour: float | None = None


def webhook_target_is_public(url: str) -> bool:
    """SSRF-гейт вебхука: только https:// и только публичные адреса.
    Блокируются private/loopback/link-local (169.254.0.0/16, включая
    metadata 169.254.169.254)/multicast/reserved/unspecified; DNS резолвится
    перед каждой отправкой (защита от DNS rebinding)."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(
            parts.hostname, parts.port or 443, type=socket.SOCK_STREAM
        )
    except OSError:
        return False
    addrs = {str(info[4][0]).split("%", 1)[0] for info in infos}
    if not addrs:
        return False
    for raw in addrs:
        ip = ipaddress.ip_address(raw)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or not ip.is_global
        ):
            return False
    return True


def sign_webhook_payload(secret: str, raw_body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def create_control_plane_app(
    *,
    store: StateStore | None = None,
    llm: LLMProvider | None = None,
    profile: PersonaProfile = DEFAULT_PROFILE,
    clock: ClockProvider | None = None,
    api_key: str | None = None,
    webhook_secret: str | None = None,
    webhook_url: str | None = None,
) -> Any:
    """Создаёт экземпляр FastAPI приложения Cloud Control Plane."""
    try:
        from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
        from fastapi.responses import HTMLResponse, RedirectResponse, Response
    except ImportError as exc:
        raise RuntimeError("FastAPI is required for Control Plane: pip install 'kristina-brain-core[cloud]'") from exc

    resolved_store = store or create_state_store(os.getenv("BRAIN_CORE_DB", "kristina_state.db"))
    expected_key = api_key if api_key is not None else os.getenv("BRAIN_CONTROL_API_KEY")
    wh_secret = webhook_secret if webhook_secret is not None else os.getenv("BRAIN_WEBHOOK_SECRET", "")
    wh_url = (
        webhook_url if webhook_url is not None else os.getenv("BRAIN_WEBHOOK_URL", "")
    ).strip()

    state_holder: dict[str, Any] = {
        "engine": BrainEngine(resolved_store, llm=llm, profile=profile, clock=clock),
    }

    profile_update_lock = asyncio.Lock()

    async def _stored_profile_changes(eng: BrainEngine) -> dict[str, Any]:
        record = await eng.store.get_character(ENGINE_PROFILE_ID)
        return dict(record["sheet"]) if record else {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        eng: BrainEngine = state_holder["engine"]
        await eng.start()
        changes = await _stored_profile_changes(eng)
        if changes:
            try:
                eng.apply_profile(replace(eng.profile, **changes))
            except (KeyError, TypeError, ValueError):
                logger.exception("Stored engine profile is invalid; using the configured one")
        try:
            yield
        finally:
            await eng.shutdown()

    app = FastAPI(
        title="BrainEngine Cloud Control Plane",
        version=__version__,
        lifespan=lifespan,
    )

    async def verify_api_key(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        if not expected_key:
            # Fail-closed: без настроенного ключа API закрыт. Для локальной
            # разработки есть явный opt-out BRAIN_CONTROL_NO_AUTH=1.
            if os.getenv("BRAIN_CONTROL_NO_AUTH", "").strip().lower() in ("1", "true", "yes", "on"):
                return
            raise HTTPException(
                status_code=503,
                detail=(
                    "BRAIN_CONTROL_API_KEY is not configured; the Control Plane API "
                    "refuses unauthenticated access. Set BRAIN_CONTROL_API_KEY or "
                    "BRAIN_CONTROL_NO_AUTH=1 (local development only)."
                ),
            )
        candidate = x_api_key or ""
        if not candidate and authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        if not candidate or not hmac.compare_digest(candidate, expected_key):
            raise HTTPException(status_code=401, detail="Invalid or missing Control Plane API key")

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> Any:
        return HTMLResponse(content=DASHBOARD_HTML)

    # Обсерватория монтируется ДО /v1/neuro/{scope_id:path}: Starlette
    # сопоставляет маршруты в порядке регистрации, иначе ловушка
    # /v1/neuro/{scope_id:path} перехватит /v1/neuro/live/...
    mount_neuro_observatory(app, state_holder, expected_api_key=expected_key)
    from .multitenant_store import install_multitenant_control_plane
    install_multitenant_control_plane(app, state_holder, expected_api_key=expected_key)

    @app.get("/v1/profile", dependencies=[Depends(verify_api_key)])
    async def get_profile(character_id: str | None = None) -> dict[str, Any]:
        """Профиль движка; с ``character_id`` — эффективный характер персонажа
        (шлюз так отдаёт тенанту его характер по умолчанию)."""
        eng: BrainEngine = state_holder["engine"]
        p: PersonaProfile = (
            await eng.effective_character_profile(character_id) if character_id else eng.profile
        )
        return {
            "persona_id": p.persona_id,
            "display_name": p.display_name,
            "timezone": p.timezone,
            "night_hours": list(p.night_hours),
            "counterparty_night_hours": list(p.counterparty_night_hours),
            "proactive_threshold": p.proactive_threshold,
            "proactive_cooldown_seconds": p.proactive_cooldown_seconds,
            "enable_slow_modes_in_decisions": p.enable_slow_modes_in_decisions,
            "adaptive_learning": p.adaptive_learning,
            "learning_reply_window_hours": p.learning_reply_window_hours,
            "learning_auto_sleep_interval_hours": p.learning_auto_sleep_interval_hours,
            "learning_max_outreach_shift": p.learning_max_outreach_shift,
            "neural_gates_in_decisions": p.neural_gates_in_decisions,
            "memory_neurons": p.memory_neurons,
            "memory_routing": p.memory_routing,
            "memory_coordinator": p.memory_coordinator,
            "memory_reappraisal": p.memory_reappraisal,
            "memory_reflection": p.memory_reflection,
            "memory_revisit": p.memory_revisit,
            "memory_desire": p.memory_desire,
            "memory_priority": p.memory_priority,
            "memory_criteria": p.memory_criteria,
            "memory_pause": p.memory_pause,
            "memory_timing": p.memory_timing,
            "memory_habit": p.memory_habit,
            "memory_preference": p.memory_preference,
            "memory_values": p.memory_values,
            "scene_clock": p.scene_clock,
            "urgent_gate_hold_hours": p.urgent_gate_hold_hours,
            "creative_gate_window_hours": p.creative_gate_window_hours,
            "creative_gate_share_boost": p.creative_gate_share_boost,
            "homeostasis_in_decisions": p.homeostasis_in_decisions,
            "gaba_outreach_brake": p.gaba_outreach_brake,
            "traits": p.traits.to_dict(),
            "clock": p.clock,
            "game_day_minutes": p.game_day_minutes,
        }

    @app.put("/v1/profile", dependencies=[Depends(verify_api_key)])
    async def update_profile(patch: ProfilePatchRequest) -> dict[str, Any]:
        """Меняет профиль движка сразу в этом процессе и сохраняет изменённые поля.

        После рестарта они накладываются поверх BRAIN_CORE_PROFILE_JSON; другие уже
        запущенные процессы подхватят их при своём рестарте. Вернуться к файлу:
        ``DELETE /v1/characters/t$$engine_profile`` под мастер-ключом и рестарт.
        """
        eng: BrainEngine = state_holder["engine"]
        async with profile_update_lock:
            changes = await _stored_profile_changes(eng)
            blank = set() if patch.timezone else {"timezone"}  # an empty timezone keeps the current one
            changes.update(patch.model_dump(exclude=blank, exclude_none=True))
            try:
                # Preserve every other profile field, including the character's game clock.
                updated = replace(eng.profile, **changes)
            except (KeyError, TypeError, ValueError) as exc:
                # Невалидная таймзона (ZoneInfoNotFoundError — наследник KeyError),
                # night_hours и пр. -> 422, не 500
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            # Сначала запись: при сбое хранилища клиент не увидит «принято» до рестарта.
            if changes:
                await eng.store.put_character(ENGINE_PROFILE_ID, changes)
            # Живой BrainEngine не пересоздаётся: пересоздание теряло стартовавший
            # движок (lifespan стартует и гасит не его) и сбрасывало компоненты.
            eng.apply_profile(updated)
        return await get_profile()

    @app.post("/v1/ingest", dependencies=[Depends(verify_api_key)])
    async def ingest_endpoint(body: IngestRequest) -> dict[str, Any]:
        scope_id = body.scope_id.strip()
        event_id = body.event_id.strip()
        user_input = body.user_input.strip()
        if not scope_id or not event_id or not user_input:
            raise HTTPException(status_code=422, detail="scope_id, event_id, and user_input are required")

        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.ingest_message(
                scope_id=scope_id,
                event_id=event_id,
                user_input=user_input,
                explicit_appraisal=body.explicit_appraisal(user_input=user_input, default_topic="api_event"),
                character_id=(body.character_id or "").strip() or None,
                game_hour=body.game_hour,
                memory_cues=body.memory_cues,
                memory_tick=body.memory_tick,
            )
        except IngestRetryError as exc:
            raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "5"}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/state/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def state_endpoint(scope_id: str) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        profile = await eng.profile_for(scope_id)
        fast = await eng.emotions.get_emotional_state(scope_id, profile=profile)
        modes_snap = await eng.modes.snapshot(scope_id, custom_specs=profile.custom_modes)
        world = await eng.get_world_context(scope_id)
        intents = await eng.intentions.list_for_scope(scope_id, limit=5)
        ordered_modes = sorted(modes_snap.values(), key=lambda m: (-abs(m.deviation), m.name))
        return {
            "scope_id": scope_id,
            "fast_state": fast,
            "modes": [
                {
                    "name": m.name,
                    "amplitude": round(m.amplitude, 4),
                    "baseline": m.baseline,
                    "deviation": m.deviation,
                    "half_life_hours": m.half_life_hours,
                }
                for m in ordered_modes
            ],
            "world_context": world,
            "intentions": [
                {"intention_id": i.intention_id, "kind": i.kind, "topic": i.topic, "status": i.status} for i in intents
            ],
            **await eng.fatigue_state(scope_id),
        }

    @app.post("/v1/preview/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def preview_endpoint(scope_id: str, body: PreviewRequest) -> dict[str, Any]:
        """Сравнить варианты на одном снимке без рабочего такта, бронирования и вебхука."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.preview_proactive(scope_id, **body.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/heartbeat/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def heartbeat_endpoint(scope_id: str, body: HeartbeatRequest) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        try:
            tick = await eng.heartbeat_tick(
                scope_id,
                commit_proactive_send=body.commit_proactive_send,
                character_id=(body.character_id or "").strip() or None,
                game_hour=body.game_hour,
                memory_cues=body.memory_cues,
                memory_tick=body.memory_tick,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        webhook_dispatched = False
        reservation = tick.get("reservation_id")
        if (
            body.commit_proactive_send
            and wh_url and not scope_id.startswith("t$")
            and isinstance(reservation, str) and reservation.strip()
            and tick["effective_decision"]["action"] == "message"
        ):
            # A webhook timeout leaves delivery unknown. Keep the reservation
            # available for reconciliation even when the route returns 502.
            error_headers = {"X-Brain-Reservation-Id": reservation}
            if not await asyncio.to_thread(webhook_target_is_public, wh_url):
                raise HTTPException(
                    status_code=502,
                    detail="Webhook target blocked by SSRF policy",
                    headers=error_headers,
                )
            # Working memory belongs to the authenticated observer, not the webhook.
            payload = {key: value for key, value in tick.items() if key != "memory"}
            raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            wh_headers = {"Content-Type": "application/json"}
            if wh_secret:
                wh_headers["X-Brain-Signature"] = sign_webhook_payload(wh_secret, raw_bytes)
            try:
                async with httpx.AsyncClient(
                    timeout=10.0, follow_redirects=False
                ) as client:
                    resp = await client.post(wh_url, content=raw_bytes, headers=wh_headers)
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Webhook dispatch failed ({exc.__class__.__name__})",
                    headers=error_headers,
                ) from exc
            webhook_dispatched = 200 <= resp.status_code < 300

        tick["webhook_dispatched"] = webhook_dispatched
        return tick

    @app.get("/v1/shadow/roi", dependencies=[Depends(verify_api_key)])
    async def shadow_roi_endpoint(window_hours: int = 24, limit: int = 25) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        summary = await eng.shadow_telemetry.summary(window_hours=window_hours, now=eng.clock.now_utc())
        recent_rows = await eng.store.list_shadow_telemetry(limit=min(100, max(1, limit)))
        return {
            "summary": summary,
            "recent": recent_rows,
        }

    @app.get("/v1/neuro/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def neuro_graph_endpoint(scope_id: str) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        return await eng.synapses.inspect_graph(scope_id)

    @app.get("/v1/learning/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def learning_status(scope_id: str) -> dict[str, Any]:
        """История контактов и время сна. Числовые поля оценки отклика остаются нейтральными."""
        eng: BrainEngine = state_holder["engine"]
        return await eng.get_learning_status(scope_id)

    async def _expectation_call(operation: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        try:
            return await operation
        except ExpectationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/expectations/open/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def open_expectation(scope_id: str, body: OpenExpectationRequest) -> dict[str, Any]:
        """Связывает ожидание с последним входящим событием в этой паре."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.open_expectation(
            scope_id=scope_id, expectation_id=body.expectation_id, key=body.key,
            source_event_id=body.source_event_id, prediction=body.prediction,
            delivered_reply_id=body.delivered_reply_id,
        ))

    @app.post("/v1/expectations/resolve/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def resolve_expectation(scope_id: str, body: ResolveExpectationRequest) -> dict[str, Any]:
        """Учитывает наблюдение. Неопределённость и отзыв ожидания не меняют оценку вероятности."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.resolve_expectation(
            scope_id=scope_id, expectation_id=body.expectation_id,
            outcome_event_id=body.outcome_event_id, outcome=body.outcome,
        ))

    @app.get("/v1/expectations/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def expectations(scope_id: str) -> dict[str, Any]:
        """Возвращает ожидания, оценки вероятности и историю исходов для одной пары."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.expectations(scope_id=scope_id))

    @app.delete("/v1/expectations/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def clear_expectations(scope_id: str) -> dict[str, Any]:
        """Забывает ожидания, результаты, цели, сцены, эпизоды, сны, замыслы, источники и интерпретации одной пары."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.clear_expectations(scope_id=scope_id))

    @app.delete("/v1/scope/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def erase_scope(scope_id: str) -> dict[str, Any]:
        """Удаляет все данные одного человека по его запросу. Повтор безопасен: ``erased`` станет ``false``.

        Ответ 200 означает, что стёрты и состояние ядра, и запись в реестре. При любой ошибке
        запрос нужно повторить. Прогнозы игроков удаляет ``/v1/forecast/forget``.
        """
        eng: BrainEngine = state_holder["engine"]
        result = await _expectation_call(eng.erase_scope(scope_id))
        forget_scope_homeostasis(scope_id)
        registered = await asyncio.to_thread(app.state.tenant_registry.forget_scope, scope_id)
        return {**result, "erased": result["erased"] or registered > 0, "registry_entries": registered}

    @app.get("/v1/scene/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def scene_memory(scope_id: str) -> dict[str, Any]:
        """Возвращает известные факты, совпадения имён и неподтверждённые сведения одной пары."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.scene_memory(scope_id=scope_id))

    @app.post("/v1/scene/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def observe_scene(scope_id: str, body: ObserveSceneRequest) -> dict[str, Any]:
        """Записывает сведения о текущей сцене или отдельно о прошлом эпизоде по episode_id."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.observe_scene(
            scope_id=scope_id, event_id=body.event_id, source=body.source, episode_id=body.episode_id,
            agent_timezone=body.agent_timezone,
            facts=[fact.model_dump(exclude_unset=True) for fact in body.facts], cues=body.cues,
        ))

    @app.post("/v1/memory/source/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def record_memory_source(scope_id: str, body: MemorySource) -> dict[str, Any]:
        """Связывает источник воспоминания с событием диалога в этой паре."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.record_memory_source(scope_id, source=body))

    @app.post("/v1/memory/interpret/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def interpret_memory(scope_id: str, body: MemoryInterpretation) -> dict[str, Any]:
        """Добавляет версию интерпретации, сохраняя исходное событие."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.interpret_memory(scope_id, interpretation=body))

    @app.post("/v1/memory/lookup/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def lookup_memory_source(scope_id: str, body: LookupMemorySourceRequest) -> dict[str, Any]:
        """Возвращает источник, связанные интерпретации и намерения без изменения состояния."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.memory_source(scope_id, source_id=body.source_id))

    @app.post("/v1/memory/recall/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def recall_memory(scope_id: str, body: RecallMemoryRequest) -> dict[str, Any]:
        """Проверяет утверждения по указанному эпизоду. Без episode_id учитывает только текущую сцену."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.recall_memory(
            scope_id=scope_id, cues=body.cues, limit=body.limit, episode_id=body.episode_id, tick=body.tick,
            probe=[fact.model_dump() for fact in body.probe] if body.probe is not None else None,
        ))

    @app.post("/v1/memory/dream/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def record_dream(scope_id: str, body: RecordDreamRequest) -> dict[str, Any]:
        """Связывает образы сна с последней принятой репликой агента без подтверждения событий."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.record_dream(
            scope_id=scope_id, reply_id=body.reply_id, cues=body.cues,
            facts=[fact.model_dump() for fact in body.facts],
        ))

    @app.post("/v1/memory/intention/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def remember_intention(scope_id: str, body: RememberIntentionRequest) -> dict[str, Any]:
        """Запоминает замысел из принятой реплики и условия его возвращения в рабочую память."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.remember_intention(
            scope_id=scope_id, intention_id=body.intention_id, reply_id=body.reply_id,
            topic=body.topic, target=body.target.model_dump(), cues=body.cues,
            not_before=body.not_before, not_before_tick=body.not_before_tick,
            requires=[fact.model_dump() for fact in body.requires] if body.requires is not None else None,
        ))

    @app.post("/v1/memory/resolve/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def resolve_intention_memory(scope_id: str, body: ResolveIntentionMemoryRequest) -> dict[str, Any]:
        """Завершает или отзывает замысел на основании нового наблюдения."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.resolve_intention_memory(
            scope_id=scope_id, intention_id=body.intention_id, event_id=body.event_id, outcome=body.outcome,
        ))

    @app.post("/v1/goals/consider/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def consider_goals(scope_id: str, body: ConsiderGoalsRequest) -> dict[str, Any]:
        """Сопоставляет накопленный опыт с текущей ситуацией и сохраняет решение без исполнения."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.consider_goals(
            scope_id=scope_id, event_id=body.event_id, tick=body.tick, opportunities=body.opportunities,
            effect_command_id=body.effect_command_id,
        ))

    @app.post("/v1/goals/claim/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def claim_goal(scope_id: str, body: ClaimGoalRequest) -> dict[str, Any]:
        """Повторно проверяет цель и доступные действия перед выдачей команды приложению."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.claim_goal(
            scope_id=scope_id, goal_id=body.goal_id, event_id=body.event_id, tick=body.tick,
            opportunities=body.opportunities,
        ))

    @app.post("/v1/goals/step/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def record_goal_step(scope_id: str, body: RecordGoalStepRequest) -> dict[str, Any]:
        """Фиксирует отчёт приложения об исполнении команды. Результат цели проверяется отдельно."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.record_goal_step(
            scope_id=scope_id, command_id=body.command_id, event_id=body.event_id, executed=body.executed,
        ))

    @app.get("/v1/goals/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def goals(scope_id: str) -> dict[str, Any]:
        """Возвращает текущую цель и историю решений одной пары."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.goals(scope_id=scope_id))

    # --- Персонажи (ADR-0003): лист характера на персонажа ---------------------------
    @app.put("/v1/characters/{character_id:path}", dependencies=[Depends(verify_api_key)])
    async def put_character(character_id: str, sheet: dict[str, Any] = Body(...)) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.set_character(character_id, sheet)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/characters/{character_id:path}", dependencies=[Depends(verify_api_key)])
    async def get_character(character_id: str) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        found = await eng.get_character(character_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Character not found")
        return found

    @app.delete("/v1/characters/{character_id:path}", dependencies=[Depends(verify_api_key)])
    async def delete_character(character_id: str) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        return {"deleted": await eng.delete_character(character_id)}

    # --- Линии персонажей (ADR-0008 шаг 3): наследование выученного состояния ---
    @app.post("/v1/characters/{character_id:path}/spawn-instance", dependencies=[Depends(verify_api_key)])
    async def spawn_character_instance(character_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Новый инстанс персонажа наследует выученное поведение предка (MATHSPEC §11)."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.inherit_character_line(
                str(body["source_scope_id"]),
                str(body["target_scope_id"]),
                alpha=float(body["alpha"]),
                threshold=float(body["threshold"]),
                prior=body.get("prior"),
                pressure=float(body.get("pressure", 0.0)),
                character_id=character_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/characters/{character_id:path}/reset-traits", dependencies=[Depends(verify_api_key)])
    async def reset_character_traits(character_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Сброс плохо приспособленных черт инстанса (maladaptation_reset, MATHSPEC §11)."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.reset_maladapted_traits(
                str(body.get("scope_id", character_id)),
                pressure=float(body.get("pressure", 0.0)),
                threshold=float(body["threshold"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # --- События регулятора (ADR-0008 шаг 2): явные события дрейфа от клиента ---
    @app.post("/v1/governor/drift/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def governor_drift_event(scope_id: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        """Явное событие дрейфа поведения (MATHSPEC §11: вход — события, не текст)."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.apply_drift_event(scope_id, dict(body.get("drift_delta") or {}))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/governor/feedback/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def governor_feedback(scope_id: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        """Отзывчивость агента на прошлое вмешательство (EMA ρ + ACI-калибровка)."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.record_governor_feedback(scope_id, improved=bool(body.get("improved")))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/governor/guidance/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def governor_guidance(scope_id: str) -> dict[str, Any]:
        """Явный запрос подсказки: открывает hint-канал для следующего решения (§11)."""
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.request_governor_guidance(scope_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # --- Прогноз действий игрока (ADR-0007): схемы, объединённый вызов, удаление, метрики ---
    def _forecast() -> ForecastService:
        service = state_holder.get("forecast")
        if service is None:
            from .multitenant_store import _resolve_db_path_from_state_holder

            service = ForecastService(ForecastStore(_resolve_db_path_from_state_holder(state_holder)))
            state_holder["forecast"] = service
        return service

    async def _forecast_call(fn: Any, *args: Any) -> dict[str, Any]:
        try:
            result: dict[str, Any] = await asyncio.to_thread(fn, *args)
            return result
        except ForecastError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc

    @app.put("/v1/forecast/schemas/{schema_id:path}", dependencies=[Depends(verify_api_key)])
    async def put_forecast_schema(schema_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Регистрирует схему прогноза или публикует её следующую версию (с переносом)."""
        return await _forecast_call(_forecast().register_schema, schema_id, body)

    @app.get("/v1/forecast/schemas/{schema_id:path}", dependencies=[Depends(verify_api_key)])
    async def get_forecast_schema(schema_id: str) -> dict[str, Any]:
        return await _forecast_call(_forecast().get_schema, schema_id)

    @app.post("/v1/forecast/step/{schema_id:path}", dependencies=[Depends(verify_api_key)])
    async def forecast_step(schema_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Наблюдения игроков с прошлого вызова, затем прогнозы и зоны решения бота."""
        return await _forecast_call(_forecast().step, schema_id, body)

    @app.post("/v1/forecast/forget/{schema_id:path}", dependencies=[Depends(verify_api_key)])
    async def forecast_forget(schema_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Удаляет всё, что хранится об игроках (по запросу студии или игрока)."""
        return await _forecast_call(_forecast().forget, schema_id, body)

    @app.get("/v1/forecast/metrics/{schema_id:path}", dependencies=[Depends(verify_api_key)])
    async def forecast_metrics(schema_id: str) -> dict[str, Any]:
        return await _forecast_call(_forecast().metrics, schema_id)

    def _intention_dict(i: Any) -> dict[str, Any]:
        return {
            "intention_id": i.intention_id,
            "kind": i.kind,
            "topic": i.topic,
            "status": i.status,
            "created_at": i.created_at.isoformat(),
            "due_at": i.due_at.isoformat(),
            "updated_at": i.updated_at.isoformat(),
            "plan": i.plan,
            "result": i.result,
            "reason": i.reason,
        }

    @app.post("/v1/reply/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def reply_endpoint(scope_id: str, body: ReplyRequest) -> dict[str, Any]:
        """Фиксирует ход агента; повтор уже заданного вопроса не принимается (accepted=False)."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.record_assistant_reply(
            scope_id=scope_id, memory_cues=body.memory_cues,
            reply_id=body.reply_id.strip(),
            reply_text=body.reply_text,
            is_proactive=body.is_proactive,
            pause_hours=body.pause_hours,
        ))

    @app.post("/v1/proactive/claim/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def proactive_claim_endpoint(
        scope_id: str, body: ProactiveClaimRequest = Body(default_factory=ProactiveClaimRequest)
    ) -> dict[str, Any]:
        """Занимает слот первого сообщения без проверки импульса (ожидание ответа, лимит, кулдаун — да)."""
        eng: BrainEngine = state_holder["engine"]
        return await eng.claim_proactive_slot(scope_id, intention=body.intention)

    @app.post("/v1/proactive/confirm/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def proactive_confirm_endpoint(scope_id: str, body: ProactiveConfirmationRequest) -> dict[str, Any]:
        """Подтвердить доставку по квитанции транспорта. Повтор требует тех же идентификаторов."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.confirm_proactive_delivery(
            scope_id, reservation_id=body.reservation_id, delivery_id=body.delivery_id,
        ))

    @app.post("/v1/proactive/cancel/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def proactive_cancel_endpoint(scope_id: str, body: ProactiveReservationRequest) -> dict[str, Any]:
        """Закрыть резерв после отказа от отправки или подтверждённого сбоя доставки."""
        eng: BrainEngine = state_holder["engine"]
        return await _expectation_call(eng.cancel_proactive_slot(scope_id, reservation_id=body.reservation_id))

    @app.post("/v1/experience/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def experience_endpoint(scope_id: str, body: ExperienceRequest) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        try:
            return await eng.apply_experience(
                scope_id=scope_id,
                reaction=body.reaction,
                intensity=body.intensity,
                reflection=body.reflection,
                mode_deltas=body.mode_deltas,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/intentions/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def intentions_list_endpoint(scope_id: str, limit: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        items = await eng.intentions.list_for_scope(scope_id, limit=limit)
        return {"scope_id": scope_id, "intentions": [_intention_dict(i) for i in items]}

    @app.post("/v1/intentions/claim/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def intentions_claim_endpoint(
        scope_id: str, body: IntentionClaimRequest = Body(default_factory=IntentionClaimRequest)
    ) -> dict[str, Any]:
        """Берёт ближайшее запланированное намерение в работу; нет такого — intention=null."""
        eng: BrainEngine = state_holder["engine"]
        claimed = await eng.intentions.claim_next_planned(scope_id, run_ttl_minutes=body.run_ttl_minutes)
        return {"scope_id": scope_id, "intention": _intention_dict(claimed) if claimed else None}

    @app.post("/v1/intentions/complete/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def intentions_complete_endpoint(scope_id: str, body: IntentionCompleteRequest) -> dict[str, Any]:
        """Закрывает активное намерение этого scope; чужое, неизвестное или уже закрытое — 404."""
        eng: BrainEngine = state_holder["engine"]
        done = await eng.complete_intention(
            scope_id=scope_id,
            intention_id=body.intention_id.strip(),
            result=body.result,
            status=body.status,
            reason=body.reason,
        )
        if not done:
            raise HTTPException(status_code=404, detail="No active intention with this id in this scope")
        return {"scope_id": scope_id, "intention_id": body.intention_id.strip(), "status": body.status}

    @app.post("/v1/sleep/{scope_id:path}", dependencies=[Depends(verify_api_key)])
    async def sleep_endpoint(
        scope_id: str, body: SleepRequest = Body(default_factory=SleepRequest)
    ) -> dict[str, Any]:
        eng: BrainEngine = state_holder["engine"]
        return await eng.run_sleep_consolidation(
            scope_id, reward_signal=body.reward_signal
        )

    return app


def main() -> None:
    import uvicorn

    db_target = os.getenv("BRAIN_CORE_DB", "kristina_state.db")
    profile_path = os.getenv("BRAIN_CORE_PROFILE_JSON")
    profile = PersonaProfile.from_json_file(profile_path) if profile_path else DEFAULT_PROFILE

    ollama_models = os.getenv("BRAIN_CORE_OLLAMA_MODEL", "")
    ollama_host = os.getenv("BRAIN_CORE_OLLAMA_HOST", "http://127.0.0.1:11434")
    llm: LLMProvider | None = None
    if ollama_models.strip():
        parts = [m.strip() for m in ollama_models.split(",") if m.strip()]
        provs = [OllamaChatProvider(model=m, host=ollama_host, think=False) for m in parts]
        llm = provs[0] if len(provs) == 1 else FailoverLLMProvider(provs)

    store = create_state_store(Path(db_target) if "://" not in db_target else db_target)
    app = create_control_plane_app(store=store, llm=llm, profile=profile)
    host = os.getenv("BRAIN_CONTROL_HOST", "127.0.0.1")
    port = int(os.getenv("BRAIN_CONTROL_PORT", "8080"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
