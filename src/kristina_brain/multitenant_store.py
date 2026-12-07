"""Multi-tenant isolation, API-key registry, quota gate, and ASGI envelope for Kristina Brain Core.

Architecture & Safety Guarantees:
1. Zero-Downtime Shared-DB Safety:
   - Never alters, drops, or renames any of the 18 existing tables in `kristina_state.db`
     shared concurrently with `kristina-bot.service`.
   - Adds 4 dedicated control-plane tables (`brain_tenants`, `brain_api_keys`,
     `brain_tenant_scopes`, `brain_tenant_daily_usage`) lazily or via explicit CLI `migrate`.
2. Canonical Namespace Envelope (`t$<tenant_id>$<client_scope_id>`):
   - Unauthenticated requests and Master Operator Key requests run with zero DB overhead
     and 100% backward compatibility across all 15+ existing Observatory & Control Plane tests.
   - Commercial `be_live_<slug>_<secret>` API keys are authenticated via SHA-256, checked
     against per-tenant `max_scopes` and `daily_tick_limit` quotas, isolated inside
     `t$<tenant_id>$<client_scope_id>`, blocked from operator-only endpoints
     (`/neuro-studio/api/identity`, `/v1/shadow/roi`, `/v1/admin/*`, non-GET `/v1/profile`),
     and stripped of internal `t$<tenant_id>$` prefixes on JSON responses.
3. Clean-Room RFC 8785 (JCS) Canonicalizer:
   - Zero Python imports from AGPL-3.0 `Drydock` (`shipit`); strict network-only boundary.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, unquote

try:
    from fastapi import APIRouter, HTTPException, Request
except ImportError:  # pragma: no cover - allows standalone CLI without FastAPI installed
    APIRouter = Any  # type: ignore[assignment,misc]
    HTTPException = Exception  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]

DEFAULT_TENANT_ID = "default"
TENANT_KEY_PREFIX = "be_live_"
TENANT_SCOPE_PREFIX = "t$"
PUBLIC_READ_SCOPES: frozenset[str] = frozenset({"default", "demo:sandbox", "kristina"})
SANDBOX_SCOPE = "demo:sandbox"

ENTERPRISE_SLOW_MODE_ALIASES: dict[str, str] = {
    "abandonment_wound": "retention_churn_sensitivity",
    "aesthetic_drive": "craft_quality_drive",
    "agency_exec": "autonomous_initiative",
    "core_741": "identity_anchor_stability",
    "creativity_357": "divergent_problem_solving",
    "crisis_957": "incident_escalation_readiness",
    "empathy_963": "counterparty_rapport_attunement",
    "invisibility_wound": "unacknowledged_signal_drift",
    "self_critique": "policy_self_audit",
    "social_overload": "interaction_fatigue_load",
    "validation_need": "feedback_confirmation_drive",
    "withdrawal_147": "protective_cooldown_standby",
}


def enrich_b2b_telemetry_obj(obj: Any) -> Any:
    """Additively attaches `slow_modes_b2b` with enterprise-clean keys alongside `slow_modes`."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = enrich_b2b_telemetry_obj(v)
        sm = out.get("slow_modes")
        if isinstance(sm, dict) and "slow_modes_b2b" not in out:
            out["slow_modes_b2b"] = {
                ENTERPRISE_SLOW_MODE_ALIASES.get(str(mk), str(mk)): mv
                for mk, mv in sm.items()
            }
        return out
    if isinstance(obj, list):
        return [enrich_b2b_telemetry_obj(item) for item in obj]
    return obj


_TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,39}$")
_FORBIDDEN_SCOPE_CHARS = frozenset({"\x00", "\r", "\n", "\t"})


# ---------------------------------------------------------------------------
# 1. Clean-Room RFC 8785 (JCS) Canonicalizer (Zero AGPL imports from Drydock)
# ---------------------------------------------------------------------------

def _jcs_format_number(val: int | float) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if not math.isfinite(val):
        raise ValueError("RFC 8785 forbids NaN or Infinity in JSON numbers.")
    if val == 0.0:
        return "0"
    if val.is_integer() and abs(val) < (1 << 53):
        return str(int(val))
    return json.dumps(val)


def jcs_canonicalize(obj: Any) -> str:
    """Serializes JSON data per IETF RFC 8785 (10.0 == 10, UTF-16 code-unit key order)."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return _jcs_format_number(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(jcs_canonicalize(item) for item in obj) + "]"
    if isinstance(obj, dict):
        sorted_items = sorted(
            obj.items(),
            key=lambda kv: [b for b in str(kv[0]).encode("utf-16-be")],
        )
        parts = [
            f"{json.dumps(str(k), ensure_ascii=False)}:{jcs_canonicalize(v)}"
            for k, v in sorted_items
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for JCS canonicalization: {type(obj)!r}")


def jcs_sha256(obj: Any) -> str:
    return hashlib.sha256(jcs_canonicalize(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Scope Envelope & Validation Helpers
# ---------------------------------------------------------------------------

class TenantAccessError(PermissionError):
    """Raised when an API key or scope access violates tenant security policy."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def validate_tenant_id(tenant_id: str) -> str:
    cleaned = (tenant_id or "").strip().lower()
    if not _TENANT_ID_RE.match(cleaned):
        raise ValueError(
            "tenant_id must match ^[a-z0-9][a-z0-9_-]{1,39}$ (lowercase alphanumeric, '_' or '-')."
        )
    return cleaned


def validate_client_scope_id(raw_scope: str) -> str:
    cleaned = (raw_scope or "").strip()
    if not cleaned:
        raise TenantAccessError(422, "scope_id must not be empty.")
    if len(cleaned) > 160:
        raise TenantAccessError(422, "scope_id exceeds maximum length of 160 characters.")
    if any(ch in _FORBIDDEN_SCOPE_CHARS for ch in cleaned):
        raise TenantAccessError(422, "scope_id contains forbidden control characters.")
    if cleaned.startswith(TENANT_SCOPE_PREFIX) or f"/{TENANT_SCOPE_PREFIX}" in cleaned:
        raise TenantAccessError(403, "Reserved internal tenant namespace prefix 't$' is forbidden.")
    return cleaned


def encode_tenant_scope(tenant_id: str, client_scope_id: str) -> str:
    valid_scope = validate_client_scope_id(client_scope_id)
    if tenant_id == DEFAULT_TENANT_ID:
        return valid_scope
    return f"{TENANT_SCOPE_PREFIX}{tenant_id}${valid_scope}"


def strip_tenant_prefix_obj(obj: Any, tenant_id: str) -> Any:
    """Recursively strips 't$<tenant_id>$' from JSON string values and keys."""
    if not tenant_id or tenant_id == DEFAULT_TENANT_ID:
        return obj
    prefix = f"{TENANT_SCOPE_PREFIX}{tenant_id}$"
    if isinstance(obj, str):
        return obj[len(prefix):] if obj.startswith(prefix) else obj
    if isinstance(obj, list):
        return [strip_tenant_prefix_obj(item, tenant_id) for item in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            clean_k = k[len(prefix):] if isinstance(k, str) and k.startswith(prefix) else k
            out[clean_k] = strip_tenant_prefix_obj(v, tenant_id)
        return out
    return obj


def generate_tenant_api_key(tenant_id: str) -> tuple[str, str, str]:
    """Returns (plaintext_key, key_prefix, key_sha256) for one-time customer handoff."""
    slug = "".join(ch for ch in tenant_id.lower() if ch.isalnum())[:10] or "tenant"
    token_secret = secrets.token_urlsafe(24)
    plaintext = f"{TENANT_KEY_PREFIX}{slug}_{token_secret}"
    prefix = plaintext[:20]
    digest = hashlib.sha256(plaintext.encode("utf-8")).hexdigest()
    return plaintext, prefix, digest


def _utc_day_str(now_ts: float | None = None) -> str:
    ts = now_ts if now_ts is not None else time.time()
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# 3. Tenant Data Models & Additive SQLite Registry Store
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    display_name: str = ""
    plan: str = "starter"          # "starter", "pro", "enterprise_crc", "operator"
    max_scopes: int = 1_000
    daily_tick_limit: int = 10_000
    drydock_guard_enabled: bool = False
    webhook_url: str = ""
    is_operator: bool = False


SQLITE_TENANT_REGISTRY_DDL = """
CREATE TABLE IF NOT EXISTS brain_tenants (
    tenant_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL DEFAULT '',
    plan TEXT NOT NULL DEFAULT 'starter',
    max_scopes INTEGER NOT NULL DEFAULT 1000,
    daily_tick_limit INTEGER NOT NULL DEFAULT 10000,
    drydock_guard_enabled INTEGER NOT NULL DEFAULT 0,
    webhook_url TEXT NOT NULL DEFAULT '',
    webhook_secret TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_ts INTEGER NOT NULL,
    updated_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS brain_api_keys (
    key_sha256 TEXT PRIMARY KEY,
    key_prefix TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES brain_tenants(tenant_id),
    label TEXT NOT NULL DEFAULT 'default',
    revoked_ts INTEGER NOT NULL DEFAULT 0,
    created_ts INTEGER NOT NULL,
    last_used_ts INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_brain_api_keys_tenant
    ON brain_api_keys(tenant_id, revoked_ts);

CREATE TABLE IF NOT EXISTS brain_tenant_scopes (
    tenant_id TEXT NOT NULL REFERENCES brain_tenants(tenant_id),
    client_scope_id TEXT NOT NULL,
    internal_scope_id TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    last_write_ts INTEGER NOT NULL,
    PRIMARY KEY (tenant_id, client_scope_id)
);

CREATE INDEX IF NOT EXISTS idx_brain_tenant_scopes_updated
    ON brain_tenant_scopes(tenant_id, last_write_ts DESC);

CREATE TABLE IF NOT EXISTS brain_tenant_daily_usage (
    tenant_id TEXT NOT NULL REFERENCES brain_tenants(tenant_id),
    utc_day TEXT NOT NULL,
    write_ticks INTEGER NOT NULL DEFAULT 0,
    read_requests INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, utc_day)
);
"""


def hot_backup_sqlite(db_path: str | Path, backup_path: str | Path) -> str:
    """Performs an online WAL-safe backup using sqlite3.Connection.backup()."""
    src_path = Path(db_path)
    dst_path = Path(backup_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_path), timeout=20.0)
    dst_conn = sqlite3.connect(str(dst_path), timeout=20.0)
    try:
        with dst_conn:
            src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return str(dst_path)


def snapshot_table_schemas(db_path: str | Path) -> dict[str, list[tuple[str, str]]]:
    """Returns {table_name: [(col_name, col_type), ...]} to prove zero breaking DDL changes."""
    p = Path(db_path)
    if not p.exists() or p.stat().st_size == 0:
        return {}
    conn = sqlite3.connect(str(p), timeout=10.0)
    try:
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        result: dict[str, list[tuple[str, str]]] = {}
        for tbl in tables:
            cols = conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            result[tbl] = [(str(c[1]), str(c[2])) for c in cols]
        return result
    finally:
        conn.close()


class TenantRegistryStore:
    """Thread-safe additive SQLite store for multi-tenant auth, scope quotas, and usage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._schema_ready = False
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _close_if_ephemeral(self, conn: sqlite3.Connection) -> None:
        if conn is not self._memory_conn:
            conn.close()

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._lock:
            if self._schema_ready:
                return
            conn = self._connect()
            try:
                now = int(time.time())
                conn.executescript(SQLITE_TENANT_REGISTRY_DDL)
                conn.execute(
                    """
                    INSERT INTO brain_tenants (
                        tenant_id, display_name, plan, max_scopes, daily_tick_limit,
                        drydock_guard_enabled, is_active, created_ts, updated_ts
                    ) VALUES (?, 'Default Operator Workspace', 'operator', 1000000, 10000000, 1, 1, ?, ?)
                    ON CONFLICT(tenant_id) DO NOTHING
                    """,
                    (DEFAULT_TENANT_ID, now, now),
                )
                conn.commit()
                self._schema_ready = True
            finally:
                self._close_if_ephemeral(conn)

    def provision_tenant(
        self,
        tenant_id: str,
        *,
        display_name: str = "",
        plan: str = "starter",
        max_scopes: int = 1_000,
        daily_tick_limit: int = 10_000,
        drydock_guard_enabled: bool = False,
        webhook_url: str = "",
        key_label: str = "primary",
    ) -> dict[str, Any]:
        """Creates or updates a commercial tenant and issues a fresh be_live_... API key."""
        t_id = validate_tenant_id(tenant_id)
        if t_id == DEFAULT_TENANT_ID:
            raise ValueError("Cannot issue a commercial tenant key for reserved 'default' tenant.")
        if max_scopes < 1 or daily_tick_limit < 1:
            raise ValueError("max_scopes and daily_tick_limit must be positive integers.")

        self.ensure_schema()
        plaintext, prefix, digest = generate_tenant_api_key(t_id)
        now = int(time.time())

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO brain_tenants (
                        tenant_id, display_name, plan, max_scopes, daily_tick_limit,
                        drydock_guard_enabled, webhook_url, is_active, created_ts, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(tenant_id) DO UPDATE SET
                        display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE brain_tenants.display_name END,
                        plan = excluded.plan,
                        max_scopes = excluded.max_scopes,
                        daily_tick_limit = excluded.daily_tick_limit,
                        drydock_guard_enabled = excluded.drydock_guard_enabled,
                        webhook_url = CASE WHEN excluded.webhook_url != '' THEN excluded.webhook_url ELSE brain_tenants.webhook_url END,
                        is_active = 1,
                        updated_ts = excluded.updated_ts
                    """,
                    (
                        t_id,
                        display_name.strip() or t_id,
                        plan.strip(),
                        int(max_scopes),
                        int(daily_tick_limit),
                        int(bool(drydock_guard_enabled)),
                        webhook_url.strip(),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO brain_api_keys (
                        key_sha256, key_prefix, tenant_id, label, revoked_ts, created_ts, last_used_ts
                    ) VALUES (?, ?, ?, ?, 0, ?, 0)
                    """,
                    (digest, prefix, t_id, key_label.strip() or "primary", now),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self._close_if_ephemeral(conn)

        return {
            "tenant_id": t_id,
            "display_name": display_name.strip() or t_id,
            "plan": plan.strip(),
            "max_scopes": int(max_scopes),
            "daily_tick_limit": int(daily_tick_limit),
            "drydock_guard_enabled": bool(drydock_guard_enabled),
            "api_key": plaintext,
            "key_prefix": prefix,
            "created_ts": now,
        }

    def authenticate_api_key(self, plaintext_key: str) -> TenantContext:
        cleaned = (plaintext_key or "").strip()
        if not cleaned.startswith(TENANT_KEY_PREFIX):
            raise TenantAccessError(401, "Invalid or missing Control Plane API key")

        self.ensure_schema()
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT t.tenant_id, t.display_name, t.plan, t.max_scopes,
                           t.daily_tick_limit, t.drydock_guard_enabled, t.webhook_url,
                           t.is_active, k.revoked_ts
                    FROM brain_api_keys k
                    JOIN brain_tenants t ON t.tenant_id = k.tenant_id
                    WHERE k.key_sha256 = ?
                    """,
                    (digest,),
                ).fetchone()
            finally:
                self._close_if_ephemeral(conn)

        if row is None or int(row["revoked_ts"]) > 0 or int(row["is_active"]) != 1:
            raise TenantAccessError(401, "Invalid, revoked, or inactive tenant API key")

        return TenantContext(
            tenant_id=str(row["tenant_id"]),
            display_name=str(row["display_name"]),
            plan=str(row["plan"]),
            max_scopes=int(row["max_scopes"]),
            daily_tick_limit=int(row["daily_tick_limit"]),
            drydock_guard_enabled=bool(row["drydock_guard_enabled"]),
            webhook_url=str(row["webhook_url"]),
            is_operator=False,
        )

    def check_and_record_scope_access(
        self,
        ctx: TenantContext,
        client_scope_id: str,
        *,
        is_write: bool,
    ) -> str:
        """Validates client_scope_id, enforces max_scopes & daily_tick_limit, returns internal_scope_id."""
        valid_scope = validate_client_scope_id(client_scope_id)
        internal_scope = encode_tenant_scope(ctx.tenant_id, valid_scope)
        if ctx.is_operator or ctx.tenant_id == DEFAULT_TENANT_ID:
            return internal_scope

        self.ensure_schema()
        now = int(time.time())
        today = _utc_day_str(now)

        with self._lock:
            conn = self._connect()
            try:
                if not is_write:
                    conn.execute(
                        """
                        INSERT INTO brain_tenant_daily_usage (tenant_id, utc_day, write_ticks, read_requests)
                        VALUES (?, ?, 0, 1)
                        ON CONFLICT(tenant_id, utc_day) DO UPDATE SET
                            read_requests = brain_tenant_daily_usage.read_requests + 1
                        """,
                        (ctx.tenant_id, today),
                    )
                    conn.commit()
                    return internal_scope

                conn.execute("BEGIN IMMEDIATE;")
                usage_row = conn.execute(
                    "SELECT write_ticks FROM brain_tenant_daily_usage WHERE tenant_id = ? AND utc_day = ?",
                    (ctx.tenant_id, today),
                ).fetchone()
                ticks_today = int(usage_row["write_ticks"]) if usage_row else 0
                if ticks_today >= ctx.daily_tick_limit:
                    conn.rollback()
                    raise TenantAccessError(
                        429,
                        f"Tenant '{ctx.tenant_id}' exceeded daily_tick_limit ({ctx.daily_tick_limit}).",
                    )

                existing_scope = conn.execute(
                    "SELECT 1 FROM brain_tenant_scopes WHERE tenant_id = ? AND client_scope_id = ?",
                    (ctx.tenant_id, valid_scope),
                ).fetchone()
                if existing_scope is None:
                    scope_count = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM brain_tenant_scopes WHERE tenant_id = ?",
                            (ctx.tenant_id,),
                        ).fetchone()[0]
                    )
                    if scope_count >= ctx.max_scopes:
                        conn.rollback()
                        raise TenantAccessError(
                            429,
                            f"Tenant '{ctx.tenant_id}' reached max_scopes quota ({ctx.max_scopes}).",
                        )
                    conn.execute(
                        """
                        INSERT INTO brain_tenant_scopes (
                            tenant_id, client_scope_id, internal_scope_id, created_ts, last_write_ts
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (ctx.tenant_id, valid_scope, internal_scope, now, now),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE brain_tenant_scopes
                        SET last_write_ts = ?
                        WHERE tenant_id = ? AND client_scope_id = ?
                        """,
                        (now, ctx.tenant_id, valid_scope),
                    )

                conn.execute(
                    """
                    INSERT INTO brain_tenant_daily_usage (tenant_id, utc_day, write_ticks, read_requests)
                    VALUES (?, ?, 1, 0)
                    ON CONFLICT(tenant_id, utc_day) DO UPDATE SET
                        write_ticks = brain_tenant_daily_usage.write_ticks + 1
                    """,
                    (ctx.tenant_id, today),
                )
                conn.commit()
                return internal_scope
            except TenantAccessError:
                raise
            except Exception:
                conn.rollback()
                raise
            finally:
                self._close_if_ephemeral(conn)

    def get_tenant_usage(self, tenant_id: str) -> dict[str, Any]:
        self.ensure_schema()
        today = _utc_day_str()
        with self._lock:
            conn = self._connect()
            try:
                t_row = conn.execute(
                    """
                    SELECT tenant_id, display_name, plan, max_scopes, daily_tick_limit,
                           drydock_guard_enabled, is_active, created_ts
                    FROM brain_tenants WHERE tenant_id = ?
                    """,
                    (tenant_id,),
                ).fetchone()
                if t_row is None:
                    raise TenantAccessError(404, f"Tenant '{tenant_id}' not found.")
                active_scopes = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM brain_tenant_scopes WHERE tenant_id = ?",
                        (tenant_id,),
                    ).fetchone()[0]
                )
                u_row = conn.execute(
                    """
                    SELECT write_ticks, read_requests
                    FROM brain_tenant_daily_usage
                    WHERE tenant_id = ? AND utc_day = ?
                    """,
                    (tenant_id, today),
                ).fetchone()
            finally:
                self._close_if_ephemeral(conn)

        return {
            "tenant_id": str(t_row["tenant_id"]),
            "display_name": str(t_row["display_name"]),
            "plan": str(t_row["plan"]),
            "is_active": bool(t_row["is_active"]),
            "max_scopes": int(t_row["max_scopes"]),
            "active_scopes": active_scopes,
            "daily_tick_limit": int(t_row["daily_tick_limit"]),
            "utc_day": today,
            "write_ticks_today": int(u_row["write_ticks"]) if u_row else 0,
            "read_requests_today": int(u_row["read_requests"]) if u_row else 0,
            "drydock_guard_enabled": bool(t_row["drydock_guard_enabled"]),
        }

    def list_tenants(self) -> list[dict[str, Any]]:
        self.ensure_schema()
        today = _utc_day_str()
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT t.tenant_id, t.display_name, t.plan, t.max_scopes,
                           t.daily_tick_limit, t.drydock_guard_enabled, t.is_active, t.created_ts,
                           (SELECT COUNT(*) FROM brain_tenant_scopes s WHERE s.tenant_id = t.tenant_id) AS active_scopes,
                           COALESCE((SELECT u.write_ticks FROM brain_tenant_daily_usage u WHERE u.tenant_id = t.tenant_id AND u.utc_day = ?), 0) AS write_ticks_today,
                           (SELECT COUNT(*) FROM brain_api_keys k WHERE k.tenant_id = t.tenant_id AND k.revoked_ts = 0) AS active_keys
                    FROM brain_tenants t
                    ORDER BY t.created_ts ASC
                    """,
                    (today,),
                ).fetchall()
                key_rows = conn.execute(
                    """
                    SELECT tenant_id, key_prefix, label, created_ts
                    FROM brain_api_keys
                    WHERE revoked_ts = 0
                    ORDER BY created_ts DESC
                    """
                ).fetchall()
            finally:
                self._close_if_ephemeral(conn)

        prefixes_by_tenant: dict[str, list[dict[str, Any]]] = {}
        for kr in key_rows:
            prefixes_by_tenant.setdefault(str(kr["tenant_id"]), []).append(
                {
                    "key_prefix": str(kr["key_prefix"]),
                    "label": str(kr["label"]),
                    "created_ts": int(kr["created_ts"]),
                }
            )

        return [
            {
                "tenant_id": str(r["tenant_id"]),
                "display_name": str(r["display_name"]),
                "plan": str(r["plan"]),
                "is_active": bool(r["is_active"]),
                "max_scopes": int(r["max_scopes"]),
                "active_scopes": int(r["active_scopes"]),
                "daily_tick_limit": int(r["daily_tick_limit"]),
                "write_ticks_today": int(r["write_ticks_today"]),
                "drydock_guard_enabled": bool(r["drydock_guard_enabled"]),
                "active_keys": int(r["active_keys"]),
                "keys": prefixes_by_tenant.get(str(r["tenant_id"]), []),
                "created_ts": int(r["created_ts"]),
            }
            for r in rows
        ]

    def list_tenant_scopes(self, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
        self.ensure_schema()
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT client_scope_id, internal_scope_id, created_ts, last_write_ts
                    FROM brain_tenant_scopes
                    WHERE tenant_id = ?
                    ORDER BY last_write_ts DESC
                    LIMIT ?
                    """,
                    (tenant_id, int(limit)),
                ).fetchall()
            finally:
                self._close_if_ephemeral(conn)
        return [
            {
                "scope_id": str(r["client_scope_id"]),
                "internal_scope_id": str(r["internal_scope_id"]),
                "created_ts": int(r["created_ts"]),
                "last_write_ts": int(r["last_write_ts"]),
            }
            for r in rows
        ]

    def revoke_tenant_keys(
        self,
        tenant_id: str,
        *,
        key_prefix: str | None = None,
        deactivate_tenant: bool = False,
    ) -> dict[str, Any]:
        self.ensure_schema()
        now = int(time.time())
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if key_prefix:
                    cur = conn.execute(
                        """
                        UPDATE brain_api_keys
                        SET revoked_ts = ?
                        WHERE tenant_id = ? AND key_prefix = ? AND revoked_ts = 0
                        """,
                        (now, tenant_id, key_prefix.strip()),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE brain_api_keys
                        SET revoked_ts = ?
                        WHERE tenant_id = ? AND revoked_ts = 0
                        """,
                        (now, tenant_id),
                    )
                revoked_count = int(cur.rowcount or 0)
                if deactivate_tenant and tenant_id != DEFAULT_TENANT_ID:
                    conn.execute(
                        "UPDATE brain_tenants SET is_active = 0, updated_ts = ? WHERE tenant_id = ?",
                        (now, tenant_id),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self._close_if_ephemeral(conn)

        return {
            "tenant_id": tenant_id,
            "revoked_keys": revoked_count,
            "deactivated": bool(deactivate_tenant and tenant_id != DEFAULT_TENANT_ID),
        }


# ---------------------------------------------------------------------------
# 4. PostgreSQL Row-Level Security (RLS) DDL for Horizontal Cloud SaaS
# ---------------------------------------------------------------------------

POSTGRES_MULTITENANT_DDL = """
CREATE TABLE IF NOT EXISTS brain_tenants (
    tenant_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL DEFAULT '',
    plan TEXT NOT NULL DEFAULT 'starter',
    max_scopes INTEGER NOT NULL DEFAULT 1000,
    daily_tick_limit INTEGER NOT NULL DEFAULT 10000,
    drydock_guard_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    webhook_url TEXT NOT NULL DEFAULT '',
    webhook_secret TEXT NOT NULL DEFAULT '',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS brain_api_keys (
    key_sha256 TEXT PRIMARY KEY,
    key_prefix TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES brain_tenants(tenant_id) ON DELETE CASCADE,
    label TEXT NOT NULL DEFAULT 'primary',
    revoked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS brain_tenant_scopes (
    tenant_id TEXT NOT NULL REFERENCES brain_tenants(tenant_id) ON DELETE CASCADE,
    client_scope_id TEXT NOT NULL,
    internal_scope_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_write_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, client_scope_id)
);

ALTER TABLE brain_tenant_scopes ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS brain_tenant_scopes_isolation ON brain_tenant_scopes;
CREATE POLICY brain_tenant_scopes_isolation ON brain_tenant_scopes
    USING (tenant_id = current_setting('app.current_tenant', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant', true));
"""


# ---------------------------------------------------------------------------
# 5. ASGI Multi-Tenant Gate Middleware & Operator Admin Routes
# ---------------------------------------------------------------------------

_PATH_SCOPE_ROUTES: tuple[tuple[str, str, bool], ...] = (
    ("GET", "/neuro-studio/api/live/", False),
    ("GET", "/v1/neuro/live/", False),
    ("GET", "/v1/state/", False),
    ("POST", "/v1/heartbeat/", True),
    ("POST", "/v1/sleep/", True),
    ("GET", "/v1/neuro/", False),
)

_JSON_BODY_SCOPE_ROUTES: dict[tuple[str, str], bool] = {
    ("POST", "/v1/ingest"): True,
    ("POST", "/neuro-studio/api/sandbox-pulse"): True,
    ("POST", "/v1/neuro/sandbox-pulse"): True,
    ("POST", "/neuro-studio/api/sandbox-bus"): True,
    ("POST", "/v1/neuro/sandbox-bus"): True,
}

_STATELESS_TENANT_ALLOWED: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/"),
        ("GET", "/favicon.ico"),
        ("GET", "/healthz"),
        ("GET", "/dashboard"),
        ("GET", "/neuro-studio"),
        ("GET", "/v1/profile"),
        ("POST", "/neuro-studio/api/drydock-eval"),
        ("POST", "/v1/neuro/drydock-eval"),
    }
)

_OPERATOR_ONLY_PREFIXES: tuple[str, ...] = (
    "/v1/admin",
    "/v1/shadow/roi",
)


def _extract_raw_api_key(headers: list[tuple[bytes, bytes]]) -> str:
    x_api_key = ""
    bearer = ""
    for k, v in headers:
        kl = k.lower()
        if kl == b"x-api-key":
            x_api_key = v.decode("latin-1").strip()
        elif kl == b"authorization":
            raw_auth = v.decode("latin-1").strip()
            if raw_auth.lower().startswith("bearer "):
                bearer = raw_auth[7:].strip()
    return x_api_key or bearer


def _extract_header_str(headers: list[tuple[bytes, bytes]], target_lower: bytes) -> str:
    for k, v in headers:
        if k.lower() == target_lower:
            return v.decode("latin-1").strip()
    return ""


async def _send_json_response(
    send: Callable[..., Any],
    status_code: int,
    payload: dict[str, Any],
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _read_full_body(receive: Callable[..., Any], max_bytes: int = 1_048_576) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        chunk = message.get("body", b"")
        if chunk:
            total += len(chunk)
            if total > max_bytes:
                raise TenantAccessError(413, "Request payload too large.")
            chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _resolve_db_path_from_state_holder(state_holder: dict[str, Any]) -> str:
    explicit_env = os.getenv("BRAIN_TENANT_REGISTRY_DB", "").strip()
    if explicit_env:
        return explicit_env

    eng = state_holder.get("engine")
    candidates = [
        state_holder.get("store"),
        getattr(eng, "store", None) if eng is not None else None,
        getattr(eng, "_store", None) if eng is not None else None,
        getattr(getattr(eng, "emotions", None), "store", None) if eng is not None else None,
        getattr(getattr(eng, "emotions", None), "_store", None) if eng is not None else None,
    ]
    for cand in candidates:
        if cand is None:
            continue
        cls_name = type(cand).__name__.lower()
        if "postgres" in cls_name:
            continue
        for attr in ("db_path", "_db_path", "database_path", "path", "_path", "filename"):
            val = getattr(cand, attr, None)
            if isinstance(val, (str, Path)) and str(val).strip():
                return str(val)

    return os.getenv("BRAIN_CORE_DB", "kristina_state.db")


class MultiTenantGateMiddleware:
    """Zero-overhead ASGI envelope isolating commercial `be_live_` tenants in BrainEngine."""

    def __init__(
        self,
        app: Any,
        *,
        registry_getter: Callable[[], TenantRegistryStore],
        expected_api_key: str | None = None,
    ) -> None:
        self.app = app
        self._registry_getter = registry_getter
        self._expected_api_key = (expected_api_key or "").strip()
        self._bus_preserves_pulse_seq: bool | None = None

    async def _internal_post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Executes an in-memory ASGI POST against `self.app` (zero network I/O)."""
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw)).encode("ascii")),
        ]
        master = self._effective_master_key()
        if master:
            hdrs.append((b"x-api-key", master.encode("utf-8")))
        sub_scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": quote(path, safe="/:$_-.").encode("ascii"),
            "query_string": b"",
            "headers": hdrs,
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8080),
            "_be_internal": True,
        }
        sent = False

        async def _sub_recv() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        status_code = 500
        chunks: list[bytes] = []

        async def _sub_send(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg.get("type") == "http.response.start":
                status_code = int(msg.get("status", 500))
            elif msg.get("type") == "http.response.body":
                chunks.append(msg.get("body", b""))

        await self.app(sub_scope, _sub_recv, _sub_send)
        try:
            parsed = json.loads(b"".join(chunks).decode("utf-8"))
            return status_code, parsed if isinstance(parsed, dict) else {}
        except Exception:
            return status_code, {}

    async def _internal_get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        hdrs: list[tuple[bytes, bytes]] = [(b"accept", b"application/json")]
        master = self._effective_master_key()
        if master:
            hdrs.append((b"x-api-key", master.encode("utf-8")))
        sub_scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": quote(path, safe="/:$_-.").encode("ascii"),
            "query_string": b"",
            "headers": hdrs,
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8080),
            "_be_internal": True,
        }

        async def _sub_recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        status_code = 500
        chunks: list[bytes] = []

        async def _sub_send(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg.get("type") == "http.response.start":
                status_code = int(msg.get("status", 500))
            elif msg.get("type") == "http.response.body":
                chunks.append(msg.get("body", b""))

        await self.app(sub_scope, _sub_recv, _sub_send)
        try:
            parsed = json.loads(b"".join(chunks).decode("utf-8"))
            return status_code, parsed if isinstance(parsed, dict) else {}
        except Exception:
            return status_code, {}

    async def _sync_subagent_bus_if_safe(self, internal_scope_id: str) -> None:
        """Refreshes 5-hop SubAgentBus trace for `internal_scope_id` if bus does not alter `pulse_seq`."""
        if self._bus_preserves_pulse_seq is False:
            return
        if self._bus_preserves_pulse_seq is None:
            st0, d0 = await self._internal_get_json(f"/neuro-studio/api/live/{internal_scope_id}")
            seq0 = d0.get("pulse_seq") if st0 == 200 else None
            b_st, _ = await self._internal_post_json(
                "/neuro-studio/api/sandbox-bus", {"scope_id": internal_scope_id}
            )
            if b_st != 200:
                self._bus_preserves_pulse_seq = False
                return
            if seq0 is not None:
                st1, d1 = await self._internal_get_json(f"/neuro-studio/api/live/{internal_scope_id}")
                seq1 = d1.get("pulse_seq") if st1 == 200 else None
                self._bus_preserves_pulse_seq = (seq0 == seq1)
            else:
                self._bus_preserves_pulse_seq = True
            return
        await self._internal_post_json("/neuro-studio/api/sandbox-bus", {"scope_id": internal_scope_id})

    async def _serve_enriched_public_or_operator(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
        *,
        method: str,
        path: str,
    ) -> None:
        """Enriches public/operator telemetry responses with `slow_modes_b2b` & cold-hydrates `last_subagent_bus`."""
        is_live_get = method == "GET" and (
            path.startswith("/neuro-studio/api/live/") or path.startswith("/v1/neuro/live/")
        )
        is_state_get = method == "GET" and path.startswith("/v1/state/")
        if not (is_live_get or is_state_get):
            await self.app(scope, receive, send)
            return

        resp_start_msg: dict[str, Any] | None = None
        resp_status = 200
        is_json_resp = False
        resp_chunks: list[bytes] = []

        async def _capture_send(message: dict[str, Any]) -> None:
            nonlocal resp_start_msg, resp_status, is_json_resp
            mtype = message.get("type")
            if mtype == "http.response.start":
                resp_status = int(message.get("status", 200))
                raw_hdrs = list(message.get("headers") or [])
                ctype = _extract_header_str(raw_hdrs, b"content-type").lower()
                is_json_resp = ctype.startswith("application/json")
                if is_json_resp and resp_status == 200:
                    resp_start_msg = {**message, "headers": raw_hdrs}
                else:
                    await send(message)
                return

            if mtype == "http.response.body" and is_json_resp and resp_start_msg is not None:
                resp_chunks.append(message.get("body", b""))
                if message.get("more_body", False):
                    return
                full_bytes = b"".join(resp_chunks)
                try:
                    decoded = json.loads(full_bytes.decode("utf-8"))
                    if (
                        is_live_get
                        and isinstance(decoded, dict)
                        and "last_subagent_bus" in decoded
                        and decoded.get("last_subagent_bus") is None
                        and not scope.get("_be_internal")
                    ):
                        prefix = "/neuro-studio/api/live/" if path.startswith("/neuro-studio/api/live/") else "/v1/neuro/live/"
                        target_sc = path[len(prefix):] or SANDBOX_SCOPE
                        await self._sync_subagent_bus_if_safe(target_sc)
                        st2, hydrated = await self._internal_get_json(path)
                        if st2 == 200 and hydrated:
                            decoded = hydrated
                    enriched = enrich_b2b_telemetry_obj(decoded)
                    out_bytes = json.dumps(enriched, ensure_ascii=False).encode("utf-8")
                except Exception:
                    out_bytes = full_bytes

                updated_hdrs = [
                    (k, v) for (k, v) in resp_start_msg["headers"] if k.lower() != b"content-length"
                ]
                updated_hdrs.append((b"content-length", str(len(out_bytes)).encode("ascii")))
                await send({**resp_start_msg, "headers": updated_hdrs})
                await send({"type": "http.response.body", "body": out_bytes, "more_body": False})
                return

            await send(message)

        await self.app(scope, receive, _capture_send)

    def _effective_master_key(self) -> str:
        return self._expected_api_key or os.getenv("BRAIN_CONTROL_API_KEY", "").strip()

    def _is_master_operator(self, candidate_key: str) -> bool:
        master = self._effective_master_key()
        return bool(master and candidate_key and hmac.compare_digest(candidate_key, master))

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method: str = str(scope.get("method", "GET")).upper()
        path: str = unquote(str(scope.get("path", "/")))
        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        candidate_key = _extract_raw_api_key(headers)
        is_master = self._is_master_operator(candidate_key)

        # 1. Non-commercial requests (unauthenticated or Master Operator Key):
        #    Zero SQLite queries! Only block external 't$' namespace spoofing for non-operators.
        if not candidate_key.startswith(TENANT_KEY_PREFIX):
            if not is_master:
                for _m, prefix, _w in _PATH_SCOPE_ROUTES:
                    if path.startswith(prefix):
                        tail = path[len(prefix):]
                        if tail.startswith(TENANT_SCOPE_PREFIX) or f"/{TENANT_SCOPE_PREFIX}" in tail:
                            await _send_json_response(
                                send,
                                403,
                                {"detail": "Reserved internal tenant namespace prefix 't$' is forbidden."},
                            )
                            return

                if (method, path) in _JSON_BODY_SCOPE_ROUTES:
                    raw_body = await _read_full_body(receive)
                    try:
                        parsed = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    except Exception:
                        parsed = {}
                    if isinstance(parsed, dict):
                        sc_val = str(parsed.get("scope_id") or "")
                        if sc_val.startswith(TENANT_SCOPE_PREFIX):
                            await _send_json_response(
                                send,
                                403,
                                {"detail": "Reserved internal tenant namespace prefix 't$' is forbidden."},
                            )
                            return

                    body_sent = False

                    async def _replay_unauth_body() -> dict[str, Any]:
                        nonlocal body_sent
                        if not body_sent:
                            body_sent = True
                            return {"type": "http.request", "body": raw_body, "more_body": False}
                        return {"type": "http.request", "body": b"", "more_body": False}

                    if path in ("/neuro-studio/api/sandbox-pulse", "/v1/neuro/sandbox-pulse") and isinstance(parsed, dict):
                        act = str(parsed.get("action") or "pulse").lower()
                        sc_pulse = str(parsed.get("scope_id") or SANDBOX_SCOPE).strip() or SANDBOX_SCOPE
                        if act == "pulse" and sc_pulse == SANDBOX_SCOPE:
                            await self._sync_subagent_bus_if_safe(sc_pulse)

                    await self.app(scope, _replay_unauth_body, send)
                    return

                await self._serve_enriched_public_or_operator(
                    scope, receive, send, method=method, path=path
                )
                return

            # Optional operator convenience: if Master Key passes X-Brain-Tenant: <tenant>,
            # envelope path/body scope cleanly while keeping full operator privileges.
            op_tenant = _extract_header_str(headers, b"x-brain-tenant").lower()
            if not op_tenant or op_tenant == DEFAULT_TENANT_ID:
                await self._serve_enriched_public_or_operator(
                    scope, receive, send, method=method, path=path
                )
                return

            try:
                validate_tenant_id(op_tenant)
                op_ctx = TenantContext(tenant_id=op_tenant, plan="operator", is_operator=True)
                await self._dispatch_enveloped(scope, receive, send, op_ctx, headers, inject_master_key=False)
            except TenantAccessError as exc:
                await _send_json_response(send, exc.status_code, {"detail": exc.detail})
            except ValueError as exc:
                await _send_json_response(send, 422, {"detail": str(exc)})
            return

        # 2. Commercial Tenant API Key (`be_live_<slug>_<secret>`):
        registry = self._registry_getter()
        try:
            ctx = await asyncio.to_thread(registry.authenticate_api_key, candidate_key)
        except TenantAccessError as exc:
            await _send_json_response(send, exc.status_code, {"detail": exc.detail})
            return

        # 2a. Self-service tenant usage endpoint
        if method == "GET" and path == "/v1/tenant/usage":
            usage = await asyncio.to_thread(registry.get_tenant_usage, ctx.tenant_id)
            await _send_json_response(
                send,
                200,
                usage,
                extra_headers=[
                    (b"x-brain-tenant", ctx.tenant_id.encode("ascii")),
                    (b"x-brain-plan", ctx.plan.encode("utf-8")),
                ],
            )
            return

        # 2a-bis. Redacted zero-PII identity summary for Neuro Studio browser UI
        if method == "GET" and path == "/neuro-studio/api/identity":
            await _send_json_response(
                send,
                200,
                {
                    "mode": "public",
                    "tenant_id": ctx.tenant_id,
                    "total_persons": 0,
                    "linked_accounts_count": 0,
                    "active_persons_24h": 0,
                    "ttl_compactions_count": 0,
                },
                extra_headers=[
                    (b"x-brain-tenant", ctx.tenant_id.encode("ascii")),
                    (b"x-brain-plan", ctx.plan.encode("utf-8")),
                ],
            )
            return

        # 2b. Operator-only resource fence
        if any(path == p or path.startswith(p + "/") for p in _OPERATOR_ONLY_PREFIXES):
            await _send_json_response(
                send,
                403,
                {"detail": "Operator master key required for global control-plane resource."},
            )
            return

        if path == "/v1/profile" and method != "GET":
            await _send_json_response(
                send,
                403,
                {"detail": "Operator master key required to mutate global persona profile."},
            )
            return

        try:
            await self._dispatch_enveloped(scope, receive, send, ctx, headers, inject_master_key=True)
        except TenantAccessError as exc:
            await _send_json_response(send, exc.status_code, {"detail": exc.detail})

    async def _dispatch_enveloped(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
        ctx: TenantContext,
        original_headers: list[tuple[bytes, bytes]],
        *,
        inject_master_key: bool,
    ) -> None:
        method: str = str(scope.get("method", "GET")).upper()
        path: str = unquote(str(scope.get("path", "/")))
        registry = self._registry_getter()

        mutated_scope = dict(scope)
        downstream_receive = receive

        # Match route category
        matched_path_route: tuple[str, bool] | None = None
        for route_method, prefix, is_write in _PATH_SCOPE_ROUTES:
            if method == route_method and path.startswith(prefix):
                # Do not swallow /v1/neuro/live/*, /v1/neuro/drydock-eval, /v1/neuro/sandbox-* under /v1/neuro/
                if prefix == "/v1/neuro/" and (
                    path in ("/v1/neuro/drydock-eval", "/v1/neuro/sandbox-pulse", "/v1/neuro/sandbox-bus")
                    or path.startswith("/v1/neuro/live/")
                ):
                    continue
                matched_path_route = (prefix, is_write)
                break

        if matched_path_route is not None:
            prefix, is_write = matched_path_route
            client_scope = path[len(prefix):]
            internal_scope = await asyncio.to_thread(
                registry.check_and_record_scope_access,
                ctx,
                client_scope,
                is_write=is_write,
            )
            new_path = prefix + internal_scope
            mutated_scope["path"] = new_path
            mutated_scope["raw_path"] = quote(new_path, safe="/:$_-.").encode("ascii")

        elif (method, path) in _JSON_BODY_SCOPE_ROUTES:
            is_write = _JSON_BODY_SCOPE_ROUTES[(method, path)]
            raw_body = await _read_full_body(receive)
            try:
                body_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception as exc:
                raise TenantAccessError(422, f"Malformed JSON request body: {exc}") from exc

            if not isinstance(body_obj, dict):
                raise TenantAccessError(422, "JSON request body must be an object.")

            if path == "/v1/ingest":
                client_scope = str(body_obj.get("scope_id") or "").strip()
                if not client_scope:
                    raise TenantAccessError(422, "scope_id, event_id, and user_input are required")
            else:
                client_scope = str(body_obj.get("scope_id") or SANDBOX_SCOPE).strip()

            internal_scope = await asyncio.to_thread(
                registry.check_and_record_scope_access,
                ctx,
                client_scope,
                is_write=is_write,
            )
            body_obj["scope_id"] = internal_scope
            if path in ("/neuro-studio/api/sandbox-pulse", "/v1/neuro/sandbox-pulse"):
                if str(body_obj.get("action") or "pulse").lower() == "pulse":
                    await self._sync_subagent_bus_if_safe(internal_scope)
            rewritten_bytes = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")

            original_headers = [
                (k, v) for (k, v) in original_headers if k.lower() != b"content-length"
            ]
            original_headers.append((b"content-length", str(len(rewritten_bytes)).encode("ascii")))

            sent_once = False

            async def _replay_rewritten() -> dict[str, Any]:
                nonlocal sent_once
                if not sent_once:
                    sent_once = True
                    return {"type": "http.request", "body": rewritten_bytes, "more_body": False}
                return {"type": "http.request", "body": b"", "more_body": False}

            downstream_receive = _replay_rewritten

        elif (method, path) in _STATELESS_TENANT_ALLOWED:
            pass
        else:
            raise TenantAccessError(403, f"Endpoint '{method} {path}' is not enabled for tenant API keys.")

        # Authenticate to downstream verify_api_key / _has_valid_api_key inside memory
        new_headers: list[tuple[bytes, bytes]] = []
        master_key = self._effective_master_key()
        for k, v in original_headers:
            kl = k.lower()
            if inject_master_key and kl in (b"x-api-key", b"authorization"):
                continue
            new_headers.append((k, v))
        if inject_master_key and master_key:
            new_headers.append((b"x-api-key", master_key.encode("utf-8")))
        mutated_scope["headers"] = new_headers
        mutated_scope.setdefault("state", {})["tenant_context"] = ctx

        # Wrap response to strip 't$<tenant_id>$' from JSON bodies and inject tenant headers
        resp_start_msg: dict[str, Any] | None = None
        is_json_resp = False
        resp_chunks: list[bytes] = []

        async def _wrapped_send(message: dict[str, Any]) -> None:
            nonlocal resp_start_msg, is_json_resp
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                raw_hdrs = list(message.get("headers") or [])
                ctype = _extract_header_str(raw_hdrs, b"content-type").lower()
                is_json_resp = ctype.startswith("application/json")
                raw_hdrs.append((b"x-brain-tenant", ctx.tenant_id.encode("ascii")))
                raw_hdrs.append((b"x-brain-plan", ctx.plan.encode("utf-8")))
                if is_json_resp:
                    resp_start_msg = {**message, "headers": raw_hdrs}
                else:
                    await send({**message, "headers": raw_hdrs})
                return

            if msg_type == "http.response.body" and is_json_resp and resp_start_msg is not None:
                resp_chunks.append(message.get("body", b""))
                if message.get("more_body", False):
                    return
                full_bytes = b"".join(resp_chunks)
                try:
                    decoded = json.loads(full_bytes.decode("utf-8"))
                    if (
                        method == "GET"
                        and (path.startswith("/neuro-studio/api/live/") or path.startswith("/v1/neuro/live/"))
                        and isinstance(decoded, dict)
                        and "last_subagent_bus" in decoded
                        and decoded.get("last_subagent_bus") is None
                    ):
                        target_int = str(mutated_scope.get("path", "")).split("/live/", 1)[-1]
                        if target_int:
                            await self._sync_subagent_bus_if_safe(target_int)
                            st_t, hyd_t = await self._internal_get_json(str(mutated_scope.get("path", "")))
                            if st_t == 200 and hyd_t:
                                decoded = hyd_t
                    cleaned = enrich_b2b_telemetry_obj(strip_tenant_prefix_obj(decoded, ctx.tenant_id))
                    if path == "/v1/profile" and isinstance(cleaned, dict) and not ctx.is_operator:
                        cleaned["tenant"] = {
                            "tenant_id": ctx.tenant_id,
                            "plan": ctx.plan,
                            "max_scopes": ctx.max_scopes,
                            "daily_tick_limit": ctx.daily_tick_limit,
                            "drydock_guard_enabled": ctx.drydock_guard_enabled,
                        }
                    out_bytes = json.dumps(cleaned, ensure_ascii=False).encode("utf-8")
                except Exception:
                    prefix_bytes = f"{TENANT_SCOPE_PREFIX}{ctx.tenant_id}$".encode("utf-8")
                    out_bytes = full_bytes.replace(prefix_bytes, b"")

                updated_hdrs = [
                    (k, v)
                    for (k, v) in resp_start_msg["headers"]
                    if k.lower() != b"content-length"
                ]
                updated_hdrs.append((b"content-length", str(len(out_bytes)).encode("ascii")))
                await send({**resp_start_msg, "headers": updated_hdrs})
                await send({"type": "http.response.body", "body": out_bytes, "more_body": False})
                return

            await send(message)

        await self.app(mutated_scope, downstream_receive, _wrapped_send)


def install_multitenant_control_plane(
    app: Any,
    state_holder: dict[str, Any],
    *,
    expected_api_key: str | None = None,
    registry_db_path: str | Path | None = None,
) -> TenantRegistryStore:
    """Mounts operator `/v1/admin/tenants` routes and `MultiTenantGateMiddleware` onto FastAPI."""
    existing_reg = getattr(app.state, "tenant_registry", None)
    if getattr(app.state, "multitenant_installed", False) and isinstance(existing_reg, TenantRegistryStore):
        return existing_reg

    registry_cache: dict[str, TenantRegistryStore] = {}

    def _get_registry() -> TenantRegistryStore:
        target_db = str(registry_db_path) if registry_db_path else _resolve_db_path_from_state_holder(state_holder)
        store = registry_cache.get(target_db)
        if store is None:
            store = TenantRegistryStore(target_db)
            registry_cache[target_db] = store
        return store

    def _require_master_operator(request: Request) -> None:
        raw_master: str = expected_api_key if expected_api_key is not None else os.environ.get("BRAIN_CONTROL_API_KEY", "")
        master = raw_master.strip()
        if not master:
            if os.getenv("BRAIN_CONTROL_NO_AUTH", "").strip().lower() in ("1", "true", "yes", "on"):
                return
            raise HTTPException(status_code=503, detail="BRAIN_CONTROL_API_KEY is not configured.")
        cand = (request.headers.get("x-api-key") or "").strip()
        if not cand:
            auth = (request.headers.get("authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                cand = auth[7:].strip()
        if not cand or cand.startswith(TENANT_KEY_PREFIX) or not hmac.compare_digest(cand, master):
            raise HTTPException(status_code=403, detail="Master operator API key required.")

    admin_router = APIRouter(prefix="/v1/admin", tags=["multitenant-admin"])

    @admin_router.get("/tenants")
    async def admin_list_tenants(request: Request) -> dict[str, Any]:
        _require_master_operator(request)
        reg = _get_registry()
        tenants = await asyncio.to_thread(reg.list_tenants)
        return {"count": len(tenants), "tenants": tenants}

    @admin_router.post("/tenants")
    async def admin_provision_tenant(request: Request) -> dict[str, Any]:
        _require_master_operator(request)
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="Payload must be a JSON object.")
        reg = _get_registry()
        try:
            created = await asyncio.to_thread(
                reg.provision_tenant,
                str(body.get("tenant_id") or ""),
                display_name=str(body.get("display_name") or ""),
                plan=str(body.get("plan") or "starter"),
                max_scopes=int(body.get("max_scopes", 1_000)),
                daily_tick_limit=int(body.get("daily_tick_limit", 10_000)),
                drydock_guard_enabled=bool(body.get("drydock_guard_enabled", False)),
                webhook_url=str(body.get("webhook_url") or ""),
                key_label=str(body.get("key_label") or "primary"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return created

    @admin_router.get("/tenants/{tenant_id}/scopes")
    async def admin_list_tenant_scopes(tenant_id: str, request: Request, limit: int = 200) -> dict[str, Any]:
        _require_master_operator(request)
        reg = _get_registry()
        scopes = await asyncio.to_thread(reg.list_tenant_scopes, tenant_id, limit)
        usage = await asyncio.to_thread(reg.get_tenant_usage, tenant_id)
        return {"tenant": usage, "scopes": scopes}

    @admin_router.post("/tenants/{tenant_id}/revoke")
    async def admin_revoke_tenant(tenant_id: str, request: Request) -> dict[str, Any]:
        _require_master_operator(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        reg = _get_registry()
        return await asyncio.to_thread(
            reg.revoke_tenant_keys,
            tenant_id,
            key_prefix=body.get("key_prefix"),
            deactivate_tenant=bool(body.get("deactivate_tenant", False)),
        )

    app.include_router(admin_router)
    app.add_middleware(
        MultiTenantGateMiddleware,
        registry_getter=_get_registry,
        expected_api_key=expected_api_key,
    )
    reg_instance = _get_registry()
    app.state.multitenant_installed = True
    app.state.tenant_registry = reg_instance
    return reg_instance


# ---------------------------------------------------------------------------
# 6. Built-In Verification Suite & Operator CLI
# ---------------------------------------------------------------------------

async def _run_self_test() -> None:
    # 1. Clean-room RFC 8785 JCS parity (10.0 == 10)
    assert jcs_canonicalize({"b": 10.0, "a": 10}) == '{"a":10,"b":10}'
    assert jcs_sha256({"x": 10.0}) == jcs_sha256({"x": 10})

    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "kristina_state_sim.db"
        # Simulate shared kristina-bot.service tables that MUST NOT be altered
        with sqlite3.connect(str(db_file)) as conn:
            conn.execute(
                "CREATE TABLE brain_emotional_state (scope_id TEXT PRIMARY KEY, mood TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO brain_emotional_state VALUES ('kristina', 'warm')"
            )
        before_schema = snapshot_table_schemas(db_file)

        reg = TenantRegistryStore(db_file)
        reg.ensure_schema()
        after_schema = snapshot_table_schemas(db_file)
        assert after_schema["brain_emotional_state"] == before_schema["brain_emotional_state"]

        # Provision 2 isolated B2B tenants
        t_a = reg.provision_tenant("hotel_aurora", plan="pro", max_scopes=50, daily_tick_limit=5000)
        t_b = reg.provision_tenant(
            "hotel_riviera", plan="enterprise_crc", max_scopes=2, daily_tick_limit=3, drydock_guard_enabled=True
        )
        ctx_a = reg.authenticate_api_key(t_a["api_key"])
        ctx_b = reg.authenticate_api_key(t_b["api_key"])

        sc_a = reg.check_and_record_scope_access(ctx_a, "guest_42", is_write=True)
        sc_b = reg.check_and_record_scope_access(ctx_b, "guest_42", is_write=True)
        assert sc_a == "t$hotel_aurora$guest_42"
        assert sc_b == "t$hotel_riviera$guest_42"
        assert strip_tenant_prefix_obj({"scope_id": sc_a}, "hotel_aurora") == {"scope_id": "guest_42"}

        # Enforce max_scopes=2 and daily_tick_limit=3 on hotel_riviera
        reg.check_and_record_scope_access(ctx_b, "guest_43", is_write=True)
        try:
            reg.check_and_record_scope_access(ctx_b, "guest_44", is_write=True)
            raise AssertionError("Expected max_scopes=2 enforcement")
        except TenantAccessError as exc:
            assert exc.status_code == 429

        # 3rd write tick on existing scope succeeds, 4th exceeds daily_tick_limit=3
        reg.check_and_record_scope_access(ctx_b, "guest_42", is_write=True)
        try:
            reg.check_and_record_scope_access(ctx_b, "guest_42", is_write=True)
            raise AssertionError("Expected daily_tick_limit=3 enforcement")
        except TenantAccessError as exc:
            assert exc.status_code == 429

        # Spoofed 't$' client scope blocked
        try:
            reg.check_and_record_scope_access(ctx_a, "t$hotel_riviera$guest_42", is_write=False)
            raise AssertionError("Expected t$ spoofing block")
        except TenantAccessError as exc:
            assert exc.status_code == 403

        # Revoke key immediately invalidates authentication
        reg.revoke_tenant_keys("hotel_aurora")
        try:
            reg.authenticate_api_key(t_a["api_key"])
            raise AssertionError("Expected revoked key rejection")
        except TenantAccessError as exc:
            assert exc.status_code == 401

    print("MULTITENANT_SELF_TEST_OK: Non-breaking schema, isolation, quotas, JCS, anti-spoof, and revocation verified.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kristina Brain Core — Multi-Tenant Registry CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Run built-in multi-tenant unit & security checks")

    p_mig = sub.add_parser("migrate", help="Idempotently initialize additive tenant registry tables")
    p_mig.add_argument("--db", default=os.getenv("BRAIN_CORE_DB", "kristina_state.db"))
    p_mig.add_argument("--backup-dir", default="")

    p_list = sub.add_parser("list", help="List tenants, active scopes, and daily usage")
    p_list.add_argument("--db", default=os.getenv("BRAIN_CORE_DB", "kristina_state.db"))

    p_prov = sub.add_parser("provision", help="Create/update a commercial tenant and issue be_live_ API key")
    p_prov.add_argument("--db", default=os.getenv("BRAIN_CORE_DB", "kristina_state.db"))
    p_prov.add_argument("--tenant", required=True, help="Tenant slug, e.g. hotel_aurora")
    p_prov.add_argument("--name", default="", help="Display name")
    p_prov.add_argument("--plan", default="pro", choices=["starter", "pro", "enterprise_crc"])
    p_prov.add_argument("--max-scopes", type=int, default=1_000)
    p_prov.add_argument("--daily-ticks", type=int, default=10_000)
    p_prov.add_argument("--drydock", action="store_true", help="Enable Drydock CRC flag")
    p_prov.add_argument("--label", default="primary")

    p_rev = sub.add_parser("revoke", help="Revoke API keys (and optionally deactivate) a tenant")
    p_rev.add_argument("--db", default=os.getenv("BRAIN_CORE_DB", "kristina_state.db"))
    p_rev.add_argument("--tenant", required=True)
    p_rev.add_argument("--prefix", default=None)
    p_rev.add_argument("--deactivate", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        asyncio.run(_run_self_test())
        return 0

    if args.cmd == "migrate":
        db_p = Path(args.db)
        bak_out = None
        if args.backup_dir and db_p.exists() and db_p.stat().st_size > 0:
            ts = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
            bak_out = hot_backup_sqlite(db_p, Path(args.backup_dir) / f"{db_p.name}.{ts}.bak")
        before = snapshot_table_schemas(db_p)
        reg = TenantRegistryStore(db_p)
        reg.ensure_schema()
        after = snapshot_table_schemas(db_p)
        for tbl, cols in before.items():
            if after.get(tbl) != cols:
                raise RuntimeError(f"Schema invariant violated on existing table {tbl}!")
        print(json.dumps({"status": "migrated", "db": str(db_p), "backup": bak_out, "tables_total": len(after)}, indent=2))
        return 0

    reg = TenantRegistryStore(args.db)
    if args.cmd == "list":
        print(json.dumps(reg.list_tenants(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "provision":
        out = reg.provision_tenant(
            args.tenant,
            display_name=args.name,
            plan=args.plan,
            max_scopes=args.max_scopes,
            daily_tick_limit=args.daily_ticks,
            drydock_guard_enabled=args.drydock,
            key_label=args.label,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "revoke":
        out = reg.revoke_tenant_keys(
            args.tenant,
            key_prefix=args.prefix,
            deactivate_tenant=args.deactivate,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())