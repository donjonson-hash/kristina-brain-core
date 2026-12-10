"""Cloud side of the player forecast (ADR-0007): storage and the combined call.

The forecast state lives in the cloud database (``brain_cloud.db``, ADR-0004) in its own
tables, accessed with ``sqlite3`` like the tenant registry. The HTTP layer
(:mod:`kristina_brain.control_plane`) only maps requests onto :class:`ForecastService`.

A *schema id* is the scope the tenant gateway already rewrote into the tenant namespace
(``t$<tenant>$<name>``; the operator works without a prefix). The schema's own name is the
part after the last ``$``.

The combined call (:meth:`ForecastService.step`) applies the player decisions observed
since the last call, then answers forecast requests:

1. observations in order: score the forecast that preceded each decision, learn from it,
   and, if the bot asked about that player before, feed the outcome to the counter
   policy (adaptive thresholds);
2. predictions: the forecast plus the zone (counter / mixed / default); the decision is
   remembered per player until that player's next observed decision.

Players are stored under ``HMAC-SHA256(salt, schema_id || player_id)``; the salt is
generated once and kept in the same database. The studio's own player ids never reach
the database. A player who has not been seen for ``player_ttl_days`` is dropped.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .forecast import CounterPolicy, Decision, PlayerForecaster
from .forecast_schema import ContextSchema, migrate_player_state, migrate_population_state, plan_migration

MAX_OBSERVATIONS = 500
MAX_PREDICTIONS = 100
MAX_PLAYER_ID = 128
PLAYER_TTL_DAYS = 90
_PRUNE_EVERY_SECONDS = 86400


class ForecastError(Exception):
    """A request the API answers with ``status`` (422 invalid, 404 unknown, 409 conflict)."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def local_name(schema_id: str) -> str:
    return schema_id.rsplit("$", 1)[-1]


def _player_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip() or len(raw) > MAX_PLAYER_ID or not raw.isprintable():
        raise ForecastError(422, f"player_id must be 1-{MAX_PLAYER_ID} printable characters")
    return raw


def _list(body: Mapping[str, Any], key: str, limit: int) -> list[Mapping[str, Any]]:
    items = body.get(key) or []
    if not isinstance(items, list) or not all(isinstance(i, Mapping) for i in items):
        raise ForecastError(422, f"{key} must be a list of objects")
    if len(items) > limit:
        raise ForecastError(422, f"at most {limit} {key} per call")
    return items


class ForecastStore:
    """Thread-safe SQLite tables for schemas, per-schema state and players."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._ready = False
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _close(self, conn: sqlite3.Connection) -> None:
        if conn is not self._memory_conn:
            conn.close()

    def _run(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        with self._lock:
            conn = self._connect()
            try:
                if not self._ready:
                    conn.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS brain_forecast_meta (
                            meta_key TEXT PRIMARY KEY, value TEXT NOT NULL);
                        CREATE TABLE IF NOT EXISTS brain_forecast_schemas (
                            schema_id TEXT NOT NULL, version INTEGER NOT NULL,
                            body_json TEXT NOT NULL, content_hash TEXT NOT NULL,
                            migration_json TEXT NOT NULL, created_ts INTEGER NOT NULL,
                            PRIMARY KEY (schema_id, version));
                        CREATE TABLE IF NOT EXISTS brain_forecast_state (
                            schema_id TEXT PRIMARY KEY, version INTEGER NOT NULL,
                            population_json TEXT NOT NULL, policy_json TEXT NOT NULL,
                            metrics_json TEXT NOT NULL, pruned_ts INTEGER NOT NULL);
                        CREATE TABLE IF NOT EXISTS brain_forecast_players (
                            schema_id TEXT NOT NULL, player_key TEXT NOT NULL,
                            version INTEGER NOT NULL, state_json TEXT NOT NULL,
                            pending_json TEXT, updated_ts INTEGER NOT NULL,
                            PRIMARY KEY (schema_id, player_key));
                        CREATE INDEX IF NOT EXISTS idx_brain_forecast_players_updated
                            ON brain_forecast_players (schema_id, updated_ts);
                        """
                    )
                    self._ready = True
                result = fn(conn)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                self._close(conn)

    def salt(self) -> bytes:
        def _get(conn: sqlite3.Connection) -> bytes:
            row = conn.execute("SELECT value FROM brain_forecast_meta WHERE meta_key = 'player_salt'").fetchone()
            if row is None:
                value = secrets.token_hex(32)
                conn.execute("INSERT INTO brain_forecast_meta (meta_key, value) VALUES ('player_salt', ?)", (value,))
                return bytes.fromhex(value)
            return bytes.fromhex(str(row[0]))

        result: bytes = self._run(_get)
        return result

    def schema_versions(self, schema_id: str) -> list[tuple[int, dict[str, Any], str, dict[str, Any]]]:
        def _get(conn: sqlite3.Connection) -> list[tuple[int, dict[str, Any], str, dict[str, Any]]]:
            rows = conn.execute(
                "SELECT version, body_json, content_hash, migration_json FROM brain_forecast_schemas "
                "WHERE schema_id = ? ORDER BY version",
                (schema_id,),
            ).fetchall()
            return [(int(r[0]), json.loads(r[1]), str(r[2]), json.loads(r[3])) for r in rows]

        result: list[tuple[int, dict[str, Any], str, dict[str, Any]]] = self._run(_get)
        return result

    def state(self, schema_id: str) -> dict[str, Any] | None:
        def _get(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT version, population_json, policy_json, metrics_json, pruned_ts "
                "FROM brain_forecast_state WHERE schema_id = ?",
                (schema_id,),
            ).fetchone()
            if row is None:
                return None
            return {"version": int(row[0]), "population": json.loads(row[1]), "policy": json.loads(row[2]),
                    "metrics": json.loads(row[3]), "pruned_ts": int(row[4])}

        result: dict[str, Any] | None = self._run(_get)
        return result

    def save_schema_version(
        self, schema_id: str, schema: ContextSchema, migration: Mapping[str, Any], state: Mapping[str, Any]
    ) -> None:
        def _put(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO brain_forecast_schemas (schema_id, version, body_json, content_hash, migration_json, created_ts) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (schema_id, schema.version, json.dumps(schema.to_dict()), schema.content_hash(),
                 json.dumps(dict(migration)), int(time.time())),
            )
            self._write_state(conn, schema_id, state)

        self._run(_put)

    @staticmethod
    def _write_state(conn: sqlite3.Connection, schema_id: str, state: Mapping[str, Any]) -> None:
        conn.execute(
            """
            INSERT INTO brain_forecast_state (schema_id, version, population_json, policy_json, metrics_json, pruned_ts)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(schema_id) DO UPDATE SET version = excluded.version,
                population_json = excluded.population_json, policy_json = excluded.policy_json,
                metrics_json = excluded.metrics_json, pruned_ts = excluded.pruned_ts
            """,
            (schema_id, int(state["version"]), json.dumps(state["population"]), json.dumps(state["policy"]),
             json.dumps(state["metrics"]), int(state["pruned_ts"])),
        )

    def players(self, schema_id: str, keys: Sequence[str]) -> dict[str, tuple[int, dict[str, Any], dict[str, Any] | None]]:
        def _get(conn: sqlite3.Connection) -> dict[str, tuple[int, dict[str, Any], dict[str, Any] | None]]:
            out: dict[str, tuple[int, dict[str, Any], dict[str, Any] | None]] = {}
            for key in keys:
                row = conn.execute(
                    "SELECT version, state_json, pending_json FROM brain_forecast_players "
                    "WHERE schema_id = ? AND player_key = ?",
                    (schema_id, key),
                ).fetchone()
                if row is not None:
                    out[key] = (int(row[0]), json.loads(row[1]), json.loads(row[2]) if row[2] else None)
            return out

        result: dict[str, tuple[int, dict[str, Any], dict[str, Any] | None]] = self._run(_get)
        return result

    def save_step(
        self,
        schema_id: str,
        state: Mapping[str, Any],
        players: Mapping[str, tuple[int, dict[str, Any], dict[str, Any] | None]],
        prune_before: int | None,
    ) -> int:
        """Persist one combined call atomically; returns how many stale players were pruned."""

        def _put(conn: sqlite3.Connection) -> int:
            now = int(time.time())
            for key, (version, pstate, pending) in players.items():
                conn.execute(
                    """
                    INSERT INTO brain_forecast_players (schema_id, player_key, version, state_json, pending_json, updated_ts)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(schema_id, player_key) DO UPDATE SET version = excluded.version,
                        state_json = excluded.state_json, pending_json = excluded.pending_json,
                        updated_ts = excluded.updated_ts
                    """,
                    (schema_id, key, version, json.dumps(pstate, separators=(",", ":")),
                     json.dumps(pending) if pending else None, now),
                )
            pruned = 0
            if prune_before is not None:
                cur = conn.execute(
                    "DELETE FROM brain_forecast_players WHERE schema_id = ? AND updated_ts < ?",
                    (schema_id, prune_before),
                )
                pruned = cur.rowcount
            self._write_state(conn, schema_id, state)
            return pruned

        result: int = self._run(_put)
        return result

    def delete_players(self, schema_id: str, keys: Sequence[str]) -> int:
        def _del(conn: sqlite3.Connection) -> int:
            total = 0
            for key in keys:
                cur = conn.execute(
                    "DELETE FROM brain_forecast_players WHERE schema_id = ? AND player_key = ?", (schema_id, key)
                )
                total += cur.rowcount
            return total

        result: int = self._run(_del)
        return result

    def player_count(self, schema_id: str) -> int:
        def _count(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT COUNT(*) FROM brain_forecast_players WHERE schema_id = ?", (schema_id,)).fetchone()
            return int(row[0])

        result: int = self._run(_count)
        return result


def _new_model(schema: ContextSchema) -> PlayerForecaster:
    return PlayerForecaster(schema.actions)


def _empty_metrics() -> dict[str, float]:
    return {"decisions": 0, "log_loss_sum": 0.0, "hits": 0, "top_probability_sum": 0.0}


class ForecastService:
    """Schema registry, combined forecast call, deletion and metrics for the cloud API."""

    def __init__(self, store: ForecastStore, *, player_ttl_days: int = PLAYER_TTL_DAYS,
                 clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.player_ttl_days = player_ttl_days
        self.clock = clock
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._salt: bytes | None = None

    def _lock(self, schema_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(schema_id, threading.Lock())

    def _player_key(self, schema_id: str, player_id: str) -> str:
        if self._salt is None:
            self._salt = self.store.salt()
        msg = schema_id.encode("utf-8") + b"\x00" + player_id.encode("utf-8")
        return hmac.new(self._salt, msg, hashlib.sha256).hexdigest()[:40]

    def _versions(self, schema_id: str) -> list[tuple[ContextSchema, str, dict[str, Any]]]:
        return [(ContextSchema.from_dict(body), h, mig) for _, body, h, mig in self.store.schema_versions(schema_id)]

    # -- schemas --------------------------------------------------------------------------

    def register_schema(self, schema_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """Create version 1 (or any first version) or publish the next version.

        The same version with the same content is a no-op; with different content it is a
        409: published versions never change. The next version must be current + 1 and
        may carry ``migration: {action_renames, value_renames}``.
        """
        try:
            schema = ContextSchema.from_dict({**dict(body), "name": local_name(schema_id)})
        except (TypeError, ValueError) as exc:
            raise ForecastError(422, str(exc)) from exc
        migration = body.get("migration") or {}
        if not isinstance(migration, Mapping):
            raise ForecastError(422, "migration must be an object")
        with self._lock(schema_id):
            versions = self._versions(schema_id)
            if not versions:
                model = _new_model(schema)
                state = {"version": schema.version, "population": model.export_population(),
                         "policy": CounterPolicy().to_dict(), "metrics": {}, "pruned_ts": int(self.clock())}
                self.store.save_schema_version(schema_id, schema, {}, state)
                return self._schema_response(schema, "created")
            current, current_hash, _ = versions[-1]
            if schema.version == current.version:
                if schema.content_hash() == current_hash:
                    return self._schema_response(schema, "unchanged")
                raise ForecastError(409, f"version {schema.version} is already published with different content; publish version {current.version + 1}")
            if schema.version < current.version:
                raise ForecastError(409, f"version {schema.version} is older than the current version {current.version}")
            if schema.version != current.version + 1:
                raise ForecastError(422, f"the next version must be {current.version + 1}")
            renames = migration.get("action_renames") or {}
            vrenames = migration.get("value_renames") or {}
            if not isinstance(renames, Mapping) or not isinstance(vrenames, Mapping):
                raise ForecastError(422, "action_renames and value_renames must be objects")
            try:
                plan_migration(current, schema, action_renames=renames, value_renames=vrenames)
                prev = self.store.state(schema_id)
                if prev is None:
                    raise ForecastError(409, "schema state is missing; re-register version 1")
                population, report = migrate_population_state(
                    prev["population"], current, schema, action_renames=renames, value_renames=vrenames)
            except ValueError as exc:
                raise ForecastError(422, str(exc)) from exc
            state = {**prev, "version": schema.version, "population": population}
            self.store.save_schema_version(
                schema_id, schema, {"action_renames": dict(renames), "value_renames": {k: dict(v) for k, v in vrenames.items()}},
                state)
            out = self._schema_response(schema, "migrated")
            out["migration"] = report.to_dict()
            out["players"] = "migrated lazily on their next call"
            return out

    @staticmethod
    def _schema_response(schema: ContextSchema, status: str) -> dict[str, Any]:
        return {"status": status, **schema.to_dict(), "content_hash": schema.content_hash()}

    def get_schema(self, schema_id: str) -> dict[str, Any]:
        versions = self._versions(schema_id)
        if not versions:
            raise ForecastError(404, "unknown forecast schema")
        current, digest, _ = versions[-1]
        return {**current.to_dict(), "content_hash": digest, "versions": [s.version for s, _, _ in versions]}

    # -- the combined call -------------------------------------------------------------------

    def _migrate_player(
        self, versions: list[tuple[ContextSchema, str, dict[str, Any]]], from_version: int, state: dict[str, Any]
    ) -> dict[str, Any]:
        by_version = {s.version: (s, m) for s, _, m in versions}
        for v in range(from_version + 1, versions[-1][0].version + 1):
            old, new = by_version[v - 1][0], by_version[v][0]
            mig = by_version[v][1]
            state, _ = migrate_player_state(state, old, new, action_renames=mig.get("action_renames"),
                                            value_renames=mig.get("value_renames"))
        return state

    def step(self, schema_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        observations = _list(body, "observations", MAX_OBSERVATIONS)
        requests = _list(body, "predict", MAX_PREDICTIONS)
        with self._lock(schema_id):
            versions = self._versions(schema_id)
            state = self.store.state(schema_id)
            if not versions or state is None:
                raise ForecastError(404, "unknown forecast schema; register it with PUT /v1/forecast/schemas/{name}")
            schema = versions[-1][0]
            try:
                parsed_obs = [(_player_id(o.get("player_id")), str(o.get("action")),
                               schema.validate_observation(str(o.get("action")), o.get("features")))
                              for o in observations]
                parsed_req = [(_player_id(r.get("player_id")), schema.validate_features(r.get("features")))
                              for r in requests]
            except ValueError as exc:
                raise ForecastError(422, str(exc)) from exc

            ids = list(dict.fromkeys([p for p, _, _ in parsed_obs] + [p for p, _ in parsed_req]))
            keys = {pid: self._player_key(schema_id, pid) for pid in ids}
            stored = self.store.players(schema_id, list(keys.values()))
            model = _new_model(schema)
            model.import_population(state["population"])
            pending: dict[str, dict[str, Any] | None] = {}
            migrated = 0
            for pid, key in keys.items():
                row = stored.get(key)
                if row is None:
                    pending[pid] = None
                    continue
                version, pstate, pend = row
                if version < schema.version:
                    pstate = self._migrate_player(versions, version, pstate)
                    pend = None  # a decision made under the old schema is not comparable
                    migrated += 1
                model.import_player(pid, pstate)
                pending[pid] = pend

            policy = CounterPolicy.from_dict(state["policy"])
            metrics = dict(state["metrics"].get(str(schema.version)) or _empty_metrics())
            for pid, action, feats in parsed_obs:
                obs = model.observe(pid, action, feats)
                metrics["decisions"] += 1
                metrics["log_loss_sum"] += obs.log_loss
                metrics["hits"] += int(obs.hit)
                metrics["top_probability_sum"] += obs.forecast.top_probability
                pend = pending.get(pid)
                if pend is not None:
                    policy.feedback(Decision(**pend), action)
                    pending[pid] = None

            predictions = []
            for pid, feats in parsed_req:
                forecast = model.predict(pid, feats)
                decision = policy.decide(forecast)
                pending[pid] = {"zone": decision.zone, "predicted_action": decision.predicted_action,
                                "top_probability": decision.top_probability, "capped": decision.capped}
                predictions.append({
                    "player_id": pid,
                    "probabilities": {a: round(p, 6) for a, p in forecast.probabilities.items()},
                    "top_action": forecast.top_action,
                    "top_probability": round(forecast.top_probability, 6),
                    "zone": decision.zone,
                    "capped": decision.capped,
                })

            rows: dict[str, tuple[int, dict[str, Any], dict[str, Any] | None]] = {}
            for pid, key in keys.items():
                exported = model.export_player(pid)
                if exported is not None:
                    rows[key] = (schema.version, exported, pending.get(pid))
            now = int(self.clock())
            prune_before = None
            if now - int(state.get("pruned_ts", 0)) >= _PRUNE_EVERY_SECONDS:
                prune_before = now - self.player_ttl_days * 86400
                state = {**state, "pruned_ts": now}
            all_metrics = dict(state["metrics"])
            all_metrics[str(schema.version)] = metrics
            new_state = {**state, "population": model.export_population(), "policy": policy.to_dict(),
                         "metrics": all_metrics}
            pruned = self.store.save_step(schema_id, new_state, rows, prune_before)
            return {
                "schema": schema.name,
                "version": schema.version,
                "observed": len(parsed_obs),
                "predictions": predictions,
                "migrated_players": migrated,
                "pruned_players": pruned,
            }

    # -- deletion and metrics -------------------------------------------------------------------

    def forget(self, schema_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        ids = body.get("player_ids") or []
        if not isinstance(ids, list) or not ids or len(ids) > MAX_PREDICTIONS:
            raise ForecastError(422, f"player_ids must be a list of 1-{MAX_PREDICTIONS} ids")
        if not self.store.schema_versions(schema_id):
            raise ForecastError(404, "unknown forecast schema")
        keys = [self._player_key(schema_id, _player_id(p)) for p in ids]
        with self._lock(schema_id):
            return {"deleted": self.store.delete_players(schema_id, keys)}

    def metrics(self, schema_id: str) -> dict[str, Any]:
        state = self.store.state(schema_id)
        if state is None:
            raise ForecastError(404, "unknown forecast schema")
        policy = CounterPolicy.from_dict(state["policy"])
        per_version = {}
        for version, m in sorted(state["metrics"].items(), key=lambda kv: int(kv[0])):
            n = int(m["decisions"])
            per_version[version] = {
                "decisions": n,
                "log_loss": round(m["log_loss_sum"] / n, 4) if n else None,
                "accuracy": round(m["hits"] / n, 4) if n else None,
                "mean_top_probability": round(m["top_probability_sum"] / n, 4) if n else None,
            }
        return {
            "version": state["version"],
            "players": self.store.player_count(schema_id),
            "by_version": per_version,
            "counter_policy": {
                "decisions": policy.decisions,
                "wrong_counter_rate": round(policy.wrong_counters / policy.decisions, 4) if policy.decisions else None,
                "wrong_counter_bound": round(policy.wrong_counter_bound(), 4),
                "alpha_counter": policy.alpha_counter,
                "tau_counter": round(policy.tau_counter, 4),
            },
        }
