# Changelog

## [1.6.1] — 2026-12-08 (Hotfix: restore production features + sleep plasticity)
- Восстанавливает на проде мультитенантный шлюз (`MultiTenantGateMiddleware`, `/v1/admin/tenants`, `/v1/tenant/usage`, изоляция `t$<tenant>$<scope>`), 3-уровневый LLM-каскад (`KRISTINA_LLM_CASCADE=1`), ребрендинг Neuro Studio и B2B-песочницу: деплой v1.5.5 переустановил пакет с тега без этих модулей, которые до того были накатаны на прод вручную (см. v1.6.0).
- **Исправлено: ночное обучение Хебба учило по устаревшему следу** (backport из `main`): след `eligibility_trace` угасает до момента сна (полураспад 18 ч) перед обновлением весов.
- Не входит: квитанции RFC 8785 и безопасная ротация ключей — они выйдут в 1.7.0.

## [1.5.2] — 2026-11-30 (Resilience, pool and hygiene)
- `SubAgentBus`: сетевой вызов PFC-LLM вынесен из-под `_lock_for(scope)` — трёхфазный диспатч с чекпоинтом состояния; `LLMProviderError` не роняет диспатч, действует детерминированный запасной план (`PFC_LLM_FALLBACK`).
- `FailoverLLMProvider`: `ValueError`/`JSONDecodeError` от `resp.json()` заворачиваются в `LLMProviderError` (каскад срабатывает); Ollama `404` — cooldown 300s вместо перманентного tripping.
- `PostgresIdentityGraphReader`: переиспользуемый `psycopg_pool.ConnectionPool` (`max_size=4`, `connect_timeout=3`, read-only) вместо `psycopg.connect()` на каждый запрос; чтения из async-маршрутов через `asyncio.to_thread`; ошибки — `logger.warning`.
- `StateStore.release_event()` (SQLite + PostgreSQL): откат брони события при сбое после резерва — легитимный ретрай больше не получает `duplicate=True` и не теряет сообщение.
- MCP stdio: `-32700 Parse error` без завершения процесса, ошибки тулов возвращаются в `result` с `isError: True`, протокол `2025-06-18`.
- Единая версия пакета `1.5.2`: `pyproject.toml` + `importlib.metadata` (pip list, `/healthz`, FastAPI и MCP отдают одну версию).
- `POST /v1/sleep` — типизированное тело `SleepRequest` (422 вместо 500 на битых типах).

## [1.5.1] — 2026-11-30
- `PostgresIdentityGraphReader` + `build_identity_reader()` (Этап B): ленивый импорт psycopg, read-only на уровне движка (`default_transaction_read_only=on`, `statement_timeout=3000`), фолбэк `BRAIN_IDENTITY_DATABASE_URL` → `DATABASE_URL` → SQLite.

## [1.5.0] — 2026-11-29 (Stage A)
- Двухуровневый скоупинг `kristina:core` / `person:{id}`, Leaky Bucket энергии персоны (red-team изоляция), панель Identity Graph (zero-PII, трёхсостоятельная авторизация).

## [1.0.0] — 2026-11-22 (General Availability)
- Promoted public SDK, 10-tool MCP server (`brain-core-mcp`), and Cloud Control Plane (`brain-core-cloud`) to **1.0.0 Production/Stable** API contract.
- Full end-to-end verification across Python SDK, stdio MCP, FastAPI Control Plane, SQLite WAL, and PostgreSQL (`asyncpg`) contracts.

## [0.9.0] — 2026-11-22
- Added 3 commercial vertical packs (`b2b_csm`, `ai_companion`, `game_npc`) via `load_vertical_pack()`.
- Added `CreativeArtifact` slot (`brain_save_artifact` / `brain_list_artifacts`) for multi-week draft and project continuity.

## [0.8.0] — 2026-11-22
- Added Commercial Cloud Control Plane (`brain-core-cloud`): FastAPI REST Gateway, constant-time API-key auth, live HTML console (`/dashboard`), zero-deploy `PersonaProfile` tuning, PII-free Shadow A/B ROI (`/v1/shadow/roi`), and HMAC-SHA256 webhooks.

## [0.7.0] — 2026-11-22
- Added `AsyncPostgresStateStore` (`asyncpg` JSONB + `FOR UPDATE SKIP LOCKED`), `create_state_store()` router, PEP 561 `py.typed`, and 500-tenant concurrency stress suite.

## [0.6.0] — 2026-11-22
- Added `EpisodicDialogueGate` (`is_repeated_question`, `awaiting_answer`, `awaiting_user_turn`) and multi-tenant `DurableIntentionEngine`.

## [0.5.0] — 2026-11-22
- Added `WorldStateAnchor`, `DualClockGate` (`counterparty_quiet_hours`), and `ResponsePacingEngine`.

## [0.4.0] — 2026-11-22
- Initial public Open-Core release: calibrated 7 fast emotions + 12 slow modes (`conflict_brake` + `rapport_gate`), `OllamaChatProvider` + `FailoverLLMProvider` circuit breaker, and PII-free `AsyncShadowTelemetryStore`.
