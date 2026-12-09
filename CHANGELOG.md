# Changelog

## [1.11.2] — 2026-12-10
- Автосон самообучения (`learning.auto_sleep` в ответе `heartbeat`) несёт полный отчёт консолидации в поле `report`: `dream_seed`, дрейф базовых уровней, гомеостаз. Клиент, который рассказывает сон ночи (дневник снов companion-бота), берёт его отсюда и не запускает второй сон. Остальные поля прежние.

## [1.11.1] — 2026-12-10
- **`heartbeat` отдаёт `silence_reason`:** почему сейчас нельзя беспокоить непрошеным сообщением (`user_requested_space`, `quiet_hours`, `counterparty_quiet_hours`, `wants_space`) или `""`. Кулдаун и суточный лимит тишиной не считаются; дистанция пересчитывается без них, чтобы они её не скрывали. Раньше диалоговый клиент считал это сам внутренностями движка.
- **`POST /v1/proactive/claim/{scope}`** (`BrainEngine.claim_proactive_slot`): слот для сообщения, которое клиент решил отправить сам (например, напоминание о событии собеседника). Импульс не проверяется; ожидание ответа, просьба о паузе, суточный лимит и кулдаун — как у обычных первых сообщений. Ответ: `claimed` и `reason` (`claimed`, `cooldown`, `daily_limit`, `awaiting_user_turn`, `user_requested_space`).

## [1.11.0] — 2026-12-10 (API облака для диалоговых клиентов, ADR-0005)
- **`POST /v1/ingest` принимает полную оценку** от клиента со своей LLM: `topic`, `reflection`, `interest_action` (`keep` | `open` | `resolve` | `ignore`), `source_quote`. Только вместе с `reaction`, иначе 422. `interest_action="open"` с `intensity` ≥ 0.6 планирует намерение по `topic`, как во встроенном движке.
- **`POST /v1/reply/{scope}`** — ход агента (ответ или проактивное сообщение): `reply_id`, `reply_text`, `is_proactive`, `pause_hours`. Повтор уже заданного вопроса не принимается: `accepted: false, reason: repeated_question`.
- **`POST /v1/experience/{scope}`** — событие собственной жизни персонажа: `reaction`, `intensity`, `reflection`, `mode_deltas` (до 12 мод, сдвиг амплитуды в [-1, 1]). Меняет эмоции и моды, диалог и расписание не трогает. Неизвестная реакция или мода — 422.
- **Намерения:** `GET /v1/intentions/{scope}`, `POST /v1/intentions/claim/{scope}` (взять ближайшее в работу), `POST /v1/intentions/complete/{scope}` (`intention_id`, `status`, `result` до 4000 символов). Закрыть можно только активное намерение своего scope: чужое или уже закрытое — 404.
- Движок: `apply_experience`, `complete_intention`; `finish_intention` в хранилищах (SQLite и Postgres) принимает `scope_id` и `only_active`. Прежние вызовы без них работают как раньше.
- Все новые маршруты проходят через пространство тенанта; записи считаются тиками.

## [1.10.0] — 2026-12-09
- **Язык профиля `language` (`"en"` | `"ru"`). ⚠️ Меняет вывод по умолчанию.** Строки состояния для LLM — `for_llm`, `mood_description` и контекст мира собеседника (`world_anchor.prompt_line`, хвост `fast_state_for_llm` в heartbeat) — теперь по умолчанию на английском: `Local time (UTC): 2026-12-01 12:00 (day). Mood: ...`. Русский — `language="ru"` в профиле. Тенант облака выбирает язык листом `__default__` (`PUT /v1/characters/__default__ {"language": "ru"}`). Неизвестный язык — `ValueError` / 422.
- Продуктам на русском нужно передать `language="ru"` в своём `PersonaProfile` при переходе на 1.10.0 (бот Кристины — в `kristina_profile.py`).
- Не затронуто: промпты оценки (`appraisal`), строки намерений и артефактов — они остаются как были.

## [1.9.2] — 2026-12-09
- **`POST /v1/ingest` проверяет `reaction` и `intensity`. ⚠️ Строже.** Облако не оценивает текст события: настроение меняет только явная реакция (`curiosity`, `warmth`, `concern`, `frustration`, `neutral`). Раньше неизвестная реакция (например, `"anger"`) молча становилась `neutral`, и клиент не узнавал, что событие ничего не сделало. Теперь это 422, как и `intensity` вне [0, 1]. Встроенные вызовы движка (боты) не затронуты.
- `for_llm` у персонажей с `clock="game"` показывает игровое время и написан по-английски: `Game time: 23:30 (night). Mood: ...`. Раньше там было серверное время на русском. Персонажи с реальными часами не изменились.

## [1.9.1] — 2026-12-09
- Пак `game_npc` больше не обещает «persistent memory of player betrayals, favors, and shared quests»: эпизодической памяти в движке нет. Промпт говорит честно: настроение и отношение к игроку переносятся между встречами, факты прошлых квестов передаёт игра.

## [1.9.0] — 2026-12-09 (характер на персонажа, ADR-0003)
- **Реестр персонажей.** Лист характера — частичный `PersonaProfile` (черты Big Five, базовые уровни мод, пороги, ритм, часы, промпты, флаги отделов). Недостающие поля наследуются: лист персонажа → персонаж души (`affect_scope`) → характер тенанта по умолчанию (`__default__` в пространстве `t$<тенант>$`) → профиль движка. Поле `template` начинает лист с пака (`game_npc`, `ai_companion`, `b2b_csm`).
- API ядра: `set_character`, `get_character`, `delete_character`, `bind_scope`; параметр `character_id` в `ingest_message` и `heartbeat_tick` привязывает душу (или scope) к персонажу. Неверный лист или неизвестный персонаж — `ValueError`, ничего не сохраняется.
- Хранилище: таблицы `brain_characters` и `brain_scope_characters` (SQLite и Postgres), создаются при старте; существующие данные не трогаются.
- `profile_for` кэширует результат в процессе и сбрасывает кэш при записи листа, привязке и `apply_profile`.
- Профиль в каждом вызове (PR A): эмоции, оценка, моды, решение, ритм и сон получают характер своего scope.
- **Нейтральное ядро (PR E). ⚠️ Несовместимо.** У ядра нет встроенной персоны: `DEFAULT_KRISTINA_PROFILE` удалён, профиль по умолчанию — нейтральный `DEFAULT_PROFILE` (UTC, черты 0.5, общие промпты). Движок без `profile=`, облако без `BRAIN_CORE_PROFILE_JSON` и MCP без пака работают с ним. Продукты передают свой профиль явно (бот Кристины держит его у себя с kristina-revolutionary#129). Паки (`game_npc`, `ai_companion`, `b2b_csm`) остаются шаблонами.
- Промпт оценщика не показывает реальное время персонажам с `clock: game`.
- Без персонажей и с явным профилем поведение прежнее.
- **Игровое время (PR D).** Поля листа `clock` (`wall` | `game`) и `game_day_minutes`. С `clock: game` ночь и сон персонажа считаются по игровому часу: игра передаёт `game_hour` [0, 24) в `ingest`/`heartbeat` (ядро и HTTP), час хранится в состоянии души и идёт сам со скоростью `game_day_minutes` (0 — стоит до следующего сообщения). Пока игра час не сообщила — день. Персонажи с `wall` игнорируют `game_hour`. Скорость затухания эмоций по-прежнему считается в реальном времени.
- **HTTP API персонажей (PR C).** `PUT/GET/DELETE /v1/characters/{id}`; `character_id` в `POST /v1/ingest` и `POST /v1/heartbeat/{scope}`. Через шлюз id персонажа живёт в пространстве тенанта (как scope): одинаковые имена у разных тенантов не пересекаются, `t$…` от клиента — 403, персонаж учитывается в квоте `max_scopes`. `GET /v1/profile` для тенанта отдаёт его характер по умолчанию (`__default__`); `/v1/state` показывает черты персонажа scope.

## [1.8.1] — 2026-12-09
- `BrainEngine.record_external_proactive(scope_id, *, intention=None, affect_scope=None)`: фиксирует проактивное сообщение, которое продукт отправил по собственному решению. Запускает кулдаун, учитывается в суточном лимите, делает следующий ответ исходом для петли обучения и (с `adaptive_learning`) кредитует путь проактивности. Не зависит от решения самого движка. Нужен, пока решает другой мозг (режим тени), чтобы взгляд движка оставался верным.

## [1.8.0] — 2026-12-09 (самообучение, проводка отделов мозга, одна душа)

Схема БД: новая таблица `brain_learning_states` (SQLite и Postgres) создаётся автоматически при старте; существующие таблицы не меняются, миграций нет. Все новые связи отделов включаются флагами профиля и **выключены** по умолчанию; поведение по умолчанию меняет только исправление частоты heartbeat.

### Замкнутая петля самообучения

Включается флагом профиля `adaptive_learning` (по умолчанию **выключен**; при выключенном флаге поведение и запросы к БД не меняются).
- **Награда из исходов проактивных сообщений.** Первый ответ пользователя в окне `learning_reply_window_hours` (12 ч) даёт награду по тону и скорости: быстрый тёплый ответ — до +1, раздражение — до −1; отсутствие ответа — −0.4. Каждое проактивное сообщение оценивается ровно один раз.
- **Распределение заслуги.** Зафиксированная проактивная отправка стимулирует путь «тишина → тяга к общению → гейт проактивности», поэтому правило Хебба во сне меняет именно синапсы, приведшие к сообщению.
- **Автоматический сон.** Heartbeat в тихие часы агента запускает консолидацию не чаще раза в `learning_auto_sleep_interval_hours` (20 ч) со средней наградой с прошлого сна; слот сна захватывается CAS-записью (из параллельных воркеров спит один), при сбое награды возвращаются.
- **Выученные синапсы влияют на решение.** Относительное изменение весов пути проактивности масштабирует желания talk/share/ask не более чем на `±learning_max_outreach_shift` (15%); невыученные веса дают ровно 1.0. Кулдаун, суточный лимит и тихие часы проверяются до желаний и не обходятся.
- Новая таблица `brain_learning_states` (SQLite и Postgres, CAS по ревизии; в Postgres — `SELECT … FOR UPDATE`), `GET /v1/learning/{scope_id}`, поля профиля в `GET/PUT /v1/profile` (PUT больше не сбрасывает их при изменении других полей), ключ `learning` в ответе heartbeat и `learning_outcome` в ответе ingest.
- `GET /v1/learning/{scope_id}` доступен и для тенант-ключей `be_live_` через мультитенантный шлюз: scope переписывается в пространство тенанта, префикс `t$…$` из ответа убирается, чужой namespace — 403.

### Проводка отделов мозга в решение

Каждая связь включается своим флагом профиля (все **выключены** по умолчанию; при выключенных флагах решения не меняются). Флаги и параметры доступны в `GET/PUT /v1/profile`.
- **Нервная сеть → воля** (`neural_gates_in_decisions`). Срабатывание `gate_urgent_escalation` держит проактивность `urgent_gate_hold_hours` (6 ч), причина решения `urgent_escalation_hold`. Раньше это проверял только клиентский помощник SDK. Срабатывание `gate_creative_imagination` в окне `creative_gate_window_hours` (12 ч) прибавляет `creative_gate_share_boost` (0.12) к желанию поделиться. Heartbeat отдаёт блок `neural_gates`.
- **Гомеостаз → воля** (`homeostasis_in_decisions`). В защитном оцепенении и в режиме «биоробот» агент не пишет первым (`homeostatic_torpor`, `homeostatic_biorobot`), под ГАМК-тормозом не ниже `gaba_outreach_brake` (0.55, порог арбитра Drydock) — тоже (`gaba_brake`). Сигналы только читаются, heartbeat ничего не сохраняет в гомеостаз. Heartbeat отдаёт блок `homeostatic_drive`.
- **Настроение для продукта.** `ResponsePacing.mood` (`calm` / `curious` / `tired`) в ответе ingest (`response_pacing.mood`) и heartbeat (`mood`). Тексты голоса персоны остаются в продукте.
- Шина подагентов в цикл ingest/heartbeat сознательно **не** подключена: её кризисная ветка дублирует ноцицепцию, которую ingest уже вносит через гомеостаз, а ветки привычек и правил нужны B2B-действиям, не диалогу.

### Одна душа, много отношений (`affect_scope`)

- `ingest_message`, `heartbeat_tick`, `pulse_synapses` и `run_sleep_consolidation` принимают необязательный `affect_scope`. Быстрые эмоции и 12 мод живут в нём (например, `kristina:core`) и общие для всех собеседников; расписание проактивности, мир, диалог, синапсы, гомеостаз и петля обучения остаются в `scope_id` человека. Без параметра всё как раньше.
- Одиночество души считается от последнего сообщения кого угодно: его журнал ведётся в расписании скоупа души.
- Сон человека с `affect_scope` учит только его синапсы; дрейф характера и семя сна — отдельный сон самой души (`run_sleep_consolidation(affect_scope)`). Автосон петли обучения ведёт себя так же.
- **Исправление гонки:** `evolve()` и обновления 12 мод (а также дрейф характера во сне) сериализуются блокировкой на скоуп. Раньше одновременные реплики в один скоуп теряли обновления (8 параллельных сообщений оставляли эффект одного). Блокировки — внутри процесса.
- Пока только библиотечный API; HTTP-эндпоинты не меняются.

### Исправление: эмоции не зависят от частоты heartbeat

- **Ночной спад энергии и рост одиночества считаются по прошедшему времени, а не за вызов.** Раньше `evolve` вычитал 0.06 энергии ночью и добавлял одиночество **на каждый вызов**. При heartbeat раз в минуту энергия за 3 часа ночи падала до 0, а одиночество за 3 часа дня — до 1.0. При heartbeat раз в час те же 3 часа давали 0.45 и 0.42. Теперь ночь — 0.06 энергии и +0.03 творчества за час (один вызов после долгой паузы засчитывает не больше часа), одиночество — прирост функции паузы за интервал. При heartbeat раз в час поведение прежнее.
- Затрагивает облачных клиентов, которые вызывают heartbeat чаще раза в час: их агенты больше не «выгорают» ночью и не уходят в предельное одиночество.

## [1.7.0] — 2026-12-08 (RFC 8785 receipts, safe tenant key rotation)

Схема БД не меняется (колонки `label`/`last_used_ts` в `brain_api_keys` уже есть с 1.6.0), миграций нет.

### RFC 8785 receipts
- `canonical_digest` по умолчанию считает SHA-256 по **RFC 8785 (JCS)**: числа в формате ECMAScript (`3.2e-7`, `0.000035`, `100000000000000000000`), ключи по UTF-16 code units, строки литеральным UTF-8. Дайджесты совпадают с `brainengine.jcs_sha256` из SDK и с любой реализацией RFC 8785; раньше расходились для любой кириллицы и для малых/больших чисел.
- Единая реализация `kristina_brain.jcs` (байт-в-байт как в SDK); дубликат с ошибками форматирования чисел в `multitenant_store` удалён (имена `jcs_canonicalize`/`jcs_sha256` там сохранены как реэкспорт).
- Обратная совместимость: квитанции `SubAgentBus` получили поле `digest_alg` (`jcs-rfc8785`); квитанции без поля (выпущенные до этой версии) проверяются прежним дайджестом `legacy-json-v1`. Цепочка Drydock: `version: 2` = RFC 8785, `version: 1` = прежний дайджест. Подмена метки алгоритма или версии не проходит проверку.
- `verify_bus_receipt` и `verify_cognitive_chain` на некорректном входе возвращают `False`, а не бросают исключение.
- **Внешние системы**, сохранившие `bus_receipt_sha256` (например, evidence в Drydock), продолжают проверять старые квитанции; новые квитанции имеют другие хэши, чем выдал бы старый алгоритм.

### Safe tenant key rotation
- **Исправлено: повторный `provision` понижал тариф.** Для существующего тенанта неуказанные параметры теперь сохраняют текущие значения; раньше CLI и `POST /v1/admin/tenants` молча сбрасывали `enterprise_crc` → `pro`/`starter`, лимиты → 1000/10000, Drydock → выкл., имя → id тенанта.
- **Ротация без простоя:** `multitenant_store rotate --tenant T --label L` (и `POST /v1/admin/tenants/{id}/keys`) выпускает новый ключ, не трогая настройки и старые ключи; затем `revoke --tenant T --except-prefix <новый префикс>` отзывает все остальные (префикс обязан совпасть ровно с одним активным ключом — опечатка ничего не отзывает).
- **Однозначный отзыв:** `revoke --prefix` отказывается, если префикс совпадает с несколькими активными ключами (`--allow-multiple` для явного согласия); новый `revoke --label`. Админ-эндпоинт отвечает 409 на неоднозначный запрос.
- **Префикс ключа** теперь содержит 8 случайных символов (раньше — первые 20 символов, где для длинных имён тенанта оставалось 0–2 случайных символа и ключи одного тенанта могли совпасть по префиксу). Ранее выданные ключи и их префиксы не меняются.
- **`last_used_ts`** обновляется при аутентификации (не чаще раза в минуту на ключ) и показывается в `list`: перед отзывом старого ключа видно, что им больше не пользуются.

## [1.6.1] — 2026-12-08 (Hotfix: restore production features + sleep plasticity)
- Восстанавливает на проде мультитенантный шлюз (`MultiTenantGateMiddleware`, `/v1/admin/tenants`, `/v1/tenant/usage`, изоляция `t$<tenant>$<scope>`), 3-уровневый LLM-каскад (`KRISTINA_LLM_CASCADE=1`), ребрендинг Neuro Studio и B2B-песочницу: деплой v1.5.5 переустановил пакет с тега без этих модулей, которые до того были накатаны на прод вручную (см. v1.6.0).
- **Исправлено: ночное обучение Хебба учило по устаревшему следу** (backport из `main`): след `eligibility_trace` угасает до момента сна (полураспад 18 ч) перед обновлением весов.
- Не входит: квитанции RFC 8785 и безопасная ротация ключей — они выйдут в 1.7.0.

## [1.6.0] — 2026-12-06 (Multitenant store + LLM cascade)
- `multitenant_store`: ASGI-шлюз `MultiTenantGateMiddleware`, изоляция `t$<tenant_id>$<scope_id>`, квоты (`max_scopes`, `daily_tick_limit`), маршруты `/v1/admin/tenants` и `/v1/tenant/usage`, публичная карточка `/neuro-studio/api/identity`.
- `llm_provider`: 3-уровневый каскад при `KRISTINA_LLM_CASCADE=1` — Ollama (RunPod-туннель) → OpenRouter → DeepSeek, с cooldown для туннеля (30 с) и HTTP 402 (300 с).
- Ребрендинг Neuro Studio / Control Plane в «BrainEngine × Drydock», B2B-песочница с `X-API-Key`, динамический `OBSERVATORY_VERSION`.
- Код, ранее накатанный на прод вручную, впервые зафиксирован в репозитории.

## [1.5.5] — 2026-12-08 (Hotfix: sleep plasticity)
- **Исправлено: ночное обучение Хебба учило по устаревшему следу.** `SleepConsolidationWorker.consolidate` брал `eligibility_trace` в том виде, в каком его сохранил последний импульс, без угасания за время тишины (полураспад 18 ч). След трёхдневной давности давал изменение веса в ~16 раз больше положенного, а отсечка `trace >= 0.01` не отбрасывала даже недельные следы. Теперь след угасает до момента сна так же, как при импульсе, и сохраняется уже угасшим.
- Версия пакета исправлена: метаданные тегов v1.5.3/v1.5.4 по ошибке сообщали `1.5.2`.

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
