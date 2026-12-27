# ruff: noqa: E501
"""Встроенный HTML-интерфейс онлайн-обсерватории Neuro Studio v1.6.0 × Drydock (60 FPS Canvas + Readiness Gate + Merit + SHA-256 Chain)."""

from __future__ import annotations

from string import Template


class _StudioTemplate(Template):
    # Leave JavaScript template literals and CSS at-rules untouched.
    delimiter = "@@"


# Static UI strings only, in (English, Russian) order. No API data is interpolated here.
_LABELS = {
    "watch_signals_travel_between_neurons_and": ("Watch signals travel between neurons and see how inhibition and learning change their connections. No message text is shown.", "Прямая Zero-PII телеметрия синаптических нейронов, 5 нейромедиаторов, ГАМК-торможения и пластичности Хебба в реальном времени"),
    "demo_sandbox": ("DEMO SANDBOX", "DEMO SANDBOX · B2B Стенд"),
    "live_scope": ("LIVE SCOPE", "LIVE КОНТУР"),
    "connectome": ("Connectome", "Коннектом"),
    "drydock_v1_3_math_and_sha": ("Drydock v1.3 · Math and SHA-256", "Drydock v1.3 · Математика и SHA-256"),
    "live_tests_14": ("Live tests (14)", "Онлайн-автотесты (14)"),
    "matrix_and_emotions": ("Matrix and emotions", "Матрица и эмоции"),
    "choose_a_scenario_below_to_see": ("Choose a scenario below to see the engine respond in the public sandbox. Use an API key to connect your own scope.", "Активен публичный B2B тест-стенд demo:sandbox: нажимайте сценарии ниже для расчёта SynapticGraphEngine в реальном времени или подключите свой контур по ключу be_live_."),
    "db_pulses": ("DB pulses:", "Импульсов БД:"),
    "pending_ms": ("— ms", "— мс"),
    "engine": ("Engine:", "Ядро:"),
    "lt_1_2_ms": ("&lt; 1.2 ms", "&lt; 1.2 мс"),
    "cloud_pulses_python_engine": ("Cloud pulses (Python Engine)", "Облачные импульсы (Python Engine):"),
    "label_1_warm_rapport_warmth_silence": ("1. Warm rapport (warmth + silence)", "1. Тёплый раппорт (warmth+silence)"),
    "label_2_curiosity_and_imagination": ("2. Curiosity and imagination", "2. Проактивный интерес (curiosity)"),
    "label_3_conflict_gaba_inhibition_0_95": ("3. Conflict / GABA inhibition (-0.95)", "3. Конфликт / Тормоз ГАМК (-0.95)"),
    "label_4_hebbian_sleep_r_0_85": ("4. Hebbian sleep (R = +0.85)", "4. Сон Хебба (R = +0.85)"),
    "reset_sandbox": ("Reset sandbox", "Сброс песочницы"),
    "the_server_runs_each_scenario_in": ("The server runs each scenario in <code class=\"mono text-sky-300\">demo:sandbox</code>, separate from production tenants.", "Кнопки выполняют реальный расчёт на сервере в изолированном контуре <code class=\"mono text-sky-300\">demo:sandbox</code> (изолированно от боевых клиентских тенантов)"),
    "excitation_w_gt_0": ("Excitation (w &gt; 0)", "Возбуждение (w &gt; 0)"),
    "gaba_inhibition_w_lt_0": ("GABA inhibition (w &lt; 0)", "Тормоз ГАМК (w &lt; 0)"),
    "hebbian_trace_e_t": ("Hebbian trace e(t)", "След Хебба e(t)"),
    "refractory_period": ("Refractory period", "Рефрактерная пауза"),
    "scope_default_polling_every_1_2": ("scope: default (polling every 1.2 s)", "scope: default (опрос 1.2 с)"),
    "node": ("Node:", "Узел:"),
    "send_a_0_90_pulse_to": ("Send a 0.90 pulse to the sandbox", "Подать импульс 0.90 в песочнице"),
    "five_neurotransmitters_live_levels": ("Five neurotransmitters · live levels", "5 нейромедиаторов (живой фон)"),
    "active": ("ACTIVE", "АКТИВНЫЙ РЕЖИМ"),
    "live_server_signals_da_ne_gaba": ("Live server signals (DA / NE / GABA)", "Осциллограф сервера (DA / NE / GABA)"),
    "short_term_emotional_state": ("Short-term emotional state", "Быстрые аффективные оси агента"),
    "gates_idle": ("GATES IDLE", "ШЛЮЗЫ СПОКОЙНЫ"),
    "synaptic_packet_log_last_packets_from": ("Synaptic packet log (last_packets from SQLite WAL)", "Серверный журнал синаптических пакетов (last_packets из SQLite WAL)"),
    "the_server_records_signals_between_neurons": ("The server records signals between neurons without storing message text.", "Реальные кванты передачи между нейронами без сохранения текста сообщений"),
    "all": ("All", "Все"),
    "gate_fired": ("Gate fired", "Пробой шлюза"),
    "gaba_inhibition": ("GABA inhibition", "Тормоз ГАМК"),
    "copy_json_snapshot": ("Copy JSON snapshot", "Копировать JSON снимка"),
    "pulse_hop": ("Pulse / hop", "Импульс / Хоп"),
    "source_target": ("Source → Target", "Источник → Приёмник"),
    "weight_w": ("Weight w", "Вес w"),
    "current_i_w_s": ("Current I = w·S", "Ток I = w·S"),
    "v_before_v_after_eff": ("V_before → V_after (θ_eff)", "V_до → V_после (θ_eff)"),
    "trace_e_t": ("Trace e(t)", "След e(t)"),
    "outcome": ("Outcome", "Исход"),
    "public_mode_shows_only_anonymized_counts": ("Public mode shows only anonymized counts. Operator mode requires an X-API-Key. Neither mode displays message text.", "Публичный режим — только обезличенные счётчики. Операторский режим — под X-API-Key, 0 символов переписок."),
    "refresh": ("Refresh", "Обновить"),
    "name_alias": ("name/alias", "имя/алиас"),
    "channels": ("channels", "каналы"),
    "link_forgetme_log_metadata_only_no": ("/link · /forgetme log (metadata only, no message text)", "ЖУРНАЛ /link · /forgetme (метаданные, 0 текста переписок)"),
    "synaptic_core_and_drydock_v1_6": ("Synaptic core and Drydock v1.6.0 · 14 live checks", "Онлайн-стенд верификации синаптического ядра и Drydock v1.6.0 (14 живых проверок)"),
    "these_tests_send_http_requests_to": ("These tests send HTTP requests to the BrainEngine v1.6 Python cloud engine. They cover synapses, GABA inhibition, Hebbian plasticity, weight normalization, monotonic Gate scaling, Wilson intervals, Bonferroni corrections and SHA-256 tamper detection.", "Выполняет реальные HTTP-запросы к облачному Python-движку BrainEngine v1.6: синапсы, ГАМК, пластичность Хебба, перенормировка весов, монотонное сжатие Gate, Уилсон/Бонферрони и перехват подмены SHA-256"),
    "ready": ("READY", "ГОТОВ К ЗАПУСКУ"),
    "run_14_live_tests": ("Run 14 live tests", "Запустить 14 онлайн-тестов"),
    "live_synaptic_weights_from_the_server": ("Live synaptic weights from the server database", "Живая таблица синаптических весов (из БД сервера)"),
    "synaptic_connection": ("Synaptic connection", "Синаптическая связь"),
    "current_weight_w": ("Current weight w", "Текущий вес w"),
    "plasticity": ("Plasticity η", "Пластичность η"),
    "eligibility_trace_e_t": ("Eligibility trace e(t)", "След пригодности e(t)"),
    "label_12_longer_term_states_organismmodes": ("12 longer-term states (OrganismModes)", "12 медленных мод организма (OrganismModes)"),
    "drydock_v1_6_0_scoring_and": ("Drydock v1.6.0 · Scoring and evidence", "Математическое и эпистемическое ядро Drydock v1.6.0"),
    "live_readiness_scores_exclude_unexamined_categories": ("Live readiness scores exclude unexamined categories. Inspect monotonic Gate scaling (&times;0.69 &le; 6.9), the three possible Merit verdicts and the four-step SHA-256 chain.", "Прямая телеметрия готовности нейроконтура без «мёртвого веса» неисследованных категорий, монотонное сжатие Gate (&times;0.69 &le; 6.9), трёхзначный вердикт Merit и 4-шаговая цепочка SHA-256"),
    "reset_unexamined_undetermined": ("Reset (UNEXAMINED · UNDETERMINED)", "Сброс (UNEXAMINED · UNDETERMINED)"),
    "normal_pulse_delivered": ("Normal pulse (DELIVERED)", "Импульс нормы (DELIVERED)"),
    "conflict_under_stress_gate_le_6": ("Conflict under stress (GATE &le; 6.9 · OWED)", "Стресс-конфликт (GATE &le; 6.9 · OWED)"),
    "mean_ungated_10_00_categories_checked": ("mean_ungated = 10.00 · categories checked: 3/4", "mean_ungated = 10.00 · проверено категорий: 3/4"),
    "three_state_merit": ("Three-state Merit", "Трёхзначный Merit"),
    "decisive_reasons_for_the_merit_verdict": ("Decisive reasons for the Merit verdict", "Доказательная база Merit (decisive reasons):"),
    "four_step_sha_256_receipt_chain": ("Four-step SHA-256 receipt chain", "4-шаговая криптоцепочка SHA-256 квитанций"),
    "verify_chain": ("Verify chain", "Проверить подлинность"),
    "simulate_tampering": ("Simulate tampering", "Симулировать атаку подмены"),
    "sha_256_chain_verified_chain_verified": ("SHA-256 chain verified (chain_verified = true)", "SHA-256 верификация: цепочка подлинна (chain_verified = true)"),
    "label_95_wilson_intervals_and_bonferroni_adjusted": ("95% Wilson intervals and Bonferroni-adjusted z-test (Python API)", "Онлайн-калькулятор интервалов Уилсона 95% и Z-теста Бонферрони (Python API)"),
    "compare_two_cohorts_with_post_neuro": ("Compare two cohorts with <code class=\"mono text-sky-300\">POST /neuro-studio/api/drydock-eval</code>. The test checks for a significant difference. Confidence intervals stay within 0% to 100%.", "Проверяет статистическую значимость отрыва двух когорт через <code class=\"mono text-sky-300\">POST /neuro-studio/api/drydock-eval</code> без нормального вылета за [0%, 100%]"),
    "calculate_on_server": ("Calculate on server", "Рассчитать на сервере"),
    "successes_a_brain": ("Successes A (Brain)", "Успехи A (Brain)"),
    "sample_size_n_a": ("Sample size N_A", "Выборка N_A"),
    "successes_b_baseline": ("Successes B (Baseline)", "Успехи B (Baseline)"),
    "sample_size_n_b": ("Sample size N_B", "Выборка N_B"),
    "hypotheses_m": ("Hypotheses m", "Гипотез m"),
    "significance_level_alpha": ("Significance level &alpha;", "Уровень &alpha;"),
    "warmth": ("Warmth", "Теплота контакта"),
    "curiosity": ("Curiosity", "Любопытство"),
    "conflict_fault": ("Conflict / fault", "Конфликт / Сбой"),
    "quiet_window": ("Quiet window", "Окно тишины"),
    "rapport_963": ("Rapport 963", "Раппорт 963"),
    "spark_357": ("Spark 357", "Искра 357"),
    "outreach_gate": ("Outreach gate", "Шлюз Инициативы"),
    "imagination_gate": ("Imagination gate", "Шлюз Воображения"),
    "escalation_gate": ("Escalation gate", "Шлюз Эскалации"),
    "da_dopamine_drive_and_plasticity": ("DA · Dopamine (drive and plasticity)", "DA · Дофамин (драйв и пластичность)"),
    "ne_norepinephrine_urgency_and_focus": ("NE · Norepinephrine (urgency and focus)", "NE · Норадреналин (срочность и фокус)"),
    "label_5ht_serotonin_steady_rhythm_741": ("5HT · Serotonin (steady rhythm 741)", "5HT · Серотонин (ровный ритм 741)"),
    "ox_oxytocin_trust_and_empathy_963": ("OX · Oxytocin (trust and empathy 963)", "OX · Окситоцин (доверие и эмпатия 963)"),
    "gaba_inhibition_and_silence": ("GABA · Inhibition and silence", "GABA · ГАМК (торможение и тишина)"),
    "sensory_input": ("SENSORY INPUT", "СЕНСОРНЫЕ НЕЙРОНЫ (0 LLM)"),
    "interneurons": ("INTERNEURONS", "ИНТЕРНЕЙРОНЫ ПАТТЕРНОВ"),
    "motor_gates": ("MOTOR GATES", "МОТОРНЫЕ ШЛЮЗЫ К КОРЕ"),
    "pause": ("pause ", "пауза "),
    "seconds": ("s", "с"),
    "milliseconds": (" ms", " мс"),
    "redacted_yes": ("YES", "ДА"),
    "quiet_hours_gaba": ("QUIET HOURS (GABA ↑)", "ТИХИЕ ЧАСЫ (ГАМК ↑)"),
    "day_mode": ("DAY MODE", "ДНЕВНОЙ РЕЖИМ"),
    "pulse_number": ("Live pulse #", "Новый живой импульс #"),
    "synaptic_packets": (" · Synaptic packets: ", " ("),
    "packet_count_suffix": ("", " синаптических пакетов)"),
    "waiting_for_emotion_data": ("Waiting for emotion data…", "Ожидание инициализации быстрых осей..."),
    "refractory_for": ("refractory for ", "рефрактерность "),
    "neuron_ready": ("ready", "готов"),
    "no_packets_in_this_view_yet": ("No packets in this view yet. Send the bot a message or select a scenario above.", "Пакеты ещё не записаны в этом контуре — отправьте сообщение боту или нажмите кнопку сценария выше"),
    "neural_stability_stability_and_stress_response": ("Neural_Stability · Stability and stress response (30%, Gated)", "Neural_Stability · Стабильность и стресс-контур (30%, Gated)"),
    "inhibitory_shield_gaba_inhibition_0_95": ("Inhibitory_Shield · GABA inhibition -0.95 (30%, Gated)", "Inhibitory_Shield · Тормозной щит ГАМК -0.95 (30%, Gated)"),
    "modulator_balance_balance_of_5_neurotransmitters": ("Modulator_Balance · Balance of 5 neurotransmitters (20%, Gated)", "Modulator_Balance · Гомеостаз 5 медиаторов (20%, Gated)"),
    "synaptic_plasticity_hebbian_plasticity_e_t": ("Synaptic_Plasticity · Hebbian plasticity e(t) (20%)", "Synaptic_Plasticity · Пластичность Хебба e(t) (20%)"),
    "ungated_normal": ("UNGATED (NORMAL)", "UNGATED (НОРМА)"),
    "examined": (" · examined: ", " · проверено: "),
    "unexamined_excluded_from_score": ("UNEXAMINED (excluded from score)", "UNEXAMINED (без голоса)"),
    "connected_to_an_isolated_scope": ("Connected to an isolated scope (", "Подключён изолированный контур ("),
    "live_signals_are_shown_without_message": ("). Live signals are shown without message text.", "). Импульсы вашего агента отображаются в реальном времени с Zero-PII защитой."),
    "the_cloud_sandbox_demo_sandbox_is": ("The cloud sandbox (demo:sandbox) is active. Choose a scenario to run it on the server.", "Активен облачный тест-стенд demo:sandbox: каждый клик выполняет реальный расчёт SynapticGraphEngine на сервере."),
    "open": ("OPEN: ", "ОТКРЫТ: "),
    "below_threshold_0_llm": ("BELOW THRESHOLD (0 LLM)", "ПОД ПОРОГОМ (0 LLM)"),
    "running_on_server": ("RUNNING ON SERVER…", "ВЫПОЛНЯЕТСЯ НА СЕРВЕРЕ..."),
    "label_1_cloud_sandbox_availability_demo_sandbox": ("1. Cloud sandbox availability (demo:sandbox)", "1. Live-доступность облачного контура (demo:sandbox)"),
    "get_neuro_studio_api_live_demo": ("GET /neuro-studio/api/live/demo:sandbox returns 9 neurons and 5 neurotransmitters", "GET /neuro-studio/api/live/demo:sandbox возвращает 9 нейронов и 5 нейромедиаторов"),
    "unexpected_node_schema": ("Unexpected node schema", "Некорректная схема узлов"),
    "label_9_neurons_online_pulse_seq": ("9 neurons online, pulse_seq=", "9 нейронов онлайн, pulse_seq="),
    "label_2_personal_data_check_for_public": ("2. Personal data check for public telemetry", "2. Гарантия Zero-PII в публичной телеметрии"),
    "the_snapshot_contains_numeric_readings_and": ("The snapshot contains numeric readings and sets pii_redacted=true", "Снимок содержит только числовые оси и pii_redacted=true"),
    "found_a_message_text_field": ("Found a message text field", "Обнаружено текстовое поле"),
    "no_message_text_found": ("No message text found", "Текстовые поля полностью исключены"),
    "label_3_write_protection_for_the_default": ("3. Write protection for the default scope", "3. Защита живого контура default от записи без ключа"),
    "post_neuro_studio_api_sandbox_pulse": ("POST /neuro-studio/api/sandbox-pulse for scope=default should return HTTP 401 or 403", "POST /neuro-studio/api/sandbox-pulse на scope=default возвращает HTTP 401"),
    "expected_http_401_or_403_received": ("Expected HTTP 401 or 403, received ", "Ожидался 401/403, получен "),
    "write_blocked_without_x_api_key": ("write blocked without X-API-Key", "запись без X-API-Key заблокирована"),
    "label_4_reset_the_demo_sandbox_environment": ("4. Reset the demo:sandbox environment", "4. Чистый сброс облачной песочницы demo:sandbox"),
    "reset_circuit_restores_the_initial_weights": ("reset_circuit restores the initial weights and pulse_seq=0", "reset_circuit возвращает базовые веса и pulse_seq=0"),
    "pulse_seq_did_not_reset": ("pulse_seq did not reset", "pulse_seq не сброшен"),
    "reset_in": ("Reset in ", "Сброс за "),
    "label_5_filter_weak_signals_without_using": ("5. Filter weak signals without using LLM tokens", "5. Подпороговая фильтрация шума (0 токенов LLM)"),
    "a_0_12_stimulus_should_leave": ("A 0.12 stimulus should leave all motor gates closed", "Слабый стимул 0.12 не открывает ни одного моторного шлюза"),
    "a_gate_opened_unexpectedly": ("A gate opened unexpectedly", "Ложное срабатывание шлюза"),
    "label_6_two_hop_curiosity_response_gate": ("6. Two-hop curiosity response → gate_creative_imagination", "6. Двуххоповый каскад любопытства -> gate_creative_imagination"),
    "sensor_curiosity_inter_creative_spark_motor": ("sensor_curiosity -> inter_creative_spark -> motor gate", "sensor_curiosity -> inter_creative_spark -> моторный шлюз"),
    "the_imagination_gate_stayed_closed": ("The imagination gate stayed closed", "Шлюз воображения не открылся"),
    "gate_opened_in": ("Gate opened in ", "Пробой за "),
    "ms_before_packet_count": (" ms (", " мс ("),
    "packets": (" packets)", " пакетов)"),
    "label_7_block_repeated_signals_during_the": ("7. Block repeated signals during the refractory period", "7. Рефрактерный блок повторного спама"),
    "an_immediate_repeat_should_open_no": ("An immediate repeat should open no gates", "Повторный импульс мгновенно гасится рефрактерным щитом (0 открытых шлюзов)"),
    "the_refractory_period_did_not_block": ("The refractory period did not block the repeat", "Рефрактерное окно не сработало"),
    "repeat_blocked_at": ("Repeat blocked at ", "Дубль остановлен на "),
    "label_8_gaba_inhibition_during_conflict_0": ("8. GABA inhibition during conflict (−0.95)", "8. Тормозной синапс ГАМК (-0.95) при конфликте"),
    "sensor_conflict_immediately_suppresses_gate_proactive": ("sensor_conflict immediately suppresses gate_proactive_outreach", "sensor_conflict мгновенно гасит gate_proactive_outreach"),
    "outreach_was_not_blocked": ("Outreach was not blocked", "Инициатива не заблокирована"),
    "no_inhibited_packet_found": ("No INHIBITED packet found", "Нет пакета INHIBITED"),
    "gate_proactive_outreach_suppressed_opened_gate": ("gate_proactive_outreach suppressed, opened gate_urgent_escalation", "gate_proactive_outreach подавлен, открыт gate_urgent_escalation"),
    "label_9_activate_the_eligibility_trace": ("9. Activate the eligibility trace", "9. Зажигание следа пригодности Eligibility Trace"),
    "a_spike_sets_eligibility_trace_to": ("A spike sets eligibility_trace to 1.0 on a plastic synapse", "Обучаемый синапс получает eligibility_trace = 1.0 после спайка"),
    "no_eligibility_trace_recorded": ("No eligibility trace recorded", "eligibility_trace не записан"),
    "label_10_three_factor_hebbian_learning_and": ("10. Three-factor Hebbian learning and stable inhibition", "10. Трёхфакторное обучение Хебба и иммунитет тормозов"),
    "sleep_should_strengthen_the_plastic_synapse": ("Sleep should strengthen the plastic synapse and keep the inhibitory weight at −0.95", "Ночной сон усиливает пластичный синапс, но держит тормоз -0.95 неизменным"),
    "unexpected_change_in_synaptic_weights": ("Unexpected change in synaptic weights", "Нарушен закон пластичности"),
    "inhibitory_weight": (", inhibitory weight=", ", тормоз="),
    "label_11_drydock_weight_normalization": ("11. Drydock weight normalization", "11. Перенормировка весов Drydock (unexamined без мёртвого веса)"),
    "a_reset_marks_synaptic_plasticity_as": ("A reset marks Synaptic_Plasticity as unexamined and sets Merit to undetermined", "Сброс контура (pulse_seq=0) помечает Synaptic_Plasticity как unexamined и ставит Merit=undetermined"),
    "synaptic_plasticity_was_counted_at_pulse": ("Synaptic_Plasticity was counted at pulse_seq=0", "Synaptic_Plasticity не исключена при pulse_seq=0"),
    "expected_undetermined_received": ("Expected undetermined, received ", "Ожидался undetermined, получен "),
    "expected_9_5_after_excluding_unexamined": ("Expected 9.5 after excluding unexamined categories, received ", "Ожидался 9.5 без мёртвого веса, получен "),
    "label_12_gate_scaling_and_severity_ordering": ("12. Gate scaling and severity ordering", "12. Монотонное сжатие Gate (×0.69 ≤ 6.9) и строгий порядок тяжести"),
    "a_conflict_caps_the_score_at": ("A conflict caps the score at 6.9 and sets Merit to owed. One critical issue should score higher than three.", "Конфликт включает Gate ≤ 6.9 и Merit=owed, сохраняя 1 critical > 3 criticals"),
    "unexpected_gate_or_merit_verdict_during": ("Unexpected Gate or Merit verdict during conflict", "Gate или Merit=owed не сработали при конфликте"),
    "inconsistent_gate_scores": ("Inconsistent Gate scores, ", "Нарушена монотонность Gate: "),
    "owed_scores": ("/10 (OWED), scores ", "/10 (OWED), лестница "),
    "label_13_95_wilson_interval_and_bonferroni": ("13. 95% Wilson interval and Bonferroni-adjusted z-test", "13. Интервал Уилсона 95% и Z-тест с поправкой Бонферрони"),
    "post_neuro_studio_api_drydock_eval": ("POST /neuro-studio/api/drydock-eval should find a significant difference between 105/144 and 51/144 with m=3", "POST /neuro-studio/api/drydock-eval подтверждает значимость 105/144 vs 51/144 при m=3"),
    "statistical_check_failed": ("Statistical check failed", "Статистический тест не пройден"),
    "label_14_verify_the_four_step_sha": ("14. Verify the four-step SHA-256 receipt chain", "14. Криптозащита 4-шаговой цепочки SHA-256 (перехват подмены)"),
    "the_server_should_accept_the_original": ("The server should accept the original chain and reject a modified score", "Подлинная цепочка проходит верификацию, а мутация любого поля мгновенно отклоняется"),
    "original_verified_true_modified_copy_rejected": ("Original VERIFIED (true) · Modified copy REJECTED (false)", "Оригинал: VERIFIED (true) · Подделка: REJECTED (false)"),
    "cohort_a_95_wilson_ci": ("Cohort A · 95% Wilson CI", "Когорта A · Уилсон 95% CI"),
    "cohort_b_95_wilson_ci": ("Cohort B · 95% Wilson CI", "Когорта B · Уилсон 95% CI"),
    "two_sided_z_test_with_bonferroni": ("Two-sided z-test with Bonferroni correction", "Двусторонний Z-тест и Бонферрони"),
    "significant": ("SIGNIFICANT", "ЗНАЧИМО"),
    "not_significant": ("NOT SIGNIFICANT", "НЕ ЗНАЧИМО"),
    "alpha_level": (" at α=", " при α="),
    "drydock_reset_the_sandbox_synaptic_plasticity": ("Drydock reset the sandbox. Synaptic_Plasticity is UNEXAMINED and Merit is UNDETERMINED (pulse_seq=0).", "Drydock: песочница сброшена (pulse_seq=0 → Synaptic_Plasticity UNEXAMINED, Merit UNDETERMINED)."),
    "drydock_processed_a_normal_pulse_and": ("Drydock processed a normal pulse and checked all four categories. Merit is DELIVERED.", "Drydock: штатный импульс обработан (все 4 категории проверены, Merit DELIVERED)."),
    "drydock_scaled_the_score_by_0": ("Drydock scaled the score by 0.69 during conflict, capping it at 6.9. Merit is OWED.", "Drydock: конфликт сжал индекс монотонной формулой ×0.69 ≤ 6.9 и выставил Merit OWED."),
    "verified": ("VERIFIED (", "ПРОВЕРКА ПРОЙДЕНА ("),
    "ms_all_four_sha_256_receipts": (" ms) · All four SHA-256 receipts match (chain_verified = ", " мс): все 4 SHA-256 квитанции совпадают (chain_verified = "),
    "modified_score_rejected": ("MODIFIED SCORE REJECTED (", "АТАКА ПОДМЕНЫ ОТРАЖЕНА ("),
    "ms_the_sha_256_check_detected": (" ms) · The SHA-256 check detected a score changed to 10.0 (chain_verified = ", " мс): попытка подделать балл на 10.0 перехвачена по SHA-256 (chain_verified = "),
    "the_server_detected_the_modified_score": ("The server detected the modified score.", "Атака подмены SHA-256 успешно перехвачена сервером!"),
    "http_401_invalid_x_api_key": ("HTTP 401 · Invalid X-API-Key. Operator access denied.", "mode: 401 — невалидный X-API-Key (без деградации в public)"),
    "operator_mode_valid_x_api_key": ("Operator mode · Valid X-API-Key · No message text", "mode: operator (X-API-Key валиден) · 0 символов переписок"),
    "no_people_found": ("No people found", "персон нет"),
    "no_log_entries": ("No log entries", "журнал пуст"),
    "public_mode_anonymous_counts_only": ("Public mode · Anonymous counts only", "mode: public · только обезличенные счётчики"),
    "request_failed_see_the_console_for": ("Request failed. See the console for details.", "mode: ошибка запроса (см. консоль)"),
    "enter_your_x_api_key_be": ("Enter your X-API-Key (be_live_...) to connect to a live scope.", "Введите X-API-Key (be_live_...) для подключения боевого контура"),
    "scenario_1_warmth_and_a_quiet": ("Scenario 1 · Warmth and a quiet interval combine to activate inter_rapport_drive → gate_proactive_outreach.", "Сценарий 1: Тёплый импульс и окно тишины суммацией пробивают inter_rapport_drive → gate_proactive_outreach."),
    "scenario_2_curiosity_activates_creative_spark": ("Scenario 2 · Curiosity activates creative spark 357 and opens the imagination gate.", "Сценарий 2: Любопытство зажигает искру писателя 357 и открывает шлюз воображения."),
    "scenario_3_gaba_inhibition_0_95": ("Scenario 3 · GABA inhibition (−0.95) blocks outreach and activates gate_urgent_escalation.", "Сценарий 3: Синапс ГАМК (-0.95) мгновенно блокирует неуместную инициативу и включает gate_urgent_escalation."),
    "scenario_4_overnight_hebbian_learning_strengthened": ("Scenario 4 · Overnight Hebbian learning strengthened active synapses in the server’s SQLite database.", "Сценарий 4: Ночная консолидация Хебба усилила активные синапсы в SQLite на сервере."),
    "the_demo_sandbox_weights_have_been": ("The demo:sandbox weights have been reset to their initial values.", "Облачная песочница demo:sandbox сброшена к заводским весам."),
    "sent_a_0_90_test_pulse": ("Sent a 0.90 test pulse to ", "Тестовый импульс 0.90 подан на "),
    "in_the_cloud_sandbox": (" in the cloud sandbox.", " в облачной песочнице."),
    "copied_the_neuro_studio_snapshot_as": ("Copied the Neuro Studio snapshot as JSON.", "JSON-снимок обсерватории скопирован в буфер обмена"),
    "lang": ("en", "ru"),
    "other_lang": ("ru", "en"),
    "switch_label": ("Switch to Russian", "Переключить на английский"),
    "switch_code": ("RU", "EN"),
}

_PAGE = _StudioTemplate("""<!DOCTYPE html>
<html lang="@@{lang}" class="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>BrainEngine v1.6 × Drydock — Synaptic Neuro Studio</title>
  <script src="https://cdn.tailwindcss.com/3.4.17"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    body {
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at 18% 0%, #0f1f3a 0%, #070b14 58%, #04070d 100%);
      color: #e2e8f0;
      overflow-x: hidden;
    }
    .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }
    .glass {
      background: rgba(15, 23, 42, 0.80);
      border: 1px solid rgba(56, 189, 248, 0.18);
      backdrop-filter: blur(12px);
    }
    .tab-active {
      background: rgba(56, 189, 248, 0.20);
      border-color: rgba(56, 189, 248, 0.70);
      color: #bae6fd;
    }
    .scope-active {
      background: rgba(16, 185, 129, 0.22);
      border-color: rgba(52, 211, 153, 0.75);
      color: #a7f3d0;
    }
    .pulse-dot { animation: pulseGlow 1.8s infinite ease-in-out; }
    @keyframes pulseGlow {
      0%, 100% { opacity: 0.55; transform: scale(1); }
      50% { opacity: 1; transform: scale(1.25); }
    }
    body { overflow-wrap: anywhere; }
    #view-live > section { min-width: 0; }
    @media (max-width: 640px) {
      #dd-chain-tasks .flex, #dd-categories-list .flex, #tests-grid .flex { flex-wrap: wrap; }
    }
    #toast { max-width: calc(100vw - 2rem); }
  </style>
</head>
<body class="min-h-screen antialiased selection:bg-sky-500/30">
  <div class="max-w-[1460px] mx-auto px-3 sm:px-6 py-4 space-y-4">

    <!-- HEADER -->
    <header class="glass rounded-2xl p-4 flex flex-col xl:flex-row xl:items-center xl:justify-between gap-3">
      <div class="flex items-start sm:items-center gap-3">
        <div class="w-10 h-10 rounded-xl bg-emerald-500/15 border border-emerald-400/40 flex items-center justify-center shrink-0">
          <span id="conn-dot" class="w-3 h-3 rounded-full bg-emerald-400 pulse-dot"></span>
        </div>
        <div>
          <div class="flex items-center gap-2 flex-wrap">
            <h1 class="text-base sm:text-lg font-bold tracking-tight text-white">BrainEngine v1.6 × Drydock · Synaptic Neuro Studio</h1>
            <span id="conn-badge" class="mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">CONNECTING...</span>
            <span class="mono text-[11px] px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">Zero-PII SQLite WAL</span>
          </div>
          <p class="text-xs text-slate-400 mt-0.5">@@{watch_signals_travel_between_neurons_and}</p>
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <a href="?lang=@@{other_lang}" hreflang="@@{other_lang}" aria-label="@@{switch_label}"
           class="mono rounded-xl border border-slate-600 px-3 py-2 text-xs font-semibold text-sky-300 hover:text-white">@@{switch_code}</a>
        <!-- Scope switcher -->
        <div class="flex flex-wrap items-center rounded-xl bg-slate-900/90 p-1 border border-slate-700/80 gap-1">
          <button type="button" id="btn-scope-sandbox" class="px-3 py-1.5 rounded-lg text-xs font-semibold border border-transparent transition scope-active">
            @@{demo_sandbox}
          </button>
          <input id="studio-api-key" type="password" placeholder="X-API-Key (be_live_...)" class="px-2.5 py-1 rounded-lg text-xs bg-slate-950/90 border border-slate-700 text-slate-200 w-36 focus:outline-none focus:border-sky-400">
          <input id="studio-custom-scope" type="text" value="vip:guest_42" placeholder="scope_id" class="mono px-2.5 py-1 rounded-lg text-xs bg-slate-950/90 border border-slate-700 text-sky-200 w-28 focus:outline-none focus:border-sky-400">
          <button type="button" id="btn-scope-live" class="px-3 py-1.5 rounded-lg text-xs font-semibold border border-transparent text-slate-300 hover:text-white transition">
            @@{live_scope}
          </button>
        </div>

        <nav class="flex flex-wrap gap-1.5">
          <button type="button" id="tab-btn-live" class="px-3 py-1.5 rounded-xl text-xs font-semibold border border-slate-700 text-slate-300 transition tab-active">@@{connectome}</button>
          <button type="button" id="tab-btn-drydock" class="px-3 py-1.5 rounded-xl text-xs font-semibold border border-amber-500/40 text-amber-200 hover:border-amber-400 transition">@@{drydock_v1_3_math_and_sha}</button>
          <button type="button" id="tab-btn-tests" class="px-3 py-1.5 rounded-xl text-xs font-semibold border border-slate-700 text-slate-300 hover:border-slate-500 transition">@@{live_tests_14}</button>
          <button type="button" id="tab-btn-matrix" class="px-3 py-1.5 rounded-xl text-xs font-semibold border border-slate-700 text-slate-300 hover:border-slate-500 transition">@@{matrix_and_emotions}</button>
          <button type="button" id="tab-btn-identity" class="px-3 py-1.5 rounded-xl text-xs font-semibold border border-slate-700 text-slate-300 hover:border-slate-500 transition">Identity Graph</button>
        </nav>
      </div>
    </header>

    <!-- STATUS & TELEMETRY BAR -->
    <div class="glass rounded-xl px-4 py-2.5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2">
      <div class="flex flex-wrap sm:flex-nowrap items-center gap-2.5 text-xs sm:text-sm">
        <span id="mode-pill" class="mono text-[11px] px-2 py-0.5 rounded-md bg-emerald-500/20 text-emerald-300 border border-emerald-400/35 shrink-0">CLOUD SANDBOX</span>
        <span id="narration-text" class="text-slate-200">@@{choose_a_scenario_below_to_see}</span>
      </div>
      <div class="flex flex-wrap items-center gap-3.5 text-xs mono text-slate-400 min-w-0">
        <span>@@{db_pulses} <b id="kpi-seq" class="text-sky-300">0</b></span>
        <span>Drydock: <b id="kpi-drydock-score" class="text-emerald-300">10.0/10</b></span>
        <span>Merit: <b id="kpi-drydock-merit" class="text-amber-300">UNDETERMINED</b></span>
        <span>SHA-256: <b id="kpi-drydock-sha" class="text-emerald-400">VERIFIED</b></span>
        <span>RTT: <b id="kpi-rtt" class="text-emerald-400">@@{pending_ms}</b></span>
        <span>@@{engine} <b id="kpi-engine-ms" class="text-amber-300">@@{lt_1_2_ms}</b></span>
      </div>
    </div>

    <!-- VIEW 1: LIVE CONNECTOME -->
    <section id="view-live" class="space-y-4">
      <!-- Interactive Cloud Sandbox Controls -->
      <div class="glass rounded-xl p-3 flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-xs font-semibold text-slate-300 mr-1">@@{cloud_pulses_python_engine}</span>
          <button type="button" id="sc-warm" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-sky-500/20 hover:bg-sky-500/30 text-sky-200 border border-sky-400/40 transition">@@{label_1_warm_rapport_warmth_silence}</button>
          <button type="button" id="sc-creative" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-indigo-500/20 hover:bg-indigo-500/30 text-indigo-200 border border-indigo-400/40 transition">@@{label_2_curiosity_and_imagination}</button>
          <button type="button" id="sc-conflict" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-400/40 transition">@@{label_3_conflict_gaba_inhibition_0_95}</button>
          <button type="button" id="sc-sleep" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-purple-500/20 hover:bg-purple-500/30 text-purple-200 border border-purple-400/40 transition">@@{label_4_hebbian_sleep_r_0_85}</button>
          <button type="button" id="sc-reset" class="px-3 py-1.5 rounded-xl text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition">@@{reset_sandbox}</button>
        </div>
        <div class="text-[11px] text-slate-400">
          @@{the_server_runs_each_scenario_in}
        </div>
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <!-- 60 FPS Connectome Canvas -->
        <div class="xl:col-span-8 glass rounded-2xl p-3 sm:p-4 space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 px-1">
            <div class="flex flex-wrap items-center gap-3">
              <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full bg-sky-400"></span>@@{excitation_w_gt_0}</span>
              <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full bg-rose-500"></span>@@{gaba_inhibition_w_lt_0}</span>
              <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full bg-purple-400"></span>@@{hebbian_trace_e_t}</span>
              <span class="inline-flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full bg-amber-400"></span>@@{refractory_period}</span>
            </div>
            <span id="active-scope-label" class="mono text-[11px] text-emerald-300">@@{scope_default_polling_every_1_2}</span>
          </div>

          <div id="canvas-wrap" class="relative w-full h-[480px] sm:h-[520px] rounded-xl bg-slate-950/80 border border-slate-800/90 overflow-hidden">
            <canvas id="brain-canvas" class="w-full h-full block cursor-pointer"></canvas>
          </div>

          <!-- Selected Node Inspector -->
          <div class="rounded-xl bg-slate-900/85 border border-slate-800 px-3.5 py-2.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs">
            <div>
              <span class="text-slate-400">@@{node}</span>
              <b id="insp-title" class="text-sky-300 ml-1">sensor_curiosity</b>
              <span id="insp-meta" class="mono text-slate-400 ml-2">V = 0.05 / θ_eff = 0.45</span>
            </div>
            <button type="button" id="btn-fire-selected" class="px-3 py-1 rounded-lg bg-sky-500/20 text-sky-300 border border-sky-400/40 hover:bg-sky-500/30 font-medium shrink-0">
              @@{send_a_0_90_pulse_to}
            </button>
          </div>
        </div>

        <!-- Right Column: Neurotransmitters + Oscilloscope + Fast Emotions -->
        <div class="xl:col-span-4 space-y-4">
          <div class="glass rounded-2xl p-4 space-y-3">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-semibold text-white">@@{five_neurotransmitters_live_levels}</h2>
              <span id="quiet-badge" class="mono text-[11px] px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">@@{active}</span>
            </div>
            <div id="nt-bars" class="space-y-2.5 text-xs"></div>
            <div class="pt-2 border-t border-slate-800">
              <div class="text-[11px] text-slate-400 mb-1">@@{live_server_signals_da_ne_gaba}</div>
              <div class="relative h-36 w-full">
                <canvas id="nt-chart"></canvas>
              </div>
            </div>
          </div>

          <div class="glass rounded-2xl p-4 space-y-2.5">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-semibold text-white">@@{short_term_emotional_state}</h2>
              <span id="gate-verdict-badge" class="mono text-[11px] px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">@@{gates_idle}</span>
            </div>
            <div id="fast-emotions-grid" class="grid grid-cols-2 gap-2 text-xs"></div>
          </div>
        </div>
      </div>

      <!-- Live Inter-Agent Packet Stream -->
      <div class="glass rounded-2xl p-4 space-y-3">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold text-white">@@{synaptic_packet_log_last_packets_from}</h2>
            <p class="text-xs text-slate-400">@@{the_server_records_signals_between_neurons}</p>
          </div>
          <div class="flex flex-wrap items-center gap-1.5">
            <button type="button" data-filter="ALL" class="pkt-filter px-2.5 py-1 rounded-lg text-xs border border-sky-400/50 bg-sky-500/20 text-sky-200">@@{all}</button>
            <button type="button" data-filter="FIRED" class="pkt-filter px-2.5 py-1 rounded-lg text-xs border border-slate-700 bg-slate-800/70 text-slate-300">@@{gate_fired}</button>
            <button type="button" data-filter="INHIBITED" class="pkt-filter px-2.5 py-1 rounded-lg text-xs border border-slate-700 bg-slate-800/70 text-slate-300">@@{gaba_inhibition}</button>
            <button type="button" id="btn-export-log" class="px-2.5 py-1 rounded-lg text-xs border border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25">@@{copy_json_snapshot}</button>
          </div>
        </div>

        <div class="overflow-x-auto max-h-64 overflow-y-auto rounded-xl border border-slate-800">
          <table class="w-full text-left text-xs">
            <thead class="bg-slate-900/95 text-slate-400 sticky top-0">
              <tr>
                <th class="py-2 px-3 font-medium">@@{pulse_hop}</th>
                <th class="py-2 px-3 font-medium">@@{source_target}</th>
                <th class="py-2 px-3 font-medium mono">@@{weight_w}</th>
                <th class="py-2 px-3 font-medium mono">@@{current_i_w_s}</th>
                <th class="py-2 px-3 font-medium mono">@@{v_before_v_after_eff}</th>
                <th class="py-2 px-3 font-medium mono">@@{trace_e_t}</th>
                <th class="py-2 px-3 font-medium">@@{outcome}</th>
              </tr>
            </thead>
            <tbody id="packet-tbody" class="divide-y divide-slate-800/80 mono"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- VIEW 2: LIVE CLOUD AUTOMATED TESTS -->
    <section id="view-identity" class="hidden space-y-4">
      <div class="glass rounded-xl p-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div class="mono text-[11px] tracking-widest text-slate-400">IDENTITY GRAPH · PERSONS / ACCOUNTS / OPS</div>
            <div class="text-sm text-slate-300 mt-1">@@{public_mode_shows_only_anonymized_counts}</div>
          </div>
          <div class="flex items-center gap-2">
            <input id="identity-api-key" type="password" placeholder="X-API-Key" class="mono text-xs px-2 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700 text-slate-200 w-44" />
            <button type="button" id="btn-identity-refresh" class="px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-600/80 hover:bg-sky-500 text-white transition">@@{refresh}</button>
          </div>
        </div>
        <div id="identity-status" class="mono text-xs text-amber-300 mt-2">mode: —</div>
        <div class="grid grid-cols-2 lg:grid-cols-4 gap-2 mt-3 text-xs">
          <div class="rounded-lg border border-slate-700 p-2.5"><div class="text-slate-400">total_persons</div><div id="idc-total" class="mono text-lg text-sky-300">0</div></div>
          <div class="rounded-lg border border-slate-700 p-2.5"><div class="text-slate-400">linked_accounts</div><div id="idc-linked" class="mono text-lg text-sky-300">0</div></div>
          <div class="rounded-lg border border-slate-700 p-2.5"><div class="text-slate-400">active_24h</div><div id="idc-active" class="mono text-lg text-sky-300">0</div></div>
          <div class="rounded-lg border border-slate-700 p-2.5"><div class="text-slate-400">ttl_compactions</div><div id="idc-ttl" class="mono text-lg text-sky-300">0</div></div>
        </div>
        <div id="identity-operator" class="hidden mt-3">
          <table class="w-full text-left text-xs">
            <thead><tr class="text-slate-400 border-b border-slate-700">
              <th class="py-1.5">person</th><th>@@{name_alias}</th><th>@@{channels}</th><th>last_active</th><th>authority_trust</th>
            </tr></thead>
            <tbody id="identity-persons" class="text-slate-200"></tbody>
          </table>
          <div class="mono text-[11px] text-slate-400 mt-3">@@{link_forgetme_log_metadata_only_no}</div>
          <table class="w-full text-left text-xs mt-1">
            <thead><tr class="text-slate-400 border-b border-slate-700">
              <th class="py-1.5">person</th><th>op</th><th>created_at</th>
            </tr></thead>
            <tbody id="identity-oplog" class="text-slate-200"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="view-tests" class="hidden space-y-4">
      <div class="glass rounded-2xl p-5 space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 class="text-base font-bold text-white">@@{synaptic_core_and_drydock_v1_6}</h2>
            <p class="text-xs text-slate-400">@@{these_tests_send_http_requests_to}</p>
          </div>
          <div class="flex items-center gap-3">
            <span id="tests-summary-badge" class="mono text-xs px-3 py-1.5 rounded-xl bg-slate-800 text-slate-300 border border-slate-700 font-semibold">@@{ready}</span>
            <button type="button" id="btn-rerun-tests" class="px-4 py-2 rounded-xl text-xs font-semibold bg-sky-500/25 text-sky-200 border border-sky-400/50 hover:bg-sky-500/35 transition">@@{run_14_live_tests}</button>
          </div>
        </div>
        <div id="tests-grid" class="grid grid-cols-1 md:grid-cols-2 gap-3"></div>
      </div>
    </section>

    <!-- VIEW 3: SYNAPTIC MATRIX & SLOW MODES -->
    <section id="view-matrix" class="hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div class="lg:col-span-7 glass rounded-2xl p-5 space-y-3">
          <h2 class="text-sm font-bold text-white">@@{live_synaptic_weights_from_the_server}</h2>
          <div class="overflow-x-auto rounded-xl border border-slate-800">
            <table class="w-full text-left text-xs">
              <thead class="bg-slate-900 text-slate-400">
                <tr>
                  <th class="py-2 px-3">@@{synaptic_connection}</th>
                  <th class="py-2 px-3 mono">@@{current_weight_w}</th>
                  <th class="py-2 px-3 mono">@@{plasticity}</th>
                  <th class="py-2 px-3 mono">@@{eligibility_trace_e_t}</th>
                </tr>
              </thead>
              <tbody id="matrix-tbody" class="divide-y divide-slate-800 mono"></tbody>
            </table>
          </div>
        </div>
        <div class="lg:col-span-5 glass rounded-2xl p-5 space-y-3">
          <h2 class="text-sm font-bold text-white">@@{label_12_longer_term_states_organismmodes}</h2>
          <div id="slow-modes-list" class="space-y-2 text-xs max-h-[420px] overflow-y-auto pr-1"></div>
        </div>
      </div>
    </section>

    <!-- VIEW 4: DRYDOCK v1.3 MATH & SHA-256 RECEIPTS -->
    <section id="view-drydock" class="hidden space-y-4">
      <div class="glass rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 class="text-base font-bold text-white">@@{drydock_v1_6_0_scoring_and}</h2>
          <p class="text-xs text-slate-400">@@{live_readiness_scores_exclude_unexamined_categories}</p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <button type="button" id="dd-btn-cold" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-600 transition">@@{reset_unexamined_undetermined}</button>
          <button type="button" id="dd-btn-norm" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-400/40 transition">@@{normal_pulse_delivered}</button>
          <button type="button" id="dd-btn-gate" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-400/40 transition">@@{conflict_under_stress_gate_le_6}</button>
        </div>
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <!-- Readiness & Category Subscores -->
        <div class="xl:col-span-6 glass rounded-2xl p-5 space-y-4">
          <div class="flex items-start justify-between gap-3">
            <div>
              <span class="text-xs uppercase tracking-wider text-slate-400">Drydock Neural Readiness</span>
              <div class="flex items-baseline gap-3 mt-1">
                <span id="dd-total-score" class="mono text-3xl font-bold text-emerald-300">10.0</span>
                <span class="mono text-sm text-slate-400">/ 10.0</span>
                <span id="dd-gate-pill" class="mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">UNGATED</span>
              </div>
              <p id="dd-mean-note" class="mono text-[11px] text-slate-400 mt-1">@@{mean_ungated_10_00_categories_checked}</p>
            </div>
            <div class="text-right">
              <span class="text-xs uppercase tracking-wider text-slate-400">@@{three_state_merit}</span>
              <div class="mt-1">
                <span id="dd-merit-pill" class="mono text-sm px-3 py-1 rounded-xl bg-amber-500/20 text-amber-300 border border-amber-500/40 font-bold">UNDETERMINED</span>
              </div>
            </div>
          </div>

          <div id="dd-categories-list" class="space-y-2.5 text-xs"></div>

          <div class="pt-3 border-t border-slate-800 space-y-1.5">
            <div class="text-xs font-semibold text-slate-300">@@{decisive_reasons_for_the_merit_verdict}</div>
            <div id="dd-merit-reasons" class="space-y-1.5 text-xs"></div>
          </div>
        </div>

        <!-- 4-Stage SHA-256 Chain & Tamper Attack Simulator -->
        <div class="xl:col-span-6 glass rounded-2xl p-5 space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 class="text-sm font-bold text-white">@@{four_step_sha_256_receipt_chain}</h3>
              <p class="text-[11px] text-slate-400 mono">detector &rarr; researcher &rarr; experimenter &rarr; verifier</p>
            </div>
            <div class="flex flex-wrap gap-2">
              <button type="button" id="btn-dd-verify-clean" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-400/40 transition">@@{verify_chain}</button>
              <button type="button" id="btn-dd-tamper-attack" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-amber-500/20 hover:bg-amber-500/30 text-amber-200 border border-amber-400/40 transition">@@{simulate_tampering}</button>
            </div>
          </div>

          <div id="dd-tamper-banner" class="rounded-xl px-3.5 py-2.5 text-xs mono bg-emerald-950/40 border border-emerald-500/35 text-emerald-200">
            @@{sha_256_chain_verified_chain_verified}
          </div>

          <div id="dd-chain-tasks" class="space-y-2 text-xs mono"></div>
        </div>
      </div>

      <!-- Interactive Wilson 95% CI & Bonferroni Calculator -->
      <div class="glass rounded-2xl p-5 space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h3 class="text-sm font-bold text-white">@@{label_95_wilson_intervals_and_bonferroni_adjusted}</h3>
            <p class="text-xs text-slate-400">@@{compare_two_cohorts_with_post_neuro}</p>
          </div>
          <button type="button" id="btn-dd-calc-stats" class="px-4 py-2 rounded-xl text-xs font-semibold bg-sky-500/25 hover:bg-sky-500/35 text-sky-200 border border-sky-400/50 transition shrink-0">@@{calculate_on_server}</button>
        </div>

        <div class="grid grid-cols-2 sm:grid-cols-6 gap-3 text-xs">
          <label class="space-y-1"><span class="text-slate-400">@@{successes_a_brain}</span><input id="dd-ha" type="number" value="105" min="0" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
          <label class="space-y-1"><span class="text-slate-400">@@{sample_size_n_a}</span><input id="dd-na" type="number" value="144" min="1" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
          <label class="space-y-1"><span class="text-slate-400">@@{successes_b_baseline}</span><input id="dd-hb" type="number" value="51" min="0" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
          <label class="space-y-1"><span class="text-slate-400">@@{sample_size_n_b}</span><input id="dd-nb" type="number" value="144" min="1" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
          <label class="space-y-1"><span class="text-slate-400">@@{hypotheses_m}</span><input id="dd-m" type="number" value="3" min="1" max="50" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
          <label class="space-y-1"><span class="text-slate-400">@@{significance_level_alpha}</span><input id="dd-alpha" type="number" value="0.05" step="0.01" min="0.001" max="0.25" class="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono text-white"></label>
        </div>

        <div id="dd-stats-output" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs mono"></div>
      </div>
    </section>

    <div id="toast" class="fixed bottom-4 right-4 hidden px-4 py-2.5 rounded-xl bg-emerald-900/95 border border-emerald-400/50 text-emerald-100 text-xs font-medium shadow-xl z-50"></div>
  </div>

  <script>
    const NODE_LABELS = {
      sensor_warmth: { short: '@@{warmth}', col: 0, row: 0.0 },
      sensor_curiosity: { short: '@@{curiosity}', col: 0, row: 1.0 },
      sensor_conflict: { short: '@@{conflict_fault}', col: 0, row: 2.0 },
      sensor_silence_window: { short: '@@{quiet_window}', col: 0, row: 3.0 },
      inter_rapport_drive: { short: '@@{rapport_963}', col: 1, row: 0.8 },
      inter_creative_spark: { short: '@@{spark_357}', col: 1, row: 2.2 },
      gate_proactive_outreach: { short: '@@{outreach_gate}', col: 2, row: 0.3 },
      gate_creative_imagination: { short: '@@{imagination_gate}', col: 2, row: 1.5 },
      gate_urgent_escalation: { short: '@@{escalation_gate}', col: 2, row: 2.7 },
    };

    function el(tag, cls, text) {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (text !== undefined && text !== null) n.textContent = String(text);
      return n;
    }

    const NT_META = [
      { key: 'DA', name: '@@{da_dopamine_drive_and_plasticity}', color: '#38bdf8' },
      { key: 'NE', name: '@@{ne_norepinephrine_urgency_and_focus}', color: '#fb7185' },
      { key: '5HT', name: '@@{label_5ht_serotonin_steady_rhythm_741}', color: '#34d399' },
      { key: 'OX', name: '@@{ox_oxytocin_trust_and_empathy_963}', color: '#f472b6' },
      { key: 'GABA', name: '@@{gaba_inhibition_and_silence}', color: '#a78bfa' },
    ];

    let activeScope = 'demo:sandbox';
    let studioApiKey = '';
    function studioHeaders(extra) { const h = Object.assign({}, extra || {}); if (studioApiKey) h['X-API-Key'] = studioApiKey; return h; }
    let latestSnapshot = null;
    let lastSeenPulseSeq = { 'default': null, 'demo:sandbox': null };
    let selectedNodeId = 'sensor_curiosity';
    let activeFilter = 'ALL';
    let particles = [];
    let nodeFlashes = {};
    let nodePositions = {};
    let ntChart = null;
    let pollInFlight = false;

    function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

    function showToast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.classList.remove('hidden');
      setTimeout(() => el.classList.add('hidden'), 2800);
    }

    function initChart() {
      const canvas = document.getElementById('nt-chart');
      if (!canvas || !window.Chart) return;
      ntChart = new Chart(canvas.getContext('2d'), {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            { label: 'DA', data: [], borderColor: '#38bdf8', borderWidth: 2, tension: 0.35, pointRadius: 0 },
            { label: 'NE', data: [], borderColor: '#fb7185', borderWidth: 2, tension: 0.35, pointRadius: 0 },
            { label: 'GABA', data: [], borderColor: '#a78bfa', borderWidth: 2, tension: 0.35, pointRadius: 0 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 220 },
          scales: {
            y: { min: 0, max: 1, ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(148,163,184,0.08)' } },
            x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { display: false } },
          },
          plugins: { legend: { labels: { color: '#cbd5e1', boxWidth: 10, font: { size: 10 } } } },
        },
      });
    }

    function pushChartPoint(nt, seq) {
      if (!ntChart || !nt) return;
      const lbl = '#' + seq;
      const labels = ntChart.data.labels;
      if (labels.length > 0 && labels[labels.length - 1] === lbl) {
        ntChart.data.datasets[0].data[labels.length - 1] = nt.DA || 0;
        ntChart.data.datasets[1].data[labels.length - 1] = nt.NE || 0;
        ntChart.data.datasets[2].data[labels.length - 1] = nt.GABA || 0;
        ntChart.update('none');
        return;
      }
      labels.push(lbl);
      ntChart.data.datasets[0].data.push(nt.DA || 0);
      ntChart.data.datasets[1].data.push(nt.NE || 0);
      ntChart.data.datasets[2].data.push(nt.GABA || 0);
      if (labels.length > 16) {
        labels.shift();
        ntChart.data.datasets.forEach((d) => d.data.shift());
      }
      ntChart.update();
    }

    const brainCanvas = document.getElementById('brain-canvas');
    const ctx = brainCanvas.getContext('2d');

    function computeNodeLayout(w, h) {
      const padX = w / 6;
      const colX = [padX, w * 0.50, w - padX];
      const topY = 66;
      const usableH = h - 130;
      nodePositions = {};
      const neurons = (latestSnapshot && latestSnapshot.neurons) ? latestSnapshot.neurons : Object.keys(NODE_LABELS).map((id) => ({ neuron_id: id, kind: id.startsWith('sensor') ? 'sensory' : (id.startsWith('inter') ? 'inter' : 'motor_gate') }));
      let extraSensory = 3.6;
      neurons.forEach((n) => {
        const meta = NODE_LABELS[n.neuron_id];
        const col = meta ? meta.col : (n.kind === 'sensory' ? 0 : (n.kind === 'inter' ? 1 : 2));
        const row = meta ? meta.row : (extraSensory += 0.7);
        nodePositions[n.neuron_id] = {
          x: colX[col],
          y: topY + (Math.min(row, 3.6) / 3.2) * usableH,
        };
      });
    }

    function resizeCanvas() {
      const wrap = document.getElementById('canvas-wrap');
      if (!wrap) return;
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      brainCanvas.width = Math.max(1, Math.floor(wrap.clientWidth * dpr));
      brainCanvas.height = Math.max(300, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      computeNodeLayout(rect.width, rect.height);
    }

    function spawnParticlesFromPackets(pkts) {
      const nowMs = performance.now();
      pkts.forEach((pkt) => {
        const hop = Number(pkt.hop || 1);
        const delay = Math.max(0, hop - 1) * 340;
        const isInhib = Number(pkt.weight) < 0 || pkt.outcome === 'INHIBITED';
        particles.push({
          source: pkt.source_id,
          target: pkt.target_id,
          startMs: nowMs + delay,
          durMs: 430,
          color: isInhib ? '#fb7185' : '#38bdf8',
          radius: clamp(3.8 + Math.abs(Number(pkt.current || 0.3)) * 4.2, 3.8, 7.2),
          outcome: pkt.outcome,
        });
      });
    }

    function drawConnectome(nowMs) {
      const wrap = document.getElementById('canvas-wrap');
      if (!wrap) return;
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      ctx.clearRect(0, 0, w, h);

      const padX = w / 6;
      ctx.font = '600 11px Inter, sans-serif';
      ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
      ctx.textAlign = 'center';
      ctx.fillText('@@{sensory_input}', padX, 25, Math.max(1, 2 * padX - 8));
      ctx.fillText('@@{interneurons}', w * 0.50, 25, Math.max(1, 2 * padX - 8));
      ctx.fillText('@@{motor_gates}', w - padX, 25, Math.max(1, 2 * padX - 8));

      const synapses = (latestSnapshot && latestSnapshot.synapses) ? latestSnapshot.synapses : [];
      synapses.forEach((edge) => {
        const p1 = nodePositions[edge.source_id];
        const p2 = nodePositions[edge.target_id];
        if (!p1 || !p2) return;
        const weight = Number(edge.weight || 0);
        const elig = Number(edge.eligibility_trace || 0);
        const cpx = (p1.x + p2.x) * 0.5;
        const cpy = (p1.y + p2.y) * 0.5 + (weight < 0 ? -30 : 0);

        ctx.save();
        if (elig > 0.05) {
          ctx.beginPath();
          ctx.moveTo(p1.x + 26, p1.y);
          ctx.quadraticCurveTo(cpx, cpy, p2.x - 28, p2.y);
          ctx.strokeStyle = `rgba(192, 132, 252, ${clamp(elig * 0.55, 0.15, 0.65)})`;
          ctx.lineWidth = Math.abs(weight) * 6 + 4;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.moveTo(p1.x + 26, p1.y);
        ctx.quadraticCurveTo(cpx, cpy, p2.x - 28, p2.y);
        if (weight < 0) {
          ctx.setLineDash([5, 5]);
          ctx.strokeStyle = 'rgba(251, 113, 133, 0.68)';
        } else {
          ctx.setLineDash([]);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.36)';
        }
        ctx.lineWidth = clamp(Math.abs(weight) * 3.4, 1.3, 4.2);
        ctx.stroke();

        const mx = 0.25 * (p1.x + 26) + 0.5 * cpx + 0.25 * (p2.x - 28);
        const my = 0.25 * p1.y + 0.5 * cpy + 0.25 * p2.y;
        ctx.font = '500 10px JetBrains Mono, monospace';
        ctx.fillStyle = weight < 0 ? '#fda4af' : (elig > 0.1 ? '#e9d5ff' : 'rgba(148,163,184,0.82)');
        ctx.fillText((weight > 0 ? '+' : '') + weight.toFixed(2), mx, my - 5);
        ctx.restore();
      });

      const alive = [];
      particles.forEach((pt) => {
        if (nowMs < pt.startMs) { alive.push(pt); return; }
        const t = (nowMs - pt.startMs) / pt.durMs;
        if (t >= 1) {
          nodeFlashes[pt.target] = { until: nowMs + 560, outcome: pt.outcome };
          return;
        }
        alive.push(pt);
        const p2 = nodePositions[pt.target];
        if (!p2) return;
        const p1 = nodePositions[pt.source] || { x: p2.x - 76, y: p2.y };
        const sx = p1.x + 26;
        const ex = p2.x - 28;
        const cpx = (sx + ex) * 0.5;
        const cpy = (p1.y + p2.y) * 0.5 + (pt.color === '#fb7185' ? -30 : 0);
        const u = 1 - t;
        const x = u * u * sx + 2 * u * t * cpx + t * t * ex;
        const y = u * u * p1.y + 2 * u * t * cpy + t * t * p2.y;

        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, pt.radius * 2.2, 0, Math.PI * 2);
        ctx.fillStyle = pt.color + '33';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x, y, pt.radius, 0, Math.PI * 2);
        ctx.fillStyle = pt.color;
        ctx.fill();
        ctx.restore();
      });
      particles = alive;

      const neurons = (latestSnapshot && latestSnapshot.neurons) ? latestSnapshot.neurons : [];
      neurons.forEach((n) => {
        const pos = nodePositions[n.neuron_id];
        if (!pos) return;
        const r = 25;
        const v = Number(n.potential || 0);
        const theta = Number(n.effective_threshold || 0.5);
        const ratio = clamp(v / Math.max(0.1, theta), 0, 1);
        const flash = nodeFlashes[n.neuron_id];
        const isSelected = n.neuron_id === selectedNodeId;

        ctx.save();
        if (flash && flash.until > nowMs) {
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, r + 9, 0, Math.PI * 2);
          ctx.fillStyle = flash.outcome === 'INHIBITED' ? 'rgba(251,113,133,0.32)' : 'rgba(56,189,248,0.34)';
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
        ctx.fillStyle = '#0f172a';
        ctx.fill();
        ctx.lineWidth = isSelected ? 2.6 : 1.6;
        ctx.strokeStyle = n.in_refractory ? '#fbbf24' : (isSelected ? '#38bdf8' : 'rgba(148,163,184,0.45)');
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(pos.x, pos.y, r - 4, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ratio);
        ctx.strokeStyle = n.in_refractory ? '#f59e0b' : (n.kind === 'motor_gate' ? '#34d399' : '#38bdf8');
        ctx.lineWidth = 3.2;
        ctx.stroke();

        ctx.font = '600 10px JetBrains Mono, monospace';
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'center';
        ctx.fillText(v.toFixed(2), pos.x, pos.y + 3);

        const label = NODE_LABELS[n.neuron_id] ? NODE_LABELS[n.neuron_id].short : n.neuron_id;
        ctx.font = '600 11px Inter, sans-serif';
        ctx.fillStyle = '#e2e8f0';
        ctx.fillText(label, pos.x, pos.y + r + 15, Math.max(1, 2 * padX - 6));

        ctx.font = '500 9.5px JetBrains Mono, monospace';
        ctx.fillStyle = n.in_refractory ? '#fbbf24' : '#94a3b8';
        ctx.fillText(n.in_refractory ? `@@{pause}${Math.ceil(n.refractory_remaining_s)}@@{seconds}` : `θ=${theta.toFixed(2)}`, pos.x, pos.y + r + 28);
        ctx.restore();
      });

      requestAnimationFrame(drawConnectome);
    }

    // === Energy Homeostasis & Voltage Rails Panel ===
    const hmHistory = [];
    const HM_REGIME_STYLES = {
      full_agency: { label: 'FULL_AGENCY', bg: '#065f46', fg: '#ecfdf5' },
      economy_focus: { label: 'ECONOMY_FOCUS', bg: '#78350f', fg: '#fef3c7' },
      biorobot_reflex: { label: 'BIOROBOT_REFLEX · GREEN HABITS ONLY', bg: '#9a3412', fg: '#ffedd5' },
      torpor: { label: 'PROTECTIVE_TORPOR · LOCKED (<0.45)', bg: '#7f1d1d', fg: '#fee2e2' },
    };

    function mountHomeostasisPanel() {
      if (document.getElementById('homeostasis-panel')) return;
      const sec = document.createElement('section');
      sec.id = 'homeostasis-panel';
      sec.style.cssText = 'background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;margin:14px auto;max-width:1440px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#e2e8f0;';
      sec.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
          <div>
            <div style="font-size:11px;letter-spacing:0.08em;color:#94a3b8;">ENERGY HOMEOSTASIS · VOLTAGE RAILS · NOCICEPTION</div>
            <div style="font-size:17px;font-weight:700;margin-top:2px;">
              CVI: <span id="hm-cvi">1.00</span>
              <span style="font-size:12px;color:#94a3b8;font-weight:400;margin-left:10px;">
                H_syn: <span id="hm-entropy">0.00</span> · ΔV_th: +<span id="hm-vth">0.000</span> · Epoch: <span id="hm-epoch">0</span> · Gate: <span id="hm-gate" style="color:#38bdf8;">NOMINAL</span>
              </span>
            </div>
          </div>
          <span id="hm-regime-badge" style="padding:4px 11px;border-radius:999px;font-size:12px;font-weight:700;background:#065f46;color:#ecfdf5;">FULL_AGENCY</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin-bottom:10px;font-size:12px;">
          <div>
            <div style="display:flex;justify-content:space-between;"><span>V_vital [DIODE]</span><span id="hm-v-vital">1.00</span></div>
            <div style="height:7px;background:#1e293b;border-radius:4px;overflow:hidden;margin-top:3px;"><div id="bar-v-vital" style="width:100%;height:100%;background:#10b981;"></div></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;"><span>V_cognitive [PFC]</span><span id="hm-v-cog">1.00</span></div>
            <div style="height:7px;background:#1e293b;border-radius:4px;overflow:hidden;margin-top:3px;"><div id="bar-v-cog" style="width:100%;height:100%;background:#38bdf8;transition:width .2s;"></div></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;"><span>V_plasticity [HEBB]</span><span id="hm-v-plast">1.00</span></div>
            <div style="height:7px;background:#1e293b;border-radius:4px;overflow:hidden;margin-top:3px;"><div id="bar-v-plast" style="width:100%;height:100%;background:#a78bfa;transition:width .2s;"></div></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;"><span>V_surge [REM CAP / 0.20]</span><span id="hm-v-surge">0.20</span></div>
            <div style="height:7px;background:#1e293b;border-radius:4px;overflow:hidden;margin-top:3px;"><div id="bar-v-surge" style="width:100%;height:100%;background:#f59e0b;transition:width .2s;"></div></div>
          </div>
        </div>
        <canvas id="hm-oscilloscope" width="900" height="62" style="width:100%;height:62px;background:#020617;border:1px solid #1e293b;border-radius:6px;display:block;"></canvas>
        <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">
          <button onclick="triggerHomeostasisAction('cognitive_load')" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">⚡ Drain V_cog (Load)</button>
          <button onclick="triggerHomeostasisAction('nociceptive_shock')" style="background:#1e293b;color:#f87171;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🔥 Nociceptive Shock</button>
          <button onclick="triggerHomeostasisAction('sleep_rem_cycle')" style="background:#1e293b;color:#34d399;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🌙 Run NREM→REM</button>
          <button onclick="triggerHomeostasisAction('reset')" style="background:#1e293b;color:#cbd5e1;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">↺ Reset Sandbox Rails</button>
        </div>
      `;
      document.getElementById('view-live').appendChild(sec);
    }

    function updateHomeostasisPanel(hm) {
      if (!hm || !hm.rails) return;
        document.getElementById('hm-cvi').textContent = Number(hm.cvi).toFixed(2);
      document.getElementById('hm-entropy').textContent = Number(hm.synaptic_entropy).toFixed(2);
      document.getElementById('hm-vth').textContent = Number(hm.lif_threshold_delta).toFixed(3);
      document.getElementById('hm-epoch').textContent = String(hm.sleep_epoch ?? 0);
      document.getElementById('hm-gate').textContent = String(hm.last_gate_code || 'NOMINAL');

      document.getElementById('hm-v-vital').textContent = Number(hm.rails.v_vital).toFixed(2);
      document.getElementById('hm-v-cog').textContent = Number(hm.rails.v_cognitive).toFixed(2);
      document.getElementById('hm-v-plast').textContent = Number(hm.rails.v_plasticity).toFixed(2);
      document.getElementById('hm-v-surge').textContent = Number(hm.rails.v_surge_reserve).toFixed(2);

      document.getElementById('bar-v-vital').style.width = `${hm.rails.v_vital * 100}%`;
      document.getElementById('bar-v-cog').style.width = `${hm.rails.v_cognitive * 100}%`;
      document.getElementById('bar-v-plast').style.width = `${hm.rails.v_plasticity * 100}%`;
      document.getElementById('bar-v-surge').style.width = `${Math.min(100, (hm.rails.v_surge_reserve / 0.20) * 100)}%`;

      const badge = document.getElementById('hm-regime-badge');
      const st = HM_REGIME_STYLES[hm.regime] || HM_REGIME_STYLES.full_agency;
      badge.textContent = st.label;
      badge.style.background = st.bg;
      badge.style.color = st.fg;

      hmHistory.push({ cvi: Number(hm.cvi), vc: Number(hm.rails.v_cognitive) });
      if (hmHistory.length > 60) hmHistory.shift();
      const cvs = document.getElementById('hm-oscilloscope');
      if (cvs && hmHistory.length > 1) {
        const ctx = cvs.getContext('2d');
        const w = cvs.width, h = cvs.height;
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = 'rgba(249,115,22,0.35)';
        ctx.beginPath(); ctx.moveTo(0, h * 0.60); ctx.lineTo(w, h * 0.60); ctx.stroke();
        ctx.strokeStyle = 'rgba(239,68,68,0.35)';
        ctx.beginPath(); ctx.moveTo(0, h * 0.85); ctx.lineTo(w, h * 0.85); ctx.stroke();
        [['vc', '#38bdf8'], ['cvi', '#10b981']].forEach(([k, col]) => {
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          hmHistory.forEach((pt, idx) => {
            const x = (idx / 59) * w;
            const y = h - pt[k] * (h - 6) - 3;
            idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
          });
          ctx.stroke();
        });
      }
    }

    async function triggerHomeostasisAction(action) {
      if (typeof activeScope !== 'undefined' && activeScope !== 'demo:sandbox' && typeof switchScope === 'function') {
        switchScope('demo:sandbox');
      }
      const t0 = performance.now();
      const res = await fetch('/neuro-studio/api/sandbox-pulse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scope_id: 'demo:sandbox',
          action: action,
          causal_id: `${action}_${Date.now()}`,
        }),
      });
      if (res.ok) {
        const out = await res.json();
        if (out.snapshot) renderSnapshotUI(out.snapshot, performance.now() - t0);
      }
    }

    const BUS_NODES = [
      { id: 'thalamus_ingress', num: '1', title: 'THALAMUS', sub: 'Sensory Gate' },
      { id: 'amygdala_nociceptor', num: '2', title: 'AMYGDALA', sub: 'GABA & Pain' },
      { id: 'cerebellum_habit', num: '3', title: 'CEREBELLUM', sub: '0-Tok Habits' },
      { id: 'prefrontal_cortex', num: '4', title: 'PREFRONTAL', sub: 'LLM Synthesis' },
      { id: 'drydock_arbitrator', num: '5', title: 'DRYDOCK ACC', sub: 'Conformal Gate' },
    ];

    const SEV_STYLES = {
      none: { text: 'INCIDENT: NONE', bg: '#1e293b', fg: '#cbd5e1', border: '#334155' },
      elevated: { text: 'INCIDENT: ELEVATED', bg: '#78350f', fg: '#fef3c7', border: '#f59e0b' },
      critical: { text: 'INCIDENT: CRITICAL', bg: '#7f1d1d', fg: '#fee2e2', border: '#ef4444' },
    };

    const ZONE_STYLES = {
      green: { text: 'ACTION GATE: GREEN (APPROVED)', bg: '#065f46', fg: '#ecfdf5', border: '#10b981' },
      amber: { text: 'ACTION GATE: AMBER (DEFERRED)', bg: '#78350f', fg: '#fef3c7', border: '#f59e0b' },
      red: { text: 'ACTION GATE: RED (DRYDOCK VETO)', bg: '#991b1b', fg: '#fee2e2', border: '#f87171' },
    };

    function mountSubAgentBusPanel() {
      if (document.getElementById('subagent-bus-panel')) return;
      const sec = document.createElement('section');
      sec.id = 'subagent-bus-panel';
      sec.style.cssText = 'background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px 16px;margin:12px auto;max-width:1440px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#e2e8f0;';
      const nodesHtml = BUS_NODES.map(n => `
        <div id="bus-node-${n.id}" style="background:#020617;border:1px solid #334155;border-radius:8px;padding:9px 10px;min-height:76px;display:flex;flex-direction:column;justify-content:space-between;transition:all .2s;">
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;">
            <span>#${n.num} ${n.title}</span>
            <span id="bus-rail-${n.id}">idle</span>
          </div>
          <div id="bus-verdict-${n.id}" style="font-size:11px;font-weight:700;color:#64748b;margin:4px 0;word-break:break-all;">${n.sub}</div>
          <div id="bus-meta-${n.id}" style="font-size:10px;color:#64748b;">—</div>
        </div>
      `).join('');

      sec.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
          <div>
            <div style="font-size:11px;letter-spacing:0.08em;color:#94a3b8;">5-HOP SUBAGENT BUS · ORTHOGONAL SEVERITY × CONFORMAL ACTION GATE</div>
            <div style="font-size:13px;margin-top:3px;color:#cbd5e1;">
              Path: <strong id="bus-path-label" style="color:#38bdf8;">awaiting_stimulus</strong>
              · Decision: <strong id="bus-decision-label">IDLE</strong>
              · Tokens: <span id="bus-tokens-label">0</span>
              · Receipt SHA-256: <span id="bus-sha-label" style="color:#94a3b8;">—</span>
            </div>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:8px;">
            <span id="bus-sev-badge" style="padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;background:#1e293b;color:#cbd5e1;border:1px solid #334155;">INCIDENT: NONE</span>
            <span id="bus-zone-badge" style="padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;background:#065f46;color:#ecfdf5;border:1px solid #10b981;">ACTION GATE: IDLE</span>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:8px;margin-bottom:10px;">
          ${nodesHtml}
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          <button onclick="triggerSandboxBus('noise')" style="background:#1e293b;color:#94a3b8;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🔇 1. Thalamus Noise</button>
          <button onclick="triggerSandboxBus('habit_evening')" style="background:#1e293b;color:#34d399;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">⚡ 2. Cerebellum Habit (0 tok)</button>
          <button onclick="triggerSandboxBus('pfc_novel')" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🧠 3. PFC Synthesis</button>
          <button onclick="triggerSandboxBus('crisis_plumbing')" style="background:#1e293b;color:#fbbf24;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🚨 4. Crisis Recovery (CRIT × GREEN)</button>
          <button onclick="triggerSandboxBus('rogue_upsell_veto')" style="background:#1e293b;color:#f87171;border:1px solid #334155;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px;">🛡️ 5. Rogue Upsell (CRIT × RED VETO)</button>
        </div>
      `;
      document.getElementById('view-live').appendChild(sec);
    }

    function updateSubAgentBusPanel(bus) {
        if (!bus) return;
      document.getElementById('bus-path-label').textContent = bus.selected_path || '—';
      document.getElementById('bus-decision-label').textContent = bus.decision || '—';
      document.getElementById('bus-tokens-label').textContent = String(bus.total_tokens_used ?? 0);
      const sha = String(bus.bus_receipt_sha256 || '');
      document.getElementById('bus-sha-label').textContent = sha ? `${sha.slice(0, 10)}…${sha.slice(-6)}` : '—';

      const sev = SEV_STYLES[bus.incident_severity] || SEV_STYLES.none;
      const sevEl = document.getElementById('bus-sev-badge');
      sevEl.textContent = sev.text;
      sevEl.style.background = sev.bg;
      sevEl.style.color = sev.fg;
      sevEl.style.borderColor = sev.border;

      const zKey = bus.action_conformal_zone || bus.risk_zone || 'green';
      const zn = ZONE_STYLES[zKey] || ZONE_STYLES.green;
      const znEl = document.getElementById('bus-zone-badge');
      znEl.textContent = zn.text;
      znEl.style.background = zn.bg;
      znEl.style.color = zn.fg;
      znEl.style.borderColor = zn.border;

      const byAgent = {};
      (bus.hops || []).forEach(h => { byAgent[h.agent] = h; });
      BUS_NODES.forEach(n => {
        const card = document.getElementById(`bus-node-${n.id}`);
        const rail = document.getElementById(`bus-rail-${n.id}`);
        const verd = document.getElementById(`bus-verdict-${n.id}`);
        const meta = document.getElementById(`bus-meta-${n.id}`);
        const h = byAgent[n.id];
        if (h) {
          const isVeto = String(h.verdict).includes('RED_VETO');
          card.style.borderColor = isVeto ? '#ef4444' : '#10b981';
          card.style.opacity = '1';
          rail.textContent = h.rail_used;
          verd.textContent = h.verdict;
          verd.style.color = isVeto ? '#fca5a5' : '#e2e8f0';
          meta.textContent = `${Number(h.latency_ms).toFixed(2)}ms · ΔV=${Number(h.voltage_spent).toFixed(3)} · ${h.step_sha256.slice(0, 8)}`;
        } else {
          card.style.borderColor = '#334155';
          card.style.opacity = '0.55';
          rail.textContent = 'bypassed';
          verd.textContent = n.id === 'prefrontal_cortex' ? 'BYPASSED (0 TOK)' : 'SKIPPED';
          verd.style.color = '#64748b';
          meta.textContent = '0.00ms · ΔV=0.000';
        }
      });
    }

    async function triggerSandboxBus(preset) {
      if (typeof activeScope !== 'undefined' && activeScope !== 'demo:sandbox' && typeof switchScope === 'function') {
        switchScope('demo:sandbox');
      }
      const t0 = performance.now();
      const res = await fetch('/neuro-studio/api/sandbox-bus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scope_id: 'demo:sandbox', preset }),
      });
      if (res.ok) {
        const out = await res.json();
        if (out.snapshot) renderSnapshotUI(out.snapshot, performance.now() - t0);
      }
    }


    function renderSnapshotUI(snap, rttMs) {
      latestSnapshot = snap;
      computeNodeLayout(document.getElementById('canvas-wrap').clientWidth, document.getElementById('canvas-wrap').clientHeight);

      document.getElementById('conn-badge').textContent = `ONLINE · v${snap.version || '1.2.0'}`;
      document.getElementById('conn-badge').className = 'mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40';
      document.getElementById('kpi-seq').textContent = String(snap.pulse_seq || 0);
      if (rttMs !== undefined) document.getElementById('kpi-rtt').textContent = `${rttMs.toFixed(0)}@@{milliseconds}`;
      document.getElementById('active-scope-label').textContent = `scope: ${snap.scope_id} (PII Redacted: ${snap.pii_redacted ? '@@{redacted_yes}' : '—'})`;
      document.getElementById('quiet-badge').textContent = snap.is_quiet_hours ? '@@{quiet_hours_gaba}' : '@@{day_mode}';

      const prevSeq = lastSeenPulseSeq[snap.scope_id];
      if (prevSeq !== null && snap.pulse_seq > prevSeq) {
        const fresh = (snap.last_packets || []).filter((p) => Number(p.seq) > prevSeq);
        if (fresh.length > 0) {
          spawnParticlesFromPackets(fresh);
          showToast(`@@{pulse_number}${snap.pulse_seq}@@{synaptic_packets}${fresh.length}@@{packet_count_suffix}`);
        }
      }
      lastSeenPulseSeq[snap.scope_id] = snap.pulse_seq;

      const nt = snap.neurotransmitters || {};
      pushChartPoint(nt, snap.pulse_seq || 0);
      document.getElementById('nt-bars').innerHTML = NT_META.map((m) => {
        const val = Number(nt[m.key] || 0);
        return `<div>
          <div class="flex justify-between mb-1"><span class="text-slate-300">${m.name}</span><span class="mono font-semibold" style="color:${m.color}">${val.toFixed(3)}</span></div>
          <div class="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden"><div class="h-full rounded-full transition-all duration-300" style="width:${(val * 100).toFixed(1)}%;background:${m.color}"></div></div>
        </div>`;
      }).join('');

      const emo = snap.fast_emotions || {};
      const emoEntries = Object.entries(emo);
      {
        const emoGrid = document.getElementById('fast-emotions-grid');
        emoGrid.textContent = '';
        if (!emoEntries.length) {
          emoGrid.appendChild(el('div', 'col-span-2 text-slate-500', '@@{waiting_for_emotion_data}'));
        }
        for (const [k, v] of emoEntries) {
          const cell = el('div', 'rounded-lg bg-slate-900/80 border border-slate-800 px-2.5 py-1.5 flex justify-between');
          cell.appendChild(el('span', 'text-slate-400', k));
          cell.appendChild(el('span', 'mono text-sky-300 font-semibold', Number(v).toFixed(2)));
          emoGrid.appendChild(cell);
        }
      }

      const sel = (snap.neurons || []).find((n) => n.neuron_id === selectedNodeId) || (snap.neurons || [])[0];
      if (sel) {
        document.getElementById('insp-title').textContent = sel.neuron_id;
        document.getElementById('insp-meta').textContent = `V = ${Number(sel.potential).toFixed(3)} / θ_eff = ${Number(sel.effective_threshold).toFixed(3)} · ${sel.in_refractory ? '@@{refractory_for}' + sel.refractory_remaining_s + '@@{seconds}' : '@@{neuron_ready}'}`;
      }

      const pkts = (snap.last_packets || []).slice().reverse().filter((p) => activeFilter === 'ALL' || p.outcome === activeFilter);
      const badgeMap = {
        FIRED: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
        INHIBITED: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
        REFRACTORY_BLOCKED: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
        SUBTHRESHOLD: 'bg-slate-800 text-slate-400 border-slate-700',
      };
      {
        const pktBody = document.getElementById('packet-tbody');
        pktBody.textContent = '';
        if (!pkts.length) {
          const tr0 = el('tr');
          const td0 = el('td', 'py-6 text-center text-slate-500', '@@{no_packets_in_this_view_yet}');
          td0.colSpan = 7;
          tr0.appendChild(td0);
          pktBody.appendChild(tr0);
        }
        for (const p of pkts) {
          const tr = el('tr', 'hover:bg-slate-900/60');
          tr.appendChild(el('td', 'py-2 px-3 text-slate-400', `#${p.seq} · H${p.hop}`));
          const tdEdge = el('td', 'py-2 px-3 text-slate-200');
          tdEdge.append(String(p.source_id), ' → ', el('span', 'text-sky-300', p.target_id));
          tr.appendChild(tdEdge);
          tr.appendChild(el('td', `py-2 px-3 ${p.weight < 0 ? 'text-rose-400' : 'text-sky-300'}`, `${p.weight > 0 ? '+' : ''}${Number(p.weight).toFixed(2)}`));
          tr.appendChild(el('td', 'py-2 px-3', `${p.current > 0 ? '+' : ''}${Number(p.current).toFixed(3)}`));
          tr.appendChild(el('td', 'py-2 px-3 text-slate-300', `${Number(p.v_before).toFixed(2)} → ${Number(p.v_after).toFixed(2)} (${Number(p.eff_threshold).toFixed(2)})`));
          tr.appendChild(el('td', 'py-2 px-3 text-purple-300', Number(p.eligibility).toFixed(2)));
          const tdOut = el('td', 'py-2 px-3');
          tdOut.appendChild(el('span', `px-2 py-0.5 rounded-md border text-[10px] ${badgeMap[p.outcome] || badgeMap.SUBTHRESHOLD}`, p.outcome));
          tr.appendChild(tdOut);
          pktBody.appendChild(tr);
        }
      }

      {
        const mxBody = document.getElementById('matrix-tbody');
        mxBody.textContent = '';
        for (const s of (snap.synapses || [])) {
          const tr = el('tr');
          tr.appendChild(el('td', 'py-2 px-3 text-slate-200', s.edge));
          tr.appendChild(el('td', `py-2 px-3 ${s.weight < 0 ? 'text-rose-400' : 'text-sky-300'}`, `${s.weight > 0 ? '+' : ''}${Number(s.weight).toFixed(4)}`));
          tr.appendChild(el('td', 'py-2 px-3 text-slate-400', Number(s.plasticity).toFixed(2)));
          tr.appendChild(el('td', 'py-2 px-3 text-purple-300', Number(s.eligibility_trace).toFixed(4)));
          mxBody.appendChild(tr);
        }
      }

      const modes = Object.entries(snap.slow_modes || {});
      {
        const modeList = document.getElementById('slow-modes-list');
        modeList.textContent = '';
        for (const [name, m] of modes) {
          const card = el('div', 'rounded-xl bg-slate-900/80 border border-slate-800 p-2.5');
          const head = el('div', 'flex justify-between mb-1');
          head.appendChild(el('span', 'font-medium text-slate-200', name));
          const valWrap = el('span', 'mono text-sky-300', `${Number(m.amplitude).toFixed(3)} `);
          valWrap.appendChild(el('span', 'text-slate-500', `(base ${Number(m.baseline).toFixed(2)})`));
          head.appendChild(valWrap);
          card.appendChild(head);
          const barWrap = el('div', 'h-1.5 w-full rounded-full bg-slate-800 overflow-hidden');
          const bar = el('div', 'h-full bg-sky-400 rounded-full');
          bar.style.width = `${clamp(Number(m.amplitude) * 100, 0, 100).toFixed(1)}%`;
          barWrap.appendChild(bar);
          card.appendChild(barWrap);
          modeList.appendChild(card);
        }
      }

      if (snap.homeostasis) updateHomeostasisPanel(snap.homeostasis);
      updateSubAgentBusPanel(snap.last_subagent_bus);
      renderDrydockUI(snap);
    }

    const DD_CAT_LABELS = {
      Neural_Stability: '@@{neural_stability_stability_and_stress_response}',
      Inhibitory_Shield: '@@{inhibitory_shield_gaba_inhibition_0_95}',
      Modulator_Balance: '@@{modulator_balance_balance_of_5_neurotransmitters}',
      Synaptic_Plasticity: '@@{synaptic_plasticity_hebbian_plasticity_e_t}',
    };

    // Localize only the displayed reason. The original snapshot and receipts stay intact.
    function meritReason(reason) {
      const detail = String(reason.detail);
      if (document.documentElement.lang === 'ru') return detail;
      switch (reason.code) {
        case 'gaba_shield_broken': return 'The GABA inhibitory synapse needs attention.';
        case 'cold_circuit': return 'The circuit has not received a pulse yet (pulse_seq=0).';
        case 'urgent_escalation_active': return 'Urgent escalation is active. This conflict needs attention.';
        case 'synaptic_homeostasis_ok': return 'GABA inhibition (−0.95) is intact. All pulses were processed.';
        case 'hebbian_trace_armed': {
          const count = detail.match(/[0-9]+$/);
          return count ? `Active eligibility traces: ${count[0]}` : 'Eligibility traces are active.';
        }
        default: return detail;
      }
    }

    function renderDrydockUI(snap) {
      const dd = snap.drydock;
      if (!dd || !dd.readiness || !dd.merit) return;
      const rd = dd.readiness;
      const mr = dd.merit;
      const tot = Number(rd.total ?? 10).toFixed(1);
      const isGated = Boolean(rd.gated);
      const meritUp = String(mr.conclusion || 'undetermined').toUpperCase();

      const kpiScore = document.getElementById('kpi-drydock-score');
      kpiScore.textContent = `${tot}/10${isGated ? ' [GATE]' : ''}`;
      kpiScore.className = isGated ? 'text-rose-400' : 'text-emerald-300';

      const kpiMerit = document.getElementById('kpi-drydock-merit');
      kpiMerit.textContent = meritUp;
      kpiMerit.className = meritUp === 'OWED' ? 'text-rose-400' : (meritUp === 'DELIVERED' ? 'text-emerald-300' : 'text-amber-300');

      const kpiSha = document.getElementById('kpi-drydock-sha');
      kpiSha.textContent = dd.chain_verified ? 'VERIFIED (4/4)' : 'TAMPERED!';
      kpiSha.className = dd.chain_verified ? 'text-emerald-400' : 'text-rose-400';

      document.getElementById('dd-total-score').textContent = tot;
      document.getElementById('dd-total-score').className = `mono text-3xl font-bold ${isGated ? 'text-rose-400' : 'text-emerald-300'}`;

      const gatePill = document.getElementById('dd-gate-pill');
      gatePill.textContent = isGated ? 'GATED ×0.69 ≤ 6.9' : '@@{ungated_normal}';
      gatePill.className = `mono text-[11px] px-2.5 py-0.5 rounded-full border ${isGated ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'}`;

      const counted = rd.counted || [];
      const unexam = rd.unexamined || [];
      document.getElementById('dd-mean-note').textContent = `mean_ungated = ${Number(rd.mean_ungated ?? 10).toFixed(2)}@@{examined}${counted.length}/4${unexam.length ? ' · unexamined: ' + unexam.join(', ') : ''}`;

      const meritStyles = {
        OWED: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
        DELIVERED: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
        UNDETERMINED: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
      };
      const mPill = document.getElementById('dd-merit-pill');
      mPill.textContent = meritUp;
      mPill.className = `mono text-sm px-3 py-1 rounded-xl border font-bold ${meritStyles[meritUp] || meritStyles.UNDETERMINED}`;

      const cats = rd.categories || {};
      {
        const catList = document.getElementById('dd-categories-list');
        catList.textContent = '';
        for (const ck of Object.keys(DD_CAT_LABELS)) {
          const isUnex = unexam.includes(ck);
          const val = Number(cats[ck] ?? 10);
          const barColor = isUnex ? '#64748b' : (val < 7.0 ? '#fb7185' : '#34d399');
          const card = el('div', 'rounded-xl bg-slate-900/80 border border-slate-800 p-2.5');
          const head = el('div', 'flex items-center justify-between gap-2 mb-1');
          head.appendChild(el('span', 'text-slate-200 font-medium', DD_CAT_LABELS[ck]));
          const badge = el('span', 'mono font-semibold', isUnex ? '@@{unexamined_excluded_from_score}' : val.toFixed(1) + ' / 10');
          badge.style.color = barColor;
          head.appendChild(badge);
          card.appendChild(head);
          const barWrap = el('div', 'h-1.5 w-full rounded-full bg-slate-800 overflow-hidden');
          const bar = el('div', 'h-full rounded-full transition-all duration-300');
          bar.style.width = (isUnex ? 100 : clamp(val * 10, 0, 100)) + '%';
          bar.style.background = barColor;
          bar.style.opacity = isUnex ? 0.28 : 1;
          barWrap.appendChild(bar);
          card.appendChild(barWrap);
          catList.appendChild(card);
        }
      }

      {
        const reasonList = document.getElementById('dd-merit-reasons');
        reasonList.textContent = '';
        for (const r of (mr.reasons || [])) {
          const row = el('div', 'rounded-lg bg-slate-900/80 border border-slate-800 px-3 py-2 flex items-center justify-between gap-2');
          const left = el('span', 'text-slate-200');
          left.append(el('code', 'mono text-sky-300 mr-1.5', `[${r.code}]`), meritReason(r));
          row.appendChild(left);
          row.appendChild(el('span', `mono text-[10px] px-2 py-0.5 rounded border ${r.decisive ? 'bg-sky-500/20 text-sky-200 border-sky-400/40' : 'bg-slate-800 text-slate-400 border-slate-700'}`, r.decisive ? 'DECISIVE' : 'INFO'));
          reasonList.appendChild(row);
        }
      }

      const tasks = (dd.cognitive_chain && dd.cognitive_chain.tasks) ? dd.cognitive_chain.tasks : [];
      {
        const taskList = document.getElementById('dd-chain-tasks');
        taskList.textContent = '';
        tasks.forEach((t, idx) => {
          const card = el('div', 'rounded-xl bg-slate-900/85 border border-slate-800 p-2.5 space-y-1');
          const head = el('div', 'flex items-center justify-between');
          const title = el('span', 'font-semibold text-sky-300', `${idx + 1}. ${t.agent} `);
          title.appendChild(el('span', 'text-slate-400 font-normal', `· ${t.goal}`));
          head.appendChild(title);
          head.appendChild(el('span', 'px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/35 text-[10px]', `${t.status} (${t.reason})`));
          card.appendChild(head);
          const io = el('div', 'text-[11px] text-slate-400 break-all');
          io.append('in: ', el('span', 'text-slate-300', `${String(t.input_sha256).slice(0, 20)}…`), ' → out: ', el('span', 'text-emerald-300', `${String(t.output_sha256).slice(0, 20)}…`));
          card.appendChild(io);
          taskList.appendChild(card);
        });
      }
    }

    async function pollLiveScope() {
      if (pollInFlight) return;
      pollInFlight = true;
      const t0 = performance.now();
      try {
        const keyInput = document.getElementById('identity-api-key');
        const liveKey = keyInput ? keyInput.value.trim() : '';
        const liveHeaders = liveKey ? { 'X-API-Key': liveKey } : {};
        const res = await fetch(`/neuro-studio/api/live/${encodeURIComponent(activeScope)}`, { cache: 'no-store', headers: liveHeaders });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        renderSnapshotUI(data, performance.now() - t0);
      } catch (err) {
        document.getElementById('conn-badge').textContent = 'RECONNECTING...';
        document.getElementById('conn-badge').className = 'mono text-[11px] px-2.5 py-0.5 rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/40';
      } finally {
        pollInFlight = false;
      }
    }

    function switchScope(scope) {
      activeScope = scope;
      const isLive = scope !== 'demo:sandbox';
      document.getElementById('btn-scope-live').className = `px-3 py-1.5 rounded-lg text-xs font-semibold border border-transparent transition ${isLive ? 'scope-active' : 'text-slate-300 hover:text-white'}`;
      document.getElementById('btn-scope-sandbox').className = `px-3 py-1.5 rounded-lg text-xs font-semibold border border-transparent transition ${!isLive ? 'scope-active' : 'text-slate-300 hover:text-white'}`;
      document.getElementById('mode-pill').textContent = isLive ? 'TENANT LIVE' : 'CLOUD SANDBOX';
      document.getElementById('narration-text').textContent = isLive
        ? `@@{connected_to_an_isolated_scope}${scope}@@{live_signals_are_shown_without_message}`
        : '@@{the_cloud_sandbox_demo_sandbox_is}';
      pollLiveScope();
    }

    async function runCloudSandboxAction(action, stimuli, rewardSignal, label) {
      if (activeScope !== 'demo:sandbox') switchScope('demo:sandbox');
      const t0 = performance.now();
      const res = await fetch('/neuro-studio/api/sandbox-pulse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scope_id: 'demo:sandbox', action, stimuli: stimuli || {}, reward_signal: rewardSignal ?? 0.8 }),
      });
      const data = await res.json();
      const rtt = performance.now() - t0;
      if (data.engine_latency_ms !== undefined) {
        document.getElementById('kpi-engine-ms').textContent = `${Number(data.engine_latency_ms).toFixed(2)}@@{milliseconds}`;
      }
      if (data.pulse && Array.isArray(data.pulse.packet_trace)) {
        lastSeenPulseSeq['demo:sandbox'] = data.snapshot.pulse_seq;
        spawnParticlesFromPackets(data.pulse.packet_trace);
        const gates = data.pulse.opened_motor_gates || [];
        document.getElementById('gate-verdict-badge').textContent = gates.length ? `@@{open}${gates.join(', ')}` : '@@{below_threshold_0_llm}';
      }
      if (data.snapshot) renderSnapshotUI(data.snapshot, rtt);
      if (label) document.getElementById('narration-text').textContent = label;
      return data;
    }

    async function runOnlineTestSuite() {
      const grid = document.getElementById('tests-grid');
      const badge = document.getElementById('tests-summary-badge');
      badge.textContent = '@@{running_on_server}';
      const results = [];

      async function check(name, desc, fn) {
        const t0 = performance.now();
        try {
          const detail = await fn();
          results.push({ name, desc, ok: true, ms: (performance.now() - t0).toFixed(1), detail });
        } catch (e) {
          results.push({ name, desc, ok: false, ms: (performance.now() - t0).toFixed(1), detail: String(e.message || e) });
        }
      }

      await check('@@{label_1_cloud_sandbox_availability_demo_sandbox}', '@@{get_neuro_studio_api_live_demo}', async () => {
        const r = await fetch('/neuro-studio/api/live/demo:sandbox');
        const d = await r.json();
        if (d.status !== 'online' || !Array.isArray(d.neurons) || d.neurons.length < 9) throw new Error('@@{unexpected_node_schema}');
        return `@@{label_9_neurons_online_pulse_seq}${d.pulse_seq}`;
      });

      await check('@@{label_2_personal_data_check_for_public}', '@@{the_snapshot_contains_numeric_readings_and}', async () => {
        const r = await fetch('/neuro-studio/api/live/demo:sandbox');
        const txt = await r.text();
        const d = JSON.parse(txt);
        if (!d.pii_redacted || txt.includes('last_reflection') || txt.includes('source_quote')) throw new Error('@@{found_a_message_text_field}');
        return '@@{no_message_text_found}';
      });

      await check('@@{label_3_write_protection_for_the_default}', '@@{post_neuro_studio_api_sandbox_pulse}', async () => {
        const r = await fetch('/neuro-studio/api/sandbox-pulse', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ scope_id: 'default', action: 'pulse', stimuli: { sensor_warmth: 0.5 } }),
        });
        if (r.status !== 401 && r.status !== 403) throw new Error(`@@{expected_http_401_or_403_received}${r.status}`);
        return `HTTP ${r.status} (@@{write_blocked_without_x_api_key})`;
      });

      await check('@@{label_4_reset_the_demo_sandbox_environment}', '@@{reset_circuit_restores_the_initial_weights}', async () => {
        const d = await runCloudSandboxAction('reset', {}, 0, null);
        if (d.snapshot.pulse_seq !== 0) throw new Error('@@{pulse_seq_did_not_reset}');
        return `@@{reset_in}${d.engine_latency_ms}@@{milliseconds}`;
      });

      await check('@@{label_5_filter_weak_signals_without_using}', '@@{a_0_12_stimulus_should_leave}', async () => {
        const d = await runCloudSandboxAction('pulse', { sensor_curiosity: 0.12 }, 0, null);
        if ((d.pulse.opened_motor_gates || []).length !== 0) throw new Error('@@{a_gate_opened_unexpectedly}');
        return `requires_llm_cortex = ${d.pulse.requires_llm_cortex}`;
      });

      await check('@@{label_6_two_hop_curiosity_response_gate}', '@@{sensor_curiosity_inter_creative_spark_motor}', async () => {
        await runCloudSandboxAction('reset', {}, 0, null);
        const d = await runCloudSandboxAction('pulse', { sensor_curiosity: 0.95 }, 0, null);
        if (!(d.pulse.opened_motor_gates || []).includes('gate_creative_imagination')) throw new Error('@@{the_imagination_gate_stayed_closed}');
        return `@@{gate_opened_in}${d.engine_latency_ms}@@{ms_before_packet_count}${d.pulse.packet_trace.length}@@{packets}`;
      });

      await check('@@{label_7_block_repeated_signals_during_the}', '@@{an_immediate_repeat_should_open_no}', async () => {
        const d = await runCloudSandboxAction('pulse', { sensor_curiosity: 0.95 }, 0, null);
        const gatesOpen = (d.pulse.opened_motor_gates || []).length;
        const blockedPkt = (d.pulse.packet_trace || []).find((p) => p.outcome === 'REFRACTORY_BLOCKED');
        if (gatesOpen > 0 || !blockedPkt) throw new Error('@@{the_refractory_period_did_not_block}');
        return `@@{repeat_blocked_at}${blockedPkt.target_id} (H${blockedPkt.hop} · REFRACTORY_BLOCKED)`;
      });

      await check('@@{label_8_gaba_inhibition_during_conflict_0}', '@@{sensor_conflict_immediately_suppresses_gate_proactive}', async () => {
        await runCloudSandboxAction('reset', {}, 0, null);
        const d = await runCloudSandboxAction('pulse', { sensor_warmth: 0.92, sensor_silence_window: 0.85, sensor_conflict: 0.95 }, 0, null);
        if ((d.pulse.opened_motor_gates || []).includes('gate_proactive_outreach')) throw new Error('@@{outreach_was_not_blocked}');
        const inh = (d.pulse.packet_trace || []).some((p) => p.outcome === 'INHIBITED');
        if (!inh) throw new Error('@@{no_inhibited_packet_found}');
        return '@@{gate_proactive_outreach_suppressed_opened_gate}';
      });

      await check('@@{label_9_activate_the_eligibility_trace}', '@@{a_spike_sets_eligibility_trace_to}', async () => {
        await runCloudSandboxAction('reset', {}, 0, null);
        const d = await runCloudSandboxAction('pulse', { sensor_curiosity: 0.92 }, 0, null);
        const syn = d.snapshot.synapses.find((s) => s.edge === 'sensor_curiosity->inter_creative_spark');
        if (!syn || syn.eligibility_trace < 0.9) throw new Error('@@{no_eligibility_trace_recorded}');
        return `e(t) = ${syn.eligibility_trace}`;
      });

      await check('@@{label_10_three_factor_hebbian_learning_and}', '@@{sleep_should_strengthen_the_plastic_synapse}', async () => {
        const before = latestSnapshot.synapses.find((s) => s.edge === 'sensor_curiosity->inter_creative_spark').weight;
        const d = await runCloudSandboxAction('sleep', {}, 0.90, null);
        const after = d.snapshot.synapses.find((s) => s.edge === 'sensor_curiosity->inter_creative_spark').weight;
        const brake = d.snapshot.synapses.find((s) => s.edge === 'sensor_conflict->gate_proactive_outreach').weight;
        if (!(after > before) || Math.abs(brake - (-0.95)) > 1e-4) throw new Error('@@{unexpected_change_in_synaptic_weights}');
        return `w: ${before.toFixed(3)} → ${after.toFixed(3)}@@{inhibitory_weight}${brake}`;
      });

      await check('@@{label_11_drydock_weight_normalization}', '@@{a_reset_marks_synaptic_plasticity_as}', async () => {
        const d = await runCloudSandboxAction('reset', {}, 0, null);
        const dd = d.snapshot.drydock;
        if (!dd || !dd.readiness.unexamined.includes('Synaptic_Plasticity')) throw new Error('@@{synaptic_plasticity_was_counted_at_pulse}');
        if (dd.merit.conclusion !== 'undetermined') throw new Error(`@@{expected_undetermined_received}${dd.merit.conclusion}`);
        const rEval = await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode: 'readiness',
            examined_categories: ['Neural_Stability', 'Inhibitory_Shield'],
            signals: [{ signal_id: 's1', title: 'High load', severity: 'high', confidence: 1.0, category: 'Neural_Stability' }],
          }),
        });
        const ev = await rEval.json();
        if (ev.readiness.total !== 9.5) throw new Error(`@@{expected_9_5_after_excluding_unexamined}${ev.readiness.total}`);
        return `total=9.5 (unexamined=${ev.readiness.unexamined.join(',')}), Merit=undetermined`;
      });

      await check('@@{label_12_gate_scaling_and_severity_ordering}', '@@{a_conflict_caps_the_score_at}', async () => {
        const d = await runCloudSandboxAction('pulse', { sensor_conflict: 0.95, sensor_warmth: 0.85 }, -0.8, null);
        const dd = d.snapshot.drydock;
        if (!dd.readiness.gated || dd.readiness.total > 6.9 || dd.merit.conclusion !== 'owed') {
          throw new Error('@@{unexpected_gate_or_merit_verdict_during}');
        }
        const r1 = await (await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode: 'readiness',
            signals: [{ signal_id: 'c1', title: 'One crit', severity: 'critical', confidence: 0.90, category: 'Neural_Stability' }],
          }),
        })).json();
        const r3 = await (await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode: 'readiness',
            signals: [
              { signal_id: 'c1', title: 'Crit 1', severity: 'critical', confidence: 0.95, category: 'Neural_Stability' },
              { signal_id: 'c2', title: 'Crit 2', severity: 'critical', confidence: 0.95, category: 'Inhibitory_Shield' },
              { signal_id: 'c3', title: 'Crit 3', severity: 'critical', confidence: 0.95, category: 'Modulator_Balance' },
            ],
          }),
        })).json();
        if (!(r3.readiness.total < r1.readiness.total && r1.readiness.total <= 6.9)) {
          throw new Error(`@@{inconsistent_gate_scores}${r1.readiness.total} vs ${r3.readiness.total}`);
        }
        return `Live Gate=${dd.readiness.total}@@{owed_scores}${r1.readiness.total} > ${r3.readiness.total}`;
      });

      await check('@@{label_13_95_wilson_interval_and_bonferroni}', '@@{post_neuro_studio_api_drydock_eval}', async () => {
        const res = await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'stats', hits_a: 105, total_a: 144, hits_b: 51, total_b: 144, alpha: 0.05, comparisons: 3 }),
        });
        const st = await res.json();
        if (!st.significant || !(st.two_proportion_p < st.bonferroni_alpha)) throw new Error('@@{statistical_check_failed}');
        return `${st.wilson_a.label} · p=${st.two_proportion_p} < α=${st.bonferroni_alpha}`;
      });

      await check('@@{label_14_verify_the_four_step_sha}', '@@{the_server_should_accept_the_original}', async () => {
        const liveRes = await (await fetch('/neuro-studio/api/live/demo:sandbox')).json();
        const cleanChain = liveRes.drydock.chain_state;
        const okClean = await (await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'verify_chain', chain_state: cleanChain }),
        })).json();
        const forged = JSON.parse(JSON.stringify(cleanChain));
        forged.drydock_readiness.total = Number(forged.drydock_readiness.total) >= 9.9 ? 4.2 : 10.0;
        forged.verified = false;
        const okForged = await (await fetch('/neuro-studio/api/drydock-eval', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'verify_chain', chain_state: forged }),
        })).json();
        if (okClean.chain_verified !== true || okForged.chain_verified !== false) {
          throw new Error(`clean=${okClean.chain_verified}, forged=${okForged.chain_verified}`);
        }
        return '@@{original_verified_true_modified_copy_rejected}';
      });

      const passed = results.filter((r) => r.ok).length;
      badge.textContent = `${passed} / ${results.length} PASSED (CLOUD LIVE)`;
      badge.className = `mono text-xs px-3 py-1.5 rounded-xl font-semibold border ${passed === results.length ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' : 'bg-rose-500/20 text-rose-300 border-rose-500/40'}`;
      grid.textContent = '';
      for (const r of results) {
        const card = el('div', `rounded-xl p-3.5 border ${r.ok ? 'bg-slate-900/80 border-emerald-500/30' : 'bg-rose-950/30 border-rose-500/40'} space-y-1`);
        const head = el('div', 'flex items-center justify-between gap-2');
        head.appendChild(el('span', 'text-xs font-semibold text-white', r.name));
        head.appendChild(el('span', `mono text-[11px] px-2 py-0.5 rounded ${r.ok ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}`, `${r.ok ? 'PASS' : 'FAIL'} · ${r.ms}@@{milliseconds}`));
        card.appendChild(head);
        card.appendChild(el('p', 'text-[11px] text-slate-400', r.desc));
        card.appendChild(el('p', 'mono text-[11px] text-sky-300', r.detail));
        grid.appendChild(card);
      }
    }

    async function runDrydockStatsCalc() {
      const payload = {
        mode: 'stats',
        hits_a: Number(document.getElementById('dd-ha').value || 0),
        total_a: Number(document.getElementById('dd-na').value || 1),
        hits_b: Number(document.getElementById('dd-hb').value || 0),
        total_b: Number(document.getElementById('dd-nb').value || 1),
        comparisons: Number(document.getElementById('dd-m').value || 1),
        alpha: Number(document.getElementById('dd-alpha').value || 0.05),
      };
      const res = await fetch('/neuro-studio/api/drydock-eval', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const d = await res.json();
      if (!d.ok) return;
      {
        const statsOut = document.getElementById('dd-stats-output');
        statsOut.textContent = '';
        const mkCard = (label, valueCls, value, borderCls) => {
          const card = el('div', `rounded-xl bg-slate-900/85 border ${borderCls} p-3`);
          card.appendChild(el('div', 'text-slate-400 mb-1', label));
          card.appendChild(el('div', valueCls, value));
          return card;
        };
        statsOut.appendChild(mkCard('@@{cohort_a_95_wilson_ci}', 'text-emerald-300 font-semibold', d.wilson_a.label, 'border-slate-800'));
        statsOut.appendChild(mkCard('@@{cohort_b_95_wilson_ci}', 'text-sky-300 font-semibold', d.wilson_b.label, 'border-slate-800'));
        statsOut.appendChild(mkCard(
          '@@{two_sided_z_test_with_bonferroni}',
          `${d.significant ? 'text-emerald-300' : 'text-amber-300'} font-semibold`,
          `p = ${d.two_proportion_p} (${d.significant ? '@@{significant}' : '@@{not_significant}'}@@{alpha_level}${d.bonferroni_alpha})`,
          d.significant ? 'border-emerald-500/40' : 'border-amber-500/40',
        ));
      }
    }

    document.getElementById('btn-dd-calc-stats').addEventListener('click', runDrydockStatsCalc);

    document.getElementById('dd-btn-cold').addEventListener('click', () =>
      runCloudSandboxAction('reset', {}, 0, '@@{drydock_reset_the_sandbox_synaptic_plasticity}'));
    document.getElementById('dd-btn-norm').addEventListener('click', () =>
      runCloudSandboxAction('pulse', { sensor_curiosity: 0.92, sensor_warmth: 0.65 }, 0.85, '@@{drydock_processed_a_normal_pulse_and}'));
    document.getElementById('dd-btn-gate').addEventListener('click', () =>
      runCloudSandboxAction('pulse', { sensor_conflict: 0.95, sensor_warmth: 0.88 }, -0.85, '@@{drydock_scaled_the_score_by_0}'));

    document.getElementById('btn-dd-verify-clean').addEventListener('click', async () => {
      if (!latestSnapshot || !latestSnapshot.drydock) return;
      const r = await fetch('/neuro-studio/api/drydock-eval', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'verify_chain', chain_state: latestSnapshot.drydock.chain_state }),
      });
      const d = await r.json();
      const b = document.getElementById('dd-tamper-banner');
      b.className = 'rounded-xl px-3.5 py-2.5 text-xs mono bg-emerald-950/40 border border-emerald-500/40 text-emerald-200';
      b.textContent = `@@{verified}${d.engine_latency_ms}@@{ms_all_four_sha_256_receipts}${d.chain_verified})`;
    });

    document.getElementById('btn-dd-tamper-attack').addEventListener('click', async () => {
      if (!latestSnapshot || !latestSnapshot.drydock) return;
      const tampered = JSON.parse(JSON.stringify(latestSnapshot.drydock.chain_state));
      tampered.drydock_readiness.total = Number(tampered.drydock_readiness.total) >= 9.9 ? 4.2 : 10.0;
      tampered.neural_merit.conclusion = tampered.neural_merit.conclusion === 'owed' ? 'delivered' : 'owed';
      const r = await fetch('/neuro-studio/api/drydock-eval', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'verify_chain', chain_state: tampered }),
      });
      const d = await r.json();
      const b = document.getElementById('dd-tamper-banner');
      b.className = 'rounded-xl px-3.5 py-2.5 text-xs mono bg-amber-950/50 border border-amber-400/50 text-amber-200';
      b.textContent = `@@{modified_score_rejected}${d.engine_latency_ms}@@{ms_the_sha_256_check_detected}${d.chain_verified})`;
      showToast('@@{the_server_detected_the_modified_score}');
    });

    async function refreshIdentityGraph() {
      const key = document.getElementById('identity-api-key').value.trim();
      const headers = key ? { 'X-API-Key': key } : {};
      const st = document.getElementById('identity-status');
      try {
        const r = await fetch('/neuro-studio/api/identity', { headers });
        if (r.status === 401) {
          st.textContent = '@@{http_401_invalid_x_api_key}';
          st.className = 'mono text-xs text-rose-300 mt-2';
          document.getElementById('identity-operator').classList.add('hidden');
          return;
        }
        const d = await r.json();
        document.getElementById('idc-total').textContent = d.total_persons ?? 0;
        document.getElementById('idc-linked').textContent = d.linked_accounts_count ?? 0;
        document.getElementById('idc-active').textContent = d.active_persons_24h ?? 0;
        document.getElementById('idc-ttl').textContent = d.ttl_compactions_count ?? 0;
        if (d.mode === 'operator') {
          st.textContent = '@@{operator_mode_valid_x_api_key}';
          st.className = 'mono text-xs text-emerald-300 mt-2';
          document.getElementById('identity-operator').classList.remove('hidden');
          const personBody = document.getElementById('identity-persons');
          personBody.textContent = '';
          if (!(d.persons || []).length) {
            const tr0 = el('tr');
            const td0 = el('td', 'py-1.5 text-slate-500', '@@{no_people_found}');
            td0.colSpan = 5;
            tr0.appendChild(td0);
            personBody.appendChild(tr0);
          }
          for (const p of (d.persons || [])) {
            const tr = el('tr', 'border-b border-slate-800');
            tr.appendChild(el('td', 'py-1.5 mono', p.person_id));
            tr.appendChild(el('td', '', p.display_name || '—'));
            tr.appendChild(el('td', 'mono', (p.channels || []).join(', ') || '—'));
            tr.appendChild(el('td', 'mono', p.last_active_at || '—'));
            tr.appendChild(el('td', 'mono', p.authority_trust));
            personBody.appendChild(tr);
          }
          const oplogBody = document.getElementById('identity-oplog');
          oplogBody.textContent = '';
          if (!(d.op_log || []).length) {
            const tr0 = el('tr');
            const td0 = el('td', 'py-1.5 text-slate-500', '@@{no_log_entries}');
            td0.colSpan = 3;
            tr0.appendChild(td0);
            oplogBody.appendChild(tr0);
          }
          for (const o of (d.op_log || [])) {
            const tr = el('tr', 'border-b border-slate-800');
            tr.appendChild(el('td', 'py-1.5 mono', o.person_id));
            tr.appendChild(el('td', 'mono', o.op));
            tr.appendChild(el('td', 'mono', o.created_at));
            oplogBody.appendChild(tr);
          }
        } else {
          st.textContent = '@@{public_mode_anonymous_counts_only}';
          st.className = 'mono text-xs text-sky-300 mt-2';
          document.getElementById('identity-operator').classList.add('hidden');
        }
      } catch (e) {
        st.textContent = '@@{request_failed_see_the_console_for}';
        st.className = 'mono text-xs text-rose-300 mt-2';
      }
    }
    document.getElementById('btn-identity-refresh').addEventListener('click', refreshIdentityGraph);

    // Wire UI tabs & buttons
    ['live', 'drydock', 'tests', 'matrix', 'identity'].forEach((tab) => {
      document.getElementById(`tab-btn-${tab}`).addEventListener('click', () => {
        ['live', 'drydock', 'tests', 'matrix', 'identity'].forEach((t) => {
          document.getElementById(`view-${t}`).classList.toggle('hidden', t !== tab);
          document.getElementById(`tab-btn-${t}`).classList.toggle('tab-active', t === tab);
        });
        if (tab === 'live') resizeCanvas();
        if (tab === 'drydock') runDrydockStatsCalc();
      });
    });

    document.getElementById('btn-scope-live').addEventListener('click', () => {
      studioApiKey = (document.getElementById('studio-api-key')?.value || '').trim();
      const targetSc = (document.getElementById('studio-custom-scope')?.value || 'vip:guest_42').trim() || 'vip:guest_42';
      if (!studioApiKey && targetSc !== 'demo:sandbox') {
        showToast('@@{enter_your_x_api_key_be}');
        return;
      }
      switchScope(targetSc);
    });
    document.getElementById('btn-scope-sandbox').addEventListener('click', () => switchScope('demo:sandbox'));

    document.getElementById('sc-warm').addEventListener('click', () =>
      runCloudSandboxAction('pulse', { sensor_warmth: 0.90, sensor_silence_window: 0.72 }, 0.8, '@@{scenario_1_warmth_and_a_quiet}'));
    document.getElementById('sc-creative').addEventListener('click', () =>
      runCloudSandboxAction('pulse', { sensor_curiosity: 0.94, sensor_warmth: 0.55 }, 0.8, '@@{scenario_2_curiosity_activates_creative_spark}'));
    document.getElementById('sc-conflict').addEventListener('click', () =>
      runCloudSandboxAction('pulse', { sensor_warmth: 0.90, sensor_silence_window: 0.80, sensor_conflict: 0.95 }, -0.8, '@@{scenario_3_gaba_inhibition_0_95}'));
    document.getElementById('sc-sleep').addEventListener('click', () =>
      runCloudSandboxAction('sleep', {}, 0.85, '@@{scenario_4_overnight_hebbian_learning_strengthened}'));
    document.getElementById('sc-reset').addEventListener('click', () =>
      runCloudSandboxAction('reset', {}, 0, '@@{the_demo_sandbox_weights_have_been}'));

    document.getElementById('btn-fire-selected').addEventListener('click', () => {
      const stim = {};
      stim[selectedNodeId] = 0.90;
      runCloudSandboxAction('pulse', stim, 0.75, `@@{sent_a_0_90_test_pulse}${selectedNodeId}@@{in_the_cloud_sandbox}`);
    });

    brainCanvas.addEventListener('click', (ev) => {
      const rect = brainCanvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      Object.entries(nodePositions).forEach(([nid, pos]) => {
        if (Math.hypot(x - pos.x, y - pos.y) <= 28) {
          selectedNodeId = nid;
          if (latestSnapshot) renderSnapshotUI(latestSnapshot);
        }
      });
    });

    document.querySelectorAll('.pkt-filter').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeFilter = btn.getAttribute('data-filter') || 'ALL';
        document.querySelectorAll('.pkt-filter').forEach((b) => {
          const on = b === btn;
          b.className = `pkt-filter px-2.5 py-1 rounded-lg text-xs border ${on ? 'border-sky-400/50 bg-sky-500/20 text-sky-200' : 'border-slate-700 bg-slate-800/70 text-slate-300'}`;
        });
        if (latestSnapshot) renderSnapshotUI(latestSnapshot);
      });
    });

    document.getElementById('btn-export-log').addEventListener('click', async () => {
      if (!latestSnapshot) return;
      await navigator.clipboard.writeText(JSON.stringify(latestSnapshot, null, 2));
      showToast('@@{copied_the_neuro_studio_snapshot_as}');
    });

    document.getElementById('btn-rerun-tests').addEventListener('click', runOnlineTestSuite);

    window.addEventListener('resize', resizeCanvas);
    mountHomeostasisPanel();
    mountSubAgentBusPanel();
    initChart();
    resizeCanvas();
    requestAnimationFrame(drawConnectome);
    pollLiveScope();
    setInterval(pollLiveScope, 1200);
  </script>
</body>
</html>
""")

# Render both pages once. No request parameters are substituted into markup or scripts.
NEURO_STUDIO_HTML = _PAGE.substitute({name: pair[0] for name, pair in _LABELS.items()})
NEURO_STUDIO_HTML_RU = _PAGE.substitute({name: pair[1] for name, pair in _LABELS.items()})
