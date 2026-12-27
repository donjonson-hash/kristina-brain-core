"""Self-contained snapshot for the local monitor. No server or external resources."""

from collections.abc import Callable
from datetime import datetime
from html import escape
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

from ..emotions import FAST_STATE_KEYS

_LABELS = {
    "energy": "Энергия",
    "happiness": "Радость",
    "curiosity": "Любопытство",
    "anxiety": "Тревога",
    "loneliness": "Одиночество",
    "creativity": "Творчество",
    "irritation": "Раздражение",
    "tired": "Усталость",
    "calm": "Спокойствие",
    "curious": "Интерес",
    "none": "Нет",
    "idle": "Покой",
    "defer": "Отложено",
    "keep": "Без изменений",
    "selected": "Выбран",
    "unresolved": "Не определён",
    "ready": "Готово",
    "nod": "Кивок",
    "look-left": "Взгляд влево",
    "partial": "Неполная выборка",
    "error": "Ошибка поиска",
    "short_term": "краткосрочная память",
    "long_term": "долгосрочная память",
    "experience": "опыт и обучение",
    "pending": "открытое ожидание",
    "emotional": "эмоциональная значимость",
    "association": "ассоциация",
    "outcome": "результат действия",
    "intention": "намерение",
    "recent_activity": "после последнего события прошло мало времени",
    "already_considered": "ядро уже рассмотрело эти записи",
    "night": "ночной режим",
    "busy": "ядро занято",
    "no_match": "совпадений нет",
    "below_threshold": "оценка ниже порога",
    "missing_original": "оригинал недоступен",
    "changed_revision": "данные изменились",
    "search_error": "поиск прерван",
    "object_abstention": "объект не выбран",
    "novelty": "общая любознательность",
    "incomplete": "часть данных недоступна",
    "attention": "в фокусе внимания",
    "no_dialogue": "нет диалога",
    "wish": "Возникло желание узнать исход",
    "hold": "Интерес сохранён, решение отложено",
    "release": "Тема отпущена",
    "closed": "Оценка завершена",
    "no_recall": "нет подходящего воспоминания",
    "stale": "данные устарели",
    "unavailable": "основание недоступно",
    "resolved": "ожидание закрыто",
    "interest": "достаточный интерес",
    "uncertainty": "сохраняется неопределённость",
    "low_interest": "слабый интерес",
    "no_wish": "нет желания для рассмотрения",
    "fresh_wish": "желание только что возникло",
    "not_ready": "пока нет готовности",
    "worth_following": "есть основания вернуться к теме",
    "keep_wish": "решение можно отложить",
    "disengage": "решено не продолжать",
    "competing": "выбрана другая тема",
    "no_plan": "нет активного намерения",
    "fresh_plan": "намерение только что сформировано",
    "low_readiness": "готовность к поиску пока низкая",
    "cooldown": "пауза между проверками",
    "available": "исход ещё не подтверждён",
    "expired": "срок действия возможности истёк",
    "withdrawn": "намерение отозвано",
}

_SIGNIFICANCE_STATUS = {
    "idle": "Оценка не требуется",
    "attend": "Внутреннее внимание",
    "explore": "Исследование без опыта",
    "abstain": "Без выбора",
}

_SIGNIFICANCE_REASON = {
    "no_objects": "нет объектов для сравнения",
    "experience": "выбор опирается на прошлый опыт",
    "return_gain": "у одного предмета есть устойчивое преимущество перед остальными и паузой",
    "return_overlap": "диапазоны изменений пересекаются",
    "return_no_gain": "нет устойчивого преимущества перед паузой",
    "novelty": "общая любознательность",
    "tie": "равные оценки",
    "no_experience": "нет опыта с этими объектами",
    "low_readiness": "низкая готовность",
    "mixed": "противоречивый опыт",
    "avoid": "преобладает отрицательный опыт",
    "neutral": "нейтральный опыт",
}

_OPPORTUNITY_STATUS = {
    "idle": "Поиск не требуется",
    "wait": "Ожидание",
    "searched": "Локальная память проверена",
    "found": "Возможность найдена",
    "confirmed": "Наблюдение исхода сверено",
    "closed": "Поиск завершён",
}

_INTENTION_STATUS = {
    "intend": "Намерение сверить исход при появлении связанного наблюдения",
    "wish": "Желание сохраняется без намерения",
    "decline": "Отказ от формирования намерения",
    "closed": "Рассмотрение завершено",
}


def _label(value: str | None) -> str:
    return escape(_LABELS.get(value, value)) if value else "—"


def _synaptic(history: list[dict[str, Any]], local: Callable[[str], str]) -> str:
    """Show only the reference and selection metadata in the exported panel."""
    current = history[-1].get("synaptic")
    if not current:
        return ""
    status = "Источник выбран" if current["status"] == "selected" else _label(current["status"])
    latest = next((row for row in reversed(history) if (row.get("synaptic") or {}).get("selected")), None)
    if latest:
        item = latest["synaptic"]["selected"]
        agents = ", ".join(map(_label, item["agents"]))
        reasons = ", ".join(map(_label, item["reasons"]))
        score = f'{float(item["score"]):.3f}'.replace(".", ",")
        details = (
            f'<aside><small>Последний выбор · {local(latest["at"])}</small>'
            f'<p><b>{escape(item["source_id"])}</b> · {reasons} · оценка {score}</p>'
            f'<p>Агенты · {agents}</p></aside>'
        )
    else:
        details = "<p>В показанной истории выборов пока нет.</p>"
    return (
        '<section class="synaptic"><div class="line"><h2>Синаптические агенты</h2>'
        f'<small>{status} · {_label(current.get("reason"))} · Кандидатов — {int(current["candidates"])}</small>'
        f'</div>{details}</section>'
    )


def _impulse(last: dict[str, Any], local: Callable[[str], str]) -> str:
    """Keep the current state distinct from the tick that supplied the memory."""
    item = last.get("impulse")
    if not item:
        return ""
    origin = []
    if item.get("recalled_seq") is not None:
        origin.append(f'Извлечение на такте {int(item["recalled_seq"])}')
    if item.get("source_id"):
        origin.append(f'Источник {escape(item["source_id"])}')
    if item.get("expectation_id"):
        origin.append(f'Ожидание {escape(item["expectation_id"])}')
    evaluation = []
    if item.get("evaluated_at"):
        evaluation.append(f'Последняя оценка {local(item["evaluated_at"])}')
    if item.get("score") is not None:
        score = f'{float(item["score"]):.3f}'.replace(".", ",")
        evaluation.append(f"Баллы {score}")
    if item.get("evaluations") is not None:
        evaluation.append(f'Число оценок {int(item["evaluations"])}')
    detail = "".join(f'<p>{" · ".join(parts)}</p>' for parts in (origin, evaluation) if parts)
    return (
        '<section class="synaptic"><div class="line"><h2>От воспоминания к побуждению</h2>'
        f'<small>Такт {int(last["seq"])} · Внутренняя оценка</small></div>'
        f'<aside><p><b>{_label(item["status"])}</b> · {_label(item.get("reason"))}</p>{detail}</aside></section>'
    )


def _private_intention(last: dict[str, Any], local: Callable[[str], str]) -> str:
    """Display the private decision without exporting the plan or implying execution."""
    item = last.get("private_intention")
    if not item:
        return ""
    status = _INTENTION_STATUS.get(item["status"]) or _label(item["status"])
    origin = []
    if item.get("source_id"):
        origin.append(f'Источник {escape(item["source_id"])}')
    if item.get("expectation_id"):
        origin.append(f'Ожидание {escape(item["expectation_id"])}')
    times = []
    if item.get("wish_at"):
        times.append(f'Желание возникло {local(item["wish_at"])}')
    if item.get("decided_at"):
        times.append(f'Решение принято {local(item["decided_at"])}')
    if item.get("score") is not None:
        score = f'{float(item["score"]):.3f}'.replace(".", ",")
        origin.append(f"Баллы {score}")
    if item.get("evaluations") is not None:
        origin.append(f'Число оценок {int(item["evaluations"])}')
    detail = "".join(f'<p>{" · ".join(parts)}</p>' for parts in (times, origin) if parts)
    return (
        '<section class="synaptic"><div class="line"><h2>От желания к намерению</h2>'
        f'<small>Такт {int(last["seq"])} · Внутреннее решение без команды</small></div>'
        f'<aside><p><b>{status}</b> · {_label(item.get("reason"))}</p>{detail}</aside></section>'
    )


def _opportunity(last: dict[str, Any], local: Callable[[str], str]) -> str:
    """Separate available opportunities from verified observations of the outcome."""
    item = last.get("opportunity")
    if not item:
        return ""
    status = _OPPORTUNITY_STATUS.get(item["status"]) or _label(item["status"])
    details = [
        f"{label} {escape(item[key])}" for key, label in (
            ("source_id", "Источник"), ("expectation_id", "Ожидание"),
            ("candidate_id", "Возможность"), ("outcome_event_id", "Исход"),
        ) if item.get(key)
    ]
    search = []
    if item.get("searched_at"):
        search.append(f'Последний поиск {local(item["searched_at"])}')
    if item.get("next_check_at"):
        search.append(f'Следующая проверка {local(item["next_check_at"])}')
    if item.get("searches") is not None:
        search.append(f'Число поисков {int(item["searches"])}')
    if item.get("score") is not None:
        score = f'{float(item["score"]):.3f}'.replace(".", ",")
        search.append(f"Баллы {score}")
    detail = "".join(f'<p>{" · ".join(parts)}</p>' for parts in (search, details) if parts)
    return (
        '<section class="synaptic"><div class="line"><h2>Поиск возможности</h2>'
        f'<small>Такт {int(last["seq"])} · Локальная память</small></div>'
        f'<aside><p><b>{status}</b> · {_label(item.get("reason"))}</p>{detail}</aside></section>'
    )


def _significance(last: dict[str, Any]) -> str:
    """Export only the choice, object references and counts, never the observations."""
    item = last.get("significance")
    if not item:
        return ""
    status = _SIGNIFICANCE_STATUS.get(item["status"]) or _label(item["status"])
    reason = _SIGNIFICANCE_REASON.get(item["reason"]) or _label(item["reason"])
    event = f' · Событие {escape(item["event_id"])}' if item.get("event_id") else ""
    selected = f' · Объект {escape(item["selected"])}' if item.get("selected") else ""
    rows = []
    for candidate in item.get("candidates", []):
        score = f'{float(candidate["score"]):.3f}'.replace(".", ",")
        rows.append(
            f'<div class="metric"><b>{escape(candidate["object_id"])}</b>'
            f'<span>Оценка {score}</span><small>Исходы · положительных {int(candidate["positive"])}'
            f' · отрицательных {int(candidate["negative"])} · нейтральных {int(candidate["neutral"])}</small></div>'
        )
    return (
        '<section class="synaptic"><div class="line"><h2>Личная значимость</h2>'
        f'<small>Такт {int(last["seq"])}{event}</small></div>'
        f'<aside><b>{status}{selected}</b> · {reason}</aside>{"".join(rows)}'
        '<p>Этапы 04–06 отслеживают исход заданного ожидания. Сами по себе эти проверки '
        'не доказывают личную значимость объекта.</p></section>'
    )


def _return_choice(last: dict[str, Any]) -> str:
    """Display the projection used for private attention, without the underlying episodes."""
    item = last.get("significance")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Возврат к опыту</h2>'
    view = item.get("return_choice")
    revision = isinstance(view, dict) and view.get("method") == "leave_one_out"
    if revision or view is None:
        heading += "<h3>Пересмотр предпочтения</h3>"
    if view is None:
        return heading + "<p>Сравнение появится, когда одновременно доступны несколько предметов с сопоставимым опытом.</p></section>"
    unavailable = heading + "<p>Данные для сравнения неполны.</p></section>"
    if not isinstance(view, dict):
        return unavailable
    samples, turns, options = (view.get(k) for k in ("samples", "turns", "options"))
    baseline, cost = view.get("baseline"), view.get("cost")
    if (not revision or samples is not None) and (type(samples) is not int or samples < 1):
        return unavailable
    if (type(turns) is not int or turns < 1
            or not isinstance(options, list) or len(options) < 2
            or baseline is None or cost is None or type(baseline) not in (int, float)
            or type(cost) not in (int, float) or not 0 <= baseline <= 1 or not 0 <= cost <= 1):
        return unavailable
    rows = []
    for option in options:
        if not isinstance(option, dict):
            return unavailable
        name, low, high = (option.get(k) for k in ("object_id", "low", "high"))
        if (not isinstance(name, str) or low is None or high is None
                or type(low) not in (int, float) or type(high) not in (int, float)
                or not -1 <= low <= high <= 1):
            return unavailable
        bounds = _number(low, signed=True)
        if low != high:
            bounds = f"от {bounds} до {_number(high, signed=True)}"
        if revision:
            n, positive, negative, mean = (option.get(k) for k in ("samples", "positive", "negative", "mean"))
            if (type(n) is not int or n < 2 or (samples is not None and n != samples)
                    or type(positive) is not int or type(negative) is not int
                    or min(positive, negative) < 0 or positive + negative > n
                    or mean is None or type(mean) not in (int, float) or not low <= mean <= high):
                return unavailable
            rows.append(
                f'<div class="metric"><b>{escape(name)}</b><span>Среднее изменение {_number(mean, signed=True)}</span>'
                f'<span>Диапазон средних · {bounds}</span></div>'
                f'<small>Эпизодов — {n} · Повышение — {positive} · Снижение — {negative} · Без изменения — {n - positive - negative}</small>'
            )
        else:
            rows.append(f'<div class="metric"><b>{escape(name)}</b><span>{bounds}</span></div>')
    summary = f"Пар на предмет — {samples} · "
    if revision:
        summary = ""
        rows.append(
            "<p>Ядро по очереди исключает из расчёта среднего один эпизод. Все эпизоды остаются в памяти. "
            "Предмет попадает в фокус, если нижняя граница его диапазона выше нуля и верхних границ всех остальных. "
            "В других случаях сохраняется пауза.</p>"
        )
    selected = item.get("selected")
    result = f"В фокусе внимания · {escape(selected)}" if isinstance(selected, str) else "Пауза"
    return (
        f"{heading}<aside><b>{result}</b> · Только внутреннее внимание</aside>"
        f"<p>Прогноз изменения относительно паузы. Исходное значение — {_number(baseline)}. "
        f"Показатель равен произведению любопытства, энергии и (1 − тревога).</p>{''.join(rows)}"
        f"<small>{summary}Реплик за контакт — {turns} · Стоимость контакта — {_number(cost)}</small></section>"
    )


def _object_search(last: dict[str, Any]) -> str:
    """Report only the private search and its total debit. A recalled place is not a sighting."""
    item = last.get("object_search")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Поиск отсутствующего предмета</h2>'
    status, reason = item.get("status"), item.get("reason")
    if status == "idle":
        return heading + "<p>Сейчас нет задачи поиска в памяти.</p></section>"
    statuses = {
        "waiting": "Пауза", "planned": "Поиск запланирован", "abstain": "Решено воздержаться",
        "cancelled": "Поиск отменён", "searched": "Память проверена",
    }
    reasons = {
        "rest": "идёт период покоя", "night": "ночной режим", "busy": "ядро занято",
        "low_readiness": "готовность к поиску пока низкая", "pending": "ожидание следующей проверки",
        "preference": "опыт указывает на устойчивое предпочтение", "no_preference": "нет устойчивого предпочтения",
        "too_costly": "ожидаемый прирост не покрывает цену поиска", "insufficient_reserve": "недостаточно ресурса",
        "incomplete": "данные неполны", "scene_changed": "сцена изменилась", "expired": "срок поиска истёк",
        "unconfirmed": "прошлые осмотры не подтверждают место",
        "remembered_place": "в памяти есть подсказка о месте", "no_trace": "в памяти нет подсказки о месте",
    }
    if not isinstance(status, str) or status not in statuses or not isinstance(reason, str) or reason not in reasons:
        return heading + "<p>Данные поиска неполны.</p></section>"
    subject, place = item.get("subject"), item.get("place")
    detail = f"<p>Предмет · {escape(subject)}</p>" if isinstance(subject, str) else ""
    if status == "searched" and reason == "remembered_place" and isinstance(place, str):
        detail += f"<p>Место из памяти · {escape(place)}. Присутствие предмета там не подтверждено.</p>"
    metrics = []
    for key, label in (("gain", "Минимальный прирост готовности"), ("cost", "Цена по дефициту"),
                       ("spent", "Расход за весь поиск")):
        value = item.get(key)
        if value is not None and type(value) in (float, int) and (-1 if key == "gain" else 0) <= value <= 1:
            metrics.append(f"{label} {_number(value, signed=key == 'gain')}")
    if item.get("changed") is False:
        metrics.append("Без изменений на этом такте")
    summary = f'<small>{" · ".join(metrics)}</small>' if metrics else ""
    return (f"{heading}<aside><b>{statuses[status]}</b> · {reasons[reason]}</aside>"
            f"{detail}{summary}<p>Поиск только в локальной памяти.</p></section>")


def _spatial_history(item: Any) -> str:
    """Keep prior evidence separate from observations made during this search."""
    if not isinstance(item, dict):
        return ""
    original, preferred, reason, history = (item.get(k) for k in ("original", "preferred", "reason", "history"))
    if not isinstance(original, str) or not isinstance(history, list):
        return ""
    rows = [f"<p>Исходная подсказка · {escape(original)}</p>"]
    visits = []
    for visit in history:
        if not isinstance(visit, dict) or not isinstance(visit.get("place"), str) or not isinstance(visit.get("found"), bool):
            return ""
        result = "цель нашли" if visit["found"] else "цель не нашли"
        visits.append(f"<li>{escape(visit['place'])} · {result}</li>")
    if visits:
        rows.append(f"<b>Прошлые осмотры</b><ol>{''.join(visits)}</ol>")
    if reason == "unconfirmed" and preferred is None:
        rows.append("<p>Прошлые осмотры не дают оснований предпочесть одно место.</p>")
    elif reason in ("observed", "memory") and isinstance(preferred, str):
        basis = "по прошлой находке" if reason == "observed" else "по исходной подсказке"
        rows.append(f"<p>Предпочтение в начале поиска · {escape(preferred)} ({basis})</p>")
    else:
        return ""
    return "".join(rows)


def _observed_places(visits: list[Any]) -> list[str] | None:
    """Only a confirmed empty list is evidence of an empty location."""
    rows = []
    for visit in visits:
        if not isinstance(visit, dict):
            return None
        place, seen = visit.get("place"), visit.get("seen")
        if not isinstance(place, str) or not isinstance(seen, list) or not all(isinstance(v, str) for v in seen):
            return None
        contents = ", ".join(escape(v) for v in seen) if seen else "пусто"
        rows.append(f'<div class="metric"><b>{escape(place)}</b><span>{contents}</span></div>')
    return rows


def _inspection(last: dict[str, Any]) -> str:
    """Show committed observations only. Never render the room layout or internal source IDs."""
    item = last.get("inspection")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Проверка предположения</h2>'
    status = item.get("status")
    if status == "idle":
        return heading + "<p>Осмотр виртуальной комнаты пока не начат.</p></section>"
    statuses = {
        "waiting": "Пауза перед осмотром", "planned": "Осмотр запланирован",
        "miss": "В проверенном месте цели нет", "found": "Предмет обнаружен в виртуальной комнате",
        "exhausted": "Все доступные места проверены", "redirected": "Внимание переключилось",
        "stopped": "Поиск остановлен", "cancelled": "Проверка отменена",
    }
    visits = item.get("visits", [])
    unavailable = heading + "<p>Данные осмотра неполны.</p></section>"
    if not isinstance(status, str) or status not in statuses or not isinstance(visits, list):
        return unavailable
    subject, plan, focus = (item.get(k) for k in ("subject", "next_place", "focus"))
    rows = [f"<aside><b>{statuses[status]}</b> · Виртуальное пространство</aside>"]
    if isinstance(subject, str):
        rows.append(f"<p>Цель · {escape(subject)}</p>")
    spatial = _spatial_history(item.get("spatial"))
    if spatial:
        rows.append(spatial)
        if visits:
            rows.append("<b>Осмотры в текущем поиске</b>")
    observations = _observed_places(visits)
    if observations is None:
        return unavailable
    rows.extend(observations)
    if status in ("waiting", "planned", "miss") and isinstance(plan, str):
        rows.append(f"<p>Следующий осмотр · {escape(plan)}</p>")
    if status == "redirected" and isinstance(focus, str):
        rows.append(f"<p>Новый фокус · {escape(focus)}</p>")
    spent = item.get("spent")
    if spent is not None and type(spent) in (int, float) and 0 <= spent <= 1:
        rows.append(f"<small>Расход за все осмотры · {_number(spent)} · без затрат на поиск в памяти</small>")
    return heading + "".join(rows) + "</section>"


def _retry(last: dict[str, Any]) -> str:
    """Render the independent retry without mixing in the initial inspection or private layout."""
    item = last.get("retry")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Возвращение к поиску</h2>'
    status = item.get("status")
    if status == "idle":
        return heading + "<p>Отложенных поисков нет.</p></section>"
    statuses = {
        "pending": "Цель сохранена", "waiting": "Пауза перед повторным осмотром",
        "planned": "Повторный осмотр запланирован", "miss": "В этом месте предмет не найден",
        "found": "Повторный поиск завершился находкой", "released": "Поиск прекращён",
        "cancelled": "Повторный поиск отменён",
    }
    reasons = {
        "rest": "идёт период покоя", "busy": "ядро занято", "night": "ночной режим",
        "low_readiness": "готовность к поиску пока низкая", "insufficient_reserve": "недостаточно ресурса",
        "too_costly": "ожидаемая польза не покрывает затраты", "expired": "срок поиска истёк",
        "exhausted": "все доступные места проверены",
        "context_changed": "условия изменились", "pending": "ожидание следующего такта",
        "unverified_hint": "источник подсказки не подтверждён", "incomplete": "данные неполны",
        "scene_changed": "сцена изменилась", "no_preference": "нет устойчивого предпочтения",
        "competition": "сравнение с другими намерениями", "single_check": "израсходована одна попытка",
        "tie": "одинаковая оценка вариантов", "opportunity": "появилась возможность продолжить поиск",
    }
    visits = item.get("visits", [])
    observations = _observed_places(visits) if isinstance(visits, list) else None
    if not isinstance(status, str) or status not in statuses or observations is None:
        return heading + "<p>Данные повторного поиска неполны.</p></section>"
    reason = item.get("reason")
    detail = f" · {reasons[reason]}" if isinstance(reason, str) and reason in reasons else ""
    rows = [f"<aside><b>{statuses[status]}</b>{detail}</aside>"]
    subject, age, plan = (item.get(k) for k in ("subject", "age_minutes", "next_place"))
    if isinstance(subject, str):
        rows.append(f"<p>Цель · {escape(subject)}</p>")
    if age is not None and type(age) in (int, float) and age >= 0 and isfinite(age):
        rows.append(f"<p>С момента сохранения цели · {_number(age)} мин</p>")
    if observations:
        rows.append("<b>Повторные осмотры</b>")
        rows.extend(observations)
    if status in ("planned", "waiting", "miss") and isinstance(plan, str):
        rows.append(f"<p>Следующий осмотр · {escape(plan)}</p>")
    metrics = []
    for key, label in (("gain", "Ожидаемая польза"), ("cost", "Цена по дефициту"),
                       ("spent", "Расход на повторные осмотры")):
        value = item.get(key)
        if value is not None and type(value) in (float, int) and (-1 if key == "gain" else 0) <= value <= 1:
            metrics.append(f"{label} · {_number(value)}")
    if metrics:
        rows.append(f'<small>{" · ".join(metrics)}</small>')
    return heading + "".join(rows) + "</section>"


def _competition(last: dict[str, Any]) -> str:
    """Show the current comparison, keeping a tentative choice distinct from an executed one."""
    item = last.get("competition")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Конкуренция намерений</h2>'
    status = item.get("status")
    if status == "idle":
        return heading + "<p>Сейчас нет намерений для сравнения.</p></section>"
    statuses = {
        "planned": "Предварительный выбор", "revised": "План пересмотрен",
        "chosen": "Намерение выбрано", "abstain": "Решено воздержаться",
        "waiting": "Выбор отложен", "cancelled": "Выбор отменён",
    }
    reasons = {
        "preference": "есть предпочтение", "tie": "оценки равны",
        "too_costly": "ожидаемая польза не покрывает затраты", "insufficient_reserve": "недостаточно ресурса",
        "context_changed": "условия изменились", "pending": "ожидание следующего такта",
        "busy": "ядро занято", "incomplete": "данные неполны", "changed": "приоритет изменился",
        "no_preference": "нет устойчивого предпочтения",
    }
    if not isinstance(status, str) or status not in statuses:
        return heading + "<p>Данные выбора неполны.</p></section>"
    reason = item.get("reason")
    detail = f" · {reasons[reason]}" if isinstance(reason, str) and reason in reasons else ""
    rows = [f"<aside><b>{statuses[status]}</b>{detail}</aside>"]
    selected = item.get("selected")
    if status in ("planned", "revised", "chosen") and isinstance(selected, str):
        label = "Выбрано" if status == "chosen" else "В плане"
        rows.append(f"<p>{label} · {escape(selected)}</p>")
    if status == "chosen" and isinstance(item.get("observed"), bool):
        rows.append("<p>Предмет обнаружен.</p>" if item["observed"] else "<p>Предмет не обнаружен.</p>")
    deferred = item.get("deferred")
    if isinstance(deferred, list) and deferred and all(isinstance(v, str) for v in deferred):
        rows.append(f'<p>Отложено · {", ".join(escape(v) for v in deferred)}</p>')
    kinds = {"retry": "Повторный поиск", "return": "Возврат к знакомому предмету", "explore": "Исследование нового"}
    options = item.get("options")
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict):
                continue
            subject, kind = option.get("subject"), option.get("kind")
            if not isinstance(subject, str) or not isinstance(kind, str) or kind not in kinds:
                continue
            metrics = []
            for key, title in (("gain", "Ожидаемая польза"), ("cost", "Цена по дефициту")):
                value = option.get(key)
                if isinstance(value, (float, int)) and not isinstance(value, bool) and (-1 if key == "gain" else 0) <= value <= 1:
                    metrics.append(f"{title} · {_number(value)}")
            rows.append(f'<div class="metric"><b>{kinds[kind]} · {escape(subject)}</b><small>{" · ".join(metrics)}</small></div>')
    spent = item.get("spent")
    if status == "chosen" and isinstance(spent, (float, int)) and not isinstance(spent, bool) and 0 <= spent <= 1:
        rows.append(f"<small>Фактический расход · {_number(spent)}</small>")
    return heading + "".join(rows) + "</section>"


def _content(last: dict[str, Any]) -> str:
    """Keep the forecast visible during the wait and reveal only evaluated, public outcomes."""
    item = last.get("content")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Последствия выбора</h2>'
    statuses = {
        "idle": "Пока нет выбора для оценки.", "pending": "Ожидание отклика",
        "evaluated": "Результат оценён", "unavailable": "Содержание недоступно", "cancelled": "Оценка отменена",
    }
    status = item.get("status")
    if not isinstance(status, str) or status not in statuses:
        return heading + "<p>Данные оценки неполны.</p></section>"
    if status == "idle":
        return heading + f"<p>{statuses[status]}</p></section>"
    subject = item.get("subject")
    label = f" · {escape(subject)}" if isinstance(subject, str) else ""
    rows = [f"<aside><b>{statuses[status]}</b>{label}</aside>"]
    metrics = []
    if status in ("pending", "evaluated") and "expected" in item:
        metrics.append(("Прогноз прироста готовности", item["expected"]))
    if status == "evaluated":
        reactions = {"curiosity": "Любопытство", "frustration": "Разочарование", "neutral": "Нейтральный отклик"}
        reaction = item.get("reaction")
        if isinstance(reaction, str) and reaction in reactions:
            rows.append(f"<p>Реакция · {reactions[reaction]}</p>")
        for key, title in (("actual", "Фактический прирост готовности"), ("error", "Ошибка (факт минус прогноз)"),
                           ("before", "Оценка пользы до выбора"), ("after", "Оценка пользы после отклика")):
            if key in item:
                metrics.append((title, item[key]))
        before, after = item.get("before"), item.get("after")
        if (isinstance(before, (int, float)) and isinstance(after, (int, float))
                and not isinstance(before, bool) and not isinstance(after, bool)
                and -1 <= before <= 1 and -1 <= after <= 1):
            metrics.append(("Изменение оценки пользы", round(after - before, 8)))
    for title, value in metrics:
        rows.append(f'<div class="metric"><span>{title}</span><b>{_affect_score(value)}</b></div>')
    samples = item.get("samples")
    if status == "evaluated" and type(samples) is int and samples >= 0:
        rows.append(f"<small>Наблюдений · {samples}</small>")
    return heading + "".join(rows) + "</section>"


def _semantic(last: dict[str, Any]) -> str:
    """Render the text's claims in reading order, separately from room observations."""
    item = last.get("content")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Семантическая память</h2>'
    if item.get("status") != "evaluated":
        return heading + "<p>Пока нет прочитанного текста для разбора.</p></section>"
    if item.get("replayed"):
        return heading + "<p>Повторное чтение. Прежние перемещения сохранены в истории.</p></section>"
    facts = item.get("facts", [])
    if not isinstance(facts, list) or not facts:
        return heading + "<p>В этом тексте нет распознанных сведений о месте.</p></section>"
    names = {"book": "Книга", "letter": "Письмо", "map": "Карта"}
    places = {"shelf": "полка", "drawer": "ящик", "table": "стол"}
    labels = {"new": "Новое сведение", "confirmed": "Повтор известного факта",
              "changed": "Смена места", "conflict": "Неподтверждённое расхождение"}

    def location(value: str | None) -> str:
        return escape(places.get(value, value)) if value else "не установлено"

    rows = ["<p>Места указаны по тексту в порядке чтения. Осмотры комнаты показаны отдельно.</p>"]
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        subject, place, previous, current, status = (
            fact.get(key) for key in ("subject", "place", "previous", "current", "status")
        )
        if (not isinstance(subject, str) or not isinstance(place, str) or not isinstance(status, str)
                or status not in labels or (previous is not None and not isinstance(previous, str))
                or (current is not None and not isinstance(current, str))):
            continue
        name = escape(names.get(subject, subject))
        if status == "changed":
            detail = f"{location(previous)} → {location(current)}"
        elif status == "conflict":
            detail = f"В тексте · {location(place)}. В памяти · {location(current)}."
        else:
            detail = location(place)
        rows.append(f'<div class="metric"><span>{name} · {labels[status]}</span><b>{detail}</b></div>')
    return heading + "".join(rows) + "</section>"


def _verification(last: dict[str, Any]) -> str:
    """Keep a remembered sighting separate from the result of a new inspection."""
    item = last.get("verification")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Проверка прочитанного</h2>'
    status = item.get("status")
    if status == "idle":
        return heading + "<p>Сейчас нет сведений для проверки.</p></section>"
    labels = {
        "aligned": "Текст совпадает с прежним осмотром. Нового осмотра не было.",
        "noticed": "Текст расходится с прежним осмотром. Решение ещё не принято.",
        "waiting": "Проверка отложена", "planned": "Осмотр запланирован",
        "declined": "Решено отказаться от проверки", "cancelled": "Проверка отменена",
        "confirmed": "Новый осмотр подтвердил указанное в тексте место.",
        "absent": "В проверенном месте предмета нет. Текущее место неизвестно.",
    }
    if not isinstance(status, str) or status not in labels:
        return heading + "<p>Данные проверки неполны.</p></section>"
    reasons = {
        "insufficient_reserve": "недостаточно ресурса", "too_costly": "затраты не оправданы",
        "night": "ночное время", "busy": "ядро занято", "rest": "время отдыха",
        "low_readiness": "низкая готовность", "context_changed": "условия изменились",
        "incomplete": "данные неполны", "expired": "срок проверки истёк",
        "pending": "ожидание следующего такта", "no_preference": "нет устойчивого предпочтения",
    }
    reason = item.get("reason")
    detail = f" · {reasons[reason]}" if isinstance(reason, str) and reason in reasons else ""
    rows = [f"<aside><b>{labels[status]}</b>{detail}</aside>"]
    names = {"book": "Книга", "letter": "Письмо", "map": "Карта"}
    places = {"table": "стол", "drawer": "ящик", "shelf": "полка"}
    for key, title, values in (("document", "Источник", names), ("subject", "Предмет", names),
                               ("previous", "Прежний осмотр", places), ("reported", "По тексту", places)):
        value = item.get(key)
        if isinstance(value, str) and value in values:
            rows.append(f'<div class="metric"><span>{title}</span><b>{values[value]}</b></div>')
    for key, title in (("gain", "Ожидаемая польза"), ("cost", "Цена проверки"), ("spent", "Потрачено ресурса")):
        value = item.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and -1 <= value <= 1:
            rows.append(f'<div class="metric"><span>{title}</span><b>{_number(value)}</b></div>')
    return heading + "".join(rows) + "</section>"


def _reliability(last: dict[str, Any]) -> str:
    """Display only aggregate evidence known at reading time and any completed update."""
    check = last.get("verification")
    heading = '<section class="synaptic"><h2>Доверие к источнику</h2>'
    if not isinstance(check, dict) or "trust" not in check:
        return heading + "<p>В этом такте нет сообщения с оценкой источника.</p></section>"
    trust = check["trust"]
    if (not isinstance(trust, dict)
            or not all(type(trust.get(key)) is int and trust[key] >= 0 for key in ("confirmed", "absent"))
            or type(trust.get("probability")) not in (int, float) or not 0 <= trust["probability"] <= 1):
        return heading + "<p>Недостаточно данных для оценки.</p></section>"

    rows = [
        f'<div class="metric"><span>Прежние подтверждения</span><b>{trust["confirmed"]}</b></div>',
        f'<div class="metric"><span>Прежние осмотры без находки</span><b>{trust["absent"]}</b></div>',
    ]
    completed = check.get("status") in ("confirmed", "absent")
    for title, key, updated in (
        ("Частота подтверждений со сглаживанием", "probability", "after"),
        ("Оценка с приоритетом недавних проверок", "recent", "after_recent"),
        ("Итоговая оценка доверия", "effective", "after_effective"),
    ):
        initial = trust.get(key)
        if not isinstance(initial, (int, float)) or isinstance(initial, bool) or not 0 <= initial <= 1:
            continue
        rows.append(f"<p>{title}</p>")
        rows.append(f'<div class="metric"><span>При чтении</span><b>{_number(round(initial * 100, 1))} %</b></div>')
        after = trust.get(updated)
        if completed and isinstance(after, (int, float)) and not isinstance(after, bool) and 0 <= after <= 1:
            rows.append(f'<div class="metric"><span>После осмотра</span><b>{_number(round(after * 100, 1))} %</b></div>')
    rows.append("<p>Пропущенные проверки не учитываются. Отсутствие предмета при осмотре не доказывает обман.</p>")
    return heading + "".join(rows) + "</section>"


def _number(value: float, *, signed: bool = False) -> str:
    fmt = "+.8f" if signed and value != 0 else ".8f"
    return format(value, fmt).rstrip("0").rstrip(".").replace(".", ",").replace("-", "−")


def _contact_decision(value: str) -> str:
    return {
        "consider": "Рассмотреть контакт",
        "wait": "Подождать",
        "decline": "Воздержаться от контакта",
    }.get(value, "Решение не определено")


def _anticipation(last: dict[str, Any], local: Callable[[str], str]) -> str:
    """Show the original estimate and only its own linked review, omitting episode data."""
    item = last.get("anticipation")
    if not item:
        return ""
    heading = '<section class="synaptic"><div class="line"><h2>Прогноз ценности</h2>'
    if item["status"] == "idle":
        return heading + '</div><p>Прогнозов пока нет.</p></section>'
    if item["status"] == "unavailable":
        return heading + '</div><p>Основания прогноза недоступны.</p></section>'

    decision = _contact_decision(item["decision"])
    summary = (
        f'{heading}<small>До контакта · {local(item["at"])}</small></div>'
        f'<aside><b>{decision}</b> · Первоначальное решение без отправки сообщения'
        f'<p>Объект {escape(item["object_id"])} · Событие {escape(item["event_id"])}'
        f' · Учтено наблюдений — {int(item["samples"])}</p></aside>'
    )
    if item["status"] != "predicted":
        return summary + '<p>Для прогноза пока недостаточно опыта.</p></section>'

    forecast = (
        f'<div class="metric"><span>Ожидаемая ценность</span><b>{_number(item["expected"], signed=True)}</b></div>'
        f'<div class="metric"><span>Диапазон сценариев</span>'
        f'<b>от {_number(item["low"], signed=True)} до {_number(item["high"], signed=True)}</b></div>'
    )
    review = item.get("review")
    if not review:
        outcome = '<p>Исход ещё не получен.</p>'
    elif review["status"] != "compared":
        outcome = '<p>Нет подтверждённого результата для сравнения.</p>'
    else:
        outcome = (
            f'<aside><small>После контакта · {local(review["at"])}</small>'
            f'<p>Фактическая ценность <b>{_number(review["actual"], signed=True)}</b></p>'
            f'<p>Ошибка (факт минус прогноз) <b>{_number(review["error"], signed=True)}</b></p></aside>'
        )
    return summary + forecast + outcome + "</section>"


def _calibration(last: dict[str, Any]) -> str:
    """Display the decision-time correction separately from a later, verified comparison."""
    forecast = last.get("anticipation")
    if not forecast:
        return ""
    heading = '<section class="synaptic"><div class="line"><h2>Пересмотр прогноза</h2>'
    item = forecast.get("calibration")
    if not item or forecast.get("status") != "predicted":
        return heading + '</div><p>Нет данных для пересмотра.</p></section>'
    status = {
        "collecting": "Ядро собирает данные об ошибках.",
        "testing": "Пробная поправка пока не влияет на решение.",
        "active": "Ядро применяет проверенную поправку.",
        "rejected": "Поправка отклонена. Действует исходный прогноз.",
    }.get(item["status"], "Статус пересмотра неизвестен.")
    decision = _contact_decision(item["baseline_decision"])
    if item["changed"]:
        decision += " → " + _contact_decision(forecast["decision"])
    else:
        decision += " · без изменения"
    review = forecast.get("review") or {}
    errors = ""
    if review.get("status") == "compared":
        for key, label in (
            ("baseline_error", "Исходный прогноз"),
            ("candidate_error", "Пробный прогноз"),
            ("error", "Использованный прогноз"),
        ):
            if review.get(key) is not None:
                errors += f'<p>{label} <b>{_number(review[key], signed=True)}</b></p>'
    if errors:
        errors = '<aside><small>Ошибки после контакта · факт минус прогноз</small>' + errors + '</aside>'
    return (
        f'{heading}<small>Учтено ошибок — {int(item["samples"])} · Проверок — {int(item["checks"])}</small></div>'
        f'<aside><b>{status}</b><p>Решение · {decision}</p></aside>'
        '<p>После трёх ошибок одного знака для применения поправки нужны две успешные проверки на новых встречах.</p>'
        f'<div class="metric"><span>Исходный прогноз</span><b>{_number(item["baseline"], signed=True)}</b></div>'
        f'<div class="metric"><span>Пробная поправка</span><b>{_number(item["candidate"], signed=True)}</b></div>'
        f'<div class="metric"><span>Применённая поправка</span><b>{_number(item["offset"], signed=True)}</b></div>'
        f'{errors}</section>'
    )


def _attribution(last: dict[str, Any]) -> str:
    """Only show model estimates from the current forecast's confirmed review."""
    if "anticipation" not in last:
        return ""
    heading = '<section class="synaptic"><h2>Разбор ошибки</h2>'
    forecast = last["anticipation"] or {}
    review = forecast.get("review") or {}
    if forecast.get("status") != "predicted" or review.get("status") != "compared":
        return heading + '<p>Пока нет подтверждённой сверки прогноза с исходом.</p></section>'

    item = review.get("attribution") or {}
    kinds = {
        "aligned": "Прогноз согласуется с исходом.",
        "forecast": "Расхождение в прогнозе.",
        "circumstances": "Изменились условия контакта.",
        "mixed": "Вклад внесли и прогноз, и условия контакта.",
        "offsetting": "Вклады компенсировали друг друга.",
    }
    metrics = (
        ("forecast_error", "Ошибка прогноза при ожидаемых условиях"),
        ("contact_effect", "Вклад отличий контакта"),
        ("state_effect", "Вклад изменения состояния"),
        ("reference_value", "Обычный контакт при ожидаемом состоянии"),
        ("replay_value", "Фактический контакт при ожидаемом состоянии"),
        ("correction_gain", "Снижение модуля ошибки за счёт применённой поправки"),
    )
    kind = item.get("kind")
    values = [item.get(key) for key, _ in metrics] + [item.get("delay_seconds")]
    if (
        item.get("status") != "assessed"
        or not isinstance(kind, str)
        or kind not in kinds
        or not all(isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value) for value in values)
    ):
        return heading + '<p>Недостаточно данных для разбора ошибки.</p></section>'

    rows = "".join(
        f'<div class="metric"><span>{label}</span><b>{_number(item[key], signed=True)}</b></div>'
        for key, label in metrics
    )
    return (
        f'{heading}<aside><b>{kinds[kind]}</b>'
        f'<p>От прогноза до контакта · {_number(item["delay_seconds"])} с</p></aside>'
        '<p>Сумма первых трёх величин даёт ошибку (факт минус прогноз). '
        'Это расчёт модели, который не доказывает причинную связь.</p>'
        f'{rows}<p>Если последняя величина отрицательна, поправка увеличила ошибку.</p></section>'
    )


def _selection(last: dict[str, Any]) -> str:
    """Keep a live choice separate from a comparison after the contact."""
    if "anticipation" not in last:
        return ""
    heading = '<section class="synaptic"><h2>Выбор опыта</h2>'
    forecast = last["anticipation"] or {}
    item = forecast.get("selection")
    if not item or forecast.get("status") in ("idle", "unavailable"):
        return heading + '<p>Пока нет данных для выбора опыта.</p></section>'

    seconds = item.get("elapsed_seconds")
    counts = ("samples", "total", "from_minutes", "until_minutes")
    if (
        not isinstance(seconds, (float, int)) or isinstance(seconds, bool) or not isfinite(seconds)
        or not isinstance(item.get("closed"), bool)
        or not all(type(item.get(key)) is int and item[key] >= 0 for key in counts)
        or item["samples"] > item["total"]
        or not item["from_minutes"] * 60 <= seconds < item["until_minutes"] * 60
    ):
        return heading + '<p>Интервал не подтверждён.</p></section>'

    elapsed = "менее 1 мин" if 0 < seconds < 60 else f"{int(seconds // 60)} мин"
    closed = item["closed"]
    title = "Сверка по фактической паузе" if closed else "Текущая пауза"
    summary = (
        f'{heading}<aside><b>{title} · {elapsed}</b>'
        f'<p>Интервал от {item["from_minutes"]} до {item["until_minutes"]} мин. '
        'Верхняя граница не входит.</p></aside>'
        f'<p>Встреч в этом интервале — {item["samples"]} из {item["total"]}.</p>'
    )
    if item.get("status") == "insufficient":
        return summary + '<p>Для этого интервала пока недостаточно опыта.</p></section>'
    if item.get("status") != "predicted" or not all(
        isinstance(v, (float, int)) and not isinstance(v, bool) and isfinite(v)
        for v in (item.get("expected"), item.get("offset"))
    ):
        return summary + '<p>Оценка для этого интервала недоступна.</p></section>'

    note = "Исходный прогноз сохранён." if closed else f'Выбор по интервалу · {_contact_decision(item["decision"])}'
    return (
        f'{summary}<div class="metric"><span>Оценка для этого интервала</span>'
        f'<b>{_number(item["expected"], signed=True)}</b></div>'
        f'<div class="metric"><span>Применённая поправка</span><b>{_number(item["offset"], signed=True)}</b></div>'
        f'<p>{note}</p></section>'
    )


def _discovery(last: dict[str, Any]) -> str:
    """Expose only the checked feature label and the choice of an open encounter."""
    if "anticipation" not in last:
        return ""
    heading = '<section class="synaptic"><h2>Значимые обстоятельства</h2>'
    forecast = last["anticipation"] or {}
    item = forecast.get("discovery")
    if not item or forecast.get("status") in ("idle", "unavailable"):
        return heading + '<p>Пока нет данных для сравнения обстоятельств.</p></section>'

    messages = {
        "collecting": "Ядро собирает наблюдения.",
        "ambiguous": "Пока нельзя выделить один признак.",
        "testing": "Гипотеза проходит проверку и пока не влияет на выбор.",
        "active": "Гипотеза прошла проверку на новых встречах.",
        "rejected": "Гипотеза отклонена.",
    }
    status = item.get("status")
    if (
        not isinstance(status, str) or status not in messages
        or not all(type(item.get(k)) is int and item[k] >= 0 for k in ("samples", "checks"))
        or (status == "active" and item["checks"] < 4)
    ):
        return heading + '<p>Данные для проверки недоступны.</p></section>'

    body = (
        f'<p>{messages[status]}</p>'
        f'<small>Наблюдений — {item["samples"]} · Проверок на новых встречах — {item["checks"]}</small>'
    )
    if status in ("collecting", "ambiguous"):
        return heading + body + '</section>'
    features = {
        "elapsed": "Длительность паузы",
        "loneliness": "Одиночество при предъявлении",
        "v_cognitive": "Когнитивный ресурс при предъявлении",
        "night": "День или ночь при предъявлении",
    }
    key, threshold = item.get("feature"), item.get("threshold")
    if (
        not isinstance(key, str) or key not in features
        or not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not isfinite(threshold)
    ):
        return heading + '<p>Признак не подтверждён.</p></section>'
    limit = "" if key == "night" else f' · граница {_number(threshold)}{" с" if key == "elapsed" else ""}'
    body += f'<aside><b>{features[key]}</b>{limit}</aside>'
    if status == "testing":
        body += '<p>Для применения нужны проверки как минимум на четырёх новых встречах.</p>'
    expected, decision = item.get("expected"), item.get("decision")
    if (
        status == "active" and item.get("closed") is False and not forecast.get("review")
        and isinstance(expected, (int, float)) and not isinstance(expected, bool) and isfinite(expected)
        and isinstance(decision, str) and decision in ("wait", "consider", "decline")
    ):
        body += (
            f'<p>Прогноз с учётом признака <b>{_number(expected, signed=True)}</b></p>'
            f'<p>Текущий выбор · {_contact_decision(decision)}</p>'
        )
    return heading + body + '</section>'


def _consolidation(state: dict[str, Any], local: Callable[[str], str]) -> str:
    """Only show same-tick telemetry saved with the last completed sleep."""
    heading = '<section class="synaptic"><h2>Сон и опыт</h2>'
    item = state.get("last_consolidation")
    if item is None:
        note = ("Для последней консолидации нет замеров до и после."
                if state["sleeps"] else "Консолидаций пока не было.")
        return f"{heading}<p>{note}</p></section>"

    unavailable = heading + '<p>Данные последней консолидации неполны.</p></section>'
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("at"), str)
        or type(item.get("epoch")) is not int or item["epoch"] < 1
        or type(item.get("outcomes")) is not int or item["outcomes"] < 0
        or not all(type(item.get(k)) in (float, int) and 0 <= item[k] <= 1 for k in ("before", "after"))
    ):
        return unavailable
    try:
        if datetime.fromisoformat(item["at"]).tzinfo is None:
            return unavailable
        stamp = local(item["at"])
    except (ValueError, OverflowError):
        return unavailable
    before, after = item["before"], item["after"]
    return (
        f'{heading}<p>Последняя консолидация · {stamp} · цикл № {item["epoch"]}</p>'
        f'<div class="metric"><span>Когнитивный ресурс до и после</span>'
        f'<b>{_number(before)} → {_number(after)}</b></div>'
        f'<div class="metric"><span>Изменение ресурса</span><b>{_number(after - before, signed=True)}</b></div>'
        f'<div class="metric"><span>Исходы, учтённые при обучении</span><b>{item["outcomes"]}</b></div>'
        '<p>Оба замера сделаны на одном такте. По ним нельзя судить о точности прогноза.</p></section>'
    )


def _trust_counts(value: Any, *fields: str) -> bool:
    return (isinstance(value, dict)
            and all(type(value.get(key)) is int and value[key] >= 0 for key in ("samples", *fields))
            and sum(value[key] for key in fields) == value["samples"])


def _trust_table(item: dict[str, Any]) -> str:
    """Show the frozen evening evidence separately from any later update."""
    if "trust" not in item:
        return ""
    levels = {
        "unknown": "Мало данных",
        "cautious": "Низкое доверие",
        "supported": "Есть подтверждения",
        "mixed": "Результаты неоднозначны",
    }
    snapshots = [("Вечером", item["trust"])]
    if item["status"] == "reviewed" and "next_trust" in item:
        snapshots.append(("После проверки", item["next_trust"]))
    rows = ""
    for label, snapshot in snapshots:
        state_text = choice_text = "Нет данных"
        if isinstance(snapshot, dict):
            state = snapshot.get("state")
            if isinstance(state, dict) and _trust_counts(state, "wins", "losses", "ties"):
                state_text = f'Точнее — {state["wins"]} · хуже — {state["losses"]} · поровну — {state["ties"]}'
            choice = snapshot.get("choice")
            if isinstance(choice, dict) and _trust_counts(choice, "hits", "misses"):
                level = choice.get("level")
                if isinstance(level, str) and level in levels:
                    choice_text = f'{levels[level]} · совпадений {choice["hits"]} из {choice["samples"]}'
        rows += f'<tr><th scope="row">{label}</th><td>{state_text}</td><td>{choice_text}</td></tr>'
    return (
        '<h3>Доверие к прогнозу</h3><div class="outlook"><table><thead><tr>'
        '<th>Когда</th><th>Состояние</th><th>Прогноз выбора</th>'
        f'</tr></thead><tbody>{rows}</tbody></table></div>'
        '<p>Для состояния сравниваем до восьми прогнозов с сохранением вечерних значений. '
        'Для выбора берём до трёх проверок с тем же вечерним решением и прогнозом на утро.</p>'
    )


def _condition_value(value: Any, choice: bool) -> str:
    if type(value) not in (int, float) or not 0 <= value <= (1 if choice else 2):
        return "—"
    return _number(100 * value) + " %" if choice else _number(value)


def _affect_score(value: Any) -> str:
    if type(value) not in (int, float) or not -2 <= value <= 2:
        return "—"
    return _number(value, signed=True)


def _condition_rule(rule: Any, choice: bool, *, timing: bool = False, affect: str | None = None) -> str:
    labels = {"collecting": "Сбор данных", "ambiguous": "Нет однозначной связи",
              "testing": "Идёт проверка без применения", "active": "Правило подтверждено",
              "rejected": "Проверка не пройдена"}
    features = {"observations": "Ночные события", "loneliness": "Одиночество вечером",
                "v_cognitive": "Ресурс вечером"}
    if timing:
        features = {"after_fraction": "Доля событий после консолидации", "age_minutes": "Минут с последнего события"}
    if affect:
        prefix = "Δ " if affect == "delta" else ""
        features = {key: prefix + _label(key) for key in FAST_STATE_KEYS if affect != "residual" or key != "loneliness"}
    if not isinstance(rule, dict):
        return "—"
    status = rule.get("status")
    if (not isinstance(status, str) or status not in labels
            or not all(type(rule.get(k)) is int and rule[k] >= 0 for k in ("samples", "checks"))):
        return "—"
    text = f'{labels[status]} · наблюдений {rule["samples"]} · проверок {rule["checks"]}'
    feature, threshold, estimates = (rule.get(k) for k in ("feature", "threshold", "estimates"))
    if (status in ("collecting", "ambiguous") or not isinstance(feature, str) or feature not in features
            or threshold is None or type(threshold) not in (int, float)
            or not (-1 if affect == "delta" else 0) <= threshold <= (2**63 if feature in ("observations", "age_minutes") else 1)
            or not isinstance(estimates, list) or len(estimates) != 2):
        return text
    low, high = (_affect_score(v) if affect in ("direct", "residual") else _condition_value(v, choice) for v in estimates)
    if "—" in (low, high):
        return text
    bound = _number(100 * threshold) + " %" if feature == "after_fraction" else _number(threshold)
    return f"{text}<br><small>{features[feature]} ≤ {bound} → {low} · выше → {high}</small>"


def _conditions_table(item: dict[str, Any]) -> str:
    """The context was measured before the outcome. Never apply a rule learned that morning."""
    prior = item.get("conditions")
    if not isinstance(prior, dict):
        return ""
    rows = []

    def add(label: str, snapshot: dict[str, Any]) -> None:
        cells = "".join(f'<td>{_condition_rule(snapshot.get(key), key == "choice")}</td>'
                        for key in ("state", "choice"))
        rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')

    add("Вечером", prior)
    context = item.get("context_check")
    note = ""
    if isinstance(context, dict) and type(context.get("observations")) is int and context["observations"] >= 0:
        cells = ""
        for key in ("state", "choice"):
            pair = context.get(key)
            values = ([_condition_value(pair.get(k), key == "choice") for k in ("estimate", "pooled")]
                      if isinstance(pair, dict) else [])
            if values and "—" not in values:
                cells += f"<td>С учётом условия {values[0]} · без него {values[1]}</td>"
            else:
                cells += "<td>—</td>"
        rows.append(f'<tr><th scope="row">До проверки · ночных событий {context["observations"]}</th>{cells}</tr>')
        rule = prior.get("choice")
        if isinstance(rule, dict) and rule.get("status") == "active":
            if context.get("revisit") == "open":
                note = "<aside>С учётом условий вопрос о контакте остался открытым.</aside>"
            elif context.get("revisit") == "expected":
                note = "<aside>С учётом условий ядро ожидало, что контакт стоит рассмотреть.</aside>"
    elif item["status"] == "forecast":
        note = "<p>Ожидаем данные о ночных событиях.</p>"
    after = item.get("next_conditions")
    if item["status"] == "reviewed" and isinstance(after, dict):
        add("После проверки", after)
    return (
        '<h3>Условия ошибок</h3><div class="outlook"><table><thead><tr>'
        '<th>Когда</th><th>Сумма ошибок двух шкал</th><th>Частота ошибок выбора</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>{note}'
        '<p>Оценки показывают связь с условиями. Причина ошибки остаётся неизвестной.</p>'
    )


def _timing_table(item: dict[str, Any]) -> str:
    """Timing is known only at the morning tick, never at the evening forecast."""
    heading = "<h3>Время событий</h3>"
    if item["status"] == "forecast" and "conditions" in item:
        return heading + "<p>Время событий станет известно при утренней проверке.</p>"
    prior = item.get("timing")
    if item["status"] != "reviewed" or not isinstance(prior, dict):
        return ""
    total, after, age = prior.get("observations"), prior.get("after_sleep"), prior.get("age_minutes")
    if (type(total) is not int or total <= 0 or type(after) is not int or not 0 <= after <= total
            or age is None or type(age) not in (float, int) or not 0 <= age <= 2**63):
        return ""
    rows = []
    for label, snapshot in (("До проверки", prior), ("После проверки", item.get("next_timing"))):
        if isinstance(snapshot, dict):
            cells = "".join(f'<td>{_condition_rule(snapshot.get(key), key == "choice", timing=True)}</td>'
                            for key in ("state", "choice"))
            rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    note = ""
    choice = prior.get("choice")
    if isinstance(choice, dict) and choice.get("status") == "active":
        if prior.get("revisit") == "open":
            note = "<aside>С учётом времени событий вопрос о контакте остался открытым.</aside>"
        elif prior.get("revisit") == "expected":
            note = "<aside>С учётом времени событий ядро ожидало, что контакт стоит рассмотреть.</aside>"
    return (
        heading + f'<p>До консолидации — {total - after} · после — {after}. '
        f'С последнего события до проверки прошло {_number(age)} мин.</p>'
        '<div class="outlook"><table><thead><tr><th>Когда</th><th>Сумма ошибок двух шкал</th>'
        f'<th>Частота ошибок выбора</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>{note}'
        '<p>Сравниваются ночи с одинаковым числом событий.</p>'
    )


def _outlook(state: dict[str, Any], local: Callable[[str], str]) -> str:
    """Only compare snapshots saved with this forecast, never the latest tick."""
    item = state.get("outlook")
    if item is None:
        return ""
    heading = '<section class="synaptic"><h2>Прогноз после сна</h2>'
    unavailable = heading + '<p>Данные прогноза неполны.</p></section>'
    if not isinstance(item, dict):
        return unavailable
    status = item.get("status")
    if status == "skipped":
        return heading + "<p>Нет подтверждённого цикла с утренним замером. Сравнение пропущено.</p></section>"
    samples = item.get("samples")
    if type(samples) is not int or samples < 0:
        return unavailable
    if status == "collecting":
        heading += "<p>Доверие к прогнозу пока не оценено. Нужны утренние проверки.</p>"
        heading += "<h3>Условия ошибок</h3><p>Для поиска закономерностей нужны проверенные прогнозы.</p>"
        heading += "<h3>Время событий</h3><p>Будем сравнивать ночи с одинаковым числом событий.</p>"
        if samples >= 3:
            return f"{heading}<p>Завершённых ночей — {samples}. Первый прогноз появится вечером.</p></section>"
        return (f"{heading}<p>Завершённых ночей — {samples}. "
                "Для прогноза нужны как минимум 3 завершённые ночи.</p></section>")
    if status not in ("forecast", "reviewed"):
        return unavailable
    try:
        start, target = (datetime.fromisoformat(item[key]) for key in ("at", "target"))
        if start.tzinfo is None or target.tzinfo is None or target <= start:
            return unavailable
        evening, morning = local(item["at"]), local(item["target"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return unavailable

    keys = ["before", "predicted"]
    if status == "reviewed":
        keys.append("actual")
    rows = ""
    for metric, label in (("v_cognitive", "Когнитивный ресурс"), ("loneliness", "Одиночество")):
        cells = ""
        for key in keys:
            point = item.get(key)
            value = point.get(metric) if isinstance(point, dict) else None
            if value is None or type(value) not in (int, float) or not 0 <= value <= 1:
                return unavailable
            cells += f"<td>{_number(value)}</td>"
        rows += f'<tr><th scope="row">{label}</th>{cells}</tr>'

    note = ""
    choice = item.get("choice")
    if isinstance(choice, dict) and type(choice.get("plan")) is bool:
        decisions = [choice.get("evening"), choice.get("predicted")]
        note = ("Вечером возникло намерение утром вернуться к оценке контакта."
                if choice["plan"] else "Вечером намерения вернуться к оценке контакта не было.")
        if item.get("revisit") == "open":
            note = "Вечером решено вернуться к оценке утром без ожидания конкретного выбора."
        elif item.get("revisit") == "expected":
            note = "Вечером ожидалось, что утром контакт стоит рассмотреть. Выбор остаётся открытым."
        if status == "reviewed":
            cancelled = choice.get("cancelled") is True
            decisions.append(None if cancelled else choice.get("actual"))
            if cancelled:
                note += " Утренняя переоценка недоступна."
        cells = "".join(
            f"<td>{_contact_decision(value) if isinstance(value, str) else '—'}</td>"
            for value in decisions
        )
        rows += f'<tr><th scope="row">Выбор</th>{cells}</tr>'
        note = f"<aside>{note} Это внутренняя оценка без открытия письма и отправки сообщений.</aside>"

    fact = "<th>Факт</th>" if status == "reviewed" else ""
    return (
        f"{heading}<p>Вечер · {evening} · Утро · {morning}</p>"
        f"<p>Доступно прошлых ночей — {samples}</p>"
        '<div class="outlook"><table><thead><tr><th>Показатель</th><th>Вечер</th>'
        f"<th>Прогноз</th>{fact}</tr></thead><tbody>{rows}</tbody></table></div>{note}{_trust_table(item)}"
        f"{_conditions_table(item)}{_timing_table(item)}</section>"
    )


def _valuation(last: dict[str, Any], local: Callable[[str], str]) -> str:
    """Render the latest contact measurement without exporting the source observation."""
    item = last.get("valuation")
    if not item:
        return ""
    heading = '<section class="synaptic"><div class="line"><h2>Оценка последствий</h2>'
    if item["status"] == "unavailable":
        return heading + '</div><p>Нет подтверждённого измерения. Оценка не присвоена.</p></section>'
    if item["status"] != "measured":
        return heading + '</div><p>Измерений пока нет.</p></section>'

    rows = "".join(
        f'<div class="metric"><span>{label}</span>'
        f'<b>{_number(item["before"][key])} → {_number(item["after"][key])}</b></div>'
        for key, label in (("loneliness", "Одиночество"), ("v_cognitive", "Когнитивный ресурс"))
    )
    return (
        f'{heading}<small>Последнее измерение · {local(item["at"])}</small></div>'
        f'<aside><b>Итог {_number(item["value"], signed=True)}</b> · Объект {escape(item["object_id"])}'
        f' · Событие {escape(item["event_id"])} · Число реплик {int(item["contact_turns"])}</aside>'
        '<p>До и после контакта. Затраты на регистрацию события исключены.</p>'
        f'{rows}<div class="metric"><span>Вклад снижения одиночества</span><b>{_number(item["relief"])}</b></div>'
        f'<div class="metric"><span>Цена расхода ресурса</span><b>{_number(item["cost"])}</b></div></section>'
    )


def _affect_value(last: dict[str, Any]) -> str:
    """Display the current comparison without exporting the private evidence."""
    item = last.get("affect_value")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Эмоции и ценность контакта</h2>'
    if item.get("status") == "idle":
        return heading + "<p>Для сравнения нужны измеренные контакты в разных эмоциональных состояниях.</p></section>"
    baseline, actual = (_affect_score(item.get(key)) for key in ("baseline", "actual"))
    if (item.get("status") != "reviewed" or "—" in (baseline, actual)
            or not all(type(item.get(k)) is int and item[k] >= 0 for k in ("turns", "samples"))):
        return heading + "<p>Проверенные данные для сравнения недоступны.</p></section>"
    rows = "".join(
        f'<tr><th scope="row">{label}</th><td>{_condition_rule(item.get(key), False, affect=key)}</td></tr>'
        for key, label in (("direct", "Ценность контакта · 7 шкал"), ("residual", "Поправка к прогнозу · 6 шкал"))
    )
    return (
        f'{heading}<p>Реплик — {item["turns"]} · сопоставимых контактов — {item["samples"]}</p>'
        f'<aside>Базовый прогноз <b>{baseline}</b> · измеренная ценность <b>{actual}</b></aside>'
        '<div class="outlook"><table><thead><tr><th>Что проверяем</th><th>Результат</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
        '<p>Проверяем, помогает ли одна из семи шкал в момент появления объекта предсказать ценность '
        'контакта точнее среднего. Базовый прогноз уже учитывает одиночество и ресурс. '
        'Для остальных шести шкал сравниваем прогноз со средней поправкой и без поправки.</p></section>'
    )


def _experience(last: dict[str, Any]) -> str:
    """Show signed changes and a prospective comparison without exporting the episode."""
    item = last.get("experience")
    if not isinstance(item, dict):
        return ""
    heading = '<section class="synaptic"><h2>Многомерный опыт</h2>'
    status = item.get("status")
    if status == "idle":
        return heading + "<p>Пока нет измеренного контакта со связанным лабораторным откликом.</p></section>"
    unavailable = heading + "<p>Данные о последствиях контакта неполны.</p></section>"
    samples, same = item.get("samples"), item.get("same")
    if (status not in ("pending", "checked") or type(samples) is not int or samples < 0
            or (status == "checked" and type(same) is not bool)):
        return unavailable
    vectors = (item.get("immediate"), item.get("delta"))
    rows = []
    for key in FAST_STATE_KEYS:
        cells = []
        for vector in vectors:
            value = vector.get(key) if isinstance(vector, dict) else None
            if value is None or type(value) not in (int, float) or not -1 <= value <= 1:
                return unavailable
            cells.append(f"<td>{_number(value, signed=True)}</td>")
        rows.append(f'<tr><th scope="row">{_label(key)}</th>{"".join(cells)}</tr>')

    prediction = item.get("prediction")
    forecast = "Для этого случая прогноза пока нет."
    if isinstance(prediction, dict):
        estimate, pooled = (_condition_value(prediction.get(k), True) for k in ("estimate", "pooled"))
        if "—" not in (estimate, pooled):
            forecast = f"Прогноз совпадения <b>{estimate}</b> · без учёта сдвига <b>{pooled}</b>"
    outcome = "Ожидаем следующий измеренный контакт."
    if status == "checked":
        outcome = "Объект совпал." if same else "Объект оказался другим."
    rule = _condition_rule(item.get("rule"), True, affect="delta")
    return (
        f"{heading}<p>Оба изменения отсчитываются от состояния перед контактом.</p>"
        '<div class="outlook"><table><thead><tr><th>Шкала</th><th>Сразу после контакта</th>'
        f'<th>С учётом лабораторного отклика</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        '<h3>Совпадёт ли объект следующего контакта?</h3>'
        f'<aside>{forecast}<p>{outcome}</p></aside><p>Сопоставимых случаев — {samples}</p>'
        f'<p>{rule}</p><p>Учитываем только контакты с хотя бы одной репликой. '
        'Совпадение само по себе не говорит о том, кто начал контакт.</p></section>'
    )


def _trace(history: list[dict[str, Any]], key: str) -> str:
    """Use a fixed 0..1 scale even when fluctuations are small."""
    n = len(history)
    points = []
    for i, row in enumerate(history):
        x = 198 - (n - 1 - i) * 194 / max(n - 1, 1)
        y = 32 - 28 * float(row["emotions"][key])
        points.append(f"{x:.1f},{y:.1f}")
    return (
        '<svg aria-hidden="true" viewBox="0 0 202 36" preserveAspectRatio="none">'
        '<path d="M4 18H198" stroke="#ceddd9" stroke-dasharray="3 4"/>'
        f'<polyline points="{" ".join(points)}" stroke="currentColor" stroke-width="2" fill="none"/>'
        f'<circle cx="198" cy="{y:.1f}" r="3" fill="currentColor"/></svg>'
    )


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f3;color:#183638;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1080px;padding:32px 20px}
header{background:#103e40;color:white;padding:28px;border-radius:20px}
h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.04em}
h2{font-size:19px;margin-bottom:6px}header p{color:#b3d9d4}
small,footer{font-size:14px;color:#536e70}
#status{color:#87efd2;background:#0b3235;border-radius:20px;padding:6px 14px;font-size:14px}
#status[data-live="0"],#status.late{color:#ffd391}
.line,.metric{display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap}
header .line{margin-bottom:10px}.clock{margin-top:22px;padding-top:16px;border-top:1px solid #406567}
.stats,.grid{display:grid;gap:14px;margin-top:14px}
.stats{grid-template-columns:repeat(4,1fr)}.grid{grid-template-columns:1.4fr 1fr}
article,section{padding:22px;background:white;border:1px solid #dfe8e6;border-radius:16px}
article b{display:block;font-size:28px;color:#066961}
.metric{border-top:1px solid #e5ecea;padding:11px 0}
small+.metric,h2+.metric{margin-top:14px}
svg{height:32px;flex:1;min-width:42px;color:#09877a}
.axis{width:130px}.metric b{text-align:right;overflow-wrap:anywhere}
aside{padding:14px;background:#eef7f4;border-radius:12px;font-size:14px}
.synaptic{margin-top:14px;overflow-wrap:anywhere}.synaptic .line{margin-bottom:8px}.synaptic h2{margin:0}
.synaptic>p{font-size:14px;color:#536e70}.synaptic b{color:#066961}
.outlook{overflow-x:auto}.outlook table{width:100%;border-collapse:collapse;text-align:left;overflow-wrap:normal}
.outlook th,.outlook td{padding:10px 8px;border-bottom:1px solid #e5ecea}
.outlook td{color:#066961;font-weight:600}
footer{margin-top:18px;overflow-wrap:anywhere}
@media(max-width:760px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}
main{padding:14px}article,section,header{padding:16px}.axis{width:114px}.metric{font-size:14px}}
"""

_AGE = """
const stamp=document.querySelector('time'), badge=document.getElementById('status');
function update(){
 const age=Math.floor((Date.now()-Date.parse(stamp.dateTime))/1000);
 const late=age>2*Number(stamp.dataset.period)+10 || age < -10;
 document.getElementById('age').textContent=age < -10 ? 'Проверьте часы' :
   age>=3600 ? Math.floor(age/3600)+' ч назад' : age>=60 ? Math.floor(age/60)+' мин назад' : Math.max(age,0)+' с назад';
 if(badge.dataset.live==='1'){
   badge.classList.toggle('late',late);
   badge.textContent=late?'Нет свежих данных':'● Такты поступают';
 }
}
update();setInterval(update,1000);
"""


def render(state: dict[str, Any]) -> str:
    zone = ZoneInfo(state["timezone"])

    def local(at: str) -> str:
        return datetime.fromisoformat(at).astimezone(zone).strftime("%d.%m.%Y · %H:%M:%S")

    history = state["history"]
    last = history[-1]
    running = bool(state["running"])
    cards = "".join(
        f"<article><small>{title}</small><b>{int(state[key])}</b></article>"
        for title, key in [
            ("Такты", "ticks"),
            ("Запуски", "sessions"),
            ("Пропуски", "missed"),
            ("Консолидации", "sleeps"),
        ]
    )
    axes = "".join(
        f'<div class="metric"><span class="axis">{_label(key)}</span>{_trace(history, key)}'
        f"<b>{float(value):.3f}</b></div>"
        for key, value in last["emotions"].items()
    )
    waiting = state["awaiting"]
    facts = [
        ("Режим", "Ночной" if last["night"] else "Дневной"),
        ("Настроение", _label(last["mood"])),
        ("Возврат к теме", _label(last["revisit"])),
        ("Приоритет", _label(last["priority"])),
        ("События", str(int(state["events"]))),
        ("Источники", str(int(state["sources"]))),
        ("Ожидает оценки", _label(waiting.get("action")) if waiting else "Нет"),
        ("Консолидация на такте", "Да" if last["sleep"] else "Нет"),
    ]
    details = "".join(f'<div class="metric">{title}<b>{value}</b></div>' for title, value in facts)
    interval = int(state["interval"])
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="10">
<title>Brain Core Autonomous · Наблюдение</title><style>{_STYLE}</style>
<main><header><div class="line"><h1>Brain Core Autonomous 0.1</h1>
<b id="status" data-live="{int(running)}">{"Запущено" if running else "Остановлено"}</b></div>
<p>Локальный макет без LLM · Интервал {interval} с</p>
<div class="line clock"><span>Последний такт &nbsp;
<time data-period="{interval}" datetime="{escape(last["at"])}">{local(last["at"])}</time></span>
<span id="age"></span></div></header>
<div class="stats">{cards}</div>{_synaptic(history, local)}{_impulse(last, local)}
{_private_intention(last, local)}{_opportunity(last, local)}{_significance(last)}{_return_choice(last)}{_object_search(last)}{_inspection(last)}{_retry(last)}{_competition(last)}{_content(last)}{_semantic(last)}{_verification(last)}{_reliability(last)}
{_anticipation(last, local)}{_calibration(last)}{_attribution(last)}{_selection(last)}{_discovery(last)}{_valuation(last, local)}{_affect_value(last)}{_experience(last)}
{_consolidation(state, local)}{_outlook(state, local)}<div class="grid">
<section><h2>Эмоциональное состояние</h2>
<small>Шкала от 0 до 1 · Тактов на графике — {len(history)}</small>{axes}</section>
<section><h2>Состояние и память</h2>{details}
<aside>Ночной режим определяется расписанием. Ядро может обработать накопленный опыт один раз за много ночных тактов.</aside>
</section></div><footer>Первый запуск · {local(state["started_at"])} · {escape(zone.key)} · Панель обновляется каждые 10 с</footer>
</main><script>{_AGE}</script></html>"""
