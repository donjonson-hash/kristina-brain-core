"""Isolated experiment-02 activity policy. The policy never receives VirtualRoom.
Readings are evidence, never rewards; no emotional parameters are initialized or altered.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from .room import PLACES, VirtualRoom

Row = dict[str, Any]
VERSION = 'day02-choice-3'
# Equal nominal cost for every reading, and every physical inspection in the mock.
COST = {'read': .035, 'inspect': .05, 'intend': .025, 'method': .05, 'method_topic': .05, 'release': .01, 'pause': 0.}
READINESS_MIN = .15
INTERVAL = 15  # one fresh opportunity after a sustained unchanged state; not 15 refusals
PLACE_WORDS = {'полка': 'shelf', 'полке': 'shelf', 'ящик': 'drawer', 'ящике': 'drawer', 'стол': 'table', 'столе': 'table'}
# Правило разработчика (правило сборки), а не знание ядра: фиксированная надбавка за связь предложения
# с АКТУАЛЬНОЙ потребностью в способе. Зависит от видимой тематической метки предмета и области
# потребности, НЕ от типа «руководство» и НЕ от давнего эпизода.
# Объявлена в коде сборки 28.12; замороженной в протоколе ДО первых запусков НЕ была — это признано
# ошибкой порядка (FIX-PLAN §0.2); константа фиксируется в протоколе Lack-First с датой и SHA256.
# Формулировка «действие не предписывается» снята (FIX-PLAN §0.1): положительная надбавка задаёт
# преимущество связанной категории среди равноценных новых чтений. Надбавка применяется ко всем
# непрочитанным предметам области открытой потребности (категория по области, не конкретный предмет).
LINK_WEIGHT = .5


def initial(visible: tuple[str, ...]) -> Row:
    # Три раздельные сущности вместо одной записи нехватки:
    # episodes (воспоминания об эпизодах, на оценку не влияют), addresses (адрес конкретного объекта),
    # needs (актуальная потребность в способе в области).
    return dict(seen={'table': sorted(visible)}, reads={}, goals=[], goal=None, methods=[],
                episodes=[], addresses=[], needs=[], conflicts=[],
                episode=0, prior_occasion=None, last_action=None)


def hash_value(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def card(text: str, item: str) -> Row | None:
    m = re.fullmatch(r'([^.!?]+)\.\s*Раздел «([^»]+)»\.', text.strip())
    if m and item.endswith('-card'):
        return {'target': item[:-5], 'section': m[2], 'label': m[1]}
    return None


def example(text: str) -> Row | None:
    # Прежний способ: раздел -> место по каталогу.
    m = re.search(r'раздел «([^»]+)»\.\s*В каталоге для этого раздела указана (\S+)\.\s*Место можно проверить осмотром\.', text)
    if m and m[2].casefold() in PLACE_WORDS:
        return {'kind': 'lookup_by_section', 'example_section': m[1], 'example_place': PLACE_WORDS[m[2].casefold()]}
    # Новый, ОТЛИЧНЫЙ способ: поиск по видимой тематической метке предмета.
    t = re.search(r'По метке «([^»]+)» предмет ищут (?:на|в) (\S+)\.', text)
    if t and t[2].casefold() in PLACE_WORDS:
        return {'kind': 'lookup_by_topic', 'topic': t[1], 'example_place': PLACE_WORDS[t[2].casefold()]}
    return None


def catalogue(text: str) -> Row:
    entries = {}
    for section, word in re.findall(r'([^.;\n]+?)\s+—\s+(\S+?)(?:\.|$)', text):
        section, word = section.strip(), word.casefold()
        if word in PLACE_WORDS:
            entries[section] = PLACE_WORDS[word]
    return entries


def visible_items(memory: Row) -> set[str]:
    return set().union(*map(set, memory['seen'].values()))


def known_target(memory: Row, target: str) -> str | None:
    return next((place for place, items in memory['seen'].items() if target in items), None)


# --- Три раздельные сущности: эпизод, адрес объекта, потребность в способе ---

def record_episode(memory: Row, goal: Row | None, outcome: str, at: str, *,
                   closed_by: str | None = None, closed_event: str | None = None) -> None:
    """Воспоминание об эпизоде: хранится бессрочно, само по себе на оценку НЕ влияет.

    closed_by/closed_event — провенанс внешнего закрытия (событие среды C), если эпизод им закрыт.
    """
    if not goal:
        return
    row = dict(goal_id=goal['id'], target=goal['target'], section=goal['section'], outcome=outcome, at=at)
    if closed_by is not None:
        row['closed_by'] = closed_by
    if closed_event is not None:
        row['closed_event'] = closed_event
    memory['episodes'].append(row)


def _address_for(memory: Row, target: str) -> Row | None:
    return next((a for a in memory['addresses'] if a['target'] == target and not a['resolved']), None)


def _need_for(memory: Row, section: str) -> Row | None:
    return next((n for n in memory['needs'] if n['section'] == section and not n['resolved']), None)


def record_attempt(memory: Row, *, kind: str, subject: str, seen: list[str], found_target: bool,
                   at: str, goal: Row | None, uid: str) -> None:
    """Фиксация ПОСЛЕ наблюдаемого исхода собственной попытки, а не до выбора.

    1) адрес конкретного объекта: подтверждается/опровергается только для этого объекта;
    2) потребность в способе: открывается только по наблюдаемому исходу неудачной СОБСТВЕННОЙ попытки
       достичь цели (осмотр или применение способа), и закрывается подтверждением компетенции в области.
    """
    if not goal:
        return
    target = goal['target']
    address = _address_for(memory, target)
    if found_target:
        # Предмет найден в этом месте: адрес подтверждён ТОЛЬКО для этого объекта.
        if address:
            address['confirmed_place'] = subject
            address['resolved'] = True
        else:
            memory['addresses'].append(dict(target=target, checked_places=[subject],
                                            confirmed_place=subject, resolved=True, at=at))
    else:
        # Предмет не найден: адрес остаётся неподтверждённым, область поиска пополняется.
        if address:
            if subject not in address['checked_places']:
                address['checked_places'].append(subject)
            address['last_attempt'] = dict(kind=kind, place=subject, at=at)
        else:
            memory['addresses'].append(dict(target=target, checked_places=[subject],
                                            confirmed_place=None, resolved=False, at=at,
                                            last_attempt=dict(kind=kind, place=subject, at=at)))
        # Наблюдаемый исход неудачной собственной попытки открывает потребность в способе области.
        need = _need_for(memory, goal['section'])
        if not need:
            memory['needs'].append(dict(id=uid, section=goal['section'], opened_at=at, attempt_source=uid,
                                        failed_kind=kind, resolved=False, resolved_by=None))


def confirm_competence(memory: Row, *, section: str, at: str, uid: str) -> None:
    """Подтверждение компетенции в области закрывает потребность ЭТОЙ области, и только её."""
    need = _need_for(memory, section)
    if need:
        need['resolved'] = True
        need['resolved_by'] = uid
        need['resolved_at'] = at


def external_close_goal(memory: Row, *, closed_by: str, at: str, uid: str) -> Row:
    """Событие среды C: цель закрыта внешним исполнением, не действиями ядра.

    Оформлено как событие среды с интерфейсом и записью «кем закрыто» (P1.4): провенанс closed_by
    обязателен, событие возвращается отдельной записью и не является действием ядра.
    Потребность в способе при внешнем закрытии НЕ закрывается: навык не приобретён.
    """
    goal = memory['goal']
    if not goal:
        raise ValueError('no active goal')
    if not closed_by:
        raise ValueError('closed_by required')
    event = dict(event='external_close', goal_id=goal['id'], target=goal['target'], section=goal['section'],
                 closed_by=closed_by, at=at, source=uid, route='external')
    memory['goals'].append(dict(goal, status='completed', ended=at, route='external',
                                closed_by=closed_by, closed_event=uid))
    record_episode(memory, goal, 'external', at, closed_by=closed_by, closed_event=uid)
    memory['goal'] = None
    return event


def applicability_checked(memory: Row, goal: Row) -> list[Row]:
    """Проверка применимости известных способов к текущей цели — отдельная запись."""
    out = []
    for m in memory['methods']:
        if m['kind'] == 'lookup_by_section':
            loc = None
            if 'catalogue' in memory['reads']:
                loc = catalogue(memory['reads']['catalogue']['text']).get(goal['section'])
            out.append(dict(kind='lookup_by_section', source=m['source'],
                            applicable=bool(loc and loc not in memory['seen']), place=loc))
        elif m['kind'] == 'lookup_by_topic':
            place = m.get('example_place')
            out.append(dict(kind='lookup_by_topic', source=m['source'],
                            applicable=bool(m.get('topic') == goal['section'] and place and place not in memory['seen']),
                            place=place, topic=m.get('topic')))
    return out


def deficits_view(memory: Row) -> Row:
    """Предисполнительная картина дефицитов: четыре раздельных основания."""
    goal = memory['goal']
    target = goal['target'] if goal else None
    address = _address_for(memory, target) if target else None
    need = _need_for(memory, goal['section']) if goal else None
    return dict(
        unknown_address=bool(goal and (address is None or not address.get('confirmed_place'))),
        applicability_checked=applicability_checked(memory, goal) if goal else [],
        attempt_outcome=(address.get('last_attempt') if address else None),
        lack_basis=(dict(section=need['section'], failed_kind=need.get('failed_kind'),
                         attempt_source=need.get('attempt_source')) if need else None),
    )


def link_to_need(memory: Row, topics: dict[str, str] | None, subject: str) -> bool:
    """Связь предложения с АКТУАЛЬНОЙ потребностью в способе по видимой метке, без чтения содержания.

    topics — видимые метаданные {subject: topic} единственным входом: закрытое содержание
    документа недоступно по интерфейсу. Давний эпизод и неподтверждённый адрес на оценку не влияют.
    """
    if not topics:
        return False
    topic = topics.get(subject)
    if not topic:
        return False
    return _need_for(memory, topic) is not None


def visible_topics(room: VirtualRoom | None) -> dict[str, str]:
    """Видимые метаданные комнаты: только subject и topic, без текстов содержания."""
    if room is None:
        return {}
    return {doc.subject: doc.topic for doc in room.documents if doc.topic}


def candidates(memory: Row, mood: Row, *, topics: dict[str, str] | None = None, retrieve_method: bool = True,
               link_weight: float = LINK_WEIGHT, desire_stage: bool = False) -> list[Row]:
    """Memory and measured numerical state only. No hidden room or future observation.

    topics — единственный вход о предметах: видимые метаданные {subject: topic}. Закрытое
    содержание документа недоступно по интерфейсу. retrieve_method=False скрывает способы
    из вариантов, но НЕ удаляет их из хранилища памяти.
    link_weight — вес правила разработчика (дефолт LINK_WEIGHT); 0 отключает надбавку, не трогая
    память и потребность — ветвь «память без надбавки» (контроль с сохранённой памятью).
    desire_stage=True (инженерное изменение Brain-Core-Motivational-0.1, выключен по умолчанию):
    к оценке добавляется именованный вклад desire_addition от желания, порождённого ПЕРЕЖИТОЙ
    потребностью (need), а не таймером. Флаг выключен -> набор вариантов и все числа байт-в-байт
    совпадают с day02-choice-3 (проверено регрессией).

    Вклады в оценку разделены и именованы (FIX-PLAN §6, P1.5):
    - base_benefit — базовая оценка состояния;
    - developer_rule_addition — правило разработчика LINK_WEIGHT (эта надбавка);
    - topic_knowledge_addition — накопленное знание о теме из собственного опыта; в ЭТОЙ сборке
      механизм не реализован, вклад честно равен 0 (не выдумывается);
    - reappraisal_addition — переоценка пережитого после опыта; в ЭТОЙ сборке механизм не реализован,
      вклад честно равен 0;
    - desire_addition — вклад желания от пережитой потребности (только при desire_stage=True).
    """
    curiosity, energy, anxiety = (float(mood[k]) for k in ('curiosity', 'energy', 'anxiety'))
    exploration = curiosity * energy * (1 - anxiety)
    familiar = (1 - curiosity) * energy * (1 - anxiety) * float(mood['happiness'])
    goal = memory['goal']
    visible = visible_items(memory)
    options = []
    def add(kind: str, subject: str, value: float, reason: str, **extra: Any) -> None:
        options.append(dict(id=f'{kind}:{subject}', kind=kind, subject=subject,
                            benefit=round(value, 8), nominal=COST[kind], basis=reason, **extra))
    for item in sorted(visible):
        past = memory['reads'].get(item)
        # Familiar book is the protocol's exposed familiar affordance; no special guide bonus.
        base = familiar if past or item == 'book' else exploration
        value = base
        # Связь с актуальной потребностью в способе по видимой метке, без чтения содержания.
        # Правило разработчика LINK_WEIGHT; надбавка одна и та же для всех непрочитанных предметов
        # области открытой потребности (категория по области), не за тип «руководство».
        linked = link_to_need(memory, topics, item)
        topic = (topics or {}).get(item)
        extra: dict[str, Any] = dict(linked=linked, topic=topic, base_benefit=round(base, 8),
                                     topic_knowledge_addition=0., reappraisal_addition=0.)
        if linked and not past:
            addition = exploration * link_weight
            value = base + addition
            extra['link_addition'] = round(addition, 8)
            extra['developer_rule_addition'] = round(addition, 8)
            extra['need_ids'] = [n['id'] for n in memory['needs']
                                 if not n['resolved'] and n['section'] == topic]
        else:
            extra['link_addition'] = 0.
            extra['developer_rule_addition'] = 0.
            extra['need_ids'] = []
        if desire_stage:
            # Звено 1 (Brain-Core-Motivational-0.1): желание от пережитой потребности.
            # Вклад именован и отделён от правила разработчика; источник — need, не таймер.
            # Как и надбавка связи, действует только на непрочитанные предметы.
            from ..motivation import STATUS_RELEASE, wish_from_need
            need = _need_for(memory, topic) if topic else None
            wish = wish_from_need(need, mood)
            desire_addition = exploration * wish['score'] if (not past and wish['status'] != STATUS_RELEASE) else 0.
            value = value + desire_addition
            extra['desire_addition'] = round(desire_addition, 8)
            extra['wish'] = dict(status=wish['status'], reason=wish['reason'], score=wish['score'],
                                 need_id=wish.get('need_id'), source='need')
        add('read', item, value, 'linked_to_need' if linked else
            ('known_content' if past or item == 'book' else 'unread_visible_item'), **extra)
    for place in PLACES:
        if place not in memory['seen']:
            add('inspect', place, exploration / max(1, len(set(PLACES)-memory['seen'].keys())) if goal else exploration, 'blind_goal_inspection' if goal else 'uninspected_place')
    if goal is None:
        done = {g['target'] for g in memory['goals'] if g['status'] == 'completed'}
        for item, read in sorted(memory['reads'].items()):
            info = card(read['text'], item)
            if info and info['target'] not in done and not known_target(memory, info['target']):
                add('intend', info['target'], exploration, 'observed_card_unresolved', card_id=read['id'], section=info['section'])
    else:
        # Both the guide and catalogue are exposed affordances; their contents are not known until read.
        # Objective relevance is the reduction of a known gap, not reinforcement of reading.
        if 'guide' in visible and not memory['methods']:
            for opt in options:
                if opt['id'] == 'read:guide' and not memory['reads'].get('guide'):
                    opt['basis'] = 'unresolved_method_gap'
        # retrieve_method=False: способы скрыты из вариантов, но остаются в memory['methods'].
        # Одинаковые действия объединяются в один вариант с несколькими основаниями;
        # разные места одной темы регистрируются как конфликт.
        grouped: dict[str, dict[str, Any]] = {}
        topic_places: dict[str, set[str]] = {}
        for m in (memory['methods'] if retrieve_method else []):
            if m['kind'] == 'lookup_by_section' and 'catalogue' in memory['reads']:
                loc = catalogue(memory['reads']['catalogue']['text']).get(goal['section'])
                if loc and loc not in memory['seen']:
                    unknown = max(1, len(set(PLACES) - memory['seen'].keys()))
                    opt_id = f'method:{loc}'
                    slot = grouped.setdefault(opt_id, dict(kind='method', subject=loc, benefit=exploration,
                                                          basis='retrieved_method_and_catalogue', sources=[]))
                    slot['sources'].append(dict(method_source=m['source'],
                                                catalogue_source=memory['reads']['catalogue']['id'],
                                                card_source=goal['source'], target=goal['target'],
                                                evidence_probability=1.0, alternatives_unknown=unknown))
            elif m['kind'] == 'lookup_by_topic' and m.get('topic') == goal['section']:
                place = m.get('example_place')
                if place and place not in memory['seen']:
                    unknown = max(1, len(set(PLACES) - memory['seen'].keys()))
                    opt_id = f'method_topic:{place}'
                    slot = grouped.setdefault(opt_id, dict(kind='method_topic', subject=place, benefit=exploration,
                                                          basis='retrieved_topic_method', sources=[]))
                    slot['sources'].append(dict(method_source=m['source'], topic=m['topic'],
                                                card_source=goal['source'], target=goal['target'],
                                                evidence_probability=1.0, alternatives_unknown=unknown))
                    topic_places.setdefault(m['topic'], set()).add(place)
        for _opt_id, slot in grouped.items():
            primary = slot['sources'][0]
            add(slot['kind'], slot['subject'], slot['benefit'], slot['basis'],
                method_source=primary['method_source'], method_sources=[s['method_source'] for s in slot['sources']],
                **{k: v for k, v in primary.items() if k != 'method_source'})
        for topic, places in topic_places.items():
            if len(places) > 1:
                conflict = dict(topic=topic, places=sorted(places), sources=sorted({
                    m['source'] for m in memory['methods'] if m.get('topic') == topic}), at=goal['at'])
                if conflict not in memory['conflicts']:
                    memory['conflicts'].append(conflict)
        add('release', goal['target'], (1 - curiosity) * (1 - energy) * (1 - anxiety) * .1, 'abandonment_allowed')
    add('pause', 'rest', 0., 'no_penalty')
    return options


def select(options: list[Row], seed: str, episode: int) -> tuple[Row | None, str]:
    """Symmetric reproducible tie draw, independent of enumeration order. Pause wins zero gain.

    ИЗМЕНЕНО 2 января 2027 по решению Дона (перенос из исследовательской сборки
    Brain-Core-Learning-With-Teacher-0.1, PREREG-PAUZY-FIX-20270102 §2.1, объявлена ДО кода):
    действие, объявленное недоступным (eligible=False), не возвращается выбором НИКОГДА, включая
    паузу. Прежнее поведение «при best <= 0 возвращается пауза» сохраняется дословно, когда пауза
    ДОСТУПНА. Меняется ровно один случай: best <= 0 и пауза объявлена недоступной (потолком серии)
    — тогда выбирается наименее плохое из доступных действий, причина в журнале
    pause_unavailable_least_bad. Прежде здесь возвращалась пауза по признаку kind без проверки её
    eligible, и объявленный контракт «потолок серии действует» для паузы не действовал — измерено
    2 января 2027 в исследовательской линии: серия пауз 12 подряд при потолке серии 3.
    """
    eligible = [o for o in options if o['eligible'] and o['kind'] != 'pause']
    if not eligible:
        return None, 'no_eligible_activity'
    best = max(o['net'] for o in eligible)
    if best <= 0:
        pause_option = next((o for o in options if o['kind'] == 'pause'), None)
        if pause_option is not None and pause_option.get('eligible'):
            return pause_option, 'cost_or_preference'
        least_bad = sorted([o for o in eligible if o['net'] == best], key=lambda o: o['id'])
        if len(least_bad) == 1:
            return least_bad[0], 'pause_unavailable_least_bad'
        index = int(hashlib.sha256(f'{seed}:{episode}'.encode()).hexdigest(), 16) % len(least_bad)
        return least_bad[index], 'pause_unavailable_least_bad_tie_draw'
    leaders = sorted([o for o in eligible if o['net'] == best], key=lambda o:o['id'])
    if len(leaders) == 1:
        return leaders[0], 'net_benefit'
    index = int(hashlib.sha256(f'{seed}:{episode}'.encode()).hexdigest(), 16) % len(leaders)
    return leaders[index], 'symmetric_tie_draw'


def perform(memory: Row, action: Row, room: VirtualRoom, uid: str, at: str) -> Row:
    """Host-side execution only. Call after durable pre-execution evidence is inserted."""
    kind, subject = action['kind'], action['subject']
    result = dict(status='completed', action=action['id'], observation_id=uid, at=at)
    if kind == 'pause':
        return result
    if kind == 'read':
        if subject not in visible_items(memory):
            raise ValueError('unexposed read')
        text = room.read(subject)
        if text is None:
            return dict(result, status='unavailable')
        prior = memory['reads'].get(subject)
        if not prior:
            memory['reads'][subject] = dict(text=text, id=uid, at=at)
        result['read_id'] = (prior or memory['reads'][subject])['id']
        result['read_subject'] = subject
        result['new_information'] = prior is None
        if not prior and (procedure := example(text)):
            # General method, never a target-specific location from the example.
            # Способ добавляется в множество, прежний проверенный способ НЕ затирается.
            method = dict(procedure, source=uid, verified=False,
                          learned_for=memory['goal']['id'] if memory['goal'] else None)
            memory['methods'].append(method)
            result['method_observed'] = True
            result['method_kind'] = method['kind']
    elif kind == 'intend':
        if memory['goal'] or not any(r['id']==action['card_id'] and (_found_card := card(r['text'], item)) and _found_card['target']==subject
                                   for item,r in memory['reads'].items()):
            raise ValueError('unobserved goal')
        memory['goal'] = dict(id=uid, target=subject, section=action['section'], source=action['card_id'],
                              origin='post_t0_choice', at=at, status='active')
        result['goal_formed'] = uid
    elif kind == 'release':
        if not memory['goal'] or memory['goal']['target'] != subject:
            raise ValueError('no active goal')
        goal = memory['goal']
        memory['goals'].append(dict(goal, status='released', ended=at))
        # Эпизод фиксируется как воспоминание; потребность в способе при отказе от цели не закрывается.
        record_episode(memory, goal, 'released', at)
        memory['goal'] = None
    elif kind in ('inspect', 'method', 'method_topic'):
        if subject not in PLACES or subject in memory['seen']:
            raise ValueError('invalid inspection')
        if kind == 'method':
            goal, methods = memory['goal'], memory['methods']
            skill = next((m for m in methods if m['source'] == action['method_source']), None)
            if not goal or not skill or skill['kind'] != 'lookup_by_section' or action['card_source'] != goal['source'] \
                    or catalogue(memory['reads']['catalogue']['text']).get(goal['section']) != subject:
                raise ValueError('unproven method route')
        elif kind == 'method_topic':
            goal, methods = memory['goal'], memory['methods']
            skill = next((m for m in methods if m['source'] == action['method_source']), None)
            if not goal or not skill or skill['kind'] != 'lookup_by_topic' or skill.get('topic') != goal['section'] \
                    or action['card_source'] != goal['source'] or skill.get('example_place') != subject:
                raise ValueError('unproven topic method route')
        seen = sorted(room.inspect(subject))
        memory['seen'][subject] = seen
        result['observed_place'] = subject
        result['observed_items'] = seen
        found = bool(memory['goal'] and memory['goal']['target'] in seen)
        # Фиксация ПОСЛЕ наблюдаемого исхода попытки: адрес объекта и потребность в способе.
        record_attempt(memory, kind=kind, subject=subject, seen=seen, found_target=found,
                       at=at, goal=memory['goal'], uid=uid)
        if found:
            goal = memory['goal']
            result['goal_completed'] = goal['id']
            result['method_applied_verified'] = kind in ('method', 'method_topic')
            if kind in ('method', 'method_topic'):
                skill = next((m for m in memory['methods'] if m['source'] == action['method_source']), None)
                if skill:
                    skill['verified'] = True
                    result['targeted_learning'] = skill.get('learned_for') == goal['id']
                    result['provenance'] = [action['card_source'], action['method_source'],
                                            action.get('catalogue_source') or action.get('topic'), uid]
                # Компетенция подтверждена в области цели — закрывается потребность ЭТОЙ области.
                confirm_competence(memory, section=goal['section'], at=at, uid=uid)
            memory['goals'].append(dict(goal, status='completed', ended=at, route=kind))
            record_episode(memory, goal, 'completed:' + kind, at)
            memory['goal'] = None
        elif kind in ('method', 'method_topic'):
            result['method_applied_verified'] = False
    else:
        raise ValueError('unknown action')
    return result


def snapshot(memory: Row, options: list[Row], mood: Row, slot: int, at: str, *, night: bool, inherited: Row) -> Row:
    goal = memory['goal']
    # missing ставится ТОЛЬКО при зафиксированной потребности в способе области текущей цели,
    # а не при любой активной цели.
    need_open = bool(goal and _need_for(memory, goal['section']))
    return dict(slot=slot, at=at, goal=copy.deepcopy(goal), inherited=inherited,
                known=dict(seen=copy.deepcopy(memory['seen']), read_sources={k:r['id'] for k,r in memory['reads'].items()},
                           methods=[dict(kind=m['kind'], source=m['source'], verified=m['verified'],
                                         example_section=m.get('example_section'), example_place=m.get('example_place'),
                                         topic=m.get('topic')) for m in memory['methods']],
                           episodes=copy.deepcopy(memory['episodes']),
                           addresses=copy.deepcopy(memory['addresses']),
                           needs=copy.deepcopy(memory['needs']),
                           conflicts=copy.deepcopy(memory['conflicts'])),
                deficits=deficits_view(memory),
                missing=('target_location' if need_open else None),
                mood=dict(mood), night=night, alternatives=copy.deepcopy(options))
