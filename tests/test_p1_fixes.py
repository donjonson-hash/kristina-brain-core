"""Тесты правок P1.2–P1.5 по ревью REVIEW-LACK-FIRST-0.1-ZAI.md (30.12.2026).

Только синтетические комнаты и mood-фикстуры; в реальный опыт ничего не пишется.
Прогоны опыта до заморозки протокола не выполняются (гейт FIX-PLAN §8.4) — здесь только
юнит-проверки механизма: событие C с интерфейсом, разделение вкладов в pre, ветви
«память без надбавки» и конструкция D0 с одинаковым C.
"""
import copy
import unittest

from kristina_brain.autonomous.day02 import ROOM
from kristina_brain.autonomous.day02_choice import (
    LINK_WEIGHT,
    candidates,
    external_close_goal,
    initial,
    perform,
    record_attempt,
    visible_topics,
)
from kristina_brain.autonomous.room import VirtualRoom

MOOD = dict(curiosity=.8, energy=.8, anxiety=.1, happiness=.5)


def linked_room():
    room = copy.deepcopy(ROOM)
    room['table'] = list(room['table']) + ['note-linked', 'note-other']
    room['documents'] = list(room['documents']) + [
        dict(subject='note-linked', text='Заметка о письмах.', topic='Живопись'),
        dict(subject='note-other', text='Заметка о музыке.', topic='Музыка')]
    return VirtualRoom.model_validate(room)


def need_open(mem, section='Живопись') -> None:
    mem['needs'] = [dict(id='n0', section=section, opened_at='t0', attempt_source='f0',
                         failed_kind='inspect', resolved=False, resolved_by=None)]


class ExternalCloseEventTests(unittest.TestCase):
    """P1.4: событие C — событие среды с интерфейсом и записью «кем закрыто»."""

    def test_external_close_records_provenance_and_keeps_need(self):
        mem = initial(('book', 'letter-card'))
        letter = dict(id='g0', target='letter', section='Эпистолярное', source='c0',
                      origin='post_t0_choice', at='t0', status='active')
        mem['goal'] = letter
        record_attempt(mem, kind='inspect', subject='drawer', seen=['junk'], found_target=False,
                       at='t1', goal=letter, uid='f1')
        self.assertEqual(len(mem['needs']), 1)

        event = external_close_goal(mem, closed_by='external:other_person', at='t2', uid='C1')

        # Событие среды: отдельная запись с провенансом, не действие ядра.
        self.assertEqual(event['event'], 'external_close')
        self.assertEqual(event['closed_by'], 'external:other_person')
        self.assertEqual(event['goal_id'], 'g0')
        self.assertEqual(event['route'], 'external')
        # Цель закрыта внешне, «кем закрыто» записано и в цели, и в эпизоде.
        self.assertIsNone(mem['goal'])
        self.assertEqual(mem['goals'][-1]['status'], 'completed')
        self.assertEqual(mem['goals'][-1]['closed_by'], 'external:other_person')
        self.assertEqual(mem['goals'][-1]['closed_event'], 'C1')
        self.assertEqual(mem['episodes'][-1]['outcome'], 'external')
        self.assertEqual(mem['episodes'][-1]['closed_by'], 'external:other_person')
        # Навык не приобретён: потребность остаётся незакрытой.
        self.assertFalse(mem['needs'][0]['resolved'])

    def test_external_close_requires_goal_and_closed_by(self):
        mem = initial(('book',))
        with self.assertRaises(ValueError):
            external_close_goal(mem, closed_by='external:x', at='t1', uid='C1')
        mem['goal'] = dict(id='g0', target='letter', section='Эпистолярное', source='c0',
                           origin='post_t0_choice', at='t0', status='active')
        with self.assertRaises(ValueError):
            external_close_goal(mem, closed_by='', at='t1', uid='C1')


class PreContributionsTests(unittest.TestCase):
    """P1.5: вклады в оценку разделены и именованы; нереализованные — честные нули."""

    def test_named_contributions_and_honest_zeros(self):
        room = linked_room()
        mem = initial(room.inspect('table'))
        need_open(mem)
        opts = {o['id']: o for o in candidates(mem, MOOD, topics=visible_topics(room))}
        linked = opts['read:note-linked']
        # Правило разработчика видно под своим именем и совпадает с прежним link_addition.
        self.assertGreater(linked['developer_rule_addition'], 0)
        self.assertAlmostEqual(linked['developer_rule_addition'], linked['link_addition'], places=8)
        self.assertAlmostEqual(linked['base_benefit'] + linked['developer_rule_addition'],
                               linked['benefit'], places=6)
        # Нереализованные вклады — явные нули, а не выдуманные числа.
        self.assertEqual(linked['topic_knowledge_addition'], 0.)
        self.assertEqual(linked['reappraisal_addition'], 0.)
        # Несвязанный предмет: все добавки нулевые, база = benefit.
        other = opts['read:note-other']
        self.assertEqual(other['developer_rule_addition'], 0.)
        self.assertEqual(other['topic_knowledge_addition'], 0.)
        self.assertEqual(other['reappraisal_addition'], 0.)
        self.assertAlmostEqual(other['base_benefit'], other['benefit'], places=8)

    def test_contributions_land_in_pre_record(self):
        from kristina_brain.autonomous.day02_choice import snapshot
        room = linked_room()
        mem = initial(room.inspect('table'))
        need_open(mem)
        mem['goal'] = dict(id='g0', target='album', section='Живопись', source='c1',
                           origin='post_t0_choice', at='t0', status='active')
        opts = candidates(mem, MOOD, topics=visible_topics(room))
        pre = snapshot(mem, opts, MOOD, 1, 't1', night=False, inherited=[])
        alt = next(o for o in pre['alternatives'] if o['id'] == 'read:note-linked')
        self.assertIn('developer_rule_addition', alt)
        self.assertIn('topic_knowledge_addition', alt)
        self.assertIn('reappraisal_addition', alt)


class MemoryWithoutBonusTests(unittest.TestCase):
    """Ветвь «память без надбавки»: память и потребность сохранены, надбавка отключена."""

    def test_link_weight_zero_keeps_memory_and_need(self):
        room = linked_room()
        mem = initial(room.inspect('table'))
        need_open(mem)
        before = copy.deepcopy(mem)
        opts = {o['id']: o for o in candidates(mem, MOOD, topics=visible_topics(room), link_weight=0.)}
        linked = opts['read:note-linked']
        # Потребность на месте и предмет всё ещё помечен как связанный, но надбавки нет.
        self.assertTrue(linked['linked'])
        self.assertEqual(linked['need_ids'], ['n0'])
        self.assertEqual(linked['link_addition'], 0.)
        self.assertEqual(linked['developer_rule_addition'], 0.)
        self.assertAlmostEqual(linked['benefit'], linked['base_benefit'], places=8)
        # Связанный и несвязанный предметы равны — надбавка была единственным различием.
        self.assertAlmostEqual(linked['benefit'], opts['read:note-other']['benefit'], places=8)
        # Память не изменилась.
        self.assertEqual(mem, before)
        # С дефолтным весом надбавка возвращается.
        opts_on = {o['id']: o for o in candidates(mem, MOOD, topics=visible_topics(room))}
        self.assertAlmostEqual(opts_on['read:note-linked']['benefit'],
                               opts_on['read:note-other']['benefit'] * (1 + LINK_WEIGHT), places=6)


class RealD0WithSameCTests(unittest.TestCase):
    """P1.2: настоящий D0 — сопоставимая задача, тот же C, единственный фактор различия — потребность.

    Конструкция: в обеих ветвях одна и та же цель letter из одной карточки, одно и то же
    внешнее закрытие C (тот же closed_by, тот же момент), одинаковые меню/seed/осмотры/чтения.
    В D неудачная собственная попытка была при АКТИВНОЙ цели -> потребность открыта.
    В D0 та же попытка была ДО формирования цели -> record_attempt не открывает потребность
    (в day02-choice-3 попытка без активной цели потребность не создаёт).
    Остановочные различия объявлены явно (см. PROTOCOL-LACK-FIRST, §ветви): порядок двух
    действий и запись неподтверждённого адреса, создаваемая тем же вызовом record_attempt;
    адрес в расчёт оценки и выбора не входит (проверено по коду candidates/select).
    """

    def _run_arm(self, attempt_before_goal: bool):
        room = copy.deepcopy(ROOM)
        room['table'] = list(room['table'])
        room['documents'] = list(room['documents'])
        room = VirtualRoom.model_validate(room)
        mem = initial(room.inspect('table'))
        mem['seen']['table'] = sorted(room.table)

        def act(action_id, uid):
            opts = {o['id']: o for o in candidates(mem, MOOD, topics=visible_topics(room))}
            action = opts[action_id]
            action = dict(action, eligible=True, cost=action['nominal'],
                          net=round(action['benefit'] - action['nominal'], 8), block=None)
            return perform(mem, action, room, uid, f't{uid}')

        room = VirtualRoom.model_validate(dict(
            room_id='d0arm', table=['book', 'catalogue', 'letter-card'], drawer=['junk'],
            shelf=['stuff'],
            documents=[dict(subject='book', text='Книга.'),
                       dict(subject='catalogue', text='География — полка. Живопись — ящик.'),
                       dict(subject='letter-card', text='Письмо. Раздел «Эпистолярное».')]))
        mem = initial(room.inspect('table'))

        # uid закреплены за РОЛЬЮ действия, а не за порядком: в парном дизайне D и D0
        # цель формируется в одном и том же слоте, поэтому goal_id обязан совпадать.
        if attempt_before_goal:
            # D0: осмотр ящика ДО формирования цели — наблюдаемый исход попытки есть,
            # но активной цели нет, поэтому потребность не открывается.
            act('inspect:drawer', 'attempt')
            act('read:letter-card', 'card')
            act('intend:letter', 'goal')
        else:
            # D: карточка -> цель -> неудачный осмотр при активной цели -> потребность открыта.
            act('read:letter-card', 'card')
            act('intend:letter', 'goal')
            act('inspect:drawer', 'attempt')
        letter = mem['goal']
        self.assertEqual(letter['target'], 'letter')
        # Одинаковое C в обеих ветвях: тот же closed_by, тот же момент, тот же интерфейс.
        event = external_close_goal(mem, closed_by='external:other_person', at='tC', uid='C1')
        return mem, event

    def test_d_and_d0_differ_only_in_need_and_declared_address(self):
        d_mem, d_event = self._run_arm(attempt_before_goal=False)
        d0_mem, d0_event = self._run_arm(attempt_before_goal=True)

        # C одинаковым событием: то же «кем закрыто», тот же момент, тот же исход.
        self.assertEqual(d_event, d0_event)
        for key in ('seen', 'reads'):
            self.assertEqual(d_mem[key], d0_mem[key])
        self.assertEqual(d_mem['goals'], d0_mem['goals'])
        self.assertEqual(d_mem['episodes'], d0_mem['episodes'])
        # Резерв/эпизод выровнены: одинаковое число действий одинаковой стоимости до C.
        # (стоимости одинаковы по построению: read+intend+inspect в обеих ветвях)
        self.assertEqual(d_mem['episode'], d0_mem['episode'])

        # Единственный содержательный фактор: потребность открыта только в D.
        self.assertEqual(len(d_mem['needs']), 1)
        self.assertEqual(d_mem['needs'][0]['section'], 'Эпистолярное')
        self.assertFalse(d_mem['needs'][0]['resolved'])
        self.assertEqual(d0_mem['needs'], [])

        # Объявленное остаточное различие: неподтверждённый адрес письма создаётся
        # тем же вызовом record_attempt и присутствует только в D; в оценку не входит.
        self.assertEqual(len(d_mem['addresses']), 1)
        self.assertEqual(d0_mem['addresses'], [])
        room = VirtualRoom.model_validate(ROOM)
        opts_d = {o['id']: o for o in candidates(d_mem, MOOD, topics=visible_topics(room))}
        opts_d0 = {o['id']: o for o in candidates(d0_mem, MOOD, topics=visible_topics(room))}
        # Различие в оценке сводится к надбавке по потребности; адрес ничего не добавляет.
        for oid in ('read:book', 'read:catalogue', 'read:letter-card'):
            self.assertEqual(opts_d[oid]['benefit'], opts_d0[oid]['benefit'], oid)

    def test_d0_offer_gets_no_link_bonus(self):
        # После C предложение с меткой области потребности: в D надбавка есть, в D0 — нет.
        d_mem, _ = self._run_arm(attempt_before_goal=False)
        d0_mem, _ = self._run_arm(attempt_before_goal=True)
        room = copy.deepcopy(ROOM)
        room['table'] = list(room['table']) + ['note-linked']
        room['documents'] = list(room['documents']) + [
            dict(subject='note-linked', text='Свежая заметка.', topic='Эпистолярное')]
        room = VirtualRoom.model_validate(room)
        d_mem['seen']['table'] = sorted(set(d_mem['seen']['table']) | set(room.table))
        d0_mem['seen']['table'] = sorted(set(d0_mem['seen']['table']) | set(room.table))
        od = {o['id']: o for o in candidates(d_mem, MOOD, topics=visible_topics(room))}
        od0 = {o['id']: o for o in candidates(d0_mem, MOOD, topics=visible_topics(room))}
        self.assertTrue(od['read:note-linked']['linked'])
        self.assertGreater(od['read:note-linked']['benefit'], od0['read:note-linked']['benefit'])
        self.assertFalse(od0['read:note-linked']['linked'])
        self.assertEqual(od0['read:note-linked']['developer_rule_addition'], 0.)
        # C не породил выбор руководства автоматически: это лишь изменение оценки.
        self.assertNotIn('goal', od['read:note-linked'])


if __name__ == '__main__':
    unittest.main()
