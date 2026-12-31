"""Тесты мотивационного контура Brain-Core-Motivational-0.1 (три звена, 30.12.2026).

Только синтетические входы; живые данные и службы не затрагиваются.
Проверяются: звено 1 (желание от пережитой потребности, не от таймера), звено 2 (замкнутый
цикл ошибка предсказания -> прогноз -> рефлексия -> желание), звено 3 (гейт с подтверждением
приёма и достижимым гистерезисом), правки дефектов А1-А3, разведение deficit/need, и регрессия:
при выключенном desire_stage поведение day02-choice-3 не меняется.
"""
import copy
import unittest

from kristina_brain.autonomous.day02 import ROOM
from kristina_brain.autonomous.day02_choice import candidates, initial, visible_topics
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.motivation import (
    STATUS_HOLD,
    STATUS_RELEASE,
    STATUS_WISH,
    ActionInitiationGate,
    GateParams,
    MotivationParams,
    advance,
    close_loop,
    consume,
    from_expectation_state,
    initial_state,
    wish_from_need,
)

MOOD = dict(curiosity=0.8, energy=0.7, anxiety=0.1, happiness=0.5)
NEED_OPEN = dict(id='n1', section='Эпистолярное', opened_at='t0', attempt_source='f0',
                 failed_kind='inspect', resolved=False, resolved_by=None)
NEED_CLOSED = dict(NEED_OPEN, resolved=True, resolved_by='apply1')


def room_with_linked():
    room = copy.deepcopy(ROOM)
    room['table'] = list(room['table']) + ['note-linked']
    room['documents'] = list(room['documents']) + [
        dict(subject='note-linked', text='Заметка о письмах.', topic='Эпистолярное')]
    return VirtualRoom.model_validate(room)


class LinkOneDesireFromNeedTests(unittest.TestCase):
    """Звено 1: желание рождается из пережитой потребности, а не из таймера (А1)."""

    def test_no_need_no_desire_even_with_high_curiosity(self):
        for need in (None, NEED_CLOSED):
            w = wish_from_need(need, MOOD)
            self.assertEqual(w['status'], STATUS_RELEASE)
            self.assertEqual(w['reason'], 'no_open_need')
            self.assertEqual(w['score'], 0.0)

    def test_open_need_with_curiosity_gives_wish(self):
        w = wish_from_need(NEED_OPEN, MOOD)
        self.assertEqual(w['status'], STATUS_WISH)
        self.assertEqual(w['reason'], 'interest')
        self.assertGreater(w['score'], 0)
        self.assertEqual(w['need_id'], 'n1')
        self.assertEqual(w['need_section'], 'Эпистолярное')

    def test_low_curiosity_gives_release_not_wish(self):
        w = wish_from_need(NEED_OPEN, dict(curiosity=0.05, energy=0.7, anxiety=0.1))
        self.assertEqual(w['status'], STATUS_RELEASE)
        self.assertEqual(w['reason'], 'low_interest')

    def test_hold_when_uncertain(self):
        # интерес выше минимума, но итоговый счёт ниже порога желания
        w = wish_from_need(NEED_OPEN, dict(curiosity=0.35, energy=0.35, anxiety=0.9))
        self.assertEqual(w['status'], STATUS_HOLD)
        self.assertEqual(w['reason'], 'uncertainty')

    def test_no_spontaneous_desire_in_idle(self):
        # А1: без потребности желание не растёт сколь угодно долго (в оригинале росло с t=7 с).
        st = initial_state()
        for _ in range(5000):  # 100 с модельного времени
            st = advance(st, need=None, mood=MOOD, dt=0.02)
        self.assertEqual(st['desire'], 0.0)
        self.assertEqual(st['intent'], 0.0)
        self.assertEqual(st['plan'], 0.0)
        # объявленный извне дефицит сам по себе желания не даёт (w_deficit=0 по умолчанию)
        st = initial_state()
        for _ in range(5000):
            st = advance(st, need=None, mood=MOOD, dt=0.02, deficit=1.0)
        self.assertEqual(st['desire'], 0.0)
        # и даже при явно включённом w_deficit вклад именован отдельно
        p = MotivationParams(w_deficit=0.5)
        w = wish_from_need(None, MOOD, deficit=1.0, params=p)
        self.assertEqual(w['status'], STATUS_RELEASE)
        self.assertEqual(w['from_deficit'], 0.0)  # нет потребности -> нет желания вовсе

    def test_hierarchy_desire_intent_plan_and_bibo(self):
        st = initial_state()
        for _ in range(200):
            st = advance(st, need=NEED_OPEN, mood=MOOD, dt=0.02)
        self.assertGreater(st['desire'], 0.2)
        self.assertGreater(st['intent'], 0.0)
        self.assertGreater(st['plan'], 0.0)
        # BIBO: при экстремальных входах состояния остаются в [0, 1]
        st = initial_state()
        for _ in range(2000):
            st = advance(st, need=NEED_OPEN, mood=dict(curiosity=1.0, energy=1.0, anxiety=0.0),
                         dt=0.02, reflection=1.0, prediction_error=1.0, deficit=1.0)
        for key in ('desire', 'intent', 'plan', 'reflect'):
            self.assertTrue(0.0 <= st[key] <= 1.0, key)

    def test_consume_on_failure_too(self):
        # А3: расход при любом исходе, не только при успехе.
        st = dict(desire=0.8, intent=0.6, plan=0.5, reflect=0.2, t=1.0)
        failed = consume(st, success=False)
        won = consume(st, success=True)
        self.assertLess(failed['desire'], 0.8)
        self.assertLess(won['desire'], 0.8)
        self.assertEqual(failed['consumed_after'], 'failure')


class LinkTwoPredictionLoopTests(unittest.TestCase):
    """Звено 2: ошибка предсказания -> прогноз -> рефлексия -> желание, через beliefs."""

    def test_loop_closes_from_belief_and_error(self):
        belief = dict(positive=1, negative=1, probability=0.5)
        out = close_loop(belief=belief, prediction_error=0.4, mood=MOOD, need=NEED_OPEN)
        self.assertEqual(out['updated_prediction'], 0.5)  # прогноз берётся из belief
        self.assertEqual(out['prediction_error'], 0.4)
        self.assertGreater(out['reflection'], 0.0)
        self.assertGreater(out['reflection_signal'], 0.0)
        self.assertEqual(out['belief_counts'], dict(positive=1, negative=1))
        self.assertEqual(out['desire']['status'], STATUS_WISH)

    def test_strong_error_strengthens_reflection_and_desire(self):
        belief = dict(positive=0, negative=2, probability=0.25)
        weak = close_loop(belief=belief, prediction_error=0.05, mood=MOOD, need=NEED_OPEN)
        strong = close_loop(belief=belief, prediction_error=0.45, mood=MOOD, need=NEED_OPEN)
        self.assertGreater(strong['reflection'], weak['reflection'])
        self.assertGreater(strong['desire']['from_reflection'], weak['desire']['from_reflection'])
        self.assertEqual(strong['updated_prediction'], 0.25)

    def test_loop_without_need_gives_no_desire(self):
        # замыкание цикла не самовозбуждает: без потребности желания нет
        belief = dict(positive=1, negative=0, probability=0.667)
        out = close_loop(belief=belief, prediction_error=0.5, mood=MOOD, need=None)
        self.assertEqual(out['desire']['status'], STATUS_RELEASE)
        self.assertGreater(out['reflection'], 0.0)  # рефлексия есть, желания нет

    def test_reads_expectations_state_format(self):
        # формат expectations.resolve: beliefs[key]={positive,negative,probability},
        # history[-1]['prediction_error']
        state = dict(beliefs={'k': dict(positive=2, negative=1, probability=0.6)},
                     history=[dict(key='k', prediction_error=-0.4, outcome='occurred')])
        got = from_expectation_state(state, 'k')
        self.assertEqual(got['belief']['probability'], 0.6)
        self.assertEqual(got['prediction_error'], -0.4)
        empty = from_expectation_state(dict(beliefs={}, history=[]), 'k')
        self.assertIsNone(empty['belief'])
        self.assertIsNone(empty['prediction_error'])


class LinkThreeActionGateTests(unittest.TestCase):
    """Звено 3: гейт инициации с подтверждением приёма и достижимым гистерезисом."""

    def _drive_until_trigger(self, gate, dt=0.02, limit=500):
        now = 0.0
        for _ in range(limit):
            now += dt
            gate.update(dt, now, desire=0.6, intent=0.4, plan=0.3)
            prop = gate.propose()
            if prop is not None:
                return prop, now
        return None, now

    def test_proposal_once_and_requires_ack(self):
        gate = ActionInitiationGate()
        prop, now = self._drive_until_trigger(gate)
        self.assertIsNotNone(prop)
        # повторный опрос НЕ выдаёт то же предложение (в оригинале — 245 раз за 8 с)
        self.assertIsNone(gate.propose())
        self.assertTrue(gate.awaiting_ack)
        self.assertTrue(gate.acknowledge())
        self.assertFalse(gate.awaiting_ack)
        self.assertFalse(gate.acknowledge())  # повторное подтверждение невозможно

    def test_hysteresis_is_reachable(self):
        # А2: короткий всплеск -> коммитмент -> спад входа -> отмена гистерезисом.
        gate = ActionInitiationGate(GateParams(commit_consume=0.35))
        now = 0.0
        for _ in range(500):
            now += 0.02
            gate.update(0.02, now, desire=0.6, intent=0.4, plan=0.3)
            if gate.committed:
                break
        self.assertTrue(gate.committed)
        prop = gate.propose()
        self.assertIsNotNone(prop)
        gate.acknowledge()
        # вход исчез полностью
        cancelled = None
        for _ in range(500):
            now += 0.02
            gate.update(0.02, now, desire=0.0, intent=0.0, plan=0.0)
            if not gate.committed:
                cancelled = gate.last_reason
                break
        self.assertEqual(cancelled, 'hysteresis_cancelled')

    def test_sustained_drive_holds_commitment(self):
        # Поймано прогоном 30.12.2026: commit_consume ронял X ниже порога отпускания и
        # коммитмент снимался мгновенно при живом входе (8 срабатываний за 8 с).
        # Теперь живой вход держит коммитмент: гистерезис срабатывает только при угасшем входе.
        gate = ActionInitiationGate()
        now = 0.0
        for _ in range(500):
            now += 0.02
            gate.update(0.02, now, desire=0.6, intent=0.4, plan=0.3)
            if gate.committed:
                break
        self.assertTrue(gate.committed)
        gate.propose()
        gate.acknowledge()
        # вход остаётся живым: 5 секунд коммитмент не должен сняться гистерезисом
        for _ in range(250):
            now += 0.02
            gate.update(0.02, now, desire=0.6, intent=0.4, plan=0.3)
        self.assertTrue(gate.committed)
        self.assertNotEqual(gate.last_reason, 'hysteresis_cancelled')

    def test_brake_blocks_new_action_without_dynamite(self):
        # гейт ПОВЕРХ тормозов: allow_new_action=False (governor/кулдаун/тишина) запрещает запуск
        gate = ActionInitiationGate()
        now = 0.0
        for _ in range(500):
            now += 0.02
            gate.update(0.02, now, desire=0.9, intent=0.6, plan=0.5, allow_new_action=False)
            self.assertIsNone(gate.propose())
        self.assertFalse(gate.committed)
        self.assertIn(gate.last_reason, ('blocked_by_brake', 'rate_limit', 'below_min_drive'))

    def test_complete_adapts_threshold_and_cooldown(self):
        gate = ActionInitiationGate()
        prop, now = self._drive_until_trigger(gate)
        gate.acknowledge()
        theta_before = gate.theta
        gate.complete(now, success=True)
        self.assertFalse(gate.committed)
        self.assertEqual(gate.last_reason, 'completed')
        self.assertLessEqual(abs(gate.theta - theta_before), 0.35 * 0.55 + 1e-9)
        # после завершения действует cooldown
        gate.update(0.02, now + 0.1, desire=0.9, intent=0.6, plan=0.5)
        self.assertEqual(gate.last_reason, 'cooldown')

    def test_kill_switch_holds_neutral(self):
        gate = ActionInitiationGate()
        gate.kill_switch(True)
        now = 0.0
        for _ in range(50):
            now += 0.02
            gate.update(0.02, now, desire=0.9, intent=0.6, plan=0.5)
        self.assertIsNone(gate.propose())
        self.assertTrue(gate.explain()['killed'])


class IntegrationWithCandidatesTests(unittest.TestCase):
    """Врезка звена 1 в candidates(): аддитивно, за флагом, регрессия по умолчанию."""

    def test_default_behavior_byte_identical(self):
        room = room_with_linked()
        mem = initial(room.inspect('table'))
        mem['needs'] = [dict(NEED_OPEN, section='Эпистолярное')]
        topics = visible_topics(room)
        base = candidates(mem, MOOD, topics=topics)
        off = candidates(mem, MOOD, topics=topics, desire_stage=False)
        self.assertEqual(base, off)  # флаг выключен ->day02-choice-3 без изменений
        for o in off:
            self.assertNotIn('desire_addition', o)

    def test_desire_addition_named_and_separated(self):
        room = room_with_linked()
        mem = initial(room.inspect('table'))
        mem['needs'] = [dict(NEED_OPEN, section='Эпистолярное')]
        topics = visible_topics(room)
        on = {o['id']: o for o in candidates(mem, MOOD, topics=topics, desire_stage=True)}
        linked = on['read:note-linked']
        self.assertIn('desire_addition', linked)
        self.assertIn('developer_rule_addition', linked)
        self.assertGreater(linked['desire_addition'], 0)
        # вклады разделены и не смешиваются: правило разработчика и желание — разные поля
        self.assertNotAlmostEqual(linked['desire_addition'], linked['developer_rule_addition'], places=8)
        # желание помечено источником need
        self.assertEqual(linked['wish']['source'], 'need')
        self.assertEqual(linked['wish']['need_id'], 'n1')
        # несвязанный предмет: желания нет (потребность другой области)
        other = on['read:book']
        self.assertEqual(other['desire_addition'], 0.)

    def test_no_need_no_desire_addition(self):
        room = room_with_linked()
        mem = initial(room.inspect('table'))  # потребности нет
        topics = visible_topics(room)
        on = {o['id']: o for o in candidates(mem, MOOD, topics=topics, desire_stage=True)}
        self.assertEqual(on['read:note-linked']['desire_addition'], 0.)
        self.assertEqual(on['read:note-linked']['wish']['status'], STATUS_RELEASE)

    def test_already_read_item_gets_no_desire_addition(self):
        # симметрия с надбавкой связи: действует только на непрочитанные
        room = room_with_linked()
        mem = initial(room.inspect('table'))
        mem['needs'] = [dict(NEED_OPEN, section='Эпистолярное')]
        topics = visible_topics(room)
        first = {o['id']: o for o in candidates(mem, MOOD, topics=topics, desire_stage=True)}
        action = dict(first['read:note-linked'], eligible=True, cost=first['read:note-linked']['nominal'],
                      net=round(first['read:note-linked']['benefit'] - first['read:note-linked']['nominal'], 8),
                      block=None)
        from kristina_brain.autonomous.day02_choice import perform
        perform(mem, action, room, 'r1', 't1')
        mem['seen']['table'] = sorted(room.table)
        second = {o['id']: o for o in candidates(mem, MOOD, topics=topics, desire_stage=True)}
        self.assertEqual(second['read:note-linked']['desire_addition'], 0.)


class DeterminismAndIsolationTests(unittest.TestCase):
    def test_gate_deterministic(self):
        def run():
            g = ActionInitiationGate()
            now = 0.0
            for _ in range(300):
                now += 0.02
                g.update(0.02, now, desire=0.6, intent=0.4, plan=0.3, valence=0.4, arousal=0.3, dominance=0.5)
            return g.explain()
        self.assertEqual(run(), run())

    def test_motivation_module_has_no_wall_clock(self):
        import inspect

        from kristina_brain import motivation
        src = inspect.getsource(motivation)
        for banned in ('time.time', 'datetime.now', 'monotonic'):
            self.assertNotIn(banned, src)


if __name__ == '__main__':
    unittest.main()
