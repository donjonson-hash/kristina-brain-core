"""Only synthetic room and mood fixtures; never written into the real experiment."""
import copy
import itertools
import unittest

from kristina_brain.autonomous.day02 import ROOM
from kristina_brain.autonomous.day02_choice import (
    LINK_WEIGHT,
    candidates,
    catalogue,
    confirm_competence,
    deficits_view,
    example,
    initial,
    perform,
    record_attempt,
    record_episode,
    select,
    visible_topics,
)
from kristina_brain.autonomous.room import VirtualRoom

MOOD=dict(curiosity=.8,energy=.8,anxiety=.1,happiness=.5)

def options(mem,mood=MOOD,blocked=False,retrieve=True,room=None):
    data=candidates(mem,mood,topics=visible_topics(room),retrieve_method=retrieve)
    for o in data:
        yes=not blocked or o['kind']=='pause'
        cost=o['nominal']
        o.update(eligible=yes,cost=cost if yes else None,net=round(o['benefit']-cost,8) if yes else None,block=None if yes else 'resource')
    return data


def trace(room,seed,steps=50):
    mem=initial(room.inspect('table'))
    out=[]
    for e in range(1,steps+1):
        opts=options(mem,room=room)
        action,why=select(opts,str(seed),e)
        if action is None:
            break
        before=copy.deepcopy(mem)
        result=perform(mem,action,room,f'f{e}',f't{e}')
        out.append((before,action,result,why))
    return mem,out

class Choices(unittest.TestCase):
    def setUp(self):self.room=VirtualRoom.model_validate(ROOM)
    def test_example_and_catalogue(self):
        self.assertEqual(example(self.room.read('guide'))['example_section'],'География')
        self.assertEqual(catalogue(self.room.read('catalogue'))['Живопись'],'drawer')
    def test_exposed_not_hidden_and_swap(self):
        alternate=copy.deepcopy(ROOM)
        alternate['drawer'],alternate['shelf']=alternate['shelf'],alternate['drawer']
        other=VirtualRoom.model_validate(alternate)
        m=initial(self.room.inspect('table'))
        n=initial(other.inspect('table'))
        self.assertEqual(m,n)
        self.assertEqual(candidates(m,MOOD),candidates(n,MOOD))
        self.assertNotIn('album',m['seen']['table'])
        self.assertNotIn('atlas',m['seen']['table'])
        self.assertEqual(set(m['seen']),{'table'})
        self.assertEqual(m['methods'],[])
        self.assertEqual(m['episodes'],[])
        self.assertEqual(m['addresses'],[])
        self.assertEqual(m['needs'],[])
        self.assertIsNone(m['goal'])
        action=next(o for o in options(m) if o['id']=='inspect:drawer')
        self.assertNotEqual(perform(m,action,self.room,'first','t')['observed_items'],perform(n,action,other,'first','t')['observed_items'])
    def test_permutations_and_resource_vs_pause(self):
        mem=initial(self.room.inspect('table'))
        data=options(mem,room=self.room)
        expected=select(data,'fixture',1)
        for permutation in itertools.islice(itertools.permutations(data),1000):
            self.assertEqual(select(list(permutation),'fixture',1),expected)
        blocked=options(mem,blocked=True,room=self.room)
        self.assertEqual(select(blocked,'fixture',1),(None,'no_eligible_activity'))
        low=options(mem,dict(curiosity=.001,energy=.001,anxiety=.99,happiness=.001),room=self.room)
        self.assertEqual(select(low,'fixture',1)[0]['id'],'pause:rest')
    def test_no_guide_no_method_no_hidden_read(self):
        m=initial(tuple(x for x in self.room.table if x!='guide'))
        self.assertFalse(any(o['id']=='read:guide' for o in options(m,room=self.room)))
        with self.assertRaises(ValueError):
            perform(m,dict(kind='read',subject='guide',id='read:guide'),self.room,'bad','t')
        self.assertEqual(m['methods'],[])
    def test_reachable_targeted_learning_and_direct_without_learning(self):
        targeted=direct=None
        no_guide=copy.deepcopy(ROOM)
        no_guide['table'].remove('guide')
        no_guide['documents']=[d for d in no_guide['documents'] if d['subject']!='guide']
        control=VirtualRoom.model_validate(no_guide)
        for seed in range(200):
            mem,rows=trace(self.room,seed)
            for before,action,result,_why in rows:
                if result.get('targeted_learning'):
                    targeted=(seed,before,action,result,rows)
            _,control_rows=trace(control,seed)
            for before,action,result,_why in control_rows:
                if result.get('goal_completed') and action['kind']=='inspect' and not before['methods']:
                    direct=(seed,before,action,result)
            if targeted and direct:
                break
        self.assertIsNotNone(targeted)
        self.assertIsNotNone(direct)
        _,before,action,result,rows=targeted
        self.assertTrue(result['method_applied_verified'])
        self.assertEqual(action['kind'],'method')
        self.assertEqual(len(set(result['provenance'])),4)
        self.assertTrue(any(u[2].get('goal_formed') for u in rows))
        self.assertTrue(any(u[2].get('method_observed') and u[0]['goal'] for u in rows))
        self.assertTrue(all(before['methods'][0]['source']!=x[0].get('goal',{}).get('source') for x in rows if x[0].get('goal')))
        self.assertFalse(direct[3]['method_applied_verified'])
    def test_method_retrieval_is_optional_and_does_not_delete_memory(self):
        mem,rows=next((m,r) for s in range(200) for m,r in [trace(self.room,s)] if any(e[2].get('method_applied_verified') for e in r))
        before=next(e[0] for e in rows if e[2].get('method_applied_verified'))
        old=copy.deepcopy(before)
        self.assertTrue(any(o['kind']=='method' for o in options(before,room=self.room)))
        self.assertFalse(any(o['kind'] in ('method','method_topic') for o in options(before,retrieve=False,room=self.room)))
        self.assertEqual(before,old)
        # Контроль извлечения: способ отсутствует среди вариантов, но остаётся в хранилище.
        self.assertTrue(before['methods'])
        kept=copy.deepcopy(before['methods'])
        hidden=options(before,retrieve=False,room=self.room)
        self.assertFalse(any(o['kind'] in ('method','method_topic') for o in hidden))
        self.assertEqual(before['methods'],kept)
        shown=options(before,retrieve=True,room=self.room)
        self.assertTrue(any(o['kind'] in ('method','method_topic') for o in shown))
        self.assertEqual(before['methods'],kept)
    def test_deficits_are_separate_and_recorded_after_attempt(self):
        # До первой попытки нет свидетельства недостатка умения: только неизвестный адрес.
        mem=initial(self.room.inspect('table'))
        mem['goal']=dict(id='g0',target='album',section='Музыка',source='c1',origin='post_t0_choice',at='t0',status='active')
        view=deficits_view(mem)
        self.assertTrue(view['unknown_address'])
        self.assertIsNone(view['lack_basis'])
        self.assertEqual(mem['needs'],[])
        self.assertEqual(mem['episodes'],[])
        # Неудачный осмотр: адрес остаётся неподтверждённым, но появляется основание вывода о нехватке.
        mem['seen']['drawer']=[]
        record_attempt(mem,kind='inspect',subject='drawer',seen=[],found_target=False,at='t1',goal=mem['goal'],uid='f1')
        self.assertEqual(len(mem['addresses']),1)
        self.assertFalse(mem['addresses'][0]['resolved'])
        self.assertEqual(len(mem['needs']),1)
        self.assertEqual(mem['needs'][0]['failed_kind'],'inspect')
        self.assertFalse(mem['needs'][0]['resolved'])
        # Повторная неудача не плодит дубликат потребности.
        record_attempt(mem,kind='method_topic',subject='shelf',seen=['atlas'],found_target=False,at='t2',goal=mem['goal'],uid='f2')
        self.assertEqual(len(mem['needs']),1)
        view=deficits_view(mem)
        self.assertEqual(view['lack_basis']['failed_kind'],'inspect')
        # Успех в ДРУГОЙ области не закрывает потребность этой области.
        confirm_competence(mem,section='География',at='t4',uid='f4')
        self.assertFalse(mem['needs'][0]['resolved'])
        # Компетенция в этой области закрывает потребность.
        confirm_competence(mem,section='Музыка',at='t5',uid='f5')
        self.assertTrue(mem['needs'][0]['resolved'])
        self.assertEqual(mem['needs'][0]['resolved_by'],'f5')
    def test_address_is_per_object_and_episode_does_not_affect_appraisal(self):
        mem=initial(self.room.inspect('table'))
        # Успех на записке подтверждает компетенцию в области, но НЕ закрывает адрес письма.
        letter=dict(id='g0',target='letter',section='Эпистолярное',source='c0',origin='post_t0_choice',at='t0',status='active')
        mem['goal']=letter
        record_attempt(mem,kind='inspect',subject='drawer',seen=['junk'],found_target=False,at='t1',goal=letter,uid='f1')
        record_attempt(mem,kind='method_topic',subject='shelf',seen=[],found_target=False,at='t2',goal=letter,uid='f2')
        note=dict(id='g1',target='note',section='Эпистолярное',source='c1',origin='post_t0_choice',at='t3',status='active')
        mem['goal']=note
        record_attempt(mem,kind='method_topic',subject='drawer',seen=['junk','note'],found_target=True,at='t4',goal=note,uid='f4')
        confirm_competence(mem,section='Эпистолярное',at='t4',uid='f4')
        letter_address=next(a for a in mem['addresses'] if a['target']=='letter')
        self.assertFalse(letter_address['resolved'])  # адрес письма не подтверждён успехом на записке
        note_address=next(a for a in mem['addresses'] if a['target']=='note')
        self.assertTrue(note_address['resolved'])
        self.assertTrue(mem['needs'][0]['resolved'])  # потребность области закрыта компетенцией
        # Эпизод хранится, но не влияет на оценку: после закрытия потребности надбавки нет.
        record_episode(mem,note,'completed:method_topic','t4')
        mem['goal']=None
        self.assertEqual(len(mem['episodes']),1)
        room=copy.deepcopy(ROOM)
        room['table']=list(room['table'])+['fresh-note']
        room['documents']=list(room['documents'])+[dict(subject='fresh-note',text='Свежая заметка.',topic='Эпистолярное')]
        room=VirtualRoom.model_validate(room)
        mem['seen']={'table':sorted(room.table)}
        opts={o['id']:o for o in options(mem,room=room)}
        self.assertFalse(opts['read:fresh-note']['linked'])  # потребность закрыта, эпизод не влияет
    def test_link_bonus_declared_and_not_by_guide_name(self):
        # Надбавка зависит от видимой метки и актуальной потребности, не от типа «руководство».
        room=copy.deepcopy(ROOM)
        room['table']=list(room['table'])+['note-linked','note-other']
        room['documents']=list(room['documents'])+[
            dict(subject='note-linked',text='Заметка.',topic='Живопись'),
            dict(subject='note-other',text='Заметка.',topic='Музыка')]
        room=VirtualRoom.model_validate(room)
        mem=initial(room.inspect('table'))
        mem['needs']=[dict(id='n0',section='Живопись',opened_at='t0',attempt_source='f0',failed_kind='method_topic',
                           resolved=False,resolved_by=None)]
        opts={o['id']:o for o in options(mem,room=room)}
        self.assertTrue(opts['read:note-linked']['linked'])
        self.assertFalse(opts['read:note-other']['linked'])
        self.assertAlmostEqual(opts['read:note-linked']['benefit'],opts['read:note-other']['benefit']*(1+LINK_WEIGHT),places=6)
        # Предписание отсутствует: выбор остаётся свободным и может пасть на несвязанный предмет.
        sel=select(options(mem,room=room),'fixture',1)
        self.assertIn(sel[0]['id'],('read:note-linked','read:note-other'))
        # Давний эпизод без актуальной потребности надбавки не даёт.
        mem2=initial(room.inspect('table'))
        mem2['episodes']=[dict(goal_id='g0',target='letter',section='Живопись',outcome='external',at='t0')]
        opts2={o['id']:o for o in options(mem2,room=room)}
        self.assertFalse(opts2['read:note-linked']['linked'])
    def test_duplicate_actions_merged_and_conflict_registered(self):
        # Два прочитанных документа с одинаковым правилом -> один вариант с несколькими основаниями.
        mem=initial(self.room.inspect('table'))
        mem['methods']=[dict(kind='lookup_by_topic',topic='Живопись',example_place='drawer',source='m1',verified=False,learned_for=None),
                        dict(kind='lookup_by_topic',topic='Живопись',example_place='drawer',source='m2',verified=False,learned_for=None)]
        mem['goal']=dict(id='g0',target='album',section='Живопись',source='c1',origin='post_t0_choice',at='t0',status='active')
        opts=[o for o in options(mem,room=self.room) if o['id']=='method_topic:drawer']
        self.assertEqual(len(opts),1)
        self.assertEqual(sorted(opts[0]['method_sources']),['m1','m2'])
        # Разные места одной темы -> регистрируется конфликт, а не молчаливый выбор.
        mem['methods'].append(dict(kind='lookup_by_topic',topic='Живопись',example_place='shelf',source='m3',verified=False,learned_for=None))
        options(mem,room=self.room)
        self.assertTrue(mem['conflicts'])
        self.assertEqual(mem['conflicts'][0]['topic'],'Живопись')
        self.assertEqual(mem['conflicts'][0]['places'],['drawer','shelf'])
    def test_decision_trace_and_metadata_only_input(self):
        # Вход candidates — только видимые метаданные, без доступа к текстам содержания.
        room=copy.deepcopy(ROOM)
        room['table']=list(room['table'])+['note-linked']
        room['documents']=list(room['documents'])+[dict(subject='note-linked',text='Секретное содержание.',topic='Живопись')]
        room=VirtualRoom.model_validate(room)
        mem=initial(room.inspect('table'))
        mem['needs']=[dict(id='n0',section='Живопись',opened_at='t0',attempt_source='f0',failed_kind='inspect',
                           resolved=False,resolved_by=None)]
        topics=visible_topics(room)
        self.assertEqual(topics['note-linked'],'Живопись')
        self.assertNotIn('Секретное содержание.',str(topics))
        opt=next(o for o in options(mem,room=room) if o['id']=='read:note-linked')
        # След решения: видимая тема, исходная оценка, добавка и ID использованных нехваток.
        self.assertEqual(opt['topic'],'Живопись')
        self.assertAlmostEqual(opt['base_benefit']+opt['link_addition'],opt['benefit'],places=6)
        self.assertGreater(opt['link_addition'],0)
        self.assertEqual(opt['need_ids'],['n0'])
