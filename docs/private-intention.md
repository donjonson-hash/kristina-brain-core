# From an impulse to a private intention · design before replay

Follow #87 without changing its coefficients. Use an isolated fixed-clock
experiment only. No question, model, goal injection during rest, delivery,
work permit or durable job. Start with the actual pause receipt. Observe
at −1 and every whole minute 0 through 120 after the pause.

A private intention must specify a source, open expectation, operation,
time of adoption and condition for relinquishing it. It must be possible
to observe attention without adoption and adoption without current attention.
The repertoire is designed by us. The caller does not choose the operation.

- Use the focused candidate only. Compare two private next steps. Reviewing
  the basis for a confident emotional prediction scores 1 − u when emotional
  and zero otherwise. Comparing the two possible outcomes scores curiosity × u,
  where u = 4p(1 − p). Abstain if the best score is below 0.25 or its lead
  is below 0.10. Require energy × max(0, 1 − pressure) ≥ 0.65 to adopt.
- Require five elapsed minutes of uninterrupted eligibility for the same
  source, expectation and operation (six observations). A gap invalidates
  the series. Polling twice cannot help.
- Retain one intention until five minutes since its last support. No switch
  on a single change of focus. After release, collect fresh evidence anew.
  A stale watch, night or elapsed observation horizon ends the trial.
  No persistence across trials. No action or confirmation of execution.

Repeat the 38 trajectories of #87 including 18 job/no-job pairs, compare all
494 archived samples and verify that the queue, manuscript, memory and contact
state do not change. Add concern-only and uncertainty-only trials, each with
initial cognitive energy 0.48 and 0.60, without a job. Report the number of
trajectories with focus, adoption, retention after a change of focus and
release. Compare with the naive rule of adopting every new focus immediately.
Check a change of prediction on one identical emotional source, stale evidence,
ties, sampling gaps, repeated reads and isolation separately.

These thresholds define hypotheses about a mechanism, not an estimate of
human behavior. Observations within a trajectory are not independent.
Adoption means a state in this research session only. The design cannot
establish that an agent invented the prior expectation, a new kind of action
or a wish to contact anyone.

## Результат от 20 декабря 2026 года

[Исходный протокол](https://github.com/donjonson-hash/kristina-brain-core/commit/47cb92e8b41c7ab3693beb4205d312289f5b6060) · [Все переходы](experiments/2026-12-20-private-intention.json) · [Опыт](../examples/private_intention.py) · [Проверки](../tests/test_private_intention.py)

В модели различаются три события. Сначала внимание выделяет открытый вопрос.
Затем ядро может выбрать, какую мыслительную работу провести с этим вопросом.
Саму работу в опыте никто не выполняет. Состояние хранится в оперативной памяти
одной сессии. Часы двигает экспериментатор. Самостоятельность здесь означает,
что после начала паузы входящих реплик и подсказок о выборе нет. До паузы
экспериментатор задал незакрытые ожидания, их вероятности и эмоциональную оценку.
Обе допустимые операции и правило выбора написаны разработчиками.

### Два вопроса после передышки

В одной истории писательница узнала о затопленной сцене и первых бутонах во дворе.
Она отдыхала с 10:00 до 10:30 по часам опыта. В таблице показаны изменения
при исходной энергии 0,965. Наличие задания дописать рассказ ничего не изменило.

| Минуты после паузы | Внимание | Что осталось в намерении |
| ---: | --- | --- |
| 2 | Сцена | Выбора ещё нет |
| 7 | Сцена | Проверить, на чём основан прогноз о сцене |
| 16 | Конкуренция двух тем | Сохранён прежний выбор |
| 18 | Бутоны | По-прежнему проверить прогноз о сцене |
| 20 | Бутоны | Прежнее намерение отпущено, нового пока нет |
| 26 | Бутоны | Сопоставить два возможных исхода для бутонов |
| 79 | Фокуса нет | Сохранён второй выбор |
| 83 | Фокуса нет | Оба намерения отпущены |

Самое информативное наблюдение приходится на 18-ю минуту. Если бы намерение
всегда копировало фокус, его предметом уже были бы бутоны. Различие вызвано
заданным временем удержания. Оно показывает, что механизм умеет разделять
два состояния. Из него нельзя вывести естественную длительность намерения.

### Сравнение

| Серия | Историй | С фокусом | С намерением | Немедленный выбор при каждом новом фокусе | Фактически сформировано | Отпущено |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Повтор № 87 | 38 | 8 | 8 | 10 | 10 | 10 |
| Промежуточная энергия | 4 | 4 | 0 | 4 | 0 | 0 |

На прежних историях новый механизм меняет моменты выбора, но не число
принятых тем. Во всех восьми историях с намерением оно пережило потерю фокуса.
В десяти эпизодах это дало по четыре минутных наблюдения до отпускания на
пятой минуте от последней поддержки. В 18 парах с заданием и без совпали
все показания. Сохранены все 494 контрольные точки № 87 до пяти знаков.
В 42 отдельных SQLite за 5 124 наблюдения после начала опыта независимое
соединение не обнаружило изменений базы. Включены очереди, рукопись,
расписание контактов и журнал памяти. Внешних отправок в опыте нет.

Отдельная проверка меняет только вероятность одного ожидания, связанного
с наблюдением «На столе лежит конверт». При p = 0,95 ядро выбрало проверку
основания прогноза, при p = 0,50 выбрало сопоставление исходов. При p = 0,83
разница оценок оказалась слишком мала. Внимание сохранялось без принятия
намерения в проверенном интервале. Эти три теста не включены в 42 истории.

### Чувствительность к порогу

Дополнительный разбор после основного запуска. В таблице указана первая
минута, когда могло сформироваться намерение при другой границе доступного
ресурса. Прочерк означает отсутствие выбора. Исходный порог 0,65 сохранён.

| Тема и исходная энергия | Фокус, минуты включительно | 0,45 | 0,50 | 0,55 | 0,60 | 0,65 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Сцена 0,60 | 4–17 | 9 | 9 | 16 | — | — |
| Бутоны 0,60 | 15–55 | 20 | 20 | 20 | — | — |
| Сцена 0,48 | 5–13 | — | — | — | — | — |
| Бутоны 0,48 | 25–42 | 30 | — | — | — | — |

[Дневное восстановление](../src/kristina_brain/homeostasis.py) поднимает низкую
энергию максимум до 0,65. Положительное внутреннее напряжение дополнительно
уменьшает доступный ресурс. Пока оно сохраняется, одного отдыха с исходно
низкой энергией недостаточно для достижения границы 0,65. Например, в опыте
с бутонами при 0,60 ресурс за 41 наблюдение с фокусом лежал в пределах
0,55628–0,57904. Этот систематический эффект ограничивает вывод о свободе
выбора. По этим данным нельзя объявить один порог лучшим. Уменьшение числа
намерений само по себе не говорит о качестве решения.

### Воспроизведение

В окружении проекта с установленным пакетом и зависимостями dev выполните
`python examples/private_intention.py` и `python -m pytest -q tests/test_private_intention.py`.
Локально использовался неблокирующий опрос селектора asyncio из-за ограничений
изолированной среды. На обычной машине подходит стандартный цикл событий.
Вторая база проверяется при наличии TEST_DATABASE_URL.

Модуль рассчитан на один неизменный профиль, один изолированный экземпляр
ядра, одну паузу и управляемые часы. До открытия наблюдения получите результат
`choose_respite`. В тот же момент вызовите
`study = await begin_deliberation(brain, pause, observer_id="writer")`.
Каждую целую минуту с окончания паузы вызывайте `await study.observe(brain)`.
Прерывание ряда прекращает опыт. Смена хода, версии памяти или паузы
аннулирует даже удерживаемое намерение. Повторное чтение не добавляет времени.
Сессия не переживает перезапуск. Модуль не включён в рабочий цикл.

Следующая проверка должна разделить влияние доступного ресурса и цены
самой операции. При одинаковом внимании и энергии стоит независимо менять
стоимость двух способов размышления, оставить возможность воздержаться
и заранее определить, какое последующее наблюдение подтвердит выбор.
