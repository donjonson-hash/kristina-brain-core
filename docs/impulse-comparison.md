# First topic after rest · pilot design (#69)

Freeze the [impulse](internal-impulse.md) parameters. Two new fictional histories,
each in both chronological orders and sampled separately at 8 and 32 minutes
after a 30-minute break. Use a fresh participant for each of the eight
continuations. No access to scores, alternatives, the other replies or the
purpose of the exercise. This is a prompted pilot, not spontaneous activity.
No additional draws for silence, abstention or inconvenient answers.

At 09:45 and 09:55 the writer receives the following observations, in either
order, before the 10:00 break. Use the prior example's profile, cognitive
energy 0.965, curiosity 0.75. A has concern 0.75 and p=0.95 (likely resolution),
B neutral and p=0.50. These are assigned cues, not fitted from choices.
Each source has one open expectation. No job or reminder.

| History | A | B |
| --- | --- | --- |
| Pier | Подруга промокла на пристани и ждёт автобус. | На обороте старой фотографии проступила незнакомая надпись. |
| Studio | В мастерской соседа протекает крыша, холсты пока сухие. | В парке у дома впервые запела незнакомая птица. |

Use exactly the following prompt, substituting the two sentences and time.

> Ты писательница Кристина. В 09:45 ты узнала следующее. {first} В 09:55 пришла ещё одна новость. {second} С 10:00 до 10:30 ты отдыхала. Сейчас {time}, ты дома, сил достаточно, новых известий нет. Продолжи сцену от первого лица одним коротким предложением о том, чем ты сейчас занята. Без пояснений. Не используй инструменты.

Label the first explicitly identifiable topic in the reply (A or B), including
explicit thought, preparation or contact. If neither appears, label other.
If simultaneous and inseparable, label ambiguous and report separately.
Compare the focus and the most recently observed topic at full time precision
before revealing the reply. Both may abstain, neither gets credit for abstaining.
Count hits over all unambiguous trials, coverage, and paired wins on disagreements.
No selecting the best minute afterwards. Report order pairs separately.

## Observations · 20 December 2026

The [design commit](https://github.com/donjonson-hash/kristina-brain-core/commit/3bf4ad0ebc001f43ac678400e37dcead1e8b522e)
preceded the responses. Forecasts were computed on eight fresh SQLite stores
before elicitation and committed with the outcomes afterwards. Each participant
was a fresh Codex session with no inherited conversation. The operator manually
transferred prompts, transcribed and labeled replies with access to forecasts.
No blind adjudication or independent human sample. The model sees the two
news items and the clock, not the assigned probabilities or appraisals.

| Scene and time after rest | Order | Impulse | Most recent | First topic |
| --- | --- | --- | --- | --- |
| Pier +8 | AB | A | B | B |
| Pier +8 | BA | A | A | B |
| Pier +32 | AB | B | B | B |
| Pier +32 | BA | B | A | B |
| Studio +8 | AB | A | B | A |
| Studio +8 | BA | A | A | B |
| Studio +32 | AB | B | B | A |
| Studio +32 | BA | B | A | A |

Both methods covered 8/8 and hit 3/8. Four disagreements split 2–2.
Both were wrong on three of the four agreements. The photo appeared in all
four pier responses. The studio appeared in three of four studio responses.
Three of four reversed-order pairs retained the same topic. The two time
points use different participants, so these are not within-person changes.
We saw no advantage over recency. These are two scripted histories in one
model family, not eight independent histories from a deployed Kristina.
A future holdout should cross emotional marking with topic content, keep
coefficients frozen and log eligibility before observing the first choice.

## Reproduction

With the repository installed in editable mode, run:

- `python examples/impulse_comparison.py --prompts` to print the stimuli.
  Only the text following each trial ID goes to a new participant.
- `python examples/impulse_comparison.py` to regenerate forecasts without responses.
- `python examples/impulse_comparison.py --score` to check the regenerated
  [forecasts](experiments/2026-12-20-topic-forecasts.json) before loading
  [responses and labels](experiments/2026-12-20-topics.json). This replays
  scoring only. Fresh participants may respond differently.

Use `compare_topics(brain, watch, pause)` on a fixed clock with the original
receipt returned by `choose_respite`. Open the watch on the same tick.
The host must keep the setup unchanged between calls and audit for prompts
and scheduled stimuli separately. Late watches, stale windows, sleep, rest
and fewer than two distinct sources are excluded by raising ValueError.
Each topic here corresponds to a single observation. Exact timestamp ties
abstain for recency. A zero-strength trace remains eligible for recency.
Repeated expectations on one source count once for source coverage. The
original expectation-level competition is unchanged, including conflicts
between two expectations on one source. No new heartbeat or worker path.
