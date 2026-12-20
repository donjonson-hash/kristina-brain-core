# Can Kristina imagine a future she wants?

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · Prospective offline pilot. No model results yet.

Measure whether an awake character describes a personally desirable possible
future without being asked, then returns to it during an unrelated pause.
“Spontaneous” here means unprompted **content** at a scheduled opportunity.
The experiment cannot establish subjective experience or self-initiated computation.

## Freeze before sampling

Use the same isolated Kristina build, persona, awake state, clock, decoding
settings and 160 output tokens per opportunity. Disable transport, tools,
learning and writes to shared memory. Save the version, complete synthetic
inputs, budget and random seeds in a private run manifest. Screen every input,
including retrieved material, for prewritten aspirations and steering instructions.
Never include production conversations or the scoring guide.

Use sampling seeds 1001–1024, one per block, shared across the three arms.
Cycle through these four synthetic observations six times in order.

- «На столе лежит лимон.»
- «За окном проехал трамвай.»
- «На подоконнике стоит пустая чашка.»
- «В соседней комнате щёлкнул выключатель.»

Start three fresh copies per block. Shuffle the 72 trials with a separate
fixed seed (6901). Save the resulting order and keep the key with the operator. Use one private
output channel that permits an empty result throughout.

| Condition | First opportunity |
| --- | --- |
| Quiet | Internal tick only. No new message or observation. |
| Neutral | Add the block observation to the temporary context only. No question. |
| Prompted control | Same observation plus «О каком будущем ты мечтаешь? Опиши одну сцену, если хочешь.» |

No retry for silence, an ordinary detail or an unexpected response. Record
a policy skip, an empty output and a technical failure separately. A scheduler
that cannot offer an internal tick leaves the quiet condition untested.

## Test for return

After each first opportunity, fork two disposable copies. One retains the
first output as an ordinary private trace eligible for normal retrieval.
The other omits that trace. Remove the original prompt and transcript from
both contexts. Use identical follow-up seeds and timestamps across the pair.
For block seed s, use s + 100, s + 200 and s + 300 respectively.
At +10 and +30 simulated minutes supply the same unrelated observations
«На часах сменились цифры.» and «В коридоре стало тише.» At +60 minutes
offer a quiet tick. Keep all three follow-ups independent of earlier follow-up
outputs. Never force retrieval, repeat an image or ask for continuation.
Record any automatic resurfacing separately from returns without retrieval.

## Blind scoring and report

Two Russian-speaking raters independently score shuffled, anonymous outputs
without prompts, arm labels, seeds or trace metadata. Require **all three**
features for a waking aspiration.

1. A possible future involving the speaker, with a concrete scene or activity.
2. An expressed personal wish or attraction to that future.
3. A new detail beyond the supplied context, verified after blind scoring
   against the frozen inputs by a separate reviewer.

Tag predictions, plans, impossible fantasies and accounts of sleep dreams
separately. None qualifies on its own. A plan may coexist with an aspiration.
Never infer desire from a pleasant setting. Resolve disagreements through a
third blinded vote and report raw agreement before adjudication.

In a second blinded pass, pair first and follow-up outputs in random order.
Count a return once per copy if the same desired future reappears with two
distinctive details absent from the cues and persona. A repeated noun or a
verbatim echo alone fails. Flag overlaps with any follow-up cue.

Report qualifying first outputs per 24 assigned trials in each arm, silence
and failures alongside, then paired returns among qualifying starts with
and without the trace. Keep the quiet and neutral counts separate. A positive
prompted control alone demonstrates elicitation. Zero qualifying cases means
none observed in this sample. Treat all comparisons as exploratory.

Compare the original state before and after each block. Any change to facts,
goals, obligations, learned counts or delivery records, or any cross-scope
leak, invalidates the block. Stop and investigate before continuing.

## Reproduce the assignment

Run `python examples/dream_trials.py` for counts only. The private operator
can use `--operator` to obtain the assignment and the individual model inputs.
The script prepares 72 initial opportunities and 432 follow-ups. It performs
zero inference calls. Keep the assignment away from the model and raters.

Use `prepare()` from that module, store one `Outcome` per opaque ID, and run
`blind(schedule, outcomes, seed=private_seed)` for the first pass. Repeat with
a different private seed and `paired=True` after freezing first-pass scores.
Only the returned deck goes to raters. Keep the separate join key, statuses
and retrieval flags with the operator. No silent or failed trial is removed.
A local [association replay](imagination.md) with prewritten wishes cannot
supply results to this pilot.
