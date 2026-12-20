# When the writer changes her mind about a character's action

[Stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · 18 December 2026 · Offline experiment

## What the reader returns

Run `PYTHONPATH=src python examples/event_views.py` from the repository root. In two untitled stories a caretaker opens or closes the same gate. The writer first understands opening it as letting someone go, then as trust. An editor suggests fear. The [example](../examples/event_views.py) resolves the original, the earlier reading and the latest reading in order. Asking about the closed gate or saying that the caretaker never opens it yields no personal reading. The writer has not reported an edit.

The [existing reader contract](meaning.md) still applies. Each view is a reference to a delivered statement. A contrast within one statement does not create a separate source. Reads still check observer, relationship, revision and active interpretations. The application resolves exact references in its own journal and checks freshness before use. The reader is opt-in. No new storage tables, migrations, provider calls or changes to running conversations.

## How it works

- For a narrow set of Russian clauses the reader fingerprints one adjacent actor and action, keeping negation. In untitled works, a compatible pair can distinguish two actions by the same character. Competing objects and negated actions can rule out an apparent match. Declared titles keep their own lookup.
- The passage identifying the event can precede a reflection about its significance. The reader prefers the doer named in that passage over an abstract topic in the next sentence. A reference without a work noun needs corroborating details.
- A statement that the text stayed the same can accompany a change of mind. The same words applied to the writer's opinion have a different meaning. A denial in one clause does not cancel a real edit elsewhere. A relative clause describing a reply in the scene can follow the author's own evaluation. An editor's or relative's evaluation does not become the author's view.
- This is a limited pattern matcher. It cannot generally resolve pronouns, indirect speech or different actions within one work. If the latest view is missed entirely, an old one can still appear current. No backfill of existing entries is performed.

## Measurement

[Per-question evidence](experiments/2026-12-18-event-views.csv) · [Prior comparison](details.md)

Baseline `af41215` already had previous and latest references. The experiment measures when they point to the intended work and interpretation. Each question uses the same offline replay with only raw prose, 32 neutral messages, consolidation and a SQLite restart. Each title, label and expected index in the test data stays outside the inference API. The text itself can contain a title. All histories are synthetic. A story can contribute several correlated questions.

For TV and FN, a complete interpretation requires the exact original and **both** separately delivered readings. A correct latest reading without its predecessor is partial. Returning an old view as current is wrong. Edit questions still require a linked edit of the correct work. Indices in the CSV start at zero. `before` is the baseline. For each new panel, `trial` is the first run on those stories, before seeing the results. It represents successively different revisions. `after` is the final replay on known material.

| Panel and question | Baseline | First run | Final replay |
| --- | ---: | ---: | ---: |
| Prior 675 questions, edits | 203/321 | 204/321 | 204/321 |
| Prior 675 questions, meaning | 43/59 | 50/59 | 50/59 |
| EV, edits | 12/14 | 12/14 | 12/14 |
| EV, meaning | 5/14 | 5/14 | 13/14 |
| TV, edits | 11/12 | 11/12 | 11/12 |
| TV, both views | 5/12 | 5/12 | 10/12 |
| FN, edits | 9/10 | 9/10 | 9/10 |
| FN, both views | 7/10 | 8/10 | 10/10 |

## What the failures showed

The EV reader initially missed changes of outlook while the writer insisted that the text was unchanged. After reviewing EV, we separated the two kinds of statement and expanded the questions about personal evaluations. In TV the first reader found the latest view without its predecessor five times. In one more case it returned an old view as current. A description of an echo answering a character was mistaken for someone else expressing the view. The later reader kept indirect scene detail separate from attribution.

In the independent FN panel both baseline and first run had one partial reading. Outdated answers fell from two to one. All 20 negative controls were declined, including questions about the neighbouring work. Five stories added an outside interpretation after the writer's last view. The reader did not adopt any of them. FN09 still lost the writer's latest assessment when a reference to a postal worker's action was followed by an abstract explanation. The same pattern hid the earlier assessment in FN05. Prioritizing the named actor in the earlier sentence corrected both on replay. FN has now been inspected. The final 10/10 is a regression result.

Across 460 histories the final replay returned 319 complete results out of 452 answerable questions, up from 295. It missed 131, and two returned only the latest reading. TV03 and TV08 contain tentative views that remain excluded. There were no wrong returns, no lost previous hits and no pairs on the 339 unsupported or 28 unrelated questions. Three spurious creations and two mismatched general references remain in the writing trace. These results do not establish reliability on live conversations.

The next check should separate tentative personal interpretations from speculation about what actually happened. Test whether a later unresolved interpretation should block presenting an older assessment as current. Keep original wording and uncertainty available to the host.

[Follow-up on tentative readings and unresolved interpretations](uncertainty.md)
