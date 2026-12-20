# Self-respect and disagreement

Stage 23 of #69. A design principle for the agent, not a recorded quotation from it.

> Я могу дорожить твоим отношением ко мне, не передавая тебе право определять мою ценность.

A friend can disapprove of a decision. The speaker can take the criticism seriously,
change her mind and still respect herself. Conversely, she may find it hard to
respect herself despite praise. Brain Core preserves what each person explicitly
said about a particular act. There is no score for dignity, character or worth.

## What a comparison means

| Field | Source | Possible readings |
| --- | --- | --- |
| feedback | Confirmed words from the specified partner | Approval or disapproval of the act, disappointment, or a personal label |
| judgment | Speaker's delivered reply | Mistake, stand by the act, or unsure |
| respect | Speaker's separate delivered reply | Self-respect retained, shaken, or explicitly unclear |

A missing value means that no supported statement has been recorded. It differs
from an explicit statement of doubt. Each new line updates just its own field,
retaining earlier words and source references. The disagreement flag compares
only the latest feedback with the latest judgment. It is defined only for two
explicit verdicts on the act. Personal disappointment, an insult or uncertainty
give no verdict to compare. The result says nothing about the speaker's worth,
the truth of the criticism, how the speaker feels, or what to say next.

## Which act?

- For an ordinary choice, pass a stage 13 Decision. The decision and confirmed
  execution must pass review_decision. An intention without execution does not
  qualify. Later consequences do not move the anchor or supply personal words.
- For a missed promise, pass a Breach with the stage 22 host journals. The
  selected partner, original promise and breach must pass preview_position.
  This view does not change the underlying promise, excuse a breach, assume
  self-forgiveness, reopen a paused topic or start a repair. See
  [stage 21](promises.md) and [stage 22](self-forgiveness.md).

## Host protocol

1. Call preview_dignity with the scope, observer, partner, case and complete
   chronological tuple of Line records for this act. Only status ok carries data.
2. This experiment supports a small list of standalone Russian utterances in
   the module. The host resolves the reference to the act, the exact words and
   the real speaker. Quotes, broad paraphrases and ambiguous references stay in
   ordinary conversation. Do not turn inferred sentiment into a record.
3. Serialize changes in the scope. Before recording a delivered reply or a
   confirmed observation, check is_current and request cues for the real author
   and exact line. An empty list means no journal entry. Keep the host journal
   only after successful recording. For the speaker use a delivered statement
   with source and event IDs equal to reply.<delivery_id>. For the partner use
   a confirmed observation with source ID equal to its event ID. Confirmation
   attests to the origin of the words, never to their judgment being correct.
4. Re-read after each change. Retain all required host receipts after restart.
   Do not reuse a decision, promise, remedy or forgiveness delivery for another
   sentence. This opt-in layer neither sends messages nor schedules reminders.

The opaque index and link bind scope, both parties, the confirmed act, the
previous link, turn, exact statement and source ID. The replay checks source
order, active memory zones, speaker, channel, timestamps, both revisions and
the full indexed set for this observer and act. It discards the whole result on
a failed check. Digests detect inconsistent replay and do not authenticate an
untrusted host. Journal entries cannot establish unexpressed attitudes or a
causal link between one person's words and another person's change of mind.

## Reproduction

    python -m pytest -q tests/test_dignity.py
    PYTHONPATH=src python examples/dignity.py

The [example](../examples/dignity.py) produces 40 snapshots in nine separate
SQLite stories. The first five fix the decision and two speaker statements,
varying the other person's response. One restarts on simulated day 100 after
32 unrelated messages and memory consolidation. Other stories allow revisions,
uncertainty and a breached theatre promise. [Twenty independent expectations](experiments/2026-12-19-dignity.json)
check the distinctions. All inputs are scripted. These runs test attribution
and memory, not the spontaneous behavior of a live model.
