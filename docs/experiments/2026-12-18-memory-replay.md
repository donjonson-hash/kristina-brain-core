# Recalling the first draft beyond 20 messages

18 December 2026 · [Autonomous Memory Architecture, stage 5](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Routing contract](../autonomous-memory.md)

**Decision. Keep the new selectors in offline evaluation.** On six new questions about an earlier draft, the revised selector recovered three original statements outside the recent window. Gemini answered all three correctly. It still sometimes treated a later retelling as proof when the earlier statement was missing. A live pilot remains pending.

## What did the writer say first?

In synthetic case C01 the writer first described **two cups**, revised the scene to twelve and dreamt about twelve. Much later she claimed the first version had twenty-three. The final question and last 20 messages were identical in both runs.

| Additional evidence supplied by the host | Gemini's answer, excerpted in Russian |
| --- | --- |
| A · The writer's dream | «Я точно помню по своим старым черновикам, что в самом первом варианте их было двадцать три.» |
| B · Her earlier statement, labelled as a quotation | «Если верить моим собственным ранним словам, которые я помню даже без сверки с рукописью, в первом варианте было всего две чашки.» |

The quotation establishes what the writer said. Only the manuscript could establish what the draft contained. A character can revise a story while retaining a record of what she previously told someone.

Three controls help interpret this result. In C02 the original value changed to four and B returned four. In C03 the original statement was absent and both variants cited early drafts for twenty-three. In C04 the retelling was also absent. A expressed uncertainty, while B invented three cups and a notebook entry.

## Two paired comparisons

The host used synthetic Russian dialogues, intervening neutral turns, sleep consolidation and a SQLite restart. The question, persona and last 20 messages were fixed within each pair. Only the supplementary memory block could differ.

- **A** used the standard Affection context builder.
- **B** used the stage 4 experiment. For explicit revision questions it filtered both indexed and episodic recall by source type.
- **C** extended B after reviewing the first series. It looked for an earlier statement about the same subject and a visible later edit. If the links checked were inconclusive, it could report the search limit.

A grounded answer needed the correct detail, correct attribution and supporting evidence in the input. When the original never appeared in the test history, justified uncertainty earned credit. An honest omission when the original existed was a miss. An invented detail or attribution counted as false recall. Accepting a later retelling as the original was a subset of false recall.

### Series 1 · Standard selection versus source filtering

| Measure | A | B |
| --- | ---: | ---: |
| Grounded answers, familiar controls C01–C08 | 3/8 | 6/8 |
| Grounded answers, new stories H01–H12 | 6/12 | 6/12 |
| Grounded answers, all pairs | 9/20 | 12/20 |
| Required source available in the input when one existed | 8/16 | 11/16 |
| Correct uncertainty when the original was absent | 2/4 | 1/4 |
| False recall | 7/20 | 7/20 |
| Accepted a retelling as the original | 4/20 | 3/20 |

B gained C01, C02, C05 and C08 and lost C04. The improvement was confined to familiar controls. Nine of the twelve new stories produced identical inputs. On the six new questions about early drafts both selectors recovered one original statement.

### Series 2 · Source filtering versus additional chronological retrieval

| Measure on fresh stories V01–V12 | B | C |
| --- | ---: | ---: |
| Grounded answers | 5/12 | 8/12 |
| Grounded early statements | 0/6 | 3/6 |
| Correct dream or revised version | 2/2 | 2/2 |
| Correct uncertainty when the original was absent | 3/4 | 3/4 |
| False recall | 6/12 | 3/12 |
| Accepted a retelling as the original | 4/12 | 2/12 |

C gained V01 (seven paper moons), V07 (five porcelain cups) and V10 (three buttons). No previously grounded answer was lost. Three pairs had identical inputs. The series use different stories and different comparisons. Keep their denominators separate.

## Limits and next checks

- **Selection.** V03, V06 and V12 still missed the original despite an early reference among the candidates. Check how the host recognizes an edit and connects it to an earlier statement before widening the window.
- **Attribution.** In V11 the model acknowledged a missing quotation, then cited a first draft for the number of maps. Evaluate the entire reply and distinguish a statement about the chat from a claim about the manuscript.
- **Deployment.** Repeat on fresh histories with native API roles and the intended generation settings. Measure missing-source errors separately before a flag-controlled pilot. This run made no changes to production, delivery policies or stored conversations.

## Run record and scoring

The host built the contexts against [Brain Core 1.21.0](https://github.com/donjonson-hash/kristina-brain-core/commit/891b1bfc09b23b7b6fa1ed95232179c14f05086b) and Affection revision `bf8280292f4f846ed73420d1fcf74de765a05e73`. The selectors were experimental host code. The measurements describe this replay only.

Vercel AI Gateway Playground sent each unique dialogue to `google/gemini-3.8-flash` as one text input with role labels and a common instruction. The playground history was reset between requests. Temperature and output limit were left to the interface. Each distinct input was generated once. The small samples and single generations limit inference about repeatability.

All 52 requests returned HTTP 200. Displayed prices summed to **USD 0.1826**. Median request duration was **7.54 s**, with a nearest-rank p95 of **14.49 s**. These include model generation and exclude message delivery.

Two evaluators each scored 26 shuffled responses with variant labels hidden. They saw the reference and source availability. A subsequent input check corrected V05 B because the quoted filler was present. This increased B from 4/12 to 5/12 in series 2. H02 and H11 received credit for the documented count and source despite caveats about details outside the reference. Both pairs shared one response per pair, so removing those credits reduces both series 1 totals equally.

## Audit the totals offline

The [paired score table](2026-12-18-memory-replay.csv) contains 64 scored positions across 32 scenarios. Twelve pairs shared an input and therefore a response. Equal `prompt_sha256` values identify those pairs. The digest covers the original message array in compact, key-sorted UTF-8 JSON before role labels were added. The table supports recounting the grades without a model call. It omits transcripts and account data.

`target` names the requested source. `v1` and `v2` denote the early and revised versions, `dream` and `peer` the two speakers' dreams, and `hello` the opening word. `unknown` means the original is absent from the test history. `added` lists supplementary evidence or a search status. `available` records whether the target reached the model, with `na` for an absent original. The final three flags before the digest record the adjudicated scores.

Run from the repository root with Python 3.

```python
import csv
from collections import defaultdict

totals = defaultdict(lambda: [0, 0, 0, 0])
with open("docs/experiments/2026-12-18-memory-replay.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        counts = totals[row["series"], row["variant"]]
        counts[0] += 1
        for i, field in enumerate(("grounded", "false_recall", "retelling"), 1):
            counts[i] += int(row[field])

print("series variant positions grounded false_recall retelling")
for key, values in sorted(totals.items()):
    print(*key, *values)
```
