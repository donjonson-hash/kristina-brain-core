# The same work in different grammatical cases

[Stage 5, issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Earlier readings](uncertainty.md) · [40 synthetic cases](experiments/2026-12-18-title-cases.json)

The author of “Два этажа” wrote about friendship. In a later reading of “Двух этажах” she was less sure. The original, her first reading and the later qualification belong together. A separate play called “Два этажа выше” must keep its own interpretation.

## Matching contract

Exact scoped title hashes take precedence, subject to the existing veto on conflicted renames. If there is no exact match, look up the union of all compatible full-title keys in a single indexed query. Two distinct source rows suffice to veto a choice, regardless of order. Never choose a neighbour by a shared object. Keep punctuation, word order, prepositions and the existing case-folding and ё normalization. The authoring pilot remains opt-in.

Only title lookup expands the finite families of numerals, short adjectives and nouns with alternating vowels. Regular words keep the existing ending rules, with an extra lookup for instrumental plurals. If expansion would exceed 64 combinations, do not use a partial result. Exact lookup remains possible. The same checks cover incoming edits, new readings, retrospective accounts and rename conflicts. Existing stored forms stay valid. No migration or retroactive repair of previously missed readings is performed. A replay from original delivered messages is needed to rebuild those links.

## Evaluation

Each example uses a fresh SQLite store. The reader receives the question after 32 neutral messages, consolidation and restart. Only the prose and question go into the engine. A correct pair requires the exact two source indices and both original quotations. A negative case requires an unavailable or ambiguous result without quotation. The fixture uses **one-based** positions. Its links field records the final association trace for regression inspection, not independent human labels.

| Panel | e8485a9 | First look | After review |
| --- | ---: | ---: | ---: |
| TN, 16 pairs and 8 negatives | 20/24 | 22/24 | 24/24 |
| TH, 8 pairs and 8 negatives | 11/16 | 15/16 | 16/16 |

Separate synthetic panels were prepared without inspecting the implementation. Each first look used a different frozen revision. TN01 and TN10 exposed “переулка” and “алой”. After those changes TH03 missed “Одного дня”. The final replay recovered all 24 pairs and withheld all 16 unsupported answers. These are now known cases. They do not estimate live-chat accuracy.

On the 62 previous uncertainty cases, DC03 and DC07 now return the correct readings. All 53 complete readings with their qualifications and all 9 explicit withdrawals match. On the 819 earlier questions the baseline reproduced every archived decision and source index. Final results are unchanged, including 321 of 452 supported answers, 131 misses, and no returns for 367 unsupported or unrelated questions. Three intermediate links changed across four questions (P07, F18, NB05). None changed an indexed answer.

Run from the repository root with the package installed using `python examples/title_cases.py`. Unit tests also check collisions in both orders, exact priority, misleadingly similar titles, alias conflicts, retrospective mentions and the expansion bound.

The lexicon is intentionally small. An unlisted form can still fail, and a single compatible stem is not proof of identity. Distinct names with one shared inflection remain an important source of ambiguity. The next independent test should include a later competing work, cases where the intended title is absent, and a delayed correction of an earlier interpretation.
