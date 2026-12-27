# Experiment 69 journal: sandbox, imagination and relationships

Status: **closed as an experiment journal** (27 December 2026). The branches
stay; nothing was deleted. Rebuild is a separate decision — see below.

"69" is the experiment number, not a pull request. What landed here is two
research lines of the Kristina sandbox, recorded as snapshot PRs (each PR is
the line's state after one experiment), plus groundwork and docs.

## Inventory (all PRs closed with a pointer here)

| Line | PR | Dates | Tips (branches, kept) |
|---|---|---|---|
| A · sandbox, imagination, aesthetics | #80–#109 (30 snapshots) | 19–20 Dec | `feat/first-impression-69` |
| B · relationships, promises, boundaries | #110–#123, #125 (15) | 21–22 Dec | `feat/affect-emotional-time-69`, `feat/memory-relations-69` |
| Groundwork "Stage 5" | #72–#74 | 18 Dec | `feat/work-revisions-69` |
| Docs | #68, #124 | 15, 22 Dec | merged 27 Dec |

Ancestry is a continuous snapshot chain within each line; lines A and B are
independent. Every intermediate snapshot is contained in its line's tip, so
the tips are the code and the snapshots are the history.

## What was studied

- Line A: one decision cycle and the right to doubt; promise memory;
  daytime recovery and the right to rest; returning to interrupted work;
  initiative after rest without asking; inner impulse vs intention; the cost
  of an intention; the imagination sandbox (imagined scenes, aesthetic
  preferences, transfer of taste, first impression vs memory).
- Line B: separate evaluation of the experience vs the initiative;
  contact, help and personal boundaries in one episode; privacy expectation
  after an apology; first vs repeated promise breaking; duration of an
  experience; a private note and choosing a confidant; preference change vs
  the past self; credibility of explanations; independence of the decision
  clock.

## Engineering facts (measured 27 Dec 2026)

- Tips are additive: line A adds 343 files and edits 12 core modules
  (+501/−80, the heavy ones: `engine`, `homeostasis`, `state_store`,
  `provenance`); line B adds 296 files and edits 3 (+34622/−1).
- Tests at the tips, on their own trees: line A 1305 passed / 213 skipped;
  line B 1185 passed / 18 skipped / 31 subtests.
- The snapshot PRs conflict with current `main` by construction: they forked
  before the memory ladder (#131–#142) and the autonomous ladder (#143–#180)
  rewrote the core modules they touch. The new modules do not conflict.

## If the line continues: rebuild recipe

1. Take the line's tip tree; copy the NEW files onto current `main`.
2. Port the small core edits by hand (line B first — only `appraisal` and
   `engine` hooks; line A needs real work in `engine`/`homeostasis`/
   `state_store`/`provenance`, which the ladders rewrote).
3. Run the full suite; the tip counts above are the expected floor.
4. Land as ONE PR per line, with this journal as the history reference.

## How to run the tips

    git fetch origin
    git worktree add /tmp/exp69a origin/feat/first-impression-69
    (cd /tmp/exp69a && PYTHONPATH=src pytest -q tests/)
