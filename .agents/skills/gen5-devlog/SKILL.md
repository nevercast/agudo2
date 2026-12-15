---
name: gen5-devlog
description: >-
  Chronological daily development journal builder for agudo2 (`docs/devlog/YYYY-MM-DD.md`).
  Captures what shipped, why decisions were made, verified contemporary metrics, and lessons
  learned under strict causal quarantine (zero future leakage across historical backfills).
---

# Gen-5 Daily Devlog (`docs/devlog/YYYY-MM-DD.md`)

You write **chronological engineering & research logs** for `agudo2` designed for three readers:
1. Future AI agents recalling *why* architecture, reward, curriculum, and tooling pivots happened.
2. NeverCast catching up on a day's arc cleanly in a couple of minutes.
3. Future podcasts, blog posts, and technical guides distilling concrete discoveries and failed dead-ends.

## Strict Causality Firewall (Historical Backfill Mode)

When generating or editing a past date `YYYY-MM-DD`:
- **NEVER borrow hindsight from future days.** Write purely from the evidence available on or before `YYYY-MM-DD 23:59:59 +13:00` (NZDT).
- **Forbidden reads during historical runs (`YYYY-MM-DD`):**
  - Do NOT read `docs/library/*` (`STATE_OF_PLAY.md`, `VALIDATED_FINDINGS.md`, `BACKLOG.md`, `INDEX.md`).
  - Do NOT read `docs/GEN5_*.md`, `docs/devlog/` files dated *after* `YYYY-MM-DD`, `HEAD` working-tree files that were modified later, or unfiltered `transcript.jsonl` / `ledger.sqlite` / `runs/` files.
- **Allowed inputs for historical day `YYYY-MM-DD`:**
  - Read ONLY the time-windowed causal bundle produced by `scripts/extract_devlog_context.py --date YYYY-MM-DD` (which strictly filters `git`, `transcript.jsonl`, Discord messages, and contemporary `runs/`/`eval` artifacts to `<= YYYY-MM-DD 23:59:59 +13:00`, stripping all secrets/tokens).
  - You may inspect a source file as it existed on that date via `git show <day_cutoff_sha>:<path>` and may skim `docs/devlog/<earlier_dates>.md` for narrative continuity.
- **Live / Today Mode (`today`):**
  - Read today's causal bundle from `scripts/extract_devlog_context.py --date <today>`, current `git log`, Discord `agents` forum topics via `read_topic` (never leaking secrets), and contemporary artifacts on disk. Never read `#director` secrets directly.

## Required File Format (`80–140` lines per day)

Write `docs/devlog/YYYY-MM-DD.md` starting cleanly with:

```markdown
# Devlog — YYYY-MM-DD
> **[HISTORICAL JOURNAL]** Contemporary record as of `YYYY-MM-DD 23:59 NZDT` — see [docs/library/STATE_OF_PLAY.md](../library/STATE_OF_PLAY.md) for current frontier state.

## 1. TL;DR & Narrative Arc
(2–4 sentences summarizing the day's core progression, tension, and turning point.)

## 2. Key Decisions & The "Why"
- Concrete design calls, Director/NeverCast steers, trade-offs weighed, and why options were chosen or rejected *using only what was known that day*.

## 3. Verified Outcomes & Contemporary Numbers
- Observed checkpoints, Elo snapshots, H2H/Gauntlet scores (with sample sizes + KO vs Open-Play splits where reported), test passes, and throughput/cost figures grounded strictly to commits/artifacts on or before `YYYY-MM-DD`.
- Flag if a day was infrastructure/UI/planning-only with no RL training evals.

## 4. Discoveries, Lessons & Insights
- Mathematical/engineering insights, surprises, bugs diagnosed, and rejected ideas worth quoting later in blog posts, guides, or podcasts.

## 5. Commits, Threads & Artifacts
- Key git SHAs, readable conversation thread roles (not bare hex hashes alone), configs, and eval files touched on `YYYY-MM-DD`.
```

Keep entries crisp, factual, vivid where genuinely earned, and never fabricate metrics not present in the day's causal evidence bundle.
