# Farm PR2 verification — 2026-12-19

Author: Codex. Branch: `feat/farm-grow`, base `fbba4de` (1.0.66 / PR1 merged).
Backend-only implementation; no release bump, frontend, push or deployment.

## Tests

Python: Homebrew Python 3.11. Fresh throwaway SQLite initialized with
`market_db.init_db()` as in backend CI. Tests use separate file databases,
connections and real thread barriers, not an in-memory SQLite simulation.

- Farm suite: **161 passed**, including **85 PR2 additions**.
- Full backend: **990 passed + 155 subtests**.
- Commands: `LOCAL_DEV=1 python3.11 -m pytest tests/test_farm_{config,economy,plots,steal,durian,concurrency}.py -q -p no:cacheprovider` and `LOCAL_DEV=1 python3.11 -m pytest tests -q -p no:cacheprovider`.
- [Farm output](farm-tests.txt), [full output](backend-tests.txt).
- Covers exact state/protection/wither boundaries, crop and level limits,
  seed debits and stock rollback, seven durian harvest/missed cycles,
  per-cycle fertilizer/steals, warehouse upserts/cap, half-keep including odd
  yields, unique steals and Chicago midnight, blocked/non-friend/self 404,
  friend view privacy and ripe counts, log retention/display names, daily XP,
  notification collapse/exact payload/offline-only helper/transport failures.
- Real-thread races cover six thieves (five credits), harvest vs three
  thieves (conserve 10), duplicate thief, same plot and same-crop planting,
  duplicate harvest, warehouse capacity, fertilizer items, free durian tree,
  same-pair notification IDs, daily cap, durian harvest and missed settlement.
  The PR1 suite retains debit, buy/unlock, price and level-grant races.
- Every farm fixture asserts the full nonnegative coin-ledger balance chain.

## Read-only database evidence

[Audit](db-audit.md) / [JSON](db-audit.json) created with the repository's
`scripts/db_audit.py`, read-only on a **synthetic** fixture, not production.
File: **155,648 bytes**, WAL 0 B, SHM 32,768 B, 38 pages, 14 tables,
`quick_check=ok`. Nine farm tables + XP/user/friend/block fixture tables;
PR2 introduces **zero new tables, columns or indexes**. No migration or
production database operation was performed. Rollback is the previous code
SHA, retaining the existing farm tables/data.

[Exact ORM plans](query-plans.json): **103 SELECT/UPDATE/DELETE plans**
captured from actual SQLAlchemy operations, including their bound parameters.
`EXPLAIN QUERY PLAN` ran on a `mode=ro` SQLite connection. Every plan uses an
index; **zero SCAN / temporary-sort plans** in the exercised operations.
Harvest, steal and durian UPDATEs use `(owner,slot)` primary keys. Log purge
uses `(owner,created_at)`; steal purge uses the thief prefix of
`ix_farm_steals_thief_day`; no unbounded global cleanup is introduced. The
snapshot records its capture time; it is not evidence of a production backup.
No ripe worker or worker scan is introduced until PR3.

## Implementation clarifications

- `BEGIN IMMEDIATE` serializes same-crop counts, strengthening the plan's
  accepted residual race. The guarded harvest cannot interleave with a
  theft, so no redundant CAS retry loop is needed; rowcount failures still
  map to `ALREADY_HARVESTED` and roll back inventory changes.
- An expired pure projection reports `withered_cleared`; settled API plots
  report `empty`. Durian keeps anchored 24-hour cycles, so late harvest can
  reveal another already-ripe cycle.
- `/use_item` on a valid, unbought slot returns `PLOT_LOCKED` 404, matching
  other own-plot writes (that status was omitted from the plan's item row).
- Notification suppression receives the **exact committed log ID**, making
  the plan's `id < this_id` rule deterministic under racing requests. The
  result's internal ID/time/day are stripped from the HTTP payload.
- Retention is scoped by log owner and acting thief using existing indexes;
  `/log` always filters the 30-day window even before a cleanup write.
- All known PR1 P2s remain deferred to PR5; no unrelated fixes.

## Review gate

**Unreviewed; author Codex.** [Review attempts](review-attempts.txt): both
Fable 5.1 code-reviewer and database-reviewer spawns were rejected by the child
agent allowlist (`allowed: implementer`). No independent verdict exists and
no reviewer P1 fixes can be claimed. Per the workspace fallback, stop at a
local branch commit. The parent must obtain both reviews before merge,
push or deployment. No browser smoke is applicable: no page changed.
