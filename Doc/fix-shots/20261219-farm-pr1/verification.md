# Farm PR1 verification — 2026-12-19

Author: Codex. Branch: `feat/farm-core`, base `e7dfd2b` (1.0.65 + docs rules).
Backend only. No release metadata change, push, merge or deployment.

## Executed checks

- Python 3.11 farm configuration/economy suite: **76 passed** ([output](farm-tests.txt)).
- Python 3.11 complete backend suite: **905 passed, 155 subtests passed** ([output](backend-tests.txt)).
- Exact rounding/crop tables, hot-sale/jitter bounds and persisted prices;
  separate processes with different `PYTHONHASHSEED` values agree.
- Login on all four routes, invalid JSON/object/quantity validation, correct
  400/402/403/429 responses, session-only ownership, shop/warehouse snapshots.
- Six initial plots, all six purchase prices, cap 12, one-time crop unlock,
  fertilizer default/bulk purchases, XP-level unlocks, free sapling once.
- Every economy scenario verifies both `SUM(delta) == balance` and the running
  `balance_after` chain. Failure after a debit rolls back inventory and ledger.
- Real file-SQLite races: 10 debits against 50 coins yield exactly 5 successes;
  concurrent first/last plot, crop unlock, fertilizer, daily prices and L6
  grants preserve balance/caps/uniqueness. First SQL statement of each write
  transaction is explicitly `BEGIN IMMEDIATE`.
- Zero-price seed ledger entry, integer overflow and negative/bool/fractional
  amount rejection. PR1 purchases do not award XP.

## Database evidence

Synthetic-only snapshot; no production data was accessed. The SQLite backup
API produced `.trash/farm-pr1-generated/farm-pr1-review.db` (118,784 bytes, retained locally but
not committed). Audit reader used `scripts/db_audit.py` in read-only mode.

- [Schema/size/count/index audit JSON](db-audit.json), [readable report](db-audit.md).
- [14 captured ORM SELECTs and bound EXPLAIN QUERY PLAN results](query-plans.json).
- Snapshot: 11 tables (9 farm + 2 XP), quick_check `ok`, no duplicate indexes,
  no missing primary keys. Farm rows: prices 12, plots 7, ledger 4, coins 1,
  unlocks 1, items 1, warehouse 1, steals/log 0.
- Every captured SELECT uses an owner/day/username index. Daily steal count
  uses `ix_farm_steals_thief_day`; ledger reads use `ix_farm_ledger_owner`.
  Shop's per-crop count uses a temporary GROUP BY B-tree over at most 12
  owner-indexed plot rows, not an unbounded growing-table scan.
- Audit `busy_timeout=5000` belongs to the independent read-only sqlite3 audit
  connection; farm runtime SQLAlchemy connections configure 30 seconds.
- Tables are additive; init runs twice without damage. Production deployment
  still needs its own verified SQLite backup before first startup; rollback
  is the previous deployed SHA, preserving the new tables.

## Review gate

**UNREVIEWED — author model Codex.** Both requested reviewer spawns were
rejected by tool policy: `agentId is not allowed for sessions_spawn (allowed:
implementer)` for `code-reviewer` (Fable 5.1) and `database-reviewer`. No
independent verdict or P1/P2 finding list exists for this implementation.
The parent must obtain both reviews before merge/push/deploy.

Database risk items handled from the task/plan: stable SHA-1 day seed instead
of Python hash; serialized read-before-write transactions; conditional coin
updates with ledger readback; one-time L6 grants; integer/date math in Python;
no unneeded indexes; explicit ledger 100k-row design-review trigger; backup
and rollback boundaries documented. These are implementation safeguards,
not a substitute for an independent database-reviewer verdict.

## Recorded plan clarifications

- Implement the explicitly listed **nine tables / five named indexes** despite
  the plan's contradictory “eight / four” prose counts.
- Preserve the exact crop table: its coin income is not strictly monotonic,
  so test literal values/income bands rather than retune wheat or cotton.
- Day seeding also makes jitter deterministic; persisted prices remain the
  source of truth after INSERT OR IGNORE.
- `/buy` has no idempotency token in MVP; repeat-success risk is documented.
- README gains only a domain-document index link. The feature row/page/nav
  remain deferred to PR4. Approved planning inputs are archived under Doc/plans.

No UI or frontend code changed; no browser/iPhone check was needed or run.
No real production backup or deployed version verification was performed.
