# Farm / 农场

PR1: backend only, local and unreleased. There is no Farm page or navigation
entry yet. No worker starts. Growing, harvesting, stealing, selling, using
fertilizer and notifications belong to later PRs, not these endpoints.

Approved design: [implementation plan](plans/farm-implementation-plan.md), with
[Horizon's final parameters](plans/farm-final-decisions.md). The literal schema
lists **nine tables and five named indexes**; the plan's “eight tables” and
“four indexes” prose counts are typos. No `farm_daily_xp` table is created.

## Rules and configuration

`Backend/Controller/farm_config.py` is the single source of tuning values.
All coins and unit prices are integers. `_rhu(x) = int(x + 0.5)` rounds
nonnegative values half up, not Python's banker rounding. A cycle yields 10.

| Crop | Category | Hours | Base unit price | Seed cost | Coin unlock / level |
| --- | --- | ---: | ---: | ---: | --- |
| carrot / 胡萝卜 | veg | 1 | 1 | 0 | Free by default |
| wheat / 小麦 | grain | 2 | 2 | 2 | 50 |
| soybean / 大豆 | oil | 4 | 6 | 10 | 150 |
| corn / 玉米 | grain | 8 | 12 | 20 | 400 |
| rapeseed / 油菜 | oil | 12 | 19 | 30 | 800 |
| sunflower / 向日葵 | cash | 16 | 26 | 40 | 1500 |
| cotton / 棉花 | cash | 24 | 40 | 60 | 3000 |
| strawberry / 草莓 | fruit | 3 | 4 | 4 | L2 only |
| watermelon / 西瓜 | fruit | 6 | 9 | 15 | L3 only |
| grape / 葡萄 | fruit | 10 | 16 | 25 | L4 only |
| mango / 芒果 | fruit | 20 | 33 | 50 | L5 only |
| durian / 榴莲树 | fruit | 48 | 60 | 500 | L6 only |

Net hourly income is `(10 × base_price − seed) / hours` for ordinary crops.
The approved coin table is **not strictly monotonic** (wheat < carrot;
cotton < sunflower). Tests preserve the exact table and income bands rather
than change the approved numbers to satisfy the plan's monotonicity wording.
Durian's planned seven 24-hour fruit cycles yield about 17 coins/hour after
the 48-hour growth period; its growth state machine ships in PR2.

| Knob | Value / effect |
| --- | --- |
| `START_PLOTS`, `MAX_PLOTS` | Start with 6 free slots (0–5), maximum 12 |
| `PLOT_PRICES` | Slots 6–11 cost 100 / 200 / 400 / 800 / 1500 / 3000 |
| `SAME_CROP_LIMIT`, `DURIAN_LIMIT` | 3 ordinary / 1 durian concurrently (enforced when planting ships) |
| `WITHER_HOURS`, `PROTECT_MINUTES` | Planned 48-hour collection / 30-minute steal protection windows |
| `WAREHOUSE_CAP` | 200 produce units; fertilizer is separate inventory |
| `STEAL_AMOUNT`, `STEAL_DAILY_CAP`, `OWNER_KEEP_RATIO` | Planned 1 per steal, 10/day, retain at least ceil(half the yield) |
| `FERTILIZER` | Buy for 20 coins; planned use shortens growth by 60 minutes |
| `PRICE_JITTER`, `HOT_SALE_MULT` | Ordinary prices ×0.90–1.10, exactly one hot crop ×1.20; floor at 1 |
| `LOG_RETENTION_DAYS` | Planned log/steal retention 30 days, cleanup when writes ship |
| `STOLEN_NOTIFY_WINDOW_MIN` | Planned stolen-notification collapse window 60 minutes |
| `SHOP_CATEGORIES` | veg / grain / oil / cash / fruit / items, in this order |
| `WRITE_RATE` | 20 write attempts / 60 seconds / user / process |

Prices, steal counts and future daily XP use the **America/Chicago business
day**, never UTC midnight. Timestamps are naive UTC in SQLite and serialized
with `Z`. Time thresholds and ceiling calculations are Python arithmetic
bound into SQL, not SQLite date expressions.

The hot crop uses the SHA-1 integer of the ASCII day modulo 12. A local PRNG
with the same stable day seed generates jitter; Python's process-randomized
`hash()` is not used. Existing complete price rows are read without rewriting.
Missing rows use `INSERT OR IGNORE` and are re-read in the same transaction,
so all workers see the persisted prices. Prices are generated lazily, without
a scheduler, when `/me`, `/shop` or `/warehouse` is requested.

Level unlocks are lazily granted from `xp_db.level_for(get_xp(owner))` during
farm/shop reads and purchases. `INSERT OR IGNORE` grants each eligible fruit
once; durian receives `free_seeds=1`. Re-reading, worker races or a later level
reduction never replenish a consumed sapling or revoke existing unlocks.
Fruit cannot be bought with coins, even when the level has already unlocked it.
Carrot is implicitly unlocked; all other unlocks are recorded with their source.
The `farm_daily` XP rule is registered as +5 / once daily, but PR1 never awards it.

## Tables and transaction boundary

All nine tables are additive in the shared `_data/market.db`, with their own
SQLAlchemy engine and WAL mode. `init_farm_db()` runs `create_all()` followed
by the guarded `_migrate_columns()` seam (empty in PR1), after `init_pet_db()`.

| Table | Key / purpose |
| --- | --- |
| `farm_plots` | `(owner, slot)`; crop timestamps, yield, sequence, fertilizer flag, durian cycles, ready notification sequence |
| `farm_coins` | `owner`; nonnegative balance |
| `farm_coin_ledger` | Autoincrement `id`; owner, delta, kind/ref, balance_after, created_at |
| `farm_warehouse` | `(owner, crop)`; produce quantity |
| `farm_items` | `(owner, item_type)`; fertilizer quantity |
| `farm_crop_unlocks` | `(owner, crop)`; coins/level source, free saplings, unlocked_at |
| `farm_steals` | Autoincrement `id`; thief/owner/slot/crop_seq, crop, amount, Chicago day |
| `farm_log` | Autoincrement `id`; owner/actor/kind, slot/crop/amount, created_at |
| `farm_daily_prices` | `(day, crop)`; persisted integer price and hot flag |

Named indexes: `ix_farm_plots_ready(ready_at)`,
`ix_farm_ledger_owner(owner, created_at)`,
`uq_farm_steal(thief, owner, slot, crop_seq)` (unique),
`ix_farm_steals_thief_day(thief, day)`, `ix_farm_log_owner(owner, created_at)`.
Owner-prefixed composite primary keys serve the inventory/unlock/plot reads.
See [storage reference](data_storage.md#farm-tables) for the columns and growth.

All farm write transactions acquire **`BEGIN IMMEDIATE` before any reads**.
Purchases serialize the next-slot count, unlock check, balance debit and item
increment under one SQLite writer lock, with a 30-second busy timeout. Debit
is one conditional `UPDATE ... WHERE balance >= amount`, checked by rowcount.
Credit is also a conditional SQL increment, protecting SQLite integer range.
Balance is read back before inserting the ledger row, in the same transaction.
Any failure rolls back the balance, ledger, new plot/unlock/items together.
`SUM(ledger.delta) == coins.balance`, and every ledger balance_after must equal
the running total. PR1 exposes no way to mint coins; selling will arrive later.

GET `/me` and `/shop` may lazily create defaults/unlocks/prices, so they also
use the same short write transaction; `/warehouse` initializes prices only.
There are no external calls or XP award operations inside farm transactions.
The limiter is an in-process anti-spam guard: four gunicorn workers can allow
up to 80 attempts / minute. Financial correctness never depends on this guard.
Inactive limiter entries are periodically discarded.

## API (all login required)

Success: `{ok:true, ...}`. Failure: `{ok:false, code, error, params?}`.
Identity comes exclusively from `request.current_user`, never the request body.

| Method | Route | Response / input |
| --- | --- | --- |
| GET | `/api/farm/me` | `plots, coins, level, warehouse_count, warehouse_cap, unlocked, free_seeds, items, steals_today, steal_cap, today` |
| GET | `/api/farm/shop` | `categories:[{key,items:[...]}], prices_day`; crop prices/unlocks/planted counts/limits, fertilizer and next plot |
| GET | `/api/farm/warehouse` | `items:[{crop,quantity,today_price,is_hot}], total, cap`; own positive stock only |
| POST | `/api/farm/buy` | `{item_type:'plot'}` / `{item_type:'unlock',crop}` / `{item_type:'fertilizer',quantity?:1}` → updated Me plus `bought,cost` |

`bought` is `{item_type:'plot',slot}`, `{item_type:'unlock',crop}`, or
`{item_type:'fertilizer',quantity}`. Fertilizer quantity must be a positive JSON
integer, excluding booleans and values whose total price exceeds SQLite's
signed 64-bit integer range. Invalid JSON/non-object bodies return `BAD_ITEM`.

| Status | `/buy` code |
| --- | --- |
| 400 | `BAD_ITEM`, `ALREADY_UNLOCKED`, `MAX_PLOTS` |
| 403 | `LEVEL_ONLY_CROP` |
| 402 | `INSUFFICIENT_COINS` with `{need,have}` |
| 429 | `RATE_LIMITED` |
| 401 | Shared auth errors |

### Retry / idempotency decision

**MVP `/buy` has no idempotency token and explicitly accepts retry risk.** A
retry of a successful-but-lost response can buy another plot (at its new price)
or another batch of fertilizer. Crop unlock retries instead return
`ALREADY_UNLOCKED` without charging twice. Transactions prevent overlapping
requests from double-spending, but do not deduplicate separate purchase intent.
Clients must not automatically retry POST `/buy`; reconcile `/me` after an
ambiguous network failure. If retry-safe purchases become required, add a
unique `(owner, request_token)` purchase record before enabling automatic retry.

## Verification and release boundary

Run Python 3.11 `pytest tests/test_farm_config.py tests/test_farm_economy.py -q
-p no:cacheprovider`, then the full backend suite. Race tests use real file
SQLite, separate connections and `BEGIN IMMEDIATE`: concurrent debits, last
plot, unlocks, fertilizer, prices and level grants. Price determinism is also
checked in separate processes with different `PYTHONHASHSEED` values.
Evidence: [PR1 checks](fix-shots/20261219-farm-pr1/verification.md) and
[synthetic read-only DB audit](fix-shots/20261219-farm-pr1/db-audit.json).

Before **production's first startup of PR1**, the deploy owner must take a
consistent SQLite backup using `.backup` / SQLite backup API, verify that copy
with `PRAGMA quick_check`, retain it, and record the production backup evidence.
The synthetic test snapshot is not that production backup. No existing tables
are changed. Rollback is the previous deployed SHA; leave the new additive
tables in place, without deleting farm balances or ledger rows.

No release bump, push, merge or deployment is part of this implementation.
Fable 5.1 code review and database-reviewer sign-off remain pre-merge gates.
