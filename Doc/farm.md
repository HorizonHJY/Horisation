# Farm / 农场

PR1–PR3 backend shipped in 1.0.68; PR4 shipped the `/farm` page and For Fun
navigation entry after Pet in 1.0.69. Open to every signed-in member since the
2026-12-25 change (it was a horizon-only closed beta before). The 2026-12-23 plot menu and growth stages are local
and unreleased too; see [Plot menu and growth stages](#plot-menu-and-growth-stages-2026-12-23-local--unreleased).

## Who can play (open to all members, confirmed 2026-12-25)

Every signed-in role can use `/farm` and `/api/farm/*`. Guests cannot: the API
answers 401 and the page sits behind `PrivateRoute`, so a visitor is sent to
sign in.

`farm_controller.FARM_CLOSED_BETA = False`. Setting it to `True` closes the API
to everyone but `horizon` again (403); the page and menu gates (a role check on
the route in `App.jsx`, `roleOnly` in `nav.js`) would have to be put back with it.

Approved design: [implementation plan](plans/farm-implementation-plan.md), with
[Horizon's final parameters](plans/farm-final-decisions.md). The literal schema
lists **nine tables and five named indexes** (a tenth, `farm_purchases`, came on 2026-12-25); the plan's “eight tables” and
“four indexes” prose counts are typos. No `farm_daily_xp` table is created.

## Daily price board (2026-12-20 follow-up, local / review pending)

Farm is independent of Market: My Farm no longer has a Visit the Market button,
and `POST /api/farm/event` / `record_event` have been removed. Old `market_click`
log rows remain readable; no data cleanup or schema change is needed.

The **Prices / 行情** tab shows all 12 crops, including locked crops, with small
crop art, localized crop names, today's and yesterday's integer coin unit prices,
percentage changes (`↑ x.x%`, `↓ x.x%`, or `—` for unchanged) and the hot badge.
Changes use `(price - prev_price) / prev_price × 100`; accessible change labels
also state up/down/unchanged, so direction never depends on color alone.
The semantic table keeps column/row headers at both 390px (compact rows) and
1440px; its container query reduces padding and artwork without hiding columns.
It uses existing theme tokens and the same read/retry and visible 30-second
polling paths as the other tabs.

`GET /api/farm/prices` requires login.
It calls `get_price_board()` without opening a database transaction: `day` comes
from the Chicago `today_key()`, and yesterday is computed by date arithmetic,
including month/year/leap-day boundaries. Both days use pure `daily_prices(day)`;
ordinary shop/sale price persistence continues through `ensure_prices(day)`.
The extracted helper preserves the SHA-1 day seed, config crop order, local
`random.Random(seed)` and no random draw for the hot crop, exactly matching the
previous persisted behavior. A board read writes no `FarmDailyPrice` rows.

Verification: [follow-up evidence](fix-shots/20261220-farm-prices/verification.md).

## Rules and configuration

`Backend/Controller/farm_config.py` is the single source of tuning values.
All coins and unit prices are integers. `_rhu(x) = int(x + 0.5)` rounds
nonnegative values half up, not Python's banker rounding. A cycle yields 10, a
carrot cycle 7 (`'yield'` in the crop's row).

| Crop | Category | Hours | Base unit price | Seed cost | Coin unlock / level |
| --- | --- | ---: | ---: | ---: | --- |
| carrot / 胡萝卜 | veg | 1 | 2 | 0 | Free by default |
| wheat / 小麦 | grain | 2 | 3 | 1 | 50 |
| soybean / 大豆 | oil | 4 | 7 | 10 | 150 |
| corn / 玉米 | grain | 8 | 15 | 26 | 400 |
| rapeseed / 油菜 | oil | 12 | 22 | 28 | 800 |
| sunflower / 向日葵 | cash | 16 | 30 | 36 | 1500 |
| cotton / 棉花 | cash | 24 | 47 | 62 | 3000 |
| strawberry / 草莓 | fruit | 3 | 5 | 5 | L2 only |
| watermelon / 西瓜 | fruit | 6 | 11 | 17 | L3 only |
| grape / 葡萄 | fruit | 10 | 19 | 30 | L4 only |
| mango / 芒果 | fruit | 20 | 38 | 50 | L5 only |
| durian / 榴莲树 | fruit | 48 | 60 | 500 | L6 only |

Net hourly income is `(yield × base_price − seed) / hours` for ordinary crops. Since
2027-01-02 it **never falls along the unlock order** (coin order and level order each):
carrot 14, wheat 14.5, soybean 15, corn 15.5, rapeseed 16, sunflower 16.5, cotton 17;
strawberry 15, watermelon 15.5, grape 16, mango 16.5, durian about 17 over its whole life. A test holds the
order. On soil 2 and 3, where whole units are rounded, carrot is a little ahead of wheat.
A crop that was already growing at the change keeps the yield it was planted with, and
stock in a warehouse sells at the day's price. A day's prices are stored when first read,
so new base prices start with the next Chicago day.
Durian's seven 24-hour fruit cycles yield about 17 coins/hour after
the 48-hour growth period; its growth state machine is described below.

| Knob | Value / effect |
| --- | --- |
| `START_PLOTS`, `MAX_PLOTS` | Start with 6 free slots (0–5), maximum 12 |
| `PLOT_PRICES` | Slots 6–11 cost 100 / 200 / 400 / 800 / 1500 / 3000 |
| `TREE_PITS`, `TREE_CROPS` | The two tree places (slot 12 mango at level 5, slot 13 durian at level 6). The planting limits `SAME_CROP_LIMIT` / `DURIAN_LIMIT` were removed 2026-12-24 |
| `WITHER_HOURS`, `PROTECT_MINUTES` | 48-hour collection / 30-minute steal protection windows |
| `WAREHOUSE_CAP` | 200 produce units; fertilizer is separate inventory |
| `STEAL_AMOUNT`, `STEAL_DAILY_CAP`, `OWNER_KEEP_RATIO` | 1 per steal, 10 a day **from each friend** (no total over all friends), retain at least ceil(half the yield) |
| `HELP_GROW_PCT`, `HELP_MAX` | A friend's free help: 6% of the crop's full growing time per plot, at most 3 times per cycle (18%), once per friend |
| `FERTILIZER` | Buy for 20 coins; use shortens growth by 60 minutes, at most by half of that crop's growing time |
| `PRICE_JITTER`, `HOT_SALE_MULT` | Ordinary prices ×0.90–1.10, exactly one hot crop ×1.50; floor at 1 |
| `LOG_RETENTION_DAYS` | Log/steal retention 30 days, owner-/thief-scoped cleanup on log writes |
| `STOLEN_NOTIFY_WINDOW_MIN` | Stolen-notification collapse window 60 minutes |
| `SHOP_CATEGORIES` | veg / grain / oil / cash / fruit / items, in this order |
| `WRITE_RATE` | 20 write attempts / 60 seconds / user / process |

Prices, steal counts and daily XP use the **America/Chicago business
day**, never UTC midnight. Timestamps are naive UTC in SQLite and serialized
with `Z`. Time thresholds and ceiling calculations are Python arithmetic
bound into SQL, not SQLite date expressions.

The hot crop uses the SHA-1 integer of the ASCII day modulo 12. A local PRNG
with the same stable day seed generates jitter; Python's process-randomized
`hash()` is not used. Existing complete price rows are read without rewriting.
Missing rows use `INSERT OR IGNORE` and are re-read in the same transaction,
so all workers see the persisted prices. Prices are generated lazily, without
a scheduler, when `/me`, `/shop`, `/warehouse` or `/sell` is requested.

Level unlocks are lazily granted from `xp_db.level_for(get_xp(owner))` during
farm/shop reads, purchases and planting. `INSERT OR IGNORE` grants each eligible fruit
once; durian receives `free_seeds=1`. Re-reading, worker races or a later level
reduction never replenish a consumed sapling or revoke existing unlocks.
Fruit cannot be bought with coins, even when the level has already unlocked it.
Carrot is implicitly unlocked; all other unlocks are recorded with their source.
After a successful harvest or steal commits, the controller calls
`xp_db.award(user, "farm_daily", chicago_day, day=chicago_day)` outside the farm
transaction. Harvest and steal share +5 XP once per Chicago day. Responses
carry `farm_xp_awarded` and `xp_delta` (5 or 0). No second XP guard table exists.

## Tables and transaction boundary

All eleven tables are additive in the shared `_data/market.db`, with their own
SQLAlchemy engine and WAL mode. `init_farm_db()` runs `create_all()` followed
by the guarded `_migrate_columns()` seam (first used for `soil`, 2026-12-29), after `init_pet_db()`.

| Table | Key / purpose |
| --- | --- |
| `farm_plots` | `(owner, slot)`; crop timestamps, yield, sequence, fertilizer flag, durian cycles, ready notification sequence, soil level |
| `farm_coins` | `owner`; nonnegative balance |
| `farm_coin_ledger` | Autoincrement `id`; owner, delta, kind/ref, balance_after, created_at |
| `farm_warehouse` | `(owner, crop)`; produce quantity |
| `farm_items` | `(owner, item_type)`; fertilizer quantity |
| `farm_crop_unlocks` | `(owner, crop)`; coins/level source, free saplings, unlocked_at |
| `farm_steals` | Autoincrement `id`; thief/owner/slot/crop_seq, crop, amount, Chicago day |
| `farm_helps` | `(owner, slot, crop_seq, helper)`; one friend's fertilizer on one crop cycle, created_at. Rows of older cycles go when the plot is helped again |
| `farm_log` | Autoincrement `id`; owner/actor/kind, slot/crop/amount, created_at |
| `farm_daily_prices` | `(day, crop)`; persisted integer price and hot flag |
| `farm_purchases` | `(owner, token)`; one completed purchase: item, result JSON, cost, created_at |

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
the running total. Planting records seed debits (including a zero-delta free sapling record);
selling credits one ledger row per crop in the same stock transaction.

GET `/me` and `/shop` may lazily create defaults/unlocks/prices and settle crops, so they also
use the same short write transaction; `/warehouse` initializes prices only.
Friend reads also settle crops under `BEGIN IMMEDIATE`. Identity/friend/block
lookups and XP awards run outside farm transactions; no network calls run inside.
The limiter is an in-process anti-spam guard: four gunicorn workers can allow
up to 80 attempts / minute. Financial correctness never depends on this guard.
Inactive limiter entries are periodically discarded.

## API (all login required)

Success: `{ok:true, ...}`. Failure: `{ok:false, code, error, params?}`.
Identity comes exclusively from `request.current_user`, never the request body.

| Method | Route | Response / input |
| --- | --- | --- |
| GET | `/api/farm/me` | `plots (each with soil 0–3), soils:[{price,bonus,hours_pct}], coins, level, warehouse_count, warehouse_cap, unlocked, free_seeds, items, today` |
| GET | `/api/farm/shop` | `categories:[{key,items:[...]}], prices_day`; crop prices/unlocks/planted counts/limits, fertilizer and next plot; plus `progress`, `levels`, `xp_sources` |
| GET | `/api/farm/prices` | Read-only `day,items:[{slug,zh,en,category,price,prev_price,is_hot}]` for all 12 crops; prices in coins per crop, Chicago business day |
| GET | `/api/farm/prices/history?crop=&days=7\|30` | Read-only `crop,days,today,points:[{day,price}]`, oldest first, from the first stored day at the earliest, ending today; 400 `UNKNOWN_CROP` / `BAD_RANGE` |
| GET | `/api/farm/warehouse` | `items:[{crop,quantity,today_price,is_hot}], total, cap`; own positive stock only |
| POST | `/api/farm/sell` | `{items:[{crop,quantity}]}` → updated Me + `sold:[{crop,quantity,unit_price,coins}],coins_gained` |
| POST | `/api/farm/buy` | `{item_type:'plot'}` / `{item_type:'unlock',crop}` / `{item_type:'fertilizer',quantity?:1}` → updated Me plus `bought,cost` |
| POST | `/api/farm/plant` | `{slot,crop}` → updated Me + `planted` |
| POST | `/api/farm/plant_all` | No body → updated Me + `crop,planted:[slot],cost,skipped:[{slot,code}]`; the field crop sown last on every empty field plot; 400 `PLOT_NOT_EMPTY` when none is empty, 402 `INSUFFICIENT_COINS` when not one seed can be paid |
| POST | `/api/farm/harvest` | `{slot}` → updated Me + `gained,crop,farm_xp_awarded,xp_delta` |
| POST | `/api/farm/harvest_all` | No body → updated Me + `harvested:[{slot,crop,gained}],skipped:[{slot,code}],gained,farm_xp_awarded,xp_delta`; 400 `NOTHING_RIPE`, 409 `WAREHOUSE_FULL` when no plot fits |
| POST | `/api/farm/steal` | `{owner,slot}` → `gained:1,crop,yield_left_hidden:true,steals_today,warehouse_count,farm_xp_awarded,xp_delta`; never the owner's yield |
| POST | `/api/farm/steal_all` | `{owner}` → `stolen:[{slot,crop,gained:1}],skipped:[{slot,code}],gained,steals_today,warehouse_count,farm_xp_awarded,xp_delta`; nothing taken: 429 `DAILY_LIMIT`, 409 `WAREHOUSE_FULL` or 400 `NOTHING_TO_STEAL` |
| POST | `/api/farm/help` | `{owner}` → `helped:[slot],percent:6`; every growing plot of a friend at once, free; 400 `NOTHING_TO_HELP`, 404 `FARM_NOT_VISIBLE` |
| POST | `/api/farm/use_item` | `{item_type:'fertilizer',slot}` → updated Me + `new_ready_at` |
| POST | `/api/farm/upgrade_plot` | `{slot,soil}` (`soil` = the level the plot has now) → updated Me + `upgraded:{slot,soil},cost` |
| POST | `/api/farm/uproot` | `{slot,crop_seq}` → updated Me + `uprooted:{slot,crop}`; growing crops only, nothing refunded |
| GET | `/api/farm/friends` | `friends:[{username,display_name,avatar_url,steal_count}]`, plots to take from first; no blocked pairs |
| GET | `/api/farm/u/<username>` | `owner:{username,display_name},plots,steals_today,steal_cap`; friends only, no self |
| GET | `/api/farm/log?limit=50&since=` | Own `today,events:[{id,day,actor,actor_display,kind,amount,crops:[{crop,n}],created_at}]`: one per person, Chicago day and kind, `id` and `created_at` of its newest row; `since` counts only rows after that id. Newest first, 30-day window, limit (events, not rows) clamped to 1–100 |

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

**Every `/buy` carries a purchase number (since 2026-12-25).** `token` is
required, 16–64 letters, digits or hyphens; anything else is 400
`BAD_PURCHASE_TOKEN`. `farm_db._purchase` does all of this in one
`BEGIN IMMEDIATE` transaction: look the number up in `farm_purchases`, debit,
deliver, write the row. So:

- The same number again, in sequence or at the same moment on another worker,
  returns the first `bought` / `cost` with the *current* Me snapshot and
  `replayed: true`. Nothing is charged.
- A refused purchase (not enough coins, already unlocked, …) rolls back whole
  and leaves no row, so its number can be used again.
- The same number for a different item is 409 `PURCHASE_TOKEN_REUSED`. Numbers
  belong to one player; two players may use the same one.

Rows are never purged: deleting one would let its number charge again. They are
small and grow with purchases, like the coin ledger.

On the page, `lib/farmPurchase.js` makes the number and keeps it until the server
says the purchase went through, so pressing Buy again after a lost answer repeats
the same purchase. It is kept in
`sessionStorage`, so a page reload does not lose it; another tab has its own. All Buy buttons are locked while
an answer is awaited. The client still never retries by itself.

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


## Growth and settlement (PR2)

Normal crop: `empty → growing → ripe → harvest → empty`. The pure
`plot_state(row, now)` projects time, never mutates storage; an expired row
projects `withered_cleared`. Reads settle it to `empty` with a guarded UPDATE.
Ripe begins exactly at `ready_at`; wither begins exactly 48 hours later.
Harvest uses all remaining produce, including any thief deductions. Planting
requires a bought slot, a current fruit level (even if an old unlock remains),
an unlocked crop, seed coins and no more than 3 active copies (1 durian).
Expired plots are settled before counting. Each planting increments `crop_seq`.

Durian: plant → 48-hour sapling → seven cycles, each with yield 10. Cycle 0
opens at `ready_at`; subsequent cycles follow the previous `next_fruit_at + 24h`,
not the harvest time. Late collection can therefore make the next cycle
immediately ripe. Harvest or a missed cycle increments `fruits_taken` and
`crop_seq`, rearms yield and resets fertilizer. At `next_fruit_at + 48h` the
cycle is lost; settlement loops at most seven times without crediting produce.
After the seventh collected/lost cycle the slot is empty. The first eligible
L6 planting consumes its free sapling atomically and records ledger
`buy_seed / durian:free / delta=0`; later saplings cost 500 coins.

Fertilizer consumes one item per plot/cycle, only while growing, and subtracts
60 minutes in Python, at most half of the crop's full growing time. Normal crops move both ready and wither timestamps;
durian saplings move ready and next-fruit together, later waits move only
next-fruit. The new ready time may be in the past. Steal protection is always
30 minutes after that new ready time, not after the item-use request.

## Theft, visibility and concurrency

A friend steals 1 unit once per `(thief,owner,slot,crop_seq)`, no more than
10 times per Chicago day from one owner, only after the 30-minute protection window. The
owner retains at least `ceil(yield_total / 2)`: 5 of 10, or 4 of a carrot's 7. Both harvest and theft check **total** warehouse capacity
200, then use an atomic stock upsert. Full storage rolls back the entire
operation, including the thief's unique row, daily count and owner deduction.

`/steal_all` (since 2026-12-25, the only theft the page sends) goes through every
ripe plot of one friend in slot order. `farm_db._take_one` is the per-plot step it
shares with `/steal`, so every rule above holds for each plot. Each plot has its own
savepoint inside one `BEGIN IMMEDIATE`: a refused plot leaves nothing behind and is
reported in `skipped` with its code. A durian gives one per cycle.

`/help` (2027-01-02) is the other thing one tap does on a friend's farm. `_helpable` picks
the growing plots with fewer than `HELP_MAX` rows in `farm_helps` for the current
`crop_seq` and none by this friend; `friend_farm` marks the same plots `helpable`. Each
becomes ready `HELP_GROW_PCT` of its full growing time (after soil) sooner, never before
now. It costs nothing, pays nothing, gives no XP and leaves the owner's own
`fertilizer_used` alone. The row's primary key and the write lock keep two taps or two
friends at once inside the limits.

Every mutation starts `BEGIN IMMEDIATE` before its reads, and conditional
plot/item/stock updates check rowcount. This also serializes same-crop counts
(the implementation does not leave the residual race accepted by the plan).
With this lock, normal harvest needs no CAS retry loop: no thief can commit
between reading yield and updating it; a failed guarded update still returns
409 `ALREADY_HARVESTED`. A request acquiring the lock after harvest sees
`PLOT_EMPTY` / `NOT_RIPE`, as appropriate, rather than a lost-CAS error.
There is no SQLite date arithmetic: ready/protection/wither/retention thresholds
are Python datetime bind parameters.

Self farm visits, strangers and either-direction blocks return the same
404 `FARM_NOT_VISIBLE`; self-stealing is 403 `SELF_STEAL`. Friend plots omit
`yield_total`, `yield_left` and `fertilizer_used`; add `stealable` and
`stolen_by_me`. `steal_count` in the friend list counts the plots that are ripe, past
protection, above the owner's minimum and not yet taken from by the visitor
(`_open_to_theft`); `stealable` on a farm additionally checks the visitor's cap for this friend
and storage. Who may be visited is `moderation_db.visitable_friends`, one rule for the
list and the farm itself. Names use display name or `Member`, never a
login-name presentation fallback. Identity queries select only public fields.

Additional errors: 400 `BAD_SLOT`, `NOTHING_TO_STEAL`, `NOTHING_TO_HELP`, `PLOT_NOT_EMPTY`, `UNKNOWN_CROP`,
`TREE_NEEDS_PIT`, `PIT_WRONG_CROP`, `NOT_RIPE`, `PLOT_EMPTY`, `BAD_ITEM`,
`ALREADY_RIPE`, `ITEM_ALREADY_USED`, `NO_ITEM`, `BAD_EVENT`; 403 `CROP_LOCKED`,
`PROTECTED` (`until`), `SELF_STEAL`; 404 `PLOT_LOCKED`, `FARM_NOT_VISIBLE`;
409 `WAREHOUSE_FULL` (`space`), `ALREADY_HARVESTED`, `ALREADY_STOLEN`,
`OWNER_PROTECTED`; 429 `DAILY_LIMIT` (`cap`) / `RATE_LIMITED`.
Insufficient seed coins preserve 402 `INSUFFICIENT_COINS` (`need`,`have`).
`/use_item` also returns 404 `PLOT_LOCKED` for a valid but unbought slot.

## Activity and stolen notifications

Successful theft and help write the owner's named log; `/log` adds the rows up to one
event per person, Chicago day and kind before it applies its limit. Market clicks write the
actor's own log. Logs older than 30 days are deleted on log writes for that
owner; stale steal rows are purged for the acting thief on theft/event writes.
These filters use existing owner/thief indexes, not a global growing-table
scan. `/log` independently filters the 30-day window, so an inactive owner's
old records are never returned. No anonymous activity, friend-feed merge, or
new analytics tables are added.

After commit, `/steal`, `/steal_all` and `/help` check preceding log IDs of the same kind (before the
first of the batch) within 60 minutes for that exact `(thief,owner)`. Passing the committed log ID prevents two racing
requests from both seeing the other as the current event. Only the first
emits `farm_stolen {thief,thief_display,count,slot,crop}` to `user_<owner>`: one
notice per batch, `count` crops, `slot` and `crop` of the first one. Help emits
`farm_helped {helper,helper_display,count}` the same way, with push tag `farm-helped-<helper>`.
Any intervening theft extends the sliding suppression window. The existing
`_push_if_offline` sends `{title,body,url:'/farm',tag:'farm-stolen-<thief>'}`
with `sender=thief` (preserving the push helper's block check). Online owners
receive no push. Notification transport failure is logged without failing
an already committed theft. There is no ripe reminder (see below).

## PR2 verification and review boundary

Evidence: [test and audit results](fix-shots/20261219-farm-pr2/verification.md).
No schema/index migrations, frontend, release bump, push or deployment in PR2.
The branch requires Fable 5.1 code review and database-reviewer sign-off before
merge; review status is recorded with the evidence and implementation log.


## Selling (PR3)

`POST /api/farm/sell` accepts a non-empty list of unique, known crop slugs and
positive integer quantities (not booleans, fractional/string values or values
outside SQLite's signed integer range). Invalid inputs return 400 `BAD_ITEMS`;
missing/insufficient own stock returns 400 `NOT_ENOUGH_STOCK {crop,have}`.
Authentication and the shared 20-write-attempts/60-second limiter apply (401/429).

One `BEGIN IMMEDIATE` covers daily price initialization, each guarded
`UPDATE farm_warehouse ... WHERE owner=? AND crop=? AND quantity>=?`, its coin
credit and `farm_coin_ledger(kind='sell',ref=crop,balance_after)`. If any crop
fails, earlier deductions, credits, ledger entries and lazy initialization all
roll back. Each sold row reports its persisted Chicago-day unit price and total;
`coins_gained` is their sum. Zero-quantity rows for the seller are deleted, and
`/warehouse` stays positive-stock only. Other owners' inventory is untouched.
No XP is awarded for selling. The response includes the updated Me snapshot.
Unlike purchases, sales have no retry token (stock that is gone cannot be sold twice): after an ambiguous response reconcile
`/warehouse` and `/me` before another POST, which is a new sale intent.

## No ripe reminder (removed 2026-12-25)

Horizon 2026-12-25: a ripe crop sends nobody anything, neither a push nor a
message on the site. The minute worker, the `farm_ripe` event and their tests
are gone. The page still shows a ripe crop by itself: it re-reads the farm when
a crop's time is up and every 30 seconds while visible. Theft notices are
unchanged. The `farm_plots.notified_ready_seq` column stays in the database,
unused, because existing data is not altered.

## PR3 verification and review boundary

Evidence: [tests, exact ORM plans and synthetic read-only audit](fix-shots/20261219-farm-pr3/verification.md).
No frontend or live push delivery was tested; transport assertions are stubbed.
Author Codex. Parent reviews: Fable 5.1 code review **PASS WITH P2** and
database-reviewer **PASS WITH P2**, no P1. Recorded P2s: withered crops can
still be selected by the ripe query after worker downtime of 48h or more;
worker startup failure has no fallback; duplicated `_push_if_offline` logic;
no retention purge on `farm_coin_ledger`; cross-module use of private
`farm_db._utcnow`.


## Tree pits and no planting limit (2026-12-24, 1.0.82)

Horizon 2026-12-24 (follow-up call): ordinary crops must not have a planting limit, and a tree
standing on a field tile looks wrong, so trees get one or two places of their own beside the field.

- **No limit.** `SAME_CROP_LIMIT` (3 plots per crop) and `DURIAN_LIMIT` are removed from
  `farm_config.py`. `/plant` no longer answers `CROP_LIMIT_EXCEEDED`; `/shop` items carry
  `limit: null` and a new `tree` flag. A tab opened before the release treats null as "limit reached" and greys out every seed until it is reloaded.
- **Tree pits.** `farm_config.TREE_PITS = {12: mango, level 5; 13: durian, level 6}`. A pit is an
  ordinary `farm_plots` row whose slot number is past the field's (no new table, no new column), so
  growth, harvest, harvest all, fertilizer, uproot, theft and the friend view work
  on it unchanged. `_prepare` creates the row for free once the owner's platform level reaches the
  pit's level. A pit is not a field plot: it is not counted for the next plot to buy.
- **Rules in `/plant`.** A tree in a field slot is 400 `TREE_NEEDS_PIT`; a crop the pit is not for
  is 400 `PIT_WRONG_CROP`; a pit below its level has no row and answers 404 `PLOT_LOCKED` like an
  unbought plot. `BAD_SLOT` now means neither 0–11 nor a pit.
- **Payloads.** Every plot has `kind: 'field' | 'tree'`. `/me` (and every response that carries
  the Me snapshot) adds `tree_pits: [{slot, level, crops, unlocked}]`, so the page can draw a pit
  that is still locked and say at which level it opens.
- **Page.** `PlotGrid` places the two trees beside the field, four tenths of a tile clear of its back
  edges. A tree stands on the lawn, not on a soil tile (Horizon 2026-12-24: no small field under the
  tree): `TreeGround` draws its shadow, a ring of turned earth and the grass around it, `TreeArt`
  the tree itself (bark trunk and branches, a crown of scalloped leaf masses in three tones with single
  leaves over them, fruit on stalks; durian fruit hangs under the branch tiers and shows green between
  fruit cycles). Stages: a shoot, a staked sapling, a young tree, the full tree. The shop icon keeps
  the small `CropArt` drawing. The tap area is one tile at the tree's foot plus its crown. An empty
  place is a bed of earth with a tagged stake. With the trees there, the scene leaves out the apple
  tree that stood on that spot and moves the sheep clear. Position: one on each side of the back corner on a phone, both off the back right
  edge on a desktop. They come after the field in the DOM (Tab walks the field first) and are placed
  under it with `z-index: -1`. An open pit is a normal `LandPlot`; a pit still locked is `LockedPit`
  (a bed in the lawn, a sign with the level; a tap says which level opens it, no menu). `menuModel` offers a
  pit only its own tree and never offers a tree on a field plot. Labels say "Tree pit", not a plot
  number. The Shop line for a crop reads "Planted on N" and, for a tree, where it grows.
- **Trees already standing in the field** (planted before this change) are left alone: they keep
  growing and fruiting where they are and can be harvested or uprooted; no migration moves them. Only
  new planting is refused there. While one stands in the field its owner can also plant the pit.

## Crops in the soil, one highlight, a living scene (2026-12-24, local / unreleased)

Plan: [plan](plans/2026-12-24-farm-crops-in-soil.md). Frontend only; no API, table or string changed.

### Crops grow out of the ground

- The planted mound and its crop "sticker" are gone. A plot's soil top is always the same ridged ground;
  what stands on it comes from `lib/cropField.js`: `cropField(crop, stage)` returns where each plant
  stands (on a ridge crest, inside the diamond, sorted back to front), its size, and whether it is a
  tree. Numbers only, unit-tested (`cropField.test.js`).
- `components/farm/FieldCrop.jsx` puts one picture per plant on those points (see
  [Pictures](#pictures-2027-01-02)).
- `LandPlot.jsx` `Soil` draws a soft shadow and a tight contact shadow for each plant on the soil
  itself, on the side away from the sun. Order in a plot: soil, shadows, plants, glints, ring.
- **First stage is the same for every crop.** `lib/farm.js` `fieldStage(plot, now)` adds `sown` for
  the first `SOWN_SHARE` (10%) of the growth time: six dark seeds in a patch of turned soil. After
  that every crop shows the same six seedlings until `growing`. `artStage` is unchanged (cards and
  the friend view still use it); `GROWTH_STAGES` and the server are untouched.
- A grown field nearly fills its tile and leans over the tile behind. **The tile's diamond is the
  only tap target** (`.farm-hit`); crops take no pointer events, so the plot behind a tall crop is
  still its whole tile.

### One highlight

`components/farm/PlotRing.jsx` (`.farm-ring`) is the only plot highlight: a cream band with a dark
line inside it, cut with `clip-path` on the tile's own box. Hover, keyboard focus, the guide's target
and the open plot use it in the page; `PlotMenu` draws the same component at the tile's measured box
and re-measures on resize, scroll and when the tile or the scene changes size. The old SVG ring and
`.farm-menu-spot` are removed. `farm-ui-check.mjs` asserts the two boxes agree within half a pixel.

### Scene

- Phone tiles: `--tilt` .6 (was .78).
  At 390px a tile is 103×62 px.
- Every plot not bought yet is drawn as wild ground (`MAX_PLOTS - owned`), not just the next one.
- Scarecrow, hay bales, well and watering can are removed from `FarmScene.jsx`; the drawing is kept in
  `_archive/frontend-components/FarmSceneProps.jsx`.
- Animals are CSS keyframes only: a hen and a sheep walk a short path and turn (`farm-walk`), with
  legs (`farm-gait`), a pecking hen, a grazing sheep, chicks, and a frog that hops by the pond with
  ripples. `Lawn` decides from the visible width and depth which animals fit; on a phone a hen and a
  sheep stand in the bottom corners. Clouds now cross the whole sky (`farm-drift`, two to three minutes a pass).
- Everything stops under `prefers-reduced-motion: reduce`, when the tab is hidden and when the scene
  is scrolled out of view, by the rules that were already there.
- Not in this round: weather.

## Pictures (2027-01-02)

Soil, crops, their icons and the seed packets are WebP pictures in `frontend/src/assets/farm/`, not SVG.

- `lib/farmArt.js` finds a picture by its name, so a new file is used as soon as it is in the folder:
  `soil-<level>`, `sprout` and `withered` (shared by every crop), `<crop>-growing`, `<crop>-ripe`,
  `icon-<crop>` (the produce), `seed-<crop>` (the packet in the shop and the plot menu).
- A plant stands on a square canvas with its root at 50% / 83%; `cropField` sizes it, so a crop has the
  same size on the page as the drawing it replaced.
- `loadField` decodes what the plots show before the field appears (2.5 s at most on a slow network);
  the ripe pictures follow in the background. All files are about 1 MB together, a field loads only its own.
- Still drawn as SVG until a picture comes: mango and durian (`TreeArt`, their icons in `CropArt`), the
  tree pits, wild land with its sign, and the seeds of a plot just sown (`Soil`).

## Plant all (2027-01-02)

A long press (450 ms, `lib/useHold.js`) on an empty field plot, or Shift+Enter on it, sows every empty
field plot. `POST /plant_all` decides everything on the server: the crop is the field crop this farm
bought seeds for last (carrot on a farm that never did), plots go in slot order through `farm_db._plant`,
the same step as a single planting, inside one `BEGIN IMMEDIATE`. When the coins run out the rest stays
empty and is reported in `skipped`; a repeated call finds no empty plot and pays nothing. Tree pits are
left out. Moving the finger, a second finger or a scroll cancels the press, and a tap still opens the plot
menu. Browser check: `FARM_ONLY=hold` in `farm-ui-check.mjs`; backend: `tests/test_farm_plant_all.py`.

## Soil levels (2026-12-29)

Each field plot has a soil level, bought one step at a time. Rules and prices
agreed by Horizon; plan:
[plans/2026-12-29-farm-land-upgrade.md](plans/2026-12-29-farm-land-upgrade.md).

| `soil` | Name | Price | Yield | Growing time |
| --- | --- | --- | --- | --- |
| 0 | 黄土 Plain | — | 10 | 100% |
| 1 | 红土 Red | 2,500 | 11 | 100% |
| 2 | 黑土 Black | 8,000 | 12 | 90% |
| 3 | 金土 Golden | 25,000 | 13 | 80% |

- `farm_config.SOILS` holds the numbers (`price`, `bonus`, `hours_pct`);
  `validate_config` checks them. The page reads them from `me.soils`, so a price
  changes in one place.
- All 12 field plots must be owned first. No account level, no skipped step, no
  refund, no downgrade. Tree pits have no soil level.
- `plant()` is the only place the level is used: it sets `yield_total` and
  `ready_at`. A crop in the ground is never touched; the next planting gains.
  The first carrot still takes 60 seconds. Fertilizer never sets `ready_at` before
  `planted_at`, which matters for a carrot on black or golden soil.
- `soil` belongs to the plot, not to the crop: harvest, uproot and wither leave it
  (`_clear_values`). Theft rules are unchanged: one per friend, the owner keeps half.
- `POST /upgrade_plot {slot, soil}` sends the level the player sees. Debit, ledger
  row (`kind='upgrade_plot'`, `ref='<slot>:<new level>'`) and the conditional
  UPDATE run in one `BEGIN IMMEDIATE` transaction, so two taps or two devices pay
  once and the second gets `PLOT_CHANGED`.
- `_migrate_columns` adds `farm_plots.soil INTEGER NOT NULL DEFAULT 0`: existing
  plots become plain soil, coins and crops stay as they are. The previous version
  of the app still runs on the migrated table.

| Status | Code | When |
| --- | --- | --- |
| 400 | `BAD_SLOT` | slot is not an integer |
| 400 | `PIT_NO_SOIL` | a tree pit |
| 404 | `PLOT_LOCKED` | plot not bought |
| 409 | `PLOT_CHANGED` | `soil` is not the current level |
| 400 | `SOIL_MAX` | already golden |
| 400 | `NEED_ALL_PLOTS` | fewer than 12 field plots; `n` is how many are missing |
| 402 | `INSUFFICIENT_COINS` | `{need,have}` |

On the page: the plot menu shows the next level and its price under the tools;
greyed with what is missing when it cannot be bought, gone at the last level. The
first tap says price and effect, the second (after 0.5 s, within 8 s) pays. The land is
one picture per level (`soil-0` to `soil-3`), each a deeper brown, by day and by
night, also on a friend's farm. Browser check: `FARM_ONLY=soil` in `farm-ui-check.mjs`.

## Harvest all, unlock guide and price history (2026-12-24, local / unreleased)

Plan and full contract: [plan](plans/2026-12-24-farm-harvest-all-prices.md).

- **Harvest all.** `POST /harvest_all` takes every plot the server calls ripe, in
  slot order, inside one `BEGIN IMMEDIATE`; `farm_db._collect` is the shared
  per-plot step, so a single harvest and a batch cannot drift. A plot either fits
  in the warehouse whole or stays on the land and is reported in `skipped`; a later,
  smaller plot may still fit. Nothing ripe is 400 `NOTHING_RIPE`; ripe but nothing
  fits is the single harvest's 409 `WAREHOUSE_FULL`. A durian gives one cycle per
  call. `farm_daily` XP is awarded once, after the commit.
- The button (`HarvestAll.jsx`) sits in `.farm-bar`, under and outside `FarmScene`. It
  never covers a plot. On a desktop the bar has a fixed minimum height, so the scene
  (which takes the rest of the screen) keeps its size when a result appears; on a
  short phone the result scrolls itself into view. A plot that does not fit is
  reported with the free space; "warehouse is full" is said only at zero. N counts `plotState === 'ripe'` only. The
  summary appears in the same place and is the only announcement: the effect layer
  plays the flight (one fruit per plot, six at most) without a banner.
- **Unlock guide.** `/shop` also returns `progress`, `levels` and `xp_sources`, read
  from `xp_db.RULES` / `LEVELS`. Every locked card names its requirement, what the
  player has and how much is missing. A blocked button is `aria-disabled` with
  `aria-describedby` on that text, so it stays focusable; it sends nothing.
  `components/XpGuide.jsx` is the shared `Modal`; My Profile opens the same one from
  `/api/auth/xp`, which carries the same `levels` and `xp_sources`. A new XP rule needs a `farm.xpGuide.kind.*`
  text in both languages (unit-tested).
- **Price history.** `GET /prices/history` reads stored rows and computes the days
  nobody opened the farm with the same pure `daily_prices(day)`, without writing.
  The series starts on the earliest stored day (any crop), so it can be shorter than
  the range and the chart then names its first day. `GET /prices` reads stored rows
  for today and yesterday too, so board, chart, shop and sale show one price.
  Computed and stored prices agree as long as base prices, crop order and jitter are unchanged; after
  such a change, computed days would use the new numbers. The chart is inline SVG in `PriceHistory.jsx` (geometry
  in `lib/farmPrices.js`); answers are kept in memory per Chicago day, crop and range.
- Browser check: `node tests/farm-gameplay-check.mjs` (port 5205). Evidence:
  `Doc/fix-shots/2026-12-24-farm-harvest-all-prices/verification.md`.

## Plot menu and growth stages (2026-12-23, local / unreleased)

Only My Farm changed. Shop, Warehouse, Prices and Log keep their function and
layout and only show the redrawn crops. No number, price or growth time moved.
Plan: [plans/2026-12-23-farm-radial-menu.md](plans/2026-12-23-farm-radial-menu.md).

### Uproot (the only backend change)

`POST /api/farm/uproot {slot, crop_seq}`, same decorators as `/plant`
(login, shared write limiter). `farm_db.uproot`
settles the plot first inside `_write_session`, then clears it with a
conditional UPDATE on `crop_seq`, crop and "still growing", and checks the
row count, so two taps clear once. It refunds nothing, grants no yield or XP,
writes no coin ledger row and no log row, and leaves `crop_seq` as it is (the
next planting increments it as before). No schema change.

| Status | Code | When |
| --- | --- | --- |
| 400 | `BAD_SLOT` | slot is not an integer |
| 404 | `PLOT_LOCKED` | plot not bought |
| 400 | `PLOT_EMPTY` | nothing planted (includes withered and cleared) |
| 409 | `PLOT_CHANGED` | `crop_seq` missing, not an integer, or not the current planting |
| 400 | `ALREADY_RIPE` | ripe crops are harvested, not dug up |
| 429 | `RATE_LIMITED` | shared farm write limiter |

A durian is one row: uprooting it removes the whole tree and does not give the
sapling back.

### Growth stages

`lib/farm.js` `GROWTH_STAGES` is configuration: each stage has a key and the
share of the growth time at which it begins (sprout 0, growing 0.3, ripe 1). A
crop with four or five stages needs one more entry there and its art.
`growthInfo(plot, now)` returns the current stage, the next one, seconds to
the next stage and seconds to ripe, from the latest server `planted_at` and
`ready_at` (so fertilizer moves the stage with it). **Ripe is only the
server's `state === 'ripe'`.** A local countdown at zero stays on the growing
art and reports `checking`. A durian uses the three stages for its first
cycle and stays a grown tree between later fruits. Ripe crops inside the last
12 hours before `wither_at` droop (`isWilting`); a durian has no wither time.

### The land

Plots are drawn as ground (`LandPlot.jsx`), three columns on a phone and six
from 1024px. No white card and no text at rest: number, crop and stage are in
the button's `aria-label`. Hover or keyboard focus on a pointer device shows a
tip with crop, stage, time to the next stage and time to ripe; a ripe plot
shows its yield and the time left before it withers. Every plot not bought yet
is drawn as a grassy patch (`WastePlot`; since 2026-12-24, before that only the next one); tapping it opens Shop on the plot
item, and nothing is drawn once all `MAX_PLOTS` are owned. `/dev/farm-preview` (development builds
only) shows every crop and stage at 96px and 40px.

### A friend's farm

Since 2026-12-25 a visit draws the same `FarmScene`, `PlotGrid` and `LandPlot` as
My Farm (`visitor` prop); the text cards (`PlotCard`) are archived.

Since 2027-01-01 there is no Friends tab. A button on the right edge of the scene opens
the shared `FriendDrawer` (`components/FriendDrawer.jsx`): one row per friend (my remark,
else the display name) with how many plots there are to take from. A tap closes the drawer
and the same scene shows that farm; the drawer, the back button and the My Farm tab all
lead home.

- Who is visited is in the address, `/farm?u=<username>` (`lib/useVisit.js`), so a refresh
  and the back button work. Home to a friend is one history step and friend to friend
  replaces it. The server still decides: a stranger's or blocked name in the address gets
  `FARM_NOT_VISIBLE`.
- `FriendDrawer` takes only the friends, a `status(friend)` text and the callbacks; opening,
  closing (outside, Escape, swipe right), focus and the scroll lock are its own, through
  `Modal`. It is portalled to `body`, because the scene isolates its layers.
- While a farm loads or fails, wild land of the same size stands in, so nothing around the
  scene moves and the last friend's plots never show under the next one's name.
- Browser check: `node tests/friend-drawer-check.mjs` (port 5206).

- Nothing on the land says what can be taken. A tap opens the bubble a pointer gets
  on hover (crop, stage, times; "you took one" or the end of protection), never the
  plot menu. It never shows a yield: the payload has none and `plotDetails(…, visitor)`
  would not read it.
- Two buttons, steal and fertilize, `VisitBar` in `HarvestAll.jsx` (it shares `BatchBar`
  with `HarvestAll`). They always stay; the second is off when no plot is `helpable`, and
  when nothing can be taken the first is disabled and the line under the farm's
  name, beside today's count, says why (nothing to take, day's limit, full warehouse).
- Below 1024px the buttons are sticky, 82px above the bottom on a phone so the glass dock
  never covers them. Only the buttons float: the answer is in the flow below it and scrolls
  itself clear of the dock, so nothing else covers the land. On a desktop the buttons keep
  the middle of the bar and the answer takes the right.
- Tree pits stand where the visitor's own do (`me.tree_pits`); a pit the friend has not
  opened, and wild ground, are pictures without a button.

### Plot menu

`PlotMenu.jsx`, built on the shared `Modal` (focus trap, Escape, scroll lock,
focus back to the plot). Geometry is pure and unit-tested in
`lib/radialMenu.js`: `radialLayout` and `placeMenu`.

- Seeds fan over the top from 9 to 3 o'clock: up to seven on one ring
  (radius 140px), more as seven outside and up to five inside (82px). Tools sit
  at fixed places on a 114px radius: shovel at 7 o'clock, close at 6, hand at 5.
  Buttons are 52px with at least 6px between them. Tools are greyed, never removed.
- The menu is centred on the tapped plot and nudged inward at the screen edges
  and below the top bar. On a screen too narrow for the rings (320px with 12
  seeds) the seeds become one sideways-scrolling row; nothing overlaps.
- What is offered comes from `menuModel` and the latest `me.plots`:
  empty (also withered and cleared) → seeds on, shovel and hand grey;
  growing → fertilizer alone at 12 o'clock, shovel on, hand grey;
  ripe → hand on and emphasised, shovel grey; checking → close only.
- Seeds are `me.unlocked`, with art and price; a free one says Free. A seed you
  cannot afford or that is at its planting limit is grey with `aria-disabled`;
  tapping it sends nothing and says why, and coins-short offers *Sell in
  Warehouse*. One tap plants and the menu closes.
- The shovel asks twice: the first tap arms it for three seconds, the second
  digs. The hand harvests through the same `act()` as before. After a harvest
  **the menu stays open** as the empty-plot seed ring, with the last crop
  planted there lightly highlighted. `WAREHOUSE_FULL` says so and offers *Go
  sell*.
- Fertilizer is unchanged in rule: one per growing plot per cycle, the button
  shows how many are left and is grey when there are none or it was used.
- While a request is out the plot shows a spinner and every control is inert;
  a failure leaves the menu open with the server's message. Nothing shows
  success before the server answers.

### Feedback

- Harvest: the fruit flies to the Warehouse tab with `+N crop`, and the
  warehouse count bumps (`HarvestFlight`; skipped under reduced motion, the
  text still appears).
- A new crop unlock or a level change shows one short banner that does not
  block input (`Celebration`).
- Visits: on entering My Farm, and on `farm_stolen` / `farm_helped`, the page reads
  `/api/farm/log?since=` and says in one notice what friends took and fertilized since the
  last look (`newsLines`). The watermark is `localStorage['farm.stolenSeen.v1:<username>']`;
  a first visit anchors it silently, also with an empty log.
- Scene (2026-12-24, local / unreleased): `FarmScene.jsx` draws three SVG
  layers. `Backdrop`: sky, sun or moon, clouds, hills, trees, barn and silo,
  windmill, arch, fence. `Lawn`: patches of light, a fixed scatter of grass and
  flowers, the track from the barn, a pond, an apple tree, hens, sheep, and
  fireflies at night. (The `Props` layer with a scarecrow and a well was
  removed on 2026-12-24, see the section above.) The light always comes from the upper left; every
  shape has a lit side, a shaded side and a shadow to the right.
  `SCENE_PALETTES` holds one palette per sky phase; the dark theme dims the
  whole scenery with one CSS filter. Backdrop and lawn share one scale (200
  units = `--farm-band`) and are drawn from -800 to 2000, so a wide, short
  window shows more landscape instead of a cropped sky.
- Field: an isometric grid. `PlotGrid` gives each tile its column and row for
  the 3-wide (phone) and 4-wide (from 1024px) layouts; CSS places it with
  `left`/`top` percentages. `--tilt` is tile height over width: .6 on a phone
  (.78 until 2026-12-24), .5 on a desktop. `Soil` is the picture of its level, diamond and
  side faces in one. A plot is its diamond: crops take no taps (until 2026-12-24 a tall
  crop answered for its own plot). Every plot not bought yet is grass with
  a padlock sign.
- Height: `useSceneRoom` in `FarmScene.jsx` measures every pixel of the page
  that is not the scene (banner, header, tabs, guide, note, a bar below it) into
  `--scene-rest`; from 1024px the scene is `100dvh - --scene-rest`, 300–640px
  (`100vh` where dvh is missing), and the field takes what the sky leaves. So a
  control added below the scene needs no number changed. A window under 800px
  high with both the guide and a banner still scrolls a little. The tighter
  desktop spacing applies to My Farm and a friend's farm (`.farm-page--field`).
- Frame edges: the same hook gives `Lawn` its `edge`; an animal, bush or tree
  the frame would cut is left out, and the apple tree moves in.
- Focus, hover and guide ring: `PlotRing` (since 2026-12-24; an SVG `Ring` before), light outside and dark
  inside, a drawing of its own so the night filter on the soil does not dim it.
- Weather is not wired in: the scene takes its look from one `phase` value.
  The page header has no tagline, the "My Farm" heading is for screen readers
  only and the fertilizer line sits under the scene. Plan:
  [plans/2026-12-24-farm-scene-art.md](plans/2026-12-24-farm-scene-art.md);
  evidence: [verification](fix-shots/20261224-farm-scene-art/verification.md).
- Sky: Chicago 06:00–16:59 day, 17:00–18:59 dusk, otherwise night
  (`skyPhase`). Presentation only.
- Sound: `lib/farmSound.js` synthesizes four cues (plant, harvest, uproot,
  sell) with Web Audio oscillators, each under 0.3s. No audio files. The audio
  context is created only inside a click. The header has a mute button, on by
  default, stored in `localStorage['farm.sound.v1']`.
- Motion: CSS only, no SMIL. Clouds, windmill, sun rays, birds; stars, a
  shooting star and fireflies at night; sprout and growing sway, ripe bob and
  glints; a pop when a crop crosses a stage while the page is open; the menu
  fans out in 150ms. Animations pause while the tab is hidden or the scene is out of view. Every animation
  sits under `prefers-reduced-motion: no-preference`, and one rule under
  `reduce` stops animations and transitions in the page, the harvest flight and
  the plot menu, also when the setting changes while the page is open.
  `FARM_ONLY=still node tests/farm-ui-check.mjs` proves it.

`PlantSheet.jsx` is deleted (copy in `_archive/frontend-components/`). The
PR5 paragraph below about tapping a plot describes the previous behaviour.

Verification and screenshots: [evidence](fix-shots/20261223-farm-radial-menu/verification.md).

## Frontend game feel (PR5)

PR5 keeps the five existing tabs and server-authoritative actions. My Farm is
now a sky/hills/grass/fence scene with larger crop art and soil-tinted plots:
two columns at 390px, six at 1440px (visitor grids remain three/six). Scene
colors come from theme tokens; Chicago 06:00–17:59 is day, otherwise night.
The existing one-second presentation clock selects the phase; no extra scene
timer or server rule was added.

Tap anywhere on a plot’s primary button: empty opens the shared PlantSheet,
ripe harvests, growing expands the countdown and existing fertilizer action.
Visitor ripe plots still require server `stealable`, daily allowance and
warehouse space. Native buttons retain keyboard focus and action/slot labels;
growth details use `aria-expanded`/`aria-controls`. Visitor quantities are
never rendered. Existing busy/ref guards, protection, durian cycles, 30-second
polls, socket reconciliation and errors remain in place.

Successful server responses alone emit sprout, harvest bounce and `+N crop`,
steal text, coin burst/wallet count-up, XP and level banners. Balances and
awards are returned by the server; a post-XP Me read detects level changes.
The accessible wallet exposes the actual balance while its visible count-up
is decorative. Effects disappear on a cleanup timer, not `animationend`, so
reduced-motion users keep success text without waiting for an animation.
Ripe glow breathes twice (four seconds), then stays static; all movement is
opt-in under `prefers-reduced-motion: no-preference`.

The first-harvest guide starts only when every server plot has `crop_seq=0`
and `localStorage['farm.tutorial.v1']` is unset. That key records `active`,
`skipped` or `done`; unavailable storage falls back to the current session.
The guide highlights the first plot/carrot option, waits for server-confirmed
ripeness, then leads to harvest and a confirmed warehouse sale. Reload derives
the step from plots and warehouse stock, not the client countdown. Skip is
permanent on that browser. The only backend exception is inside the existing
plant transaction: the owner’s first-ever planting is ready after **60 seconds
only if it is carrot**; later carrots still take one hour, other crops retain
their configured times. Withering/protection continue from the real ready time.
No schema, migrations, tables, columns or indexes changed.

Shop uses grouped large crop/supply cards. Warehouse uses large stock cards,
integer quantity steppers and a prominent Sell all button with the unchanged
shared ConfirmDialog. Log is an activity-card feed with small crop art,
display names and relative times. All new copy is available in English and
Chinese; the source CJK budget is unchanged. No daily goals, collection,
achievements or other PR6 work is included.

PR5 verification and screenshots: [evidence](fix-shots/20261219-farm-pr5/verification.md).

## Frontend (PR4)

Historical PR4 baseline; PR5 changes above supersede the corresponding UI layout.


`frontend/src/pages/Farm.jsx` now owns five segmented views: My Farm,
Warehouse, Shop, Prices and Log (Friends was the sixth until 2027-01-01). The shared grid uses three columns on mobile and
six from 1024px; six starting plots can expand to twelve. All copy, crop
names and farm API error codes have English and Chinese dictionary entries.
No i18n budget increase is needed: the budget counts CJK source lines outside
the dictionaries, not the number of dictionary keys.

- My Farm shows server coins, platform level, warehouse capacity, plot states,
  collection amounts, protection and per-cycle fertilizer inventory. Empty
  plots open the shared planting modal with seed price, grow hours and current
  crop limit. Harvesting and fertilizer calls use the returned Me snapshot.
- Shop groups server categories, daily unit prices and hot-sale badges; coin
  unlocks, level-only fruits, the next plot and fertilizer use `/buy`.
  Durian explains seven fruit cycles and the one-time free L6 sapling.
- Warehouse has integer quantity inputs and per-row selling. Sell all requires
  the shared confirmation dialog, then sends one batch `/sell` request. Each
  product opens the same `PriceHistory` chart as Prices, under its Sell button;
  the day comes from `/me`.
- The friend drawer lists farms with something to take first, displays only my remark or the
  display name (or translated Member), and a visit reuses the grid in visitor mode. Owner yields are never rendered,
  even if accidentally included in a payload. Steal eligibility also requires
  the server `stealable` flag, today's remaining allowance for that friend and warehouse space.
  A failed friend read removes cached visitor data, including revoked access.
- Log uses one line per person, day and kind, actor display names, localized crop names and relative timestamps;
  account handles are wire identifiers only. Historical `market_click` entries
  still render with the existing localized label; new Market events cannot be recorded.

The local one-second timer is cosmetic: an elapsed server-growing crop reads
“Ripe?” and remains disabled until a server read returns `ripe`. The page
reconciles crossed growth/wither/protection deadlines, refreshes on `farm_stolen` and `farm_helped`, and polls visible pages every 30 seconds as a fallback.
Synchronous ref guards prevent duplicate writes; all action buttons disable
while a write/reconciliation is in flight. Failed or ambiguous writes are
reconciled with GETs and never automatically retried. Request generations
prevent late reads from replacing newer snapshots or another friend’s farm.

Crop art is one hand-parameterized inline SVG for twelve palettes and five
stages; no raster assets, AI reference sheet or new dependencies were needed.
Durian has a unique per-instance glow filter. Outside the SVG palettes all
farm colors use theme tokens. Sway and glow animation stop for reduced motion.
The existing shared Modal and ConfirmDialog retain their focus, Escape and
scroll-lock behavior; this PR does not change shared overlay infrastructure.

### UI verification and evidence

Run the existing `npm test`, `npm run build`, and `npm run test:routes` in the
frontend directory. `farm-ui-check.mjs` uses the shared fake-socket Vite config
and full Chromium; set `CHROME_PATH` and `PLAYWRIGHT_MODULE` as described in
`frontend/tests/smoke-lib.mjs`, then run `node tests/farm-ui-check.mjs`.
Its default output is [the PR4 evidence directory](fix-shots/20261219-farm-ui/).

The eight runs cover 390/1440 × en/zh × light/dark, six/twelve-plot layouts,
non-empty roots, overflow/clipping, contrast ≥4.5:1, planting double-clicks,
cosmetic zero vs server-ripe gating, harvest XP, fertilizer, crop/plot/item
purchases, confirmed single-batch selling, modal-local planting/sale errors and explicit
retries, shared modal close icons and button contrast, unresolved-placeholder
checks, tab-notice clearing, English one/many ripe counts, friend ordering/protection/theft,
nameless identities, revoked access, socket refetch, translated warehouse-full
errors, reduced motion and Market event/navigation. Deliberately injected
HTTP error console lines are excluded only for the corresponding mocked
failure URLs; all unexpected console errors and pageerrors fail the gate.
See [verification](fix-shots/20261219-farm-ui/verification.md) and
[matrix report](fix-shots/20261219-farm-ui/report.json).

PR4 does not bump the release, push, merge or deploy. Fable 5.1 review with
390/1440 renders remains the parent’s pre-merge gate. Real iPhone PWA and
production/socket delivery were not exercised by this mocked Chromium gate.
