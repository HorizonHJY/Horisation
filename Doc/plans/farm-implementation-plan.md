# Implementation Plan: Arch Bay Farm (农场) MVP

Stage 3 plan. Author: Fable 5.1 (planner persona). Date: 2026-12-19.
Inputs: `farm-plan.md`, `farm-rules-supplement.md`, `farm-requirements-v3.md` (R01–R31), `farm-final-decisions.md` (Horizon 12:24). Repo audited read-only at `main` 5270b84 / release 1.0.65.

Where this plan and v3 disagree, this plan wins and the reason is stated inline. The final-decisions memo overrides v3 numbers (yield 10, warehouse 200, fertilizer 20 coins / −1h, plot prices 100/200/400/800/1500/3000, hot-sale +20%, fruit names, L6 free sapling once, steal cap 10 kept).

---

## Overview

A server-authoritative farm under `/api/farm/*` and a React page at `/farm`. Plot state is computed on read from stored timestamps, like `pet_db`; the only background work is the "ripe" notification worker, modeled on `meetup_worker.py`. Coins, warehouse, unlocks and ledger are new tables in the shared `_data/market.db`. No new Python or npm dependencies.

Delivery is five PRs: config + schema + economy core; grow/harvest/steal/durian; shop/sell/fertilizer + notifications; frontend page; polish/docs/release. Each PR gets its own Fable review; PR1 and PR2 also need the database-reviewer sign-off.

---

## 1. Reuse audit

| Need | Reuse | Where | Notes |
|---|---|---|---|
| Compute-on-read, additive-only tables | `pet_db.py` pattern: own `engine`/`Session`, `init_*_db()` = `create_all`, settle on read | `Backend/Controller/pet_db.py` | Copy structure. Farm also needs guarded `ALTER TABLE` (see §3.4). |
| Business day (Chicago) | `today_key()`, `BUSINESS_TZ` | `Backend/Service/ai/service.py` | Steal day cap, daily XP, daily prices all key on `today_key()`. |
| Naive-UTC now | `_utcnow()` as in `pet_db`/`xp_db` | same files | All farm timestamps naive UTC, matching every other table. |
| Daily XP, idempotent | `xp_db.award(user, kind, ref, day=)` + `RULES` | `xp_db.py:97`, `award` at `xp_db.py:239` | Add `'farm_daily': (5, 1)`. ref = `YYYY-MM-DD`. Called after commit, like `pet_controller.care`. |
| Platform level | `xp_db.level_for(xp_db.get_xp(u))['level']` | `xp_db.py:116`; used the same way in `feedback_controller.py:67` | Level-route unlocks are derived from this at read/plant time; no hook into `award`. |
| Friendship | `market_db.get_friends(u)` (usernames), `market_db.are_friends(a,b)` | `market_db.py:2924`, `:2966` | Friend list identity via `friends_controller._enrich_user` shape (username, display_name, avatar_url). |
| Blocks (both directions) | `moderation_db.blocked_pairs(u)` | `moderation_db.py:130` | Already used by `meetup_worker` and `notify_push`. |
| Display name | `market_db.db_display_name(u)` | `market_db.py:848` | For `farm_log` actor display; fall back to `common.member` on empty, as Birthdays does. |
| Auth | `@login_required`, `request.current_user` | `auth_controller.py:32` | Same as pet. No role gate. |
| Error shape | `_err(code, message, status, **params)` | `market_controller.py:33` | Copy the 8-line helper into `farm_controller.py` (it is not exported). Frontend `errText()` in `i18n/dict.js:105` translates `errors.<CODE>`. |
| Socket emit to a person | `socketio.emit(evt, payload, room=f'user_{u}')` | `meetup_worker.py:62` | Room already joined by the single connect handler in `friends_socket.py`. |
| Web Push, offline only | `friends_socket._schedule_push`, `online_registry.is_online` | `friends_socket.py:113`, `meetup_worker.py:76` | `notify_push` already drops blocked senders. |
| Background worker | `meetup_worker.start_meetup_worker()` | `meetup_worker.py:91`, started in `app.py:185` | Same shape: `_run_once()` + 60 s loop via `socketio.start_background_task`. |
| Startup wiring | `init_*_db()` then blueprint import/register | `app.py:76–80`, `:212` | Insert after pet. |
| Frontend API | `api.get/post` (never throws, `ok` contract) | `frontend/src/api.js` | |
| Socket events in page | `useSocketEvent(evt, fn)` | `components/SocketProvider.jsx:69` | For `farm_ripe` / `farm_stolen` toasts. |
| Modal / confirm | `components/Modal.jsx` (`Modal`, `ConfirmDialog`) | | Shop, warehouse/sell sheet, plant picker. |
| Nav + route | `nav.js` `fun` section; `App.jsx` `PrivateRoute` | `nav.js:60`, `App.jsx:572` | Lucide icon: `Sprout` (exists in lucide-react 1.x). |
| Page CSS | Own file like `pages/Places.css` | | `pages/Farm.css`; `index.css` is 6k+ lines and should not grow by another section. |
| Inline SVG art | `components/CatArt.jsx` approach: one component, palette per slug | | `components/CropArt.jsx` keyed on crop slug + stage. |
| i18n parity tests | `i18n/__tests__/dict.test.js` (en/zh parity, placeholder parity, every `t('…')` literal resolves) | | New keys under `nav.farm`, `farm.*`, `errors.FARM_*`. |
| Backend tests | `tests/test_pet.py` fixture style: temp engine monkeypatched onto `pet_db`/`xp_db`, Flask app with blueprint only, fake `validate_session` | `tests/test_pet.py:22–50` | Farm needs the same plus `market_db`/`moderation_db` engines for friends/blocks. |
| UI check | `frontend/tests/birthday-ui-check.mjs` (mocked `/api/**`, 390/1440 × en/zh × light/dark, contrast, overflow) + `route-smoke.mjs` auto-discovers routes from `App.jsx` | | New `farm-ui-check.mjs`. |
| Release | `node scripts/release.mjs --zh --en`; commit needs `Reviewed-by:` line; `check-deploy.mjs` against `/api/version` | `Doc/dev_workflow.md §6` | |

Not available, so planned minimal: there is **no analytics layer** in the frontend (grep for analytics/track/gtag: none). R31 is met with one `farm_log` row of `kind='market_click'` via `POST /api/farm/event`, countable through the existing Horizon read-only DB tools. No new subsystem.

---

## 2. Config: crops, prices, rounding

File: `Backend/Controller/farm_config.py`. Pure constants, no DB, no Flask. Imported by `farm_db` and tests.

### 2.1 Rounding rule (decided here)

Horizon: yield 10 per cycle, unit price = old total ÷ 10. Old totals were 2 × price, so unit = price ÷ 5. Three are fractional (2.4, 5.6, 19). Rule: **store `base_price` as an integer, round half up to nearest**, because every ledger entry, daily price and sale must be an integer and the user never sees a fraction. Hourly income shifts by at most ±7% on wheat/soybean, within the "tune after launch" allowance.

Daily price: `price = max(1, round_half_up(base_price × f))`, `f` uniform in [0.90, 1.10]; hot sale: `price = round_half_up(base_price × 1.20)`. Python `round()` is banker's rounding; use `int(x + 0.5)` (helper `_rhu`). Floor at 1 so no crop is ever worth 0.

### 2.2 Coin-route crops (category in parentheses)

| slug | zh / en | hours | yield | base_price | seed | unlock | hourly ≈ |
|---|---|---|---|---|---|---|---|
| carrot | 胡萝卜 / Carrot (蔬菜 veg) | 1 | 10 | 1 | 0 | 0 (default) | 10 |
| wheat | 小麦 / Wheat (粮食 grain) | 2 | 10 | 2 | 2 | 50 | 9 |
| soybean | 大豆 / Soybean (油料 oil) | 4 | 10 | 6 | 10 | 150 | 12.5 |
| corn | 玉米 / Corn (粮食 grain) | 8 | 10 | 12 | 20 | 400 | 12.5 |
| rapeseed | 油菜 / Rapeseed (油料 oil) | 12 | 10 | 19 | 30 | 800 | 13.3 |
| sunflower | 向日葵 / Sunflower (经济 cash) | 16 | 10 | 26 | 40 | 1500 | 14.6 |
| cotton | 棉花 / Cotton (经济 cash) | 24 | 10 | 40 | 60 | 3000 | 14.2 |

hourly = (yield × base − seed) / hours, gross of the one-time unlock.

### 2.3 Level-route fruits (水果 fruit; unlock by platform level, never by coins)

Initial values target hourly income equal to the closest coin crop of similar duration, with distinct durations so they feel different:

| slug | zh / en | level | hours | yield | base_price | seed | hourly ≈ | matched to |
|---|---|---|---|---|---|---|---|---|
| strawberry | 草莓 / Strawberry | L2 | 3 | 10 | 4 | 4 | 12 | wheat/soybean band |
| watermelon | 西瓜 / Watermelon | L3 | 6 | 10 | 9 | 15 | 12.5 | soybean/corn |
| grape | 葡萄 / Grape | L4 | 10 | 10 | 16 | 25 | 13.5 | corn/rapeseed |
| mango | 芒果 / Mango | L5 | 20 | 10 | 33 | 50 | 14 | sunflower/cotton |

`unlock` is `None` for fruit; `unlock_level` is set. Both are returned by `/shop` so the client can show "L3 unlocks" instead of a price.

### 2.4 Durian tree (L6)

| field | value |
|---|---|
| slug | durian 榴莲树 / Durian Tree (水果) |
| unlock_level | 6 |
| seed (sapling) | 500; first sapling free once (see §4 `farm_crop_unlocks.free_seeds`) |
| grow_hours | 48 |
| fruit_every_hours | 24 |
| fruit_cycles | 7 |
| yield per cycle | 10 |
| base_price | 60 (old 300 × 2 ÷ 10) |
| max concurrent | 1 |
| wither | per cycle: if a cycle's fruit is not collected within 48 h of `next_fruit_at`, the cycle's uncollected fruit is lost and the tree advances (does not die). After the 7th harvest the row clears. |

Hourly ≈ (7 × 600 − 500) / (48 + 7 × 24) = 3700 / 216 ≈ 17/h, above cotton (14), as intended.

### 2.5 Other constants

```
MAX_PLOTS = 12 ; START_PLOTS = 6
PLOT_PRICES = {6:100, 7:200, 8:400, 9:800, 10:1500, 11:3000}   # slot -> coins
SAME_CROP_LIMIT = 3 ; DURIAN_LIMIT = 1
WITHER_HOURS = 48 ; PROTECT_MINUTES = 30
WAREHOUSE_CAP = 200
STEAL_AMOUNT = 1 ; STEAL_DAILY_CAP = 10 ; OWNER_KEEP_RATIO = 0.5  (keep >= ceil(yield_total/2))
FERTILIZER = {'price': 20, 'minutes': 60}
PRICE_JITTER = (0.90, 1.10) ; HOT_SALE_MULT = 1.20
LOG_RETENTION_DAYS = 30
STOLEN_NOTIFY_WINDOW_MIN = 60
SHOP_CATEGORIES = ['veg', 'grain', 'oil', 'cash', 'fruit', 'items']   # labels via i18n farm.cat.<key>
WRITE_RATE = (20, 60)   # per user: 20 write calls per 60 s across plant/harvest/steal/sell/buy/use_item
```

Rate limiting: there is no limiter in the codebase. Implement an in-process sliding window dict `{username: deque[timestamps]}` in `farm_controller.py` (same shape as `activity.touch_last_seen`'s in-process gate). With 4 gunicorn workers the effective cap is up to 4×; acceptable for an anti-spam guard, and documented. Returns `429 RATE_LIMITED`.

---

## 3. Database

File: `Backend/Controller/farm_db.py`. Own `engine` on `_data/market.db` with the WAL pragma, like `pet_db`. All tables additive.

### 3.1 Tables

```sql
CREATE TABLE farm_plots (
  owner            VARCHAR(100) NOT NULL,
  slot             INTEGER      NOT NULL,            -- 0..11
  crop             VARCHAR(16),                       -- NULL = empty
  planted_at       DATETIME,
  ready_at         DATETIME,                          -- durian: tree grown
  wither_at        DATETIME,                          -- normal crops; durian: NULL (per-cycle rule)
  yield_total      INTEGER NOT NULL DEFAULT 0,
  yield_left       INTEGER NOT NULL DEFAULT 0,
  crop_seq         INTEGER NOT NULL DEFAULT 0,        -- +1 per planting; durian: +1 per fruit cycle
  fertilizer_used  INTEGER NOT NULL DEFAULT 0,        -- 0/1, reset on plant and on each durian cycle
  fruits_taken     INTEGER NOT NULL DEFAULT 0,        -- durian: harvested cycles 0..7
  next_fruit_at    DATETIME,                          -- durian: current cycle ripe time
  notified_ready_seq INTEGER NOT NULL DEFAULT 0,      -- crop_seq already announced by the ripe worker
  updated_at       DATETIME NOT NULL,
  PRIMARY KEY (owner, slot)
);
CREATE INDEX ix_farm_plots_ready ON farm_plots(ready_at);   -- ripe worker scan

CREATE TABLE farm_coins (
  owner      VARCHAR(100) PRIMARY KEY,
  balance    INTEGER NOT NULL DEFAULT 0,
  updated_at DATETIME NOT NULL
);

CREATE TABLE farm_coin_ledger (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  owner         VARCHAR(100) NOT NULL,
  delta         INTEGER NOT NULL,
  kind          VARCHAR(16) NOT NULL,   -- buy_seed | buy_plot | buy_fertilizer | unlock_crop | sell
  ref           VARCHAR(64),            -- crop slug / slot / sale id
  balance_after INTEGER NOT NULL,
  created_at    DATETIME NOT NULL
);
CREATE INDEX ix_farm_ledger_owner ON farm_coin_ledger(owner, created_at);

CREATE TABLE farm_warehouse (
  owner    VARCHAR(100) NOT NULL,
  crop     VARCHAR(16)  NOT NULL,
  quantity INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (owner, crop)
);

CREATE TABLE farm_items (
  owner     VARCHAR(100) NOT NULL,
  item_type VARCHAR(16)  NOT NULL,     -- 'fertilizer' only in MVP
  quantity  INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (owner, item_type)
);

CREATE TABLE farm_crop_unlocks (
  owner       VARCHAR(100) NOT NULL,
  crop        VARCHAR(16)  NOT NULL,
  source      VARCHAR(8)   NOT NULL,   -- 'coins' | 'level'
  free_seeds  INTEGER NOT NULL DEFAULT 0,   -- durian: 1 when granted, 0 after the free sapling is used
  unlocked_at DATETIME NOT NULL,
  PRIMARY KEY (owner, crop)
);

CREATE TABLE farm_steals (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  thief      VARCHAR(100) NOT NULL,
  owner      VARCHAR(100) NOT NULL,
  slot       INTEGER NOT NULL,
  crop_seq   INTEGER NOT NULL,
  crop       VARCHAR(16) NOT NULL,
  amount     INTEGER NOT NULL DEFAULT 1,
  day        VARCHAR(10) NOT NULL,     -- Chicago YYYY-MM-DD
  created_at DATETIME NOT NULL
);
CREATE UNIQUE INDEX uq_farm_steal ON farm_steals(thief, owner, slot, crop_seq);
CREATE INDEX ix_farm_steals_thief_day ON farm_steals(thief, day);

CREATE TABLE farm_log (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  owner      VARCHAR(100) NOT NULL,
  actor      VARCHAR(100) NOT NULL,
  kind       VARCHAR(16)  NOT NULL,    -- steal | market_click
  slot       INTEGER,
  crop       VARCHAR(16),
  amount     INTEGER NOT NULL DEFAULT 0,
  created_at DATETIME NOT NULL
);
CREATE INDEX ix_farm_log_owner ON farm_log(owner, created_at);

CREATE TABLE farm_daily_prices (
  day    VARCHAR(10) NOT NULL,        -- Chicago YYYY-MM-DD (see 3.2)
  crop   VARCHAR(16) NOT NULL,
  price  INTEGER NOT NULL,
  is_hot INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, crop)
);
```

Eight tables total. No `farm_daily_xp` table: `xp_db.award('farm_daily', day)` returning False already means "paid today", so a second guard would be a second source of truth.

Deviations from v3 and why:
- `notified_harvest DATETIME` → `notified_ready_seq INTEGER`. A timestamp cannot tell a new planting from the old one; comparing against `crop_seq` makes the worker idempotent per planting and needs no reset on plant.
- `farm_steals.crop` and `farm_log.crop` added so the log and the thief's warehouse credit do not depend on the plot row, which is cleared after harvest.
- `farm_crop_unlocks.source` + `free_seeds` added for the L6 free sapling (final decision #7) and to keep coin/level unlocks auditable.
- `farm_daily_prices.date` renamed `day` (`date` is a SQL keyword).

### 3.2 Day boundary for prices

v3 said UTC midnight. Everything else daily on the site (XP caps, steal cap) uses Chicago `today_key()`. Use **Chicago** for prices too, so "today's hot sale" flips at the same moment as the steal counter and the XP day. One clock, one explanation.

### 3.3 Price generation without a scheduler

`ensure_prices(day)` is called from `/me`, `/shop`, `/sell`, `/warehouse`: if no rows for `day`, generate all crops in one transaction and `INSERT OR IGNORE` (SQLite `ON CONFLICT DO NOTHING`), then re-read. Two workers racing both insert; the unique PK keeps one row per crop, and because the hot crop is chosen as `hash(day) % len(crops)` (deterministic, not `random`), both workers agree on which crop is hot even if their jitter differs. The read after insert returns whatever won, so the whole day is consistent after the first second.

### 3.4 Migrations

- `init_farm_db()`: `Base.metadata.create_all(engine)` then `_migrate_columns()` with guarded `ALTER TABLE` statements, same approach as `market_db._migrate_columns` (`market_db.py:457`), wrapped so "duplicate column" is ignored. Empty list at MVP; the function exists so PR2/PR3 can add columns without a second pattern.
- Order in `app.py`: after `init_pet_db()` (line 80). Blueprint registration after `pet_bp` (line 212). Worker start next to `start_meetup_worker()` (line 185).
- Rollback: tables are additive and unused by any other module; rollback = deploy the previous sha. No data rewrite. Backup: deploy.sh already restarts the service; database-reviewer confirms a `.backup` is taken before the PR1 deploy.

### 3.5 Growth and retention

| table | growth | rule |
|---|---|---|
| farm_plots | ≤ users × 12 (30 users today → ≤ 360) | none |
| farm_steals | ≤ 10/user/day | delete rows older than 30 days in the same request that writes (as `farm_log`); unique key is per crop_seq so old rows are never needed |
| farm_log | tens/day | 30-day delete on write (R22) |
| farm_coin_ledger | a few/user/day; ~10k/year at current size | no deletion in MVP; database-reviewer to note the 100k trigger |
| farm_daily_prices | 12 rows/day, ~4.4k/year | none |

---

## 4. API contract

Blueprint `farm_bp`, prefix `/api/farm`, all `@login_required`. Success bodies always `{'ok': True, ...}`; failures use `_err` → `{'ok': False, 'code', 'error', 'params'?}`. Every write endpoint returns the updated `me` snapshot (`plots`, `coins`, `warehouse_count`) so the client never has to refetch.

### 4.1 Shapes

**Plot** (owner view):
```
{slot, crop, state: 'empty'|'growing'|'ripe'|'withered_cleared', planted_at, ready_at, wither_at,
 yield_total, yield_left, crop_seq, fertilizer_used, protected_until,
 durian?: {fruits_taken, next_fruit_at, cycle_ready: bool},
 seconds_to_ready, seconds_to_wither}
```
Friend view omits `yield_left`, `yield_total`, `fertilizer_used` and adds `stealable: bool`, `stolen_by_me: bool`.

**Me**: `{plots: [Plot], coins, level, warehouse_count, warehouse_cap, unlocked: [slug], free_seeds: {durian: 0|1}, items: {fertilizer: n}, steals_today, steal_cap, today}`.

**ShopItem**: `{slug, category, zh, en, hours, yield, base_price, today_price, is_hot, seed, unlock_price|null, unlock_level|null, unlocked: bool, planted_now: n, limit: n}` plus items `{slug:'fertilizer', category:'items', price, minutes}` and `{slug:'plot', next_slot, price|null}`.

### 4.2 Endpoints

| Method | Path | Body | 2xx | Errors |
|---|---|---|---|---|
| GET | `/me` | — | Me | — |
| GET | `/shop` | — | `{categories:[{key, items:[ShopItem]}], prices_day}` | — |
| GET | `/warehouse` | — | `{items:[{crop, quantity, today_price, is_hot}], total, cap}` | — |
| GET | `/friends` | — | `{friends:[{username, display_name, avatar_url, has_ripe, ripe_count}]}` | — |
| GET | `/u/<username>` | — | `{owner:{username, display_name}, plots:[FriendPlot], steals_today, steal_cap}` | 404 `FARM_NOT_VISIBLE` (not friend, blocked either way, self → use /me) |
| GET | `/log` | `?limit=50` | `{events:[{id, actor, actor_display, kind, slot, crop, amount, created_at}]}` | — |
| POST | `/plant` | `{slot, crop}` | 200 Me + `{planted: Plot}` | 400 `BAD_SLOT`, 404 `PLOT_LOCKED` (slot not bought), 400 `PLOT_NOT_EMPTY`, 400 `UNKNOWN_CROP`, 403 `CROP_LOCKED`, 400 `CROP_LIMIT_EXCEEDED` {limit}, 402 `INSUFFICIENT_COINS` {need, have}, 429 `RATE_LIMITED` |
| POST | `/harvest` | `{slot}` | 200 Me + `{gained: n, crop, farm_xp_awarded, xp_delta}` | 400 `BAD_SLOT`, 404 `PLOT_LOCKED`, 400 `NOT_RIPE`, 400 `PLOT_EMPTY`, 409 `WAREHOUSE_FULL` {space}, 409 `ALREADY_HARVESTED` (lost race), 429 |
| POST | `/steal` | `{owner, slot}` | 200 `{gained:1, crop, yield_left_hidden:true, steals_today, farm_xp_awarded, xp_delta, warehouse_count}` | 400 `BAD_SLOT`, 403 `SELF_STEAL`, 404 `FARM_NOT_VISIBLE`, 400 `NOT_RIPE`, 403 `PROTECTED` {until}, 409 `ALREADY_STOLEN` (same thief, same crop_seq), 409 `OWNER_PROTECTED`, 429 `DAILY_LIMIT` {cap}, 409 `WAREHOUSE_FULL`, 429 `RATE_LIMITED` |
| POST | `/sell` | `{items:[{crop, quantity}]}` | 200 Me + `{sold:[{crop, quantity, unit_price, coins}], coins_gained}` | 400 `BAD_ITEMS` (empty, dup crop, qty<1, unknown crop), 400 `NOT_ENOUGH_STOCK` {crop, have}, 429 |
| POST | `/buy` | `{item_type:'plot'}` / `{item_type:'unlock', crop}` / `{item_type:'fertilizer', quantity?}` | 200 Me + `{bought, cost}` | 400 `BAD_ITEM`, 400 `ALREADY_UNLOCKED`, 400 `MAX_PLOTS`, 403 `LEVEL_ONLY_CROP` (tried to buy a fruit), 402 `INSUFFICIENT_COINS`, 429 |
| POST | `/use_item` | `{item_type:'fertilizer', slot}` | 200 Me + `{new_ready_at}` | 400 `BAD_ITEM`, 400 `BAD_SLOT`, 400 `PLOT_EMPTY`, 400 `ALREADY_RIPE`, 400 `ITEM_ALREADY_USED`, 400 `NO_ITEM`, 429 |
| POST | `/event` | `{kind:'market_click'}` | 204 | 400 `BAD_EVENT` |

Harvest is owner-only by construction (the slot is looked up under `request.current_user`), so v3's `403 FORBIDDEN` / `403 PROTECTED` on harvest cannot occur; stealing is the only cross-user write and carries those codes.

All codes get `errors.<CODE>` keys in en/zh. Prefix-free names are kept for the ones already generic (`INSUFFICIENT_COINS` is farm-only today; if a later feature needs coins it reuses it).

### 4.3 Socket events (to `user_<username>` room)

- `farm_ripe` `{count, slots:[n], day}` — from worker, at most one per owner per Chicago day (worker tracks `notified_ready_seq`; the per-day collapse is a per-process `{owner: day}` dict plus the seq rule, so a restart cannot repeat a planting and at worst sends a second message on the same day after a restart).
- `farm_stolen` `{thief, thief_display, count, slot, crop}` — from `/steal`, at most one per (thief, owner) per 60 min, decided by `SELECT 1 FROM farm_log WHERE owner=? AND actor=? AND kind='steal' AND created_at > now-60min AND id < this_id` before emit.

Web Push (offline only) for both, payload `{title, body, url:'/farm', tag:'farm-ripe-<day>' | 'farm-stolen-<thief>'}`, sender = thief for stolen (so `notify_push` applies the block check), sender None for ripe.

---

## 5. State machines and concurrency

Production: 4 gunicorn workers, eventlet, one SQLite file. Any two requests can interleave across processes; SQLAlchemy sessions on SQLite serialize writes at the file level, but a read-then-write in Python is not atomic. Every state transition below is therefore a **single conditional `UPDATE … WHERE <precondition>`** checked by `rowcount`, inside one transaction with its ledger/warehouse side effects. `rowcount == 0` → the caller returns the 409 named in §4.

### 5.1 Plot (normal crop)

```
empty ──plant──▶ growing ──(now ≥ ready_at)──▶ ripe ──harvest──▶ empty
                                                 │  └──steal (yield_left−1)──▶ ripe
                                                 └──(now ≥ wither_at)──▶ empty  (settled on read)
```

- Derived state (pure function `plot_state(row, now)`), never stored.
- **Settle on read** (`_settle(s, row, now)`): if `crop IS NOT NULL AND wither_at <= now` → clear via `UPDATE farm_plots SET crop=NULL, yield_left=0, planted_at=NULL, ready_at=NULL, wither_at=NULL, fertilizer_used=0, updated_at=? WHERE owner=? AND slot=? AND crop_seq=?`. Idempotent; two workers both clearing is harmless.
- **plant**: guard `UPDATE farm_plots SET crop=?, planted_at=?, ready_at=?, wither_at=?, yield_total=10, yield_left=10, crop_seq=crop_seq+1, fertilizer_used=0, fruits_taken=0, next_fruit_at=?, updated_at=? WHERE owner=? AND slot=? AND crop IS NULL`. Before it, in the same transaction: coin debit `UPDATE farm_coins SET balance=balance-? WHERE owner=? AND balance>=?` (rowcount 0 → 402), ledger insert. Same-crop limit is a `COUNT(*) WHERE owner=? AND crop=?` read in the same transaction; the residual race (two plants of the 3rd/4th same crop in the same instant) is accepted and documented, as `xp_db.award` documents its cap race.
- **harvest**: `UPDATE farm_plots SET crop=NULL, … WHERE owner=? AND slot=? AND crop_seq=? AND crop IS NOT NULL AND ready_at <= ?` then warehouse upsert `INSERT … ON CONFLICT(owner,crop) DO UPDATE SET quantity=quantity+?`. Capacity: `SELECT COALESCE(SUM(quantity),0)` in the same transaction before the update; over cap → rollback, 409. The gained amount is the `yield_left` read in the same transaction, re-verified by including `AND yield_left=?` in the WHERE (rowcount 0 → a steal landed in between → retry once inside the handler, then 409 `ALREADY_HARVESTED`).
- **steal**: order inside one transaction:
  1. `INSERT INTO farm_steals(thief, owner, slot, crop_seq, crop, amount, day, created_at)` → IntegrityError → 409 `ALREADY_STOLEN`.
  2. Daily cap: `SELECT COUNT(*) FROM farm_steals WHERE thief=? AND day=?` (includes the row just inserted) → `> 10` → rollback, 429.
  3. `UPDATE farm_plots SET yield_left = yield_left - 1 WHERE owner=? AND slot=? AND crop_seq=? AND crop IS NOT NULL AND ready_at <= ? AND ready_at + 30min <= ? AND yield_left - 1 >= CEIL(yield_total/2.0)`. SQLite has no CEIL: use `yield_left - 1 >= (yield_total + 1) / 2` with integer division. rowcount 0 → rollback → distinguish 400/403/409 by re-reading the row for the error code only.
  4. Thief warehouse upsert with cap check (as harvest); over cap → rollback 409 `WAREHOUSE_FULL` (the steal row is rolled back too, so it does not count against the day).
  5. `INSERT farm_log(kind='steal')`, 30-day purge for that owner.
  Commit, then XP award and notification outside the transaction.
- **fertilizer**: `UPDATE farm_plots SET ready_at = ready_at - 60min, wither_at = wither_at - 60min, fertilizer_used=1 WHERE owner=? AND slot=? AND crop IS NOT NULL AND ready_at > ? AND fertilizer_used=0` + `UPDATE farm_items SET quantity=quantity-1 WHERE owner=? AND item_type='fertilizer' AND quantity>=1`. Either rowcount 0 → rollback, map to `ALREADY_RIPE` / `ITEM_ALREADY_USED` / `NO_ITEM` by re-read. Note `ready_at` may land in the past; that is "ripe now", and `protected_until` follows the new `ready_at`.

### 5.2 Durian tree

```
empty ──plant(sapling)──▶ sapling(now<ready_at) ──▶ cycle k (k=fruits_taken, 0..6):
   next_fruit_at = ready_at + k×24h ; yield_left re-armed to 10 when a cycle opens
   cycle ripe: now ≥ next_fruit_at ──harvest──▶ fruits_taken+1, crop_seq+1, next_fruit_at+24h, yield_left=10, fertilizer_used=0
   cycle missed: now ≥ next_fruit_at + 48h ──settle──▶ same as harvest but nothing to warehouse (fruit lost)
   fruits_taken == 7 ──settle──▶ empty
```

- On plant: `ready_at = now+48h`, `next_fruit_at = ready_at`, `wither_at = NULL`, `yield_total = yield_left = 10`, `fruits_taken = 0`.
- Settle on read advances missed cycles in a loop (bounded by 7) with the same conditional UPDATE pattern keyed on `crop_seq`; the loop is pure arithmetic on timestamps so a tree abandoned for a month costs one request.
- Steal uses the same statement as normal crops; `crop_seq` increments per cycle so a friend can steal once per cycle (R21).
- Fertilizer on durian: allowed during the sapling phase (shortens `ready_at` and `next_fruit_at` together) and during a cycle wait (shortens `next_fruit_at`); guard `fertilizer_used=0`, reset per cycle. The `ready_at > now` guard is replaced by `next_fruit_at > now` for durian.
- Free sapling: on `/plant durian`, if `farm_crop_unlocks.free_seeds > 0` → `UPDATE farm_crop_unlocks SET free_seeds=free_seeds-1 WHERE owner=? AND crop='durian' AND free_seeds>0` instead of the coin debit; ledger row `kind='buy_seed', delta=0, ref='durian:free'` so the history shows it.
- Level grant: `ensure_level_unlocks(owner, level)` runs inside `/me` and `/plant`: for each fruit with `unlock_level <= level` missing from `farm_crop_unlocks`, `INSERT OR IGNORE (source='level', free_seeds = 1 if durian else 0)`. INSERT OR IGNORE makes the one-time free sapling safe across workers. No hook into `xp_db.award` is needed and the level table stays the single source of truth.

### 5.3 Coins

Single write path `_debit(s, owner, amount, kind, ref)` / `_credit(…)`:
- debit: `UPDATE farm_coins SET balance=balance-?, updated_at=? WHERE owner=? AND balance>=?`; rowcount 0 → `InsufficientCoins` (402). Row for a new user is created lazily with `INSERT OR IGNORE (owner, 0)` at `/me`.
- credit (sell): plain `UPDATE … SET balance=balance+?`.
- Ledger: `balance_after` is read back in the same transaction after the UPDATE (`SELECT balance`), so the ledger always agrees with the balance at commit time.
- Test invariant: `SUM(delta) == balance` for every owner after any test sequence, mirroring `xp_db.recompute`.

### 5.4 Sell

One transaction: validate items (unique crops, qty ≥ 1), `ensure_prices(day)`, for each item `UPDATE farm_warehouse SET quantity=quantity-? WHERE owner=? AND crop=? AND quantity>=?` (rowcount 0 → rollback 400 `NOT_ENOUGH_STOCK`), sum coins at today's price, credit, one ledger row per crop (`ref=crop`, so the history shows what was sold). Zero-quantity warehouse rows are deleted to keep `/warehouse` clean.

### 5.5 Daily XP

After a successful harvest or steal commit: `xp_db.award(user, 'farm_daily', day, day=day)`. Returned bool is `farm_xp_awarded`. `xp_db.RULES['farm_daily'] = (5, 1)`; docstring table in `xp_db.py` gets a `farm_daily` line.

---

## 6. Notifications

File: `Backend/Controller/farm_worker.py`, copied from `meetup_worker.py`:
- `_run_once()`: `SELECT owner, slot, crop_seq FROM farm_plots WHERE crop IS NOT NULL AND ready_at <= now AND notified_ready_seq < crop_seq` (for durian: `next_fruit_at <= now` and the same seq rule). Group by owner. For each owner: `UPDATE … SET notified_ready_seq = crop_seq WHERE owner=? AND slot=? AND crop_seq=?` first (mark before send, like meetup), then one `farm_ripe` emit and one push if offline, unless this process already sent a ripe message to that owner today (`_sent_today: dict[owner, day]`).
- Multiple workers: each gunicorn process runs its own loop; the seq-mark UPDATE is what prevents duplicates (rowcount 0 → skip). The per-day collapse dict is per process, so after a restart or across workers an owner may receive up to one message per process per day in the worst case. Accepted for MVP and written in the module docstring; a `farm_notify_day` column can tighten it later without a migration risk.
- Started from `app.py` right after `start_meetup_worker()`.

Stolen notification: in `farm_controller.steal` after commit, `farm_db.should_notify_stolen(owner, thief, now)` (the 60-min query in §4.3) → emit `farm_stolen` + `_push_if_offline(owner, payload, sender=thief)`.

Neither event touches `/api/friends/notifications` (R27/R28).

---

## 7. Frontend

### 7.1 Files

| File | Purpose |
|---|---|
| `frontend/src/pages/Farm.jsx` | Route page. Loads `/me`, `/shop`, `/friends` (friends lazily on tab). Tabs: 我的农场 My Farm / 好友 Friends / 仓库 Warehouse / 商店 Shop / 动态 Log. Owns polling: re-derive countdowns every second from server timestamps; refetch `/me` when the earliest `ready_at` passes and on `farm_ripe`/`farm_stolen`. |
| `frontend/src/pages/Farm.css` | All farm styles, theme tokens only (`--bg-surface`, `--text-*`, `--accent-*`, `--border-medium`). |
| `frontend/src/components/farm/PlotGrid.jsx` | CSS Grid of 6–12 `PlotCard`s: `repeat(3, 1fr)` at 390 (two rows of 3 for 6 plots, four rows for 12), `repeat(6, 1fr)` at ≥1024. |
| `frontend/src/components/farm/PlotCard.jsx` | One plot: `CropArt`, state badge, countdown, action button (Plant / Harvest / Steal / Fertilize), protection pill, "stolen by you" tick. Durian: glow class when ripe/fruiting (`.farm-plot--glow`, stronger in `[data-theme="dark"]`). |
| `frontend/src/components/farm/CropArt.jsx` | One inline SVG component `<CropArt crop stage size />`, stage ∈ `seed | sprout | growing | ripe | withered`; palette table per slug, shared base shapes (pot of soil, stem, leaves); durian is a small tree with fruit dots and a glow filter. Follows `CatArt.jsx`: one drawing, parameters, no per-crop files. Art direction in §7.4. |
| `frontend/src/components/farm/PlantSheet.jsx` | Modal listing unlocked crops (with seed price, hours, planted n/3) for an empty slot. |
| `frontend/src/components/farm/ShopPanel.jsx` | Categories → items; Unlock / Buy buttons; plot purchase row; fertilizer row; hot-sale ribbon. |
| `frontend/src/components/farm/WarehousePanel.jsx` | Rows with quantity, today price, hot badge; per-row qty stepper + Sell; "Sell all" → one `/sell` call; `ConfirmDialog` for sell-all. |
| `frontend/src/components/farm/FriendFarmList.jsx` + `FriendFarm.jsx` | Friends with `has_ripe` first; opens the friend's grid (same `PlotGrid` in `visitor` mode, Steal button). |
| `frontend/src/components/farm/FarmLog.jsx` | Log rows: display name, relative time (reuse `lib/countdown.js` helpers where they fit), slot, crop, amount. |
| `frontend/src/lib/farm.js` | Pure helpers for unit tests: `plotState(plot, now)`, `secondsLeft`, `fmtDuration`, `groupShop`, `sellTotal(items, prices)`, `canSteal(plot, me)`. |
| `frontend/src/nav.js` | `fun` section: `{ to: '/farm', icon: Sprout, label: 'nav.farm' }` after pet. |
| `frontend/src/App.jsx` | `import Farm from './pages/Farm'`; `<Route path="/farm" element={<PrivateRoute><Farm /></PrivateRoute>} />` after `/pet`. |
| `frontend/src/i18n/en.js`, `zh.js` | `nav.farm`, `farm.*` (tabs, states, actions, crop names `farm.crop.<slug>`, categories `farm.cat.<key>`, toasts, empty states, durian copy), `errors.<CODE>` for every code in §4.2. Crop names come from the dictionary, not the API, consistent with pet breeds. |

Market entry (R31): a button on My Farm "去集市看看 Visit the Market" → `api.post('/api/farm/event', {kind:'market_click'})` fire-and-forget, then `navigate('/market')`.

### 7.2 Behaviour rules

- All numbers from the server; countdown is cosmetic. When a countdown hits zero the card shows "Ripe?" and the page refetches; the button only enables after the refetch says `state==='ripe'`.
- Buttons disable while a request is in flight (ref guard, as `ReadingChat`). Error toast via `errText(d, t)`.
- Visitor mode never shows `yield_left`; shows "可以偷 Stealable" / "受保护 Protected until hh:mm" / "已偷过 You took one".
- Dark theme: glow uses `box-shadow` with `--accent-soft` tones; text stays on `--text-primary`. No hard-coded colours except inside the SVG palette.
- `prefers-reduced-motion`: disable sway/glow animations.
- Mobile: tabs as a horizontal segmented control under the title; plot grid 3 columns; sheets full-height (Modal already does this).

### 7.3 i18n budget

`scripts/i18n-budget.json` exists and `dict.test.js` reads it; check whether the new key count needs a budget bump (read the file before adding; adjust in the same PR with a one-line reason).

### 7.4 SVG icon plan

12 crops × 5 stages = 60 states, delivered as **one component with parametric drawing**, not 60 files:
- Shared: soil mound, 1–3 leaves, stem height by stage, a "fruit" primitive (circle/ellipse/polygon) whose shape and colour come from a per-crop palette `{leaf, fruit, fruitShape, accent}`.
- Withered: desaturated palette + drooping stem path, shared by all.
- Durian: trunk + canopy + 0–3 fruit dots; `ripe` adds an SVG `<filter>` glow.
- AI-generated reference sheets (Horizon decided AI art) may be used as *reference* for palettes and silhouettes; the shipped asset is the hand-parameterised SVG, which keeps bundle size near zero and avoids licence questions. If Horizon wants raster art later, it drops into `frontend/public/farm/<slug>-<stage>.png` and `CropArt` gains an `<img>` branch; no other code changes.

---

## 8. File-level plan and PR sequencing

### PR1 — `feat/farm-core`: config, schema, coins, shop reads (backend only)
1. `Backend/Controller/farm_config.py` — tables in §2, `_rhu`, `crop(slug)` accessor, `validate_config()` asserting unique slugs, integer prices, level fruits have no unlock price.
2. `Backend/Controller/farm_db.py` — models §3.1, `init_farm_db`, `_migrate_columns` (empty), `_utcnow`, `ensure_coins_row`, `_debit/_credit`, `ensure_prices(day)`, `ensure_level_unlocks`, `get_me`, `get_shop`, `get_warehouse`, `buy_plot`, `unlock_crop`, `buy_fertilizer`.
3. `Backend/Controller/farm_controller.py` — `_err`, rate limiter, `/me`, `/shop`, `/warehouse`, `/buy`.
4. `Backend/Controller/xp_db.py` — `RULES['farm_daily']`, docstring line.
5. `app.py` — `init_farm_db()` after pet; register `farm_bp`.
6. `tests/test_farm_config.py`, `tests/test_farm_economy.py` (see §9).
7. Docs: `Doc/farm.md` (new domain doc: rules, tables, endpoints, config knobs), `CLAUDE.md` Key Files + API rows, `Doc/data_storage.md` tables, `Doc/log.md` entry, `README.md` feature row (added in PR4 when the page exists; PR1 notes "backend only, no entry yet").
   Risk: Low. Dependencies: none. **Database-reviewer sign-off required before merge.**

### PR2 — `feat/farm-grow`: plant / harvest / steal / durian / log / friends
1. `farm_db.py` — `plot_state`, `_settle`, `plant`, `harvest`, `steal`, `use_fertilizer`, `list_log`, `friend_farm`, `friends_overview`, `should_notify_stolen`, purge helpers.
2. `farm_controller.py` — `/plant`, `/harvest`, `/steal`, `/use_item`, `/friends`, `/u/<username>`, `/log`, `/event`; XP hand-off; stolen socket + push.
3. `tests/test_farm_plots.py`, `tests/test_farm_steal.py`, `tests/test_farm_durian.py`, `tests/test_farm_concurrency.py`.
4. Docs: `Doc/farm.md` state machines, `CLAUDE.md` endpoints.
   Risk: Medium (concurrency). Depends on PR1. **Database-reviewer sign-off** (query plans for the steal/harvest UPDATEs and the worker scan).

### PR3 — `feat/farm-sell-notify`: sell + ripe worker
1. `farm_db.py` — `sell`, `pending_ripe(now)`, `mark_ripe_notified`.
2. `farm_controller.py` — `/sell`.
3. `Backend/Controller/farm_worker.py`; `app.py` start call.
4. `tests/test_farm_sell.py`, `tests/test_farm_worker.py`.
5. Docs: `Doc/farm.md` notifications.
   Risk: Low–Medium. Depends on PR2.

### PR4 — `feat/farm-ui`: the page
1. `lib/farm.js` + `lib/__tests__/farm.test.js` (add to the explicit `npm test` list in `frontend/package.json`).
2. `components/farm/*`, `pages/Farm.jsx`, `pages/Farm.css`, `CropArt.jsx`.
3. `nav.js`, `App.jsx`, `en.js`/`zh.js`.
4. `frontend/tests/farm-ui-check.mjs` (§9.4); route smoke picks `/farm` up automatically.
5. Docs: `README.md` feature row, `Doc/farm.md` UI section, screenshots to `Doc/fix-shots/<date>-farm/`.
   Risk: Medium (layout at 390, contrast in dark). Depends on PR1–3 API shape (can start against a mocked API after PR1 freezes the contract).

### PR5 — `release/farm`: polish and ship
1. Fix P2s from PR1–4 reviews that were deferred.
2. `node scripts/release.mjs --zh "新增农场…" --en "New Farm…"`; commit with `Reviewed-by:`; push; `check-deploy.mjs --wait 120`; verify `/api/version`; production smoke by Horizon's account; `Doc/log.md` status rewrite.

PR1–3 are backend-only and deploy safely with no UI exposure (there is no nav entry until PR4), so they can ship to `main` individually behind the Fable review gate. PR4 is the user-visible release.

---

## 9. Test plan

Backend fixture (shared `tests/farm_fixtures.py` or inside `conftest.py`): temp SQLite engine monkeypatched onto `farm_db`, `xp_db`, `market_db`, `moderation_db` (friendships and blocks need real tables: `market_db.init_db()` on the temp engine as `test_market_error_codes.py` does); `farm_db._utcnow` and `farm_db.today_key` monkeypatched to a controllable clock; Flask app with `farm_bp` only; fake `validate_session` for users a/b/c/d/e/f/g.

### 9.1 Unit (pure)
- `test_farm_config.py`: every crop integer price; `_rhu(2.4)==2`, `_rhu(5.6)==6`, `_rhu(2.5)==3`; hourly income monotonic by tier for coin crops; fruit hourly within ±15% of the matched coin crop; durian hourly > cotton; `PLOT_PRICES` exactly 100/200/400/800/1500/3000.
- `plot_state` table-driven: empty / growing / ripe / protected / withered / durian sapling / cycle ripe / cycle missed / 7 done.
- Daily price: all crops present, exactly one hot, non-hot in `[floor(0.9b), ceil(1.1b)]`, hot `== _rhu(1.2b)`, min 1; two `ensure_prices` calls same day → identical rows; different days → hot crop can differ (deterministic from day hash).

### 9.2 Behaviour (routes)
- R01: new user `/me` → 6 plots, coins 0, warehouse 0, unlocked `['carrot']`.
- R02: buy plot → slot 6 at 100, 7 plots; buy again → slot 7 at 200 (buying always targets `next_slot`, so v3's `ALREADY_UNLOCKED` cannot occur and is reserved for `unlock`); after 12 plots → `MAX_PLOTS`; insufficient → 402 and ledger unchanged.
- R03: 3 carrots ok, 4th → `CROP_LIMIT_EXCEEDED`; durian 2nd → same; mixed crops independent.
- R04/R06: plant soybean locked → 403; unlock 150 → ok; fruit buy → `LEVEL_ONLY_CROP`; set xp to 450 → `/me` shows strawberry + watermelon unlocked, 30000 → durian with `free_seeds.durian == 1`.
- R07: plant debits seed, writes ledger `buy_seed`, `crop_seq` increments across replants.
- R08/R09: advance clock past `wither_at` → `/me` shows empty, no ledger, no log.
- R10/R11: harvest moves `yield_left` to warehouse; warehouse at 195 + harvest 10 → 409 and plot unchanged.
- R12: sell 3 of 10 at today's price; over stock → 400; prices from `farm_daily_prices` not config (set a known jitter via monkeypatched `random`).
- R14–R16: the 6 failure scenarios; 5 friends each steal 1 (10 → 5), 6th friend → `OWNER_PROTECTED`; same friend twice → `ALREADY_STOLEN`; protection window 403; 10 steals then 11th → `DAILY_LIMIT`; next Chicago day resets.
- R17/R18: fertilizer buy 20, use → `ready_at − 1h`, `wither_at − 1h`; second use → `ITEM_ALREADY_USED`; on ripe → `ALREADY_RIPE`; none owned → `NO_ITEM`.
- R19–R21: durian plant 500 (or free once, ledger delta 0 then 500 next time); 48 h → cycle 0 ripe; harvest 10, `fruits_taken 1`, `crop_seq +1`; friend steals once per cycle; missed cycle (next_fruit_at + 48h) advances with no warehouse change; after 7 → empty.
- R22: log row has `actor_display`, 31-day-old rows purged on next write and absent from `/log`.
- R23: ledger invariant `SUM(delta)==balance` after every test; negative balance impossible.
- R25: friend farm 404 for stranger, for blocked (either direction), for self; friend view has no `yield_left` key.
- R26: first harvest → `farm_xp_awarded True`, steal same day → False, `xp_events` has one `farm_daily`.
- R27: worker marks seq, emits once per owner, replant → eligible again; `socketio.emit` patched to a recorder.
- R28: 3 steals in 10 min → 1 `farm_stolen`; clock +61 min → another.
- Rate limit: 21st write in 60 s → 429.

### 9.3 Concurrency
Threads against the same temp DB (SQLite file, not `:memory:`), each with its own Session:
- 6 threads steal the same plot (yield 10) → exactly 5 rows in `farm_steals`, `yield_left == 5`, 5 warehouse credits.
- Harvest vs steal race: 1 harvest thread + 3 steal threads → warehouse totals sum to exactly 10 across owner + thieves.
- 10 threads debit 10 coins from a 50 balance → exactly 5 succeed, balance 0, 5 ledger rows.
- 4 threads `ensure_prices` same day → 12 rows, one hot.
- 2 threads plant the same empty slot → one 200, one `PLOT_NOT_EMPTY`.

### 9.4 UI (`frontend/tests/farm-ui-check.mjs`)
Full Chromium, 390/1440 × en/zh × light/dark = 8 runs, mocked `/api/**` fixtures: a farm with empty / growing / ripe / protected / durian-glow plots, 7 crops in shop with one hot, warehouse with 3 crops, friends with `has_ripe`, log with 3 rows. Assertions: non-empty root; no horizontal overflow; no clipped text (scrollWidth checks on cards); text contrast ≥ 4.5:1 on plot cards, badges, shop rows, in both themes (reuse the contrast helper from `birthday-ui-check.mjs`); plant sheet opens and posts `/plant` once on double click; harvest button disabled until mocked state is `ripe`; sell-all shows `ConfirmDialog` and posts one `/sell`; steal in friend view posts `/steal` and shows the toast; `farm_ripe` pushed through `window.__hzFakeSocket.receive` triggers a refetch; `errors.WAREHOUSE_FULL` renders translated in zh. Screenshots to `Doc/fix-shots/<date>-farm/`. Then `npm test` (dict parity + `farm.test.js`), `npm run test:routes` (auto-includes `/farm`), `npm run build`.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Multi-process races on SQLite (4 gunicorn workers) | Every transition is a conditional UPDATE keyed on `crop_seq`; concurrency tests in §9.3 run with real threads and a file DB. |
| Durian settle loop bugs (missed cycles) | Pure `durian_advance(row, now)` function unit-tested across the 7-cycle table before it touches SQL. |
| Fertilizer pushes `ready_at` into the past, `protected_until` moves too | Spelled out in §5.1; test asserts the friend sees `PROTECTED` for 30 min after the *new* ready time. |
| Price rounding makes a crop worthless | Floor at 1; config test asserts hourly ordering. |
| Economy too slow/fast | All knobs in `farm_config.py`; `Doc/farm.md` lists each knob and its effect; no DB change to retune. |
| Duplicate ripe notifications across workers after restart | Seq mark prevents per-planting repeats; per-day collapse is best-effort and documented; upgrade path named. |
| i18n key explosion (60+ keys) | Keys grouped under `farm.*`; parity test catches drift; check `i18n-budget.json`. |
| Dark-mode contrast on glow/badges | UI check measures contrast in dark; reviewer renders 390/1440 per the AGENTS gate. |
| Rate limiter per-process | Documented; the real guards are the unique keys and caps, the limiter is anti-spam only. |
| Steal log exposes real names | Required by R22 (no anonymity); uses `display_name` with `common.member` fallback, never username text, matching the Birthdays P2 rule. |
| Level table change re-levels everyone and may grant/revoke fruit | Grants are INSERT OR IGNORE and never revoked; documented. |

---

## 11. Review checkpoints

| When | Who | Scope |
|---|---|---|
| PR1 before merge | database-reviewer (read-only snapshot) | §3 schema, indexes, PK choices, growth table, `.backup` before deploy, rollback = previous sha |
| PR1 before merge | Fable code-reviewer | config correctness vs this plan (prices table literal match), `_debit` atomicity, `ensure_prices` race |
| PR2 before merge | database-reviewer | `EXPLAIN QUERY PLAN` for steal UPDATE, harvest UPDATE, worker scan (`ix_farm_plots_ready`), log purge; confirm no full scan on `farm_steals` daily count (uses `ix_farm_steals_thief_day`) |
| PR2 before merge | Fable | state machines vs §5, error-code mapping, blocked/friend checks on every cross-user path, XP after commit |
| PR3 before merge | Fable | worker idempotency, push `sender` on stolen, no change to `/api/friends/notifications` |
| PR4 before merge | Fable with 390/1440 renders (AGENTS UI gate) | contrast, overflow, zh/en, visitor view hides `yield_left`, double-click guards |
| PR5 | Fable | release bump, docs complete, log status lines |

Database-reviewer must sign off specifically on: (1) the eight tables and their PKs, (2) the four indexes, (3) `farm_coin_ledger` growth and the "no retention in MVP" decision, (4) Chicago-day PK on `farm_daily_prices`, (5) `INSERT OR IGNORE` semantics under SQLAlchemy for prices and level unlocks, (6) the conditional-UPDATE statements compiling to a single statement (no ORM read-modify-write), (7) backup before the PR1 deploy.

---

## 12. Success criteria

- [ ] All R01–R31 have at least one passing test named in §9, with the v3→plan deviations (§3.1, §3.2, §4.2) recorded in `Doc/farm.md`.
- [ ] Backend suite green (`python -m pytest tests -q -p no:cacheprovider`), including concurrency tests.
- [ ] `npm test`, `npm run test:routes`, `farm-ui-check.mjs` 8/8, `npm run build` green.
- [ ] Each PR carries `Reviewed-by: Fable 5.1 — <verdict>`; PR1/PR2 carry a database-reviewer verdict in the PR body.
- [ ] `/api/version` returns the pushed sha after PR5; Horizon opens `/farm` in production and sees 6 plots and coins 0.
- [ ] `Doc/farm.md`, `CLAUDE.md`, `Doc/data_storage.md`, `README.md`, `Doc/log.md` updated.

---

## 13. Decisions made by this plan (for Horizon's awareness, no reply needed)

1. Unit prices rounded half-up: wheat 2, soybean 6 (hourly ±7%).
2. Daily prices and hot sale flip on the Chicago day, not UTC.
3. Hot crop chosen deterministically from the day, so all workers agree.
4. `notified_harvest` replaced by `notified_ready_seq` for idempotency.
5. Durian missed cycles are lost but the tree lives on; the tree never withers early.
6. Market-entry statistic is a `farm_log` row, not a new analytics layer.
7. Crop names live in the i18n dictionary (like pet breeds); the API sends slugs.
8. Fruit initial numbers in §2.3; tune in config after launch.

## Blocking questions

None.

READY FOR CODEX
