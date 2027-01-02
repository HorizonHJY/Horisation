# Horisation — Data Storage Reference

Last updated: 2026-12-24

---

## Overview

All persistent data lives in a single **SQLite database** (`_data/market.db`) managed by SQLAlchemy ORM.
Actual image files are stored in **Cloudflare R2** object storage.

| Layer | Technology | Location | Used For |
|-------|-----------|----------|----------|
| Relational DB | SQLite (SQLAlchemy) | `_data/market.db` | All structured data |
| Object Storage | Cloudflare R2 | Cloud bucket | Image files (listings + avatars) |
| JSON files | Plain JSON | `_data/notes/` | Per-user notes (git tracked) |
| Static assets | JSON + JPEG in the repo | `Backend/data/`, `frontend/public/` | Read-only reference data that never changes at runtime — currently the tarot deck |

Note the last row is a different kind of thing from the rest: it is content shipped
with the code, not user data. Nothing writes to it, and it needs no migration and no
backup beyond the repository itself.

> **Previous state**: `users.json` and `sessions.json` were used before March 2026.
> They were migrated to SQLite on first startup and renamed to `.migrated`.

---

## SQLite Database — `_data/market.db`

Created automatically on app startup via `init_db()` in `market_db.py`. A few modules own their
own tables on the same file and create them from their own `init_*_db()` in `app.py`: `travel_db`,
`bill_db`, `market_task_db`, `tarot_db`, and the AI layer's `Backend/Service/ai/usage.py`.
Built with SQLAlchemy ORM — can migrate to PostgreSQL by changing the engine URL (one line).

### `user_seen_marks` — cross-device seen state

Owned by `market_db.py`, created additively by `Base.metadata.create_all` at startup.

| Column | Type | Notes |
| --- | --- | --- |
| username | VARCHAR(100) NOT NULL | Composite primary key with surface; deleted in `db_delete_user` |
| surface | VARCHAR(32) NOT NULL | Composite primary key with username; currently `market` and `announcements` |
| seen_at | DATETIME NOT NULL | Server-time naive UTC; atomic upsert keeps `MAX(seen_at, now)` |

`ensure_seen_mark` inserts server now only if absent, without counting the old
catalogue as new. `get_seen_mark` reads the stored value; `touch_seen_mark` advances
it monotonically, even if an older clock or concurrent device writes later.
`GET /api/market/new-count` ignores client `since`; `POST /api/market/seen` clears
all devices through the user's socket room. Old per-browser localStorage marks
are removed, not migrated: the deployment can lose the pre-deploy dot once, not
any listings. No client clock is accepted. At most one row per user/surface;
no new index beyond the composite PK. Back up SQLite with the backup API before
production startup; rollback leaves this additive table in place.

### `announcements` — site notices

Owned by `announcement_db.py`, with its own engine/Session on this file, initialized
right after polls. New table only; idempotent `create_all` adds UUID `id`, bilingual
`title_zh/title_en` (120), `body_zh/body_en` (TEXT, application limit 1000), `tone`
(info/warning), nullable internal `link` (200), `status` (active/archived),
`starts_at`, nullable `ends_at`, internal `created_by` (64), `created_at` and
`updated_at`. Text fields default empty; UTC datetimes are naive in SQLite.
Index: `ix_announcements_status_starts(status, starts_at)`.

Visible is active + start reached + end not reached. Reads do not expire/update
rows. Shared `user_seen_marks` uses surface `announcements`; first contact anchors
now, unread compares `created_at` (not edits), dismiss advances once for all notices
and syncs only the viewer's socket room. Guests get visible content without seen
state. Creator is stored for curation auditing but never returned by either API.
Take a consistent backup before deployment; rollback leaves additive tables intact.
See [announcements](announcements.md) for the full schema, API and limits.

### Table: `tasks` (task board)

Owned by `market_task_db.py`; `init_task_db()` creates the table or adds missing
columns (inspect; only when one is missing, take the write lock, inspect again,
`ALTER TABLE`; a failure raises).

| Column | Type | Notes |
| --- | --- | --- |
| id | VARCHAR(36) PK | UUID |
| poster_username | VARCHAR(100) NOT NULL | Indexed (`ix_tasks_poster_username`) |
| title / description | VARCHAR(200) / TEXT NOT NULL | The poster's own words |
| category | VARCHAR(50) NOT NULL | Slug from `TASK_CATEGORIES` |
| kind | VARCHAR(20) NOT NULL DEFAULT 'request' | `request` (need help) or `offer` (I can help). Added 2026-12-24; rows from before are `request` |
| bounty | FLOAT NOT NULL | Request: bounty. Offer: the helper's fee, 0 = free / negotiable |
| location / due_date | VARCHAR, nullable | For an offer, `due_date` is shown as "available until"; nothing expires on it |
| status | VARCHAR(20) NOT NULL | Request: `open → in_progress → completed` (`cancelled` is legacy). Offer: `open ⇄ closed` |
| claimed_by | VARCHAR(100), nullable | Unused |
| created_at / updated_at | DATETIME NOT NULL | Naive UTC |

No index on `kind` or `status`: two or three values each, small table. Rolling the
code back leaves `kind` in place; its default covers inserts that do not send it.

### Table: `travel_plans`, place and introduction columns

`country` VARCHAR(2) and `city` VARCHAR(60), both nullable: where the trip goes. Added 2026-12-25 by
`travel_db._migrate_columns`, which also copies the place of a guide that was already published, once. Outside the US `city` is a
region's English name or whatever was typed.

`intro` VARCHAR(200), nullable: the trip's own introduction, not the guide's. Added 2026-12-26 by the
same function; existing trips have none.

### Table: `travel_guides`

Owned by `travel_guide_db.py`. Added 2026-12-25 (`CREATE … IF NOT EXISTS`, safe from several workers).
One row per published trip; a snapshot, so nothing here follows the trip until the owner updates it.

| Column | Type | Notes |
| --- | --- | --- |
| id | VARCHAR(16) PK | 16 random hex characters, not the plan id |
| plan_id | VARCHAR(10) UNIQUE | Internal only: the plan id can edit and is never sent out |
| author | VARCHAR(64) | Username, internal only; readers get the display name |
| country | VARCHAR(2) | ISO 3166-1 code |
| city_key | VARCHAR(180) | `city` casefolded; what the search matches |
| title, city, intro, num_days | | `title` is the trip's name at publishing |
| cover_key, cover_url | TEXT NULL | R2 prefix `guides/` |
| entries | TEXT | JSON list in reading order: `id`, day, type, times, name, address, and `notes` only with `show_notes` |
| show_notes, taken_down | BOOLEAN | `taken_down` is set by an admin |
| created_at, updated_at | DATETIME | Naive UTC; the list sorts by `updated_at` |

### Farm tables

Owned by `Backend/Controller/farm_db.py`; `init_farm_db()` runs after pet init.
Ten additive tables in the same WAL database; no existing columns are altered
and no `farm_daily_xp` table exists. Primary keys/indexes below are the only
farm keys; no new PII fields or cross-user read endpoints are introduced.
All DateTime fields are naive UTC; `day` is Chicago YYYY-MM-DD.

| Table | Columns / primary key | Named indexes |
| --- | --- | --- |
| `farm_plots` | **owner VARCHAR(100), slot INTEGER**; crop VARCHAR(16) NULL; planted_at, ready_at, wither_at, next_fruit_at DATETIME NULL; yield_total, yield_left, crop_seq, fertilizer_used, fruits_taken, notified_ready_seq, soil (level 0–3, added 2026-12-29 by `_migrate_columns`) INTEGER NOT NULL DEFAULT 0; updated_at DATETIME NOT NULL | `ix_farm_plots_ready(ready_at)` |
| `farm_coins` | **owner VARCHAR(100)**; balance INTEGER NOT NULL DEFAULT 0; updated_at DATETIME NOT NULL | PK only |
| `farm_coin_ledger` | **id INTEGER AUTOINCREMENT**; owner VARCHAR(100), delta INTEGER, kind VARCHAR(16), balance_after INTEGER, created_at DATETIME NOT NULL; ref VARCHAR(64) NULL | `ix_farm_ledger_owner(owner, created_at)` |
| `farm_warehouse` | **owner VARCHAR(100), crop VARCHAR(16)**; quantity INTEGER NOT NULL DEFAULT 0 | Composite PK |
| `farm_items` | **owner VARCHAR(100), item_type VARCHAR(16)**; quantity INTEGER NOT NULL DEFAULT 0 | Composite PK |
| `farm_crop_unlocks` | **owner VARCHAR(100), crop VARCHAR(16)**; source VARCHAR(8) NOT NULL; free_seeds INTEGER NOT NULL DEFAULT 0; unlocked_at DATETIME NOT NULL | Composite PK |
| `farm_steals` | **id INTEGER AUTOINCREMENT**; thief, owner VARCHAR(100), slot, crop_seq INTEGER, crop VARCHAR(16), day VARCHAR(10), created_at DATETIME NOT NULL; amount INTEGER NOT NULL DEFAULT 1 | `uq_farm_steal(thief,owner,slot,crop_seq)` UNIQUE; `ix_farm_steals_thief_day(thief,day)` |
| `farm_log` | **id INTEGER AUTOINCREMENT**; owner, actor VARCHAR(100), kind VARCHAR(16), created_at DATETIME NOT NULL; slot INTEGER NULL, crop VARCHAR(16) NULL; amount INTEGER NOT NULL DEFAULT 0 | `ix_farm_log_owner(owner,created_at)` |
| `farm_daily_prices` | **day VARCHAR(10), crop VARCHAR(16)**; price INTEGER NOT NULL; is_hot INTEGER NOT NULL DEFAULT 0 | Composite PK |
| `farm_purchases` | **owner VARCHAR(100), token VARCHAR(64)**; item VARCHAR(64), bought TEXT (JSON), cost INTEGER, created_at DATETIME NOT NULL. One row per completed purchase since 2026-12-25; never purged, since a deleted number could charge again | Composite PK |

All primary key columns are NOT NULL. `farm_plots` is bounded to 12 per user;
warehouse/items/unlocks are bounded by the configured crop/item sets. Future
steal/log writes will purge rows older than 30 days; PR1 does not write them.
Daily prices add 12 rows/day (~4.4k/year); no retention. The coin ledger is
append-only with **no deletion in MVP** (~10k/year at current use): reaching
**100,000 `farm_coin_ledger` rows triggers a database design review** before
adding retention/archival. A 100 MB database is also a capacity review trigger.

All economy writes use explicit `BEGIN IMMEDIATE`, conditional SQL increments
checked by rowcount, and same-transaction ledger `balance_after` readback.
Prices use stable SHA-1(day), `INSERT OR IGNORE`, then re-read. Level grants use
`INSERT OR IGNORE` so the L6 free sapling is not replenished. Before deploying,
take/verify a production SQLite backup; rollback deploys the previous SHA and
keeps these additive tables. [Farm](farm.md) owns rules, knobs, endpoints and
the explicit no-idempotency-token `/buy` retry decision.

---

### Table: `places`

Curated English-only recommendations, owned by `Backend/Controller/places_db.py`.
Created idempotently by `init_places_db()` in `app.py` using the shared market DB
engine; `_migrate_columns()` adds the columns marked 2026-12-25 to an older table and changes no data.

| Column | Type | Notes |
| --- | --- | --- |
| id | VARCHAR(36) | UUID PK |
| category | VARCHAR(20) NOT NULL | `restaurant` / `trail` / `guide` |
| cuisine | VARCHAR(20) NULL | Required for restaurants, NULL otherwise; fixed `CUISINES` enum |
| title | VARCHAR(80) NOT NULL | Required English title |
| subtitle | VARCHAR(80) NOT NULL | English, default empty |
| summary | VARCHAR(200) NOT NULL | English, default empty |
| body | TEXT NOT NULL | English plain text, default empty |
| cover_url / cover_key | TEXT NULL | One optional R2 image, `places/` prefix |
| link_url | VARCHAR(500) NOT NULL | Retired 2026-12-25; old data kept |
| address | VARCHAR(200) NOT NULL | English, default empty |
| price_level | INTEGER NULL | Retired 2026-12-25; old data kept, never converted to dollars |
| price_per_person | INTEGER NULL | 2026-12-25. Whole US dollars, 1–9999, restaurants |
| rating | REAL NULL | 0–5, in 0.5 steps. Trails and guides; for restaurants only the pre-2026-12-25 fallback |
| rating_value / rating_taste / rating_portion | REAL NULL | 2026-12-25. 0–5, in 0.5 steps, restaurants. The total is computed on read, not stored |
| top_dishes | JSON NULL | 2026-12-25. Up to three names, 60 chars each, in order |
| distance_km | REAL NULL | Nonnegative |
| duration_min | INTEGER NULL | Nonnegative whole minutes |
| difficulty | VARCHAR(10) NULL | `easy` / `moderate` / `hard` |
| sort_order | INTEGER NOT NULL | Retired 2026-12-25; old data kept |
| published | INTEGER NOT NULL | Default 1; 0 visible only to Horizon |
| created_by | VARCHAR(100) NOT NULL | Authenticated writer; never accepted from client JSON |
| created_at / updated_at | DATETIME NOT NULL | UTC; API serializes with `Z` |

Index: **`ix_places_category_sort(category, sort_order)`**. Expected fewer than
200 rows; no new PII. No translated content columns: category/cuisine labels are
server enum/UI framework metadata, not authored content.

Read routes require login; all writes require `role == 'horizon'`. Validation is
in `places_db` (including merged PUT values); raw SQL should not bypass those
rules. Cover replacement commits its new key before cleaning the old R2 object;
DB failure cleans the new object, and entry deletion cleans its stored cover.
See [Places](places.md) for API, field limits and test instructions.

### Tables: `place_comments`, `place_comment_votes`

Same module, created by the same `create_all`. Rows go with their place or comment.

`place_comments`: one per member and place, unique index `ux_place_comments_place_user(place_id, username)`.

| Column | Type | Notes |
| --- | --- | --- |
| id | VARCHAR(36) | UUID PK |
| place_id | VARCHAR(36) NOT NULL | `places.id` |
| username | VARCHAR(100) NOT NULL | Author |
| score | REAL NOT NULL | 0–5; part of the place's total. Restaurants: weighted mean of the three below; trails and guides: typed, in 0.5 steps |
| rating_value / rating_taste / rating_portion | REAL | Restaurants: 0–5, in 0.5 steps. NULL on trails, guides and comments from before 2026-12-31 (columns added at start-up by `_migrate_columns`) |
| text | VARCHAR(500) NOT NULL | Plain text |
| created_at / updated_at | DATETIME NOT NULL | UTC |

`place_comment_votes`: PK `(comment_id, username)`.

| Column | Type | Notes |
| --- | --- | --- |
| comment_id | VARCHAR(36) | `place_comments.id` |
| username | VARCHAR(100) | Voter. Only the `horizon` role can read it; everyone else gets counts |
| value | INTEGER NOT NULL | 1 like, -1 dislike; taking it back deletes the row |
| created_at | DATETIME NOT NULL | UTC |

---

### Table: `user`

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER | Auto-increment PK |
| username | TEXT | Unique, indexed |
| password | TEXT | Plaintext (⚠️ needs bcrypt) |
| role | TEXT | `horizon` / `admin` / `svip` / `vip` / `user` — the set defined by `USER_ROLES` in `user_manager.py`. (Documented here as horizonadmin / vip1 / vip2 / vip3 until 2026-09-10; those names were never in the code.) |
| email | TEXT | Optional |
| display_name | TEXT | Shown in UI |
| is_active | BOOLEAN | Deactivated users cannot log in |
| avatar_url | TEXT | R2 public URL |
| contact_info | TEXT | WeChat / phone / handle — shared on request |
| contact_hidden | BOOLEAN | When true, friends cannot send contact requests |
| created_at | DATETIME | UTC |

**Managed by:** `market_db.py` helpers (`db_create_user`, `db_get_user`, `db_update_user`, etc.)
via `user_manager.py` public API.

---

### Table: `session`

| Column | Type | Notes |
|--------|------|-------|
| token | TEXT | PK (64-char random hex) |
| username | TEXT | Indexed |
| created_at | DATETIME | UTC |
| expires_at | DATETIME | UTC — 24h from login |

---

### Table: `listings`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| seller_username | TEXT | Indexed |
| title | TEXT | Max 100 chars |
| description | TEXT | Full text |
| price | REAL | Selling price (non-negative) |
| original_price | REAL | Optional; shown with strikethrough if > price |
| category | TEXT | Slug referencing `categories.slug` (loosely) |
| contact | TEXT | Legacy field (kept for compatibility) |
| status | TEXT | `active` / `reserved` / `sold`（另保留 legacy `removed`）。`reserved`＝卖家已接受某买家意向、待买家确认收到；`sold`＝成交 |
| delivery_type | TEXT | `pickup` / `delivery` / `both`; default `pickup` |
| delivery_fee | REAL | Optional delivery fee; null = free |
| view_count | INTEGER | Incremented on `GET /listings/<id>` unless the request carries `?track=0`. The frontend sends `track=0` when this browser session has already been counted, so reopening a listing returns fresh price/status without inflating the counter (it used to skip the fetch entirely and serve stale cached data). |
| created_at | DATETIME | UTC |
| updated_at | DATETIME | UTC, auto-updates |

---

### Table: `site_settings`

One row per setting of the whole site.

| Column | Type | Notes |
|--------|------|-------|
| key | VARCHAR(50) | PK — `site_theme` |
| value | VARCHAR(200) | For `site_theme`: `auto`, `none` or a holiday id. No row = `auto`. See [holidays.md](holidays.md) |

---

### Table: `categories`

| Column | Type | Notes |
|--------|------|-------|
| slug | TEXT | PK — e.g. `clothing`, `electronics` |
| label | TEXT | **English** display name — e.g. `Clothing`, `Electronics`. This is what the interface shows. |
| label_zh | TEXT | Optional Chinese accent rendered beside `label` at smaller size — e.g. `衣服`. May be null. |
| order | INTEGER | Sort order for pills / dropdowns (lower = first) |
| active | BOOLEAN | Inactive categories hidden from create/edit form; preserved on existing listings |
| icon | TEXT | FontAwesome class — e.g. `fa-tshirt`; default `fa-tag`. Configurable via System Management. |

Seeded on first startup with 7 entries: clothing, furniture, kitchen, electronics, beauty (active) + books, other (inactive, legacy).
Managed via `GET/POST /api/market/categories` and `PUT/DELETE /api/market/categories/<slug>` (admin only);
both write endpoints accept an optional `label_zh`.

> **Bilingual split (2026-09-07).** `label` previously held whichever language the admin
> typed, so the card badge rendered the raw slug while the filter pill rendered a Chinese
> label — the same field showing two different names on one screen. `label` is now English-only
> and `label_zh` carries the accent, matching the interface-language rule in `PRODUCT.md`.
> `_migrate_category_labels()` in `market_db.py` repairs existing rows on startup and is
> idempotent: built-in slugs get their documented pair; an admin-created row whose only name
> was Chinese keeps it as the accent and gets a slug-derived English name to correct by hand.

---

### Table: `listing_images`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| listing_id | TEXT (UUID) | FK → listings.id (cascade delete) |
| r2_url | TEXT | Public URL served to browser |
| r2_key | TEXT | Object key in R2 (for deletion) |
| display_order | INTEGER | 0, 1, 2 |

---

### Table: `listing_favorites`

A member's saved listings (the heart on a listing, a right swipe on `/market/swipe`). Who saved is private: only that member reads their rows. How many saved a listing is public: every listing dict carries `favorite_count` (`Listing.favorite_count`, a correlated count read in the listing's own SELECT).

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER | PK, autoincrement |
| username | TEXT | Who saved. `UNIQUE(username, listing_id)`, which is also its index |
| listing_id | TEXT (UUID) | → listings.id, indexed. No FK: rows are deleted with the listing (`delete_listing`) and with the account (`db_delete_user`) |
| created_at | DATETIME | UTC; the saved list is newest first |

---

### Table: `messages` (Message Board)

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| username | TEXT | Indexed stored author; retained for ownership, moderation, blocks and daily cap |
| display_name | TEXT | Author snapshot at post time; never serialized when anonymous |
| content | TEXT | Max 500 chars; existing content filter |
| reply_to_id | TEXT | Direct parent, nullable |
| thread_id | TEXT | Indexed top-level message ID, null on top-level posts |
| like_count | INTEGER | Default 0 |
| color_key | TEXT | Palette key; anonymous always `default` (grey) |
| is_anonymous | BOOLEAN | NOT NULL DEFAULT 0; additive `_migrate_columns` migration, existing rows remain named |
| created_at | DATETIME | UTC |

`ANON_DAILY_LIMIT = 3`: count retained anonymous posts and replies for the stored username within the UTC day. Anonymous insert and quota check share SQLite `BEGIN IMMEDIATE`, so concurrent requests cannot exceed the cap. Like the wall's retained-row counting, deleting a post removes it from the count; no independent quota ledger is introduced.

Public responses (including nested reply/quote shapes) scrub username/display name/avatar/MBTI/zodiac, expose only `is_anonymous` and viewer-specific `is_mine`, and force neutral colour. Report create/list/resolve responses also blank both owner fields for anonymous messages; deleted message targets fail closed. Internal delete/moderation and block/hidden queries still use the stored username. Admin database downloads and Horizon_MCP read-only exports can still see it; this is API/UI anonymity, not erased identity in the SQLite file.

---

### Table: `memos`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| username | TEXT | Indexed |
| content | TEXT | Memo body |
| type | TEXT | Fixed enum `market_db.MEMO_TYPES`: general / study / fitness / work / errand / grocery / bill / health / social / idea / reminder. `grocery` (added 2026-12-24, no migration) is the shopping list: `view=grocery` returns the open ones, `view=inbox` leaves them out, date and project views keep them. Since 2026-12-31 the page no longer asks for a type: new rows are `general` or `grocery`, an older row's type is shown as a tag and is set to `general` only when that tag is removed. Unknown values are rejected with 400 `BAD_TYPE`; the retired `todo` was folded into `general` by `_migrate_memo_repeat` |
| priority | TEXT | low / normal / high |
| status | TEXT | active / completed |
| tags | TEXT | JSON array |
| due_date | TEXT | Optional `YYYY-MM-DD` (400 `BAD_DUE_DATE` otherwise). The today / tomorrow / week views compare it to the **America/Chicago** calendar date |
| due_time | TEXT | Optional `HH:MM` wall-clock time, copied verbatim to the next occurrence of a repeating memo |
| list_id / list_name | TEXT | Project the memo belongs to (`memo_lists.id`) + denormalised name; NULL = the To do view (待办, API value `inbox`) |
| repeat_kind | TEXT | `none` (default) / `days` / `weekdays` / `months` — Apple-Calendar style repeat. `months` was added 2026-12-31 without a migration |
| repeat_interval | INTEGER | `days`: every N days (1–365, N=1 is daily); `weekdays`: every N weeks (1–52, UI exposes 1); `months`: every N months (1–12, 12 = yearly). Normalised to 1 when `repeat_kind='none'` |
| repeat_days | TEXT | `weekdays` only: sorted ISO weekdays as a comma string (`1,3,5`, 1=Mon … 7=Sun). `months`: the one day of the month it is anchored on (`31`), so a short month uses its last day and the next one goes back. NULL for the other kinds. Returned to clients as a JSON list |
| completed_at | DATETIME | Set when status → completed |
| created_at / updated_at | DATETIME | UTC |

Completing a repeating memo (`POST /api/memos/<id>/complete`) marks the row completed and, in the same transaction, inserts the next occurrence (same content / type / priority / tags / list / due_time / repeat_*; `due_date` advanced by `Backend/Service/recurrence.advance_due`, always ≥ Chicago today). Completing an already-completed row creates nothing.

---

### Table: `game_rooms` (Online Gomoku)

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| name | TEXT | Room display name |
| host | TEXT | First seat. The creator, or whoever stayed after the host left. Not tied to a colour |
| player2 | TEXT | Second seat, nullable |
| status | TEXT | waiting / playing / finished |
| board | TEXT | JSON array of 225 cells (15×15) |
| current_turn | TEXT | Username whose turn it is |
| winner | TEXT | Username of winner, nullable |
| win_cells | TEXT | JSON array of winning cell indices |
| state | TEXT | JSON, the source of truth for the game: colours, ready, away, moves with thinking time, undo, pending leave, result (`new_state()` in `Backend/Service/gomoku.py`). `board`, `current_turn`, `winner`, `win_cells` are readable copies |
| rev | INTEGER | +1 on every write; clients drop older packets |
| created_at | DATETIME | UTC |

`state` and `rev` were added 2026-12-24 by `gomoku_db.init_gomoku_db()`, which can be run again safely. Rooms from before have an empty `state`, load as a waiting room and expire. No game history is kept: a new game overwrites the last one, and an empty room is deleted.

### Table: `game_presence` (who has a gomoku room open)

| Column | Type | Notes |
|--------|------|-------|
| sid | TEXT | PK, the Socket.IO session id |
| room_id | TEXT | Indexed |
| username | TEXT | Player or watcher |
| seen_at | BIGINT | Epoch ms. Renewed by the process that owns the socket; a row older than 45 s is dead |

A lease, not a log: rows go away on disconnect, or by themselves after a crash. See `Doc/gomoku.md`.

### Table: `gomoku_scores` (points of ranked gomoku games)

| Column | Type | Description |
|--------|------|-------------|
| room_id, game_no, username | TEXT, INTEGER, TEXT | Primary key: one player's side of one game, so a game pays once |
| opponent | TEXT | The other player; with `day` it counts the games of a pair |
| day | TEXT | Chicago date on which the game started |
| won | BOOLEAN | |
| delta | INTEGER | Points gained or lost (0 for a win against someone who quit at once, or a loss at 0 points) |

Added 2026-12-30 by `gomoku_db.init_gomoku_db()`. The only record of points: a person's total is the sum of their rows. Rows stay when the room is deleted. See `Doc/gomoku.md`.

### Table: `cat_clears` (Cats in Place: levels cleared)

| Column | Type | Description |
|--------|------|-------------|
| username, level | TEXT, INTEGER | Primary key: a level counts once. Numbers: see `Doc/cat-puzzle.md` (Levels) |
| at | BIGINT | Epoch ms of the first clear; breaks ties on the leaderboard and counts the twenty of each six hours |

### Table: `cat_dailies` (Cats in Place: the daily puzzle)

| Column | Type | Description |
|--------|------|-------------|
| day, username | TEXT, TEXT | Primary key. Business day (Chicago) |
| started_at | BIGINT | Epoch ms of the first opening, when the clock starts |
| ms | BIGINT | Time of the first clear; NULL until then, never changed afterwards |

Both added 2027-01-01 by `cat_puzzle_db.init_cat_puzzle_db()`. The puzzles are not in the database but in `Backend/data/cat_levels.json`. See `Doc/cat-puzzle.md`.

---

### Table: `friend_requests`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| from_user | TEXT | Indexed |
| to_user | TEXT | Indexed |
| status | TEXT | pending / accepted / rejected |
| message | TEXT | Optional note sent with request |
| created_at / updated_at | DATETIME | UTC |

---

### Table: `friendships`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| user_a | TEXT | Lexicographically smaller username |
| user_b | TEXT | Lexicographically larger username |
| created_at | DATETIME | UTC |
| remark_a / remark_b | VARCHAR(30), nullable | What `user_a` calls `user_b`, and the other way round. Private to the writer: read only through `get_friend_remarks(owner)`. They go with the row on unfriend; deleting an account clears both on its rows. |

> `user_a <= user_b` always — use `_friend_pair(a, b)` helper to normalise before querying.

---

### Table: `private_chat_messages`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| room_key | TEXT | `"{user_a}:{user_b}"` (sorted), indexed |
| sender | TEXT | Sender username |
| content | TEXT | Max 1000 chars |
| created_at | DATETIME | UTC |
| reply_to_id | TEXT | 引用的那条消息，空 = 没有引用。2026-12-30 加 |
| deleted_at | DATETIME | 撤回时间，空 = 没撤回。原文留着，只给处理举报用，聊天接口不返回。2026-12-30 加 |

### Table: `message_reactions`

| Column | Type | Notes |
|--------|------|-------|
| message_id | TEXT (UUID) | PK，私聊或群聊消息 |
| username | TEXT | PK，一个人对一条消息只有一个反应 |
| room | TEXT | `room_key` 或群 id，indexed；删群时一起删 |
| emoji | TEXT | `frontend/src/lib/reactions.json` 里的 id，或 `moreReactions.json` 里的字符（加号里的），只加不改名 |
| created_at | DATETIME | UTC |

> 2026-12-30 加，启动时自动建表。旧消息没有反应，也没有引用。

---

### Table: `contact_requests`

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER | Auto-increment PK |
| from_user | TEXT | Requester, indexed |
| to_user | TEXT | Target (whose contact is requested), indexed |
| status | TEXT | pending / approved / declined |
| created_at | DATETIME | UTC |

> Friends can request to see another friend's `contact_info`.
> The target must `approve` before the info is revealed.
> `contact_hidden = true` on User prevents any requests from being sent.

---

### Table: `groups`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| name | TEXT | 群名, max 50 chars |
| owner | TEXT | 建组者 username, indexed |
| created_at | DATETIME | UTC |

### Table: `group_members`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| group_id | TEXT (UUID) | FK → groups.id (cascade delete), indexed |
| username | TEXT | 成员 username, indexed |
| role | TEXT | `owner` / `member` |
| joined_at | DATETIME | UTC |
| last_read_at | DATETIME | UTC，上次打开这个群的时间；空 = 没打开过，未读从 joined_at 算起。加这一列时老成员都填当时的时间 |

> `group_id + username` 唯一。owner 同时是 member 表里 role=owner 的一行。
> 独立概念：群组成员 ≠ 好友关系，拉人只校验用户存在，不校验 friendship。

### Table: `group_messages`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| group_id | TEXT (UUID) | FK → groups.id (cascade delete), indexed |
| sender | TEXT | 发送者 username |
| content | TEXT | max 1000 chars |
| created_at | DATETIME | UTC |
| reply_to_id | TEXT | 引用的那条消息，空 = 没有引用。2026-12-30 加 |

### Table: `group_join_requests`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| group_id | TEXT (UUID) | FK → groups.id (cascade delete), indexed |
| username | TEXT | 要进群的人, indexed |
| message | TEXT | 申请时的留言, max 200 |
| status | TEXT | `pending` 申请中 / `invited` 群主邀请了、还没点加入 / `accepted` / `declined` |
| created_at | DATETIME | UTC |
| decided_by, decided_at | TEXT, DATETIME | 谁处理的、什么时候；`invited` 时 `decided_by` 是邀请人 |

**Managed by:** `Backend/Controller/market_db.py` group helpers + `Backend/Controller/groups_controller.py` (`/api/groups`).
See `Doc/groups.md` for API design.

---

### Table: `trade_intents` (市集意向成单流)

> Added 2026-09-06. Auto-created at startup alongside other tables (`Base.metadata.create_all`).
> 买家“我想要”→ pending；卖家接受 → accepted 且 listing 转 `reserved`；买家确认收到 → completed 且 listing 转 `sold`。
> 任一方在完成前可取消（cancelled）；卖家婉拒 → declined。
> 同一买家对同一 listing 仅允许一条 live（pending/accepted）意向。

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| listing_id | TEXT (UUID) | → listings.id, indexed |
| buyer | TEXT | 买家 username, indexed |
| seller | TEXT | 卖家 username, indexed（冗余，便于按卖家拉取） |
| status | TEXT | `pending` / `accepted` / `completed` / `cancelled` / `declined` |
| message | TEXT | 可选，买家给卖家的留言 |
| created_at | DATETIME | UTC |
| updated_at | DATETIME | UTC, auto-updates |

**Managed by:** `Backend/Controller/market_db.py` 意向辅助函数；API 见 `POST /api/market/listings/<id>/intent`、`GET /intents/outgoing|incoming`、`PUT /intents/<id>/accept|decline|cancel|complete`。

---

### Table: `tarot_readings` (塔罗牌阵 + AI 解读 + 打分)

> Added 2026-09-20. Created at startup by `init_tarot_db()` (`Backend/Controller/tarot_db.py`).
> 一次 `/api/tarot/draw` 一行——抽了没求解读的也是一行（这也是数据：多少人抽了没问）。
> `/reading` 把问题、模型原文、解析后的 JSON 填进来；打分再填 `rating`。
> 这是业务数据，将来做历史页、训练集都从这里出；**AI 层的记账在 `ai_usage`，不在这里**。

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (32 hex) | PK, `uuid4().hex` |
| username | TEXT | 所有者；所有读取都按 username 过滤，错人 = 404 |
| spread_json | TEXT | `[{position, card}] × 3`，抽到时原样 |
| question | TEXT | 可空，≤ 200 字 |
| reading_raw | TEXT | 模型回复原文，未动 |
| reading_json | TEXT | 解析后的 `{past, present, future, summary, next_step}`；模型离格时 NULL（原文仍在 `reading_raw`） |
| model | TEXT | 例 `deepseek-chat` |
| prompt_version | TEXT | 例 `tarot-v1` —— 换 prompt 必须升版本，打分才可比 |
| rating | INTEGER | 1–5 贴合度，可空，可改 |
| rating_note | TEXT | ≤ 100 字，可空 |
| rated_at | DATETIME | UTC |
| created_at | DATETIME | UTC，抽牌时刻 |
| read_at | DATETIME | UTC，解读时刻；NULL = 抽了没问 |

Index: `(username, created_at)`.

**Managed by:** `Backend/Controller/tarot_db.py`；API 见 `POST /api/tarot/draw`（建行）、`POST /reading`（填解读）、
`POST /readings/<id>/rating`、`GET /readings`。

---

### Table: `tarot_faces` (塔罗升级版牌面)

> Added 2026-12-30. Created at startup by `init_tarot_db()`；只新建这张表，不改旧表、不回填。
> 一行 = 某人赢得的一张墨彩系列牌面。没有行 = 显示经典牌面。发奖规则在 `tarot_controller.py`（`FACE_STREAK_DAYS`）。抽到已有的牌不写这里，写 `tarot_spares`。

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER | PK |
| username | TEXT | 所有者 |
| card_id | TEXT | 牌 id，例 `m17`；图是 `frontend/public/tarot/upgraded/<card_id>.jpg` |
| ref | TEXT | 因为什么得到：`first`（第一次翻牌）、连签当天 `YYYY-MM-DD`（America/Chicago），或 `g<tarot_spares.id>`（好友送的） |
| in_use | BOOLEAN | 用墨彩系列还是经典牌面，默认用墨彩，可在 `/tarot/deck` 和 `/tarot/album` 改 |
| created_at | DATETIME | UTC |

`UNIQUE(username, card_id)`：同一张不会送两次。`UNIQUE(username, ref)`：同一个理由只送一次。发奖和送牌都在 `BEGIN IMMEDIATE` 写锁里，两张表一起看 `ref`，重复请求和并发不会多给。

**Managed by:** `Backend/Controller/tarot_db.py`；API 见 `POST /api/tarot/daily/reveal`（发奖）、`GET /api/tarot/faces`、`PUT /api/tarot/faces/<card_id>`。

---

### Table: `tarot_spares` (多出来的塔罗牌，可以送好友)

> Created at startup by `init_tarot_db()`；新表，`tarot_faces` 不动、不回填。
> 一行 = 一张多出来的牌：连签抽到了已有的牌，或好友送来一张已有的牌。送出后这一行留着，`given_to` 记下给了谁。

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER | PK；送牌时用它指明是哪一张 |
| username | TEXT | 抽到或收到这张的人 |
| card_id | TEXT | 牌 id |
| ref | TEXT | 同 `tarot_faces.ref` |
| created_at | DATETIME | UTC |
| given_to | TEXT | 送给了谁；NULL = 还在手里 |
| given_at | DATETIME | UTC；NULL = 还在手里 |

`UNIQUE(username, ref)`。好友还没有这张牌时，送出会给对方写一行 `tarot_faces`；已经有了就写一行 `tarot_spares`，对方可以再送。

**Managed by:** `Backend/Controller/tarot_db.py`；API 见 `POST /api/tarot/spares/<id>/give`。

---

### Table: `mbti_results` (MBTI 测试结果)

Owned by `mbti_db.py`. One row per finished test; the newest row is the current result, older rows are kept.

| Column | Type | Notes |
|--------|------|-------|
| id | VARCHAR(36) PK | UUID hex |
| username | VARCHAR(100) | Indexed; `idx_mbti_user_taken (username, taken_at)` |
| type | VARCHAR(4) | Four letters only; key for image, card and colour |
| counts_json | TEXT | `scoring` NULL: votes per letter. `likert-v1`: percentages per letter plus `"identity": {"A": 30, "T": 70}` |
| mode | VARCHAR(10) | short / full |
| visibility | VARCHAR(10) | private / friends / public, per row |
| taken_at | DATETIME | Naive UTC |
| identity | VARCHAR(1) NULL | A / T; NULL on two-choice rows, never backfilled |
| scoring | VARCHAR(20) NULL | Question bank version; NULL = old two-choice test |

`identity` and `scoring` were added 2026-12-24 by `init_mbti_db()`: a read-only check first, then `BEGIN IMMEDIATE`, a second check and `ALTER TABLE` only when a column is missing (safe with several workers starting together). They are both set or both NULL. Any analysis of `counts_json` must split on `scoring IS NULL`: votes on old rows, percentages on new ones. A new row takes over the `visibility` of the person's previous one (`friends` for a first result). Details: [mbti.md](mbti.md).

### Table: `ai_usage` (AI 调用记账 —— AI 层私有)

> Added 2026-09-20. Created at startup by `init_ai_db()` (`Backend/Service/ai/usage.py`，自带 engine，
> 故意不 import `market_db` —— 这张表跟着 AI 层走，哪天拆成独立服务它一起搬）。
> **每次调用一行，成功失败都记**。配额只数 `ok=1`（超时不扣次数），但失败也留痕，否则不知道失败率、烧了多少。

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| feature | TEXT | `tarot`… 每个 AI 功能一个名 |
| username | TEXT | 调用者 |
| quota_key | TEXT | 例 `user:zwy:tarot:2026-09-20`（业务日 = America/Chicago） |
| model | TEXT | 实际模型 |
| prompt_version | TEXT | |
| prompt_tokens / completion_tokens | INTEGER | 厂商返回的用量 |
| cost_usd | REAL | 按写入时的单价表估算；单价变了旧行不改 |
| latency_ms | INTEGER | |
| attempts | INTEGER | 1 或 2（自动重试一次） |
| ok | INTEGER | 1 / 0 |
| error_kind | TEXT | `timeout` / `provider` / `rate_limit` / `config` / `parse`；成功为 NULL |
| created_at | DATETIME | UTC |

Indexes: `(quota_key, ok)`（配额计数）、`(feature, created_at)`（全站 24h 上限）。

**Managed by:** `Backend/Service/ai/usage.py`（`UsageStore`）；没有对外 API，管理页读它是 P2。

---

## Cloudflare R2 (Object Storage)

Used to store image files. Accessed via `boto3` (S3-compatible API).

**Bucket:** `horisation-market`
**Config file:** `Key/r2_config.json` (gitignored — never committed)

### Object Key Format
```
listings/<listing_uuid>/<image_uuid>.jpg   ← listing images
avatars/<username>.jpg                     ← user avatars
```

### Flow — Listing Image
```
User uploads image
  → Flask validates (JPEG/PNG, max 5MB, max 3 per listing)
  → r2_manager.upload_image() → R2
  → URL + key stored in listing_images table
  → Browser loads image directly from R2 CDN

User deletes listing
  → market_db.delete_listing() returns r2_keys list
  → r2_manager.delete_image() removes each from R2
  → DB rows deleted via cascade
```

**Managed by:** `Backend/Controller/r2_manager.py`

---

## Notes Storage (`_data/notes/`)

Per-user JSON files, one file per user, git-tracked.

```
_data/notes/
├── horizon_notes.json
└── <username>_notes.json
```

Each file is a JSON array of note objects: `{ id, title, content, created_at, updated_at }`.

**Managed by:** `Backend/Controller/notes_controller.py`

---

## File Layout Summary

```
_data/
├── market.db            ← all structured data (SQLite, gitignored)
└── notes/               ← per-user note JSON files (git tracked)

Key/
├── r2_config.json       ← R2 credentials (gitignored)
└── ai_config.json       ← AI provider + key (gitignored; template: ai_config.example.json at the repo root)

Backend/data/
└── tarot_deck.json      ← 78 cards: id, name, arcana, image filename, Waite 1911 text
                           (git tracked, read-only, loaded once and cached)

frontend/public/tarot/
├── *.jpg                ← 78 Rider–Waite–Smith scans, ~7.6 MB (git tracked, served by Nginx)
├── upgraded/*.jpg       ← upgraded card faces by card id, 78 files, 20 MB (git tracked)
├── silhouette/*.webp    ← the same 78 as grey silhouettes, 0.25 MB (git tracked)
└── thumb/, thumb/upgraded/ ← small WebP copies of both series for /tarot/album, 156 files, 3.1 MB (git tracked)

Cloudflare R2 bucket: horisation-market
├── listings/<id>/<img>.jpg
└── avatars/<username>.jpg
```

---

## Who reads this database

| Reader | How | Writes? |
|--------|-----|---------|
| The Flask app | SQLAlchemy, in-process | Yes — the only writer |
| Admin "Download DB" button | Serves the file | No |
| [Horizon_MCP](https://github.com/HorizonHJY/Horizon_MCP) | `ssh archbay python3 -c '…src.backup(dst)…'` from the Mac mini, then reads the snapshot locally with `mode=ro`. Refuses `user` and `session`. | No — cannot, by construction |

SQLite has one writer. Anything else that wants the data takes a snapshot; it must never
open the live file for writing from another process.

---

## PostgreSQL Migration Path

Change one line in `market_db.py`:

```python
# Current (SQLite)
engine = create_engine(f'sqlite:///{DB_PATH}', echo=False)

# Future (PostgreSQL)
engine = create_engine('postgresql://user:password@host/dbname', echo=False)
```

All models and helpers are ORM-based and require no further changes.

---

## Known Limitations

| Issue | Impact | Fix |
|-------|--------|-----|
| Plaintext passwords | Security risk | bcrypt hashing |
| SQLite single-writer | Concurrent writes may fail under load | Migrate to PostgreSQL |
| No soft delete on users | Deleted user data lost | Add `deleted_at` timestamp |


### Table: `birthdays` (private, Release N+2)

Created idempotently by `birthdays_db.init_birthdays_db()` in `market.db`; no existing table is altered.

| Column | Type | Notes |
|--------|------|-------|
| id | VARCHAR(36) | UUID primary key |
| owner | VARCHAR(100) NOT NULL | Authenticated record owner; `ix_birthdays_owner` |
| name | VARCHAR(80) NOT NULL | Private display name |
| calendar | VARCHAR(5) NOT NULL DEFAULT 'solar' | `solar` or `lunar`; determines anniversary, sorting and export |
| solar_month / solar_day | INTEGER NULL | Required for solar mode; derived if a lunar birth year is known |
| solar_year | INTEGER NULL | Actual Gregorian birth year when known |
| lunar_month / lunar_day | INTEGER NULL | Required for lunar mode; derived when a full solar birth date is known |
| lunar_leap | INTEGER NOT NULL DEFAULT 0 | Birth was in a leap lunar month |
| note | VARCHAR(200) NULL | Private note |
| linked_username | VARCHAR(100) NULL | Optional friend link only, never reads Profile birthday |
| created_at / updated_at | DATETIME NOT NULL | UTC timestamps |

Application validation enforces the calendar branches. A missing birth year leaves the opposite-calendar fields NULL. For a known lunar birth year, strict validation rejects an absent leap month or day; anniversary conversion alone falls back to the regular month / day 29. The API accepts `lunar_year` (not stored) in lunar mode and returns it derived from the stored full Gregorian birth date; compatibility `solar_year` input in lunar mode is the entered lunar birth year. Persisted `solar_year` always describes the Gregorian date, including lunar twelfth-month births that fall in the following Gregorian year.

All queries and writes filter by authenticated owner, with cross-owner IDs returning 404. No public endpoints, no Profile birthday import, and no persistent next-occurrence cache. Reads recompute `next_date`, `days_until`, age and both labels against America/Chicago today; labels describe the same next occurrence. Solar records without a birth year omit the lunar label.

`/api/birthdays/<id>.ics` and `/api/birthdays.ics` (`/api/birthdays/.ics` alias) download private, no-store UTF-8 calendars. Solar events repeat yearly (Feb 29 is exported as Feb 28 with a note); lunar events expand the next ten lunar years without RRULE. Every event has prior-day 09:00 and same-day 09:00 display alarms relative to local all-day midnight. `/api/birthdays/lunar-year/<year>` returns only leap-month metadata for the year-aware form. The private birthday data never enters that metadata response.

Lunar UIDs include both Gregorian and lunar years: two lunar twelfth-month anniversaries can fall in the same Gregorian year. Including the lunar year keeps UIDs unique and stable across rolling re-imports.
