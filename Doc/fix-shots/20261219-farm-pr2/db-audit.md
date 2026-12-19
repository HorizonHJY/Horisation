# SQLite audit report

## Summary

- Path: `/private/tmp/hz-farm-pr2/Doc/fix-shots/20261219-farm-pr2/synthetic-farm-pr2.db`
- Size: 155648 bytes
- WAL sidecar: 0 bytes
- SHM sidecar: 32768 bytes
- SQLite version: 3.54.1
- page_size: 4096
- page_count: 38
- freelist_count: 0
- journal_mode: wal
- foreign_keys: 0
- busy_timeout: 5000
- user_version: 0
- quick_check: ok

## Flags

- Tables without a primary key: none
- Foreign-key columns without a covering index: none
- Large tables (>100k rows): none
- Empty tables: blocks, xp_events
- Duplicate index definitions: none

## Top 10 tables by row count

| Table | Rows |
|---|---:|
| `farm_daily_prices` | 12 |
| `farm_coin_ledger` | 7 |
| `farm_crop_unlocks` | 6 |
| `farm_plots` | 6 |
| `farm_warehouse` | 3 |
| `farm_log` | 2 |
| `user` | 2 |
| `farm_coins` | 1 |
| `farm_items` | 1 |
| `farm_steals` | 1 |

## Tables

### `blocks` (0 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `blocker` | VARCHAR(100) | Y |  |  |
| 2 | `blocked` | VARCHAR(100) | Y |  |  |
| 3 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_blocks_blocked` |  | `blocked` |
| `sqlite_autoindex_blocks_1` | Y | `blocker`, `blocked` |

Foreign keys: none

### `farm_coin_ledger` (7 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `owner` | VARCHAR(100) | Y |  |  |
| 2 | `delta` | INTEGER | Y |  |  |
| 3 | `kind` | VARCHAR(16) | Y |  |  |
| 4 | `ref` | VARCHAR(64) |  |  |  |
| 5 | `balance_after` | INTEGER | Y |  |  |
| 6 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_farm_ledger_owner` |  | `owner`, `created_at` |

Foreign keys: none

### `farm_coins` (1 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `owner` | VARCHAR(100) | Y |  | 1 |
| 1 | `balance` | INTEGER | Y | '0' |  |
| 2 | `updated_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_farm_coins_1` | Y | `owner` |

Foreign keys: none

### `farm_crop_unlocks` (6 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `owner` | VARCHAR(100) | Y |  | 1 |
| 1 | `crop` | VARCHAR(16) | Y |  | 2 |
| 2 | `source` | VARCHAR(8) | Y |  |  |
| 3 | `free_seeds` | INTEGER | Y | '0' |  |
| 4 | `unlocked_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_farm_crop_unlocks_1` | Y | `owner`, `crop` |

Foreign keys: none

### `farm_daily_prices` (12 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `day` | VARCHAR(10) | Y |  | 1 |
| 1 | `crop` | VARCHAR(16) | Y |  | 2 |
| 2 | `price` | INTEGER | Y |  |  |
| 3 | `is_hot` | INTEGER | Y | '0' |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_farm_daily_prices_1` | Y | `day`, `crop` |

Foreign keys: none

### `farm_items` (1 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `owner` | VARCHAR(100) | Y |  | 1 |
| 1 | `item_type` | VARCHAR(16) | Y |  | 2 |
| 2 | `quantity` | INTEGER | Y | '0' |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_farm_items_1` | Y | `owner`, `item_type` |

Foreign keys: none

### `farm_log` (2 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `owner` | VARCHAR(100) | Y |  |  |
| 2 | `actor` | VARCHAR(100) | Y |  |  |
| 3 | `kind` | VARCHAR(16) | Y |  |  |
| 4 | `slot` | INTEGER |  |  |  |
| 5 | `crop` | VARCHAR(16) |  |  |  |
| 6 | `amount` | INTEGER | Y | '0' |  |
| 7 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_farm_log_owner` |  | `owner`, `created_at` |

Foreign keys: none

### `farm_plots` (6 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `owner` | VARCHAR(100) | Y |  | 1 |
| 1 | `slot` | INTEGER | Y |  | 2 |
| 2 | `crop` | VARCHAR(16) |  |  |  |
| 3 | `planted_at` | DATETIME |  |  |  |
| 4 | `ready_at` | DATETIME |  |  |  |
| 5 | `wither_at` | DATETIME |  |  |  |
| 6 | `yield_total` | INTEGER | Y | '0' |  |
| 7 | `yield_left` | INTEGER | Y | '0' |  |
| 8 | `crop_seq` | INTEGER | Y | '0' |  |
| 9 | `fertilizer_used` | INTEGER | Y | '0' |  |
| 10 | `fruits_taken` | INTEGER | Y | '0' |  |
| 11 | `next_fruit_at` | DATETIME |  |  |  |
| 12 | `notified_ready_seq` | INTEGER | Y | '0' |  |
| 13 | `updated_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_farm_plots_ready` |  | `ready_at` |
| `sqlite_autoindex_farm_plots_1` | Y | `owner`, `slot` |

Foreign keys: none

### `farm_steals` (1 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `thief` | VARCHAR(100) | Y |  |  |
| 2 | `owner` | VARCHAR(100) | Y |  |  |
| 3 | `slot` | INTEGER | Y |  |  |
| 4 | `crop_seq` | INTEGER | Y |  |  |
| 5 | `crop` | VARCHAR(16) | Y |  |  |
| 6 | `amount` | INTEGER | Y | '1' |  |
| 7 | `day` | VARCHAR(10) | Y |  |  |
| 8 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `uq_farm_steal` | Y | `thief`, `owner`, `slot`, `crop_seq` |
| `ix_farm_steals_thief_day` |  | `thief`, `day` |

Foreign keys: none

### `farm_warehouse` (3 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `owner` | VARCHAR(100) | Y |  | 1 |
| 1 | `crop` | VARCHAR(16) | Y |  | 2 |
| 2 | `quantity` | INTEGER | Y | '0' |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_farm_warehouse_1` | Y | `owner`, `crop` |

Foreign keys: none

### `friendships` (1 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | VARCHAR(36) | Y |  | 1 |
| 1 | `user_a` | VARCHAR(100) | Y |  |  |
| 2 | `user_b` | VARCHAR(100) | Y |  |  |
| 3 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_friendships_user_b` |  | `user_b` |
| `ix_friendships_user_a` |  | `user_a` |
| `sqlite_autoindex_friendships_1` | Y | `id` |

Foreign keys: none

### `user` (2 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `username` | VARCHAR(100) | Y |  |  |
| 2 | `password` | VARCHAR(255) | Y |  |  |
| 3 | `role` | VARCHAR(50) | Y |  |  |
| 4 | `email` | VARCHAR(200) |  |  |  |
| 5 | `lang` | VARCHAR(2) | Y | '' |  |
| 6 | `display_name` | VARCHAR(100) |  |  |  |
| 7 | `is_active` | BOOLEAN |  |  |  |
| 8 | `avatar_url` | VARCHAR(500) |  |  |  |
| 9 | `contact_info` | TEXT |  |  |  |
| 10 | `contact_hidden` | BOOLEAN |  |  |  |
| 11 | `contact_visibility` | VARCHAR(16) | Y | 'private' |  |
| 12 | `address2` | VARCHAR(200) | Y | '' |  |
| 13 | `wechat` | VARCHAR(200) |  |  |  |
| 14 | `phone` | VARCHAR(50) |  |  |  |
| 15 | `address` | TEXT |  |  |  |
| 16 | `postal_code` | VARCHAR(20) |  |  |  |
| 17 | `fx_qualified` | BOOLEAN | Y |  |  |
| 18 | `bio` | VARCHAR(160) | Y |  |  |
| 19 | `gender` | VARCHAR(20) | Y | '' |  |
| 20 | `birthday` | DATE |  |  |  |
| 21 | `zodiac_visible` | BOOLEAN | Y | '1' |  |
| 22 | `created_at` | DATETIME |  |  |  |
| 23 | `last_seen_at` | DATETIME |  |  |  |
| 24 | `deleted_at` | DATETIME |  |  |  |
| 25 | `terms_accepted_at` | DATETIME |  |  |  |
| 26 | `ai_consent_at` | DATETIME |  |  |  |
| 27 | `suspended_until` | DATETIME |  |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_user_username` | Y | `username` |

Foreign keys: none

### `user_xp` (1 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `username` | VARCHAR(100) | Y |  | 1 |
| 1 | `xp` | INTEGER | Y |  |  |
| 2 | `updated_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `sqlite_autoindex_user_xp_1` | Y | `username` |

Foreign keys: none

### `xp_events` (0 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | INTEGER | Y |  | 1 |
| 1 | `username` | VARCHAR(100) | Y |  |  |
| 2 | `kind` | VARCHAR(32) | Y |  |  |
| 3 | `ref` | VARCHAR(64) | Y |  |  |
| 4 | `delta` | INTEGER | Y |  |  |
| 5 | `created_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_xp_events_username` |  | `username` |
| `sqlite_autoindex_xp_events_1` | Y | `username`, `kind`, `ref` |

Foreign keys: none
