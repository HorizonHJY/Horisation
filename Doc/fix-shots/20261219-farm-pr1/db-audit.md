# SQLite audit report

## Summary

- Path: `.trash/farm-pr1-generated/farm-pr1-review.db`
- Size: 118784 bytes
- WAL sidecar: 0 bytes
- SHM sidecar: 32768 bytes
- SQLite version: 3.54.1
- page_size: 4096
- page_count: 29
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
- Empty tables: farm_log, farm_steals, user_xp, xp_events
- Duplicate index definitions: none

## Top 10 tables by row count

| Table | Rows |
|---|---:|
| `farm_daily_prices` | 12 |
| `farm_plots` | 7 |
| `farm_coin_ledger` | 4 |
| `farm_coins` | 1 |
| `farm_crop_unlocks` | 1 |
| `farm_items` | 1 |
| `farm_warehouse` | 1 |
| `farm_log` | 0 |
| `farm_steals` | 0 |
| `user_xp` | 0 |

## Tables

### `farm_coin_ledger` (4 rows)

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

### `farm_crop_unlocks` (1 rows)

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

### `farm_log` (0 rows)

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

### `farm_plots` (7 rows)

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

### `farm_steals` (0 rows)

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
| `ix_farm_steals_thief_day` |  | `thief`, `day` |
| `uq_farm_steal` | Y | `thief`, `owner`, `slot`, `crop_seq` |

Foreign keys: none

### `farm_warehouse` (1 rows)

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

### `user_xp` (0 rows)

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
