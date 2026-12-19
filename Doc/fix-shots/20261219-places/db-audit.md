# SQLite audit report

## Summary

- Path: `/tmp/hz-places-audit.sqlite`
- Size: 16384 bytes
- SQLite version: 3.54.1
- page_size: 4096
- page_count: 4
- freelist_count: 0
- journal_mode: delete
- foreign_keys: 0
- busy_timeout: 5000
- user_version: 0
- quick_check: ok

## Flags

- Tables without a primary key: none
- Foreign-key columns without a covering index: none
- Large tables (>100k rows): none
- Empty tables: none
- Duplicate index definitions: none

## Top 1 tables by row count

| Table | Rows |
|---|---:|
| `places` | 3 |

## Tables

### `places` (3 rows)

Columns:

| # | Name | Type | NotNull | Default | PK |
|---:|---|---|:---:|---|:---:|
| 0 | `id` | VARCHAR(36) | Y |  | 1 |
| 1 | `category` | VARCHAR(20) | Y |  |  |
| 2 | `cuisine` | VARCHAR(20) |  |  |  |
| 3 | `title` | VARCHAR(80) | Y |  |  |
| 4 | `subtitle` | VARCHAR(80) | Y |  |  |
| 5 | `summary` | VARCHAR(200) | Y |  |  |
| 6 | `body` | TEXT | Y |  |  |
| 7 | `cover_url` | TEXT |  |  |  |
| 8 | `cover_key` | TEXT |  |  |  |
| 9 | `link_url` | VARCHAR(500) | Y |  |  |
| 10 | `address` | VARCHAR(200) | Y |  |  |
| 11 | `price_level` | INTEGER |  |  |  |
| 12 | `rating` | FLOAT |  |  |  |
| 13 | `distance_km` | FLOAT |  |  |  |
| 14 | `duration_min` | INTEGER |  |  |  |
| 15 | `difficulty` | VARCHAR(10) |  |  |  |
| 16 | `sort_order` | INTEGER | Y | '0' |  |
| 17 | `published` | INTEGER | Y | '1' |  |
| 18 | `created_by` | VARCHAR(100) | Y |  |  |
| 19 | `created_at` | DATETIME | Y |  |  |
| 20 | `updated_at` | DATETIME | Y |  |  |

Indexes:

| Name | Unique | Columns |
|---|:---:|---|
| `ix_places_category_sort` |  | `category`, `sort_order` |
| `sqlite_autoindex_places_1` | Y | `id` |

Foreign keys: none

## EXPLAIN QUERY PLAN

```sql
SELECT * FROM places WHERE published = 1 ORDER BY sort_order ASC, created_at DESC
```

| id | parent | detail |
|---:|---:|---|
| 3 | 0 | SCAN places |
| 33 | 0 | USE TEMP B-TREE FOR ORDER BY |
