# Site announcements

Horizon curates plain-text notices in **System → Announcements** (`/admin/system#notices`). At least one
Chinese/English title and one body are required; each reader sees their language,
falling back to the other. Line breaks are preserved; HTML and Markdown are never
rendered. Guests can read the Home card, but receive no banner or read state.

## Visibility and reading

A notice is visible exactly when `status = 'active' AND starts_at <= now AND
(ends_at IS NULL OR ends_at > now)`, using server UTC. Expiry is a read-time
filter: GETs do not change announcement status or `updated_at`. The member feed
returns the newest ten visible rows, with a count of **all** visible unread rows.
The admin list includes every row, active first, with computed `visible` and
visible/scheduled/expired/archived UI chips.

The signed-in banner appears above the push-permission prompt on every page and
shows only the newest unread row. **More** opens the existing accessible Modal,
with the full plain text and optional internal link. **Dismiss** optimistically
clears every currently unread notice, then advances the server watermark.
Opening a Home `<details>` row or the Modal does **not** mark anything seen.
The Home card remains available after dismissal, and disappears when empty.

`market_db.user_seen_marks(username, surface='announcements')` is the only read
state. First contact anchors at server **now**, so old announcements are not
unread for a new member. Unread means **visible and `created_at > seen_at`**.
Editing never re-notifies people who dismissed the notice; archive and re-create
it to notify again. API-only scheduled rows keep this creation-time rule: a dismiss
between creation and activation also clears the future notice; activation does not
create a new unread event. One watermark means Dismiss also clears other unread rows.
The existing monotonic upsert protects against backward clock movement and races;
user deletion already removes all that user's surface marks.

A shared frontend provider refreshes the banner and Home card together on mount,
`announcement_new`, `announcement_archived`, reconnect and foreground visibility.
`announcements_seen {seen_at}` clears eligible unread rows on the user's other
devices. An older pending GET is invalidated on dismiss/seen so it cannot restore
an obsolete unread snapshot. A successful seen response reapplies its server
watermark, clearing any refresh that finished while the POST was pending, without
requiring a socket echo. Failed dismiss POSTs refetch the authoritative state.

## Storage

`Backend/Controller/announcement_db.py` owns an engine and Session on shared
`_data/market.db`, like polls. `init_announcement_db()` runs immediately after
`init_poll_db()`; additive, idempotent `create_all` creates only the new table and
`ix_announcements_status_starts(status, starts_at)`.

| Field | Storage / rule |
| --- | --- |
| id | VARCHAR(36), UUID primary key |
| title_zh, title_en | VARCHAR(120), NOT NULL, default empty; at least one nonblank |
| body_zh, body_en | TEXT, NOT NULL, default empty; max 1000 each, at least one nonblank |
| tone | VARCHAR(16), NOT NULL, default `info`; `info` or `warning` |
| link | nullable VARCHAR(200), same-origin path only |
| status | VARCHAR(16), NOT NULL, default `active`; `active` or `archived` |
| starts_at | NOT NULL DATETIME, default server now |
| ends_at | nullable DATETIME, null means until archived |
| created_by | VARCHAR(64), NOT NULL, session username; never serialized |
| created_at, updated_at | NOT NULL DATETIME, naive UTC; emitted ISO timestamps include `Z` |

Take a consistent SQLite backup before first production startup, using the usual
deployment backup procedure. Rollback rolls code back and leaves the additive
table/marks intact; no existing tables are rebuilt or altered. Local audit
artifacts are synthetic, **not a production capacity or backup check**. The
visibility query uses the requested status/starts index and a temporary sort on
created time; reassess indexing/retention if the Horizon-curated history grows
large. No scheduler, Web Push, per-announcement dismiss or new dependency.

## API

All failures are `{ok:false, code, error}`; length errors also carry `params.max`.
Member rows contain `id, title_zh, title_en, body_zh, body_en, tone, link,
created_at, ends_at, unread` and never the creator's username.

| Method | Path | Access / result |
| --- | --- | --- |
| GET | `/api/announcements` | Optional login; `{ok, announcements, unread_count, seen_at}`. Guests: unread false, count 0, seen_at null |
| POST | `/api/announcements/seen` | Login; `{ok, seen_at}`; emits `announcements_seen {seen_at}` only to `user_<me>` |
| GET | `/api/admin/announcements` | Horizon; all rows including `status, starts_at, updated_at, visible` |
| POST | `/api/admin/announcements` | Horizon; 201 `{ok, announcement}`; broadcasts `announcement_new {id}` |
| PUT | `/api/admin/announcements/<id>` | Horizon; partial update, `{ok, announcement}`; no socket event |
| POST | `/api/admin/announcements/<id>/archive` | Horizon; sets archived; broadcasts `announcement_archived {id}` |
| DELETE | `/api/admin/announcements/<id>` | Horizon; hard delete; broadcasts `announcement_archived {id}` |

Create/PUT accept the bilingual content fields, `tone`, `link`, optional
`duration_hours`, and API-only ISO `starts_at` (zoned values normalize to UTC;
naive values are UTC). Unknown fields do not change status/creator/timestamps.
The form publishes **now only**, reusing poll duration choices plus no end/30 days.
`duration_hours` must be a numeric whole number 1–720; omitted/empty/null on create
means no end. On PUT an omitted duration preserves the current end; explicit null
clears it, and a number sets `ends_at = starts_at + hours` using the effective start.
Moving `starts_at` at or beyond a retained end is rejected with `DURATION_INVALID`;
send an explicit duration or null with that change. Invalid/range-overflowing API
start times also use `DURATION_INVALID` (the current UI exposes only duration).
Editing starts with “Keep current end time” so text edits do not reset expiry.
Links must start with one slash; absolute URLs, protocol-relative paths,
backslashes, whitespace/controls and their percent-encoded variants are rejected.

| Code | HTTP | Meaning |
| --- | --- | --- |
| ANNOUNCEMENT_NOT_FOUND | 404 | Unknown id |
| TITLE_REQUIRED / BODY_REQUIRED | 400 | Missing or nontext content |
| TITLE_TOO_LONG / BODY_TOO_LONG | 400 | Per-language limit exceeded |
| TONE_INVALID | 400 | Not info/warning |
| LINK_INVALID | 400 | Not a valid internal path, or over 200 characters |
| DURATION_INVALID | 400 | Invalid duration or API start time |
| HORIZON_REQUIRED | 403 | Signed-in non-Horizon role |
| LOGIN_REQUIRED / INVALID_SESSION | 401 | Protected operation without a valid session |

## Verification

Backend: `python3.11 -m pytest tests/test_announcements.py -q` (isolated temporary
SQLite; RBAC, validation, visibility, read-state isolation, broadcasts and schema).
Frontend: `npm test`, `npm run build`, `node tests/route-smoke.mjs`, and
`node tests/announcements-ui-check.mjs` (existing Playwright installation required).
Browser acceptance covers 390/1440 × en/zh × light/dark, both tones, interactions,
plain text, fallback and contrast. Evidence: [verification](fix-shots/20261220-announcements/verification.md).
