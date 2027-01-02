# Groups v2 backend (P1)

## Compatibility and decisions

- New groups default to `visibility=public`, `join_policy=request`; the additive migration backfills existing v1 rows to `private`/`invite` exactly once. Both ORM and SQL defaults match for new rows. Existing membership/chat rows survive.
- `category` is nullable free text, not a product-category slug or an enum. Omission is allowed for old name-only create clients. When supplied, trim, strip HTML/control characters, reject URL-like strings, and require 1–40 characters. Raw category input is capped at 1024 characters before parsing/regex work; creation and settings sanitize exactly once. Display spelling is preserved. Public category suggestions/facets deduplicate with Unicode `casefold()`.
- Limits count **active owned groups** (maximum five), including private ones; archiving frees a slot. `max_members` includes the owner, is nullable (unlimited), and cannot be lowered below current membership.
- SQLite read/check/write transactions use `BEGIN IMMEDIATE` across workers. Joining, owner invitations, approval and settings share the same capacity checks. Admission resolves any pending request and inserts a system message atomically. Declined applicants must wait 24 hours (HTTP 429); withdrawal has no cooldown.
- Private groups return 404 to nonmembers on preview/detail/chat/join. Changing a public group to private does not discard requests already submitted; the owner can still decide them.
- Archived groups disappear from ordinary read/write routes and My groups; administrators can still list them. Owner hard-delete remains for active groups, cascading requests, members and messages, with best-effort cover-object cleanup. Archiving is retention, not deletion: archived history and cover objects remain stored, with no purge/unarchive API in P1.

## API contract

All routes below are relative to `/api/groups`, require login, and retain `{ok: ...}` envelopes. Errors use `{ok: false, error: ...}`. The v1 routes remain available.

- `POST /`: name plus optional `description`, `recruit`, `category`, `visibility`, `join_policy`, `max_members`; returns `{group}` (201).
- `GET /`: `{groups}` with card fields, `member_count`, `my_status`, and owner-only `pending_requests`.
- `GET /lobby?category=&q=&page=1`: public, nonarchived cards; `{groups, categories, page, page_size: 20, total}`. Search (`q`, maximum 200 characters) covers name, description, recruit and category. Categories are suggestions across the visible lobby, independent of active filters.
- `GET /categories`: `{categories: [string, ...]}`, the same public suggestions.
- `GET /:gid/preview`: `{group}`. `my_status` priority: member, pending, full, none. `join_policy` distinguishes invite-only cards from joinable cards.
- `PUT /:gid`: owner-only partial settings; the same fields as create. `description` ≤500, `recruit` ≤200, name 1–50. Empty description/recruit clears them; `max_members: null` removes capacity.
- `POST /:gid/cover`: owner-only multipart field `cover`; JPEG/PNG ≤5 MB, shared marketplace validation; R2 prefix `groups`. `DELETE` clears it. Replacement stores the new key before best-effort cleanup of the old object. Failed DB replacement cleans up the newly uploaded object.
- `POST /:gid/join`: optional `{message}` ≤200. Open groups admit directly; request groups create pending; invite-only returns 403, full/duplicate returns 409. Someone the owner invited is admitted whatever the visibility or policy (`POST /:gid/invites`, see `groups.md`). Returns `{my_status, request?}`. Already-member calls are idempotent.
- `DELETE /:gid/join`: withdraw caller's pending request, returning `{my_status: "none"}`.
- `GET /:gid/requests`: owner-only `{requests}` pending list, including `display_name` and `avatar_url`.
- `POST /:gid/requests/:rid`: owner-only `{action: "accept" | "decline"}`, returns `{request}`. Accepted requests emit a persisted `kind=system` join message. Requests cannot be decided under another group's ID.
- `GET /:gid/messages?after=:message_id`: member-only creation cursor, ordered by `(created_at, id)`; cursor must belong to this group. No cursor returns complete history. Messages include `kind`, `deleted_at`, `reply_to` (`{id, sender, sender_display, content}` or null; sender and content are null when the quoted message is deleted or its sender is hidden from you) and `reactions` (`[{username, emoji}]`).
- `POST /:gid/messages`: `{content, reply_to?}`; `reply_to` is a text message of this group, otherwise 404. The person replied to gets a push that says so when they are offline, and `replied_to_me` on the group in `GET /` until they open it.
- `PUT /:gid/messages/:mid/reaction`: member-only `{emoji: <id> | null}`, ids in `frontend/src/lib/reactions.json`, or a character in `moreReactions.json` beside it (the + in the menu); the server reads both; one per person per message.
- `DELETE /:gid/messages/:mid`: sender (current member), owner or admin. System messages may only be deleted by owner/admin. Soft-deleted rows remain stored; returned content is blank. Members get the `group_message` nudge, so an open chat shows the recall at once.
- `POST /:gid/archive`: owner archive.
- `GET /admin/groups`: admin-only paginated management list, including private and archived groups.
- `POST /admin/groups/:gid/archive`: admin-only archive.

- `POST /:gid/read`: member-only, marks the group read. Unread counts leave out your own messages, system lines, deleted messages and anyone you hid; they come as `unread.by_group` in `/api/friends/notifications`, which also carries `group_requests` (pending requests for the groups you own).

Notifications use the existing `user_<username>` Socket.IO rooms: `group_join_request` to the owner and `group_join_request_resolved` to the applicant. A new message sends `group_message` `{group_id}` to every other member as a nudge to refetch. Delivery is best effort after DB commit.

## Verification and known limits

- `/opt/homebrew/bin/python3.11 -m pytest tests/test_groups_v2.py -q`: **31 passed**. Isolated database/API tests cover policies, migration/idempotence, Unicode category deduplication/sanitization, authorization, cooldown, capacity races, request races, pagination, cover lifecycle/failed DB cleanup, archive and soft delete.
- `py_compile` passed for all 68 backend modules and the new test module (69 files).
- Full-suite verification uses Python 3.11 and a temporary SQLite user DB before collection (the default system Python 3.9 cannot import some existing modules). With the same isolated bootstrap, base `5e9d533` has **21 failures / 114 passes / 76 subtests passed**; this branch has **the same 21 failures / 145 passes / 76 subtests passed**. The failure IDs match exactly (pet, profile settings, travel/bill and zodiac profile); no new full-suite failures. These pre-existing failures are outside this change.
- Lobby facets/filtering use Python Unicode casefold over visible rows. This fits the small community; move to an indexed normalized category field if volume grows.
- `after` is a creation cursor, not a change feed: refresh full history to reconcile deletions of earlier messages until P3 delete events are added.
- Live R2 and Socket.IO delivery were not exercised against production. Cover object deletion remains best effort, matching existing upload conventions.

## Review and deferred items

- Author: Codex (GPT-6); independent reviewer: Claude Sonnet 5.5, read-only CLI review. Final code verdict: no open P1/P2 after fixes; archive retention is documented below as deferred policy.
- Fixed the P2 unbounded category-regex input: limit raw size before decoding or regex matching; regression tests assert the regex is never called for a 1 MB payload on create/settings/lobby. Also removed double sanitization on creation.
- Deferred P2: archive retention/purge policy. Archives deliberately retain messages, memberships, requests and cover objects. Only active groups expose owner hard-delete; a purge or unarchive workflow requires a separate product decision.
- SQLite serialization is the supported concurrency guarantee; a database migration to another backend requires reassessing owner-count and pending-request uniqueness.
