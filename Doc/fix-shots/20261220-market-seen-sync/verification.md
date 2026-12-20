# Market new-listing badge: cross-device sync

Date: 2026-12-20. Author: Codex. Branch: `fix/market-seen-sync`, base `abfccc9` (1.0.70).
Scope: item 3 only. No anonymous board posts, announcements, release bump, push, merge or deployment.

## Root cause and implementation

The old watermark lived in each browser's localStorage, and incoming listings
on `/market` never advanced it. A per-user/per-surface server watermark now
anchors first contact at server now. Atomic SQLite conflict handling preserves
the original mark on ensure and `MAX(stored, now)` on touch. GET ignores legacy
`since`; POST persists first and best-effort emits only to the current user's
room. Deleting a user removes all their surfaces in the same transaction.

NotificationsProvider removes the legacy key once, reads the shared snapshot,
POSTs on entry and incoming listings while on Market, handles remote clearing,
and refreshes on reconnect. `Market.jsx` and `Sidebar.jsx` are unchanged.
Own listings, moderation exclusions and guest login requirements are unchanged.
The no-migration trade-off can drop the pre-deploy dot once, never any listings.

## Checks

- `python3.11 -m pytest tests -q -p no:cacheprovider`: **1068 passed +155 subtests**, including 15 new cases; see [pytest.txt](pytest.txt).
- `npm test`: **165/165**, i18n shadow check clean; see [npm-test.txt](npm-test.txt).
- `npm run build`: **PASS**; existing >500 kB chunk advisory only; see [build.txt](build.txt).
- `node tests/market-dot-sync-check.mjs`: **4/4** (390/1440 × light/dark), [report.json](report.json), [browser-check.txt](browser-check.txt).
  - Visible sidebar badge starts at 2; cleanup removes the stale localStorage key.
  - Snapshots send no query string; remote `market_seen` clears without POSTing back.
  - Reconnect restores the server count; navigating to Market POSTs seen.
  - Incoming listing while on Market POSTs once without raising the badge; own listing is ignored.
  - Non-empty root, no pageerror/console/network resource errors; badge text contrast **5.44:1**.
  - Eight screenshots: `badge-{390,1440}-{light,dark}.png` and `market-{390,1440}-{light,dark}.png`.
- Complete route DOM smoke: **74/74 PASS, 1 existing skip** (`/places/:placeId` lacks a harness parameter sample), 390/1440, zero pageerror/console errors; see [route-smoke.txt](route-smoke.txt). Generated legacy-route screenshots were restored; the eight focused screenshots above are the retained evidence.
- `git diff --check`: **PASS**.

Browser commands use the existing route-smoke/fake-socket-io harness, installed
Playwright Core and local full Google Chrome, with separate local Vite ports.
The new browser check stays standalone (as allowed by the plan); it is not
added to `test:gates` on its first evidence run. No dependencies were added.

## Read-only database evidence

Synthetic snapshot only, generated 2026-12-20 21:11:17 UTC: **483,328 bytes**,
33 tables; `user=2`, `listings=1`, `user_seen_marks=2`. Not a production snapshot.
Audit: [db-audit.json](db-audit.json), [db-audit.txt](db-audit.txt),
[db-delete-lookup-audit.json](db-delete-lookup-audit.json). `quick_check = ok`.

Exact user/surface lookup and the username-only deletion lookup both use
`sqlite_autoindex_user_seen_marks_1`; no redundant index was added. The new
backend suite tests additive table creation twice with existing data retained,
insert-conflict handling, monotonicity under a backwards clock, user/surface
isolation, deletion cleanup, naive stored timestamps, socket failure and
unchanged moderation exclusions.

Before production startup, take a consistent SQLite backup through the backup
API. Rollback retains the additive table; it drops or rewrites no existing data.
The local snapshot is retained as `hz-market-seen-audit-snapshot.sqlite` in the
system temporary directory for the parent's independent database review.

## Review gate and handoff

**Unreviewed — author Codex.** Both requested review launches were rejected by
the subagent tool policy: `agentId is not allowed for sessions_spawn (allowed:
implementer)`. The requested Fable 5.1 dedicated visible `code-reviewer` and
Opus `database-reviewer` never started; there is no independent verdict or
confirmed P1 finding. This is a tool-policy blocker, not an automatic approval
review rejection and not a PASS.

The workspace gate says: “If the Fable review cannot run for any reason … stop
at a branch commit: do not merge, do not push.” Accordingly this delivery stops
at the local branch commit. The parent must obtain Fable 5.1 code review and a
database-reviewer verdict before consolidation. No production or iPhone/PWA
verification is claimed.

## Plan deviations

- `release.json` intentionally unchanged per the task's explicit override of §1.7.
- Added guest/auth, moderation, socket-failure, surface-isolation and additive
  migration/idempotency tests alongside the required regression cases.
- `ensure_seen_mark` checks for an existing row before the atomic insert to
  avoid a SQLite write on every already-initialized snapshot; the conflict
  clause still resolves a concurrent first contact safely.
- Independent reviews remain blocked as described above; no scope expansion.

## Modern Web Guidance

I searched notification state synchronization and WebSocket state
synchronization. No returned guide covered this server watermark/socket badge
logic; no unrelated guide or browser API modernization was applied. The
Ponytail skill informed reuse of the existing API wrapper and smoke harness.
