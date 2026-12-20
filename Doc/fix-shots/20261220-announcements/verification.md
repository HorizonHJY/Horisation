# Site announcements — local verification, 2026-12-20

Author: Codex. Base: `ee14db7`; branch: `feat/announcements`.
Local implementation only; no push, deployment or release version change.

## Automated results

| Check | Result | Evidence |
| --- | --- | --- |
| Announcement API | 173 passed | [targeted](backend-announcements.log) |
| Full backend | 1,268 passed + 155 subtests passed | [full](backend-full.log) |
| Unchanged backend baseline | 1,095 passed + 155 subtests passed | [baseline](backend-baseline.log) |
| Frontend units + i18n | 165 passed; shadow scanner clean | [unit](frontend-unit.log) |
| Production build | Passed; existing chunk-size warning | [build](frontend-build.log) |
| Route DOM smoke | 74/74 passed; one pre-existing parameterized Places route skipped | [routes](route-smoke.log) |
| Announcements browser matrix | 24/24 passed; 184 checkpoints; 96 screenshots; zero browser errors | [report](report.json), [run](browser-matrix.log) |

The brief expected a 1,099-test backend baseline, but this unchanged checkout
contains 1,095. The initial 152 announcement tests produced 1,247; 21 follow-up
regressions produce the final 1,268. No baseline tests were removed or skipped.

The browser matrix covers 390/1440 × en/zh × light/dark for member, Horizon and
guest; info/warning; one-row banner; More modal with plain text/internal link;
optimistic Dismiss; a refresh racing the seen POST with no socket echo; socket
new/archive/seen; reconnect/foreground refresh; empty/nonempty Home; bilingual
fallback; and System create/edit/archive/delete/confirmation. Lowest measured
text/button contrast: **7.81:1**. The screenshot manifest equals the 96 PNGs on disk.

Backend regressions include RBAC on every admin operation, server-only watermark,
user/device isolation, scheduled/expired/archived visibility, no write on read,
safe links, text/duration bounds, UTC normalization overflow, end-time overflow,
non-finite duration values, PUT keep/clear/recompute expiry, and invalid reschedule
rejection with no partial mutation. The scheduled creation-time unread policy is
explicitly tested and documented rather than changed.

## Read-only database review

Reviewer: **Fable 5.1**. Initial verdict: **PASS WITH P2**, no P1.
Synthetic local snapshot only: 499,712 bytes, 34 tables, quick_check `ok`,
busy_timeout 5000; announcements=1, users=0, seen marks=0, other tables empty.
Snapshot SHA256: `5c1cd9dd3bfd885de673a66176e1a98b22e835cea09c2cba8b0956527b50614b`.
The two synthetic SQLite files were moved outside the checkout and are not staged.
Audit metadata: [database-audit.json](database-audit.json).
Plan: [database-query-plan.json](database-query-plan.json).

- Additive create_all only; repeat initialization leaves existing schema/data
  intact. Fresh table includes ix_announcements_status_starts.
- Visibility/count select the status/starts index. Newest-first listing needs a
  temporary sort; admin all-rows list is intentionally unbounded for curated data.
- Seen lookup uses the composite primary key; first-contact insert is conflict-safe.
  Writes are short transactions; socket emits occur after commit. Reads never
  modify announcement timestamps/status; guest reads never create seen rows.
- P2 invalid retained end after reschedule: fixed by rejecting end <= start;
  added exact-boundary/later and explicit-duration regression tests.
- P2 untracked audit DBs: moved outside checkout. Explicit staging only.
- The audit tool's conservative opcode guard rejected a SELECT using a temporary
  ORDER BY B-tree (`Delete` opcode). Metadata used the tool without --explain;
  the recorded plan used SQLite mode=ro plus query_only=ON. No tool changes.

Rollback is code rollback; additive table and announcements seen marks remain
inert. Take a consistent real database backup before any production startup.
This synthetic audit confirms schema and index choice, not production capacity.

## Code review

Reviewer: **Fable 5.1**, dedicated visible review; read-only.
Initial verdict: approve code with two pre-commit hygiene P1s.
Both are fixed: this previously missing verification file exists; audit DBs are
outside the checkout; screenshot manifest is checked before explicit staging.

Other review follow-ups:

- Fixed: successful Dismiss reapplies returned seen_at; browser race regression
  passes in every member viewport/language/theme case without a socket echo.
- Fixed: API schedule edits cannot retain an end at/before the new start; API
  duration omission/null/number and date-range boundaries now have unit coverage.
- Fixed: duplicate admin login_required removed; horizon_required already includes
  it. All admin RBAC cases pass with one auth boundary.
- Fixed: storage documentation preserves its original mixed line endings and has
  the current date; its diff is 20 additions / 2 deletions, not a whole-file rewrite.
- Retained P2: API-only scheduling uses created_at, not activation time, for unread;
  the form remains publish-now only. This is the approved watermark contract.
- Retained P2: malformed API-only starts_at shares DURATION_INVALID and its duration
  translation; the form does not expose start-time input. Documented in API docs.
- Retained P2: System section follows the existing PollsSection shape and unguarded
  load-effect pattern; no unrelated component refactor in this change.

Final follow-up review: **Fable 5.1 — APPROVE, no P1 remains** (2026-12-20).
The reviewer independently confirmed both hygiene fixes, screenshot manifest,
retained line endings, log results, auth wrapping, validation rollback and the
seen-response race regression. The reviewed branch is cleared for local commit.
No push/deployment is part of this implementation handoff.

Additional non-blocking review P2: GET responses do not compare their seen_at with
a stored latest watermark. The reviewer recommends a monotonic GET watermark
comparison for unusual stale-response ordering; this remains a hardening follow-up.
The current generation guard still invalidates GETs already in flight when a
Dismiss/seen event or successful seen response is processed.

## Limits

UI acceptance uses mock API/Socket with the real React UI. API tests use isolated
SQLite and captured socket emissions. No real-backend browser integration, real
production database, Web Push, or physical iPhone verification was performed.
No keyboard/safe-area/visual-viewport behavior changed. MCP tools were omitted by
runtime policy; all reported execution and browser checks used local tools.
