# 2026-12-23 — Bill split friend picker

- Author: Opus 5 (`anthropic/claude-opus-5`)
- Reviewer: Fable 5.1 (`anthropic/claude-fable-5-1`), read-only
- Verdict: **SHIP** after P1 fix (no P1 remaining; P2s recorded)

## Scope
Add a friend picker to the bill participant panel: friend list from `/api/friends/list`, display name only (never username), selected friend added as participant and bill member, manual name input preserved.

## Verification
- `pytest tests/test_bill_friends.py tests/test_travel_bill.py` — 25 passed (13 friend tests)
- `npm test` — 178 passed, i18n shadow clean
- `npm run build` — passed
- `test:routes` — 76/76 passed, 1 skipped
- `bill-friend-picker-check.mjs` — PASS en/zh × 390/1440 (list/filter/neutral name, select+add, 409 name-taken, failure, empty/error, manual path, no username/overflow)
- Screenshots: `Doc/fix-shots/20261223-bill-friends/picker-{open,selected}-{en,zh}-{390,1440}.png`

## Review history
- First Fable review: DO-NOT-SHIP, one P1 — `db_get_user` serializer substituted username for blank display name, so the neutral fallback never fired.
- Fixed in `8a91f0a`: use `market_db.db_display_name` raw column; `/api/friends/list` exposes `display_name_raw` for pickers; tests use real User rows; collision guard returns 409 when the neutral `Member` row is already taken.
- Re-review: SHIP, no P1; P2s: uncommitted test fixture (now committed), N+1 in friends list, check-then-write race on fallback guard, blank member-chip names in `bill_db.bill_members` (pre-existing).
