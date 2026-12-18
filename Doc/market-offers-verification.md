# Market offers verification — 2026-12-17

Branch: `feat/market-offers`, base `origin/main` (`1aadfea`). Implementation is local only; no push or deployment.

## Scope

Fixed-price default and additive `listings.negotiable` migration; `listing_offers` with indexed lifecycle; 72-hour read-time expiry; atomic accept-to-reserve and competing-offer closure; 5/day proposal cap; chat cards/socket/offline push; OfferSheet, seller strip, owner counts and collapsed buyer Browse offers; English/Chinese copy. Mark sold remains a separate action. Existing interest/reserve pushes now read actual display names rather than legacy username-fallback user dictionaries.

## Verification

- `python3.11 -m pytest -q`: 592 passed, 140 subtests passed (22.43 s; final expanded lifecycle and review-fix suite). Initial collection needed `market_db.init_db()` on the isolated worktree `_data/market.db`, not any shared database.
- `npm test`: 152 passed, 0 failed; i18n shadow check clean.
- `npm run build`: passed (4.87 s); existing large-chunk warnings only.
- Full `npm run test:interaction`: 24/24 passed, including 16 offer cases in en/zh × 390/1440.
- Touched-route matrix: 12/12 passed; final full route run: 68/68 passed, 0 skipped, zero pageerror/console errors. The earlier 67/68 run had a transient unrelated AuthContext/HMR failure during concurrent source edits; the stable-source rerun passed.
- Browser fixtures and screenshots: `Doc/fix-shots/20261217/`, both English/Chinese, 390/1440 px. Mock API tests verify rendering/interactions, not production delivery.

## Database evidence and deployment preconditions

Synthetic schema-only database `/tmp/hz-offers-review.db`; read-only audit JSON `Doc/fix-shots/20261217/offers-db-audit.json` (also `/tmp/hz-offers-db-audit.json`), created with `scripts/db_audit.py`. It contains no production/private records and is not evidence of production volume. The review checks query plans against this snapshot. Before deployment take a consistent SQLite backup through its backup API; rollback restores the backup plus previous frontend/backend bundle. New and old application versions must not be mixed: old Friends bundles do not understand offer cards.

## Deliberate compatibility and remaining manual checks

- `_send_market_card` delegates to the existing generic meetup card writer for one release, preserving the AST-based meetup harness. No duplicate transport.
- Accepted offers remain history after unreserve, as approved; no new released-hold event or counter-offers.
- Push copy remains server-side English, as planned.
- iPhone PWA numeric keypad and Send-above-keyboard placement remain a device check for Horizon. No new viewport/safe-area mechanics were added; the sheet reuses Modal/FilterSheet.
- No `/api/version` deployed-SHA check: deployment is outside this implementation task. `release.json` contains the planned 1.0.57 candidate version/copy; its `git_sha` and `released_at` remain inherited from the base release and are not evidence of this feature shipping. Final release stamping and the iPhone device gate belong to consolidation/deployment.

## Fable database review

Reviewer: `anthropic/claude-fable-5-1`, session `agent:implementer:subagent:0591ff99-9f43-4abd-96b2-334de7cb487a`. Verdict: **PASS WITH P2**, no blocking findings. Snapshot: 2026-12-17 19:25, 475,136 bytes, 32 tables, zero rows (synthetic), quick_check OK, SQLite timeout 5 s. Composite listing/status and party indexes are used by the offer queries. Additive migration and double-run legacy-schema test passed.

Recorded non-blocking follow-ups (retained to match approved expiry/serializer/index design):

- Expiry sweeps make list reads writers; `GET /my` holds the lock during enrichment. Consider a fast no-stale-row read check before sweeping if contention becomes measurable.
- Accepted-price lookup is one query per reserved listing; batch it if reserved-heavy feeds become slow.
- Single-column listing-id index overlaps the listing/status composite index; evaluate removing the redundant prefix index in a later migration.

## Fable code review and fixes

Initial dedicated visible review: Fable 5.1, session `agent:implementer:dashboard:7b0eb41c-3808-4167-b03d-0cc8556d07bb`. Reviewed en/zh at 390/1440; no raw JSON, username display, or contrast failure in the offer UI. Initial verdict required a P1 fix: negotiated `agreed_price` was not redacted with `reserved_for` for unrelated viewers. Fixed in the shared detail/profile redactor; regression tests cover seller, buyer, stranger, and guest.

Also fixed four related P2s: remove the unrelated held buyer from persistent offer-card payloads; expose the held buyer's actual display name only to authorized parties for switching confirmation; author admin-triggered closure cards under the seller; preserve every cent in push amounts with two-decimal formatting. Client offer cap now matches the exact server 2x cap even for legacy fractional-cent list prices. The full browser run also caught and fixed a missing translated character-counter key.

Remaining P2s recorded, not changed: planned database helper APIs (`supersede_live_offers`, `pending_offer_counts`) are retained though transactional callers inline their work; the generic card wrapper preserves the old AST harness for one release; planned `delta`/`expiresIn` dictionary entries remain available; pre-existing five-button owner footer overlaps at 390 (unchanged by this feature). These are in addition to the database follow-ups above.

Focused visible follow-up: Fable 5.1 (`claude-fable-5-1`), session `agent:implementer:dashboard:e0b86277-938a-4d24-9a58-a043da9e151b`, run `1a05af09-c918-475a-8ab1-fe99ce03811b`. Verdict: **PASS**, P1 closed, no new blockers. Independently reran the 21 lifecycle tests and 4 frontend offer tests. No product code changed after this review request. Additional non-blocking P2s: authorized profile rows perform one display-name lookup per reserved listing; accept/decline push titles interpolate English status words (push localization is already deferred).

## Execution provenance

All reported verification ran locally with pytest, Node/Vite and Playwright. Inherited MCP tools were partly omitted by policy; no production/MCP-backed verification is claimed. Memory search was unavailable because its embedding configuration did not match the existing index; this close-out used the session handoff, review result and local logs.
