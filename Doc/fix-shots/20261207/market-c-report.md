# Market i18n PR-C verification

Scope: publishing form, edit modal, My Listings toolbar and status filter, bulk bar and bulk toasts, buyer picker, review prompt and pending-review banner, confirm dialogs, status-change toasts, the whole Wanted panel (including the prefilled chat opener) and the whole Meetup agenda (including Done / Expired). Listing titles, descriptions, names, review notes and chat text stay as authored. No backend, export panel, dependency or PR-D error-code changes.

## Automated checks

- `cd frontend && npm test`: 23 passed. New: `pages/MarketWanted.jsx` and `pages/MarketMeetups.jsx` join the whole-file bare-English lint; a scoped PR-C regression covers the edit modal, buyer picker, create / mutation / bulk handlers, confirm dialogs, My Listings toolbar + bulk bar + review banners and the publish form (the export modal in between is skipped); PR-C plural keys and the bilingual chat opener are asserted.
- `cd frontend && npm run build`: passed (existing >500 kB chunk warning only).
- `/opt/homebrew/bin/python3.11 -m pytest tests/test_market_i18n.py -q`: 11 passed (unchanged backend).
- CJK ratchet: `pages/Market.jsx` 6 (unchanged: four stamp lines + two comments), `pages/MarketWanted.jsx` 0, `pages/MarketMeetups.jsx` 0; the two pages now have explicit `0` entries in `scripts/i18n-budget.json`. No budget raised.

## Browser evidence

Local Vite on `127.0.0.1:5183`, headless Chrome for Testing, every `/api/**` call mocked (no account or backend data touched). en + zh × 390 + 1440 for `publish`, `publish-errors`, `mine`, `mine-filter`, `review`, `edit`, `sold-picker`, `bulk`, `bulk-confirm`, `bulk-toast`, `wanted`, `wanted-post`, `meetups`, `meetups-cancel`:

`market-c-<surface>-<language>-<width>.png` (56 renders)

`market-c-checks.json`: document scroll width equals the viewport in all 56 renders; no page errors and no `[i18n]` missing-key console errors in any language. Elements listed under `overflow` are inside pre-existing horizontal scroll containers that were not changed here: the publish form's `.cat-chips` row (`flex-wrap: nowrap; overflow-x: auto`), the Wanted category filter strip (`overflowX: auto`) and, in English at 390 only, the Market tab strip (PR-B). Bulk-bar buttons, review tag chips and delivery checkboxes wrap.

`market-c-contrast.json`: computed text/background contrast for buttons, labels, pills, notes, field errors and small text across all renders. Everything migrated is above 4.5:1. The only entries below are the unselected ★ rating buttons in `ReviewComposer` (2.22:1, grey `#ddd` on white): decorative state of a PR-A component, outside this PR's files, left as is.

Fixture titles, descriptions and names deliberately contain mixed Chinese/English to confirm authored text is untouched in both modes.

## Deviations and notes

- **Pre-existing bug fixed in scope:** `handleCreate` guarded on `sub`, a name that does not exist (`ReferenceError: sub is not defined` on every Post Listing submit since the loading-overlay commit `34b9255`). It now reads `submitting`. Found because the harness could not reach the validation state.
- Edit-modal validation messages now share the publish form's keys (`market.form.err*`), so "Title is required." became "Give your item a title." etc. One message set for one rule.
- The edit modal's delivery-fee hint and the publish form's hint were two wordings of the same thing; both use `market.form.deliveryFee`.
- Wanted price ranges go through `fmt.money` per the plan, so `$20 – $60` reads `$20.00 – $60.00`.
- Wanted card dates use `fmt.date` (medium style, so the year now shows) instead of the fixed `en-US` `fmtDateMed`.
- Meetup times: `fmtMeetupAt(at, fmt)` gained an optional formatter argument and `fmt.dayTime` was added (`Dec 8, 15:30` / `12月8日 15:30`, 24-hour per the i18n plan). Without the argument (Friends chat cards, not migrated yet) it still prints `Dec 8, 03:30 PM`.
- Bulk skip reasons reuse `market.enum.status.*`, so the toast reads "3 skipped (1 Paused, 1 Reserved, 1 Sold)" with capitalised status words.
- `common.*` gained `select`, `skip`, `saving`, `optional`, `listSep`, `networkRetry`.
- The publish form's category radiogroup is labelled by its visible label (`aria-labelledby`) instead of a literal `aria-label`.

## Remaining strings (out of scope)

- Export modal / PdfSheet copy and its `toLocaleDateString('en-US')` (PR-D).
- Server error strings shown via `d.error` fallbacks (PR-D error codes).
- Shared `PushPromptBanner` (visible in every screenshot as 开启好友消息提醒) and `AddFriendButton`: separate phase.
- Friends chat meetup cards still call `fmtMeetupAt` without a formatter.
- `ReviewComposer` star colours (PR-A component, not text).

No push, no deploy.
