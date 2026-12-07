# Market i18n PR-B verification

Scope: Market browse/filter/card/detail/seller/onboarding, loading fallbacks and page title. Authored titles, descriptions and names remain unchanged. No backend changes or dependency changes.

## Automated checks

- `cd frontend && npm test`: 21 passed (includes scoped bare-English regression and count/plural checks).
- `cd frontend && npm run build`: passed; existing >500 kB bundle warning remains.
- `/opt/homebrew/bin/python3.11 -m pytest tests/test_market_i18n.py -q`: 11 passed.
- CJK ratchet: `pages/Market.jsx` 13 → 6, matching actual count.

## Browser evidence

Local Vite on `127.0.0.1:5179`, headless Chrome, mocked API data (no live account/backend changes). Four language/width combinations: en+zh × 390+1440. Each has screenshots for `browse`, `filter`, `detail`, `seller`, `intro`, `paused`, `missing` and `empty`:

`market-b-<surface>-<language>-<width>.png`

`market-b-checks.json` records document/card/modal/filter overflow checks and title for all 32 renders. No horizontal overflow or page/i18n errors. Search singular counts and localized failure toasts were exercised. Fixture title/description/name deliberately contain authored bilingual text to confirm it is preserved.

`market-b-contrast.json` records computed text/background contrast on migrated controls. Rating text was 4.40:1 on white; it now uses the card's muted-text token. No white-on-white controls observed. Category/delivery chips and image thumbnails wrap.

## Remaining strings / scope notes

- Six CJK lines in Market.jsx: four intentionally bilingual sold/paused artwork stamps, two comments. No remaining bare English UI copy detected by the scoped PR-B regression test.
- PR-C publishing/editing/my-listings/bulk/export copy remains untranslated. Export's `toLocaleDateString('en-US')` remains outside migrated paths.
- Removing the shared local `money()` required a mechanical formatter-binding change in `PdfSheet` and `ExportModal`; their copy, dates, layout and business logic were otherwise untouched. This is the sole PR-C-adjacent change.
- Existing shared `AddFriendButton` and `PushPromptBanner` still display Chinese outside this PR's file scope; visible in full-app screenshots. Their migration is not included here.
- No browse sort control exists in the PR-A base; existing ordering was preserved.
- Existing Clear all does not clear `cond=new`; not introduced here and left for a separate fix.
- No push or deployment.

## Skills

Used ponytail for a focused change, modern-web-guidance to check localized number/date formatting (no matching guide applied; existing `fmt` is retained), and browser-use guidance for isolated browser verification.

## Independent review

Claude Sonnet 4.6 isolated precommit review: **APPROVE**, no critical/HIGH/P1 findings. Sonnet 5 was unavailable; Sonnet 4.6 completed the gate.

P2 follow-ups (non-blocking, out of scope):
- PR-C: localize PdfSheet's hardcoded en-US date and SOLD/RESERVED/PAUSED labels.
- Shared components: migrate AddFriendButton and PushPromptBanner copy separately.

Review verified 21 dictionary tests, six CJK lines, EN/ZH parity, 32 overflow-free renders, localized page titles, and minimum measured contrast 4.84:1. The rating contrast fix is included in the reviewed diff.
