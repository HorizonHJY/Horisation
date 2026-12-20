# Farm PR4 verification — 2026-12-19

Author: **Codex**. Branch: `feat/farm-ui`. Base: `386d6fa` (1.0.68).
Status: local implementation, **unreviewed**; no push, merge, deployment or
release metadata change. No backend source/schema change.

## Results

| Gate | Result | Evidence |
| --- | --- | --- |
| `npm test` | 162 passed; i18n parity/placeholders/CJK budget/code coverage and shadow check clean | [unit output](frontend-tests.txt) |
| `npm run build` | Pass; existing large-chunk advisory remains | [build output](production-build.txt) |
| Python 3.11 `pytest -q -p no:cacheprovider` | 1047 passed + 155 subtests | [backend output](backend-pytest.txt) |
| `npm run test:routes` | 74/74 passed, 1 existing skip: `/places/:placeId` has no sample; `/farm` passes 390 and 1440 | [route output](route-smoke.txt) |
| `node frontend/tests/farm-ui-check.mjs` (repo root) | 8/8: 390/1440 × en/zh × light/dark | [UI output](farm-ui.txt), [matrix](report.json), [per-panel geometry/contrast](layout-report.json) |

The backend expectation in the brief was 1043; this checked-out base actually
collects and passes 1047. Empty worktree setup needed the existing
`market_db.init_db()` before collection because user-manager import expects
the user table; the disposable local database is ignored, not committed.

The per-panel report checks roots, page overflow, card/row clipping and
text contrast ≥4.5:1 in both themes (observed minimum **6.84:1**,
72 per-panel checks). Browser checks require zero unexpected
pageerrors and console errors; deliberately injected 400/404/409 API failures
are excluded only by their recorded URLs. The main route itself has zero
pageerror/console errors in both route-smoke viewports.

## Interaction assertions

- Start at six plots (3 columns at 390, 6 at 1440); expand to twelve without
  overflow. Include empty, growing, ripe, protected, durian and withered-cleared.
- A local zero countdown remains disabled with “Ripe?” until a server snapshot
  changes to `ripe`; fake `farm_ripe` causes a `/me` refetch.
- A rejected planting displays its translated error inside the open sheet;
  an explicit retry with a same-tick double click posts once.
- Harvest consumes the response snapshot and displays server XP; fertilizer
  decrements inventory; crop unlock, fertilizer and plot purchases work.
- Sell all opens ConfirmDialog and writes nothing before confirmation. A stock
  conflict stays visible inside that dialog; a subsequent double-click sends
  one batch containing the three crop rows.
- Ripe friends sort first. Display names and translated Member fallback only;
  raw handles and a sentinel yield value are absent from owner/friend/log DOM.
- Protected/already-stolen buttons disable; a same-tick double click steals
  once and displays a toast. Revoked visibility clears cached friend plots.
- Harvest warehouse-full is translated in English/Chinese. Reduced-motion
  crop animation is `none`. Visit the Market records one `market_click` and
  navigates to `/market` without waiting for the event response.

## Screenshot map

48 PNGs: each `en|zh` × `390|1440` × `light|dark` combination has
`-my`, `-shop`, `-warehouse`, `-visitor`, `-log`, `-twelve` screenshots.
Representative samples:

- [Mobile, English, light](en-390-light-my.png)
- [Desktop, Chinese, dark](zh-1440-dark-my.png)
- [Mobile shop, English, dark](en-390-dark-shop.png)
- [Mobile visitor, English, dark](en-390-dark-visitor.png)
- [Mobile twelve plots, Chinese, light](zh-390-light-twelve.png)

## Review and limits

Required Fable 5.1 `code-reviewer` spawn was **forbidden** by this child's
allowlist (`allowed: implementer`). Parent must run the dedicated Fable review
and inspect 390/1440 renders before merge. No reviewer verdict or P1 fixes
are claimed. This is a local branch commit, not shipping approval.

The existing shared Modal/ConfirmDialog was reused as required rather than
changing global overlay behavior. No new dependency, i18n budget increase,
AI reference/raster assets, backend behavior or release bump was needed.
The error dictionary scanner now recognizes farm controllers, `FarmError`
and the insufficient-coins subclass's `super().__init__` code.

Not verified: real iPhone PWA, live farm API, real sockets/Web Push delivery.
