# Farm PR4 verification — 2026-12-19

Author: **Codex**. Branch: `feat/farm-ui`. Base: `386d6fa` (1.0.68).
Status: initial Fable 5.1 review of `d270859` was **BLOCK** (two P1s).
The correction commit `53760db` passed Fable 5.1 delta review **PASS WITH P2**
(no P1). No backend source/schema change; released with the farm PR4 release.

## Results

| Gate | Result | Evidence |
| --- | --- | --- |
| `npm test` | 163 passed; i18n parity/placeholders/CJK budget/code coverage and shadow check clean | [unit output](frontend-tests.txt) |
| `npm run build` | Pass; existing large-chunk advisory remains | [build output](production-build.txt) |
| Python 3.11 `pytest tests -q -p no:cacheprovider` | 1043 passed + 155 subtests | [backend output](backend-pytest.txt) |
| Original `npm run test:routes` | 74/74 passed, 1 existing skip: `/places/:placeId` has no sample; `/farm` passes 390 and 1440 | [route output](route-smoke.txt) |
| Correction `npm run test:routes -- --only /farm` | 2/2 passed, 390/1440, zero pageerror/console errors | [route correction output](route-review-fixes.txt) |
| `node frontend/tests/farm-ui-check.mjs` (repo root) | 8/8: 390/1440 × en/zh × light/dark | [UI output](farm-ui.txt), [matrix](report.json), [per-panel geometry/contrast](layout-report.json) |

The canonical backend suite is `pytest tests`: **1043 tests +155 subtests**.
The earlier root-directory invocation also collected four existing developer
checks in `scripts/test_blind_xp.py`; that was a collection-scope mistake, not
four additional backend tests. Counts and the backend output are corrected.
Empty-worktree setup still needs the existing `market_db.init_db()` before
collection; the disposable local database is ignored, not committed.

The per-panel report checks roots, page overflow, card/row clipping and
text contrast ≥4.5:1 in both themes, including shared confirmation-dialog
buttons after their enable/disable transitions settle. The per-panel JSON
records button foreground/background colors and contrast ratios across **88**
checks (minimum **4.84:1**). Dark Cancel is **14.48:1**; the confirm button is
**4.84:1**. Browser checks require zero unexpected
pageerrors and console errors; deliberately injected 400/404/409 API failures
are excluded only by their recorded URLs. The main route itself has zero
pageerror/console errors in both route-smoke viewports.

## Interaction assertions

- Start at six plots (3 columns at 390, 6 at 1440); expand to twelve without
  overflow. Include empty, growing, ripe, protected, durian and withered-cleared.
- A local zero countdown remains disabled with “Ripe?” until a server snapshot
  changes to `ripe`; fake `farm_ripe` causes a `/me` refetch.
- All rendered farm/dialog text is checked against `/\{\w+\}/`: no raw
  translation placeholders. The shop plot title uses non-parameterized
  `farm.plotItem`, not the per-slot `farm.plot` key.
- Segmented-tab active/inactive backgrounds remain distinct after selector
  scoping; tab switches clear stale notices; the rendered English one-ripe-plot row and
  dictionary one/many forms are covered through `count` plural support.
- A rejected planting displays its translated error inside the open sheet;
  an explicit retry with a same-tick double click posts once.
- Harvest consumes the response snapshot and displays server XP; fertilizer
  decrements inventory; crop unlock, fertilizer and plot purchases work.
- Plant and sell-all close controls are visible and retain their background
  image. Farm button selectors exclude shared `.btn` and `.btn-close` controls.
- Sell all opens ConfirmDialog and writes nothing before confirmation; its
  button text must meet 4.5:1 in both themes, before/after a rejected sale. A stock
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

56 PNGs: each `en|zh` × `390|1440` × `light|dark` combination has
`-my`, `-shop`, `-warehouse`, `-sell-confirm`, `-visitor`, `-log`, `-twelve`
screenshots.
Representative samples:

- [Mobile, English, light](en-390-light-my.png)
- [Desktop, Chinese, dark](zh-1440-dark-my.png)
- [Mobile shop, English, dark](en-390-dark-shop.png)
- [Mobile visitor, English, dark](en-390-dark-visitor.png)
- [Mobile twelve plots, Chinese, light](zh-390-light-twelve.png)
- [Mobile confirmation, English, dark](en-390-dark-sell-confirm.png)
- [Desktop confirmation, Chinese, dark](zh-1440-dark-sell-confirm.png)

## Review and limits

The parent relayed Fable 5.1's **BLOCK** review of `d270859`:

1. P1: Shop reused parameterized `farm.plot` without `n`; fixed with `plotItem`.
2. P1: Farm's broad button rules erased close-icon backgrounds and overrode
   shared dark Cancel colors; all farm-only button state rules now exclude
   `.btn` and `.btn-close` through zero-specificity `:where(:not(...))`,
   leaving shared Modal/ConfirmDialog styling and active-tab overrides intact.
3. P2: Backend count corrected to 1043 +155 using the canonical `tests` scope.
4. P2: Tab notices clear; friend ripe counts use English one/other plural keys.

The added checks first reproduced stale notices, the raw shop placeholder and
`backgroundImage: none` on the close control
([placeholder red](review-placeholder-red.txt), [close-icon red](review-close-icon-red.txt),
[tab-notice red](review-tab-notice-red.txt)); green checks now include actual
confirmation-button contrast. Fable 5.1 delta review of `53760db` confirmed
both P1 fixes and that the new assertions fail on the old code (PASS WITH P2,
no P1).
The existing shared Modal/ConfirmDialog was reused as required rather than
changing global overlay behavior. No new dependency, i18n budget increase,
AI reference/raster assets, backend behavior or release bump was needed.
The error dictionary scanner now recognizes farm controllers, `FarmError`
and the insufficient-coins subclass's `super().__init__` code.

Not verified: real iPhone PWA, live farm API, real sockets/Web Push delivery.
