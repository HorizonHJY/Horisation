# Farm PR5 verification — 2026-12-20

Author: **Codex**. Branch: `feat/farm-game-feel`. Base: `83c40c0` (main after 1.0.69).
Status: **local / not published; Fable 5.1 APPROVE with P2; original wallet P1 closed**. No merge, push, deploy,
release bump, schema change or PR6 work.

## Checks

| Gate | Result | Evidence |
| --- | --- | --- |
| `npm test` | **165 passed**, i18n parity/placeholders/CJK budget and shadow check clean | [frontend tests](frontend-tests.txt) |
| `npm run build` | Pass; existing large-chunk advisory only | [production build](production-build.txt) |
| Python 3.11 `pytest tests -q -p no:cacheprovider` | **1053 passed +155 subtests** (three growth tests + seven closed-beta tests) | [backend tests](backend-pytest.txt) |
| Full route smoke (before closed-beta increment) | **74/74 passed**, one existing skip: `/places/:placeId` has no sample | [routes](route-smoke.txt) |
| Latest `/farm` route smoke | **2/2 passed**, 390/1440, no resource/page/console errors | [farm routes](route-farm.txt) |
| Farm UI matrix | **8/8**, 390/1440 × en/zh × light/dark, reduced motion; **4/4** non-horizon gates | [UI run](farm-ui.txt), [matrix](report.json) |
| Full first-harvest journeys | **8/8**, same matrix with normal motion; skip/reload also passes | [tutorial matrix](tutorial-report.json) |

The matrix records **120** settled geometry/contrast checks, minimum **4.84:1**,
with no horizontal overflow, clipped cards, unresolved visible placeholders,
private handles/yields, or unexpected page/console errors. Expected injected
400/404/409 API resource console lines are explicitly scoped to their mocked
request URLs, never blanket-suppressed. [Layout/contrast details](layout-report.json).

**96 screenshots** cover My Farm, night, shop, warehouse, Sell all confirmation,
visitor view, log, twelve plots, and tutorial growing/ripe/selling/completed
states across all eight combinations. Examples:

- [390 Chinese dark farm](zh-390-dark-my.png)
- [1440 English light farm](en-1440-light-my.png)
- [390 English light night](en-390-light-night.png)
- [1440 Chinese dark warehouse](zh-1440-dark-warehouse.png)
- [390 Chinese dark first harvest](tutorial-zh-390-dark-ripe.png)
- [1440 English light sale completion](tutorial-en-1440-light-complete.png)

## Interaction coverage

- Native plot buttons support Enter/Space; empty plot opens PlantSheet with
  the tutorial carrot focused. Growing plots expose countdown/fertilizer;
  server-ripe plots harvest and permitted visitor plots steal.
- The first carrot’s cosmetic clock can reach zero while the server still
  returns growing: no harvest request is sent and the button stays disabled.
  Server reconciliation alone advances to ripe/highlight/harvest.
- Guide reloads resume while growing and with harvested carrot stock;
  confirmed sale completes it. Skipping/completing survives reload. A failed
  sale neither completes the guide nor emits a coin effect.
- Double-click plant/steal/Sell all stays one write per guarded attempt;
  existing errors remain modal-local, tabs clear stale notices and access
  revocation removes cached visitor plots. Steppers stay within integer stock.
- Sprout animation and XP/level text follow successful server responses only;
  reduced-motion contexts have static success text and zero running farm
  animations. Chicago day/night boundaries are also checked in pure tests.
- First carrot matures at 60 seconds; subsequent carrots retain one hour,
  including after harvesting/clearing. Non-carrots and established users retain
  configured durations. Protection still lasts 30 minutes after readiness.

## Closed-beta addition

`FARM_CLOSED_BETA = True` mirrors Pet: all 13 registered farm API routes reject
user/vip/svip/admin/missing-role sessions with 403, accept horizon, and retain
401 for logged-out callers. Seven default-gate/flag-flip tests pass; the full
backend run after this addition is **1053 passed +155 subtests**. Farm fixtures
now use horizon without disabling the gate. The flag-off case explicitly proves
ordinary members pass the API gate. Frontend nav and PrivateRoute/RoleRoute
match Pet; the matrix mock session is horizon. Non-horizon user/admin browser
checks at 390/1440 assert redirect, hidden entry and zero farm API requests.
No new i18n key: existing server-message/generic error handling matches Pet.
Opening later requires setting the API flag False and removing UI role gates.

## Implementation notes / limits

No dependencies, tables, columns, indexes or migrations were added. Existing
CropArt, PlotGrid, shared Modal/ConfirmDialog, request guard, countdown and i18n
helpers were reused. Replaced plot styles/continuous sway were removed in-place;
no whole source file was deleted or needed archival. i18n budget did not change.

Mobile My Farm uses two columns so the larger crop art and whole-plot targets
remain readable; visitor grids stay three columns. Ripe glow breathes for four
seconds then remains static, avoiding an unbounded auto-animation. No extra
scene timer is used. The date-sensitive existing XP test now aligns its event
with its simulated farm day, and fertilizer/shared-expiry tests explicitly set
up established crop history where they exercise ordinary one-hour growth.

Checks used local terminal/full Chrome, not MCP-backed verification.
Chromium evidence only; real iPhone PWA validation and unrelated pre-existing
P2s remain outside PR5. Production was not contacted and `release.json` was not
changed. The branch is for the parent’s review/consolidation, not a release.

## Review follow-up

The initial wallet accessibility P1 was reproduced by a failing browser
assertion, then fixed with real visually-hidden balance text. Independent
Fable 5.1 wallet and closed-beta code reviews APPROVE; security review APPROVE
(no remaining P1). The retained P2 ledger is recorded in
[review record](review.md). The later closed-beta addition is covered above. After the wallet fix: frontend **165**
passed; production build passed; `/farm` **2/2**; UI **8/8** and full tutorials
**8/8**, including **24** wallet accessibility assertions, passed.
[Green regression](wallet-regression-green.txt); the **96** screenshots and matrix JSON are refreshed from the horizon-session
closed-beta run.
The matrix JSON is refreshed after the closed-beta run; the original wallet red/green logs remain the focused regression record.
