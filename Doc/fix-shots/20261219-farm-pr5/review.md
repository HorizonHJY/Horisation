# Farm PR5 — Fable 5.1 review record

Author: **Codex**. Branch: `feat/farm-game-feel`. Base: `83c40c0`.
Local only: no merge, push, deploy, release bump or PR6.

## Initial review

Reviewer: **Fable 5.1** (`claude-cli/claude-fable-5-1`).
Run: `e64763b3-cd83-4769-b923-b759fa347fd9`.
Verdict: **BLOCK — one P1; otherwise approve with P2**.

The reviewer inspected the full diff, independently re-ran 165 frontend tests,
and rendered 390/1440 farm, tutorial, effects and reduced motion. Independent
minimum contrast was 4.84:1 (light), 7.08:1 (dark), 6.22:1 (night); no overflow,
page errors or unexpected console errors. Backend counts were inherited from
the author's run, not independently re-run by the reviewer.

### P1 — wallet balance missing from accessibility tree

`frontend/src/components/farm/FarmEffects.jsx:34`: `aria-label` on `<strong>`
was ignored while its only child was `aria-hidden`. The accessibility snapshot
contained only an empty strong plus level/capacity, not the coin balance.

Fix: keep the actual server balance in the existing `visually-hidden` utility;
only the animated presentation remains `aria-hidden`. No new role, live region,
dependency or animation logic. Farm UI checks now assert the real balance occurs
once in the accessibility tree: initial 5000, reduced-motion post-sale 4156,
and normal-motion tutorial post-sale 10, across en/zh, 390/1440, light/dark.
The new assertion failed before the fix with the reviewer's exact empty-wallet
snapshot; see [red regression](wallet-regression-red.txt).

## Incremental review

Dedicated visible Fable 5.1 run: `c3261757-3037-491e-998f-342cbe648308`.
Verdict: **APPROVE — original P1 closed**, reviewer Fable 5.1
(`claude-cli/claude-fable-5-1`). Independent 390 light/1440 dark × normal/reduced
motion checks exposed real balance exactly once initially and during/after sale;
the normal-motion animated copy lagged the settled accessible value as intended.
Hidden span computed as absolute 1×1 px and clipped; no visible duplicate in 12
captures, overflow, page/console errors. Wallet contrast unchanged at 15.97:1
light / 14.48:1 dark. No new P1.

P2 #11: `FarmEffects.jsx:34` relies on Bootstrap CDN's existing `visually-hidden`
utility (shared by other components). An offline/blocked uncached stylesheet
could reveal both balance copies; a local shared utility is a later cleanup.

## Non-blocking P2 ledger (retained, not silently resolved)

1. `frontend/src/components/farm/PlotCard.jsx:19-29`: non-ripe visitor plots
   show disabled Steal buttons; restore ripe-only buttons or inspect-only copy
   in a future UI cleanup.
2. `frontend/src/pages/Farm.css`, `.farm-plot--glow`: persistent ripe outline
   resembles focus/tutorial outlines; use a separate border or shadow treatment.
3. `frontend/src/pages/Farm.jsx:57` and action refresh: warehouse reads also run
   for done/skipped guides; gate guide-only reads on active status.
4. `Backend/Controller/farm_db.py:566-568`: separate first-carrot SELECT before
   conditional UPDATE may permit two concurrent first plantings to get 60s
   unless the transaction takes an immediate write lock; benign product limit,
   no schema/economy expansion in this patch.
5. `frontend/src/components/farm/TutorialOverlay.jsx:18`: mixed `&&`/`||` is
   correct but could use named conditions for clarity.
6. `frontend/src/components/farm/PlantSheet.jsx:19` / `farm.tutorial.firstSeed`:
   client first-seed heuristic and literal one-minute copy may drift from the
   backend first-carrot rule; retain as approved PR5 limit.
7. `farm.tutorial.grow`: user-facing copy mentions the server; simplify later.

Real iPhone PWA and production behavior were not tested in this local branch.

## Closed-beta security review

Reviewer: **Fable 5.1** (`claude-cli/claude-fable-5-1`), security-reviewer persona.
Run: `d4d209d0-6fc4-41eb-b5ca-eb36aea0ad80`.
Verdict: **APPROVE — no P1; two P2 notes**.

Verified all 13 routes gate after login and before farm writes, reads, rate limits
or notifications; role comes from server session validation; admin is denied;
`wraps`/kwargs preserve the friend route; flag False leaves login required.
Frontend guards and route-enumerating backend tests match the requirement.

Additional P2 ledger:

8. `Backend/Controller/farm_worker.py:38-46`: pre-existing non-horizon owners may
   still receive ripe notifications linking to the now-gated farm. No bypass or
   private-data disclosure; worker filtering is outside this scoped addition.
9. `Backend/Controller/auth_controller.py:48-49`: login bookkeeping still touches
   last-seen before beta denial, exactly like Pet. Farm side effects are gated;
   authentication bookkeeping is intentionally unchanged.

Dedicated visible incremental code review of the closed-beta addition:
`e7d99259-11d1-4503-bb17-4be77bdbe5fa`; **APPROVE — no P1**.
Reviewer: Fable 5.1 (`claude-cli/claude-fable-5-1`), code-reviewer persona.
Independently ran beta/economy/plots (**110 passed**, Python 3.11), rendered
horizon at 390/1440 light/dark (farm mounts, entry visible, no overflow/errors;
minimum contrast 6.51:1 light, 8.70:1 dark), and user/admin at both widths
(home redirect, entry absent, zero farm requests/errors). Confirmed error-text
fallback matches Pet and docs describe API/UI reopening separately.

The code reviewer also noted P2 #8 above (including inaccessible crops withering),
now documented in `Doc/farm.md` for the parent release owner, not silently accepted
on Horizon's behalf. Additional cosmetic P2 #10: `farm_controller.py:28` returns
English-only error text without a code, exactly like Pet; revisit localization
if a future partially open beta surfaces this in the UI.
