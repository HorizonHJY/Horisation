# Arch Bay taste top-3 — verification (2026-12-21)

Branch: `feat/archbay-taste-top3`, base `origin/main` c64408e. Frontend only; no API, backend, schema or new dependency. `release.json` not bumped.

Author: Opus 5 (implementer). Plan: Fable 5.1. Acceptance: Sonnet (`requirements-analyst`, read-only). Review: Fable 5.1 (reviewer model ≠ author).

## Commits

- `fb7a7f3` T1 colour — brand green tokens, Bootstrap link/primary vars, dark accent, Login contrast
- `ad286f3` T3 market — onboarding gates, guest banner, Message Seller auth guard, edge-to-edge card photo, two-row price
- `d725d3e` T2 home — hero weather line, Today's shelf hero, link row, drop scenes / Quick Access / italic subtitles
- `8423f11` R1 fix — route the last powder-blue literals and dead fallbacks through the green tokens

## Requirements (plan R1–R11) — Sonnet ACCEPT at 8423f11

- R1 no powder-blue accent in light theme — PASS (first acceptance at 623d43e failed R1; fixed in 8423f11)
- R2 login or-text / register link ≥ 4.5:1 — PASS (5.74:1 / 9.15:1)
- R3 dark accent text ≥ 4.5:1 — PASS (#8fc4ad, 7.43:1 on #1e293b)
- R4 /home 1440 greets + one weather line, shelf photos hero — PASS
- R5 /home 390 shelf within first screen, link row, no overflow — PASS
- R6 Announcements / Daily / Poll / 30-day toggle / loading+failed one line — PASS
- R7 /market guest no auto modal; How it works still opens it — PASS
- R8 no guest banner; Message Seller opens SignUpPrompt — PASS
- R9 photo edge-to-edge, cover, overlays and checkbox intact — PASS
- R10 two-line price row — PASS
- R11 tests, build, route smoke, interaction smoke — PASS

## Checks

- `npm test`: 165 passed, i18n shadow check clean
- `npm run build`: passed
- Full route smoke: 74/74 passed, 1 skipped (`/places/:placeId`, no sample) at 623d43e
- Touched-route smoke after 8423f11: 30/30 passed
- Fable 5.1 review at 8423f11: **PASS WITH P2**, no P1. Reviewer rendered HEAD at 390/1440 light/dark across /home, /market, /login, /register, /feedback: zero pageerror, zero console errors, no leftover powder blue outside the agreed carve-outs, no light-mode text under 4.5:1.
- Evidence images below are the reviewer's HEAD 8423f11 renders. The earlier branch-local shots were taken before the colour commit and have been replaced.

## P2 recorded (non-blocking)

1. `index.css:828` card hover/focus-within border uses `--accent` without a dark override → dark hover 1.6:1.
2. `Market.jsx:207` seller avatar paints white on `--accent-text`, which is #8fc4ad in dark → 1.97:1; `--accent-solid` is the right token.
3. `Market.jsx:1472` and `:1498` use undefined `--accent-primary` → border/check falls back to currentColor.
4. `index.css:1227` 390 two-column price tops differ by 21px when the sub-line wraps; 1440 aligns.
5. `index.css:1827` dark login card pin covers only four tokens; heading/labels/guest button are light on white (1.2–1.5:1), pre-existing.
6. `index.css:4312–4357` nine `.hero-sub` / `.wg-*` rules are now unreferenced (dead CSS).
7. `index.css:5845` rail slot chip in dark is light text on an 88% white chip — invisible, pre-existing.

Carve-outs checked and left alone: `--fb-color-blue` palette colour, journal theme rules, `WeatherChart` series BLUE, dark `--badge-info-fg`.

## Evidence

`Doc/fix-shots/20261221-archbay-taste-top3/` — 38 HEAD screenshots + `report.json` (contrast / blue / layout scan) + the Friends chat-gate shots below.

## Friends.jsx chat gate (390, card message)

PR #31 also changed one colour literal in `Friends.jsx`. Per the review gate, opened `/friends` → Mia chat (contains a `[sys:contact]` card message) at 390 width, light and dark:

- root text non-empty (376 chars), `.fr-msg--card` count 1 and visible, zero pageerror / console error in both themes.
- screenshots: `friends-card-390-light.png`, `friends-card-390-dark.png`.

