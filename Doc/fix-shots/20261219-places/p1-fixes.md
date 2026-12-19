# Places review-block fixes — 2026-12-19

Base: `feat/places` at `24b2e13`. Author: Codex. No push, merge, deployment, release bump, schema change, or dependency change.

## Fixes

- P1-1: the hero's 16:9 aspect ratio combined with a 440px max-height transferred that constraint to its automatic width. An explicit `width: 100%` keeps it filling the detail card; existing `object-fit: cover` handles cropping. The browser gate now compares hero width against the card's inner width (excluding its 1px borders).
- P1-2: the shared secondary button used a theme-dependent light background with hardcoded white text. The dark-only foreground override now pairs `--bg-page` with `--text-primary`, leaving light mode and existing hover/focus styles unchanged. Places page/form buttons are included in the 4.5:1 contrast assertions.
- P2: strip internal `cover_key` from every serialized place, including write responses. API tests verify its absence for all three tested roles while checking persisted keys directly for replacement/rollback/cleanup behavior.
- P2: card titles use h3 below the h2 category sections.

## Verification

- `/opt/homebrew/bin/python3.11 -m pytest -q`: **702 passed, 155 subtests passed**.
- `npm test`: **154 passed**, i18n shadow check clean.
- `npm run build`: **PASS**; existing >500kB chunk-size warning only.
- `places-ui-check.mjs`: **16/16 PASS**, full Chromium executable supplied via `CHROME_PATH`; 390/1440 × en/zh × Horizon/member × light/dark. Nonempty roots, route and primary-action smoke, no overflow/clipping, zero unexpected page/console errors, and all selected text/buttons ≥4.5:1.
- Hero and card inner widths: **352/352px at 390**, **1198/1198px at 1440**, in both themes and languages, for both roles.
- Hormemo's actual NameModal and the shared ConfirmDialog were opened in dark mode at 390 and 1440. Cancel buttons: **14.48:1 at rest**, **21:1 on hover/focus** after the 150ms transition settled. Cancel dismissed each dialog without deleting the project; zero page/console errors. Four screenshots and per-state measurements are in [`secondary-buttons/`](secondary-buttons/).

Places screenshots and dimensional/route report: [`report.json`](report.json) and adjacent PNGs. Shared-style regression screenshots: `secondary-buttons/zh-{390,1440}-dark-{hormemo-name-modal,confirm-dialog}.png`; measurements: [`secondary-buttons/report.json`](secondary-buttons/report.json). Local command logs and the one-off shared-button smoke script are retained in `.trash/places-p1/` (gitignored).

## Independent review

**Fable 5.1: APPROVE, no P1 findings.** Read-only independent re-review confirmed both P1 fixes and both requested P2 fixes against the diff, connected code, and screenshots. Reviewer did not rerun the implementation checks listed above. Author: Codex.

Review session: `agent:implementer:dashboard:0af18a5d-94b2-4ec2-bea8-feb55921f274`; run: `43042c01-9c0d-4975-8aaa-e1bf386eba23`.

Non-blocking P2 observations retained for follow-up (not changed in this patch):

- The dark secondary override also affects disabled buttons: approximately 3.8:1 before opacity on Bootstrap's disabled fill. Disabled controls are exempt from WCAG 1.4.3; this transient state does not block approval.
- Restaurant cards now use h3 beside the h3 cuisine subheading. h4 within cuisine groups would express that nesting more accurately; category cards otherwise correctly follow h2 sections.

No production or physical-device verification was requested for these layout/color-only changes.
