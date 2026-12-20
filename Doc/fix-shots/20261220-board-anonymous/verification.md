# Message Board anonymous messages — local verification

- Branch: `feat/board-anonymous`; base `5c6f385` (main after 1.0.71).
- Author: Codex. Status: reviewed — Fable 5.1 code review PASS WITH P2, database-reviewer PASS WITH P2 (no P1). DB reviewer's independent run shows 1099 passed +155 subtests (the 1095 here predates four date-parametrised tests).
- Scope: anonymous top-level board posts and replies only. No profile wall or announcements.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Full backend suite (Python 3.11, `LOCAL_DEV=1`, fresh worktree schema) | 1095 passed +155 subtests; 27 new anonymous tests | [pytest](pytest.log) |
| Frontend `npm test` | 165 passed; i18n shadow clean | [unit tests](npm-test.log) |
| Production `npm run build` | PASS; existing large-chunk warning only | [build](build.log) |
| Touched route DOM smoke (`/feedback`, 390/1440) | 2/2; no skips, errors or empty root | [route smoke](route-smoke.log) |
| Anonymous UI (390/1440 × en/zh × light/dark) | 8/8; zero pageerror/console/resource errors; minimum contrast **4.79:1** | [report](report.json), [run](board-anon-check.log), 16 screenshots in this directory |
| Read-only synthetic SQLite audit | quick_check ok; quota query uses `ix_messages_username`; no new indexes | [audit JSON](db-audit.json), [audit report](db-audit.log) |

Browser verification uses the repository's isolated fake-socket Vite harness and full local Chromium. It covers keyboard anonymous toggle, colour disable/reset, generic mask/translated label, own-only delete controls and actual delayed DELETE, absent author handle in body/attributes, anonymous posting/replies, remaining count, live language switching while replying without reload, nested quote labels, no horizontal overflow, and label/mask/quote contrast in both themes. No iPhone hardware test was performed; this change does not alter keyboard/safe-area/viewport behavior.

Backend tests cover POST/GET/member/guest/admin privacy, public badge bypass, retained internal ownership, nested replies/quotes, owner/admin deletion and third-party rejection, bidirectional blocks and hidden content, per-person UTC cap including replies, named posts outside the cap, no level gate, concurrent quota enforcement, input/content/length/guest rules, moderation create/list/resolve (ignore/hide/delete/suspend) including deleted targets, and additive/idempotent legacy migration.

## Review gate

**Reviewed.** Fable 5.1 code review: PASS WITH P2, no P1. database-reviewer: PASS WITH P2, no P1. The author's own review spawn attempts were blocked by the child-agent allowlist; the parent session ran both reviews before merge. Reviewer P2 notes are recorded in `Doc/log.md`. The DB review used a production snapshot taken at 2026-12-20 21:43 UTC (not the synthetic fixture).

## Plan clarifications / bounded additions

- Scrub all three report response paths (create/list/resolve), not only the admin list. Stored report owner remains unchanged for moderation actions.
- Once a message is deleted its anonymity flag is unavailable; report responses fail closed by blanking both owner fields for every missing message target, including deleted named messages.
- Count and insert share `BEGIN IMMEDIATE` to enforce the three-post cap under concurrent requests. This follows the plan's retained-row count: deleting an anonymous post frees a slot; there is no separate daily quota ledger.
- Anonymous labels use neutral theme tokens. Quote/reply-header backgrounds also use existing surface/text tokens so the new anonymous labels stay legible in dark mode; footer items wrap without splitting the own-anonymous marker.
- Reused `errText`, the existing colour picker, theme tokens, AST route harness and smoke-lib; added feedback_controller to the existing error-translation scanner. No dependencies, replaced modules or archived files.

Modern Web Guidance applied: accessibility — “Manage toggle states” (`aria-pressed`, native button and disabled colour control); forms — “explicitly set `type="button"` on secondary or helper buttons” and “use `aria-describedby` to link inputs with help text or error messages.” Ponytail kept the implementation limited to the approved board scope; writing-for-agents guided the existing CLAUDE API documentation update.
