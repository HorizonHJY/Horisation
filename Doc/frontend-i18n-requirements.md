# Frontend i18n Requirements

Every new or changed user-facing page or component in `frontend/src/` must
clear this checklist before it ships. English and Simplified Chinese are the
two supported languages; the member switches between them from the Topbar
globe or Profile → System Settings, and the choice is remembered on
`users.lang`.

## Acceptance checklist

1. **One dictionary.** All UI copy comes from `frontend/src/i18n/en.js` and
   `frontend/src/i18n/zh.js`, read through `t(key, vars?)` from the
   `useI18n()` hook (`import { useI18n } from '../i18n'`). No second
   dictionary, no hard-coded English or Chinese UI strings — including JSX
   text nodes and `aria-label` / `title` / `placeholder` / `alt` / `label`
   attribute values.
2. **Keys are stable and nested.** New keys live under a namespace that
   matches the surface (`home.*`, `weather.*`, `push.*`, `market.*`, …).
   English plural keys use the `_one` / `_other` suffixes; Chinese uses the
   base key.
3. **Formatting goes through `fmt`.** Dates, times, numbers and money are
   rendered with `fmt` from the same hook (`fmt.weekdayDate`,
   `fmt.dayTime`, `fmt.money`, …). No `toLocaleDateString('en-US', …)`
   calls, no local `$${n}` helpers — the Fx page's USD-only money formatter
   is the one shared helper.
4. **Switch without a reload.** At 390 px and 1440 px, flipping the
   language from the Topbar must repaint every string on the surface
   without a page reload. State (filters, scroll position, modals) must
   survive the switch.
5. **CJK ratchet.** The file's entry in `scripts/i18n-budget.json` goes
   down (or stays at 0) with every PR that migrates strings. Never raise a
   number without a reason in the PR description. New files are covered by
   `default: 0`, so a new page must start with zero CJK lines and read
   every Chinese string from the dictionary.
6. **Lint the migrated file.** Add the file path to the `LINTED_FILES`
   array in `frontend/src/i18n/__tests__/dict.test.js` once it is fully
   migrated; the bare-English lint then guards against regressions.
7. **Error codes, not sentences.** Backend failure responses stay
   `{ok:false, code, error, params?}`; the client looks up
   `errors.<CODE>` in the dictionary via `errText(resp, t)`. Server-side
   translation is not used.
8. **Verify.** `npm test` and `npm run build` both pass; the page has been
   opened in both languages at 390 px and 1440 px and the screenshots are
   attached to the PR, not committed (`CLAUDE.md` 文档规则 5).

## Related rules

- `PRODUCT.md` → "Language" (the user-facing commitment).
- `CLAUDE.md` → 开发宪法 #6 (the engineering rule).
