# Web Interface Guidelines Review — frontend/src
Date: 2026-10-03
Commit: be03101 (HEAD == origin/main)
Skill: vercel web-interface-guidelines
Scope: frontend/src/**

Output format: `file:line - issue`.

## Global (index.css)

index.css:335 - `transition: all .15s` → list properties
index.css:652 - `transition: all .15s ease-in-out` → list properties
index.css:902 - `transition: all 0.15s` → list properties
index.css:617 - `outline: none` on focus without focus-visible replacement
index.css:972 - `outline: none` without focus replacement
index.css:1017 - `outline: none` without focus replacement

## Global (index.html)

index.html:5 - viewport lacks `viewport-fit=cover`; full-bleed layout needs env(safe-area-inset-*)
index.html:14 - theme-color `#ffffff` but app has `[data-theme="light"]` + dark default → set to match page bg

## Accessibility — icon-only buttons (highest count)

Pattern: `<button><i className="fa-*" /></button>` with no `aria-label`, and `<i>` not `aria-hidden`.

- components/Sidebar.jsx:118 (logout)
- components/Topbar.jsx:78, 84
- pages/AdminUsers.jsx:212, 307, 325, 369
- pages/TravelPlanner.jsx:168, 173, 339, 468, 482, 485, 566, 586, 671, 678, 697, 701, 741
- pages/BillSplit.jsx:94, 185, 216, 244, 464, 467, 530, 556, 585, 596
- pages/Profile.jsx:144
- pages/Hormemo.jsx:99, 148, 223, 227, 230
- pages/Groups.jsx:151, 187, 192, 195, 201, 253
- pages/Feedback.jsx:58, 94, 100, 298, 309, 335, 351, 368, 419, 428
- pages/CSV.jsx:153, 157
- pages/UserProfile.jsx:44, 94, 98
- pages/SystemManagement.jsx:136, 207
- pages/Tasks.jsx:182, 185, 188, 196, 199, 671, 675, 729
- pages/UnderDevelopment.jsx:16
- pages/fun/OnlineGomoku.jsx:150, 207, 239, 343, 348
- pages/fun/Gomoku.jsx:140, 143

Fix: aria-label on the button; aria-hidden="true" on decorative <i>.

## Accessibility — div/span with click handler (should be <button> / <a>)

- components/Layout.jsx:74 - sidebar-overlay <div onClick> (backdrop; needs keyboard/esc)
- pages/TravelPlanner.jsx:274 - modal backdrop <div onClick>
- pages/Groups.jsx:261, 276, 301 - modal backdrops <div onClick>
- pages/Tasks.jsx:247 - modal backdrop <div onClick>
- pages/fun/OnlineGomoku.jsx:264 - gomoku-cell <div onClick> (needs button + keyboard alt)
- pages/Feedback.jsx:71 - <div onClick> navigation → use <Link>

## Forms — inputs without programmatic label

83 <input> vs 21 htmlFor associations.
- pages/Login.jsx:124,132 - username/password inputs have visible <label> but no htmlFor/id link
- pages/AdminUsers.jsx:244 - search input no label
- pages/Groups.jsx:264,279,304 - inputs no label (placeholder only)
- No `spellCheck={false}` on email/code/username inputs (grep: 0 hits)

## Modals — dialog semantics

Only components/Modal.jsx:114 has role="dialog". The hand-rolled backdrops
(TravelPlanner.jsx:274, Groups.jsx:261/276/301, Tasks.jsx:247) lack role="dialog",
aria-modal, and Esc-to-close; missing `overscroll-behavior: contain` (only 1 in css).

## Media / images

20 <img> tags; verify each has width+height (CLS) and alt. None have loading="lazy"
and none have explicit fetchpriority — grep shows no width/height attributes on most.
- pages/Market.jsx:1128,2197,742 - listing photos: add width/height + loading="lazy"

## Locale / i18n

- pages/Friends.jsx:899 - `toLocaleTimeString('zh-CN', ...)` hardcoded locale (already uses Intl, ok) but review mixed zh-CN/en-US usage for consistency
- pages/BillSplit.jsx:212,241,328 - hardcoded `$` + toFixed(2) → use Intl.NumberFormat('en-US',{style:'currency'})
- pages/Market.jsx - 74 hardcoded `$` occurrences → Intl.NumberFormat

## Content / copy

- pages/AdminUsers.jsx:244 - placeholder "Search users..." → use `…`
- pages/Tasks.jsx:417 - placeholder ends with "..." → `…`
- Mixed zh/en copy across pages (ok if intentional, but title-case rule differs)

## Animation

Good: prefers-reduced-motion handled (index.css:125,2339,2349; Tarot.jsx:353).
Fix the three `transition: all` above; ensure tilt/parallax loops (Tarot, FlowerCanvas,
OnlineGomoku) stop under reduced-motion.

## Pass / already good

- aria-live present on toasts (Friends.jsx:546, Market.jsx:80) and Tarot status
- focus-visible used 17x
- tabular-nums used for time columns
- autocomplete on auth fields (Login, Register, Profile)
- svg/transform-origin in Tarot reviewed previously

## Priority order (suggested)

1. Icon-only button aria-labels (biggest a11y win, mechanical)
2. Modal backdrops → role="dialog" + Esc + overscroll-behavior
3. `transition: all` → explicit props; `outline:none` → focus-visible ring
4. Input label associations (Login first)
5. Intl.NumberFormat for currency
6. img width/height + lazy
