# Holiday themes

On a holiday the shell wears a decoration; the day after, it is gone. Nothing
is switched on by hand and there is no user setting.

Only three places are decorated: the top bar, the sidebar and the sign-in page.
The main content area is never touched.

## Holidays

| id | Days (America/Chicago, both ends included) | Top bar | Sidebar | Sign-in page |
|---|---|---|---|---|
| `christmas` | 21–27 December, every year | Santa's sleigh pulled by reindeer, a thin string of lights | A little snow at the bottom | A small tree on the card's top-right corner |
| `springFestival` | New Year's Eve to the sixth day, listed by year. 2027: 5–11 February | A lion dance hopping along plum-blossom posts with firecrackers bouncing after it, two lanterns, a string of firecrackers going off at each end | Red tone only | A 福 on the card's top-right corner |

Spring Festival also turns the three surfaces red. It does so by giving the
existing tokens (`--accent`, `--accent-text`, `--accent-solid`, `--brand-arch`,
`--sidebar-active`) red values on `.topbar`, `.sidebar` and the sign-in page
only, under `html[data-holiday="springFestival"]`. The content area keeps
the site's green.

**Every year:** add the next year's line to `dates` in `calendar.json`. A year
that is not listed shows nothing. The dates are looked up, not computed.

## How it is built

| File | Role |
|---|---|
| `frontend/src/holiday/config.js` | **The table.** Dates come from `calendar.json`, shared with Flask. One entry per holiday: `id`, its days (`yearly` or `dates` by year) and `load`, a dynamic import of its decoration module. |
| `frontend/src/holiday/active.js` | **The one decision.** `activeHoliday()` returns the id that is on now, or `null`. Pure functions, no React. |
| `frontend/src/holiday/HolidayDecor.jsx` | `<HolidayDecor slot="topbar" />` (also `sidebar`, `login`). Renders nothing on an ordinary day. On a holiday it imports the module and renders the part for its slot inside a wrapper with `aria-hidden` and no pointer events. It also sets `data-holiday="<id>"` on `<html>`. |
| `frontend/src/holiday/<id>/` | The drawings and their CSS. The module exports any of `topbar`, `sidebar`, `login`. |

The mount points are one line each in `Topbar.jsx`, `Sidebar.jsx` and `Login.jsx`.

On an ordinary day no holiday file is downloaded: each holiday is its own
chunk (Christmas: about 16 kB of JS and 6 kB of CSS before gzip).

## Adding a holiday

1. Add the dates to `calendar.json` and the loader to `config.js`. Use `yearly: ['MM-DD', 'MM-DD']` for fixed
   days, or `dates: { 2027: ['2027-02-05', '2027-02-11'] }` for a holiday that
   moves. A year that is not listed has no holiday.
2. Add `frontend/src/holiday/<id>/index.jsx` that exports the parts, and its CSS.
3. Run the checks below. Nothing else changes.

Rules for a decoration:

- Colours of a drawing live in the drawing. Anything that is interface uses the
  existing tokens.
- Movement uses `transform` only and stops under `prefers-reduced-motion`.
- The top bar part must stay in the free space between the menu button and the
  controls on the right. The Christmas sleigh does this by filling that space
  and clipping to it; `christmas/fit.js` sizes the team to the space (two
  reindeer, one on a phone, nothing when it would not fit). The Spring
  Festival scene does the same with `springFestival/layout.js`.
- No visible text, so no i18n keys. If a decoration ever shows words, they go
  through `t()`.

## Preview

Add a parameter to any address:

| Address | Effect |
|---|---|
| `?holiday=christmas` | Show Christmas now |
| `?holiday=none` | Show the ordinary site, even on a holiday |
| `?holiday=auto` (or any other value) | Back to the calendar |

The choice is kept for that browser tab only (`sessionStorage`), because the
app drops the query string on its first redirect. Other people are not affected.

## Checks

```bash
cd frontend
node --test src/holiday/__tests__/active.test.js src/holiday/__tests__/fit.test.js src/holiday/__tests__/layout.test.js
CHROME_PATH='<Chromium>' PLAYWRIGHT_MODULE='<playwright-core/index.mjs>' node tests/holiday-ui-check.mjs
```

The browser check runs every holiday in the table and the `none` state at 390
and 1440, light and dark, English and Chinese: the decoration is present or
absent, no holiday file is requested on an ordinary day, the bar keeps its
height, nothing overflows sideways, every control still takes its own clicks,
the moving part stays inside its track, and nothing moves under reduced motion.
Set `SHOT_DIR` to write screenshots.

## Seasonal arch

Login and Sidebar use the same `components/arch/ArchMark.jsx` as Register.
Register stays plain. The menu uses three moving groups at 40 px high.
Only the current artwork loads. A hidden tab or closed menu pauses it.
Reduced motion keeps the still illustration. Loading failures leave the base SVG.

Chicago seasons begin on March 1, June 1, September 1 and December 1.
Use `?season=spring|summer|autumn|winter|none` on login, a menu page or
`/market`. Unknown values follow the calendar. A holiday always wins.
To see summer during Christmas use `?holiday=none&season=summer`.
The holiday override still belongs to the tab. The season belongs to the URL,
including a local next destination on login. A crawler has no tab storage.

Only the market landing page changes its OG/Twitter image. The four
1200×630 PNGs use the component in reduced motion over the original right-hand
mark. From frontend, run `node tests/arch-check.mjs` with the same browser
environment as the holiday check. Set `EXPORT_CARDS=1` to rebuild the four
product PNGs. Keep SHOT_DIR outside git. The PR workflow uploads
`arch-bay-preview` with screenshots, desktop recordings and five cards.
