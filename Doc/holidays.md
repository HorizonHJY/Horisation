# Holiday themes

On a holiday the shell wears a decoration; the day after, it is gone. Horizon
can also set the theme for the whole site by hand (see "Site setting").

Only three places are decorated: the top bar, the sidebar (desktop only) and the sign-in page.
The main content area is never touched.

## Holidays

| id | Days (America/Chicago, both ends included) | Top bar | Sidebar | Sign-in page |
|---|---|---|---|---|
| `christmas` | 21–27 December, every year | Santa's sleigh pulled by reindeer, a thin string of lights | A little snow at the bottom | A small tree on the card's top-right corner |
| `springFestival` | New Year's Eve to the sixth day, listed by year. 2027: 5–11 February | A vermilion lion dancing on plum-blossom posts and turning to face the audience, with firecrackers bouncing after it; it leaps out on the right and in again on the left, round after round. Two lanterns, a string of firecrackers going off at each end | Red tone only | A 福 on the card's top-right corner |

Spring Festival also turns the three surfaces red. It does so by giving the
existing tokens (`--accent`, `--accent-text`, `--accent-solid`, `--brand-arch`,
`--sidebar-active`) red values on `.topbar`, `.sidebar` and the sign-in page
only, under `html[data-holiday="springFestival"]`. The content area keeps
the site's green.

**Every year:** add the next year's line to `dates` in `config.js`. A year
that is not listed shows nothing. The dates are looked up, not computed.

## Site setting

**System → Configuration → Site theme** (`/admin/system#config`), `horizon` only,
on the page and on the server. One choice for everyone, guests and the sign-in
page included; other people see it the next time they open or refresh the site.

| Choice | Stored value | Effect |
|---|---|---|
| Auto (default) | `auto` | The calendar above decides |
| Default | `none` | The ordinary site, also on a holiday |
| A holiday | its `id` | That holiday, until the choice is changed |

Kept in `site_settings` (key `site_theme`), written by `PUT /api/auth/site-theme`.
Every page load reads it in the answer of `GET /api/auth/check-session`, which the
app waits for anyway, so it costs no extra request and nothing flashes. When that
call fails, or the value is not in `config.js`, the calendar decides.

Order: `?holiday=` preview in this tab, then the site setting, then the calendar.

## How it is built

| File | Role |
|---|---|
| `frontend/src/holiday/config.js` | **The table.** One entry per holiday: `id`, its days (`yearly` or `dates` by year) and `load`, a dynamic import of its decoration module. |
| `frontend/src/holiday/active.js` | **The one decision.** `activeHoliday()` takes the site setting and returns the id that is on now, or `null`. Pure functions, no React. |
| `frontend/src/holiday/HolidayDecor.jsx` | `<HolidayDecor slot="topbar" />` (also `sidebar`, `login`). On an ordinary day it renders its `children`, if any (the member's cat, `PetCompanion.jsx`, in the top bar and, as slot `nav`, on the navigation bars: during a holiday the cat stays on `/pet`). On a holiday it imports the module and renders the part for its slot inside a wrapper with `aria-hidden` and no pointer events. It also sets `data-holiday="<id>"` on `<html>`. |
| `frontend/src/holiday/<id>/` | The drawings and their CSS. The module exports any of `topbar`, `sidebar`, `login`. |

The mount points are one line each in `Topbar.jsx`, `Sidebar.jsx` and `Login.jsx`,
plus the cat's `nav` slot in `Sidebar.jsx` and `GlassDock.jsx`.

On an ordinary day no decoration file is downloaded: each holiday is its own
chunk (Christmas: about 16 kB of JS and 6 kB of CSS before gzip).

## Adding a holiday

1. Add an entry to `config.js`. Use `yearly: ['MM-DD', 'MM-DD']` for fixed
   days, or `dates: { 2027: ['2027-02-05', '2027-02-11'] }` for a holiday that
   moves. A year that is not listed has no holiday.
2. Add `frontend/src/holiday/<id>/index.jsx` that exports the parts, and its CSS.
3. Add its name to both dictionaries (`system.theme.<id>`). The switch in System
   Management lists every holiday in the table.
4. Run the checks below. Nothing else changes.

Rules for a decoration:

- Colours of a drawing live in the drawing. Anything that is interface uses the
  existing tokens.
- Movement uses `transform` only and stops under `prefers-reduced-motion`.
- The top bar part must stay in the free space between the menu button and the
  controls on the right. The Christmas sleigh does this by filling that space
  and clipping to it; `christmas/fit.js` sizes the team to the space (two
  reindeer, one on a phone, nothing when it would not fit). The Spring
  Festival scene does the same with `springFestival/layout.js`.
- No visible text in a drawing. If a decoration ever shows words, they go
  through `t()`.

## Preview

Add a parameter to any address:

| Address | Effect |
|---|---|
| `?holiday=christmas` | Show Christmas now |
| `?holiday=none` | Show the ordinary site, even on a holiday |
| `?holiday=auto` (or any other value) | Back to the site setting |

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
It also switches the site theme in System Management. Backend: `tests/test_site_theme.py`.
Set `SHOT_DIR` to write screenshots. `tests/holiday-preview.mjs` records the top bar.
A pull request that touches the holiday files runs both
(`.github/workflows/holiday-preview.yml`) and keeps the result as an artifact.

## Spring Festival lion

Preview with `?holiday=springFestival`. The 60 px bar uses the same inline SVG
at both sizes. The rear and front feet land on adjacent posts. `dancePlan`
alternates short hops (286–340 ms) with two-post leaps (444 ms) where they
fit. Entry and exit take 560 ms each. The lion pauses on the middle pair for
2.44 seconds, turns its head, blinks, shakes its mane and bows. It only
resets after leaving on the right. Keep the gap under 300 ms.

`dancePose` samples one clock for the arc, feet, cloth, face and beard.
`bindLion` applies transforms to SVG groups without a React render per frame.
The clock pauses in hidden tabs. Reduced motion shows the front-facing pose
with all animations stopped. Unmounting or re-laying out cancels the frame
and detaches the listeners. Check the foot positions, headroom, forward
progress and loop boundary in `layout.test.js`.
