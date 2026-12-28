import calendar from './calendar.json' with { type: 'json' }

/**
 * The holiday table: dates shared with the market card live in calendar.json.
 *
 * To add a holiday, add one entry here and one folder with its decorations.
 * Nothing else changes — `active.js` decides, `HolidayDecor.jsx` mounts.
 *
 *   id      also the value of the preview parameter (?holiday=<id>)
 *   yearly  ['MM-DD', 'MM-DD'], first and last day, the same every year
 *   dates   { <year>: ['YYYY-MM-DD', 'YYYY-MM-DD'] } for holidays that move
 *           (lunar ones); a year that is not listed has no holiday
 *   load    dynamic import of the decoration module. It is only called while
 *           the holiday is on, so on an ordinary day none of it is downloaded.
 *           The module exports any of: `topbar`, `sidebar`, `login`.
 *
 * Days are calendar days in America/Chicago, both ends included.
 */
export const HOLIDAYS = [
  {
    id: 'christmas',
    ...calendar.christmas,
    load: () => import('./christmas/index.jsx'),
  },
  {
    // New Year's Eve to the sixth day. Dates are looked up, never computed;
    // add next year's line when the year turns. 2027: New Year is 6 February.
    id: 'springFestival',
    ...calendar.springFestival,
    load: () => import('./springFestival/index.jsx'),
  },
]
