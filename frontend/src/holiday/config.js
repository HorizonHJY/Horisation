/**
 * The holiday table: the one place a holiday is declared.
 *
 * To add a holiday, add one entry here, one folder with its decorations and its
 * name in the two dictionaries (`system.theme.<id>`). Nothing else changes —
 * `active.js` decides, `HolidayDecor.jsx` mounts, System → Configuration lists it.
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
    yearly: ['12-21', '12-27'],
    load: () => import('./christmas/index.jsx'),
  },
  {
    // New Year's Eve to the sixth day. Dates are looked up, never computed;
    // add next year's line when the year turns. 2027: New Year is 6 February.
    id: 'springFestival',
    dates: {
      2027: ['2027-02-05', '2027-02-11'],
    },
    load: () => import('./springFestival/index.jsx'),
  },
]
