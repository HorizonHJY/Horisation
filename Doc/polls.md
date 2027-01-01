# Home feature voting / 首页功能投票

One poll at a time on the Home page. Horizon publishes it from System
Management → Announcements (`/admin/system#notices`); every signed-in member can vote once.

## Rules

- One active poll. No editing after it is published; close it and create another.
- **Single or multiple choice**, chosen when publishing (`multiple`, default single).
- **2 to 6 fixed options.** Each member can also write in one option (up to 80
  characters). It becomes an option everyone can pick. On a multiple-choice poll it
  can be sent together with existing options.
- One ballot per person, sent once, never changed.
- Counts are hidden until you have voted; Horizon always sees them.
- Anonymous: who picked what never leaves `poll_db`, not even for Horizon.
- Deadline 1 to 720 hours (default 168). An expired poll closes on the next read or vote.

## Counting

`total_votes` is the number of **people** who voted. Each option's percentage is the
share of those people who picked it. On a multiple-choice poll the options can add up to
more than the total and more than 100%, and the results say so.

## Tables

| Table | Holds |
|---|---|
| `polls` | question, status, deadline, `multiple` (0 for every poll created before 2026-12-25) |
| `poll_options` | fixed options and members' own (`is_custom`) |
| `poll_votes` | one row per person per poll, `UNIQUE(poll_id, username)`. `option_id` is the choice, or the first choice of a multiple-choice ballot |
| `poll_vote_extras` | the second and later choices of a multiple-choice ballot, linked by `vote_id` |

To count votes from the raw tables, add `poll_votes` and `poll_vote_extras`.

The extra choices have their own table so that `poll_votes`, its unique constraint and
every vote already cast stay untouched. `_migrate_multiple` adds the one new column at
startup, only when it is missing. Going back to older code is safe: it reads the same
tables and only misses the extra choices.

## API

| Method | Route | Who | Body |
|---|---|---|---|
| GET | `/api/polls/current` | login | |
| POST | `/api/polls/<id>/vote` | login | `{option_ids?: [], text?}`; the older `{option_id}` still works |
| GET | `/api/admin/polls` | horizon | |
| POST | `/api/admin/polls` | horizon | `{question, options: [2–6], multiple?: bool, duration_hours?}` |
| POST | `/api/admin/polls/<id>/close` | horizon | |
| DELETE | `/api/admin/polls/<id>` | horizon | |

A poll carries `multiple`, `my_votes` (every option you picked) and `my_vote` (the first
one, kept for pages loaded before multiple choice). More than one choice on a
single-choice poll is 400 `VOTE_SINGLE_ONLY`; a non-boolean `multiple` is 400
`MULTIPLE_INVALID`; fewer than 2 or more than 6 options is 400 `OPTIONS_COUNT`.

## Files

`Backend/Controller/poll_db.py` (all rules), `poll_controller.py`,
`frontend/src/components/PollCard.jsx`, `PollsSection` in
`frontend/src/pages/SystemManagement.jsx`. Tests: `tests/test_polls.py`.
