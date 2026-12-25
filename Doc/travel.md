# Travel Planner

Page `/travel` (every signed-in member). A plan has days, entries, members and a
bill. A plan can also have a public, read-only link: `/travel/shared/<code>`.

## Two ways to share, never the same code

| | Plan ID | Share code |
|---|---|---|
| Looks like | 6 characters, `/t/<id>` | 20 random characters, `/travel/shared/<code>` |
| Who can open it | Anyone signed in | Anyone, signed in or not |
| What it allows | View **and edit** | Read; copy when signed in |
| Who gives it out | Anyone on the trip | The owner only |
| Can be taken back | No | Yes, at once |

The plan ID edits, so it must never appear in anything public. A test checks that
the whole public answer does not contain it.

## Public link

- The owner presses *Publish* on the plan. Other people on the trip only see a
  *Public* tag.
- *Stop sharing* forgets the code. The old link never works again; publishing
  again makes a new one and hides the notes again.
- The page is live: later changes to the plan show up on it.
- It is not listed anywhere, and search engines are told `noindex`.
- **Shown:** who shared it, trip name, number of days, and for each entry its type, times, name
  and address. **Notes** only while the owner's switch is on (off by default).
  **Never:** expenses, members, any username, the plan ID, entries on days
  that were removed from the trip.
- Who shared it is the owner's display name (`shared_by`). Signing up without one
  stores the username there, so a value equal to the username is treated as not
  set: `shared_by` is null and the page leaves the line out. The link-preview
  card does not carry the name.
- The fields are an allowlist (`_PUBLIC_ENTRY_FIELDS` in `travel_db.py`). A new
  column stays private until somebody adds it there on purpose.

## Copying (signed in)

- *Copy whole trip* makes a new plan of your own: same name, days and entries,
  an empty bill, you as the only member.
- *Add to my trip* puts one entry on a chosen day of a plan you own or are on. It
  can add one new day at the end, up to 30 days.
- Notes are copied only while the owner shows them. A copy does not follow later
  changes to the original.

## API

| Method | Route | Auth | |
|---|---|---|---|
| PUT | `/api/travel/plans/<id>/share` | owner | `{enabled, show_notes?}` → `share: {code, show_notes}` |
| GET | `/api/travel/shared/<code>` | public | `plan: {name, num_days, shared_by, entries}`, `no-store` |
| POST | `/api/travel/shared/<code>/copy` | login | 201 `plan` |
| POST | `/api/travel/shared/<code>/entries/<entry_id>/copy` | login | `{plan_id, day_number}` → 201 `entry` |

`GET /api/travel/plans/<id>` adds `is_public` and `public_notes` for everybody on
the trip, and `share` for the owner only.

`PUT /api/travel/plans/<id>` keeps a plan at 30 days (`MAX_DAYS`); one that was
already longer can only shrink.

Errors carry `code`: `INVALID_JSON`, `BAD_SHARE_SETTING`, `BAD_DAY` 400;
`NOT_PLAN_OWNER` 403; `PLAN_NOT_FOUND`, `ENTRY_NOT_FOUND`, `SHARE_NOT_FOUND` 404.
A wrong code and a stopped link give the same answer.

`app.py` serves `/travel/shared/<code>` itself: the normal page with the trip's
name in the link-preview tags (`Backend/Service/share_page.py`). Everybody gets
the same page, because WeChat's in-app browser looks like a crawler.

## Files and tests

- `Backend/Controller/travel_controller.py`, `travel_db.py`; columns in
  [data_storage.md](data_storage.md#table-travel_plans-public-link-columns).
- `frontend/src/pages/TravelPlanner.jsx`, `SharedTrip.jsx`,
  `components/TripShareDialog.jsx`.
- `tests/test_travel_share.py`; live browser check
  `frontend/tests/travel-share-check.mjs`.
