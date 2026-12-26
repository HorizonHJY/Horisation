# Travel Planner

`/travel` has two tabs: **My trips** (signed in) and **Public guides**
(`/travel/guides`, anyone). They are two separate functions:

| | Share a trip | Publish a guide |
|---|---|---|
| How | the 6-character plan ID, `/t/<id>` | *Publish guide* in the trip; it is listed on the site |
| Others can | join the trip and edit it | read it, and copy from it into trips of their own |
| Follows later edits | yes, it is the trip | no, it is a copy until the owner updates it |

The plan ID **edits**. No public response may contain it.

## Publishing

- Only the trip's creator can publish. Copies and new trips are not public.
- A country and a city are required. The countries are the US, common Asian
  destinations and Europe (`COUNTRIES`). In the US the second choice is a state,
  all 50 and D.C. (`US_STATES`). Elsewhere the dialog offers the cities that already
  have a guide in that country, or a new one can be typed (60 characters). Every
  choice can be changed or set back to empty. A guide published under a place no
  longer listed stays readable, and its owner can update it as it is. A cover photo (16:9 crop) and a
  one-line introduction (200) are optional. An empty trip cannot be published.
- One guide per trip. *Update guide* takes a new snapshot; the dialog says when
  the trip has changed since. *Unpublish* removes the guide and its cover.
  Deleting the trip removes its guide too.
- **Shown:** trip name, country, city, introduction, cover, days, times, types, places,
  addresses, the date of the last update and the owner's display name.
- **Never shown:** plan ID, username, members, expenses. An owner without a
  display name (or whose display name equals the username, which is what signing
  up without one stores) is not named.
- **Notes** are left out of the snapshot unless the owner ticks *Show notes*,
  because they often hold booking numbers.
- Entries left on a day that was removed stay out.

An admin or horizon can take a guide down on its page, and put it back. Until
then nobody else sees it, and the owner can neither update nor unpublish it.
Deleting the whole trip still removes it, with the record of the take-down.

## Editing a trip

*Edit trip* (on the trip, and the pencil in the list) changes its name and where it
goes: country, then city or region, shown as 中国 福建 / Fujian, China. Both are
optional until the trip is published. Days and entries are edited on the itinerary.
Whoever could rename a trip before can edit it. The place is `travel_plans.country`
and `city`; publishing writes it to the trip and the guide together, a later change
marks the guide as out of date, and a trip copied from a guide starts with its place.

## Members

The Members tab is Bill Split's panel (`BillMembersPanel.jsx`) on the trip's own
bill, through the same `/api/bill` routes, so the same rules hold: only the creator
renames guests or removes people, and an account may remove itself. The trip and its
bill have one list of people: adding a friend puts the trip in their list, removing
them takes it out, and whoever saved the trip from its link is on the table and can
be given a name to split on.

## Finding a guide

Two dropdowns, country then city (state in the US), that list only places with a
guide, and a Clear button once a country is chosen. There is
no free-text search. The country is stored as an ISO code and named by the
browser in the reader's language (`lib/countries.js`); the city is shown as typed,
so 京都 and Kyoto are two entries.

## Copying (needs an account)

| What | Where it goes |
|---|---|
| Whole guide | a new trip |
| Whole guide | after the last day of a trip of mine |
| One day | a new day after the last one, never into an existing day |
| One entry | a day the trip already has |

"A trip of mine" is one I created or am on. What is already in it does not
change. A day and an entry can also start a new trip. A trip holds at most 30
days (`MAX_DAYS`); a copy that would pass that is refused as a whole. Nothing
links a copy to its guide afterwards.

## API

| Method | Route | Auth | |
|---|---|---|---|
| GET | `/api/travel/plans/<id>/guide` | owner | `guide` for the dialog, or null: `id, country, city, intro, cover_url, show_notes, taken_down, updated_at, outdated` |
| POST | `/api/travel/plans/<id>/guide` | owner | Multipart: `country` (two letters), `city`, `intro?`, `show_notes=1`, `cover?` (file), `remove_cover=1`. Publishes or updates |
| DELETE | `/api/travel/plans/<id>/guide` | owner | Unpublish; safe to repeat |
| GET | `/api/travel/guides/places` | public | `places: [{country, cities}]`, only where there is a guide to read; `countries`, every code one can publish under |
| GET | `/api/travel/guides?country=&city=&offset=` | public | `guides` (24 a page, last updated first), `has_more`. Both filters are exact, ignoring the city's case |
| GET | `/api/travel/guides/<id>` | public | `guide` with `entries` |
| POST | `/api/travel/guides/<id>/copy` | login | `{plan_id?, name?, day?, entry_id?, to_day?}` → 201 `plan: {id, name, num_days, day}`. No `plan_id`: a new trip |
| PUT | `/api/travel/guides/<id>/taken-down` | admin | `{taken_down: bool}` |

`GET /api/travel/plans/<id>` adds `is_public`. `PUT /api/travel/plans/<id>` keeps a
trip at 30 days; one that was already longer can only shrink.

Errors carry `code`: `INVALID_JSON`, `BAD_DAY`, `GUIDE_COUNTRY_REQUIRED`, `GUIDE_CITY_REQUIRED`, `GUIDE_STATE_REQUIRED`,
`GUIDE_TEXT_TOO_LONG`, `GUIDE_EMPTY` and the image codes 400; `NOT_PLAN_OWNER`,
`GUIDE_TAKEN_DOWN` 403; `PLAN_NOT_FOUND`, `ENTRY_NOT_FOUND`, `GUIDE_NOT_FOUND`
404; `PLAN_FULL` 409; `COVER_UPLOAD_FAILED` 502.

## Files and tests

- `Backend/Controller/travel_controller.py`, `travel_db.py`,
  `travel_guide_db.py`; table in [data_storage.md](data_storage.md#table-travel_guides).
- `frontend/src/pages/TravelPlanner.jsx`, `TravelGuides.jsx`, `TravelGuide.jsx`;
  `components/TravelTabs.jsx`, `GuidePublishDialog.jsx`.
- `tests/test_travel_guides.py`; live browser check
  `frontend/tests/travel-guides-check.mjs`.
