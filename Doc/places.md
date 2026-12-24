# Places / 好去处

Member-readable recommendations at `/places` and addressable `/places/:placeId`.
The navigation entry sits in the Social group, after Groups (menu only, not on the phone's bottom switcher); guests must sign in.
All authored content is **English only**. Navigation, fields, category/cuisine headings,
errors, and actions follow the selected English/Chinese interface language.

## Reading

- Fixed sections: Restaurants, Trails, Guides. Empty sections are omitted; an empty
  collection shows one empty state.
- Restaurants have cuisine subsections in the server enum's fixed order: Chinese,
  Japanese, Korean, Thai & Vietnamese, American, Mexican, Italian, Brunch & Café,
  Dessert & Drinks, Other. Empty cuisines are omitted and each visible heading counts its cards.
- Within each subsection: `sort_order ASC, created_at DESC`.
- Cards show a 16:9 cover (category icon fallback), title, subtitle, and price or difficulty.
  A cover far from 16:9 (filling would hide more than a tenth: 4:3, square, portrait) is shown
  whole over a blurred copy of itself, on the card and in the detail hero (`FramedPhoto`);
  the price / difficulty badge stays on top. Covers uploaded before the crop dialog need no re-upload.
- Detail: back link, cover, category/cuisine/price/difficulty/rating badges, title,
  subtitle, address/distance/duration/external link, summary, and plain-text body with
  preserved line breaks. External links use `noopener noreferrer`.
- Unpublished entries are returned **only** to the `horizon` role. Readers get the
  same 404 for missing and unpublished ids; unpublished cards are marked for Horizon.

## Curating

Only `role === 'horizon'` sees write controls, and every write API independently
requires that exact role (an admin or a user named `horizon` is not sufficient).

- The index header has one **+ Add place** entry. Its large modal starts closed.
- The detail header has one **Edit** and one **Delete** entry. Deletion uses the
  shared confirmation dialog. No System Management entry.
- Category determines optional fields: restaurants require cuisine and may have
  price/rating; trails may have distance/duration/difficulty; guides have prose/link.
- Title is required (80 chars); subtitle 80, summary/address 200, URL 500. Body is
  plain text. Price is 1–4, rating 0–5 in 0.5 steps, distance/duration nonnegative
  (duration is whole minutes); difficulty is `easy|moderate|hard` or null.
- Sort order is a signed whole number (default 0); published defaults to 1.
- Exactly one optional JPG/PNG cover, at most 5 MiB. Upload/replace/remove lives
  inside the form. Picking a file opens the shared 16:9 crop dialog
  (`ImageCropModal`); the cropped JPEG is what gets uploaded, and the detail hero
  shows that whole 16:9 picture (detail column 880px, no height cap). The shared `r2_manager.validate_image` / upload path is reused.
- Save entry first, then cover. A failed cover update **keeps the saved entry**
  and shows a translated toast; edit to retry. Replacement saves the new R2 key
  in SQLite before deleting the old object; a DB failure deletes only the new
  object. Removing a cover or deleting an entry commits SQLite before R2 cleanup.
  Cleanup errors are logged and do not undo the committed change.

## API

All responses include `ok`. Errors include stable `code` and English `error`;
image errors can include translation `params`.

| Method | Path | Access | Response |
| --- | --- | --- | --- |
| GET | `/api/places` (also trailing slash) | login | `categories`, `cuisines`, `places` |
| GET | `/api/places/categories` | login | `categories`, `cuisines` |
| GET | `/api/places/<id>` | login | `place` or 404 |
| POST | `/api/places` (also trailing slash) | horizon | 201, `place` |
| PUT | `/api/places/<id>` | horizon | `place` (partial update) |
| DELETE | `/api/places/<id>` | horizon | `ok`; removes stored cover |
| POST | `/api/places/<id>/cover` | horizon | multipart `cover`; `place` |
| DELETE | `/api/places/<id>/cover` | horizon | `place` |

Managed ids, author, timestamps, and cover key/URL cannot be set in entry JSON.
A category change must also supply a valid paired cuisine (`null` outside restaurants).
URL is optional but, when supplied, must be an absolute HTTP(S) URL with a hostname;
control/whitespace characters, backslashes and malformed ports are rejected.
Validation runs on merged values for PUT, so partial updates cannot bypass it.

Codes: `HORIZON_REQUIRED` (403), `PLACE_NOT_FOUND` (404), `BAD_CATEGORY`,
`BAD_CUISINE`, `BAD_URL`, `BAD_PLACE`, `INVALID_JSON`, `IMAGE_REQUIRED`,
`IMAGE_TYPE`, `IMAGE_TOO_LARGE` (400), `COVER_UPLOAD_FAILED` (502).

## Storage and verification

`Backend/Controller/places_db.py` owns the additive `places` table and
`ix_places_category_sort(category, sort_order)` in the shared `market.db` engine.
`init_places_db()` uses idempotent `create_all`; there is no migration of existing tables.
R2 covers use the `places/` prefix. See [data storage](data_storage.md#table-places).

```sh
/opt/homebrew/bin/python3.11 -c 'from Backend.Controller.market_db import init_db; init_db()'
/opt/homebrew/bin/python3.11 -m pytest tests -q -p no:cacheprovider
cd frontend
npm test
npm run build
# From the repo root (starts isolated Vite with the shared fake socket):
CHROME_PATH='<full Chromium executable>' PLAYWRIGHT_MODULE='<installed Playwright module>' node frontend/tests/places-ui-check.mjs
```

The UI check mocks API data and covers 390/1440 × en/zh × horizon/member ×
light/dark: index grouping, counts, role controls, modal closed by default,
create/edit/confirm-delete, category switching, invalid/failed cover, addressable
detail, unpublished/missing 404, empty state, external links, no overflow,
nonempty roots, zero JavaScript page/console errors, and text contrast ≥4.5:1.
Expected mocked 404/502 network-resource errors are excluded, not JS errors.

**Responsive decision:** use **one card column at 390px** for readable titles and
subtitles. Since 2026-12-24 the desktop list uses the content area like Market
(the page shell gives the full content width; the shared column token
`--card-list-col` in `index.css` is also used by Groups): 320px minimum columns, **four columns at 1440px, five at 1920px**, a lone
card stays one column wide. The detail page keeps its 880px reading width.
Screenshots and report: `Doc/fix-shots/20261219-places/`.

**Release boundary:** local implementation on `feat/places`, base `1c5b984`.
No `release.json` bump, push, merge or deployment. Database-reviewer and independent
Fable review are parent-owned gates before consolidation. This document does not
claim an external review verdict or production verification.
