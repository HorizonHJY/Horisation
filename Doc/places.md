# Places / 好去处

Member-readable recommendations at `/places` and addressable `/places/:placeId`.
The navigation entry sits in the Social group, after Message Board; guests must sign in.
All authored content is **English only**. Navigation, fields, category/cuisine headings,
errors, and actions follow the selected English/Chinese interface language.

## Reading

- Fixed sections: Restaurants, Trails, Guides. Empty sections are omitted; an empty
  collection shows one empty state.
- Restaurants have cuisine subsections in the server enum's fixed order: Chinese,
  Japanese, Korean, Thai & Vietnamese, American, Mexican, Italian, Brunch & Café,
  Dessert & Drinks, Other. Empty cuisines are omitted and each visible heading counts its cards.
- Within each subsection: highest total first, unrated last, newer first on a tie. The
  unrounded total is compared. The same rule is in `places_db.list_places` and
  `lib/placeGroups.js`. There is no manual order.
- Cards show a 16:9 cover (category icon fallback), title, total (stars and number),
  subtitle, and the price per person or difficulty.
  A cover far from 16:9 (filling would hide more than a tenth: 4:3, square, portrait) is shown
  whole over a blurred copy of itself, on the card and in the detail hero (`FramedPhoto`);
  the price / difficulty badge stays on top. Covers uploaded before the crop dialog need no re-upload.
- Detail: back link, cover, category/cuisine/price/difficulty badges, title, subtitle,
  address/distance/duration, rating, top dishes, summary, and plain-text body with
  preserved line breaks. The address opens a Google Maps search in a new window
  (`lib/maps.js`, shared with the travel planner; no API key).

## Rating

- Restaurants have three parts, 0–5 in half stars, each optional: **price** (value for
  money, not the price per person), **taste**, **portion**.
- The total is the weighted mean: taste 50, price 25, portion 25. **To change the weights,
  edit `RATING_WEIGHTS` in `places_db.py`**; nothing else. The API sends them as
  `rating_weights` for the form's live preview (`lib/rating.js`).
- Parts left empty drop out and the rest are re-weighted. 0 is a rating; empty is not.
- The total cannot be typed. A restaurant with no parts falls back to the single `rating`
  it had before 2026-12-25; the API ignores a new `rating` for restaurants.
- Trails and guides keep the single `rating`.
- Shown to one decimal, sorted unrounded.
- `components/StarRating.jsx`: `StarRating` (read-only) and `StarInput` (a native range
  input behind the stars: arrows, Home/End, Delete to empty; click or tap for halves; a
  lone half star clicked again gives 0). Colours are the `--star-*` tokens in `index.css`.

## Visibility

- Unpublished entries are returned **only** to the `horizon` role. Readers get the
  same 404 for missing and unpublished ids; unpublished cards are marked for Horizon.

## Curating

Only `role === 'horizon'` sees write controls, and every write API independently
requires that exact role (an admin or a user named `horizon` is not sufficient).

- The index header has one **+ Add place** entry. Its large modal starts closed.
- **Import** (index header, `components/PlacesImport.jsx`): paste text, preview, add. One
  restaurant per line, `name | cuisine | address` (`|` or `｜`, address optional). The cuisine
  is its Chinese label, English label or slug from `CUISINES`, any case or width. A name already listed,
  or earlier in the text, is skipped (case, width and spacing ignored); a wrong line is marked
  with its number and reason and does not hold up the rest. New ones are published at once, with
  no cover or rating, in one transaction. At most 200 lines (`MAX_IMPORT`). The server reads the
  text for the preview and again on saving, so sending the same text twice adds nothing.
- The detail header has one **Edit** and one **Delete** entry. Deletion uses the
  shared confirmation dialog. No System Management entry.
- The form has sections: basics, address and price, rating, top dishes, content, cover and
  publishing. Trails show address, distance, duration, difficulty and one rating; guides
  show one rating. Moving an entry out of restaurants clears its restaurant-only fields;
  a single rating from before 2026-12-25 stays, as the entry's own rating.
- Title is required (80 chars); subtitle 80, summary/address 200. Body is plain text.
  Price per person is whole US dollars, 1–9999, optional. Up to three top dishes, 60 chars
  each, empty ones dropped. Distance/duration nonnegative (duration is whole minutes);
  difficulty is `easy|moderate|hard` or null. Published defaults to 1.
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
| GET | `/api/places` (also trailing slash) | login | `categories`, `cuisines`, `rating_weights`, `places` |
| GET | `/api/places/categories` | login | `categories`, `cuisines`, `rating_weights` |
| GET | `/api/places/<id>` | login | `place` or 404 |
| POST | `/api/places` (also trailing slash) | horizon | 201, `place` |
| POST | `/api/places/import` | horizon | body `text`, `save` (default false: preview only); `results`, one per line: `line`, `text`, `status` (`new` / `skipped` / `error`), then `title`, `cuisine`, `address`, or `code` (`BAD_LINE`, `BAD_CUISINE`, `BAD_PLACE`) |
| PUT | `/api/places/<id>` | horizon | `place` (partial update) |
| DELETE | `/api/places/<id>` | horizon | `ok`; removes stored cover |
| POST | `/api/places/<id>/cover` | horizon | multipart `cover`; `place` |
| DELETE | `/api/places/<id>/cover` | horizon | `place` |

Managed ids, author, timestamps, and cover key/URL cannot be set in entry JSON.
A category change must also supply a valid paired cuisine (`null` outside restaurants).
Each place carries `price_per_person`, `rating_value`, `rating_taste`, `rating_portion`,
`top_dishes` (a list), `rating` and the computed, unrounded `score` (null when unrated).
Restaurant-only fields on a trail or guide are `BAD_PLACE`. `link_url`, `price_level` and
`sort_order` were retired on 2026-12-25: not returned, ignored if sent, old data kept.
Validation runs on merged values for PUT, so partial updates cannot bypass it.

Codes: `HORIZON_REQUIRED` (403), `PLACE_NOT_FOUND` (404), `BAD_CATEGORY`,
`BAD_CUISINE`, `BAD_PLACE`, `BAD_IMPORT` (`params.max`), `INVALID_JSON`, `IMAGE_REQUIRED`,
`IMAGE_TYPE`, `IMAGE_TOO_LARGE` (400), `COVER_UPLOAD_FAILED` (502).

## Storage and verification

`Backend/Controller/places_db.py` owns the additive `places` table and
`ix_places_category_sort(category, sort_order)` in the shared `market.db` engine.
`init_places_db()` runs `create_all`, then `_migrate_columns()` adds the 2026-12-25 columns to an
older table. It only adds, takes the write lock first, and is safe to re-run.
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

`frontend/tests/places-import-check.mjs` (same env) walks the import: paste, preview, add, fix the wrong line.

The UI check mocks API data and covers 390/1440 × en/zh × horizon/member ×
light/dark: index grouping, counts, role controls, modal closed by default,
create/edit/confirm-delete, star input by pointer and keyboard, live total, category switching, invalid/failed cover, addressable
detail, unpublished/missing 404, empty state, map link, no overflow,
nonempty roots, zero JavaScript page/console errors, and text contrast ≥4.5:1.
Expected mocked 404/502 network-resource errors are excluded, not JS errors.

**Responsive decision:** use **one card column at 390px** for readable titles and
subtitles. Since 2026-12-24 the desktop list uses the content area like Market
(the page shell gives the full content width; the shared column token
`--card-list-col` in `index.css` is also used by Groups): 320px minimum columns, **four columns at 1440px, five at 1920px**, a lone
card stays one column wide. The detail page keeps its 880px reading width.
First-release report: `Doc/fix-shots/20261219-places/`; 2026-12-25: `Doc/fix-shots/20261225-places-upgrade/verification.md` (screenshots in the PR).
