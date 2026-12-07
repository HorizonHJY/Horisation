# Market i18n PR-D verification

Scope: the export panel (PNG sheet, rendered image, A4 PDF sheets, format switch, footer buttons, toasts and share text), export dates and numbers through `fmt`, web-font wait before rendering, machine-readable `code` on Market backend error responses (categories, listings, images, reviews, bulk, interest/reserve, wanted, autofill validation, meetups), `errText(d, t, fallbackKey)` in every Market page where `d.error || t(...)` used to be, one orphan CSS comment removed, CLAUDE.md Market section documents the error shape. No new dependencies, no push, no deploy. `AddFriendButton` and `PushPromptBanner` untouched.

## Automated checks

- `cd frontend && npm test`: 28 passed. New: the export surface (`// ── Export Modal` → `// ── Main Component`) joins the bare-English lint with only `Arch Bay` and `horizonyhj.com` allowed; `toLocaleDateString(` and the fixed `en-US` stamp helpers are forbidden in `Market.jsx`; the surface must wait on `document.fonts` and carry `"Noto Serif SC"` in the PNG stack; export keys resolve in both languages; every code emitted by `market_controller.py` / `r2_manager.py` (including the five built from a field name at runtime) has `errors.<code>` text in en and zh; every `errors.*` key is emitted by the backend (no dead translations, `GENERIC` / `LOGIN_REQUIRED` / `INVALID_SESSION` excepted); `errText` order code → server text → fallback key.
- `cd frontend && npm run build`: passed (existing >500 kB chunk warning only).
- `/opt/homebrew/bin/python3.11 -m pytest tests/test_market_i18n.py tests/test_market_error_codes.py tests/test_meetup_lifecycle.py`: 35 passed. New file `tests/test_market_error_codes.py`: an AST scan of every `{'ok': False, …}` literal in the controller (budget: 15 uncoded bodies, all in the six sublet routes plus the AI passthrough, named in `EXCEPTIONS`), plus live requests through the lifted-route harness for listing validation, ownership/state, bulk body + `skipped[].code`, reviews, wanted and meetups asserting status, `code`, unchanged `error` text and `params`.
- CJK ratchet: `pages/Market.jsx` 6 (unchanged: stamps + comments), `pages/MarketWanted.jsx` 0, `pages/MarketMeetups.jsx` 0. No budget raised.
- Backward compatibility: every `error` sentence and HTTP status is byte-for-byte what it was; `code` and optional `params` are additive. `_pause_one` / `_unpause_one` / `_delete_one` / `_parse_wanted_body` return one extra element, all callers updated; `r2_manager.validate_image` keeps its string contract and now wraps `check_image`.

## Browser evidence

Local Vite on `127.0.0.1:5184`, headless Chrome for Testing, every `/api/**` call mocked (no account or backend data touched). en + zh × 390 + 1440, 12 dialog renders plus 8 artefacts:

- `market-d-export-png-<lang>-<w>.png` — dialog with the PNG sheet preview.
- `market-d-export-rendered-<lang>-<w>.png` — dialog after *Create image* (html2canvas output shown in the dialog).
- `market-d-export-render-<lang>-<w>.png` — the html2canvas PNG itself, decoded from the data URL (what the member downloads).
- `market-d-export-pdf-<lang>-<w>.png` — dialog in PDF mode with the scaled A4 preview.
- `market-d-export-a4-<lang>-<w>.png` — the first full-size A4 sheet from the print portal (what the print dialog receives).

`market-d-checks.json`: document scroll width equals the viewport in all renders; no page errors and no `[i18n]` missing-key console errors. `overflow` entries at 390 are the pre-existing horizontal scroll containers (the 420 px PNG sheet inside `overflowX: auto`, the A4 preview inside its scroll box); the `radio`/`name` entry on `export-rendered en 390` is the loading overlay mid-fade. `modalText` / `sheetText` record the localized copy: `December 7, 2026` ↔ `2026年12月7日`, `MARKET · MY LISTINGS` ↔ `集市 · 我的商品`, `LISTED / PAUSED / RESERVED / SOLD` ↔ `在售 / 已下架 / 已预留 / 已售出`, `Page 1 of 4` ↔ `第 1 页，共 4 页`, `Seller / Contact / Views` ↔ `卖家 / 联系方式 / 浏览`, `Pickup · Delivery $3.00` ↔ `自提 · 配送 $3.00`, `Views 1,234` through `fmt.number`.

`market-d-contrast.json`: dialog copy, footer buttons, PDF tags and footer are all ≥ 4.5:1. The only entries below are the A4 sheet's `dt` labels (`Seller / Contact / Views`, `#7a7a7a` on `#fbf9f4`, 4.08:1, 8 pt print labels): pre-existing CSS from the PDF export commit, unchanged here, recorded as P2.

### Chinese glyphs in the export (tofu check)

- Both export paths now `await document.fonts.load('16px "Noto Serif SC"', <sheet text>)` and then `document.fonts.ready` before html2canvas / `window.print()`. Google Fonts serves Noto Serif SC as lazy unicode-range subsets, so loading by the sheet's own text is what guarantees the needed subsets exist before the canvas paints.
- `/tmp/hz-market-d-shots/tofu.mjs`: after the wait, every CJK character of the export copy (39 characters: 导出商品我的商品集市在售已售出已预留已下架自提配送卖家联系方式浏览第页共年月日) was rasterised with the PNG sheet's font stack and compared pixel-for-pixel with the renderer's `.notdef` box (U+0378). Tofu: 0 of 39. 44 Noto Serif SC subset faces reported `loaded`.
- `fontprobe2.mjs`: on a 2D canvas, `"Noto Serif SC", sans-serif` paints CJK identically to `"Noto Serif SC", serif` and differently from bare `sans-serif`, and the full export stack paints identically to `"Noto Serif SC", sans-serif`, so canvas text uses the loaded web font for CJK.
- `fontprobe3.mjs`: html2canvas run on the real sheet's `家具` tag (scale 2, the exact export options) under the live stack, `"Noto Serif SC"` only and `sans-serif` only. Ink pixels / ink width: stack 257 / 41, Noto-only 257 / 41, sans-only 341 / 40. The exported PNG therefore paints CJK with Noto Serif SC, not the system face.
- Visual: `market-d-export-render-zh-*.png` and `market-d-export-a4-zh-*.png` were opened and show real glyphs for every Chinese string (at 11 px the canvas-rendered Noto looks lighter than the DOM preview, which is anti-aliasing, not a different face).
- Caveat: a device with no CJK font and no network could still tofu; the web-font wait is the mitigation, the system CJK face is the fallback. Probe scripts live in `/tmp/hz-market-d-shots/` and are not part of the repo.

## Deviations and notes

- `errText(d, t, fallbackKey)` gained a third argument so each call site keeps its specific sentence (`market.mine.pauseFailed` etc.) when the server sends neither a known code nor text; `errors.GENERIC` is the default. `errText` is re-exported from `i18n/index.jsx`.
- `LISTING_NOT_FOUND` covers both "not found" and "not found or permission denied" (the server never distinguished them); `SELLER_ONLY` covers view/reserve/unreserve. `MEETUP_ALREADY` interpolates the raw status word (`cancelled` / `declined` / `superseded`), so the Chinese sentence shows it in parentheses.
- Share-sheet metadata for the PNG: `title` and `text` now come from `market.export.shareTitle` / `shareText`. The old `text` interpolated the `categoryLabel` function object (a latent bug). File name `arch-bay-listings-YYYY-MM-DD.png` unchanged.
- PDF item dates use `fmt.date(iso)` (medium): `Nov 28, 2026` / `2026年11月28日`; the stamp uses `fmt.date(now, 'long')` + `fmt.time(now)`: `December 7, 2026 · 15:09` / `2026年12月7日 · 15:09`. `fmtDateLong` / `fmtTimeHM` are no longer imported by `Market.jsx`.
- `.pdf-sheet__eyebrow` gained `'Noto Serif SC'` after Playfair so `集市 · 我的商品` is not set in Georgia.
- `index.css`: only the orphan comment `/* Expenses folded by day … */` (no rule followed it) was removed; the neighbouring `.exp-pies` comments stay.
- `CLAUDE.md:202` already described `label_zh` as required; instead a paragraph under `### Market /api/market/` documents the `{ok, code, error, params?}` shape and the two uncoded exceptions.
- `tests/test_market_i18n.py` and `tests/test_meetup_lifecycle.py` lift `_err` alongside the routes they already lift (the harness execs named functions only); no assertions changed.
- Admin-only category errors (`SLUG_LABEL_REQUIRED`, `LABEL_REQUIRED`, `CATEGORY_NOT_FOUND`) got codes too so the scan has fewer exceptions; `errors.LOGIN_REQUIRED` / `INVALID_SESSION` were added so the auth decorator's existing codes translate on Market calls.

## Remaining strings (out of scope)

- `Market.jsx` bare-English scan now reports only the whitelisted `Sold` / `Paused` stamps, `Arch Bay` and `horizonyhj.com`.
- Sublet routes (14 Chinese/English error bodies) and the AI autofill passthrough (`error_kind`, `retryable`) carry no `code`; both are listed in `tests/test_market_error_codes.py::EXCEPTIONS`.
- Shared `PushPromptBanner` (visible in every screenshot) and `AddFriendButton`: separate phase.
- `api.js` network / 503 failures have no `code`; `errText` shows their English text.

No push, no deploy.
