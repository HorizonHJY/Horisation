# Market export (PNG-only) checks

Run Vite with `npm run dev -- --host 127.0.0.1 --port 5187`, then:

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/export-png.mjs
```

Covers the Export dialog in en + zh at 390 + 1440 with `navigator.canShare`
forced false and true. The dialog has no PNG/PDF toggle, no PDF sheet DOM,
no Print and no Generate again. The card lists active listings only (sold,
paused and reserved rows are checked to be absent), shows
`horizonyhj.com/u/<username>` under the Arch Bay wordmark, carries no seller
name, view count or date, draws only the first photo (object-fit cover) with
a `+N` badge when the listing has more, and uses the agreed delivery wording
(`可自提 · 配送费 {fee}` / `可免费配送`, `Pickup · Delivery {fee}` /
`Free delivery`). The raster is 2× (840 px for the 420 px card) at both
widths. Footer is one row (same top edge, no overflow): at 390 only the
green Save / Share image; at 1440 with file share an outline Download image
beside the green Save / Share; at 1440 without file share a green Download
image. Download buttons must produce real PNG bytes and never reach
`navigator.share`; Save / Share on the phone reaches it exactly once with a
PNG, or falls back to a download when the phone cannot share files. The
My Listings share-link toast must render inline (`.app-toast--inline`,
`position: static`) as the element right after the tab bar, inside the
content box. Failure paths: a `document.fonts.load` that never resolves
clears the loading overlay in ~3.5 s with the image still produced; a stuck
html2canvas (photo request never answered, limits shrunk via the dev-only
`window.__exportLimits`) ends in the in-dialog "took too long" error with the
overlay cleared and the dialog usable; closing mid-generation releases the
overlay at once and shows nothing afterwards. Writes `export-png-*.png` and
`export-png-checks.json` to `SHOT_DIR`. The real iOS share sheet is not
reachable headlessly; the loading overlay sits above the dialog, so the
cancel check dispatches the close event directly (what unmounting does).
`(pointer: coarse)` is part of the mobile query but is not emulated here;
the 390 viewport exercises the `max-width: 640px` half.

# Loading overlay checks

Run Vite with `npm run dev -- --host 127.0.0.1 --port 5181`, then:

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
node tests/loading-overlay.mjs
```

An already installed Playwright can be used; it is not a production dependency.
`TEST_URL` overrides the server URL; `SHOT_DIR` overrides `/tmp/hz-loading-shots`.
All API calls in the real-page checks are mocked. No account or production data is modified.

Coverage: fast success/rejection without flashing, immediate interaction lock,
150 ms delay, 500 ms minimum measured from appearance, concurrent requests finishing
out of order, per-call timing, a request joining during the minimum-visible tail,
modal/overlay scroll locks closing in either order, scroll restoration, unmount
cleanup, custom animation, reduced-motion static replacement, Escape behavior,
real Profile account saves at 390/1440 in light/dark, card centering, WCAG text
contrast, and repeated pointer/keyboard activation producing only one write.

## Component API

`LoadingProvider` accepts `delayMs=150`, `minMs=500`, and an optional React-node
`animation` (default `HandLoader`). `useLoading()` exposes:

- `withLoading(promise, { label, delayMs, minMs })`: preserves the promise's result
  or rejection, releasing its own counter entry in `finally`.
- `show(label?, { delayMs, minMs }?)`: increments the counter and returns a token.
- `hide(token?)`: releases that entry, or the most recently added entry if omitted.

The visible overlay remains until all entries finish and the minimum-visible
period expires. Background interaction is disabled even during the initial delay.
Promise settlement is not artificially delayed by the minimum-visible period.

Only blocking writes use this API. Keep initial/list loads inline, and do not
wrap chat sends or cancellable AI waits.

## Scope and review notes

Migrated the section 2 operations for these pages: Market create/edit/bulk/image
export and Wanted create, Sublets create/edit, FX create, Profile account save
and uploaded avatar. Other pages and per-item toggles remain unchanged.

Independent Claude Sonnet review: no P1; P2 delayed-scroll-lock feedback was
fixed by engaging the shared lock only when the mask becomes visible. P2
suggestions to cover FX edits, Profile contact/password/preset-avatar saves,
and individual Market status/review/delete operations are deferred: they are
not in this job's section 2 call-site list. Add them in a separately scoped pass.
The deterministic timer checks resume real time before subsequent rendering
checks; screenshots use mocked APIs, not production writes.
