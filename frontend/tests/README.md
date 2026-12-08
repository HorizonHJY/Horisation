# Market export share checks

Run Vite with `npm run dev -- --host 127.0.0.1 --port 5187`, then:

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/export-share.mjs
```

Covers the Export dialog in en + zh at 390 + 1440: Create image → "Image
ready" block + green Save / Share image → file handed to `navigator.share`
(390, mocked) or downloaded (1440); Generate again; PDF tab → Generate PDF →
"PDF ready" block + green Share / Save PDF with Print kept as the secondary
button; the PDF bytes are checked for page count, A4 aspect and a non-blank
page 1 that contains the photo; a cancelled share (AbortError) must not
toast. Writes `export-share-*.png` and `export-share-checks.json` to
`SHOT_DIR`. The real iOS share sheet is not reachable headlessly.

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
