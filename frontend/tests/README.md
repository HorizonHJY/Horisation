# Closed-loop gates (run before every ship)

Four checks that need no Flask and no account: a mocked session (`horizon`,
with `role_info.permissions: ['admin']` so every guard opens) and the fake
`socket.io-client` from `tests/vite.chatpill.config.js`. The two browser
gates start Vite themselves on 5197 (`SMOKE_PORT` overrides; `TEST_URL`
points them at a server you already run) and share `tests/smoke-lib.mjs`.

```sh
npm test                 # unit tests + the i18n shadow lint
npm run test:shadow      # tests/i18n-shadow-check.mjs alone
PLAYWRIGHT_MODULE=/abs/path/to/playwright-core/index.mjs \
CHROME_PATH=/abs/path/to/chromium \
npm run test:routes      # tests/route-smoke.mjs
npm run test:interaction # tests/interaction-smoke.mjs
npm run test:gates       # all three in a row
node ../scripts/check-deploy.mjs --url https://<host> --sha $(git rev-parse HEAD) --wait 120
```

`PLAYWRIGHT_MODULE` may be omitted when `playwright-core` or `playwright`
resolves from `frontend/`; `CHROME_PATH` may be omitted when Playwright has
its own browser download. Playwright is not a dependency of the app.

**Route smoke** parses every `<Route path>` in `src/App.jsx` (params filled
from its `PARAMS` table; a param with no sample is printed under SKIPPED,
never dropped) and loads each at 390 and 1440. Pass = the page landed on
the requested path (only `/`, `/t/:planId` and `*` are allowed to redirect,
to the destinations in `REDIRECTS`), zero `pageerror`, zero `console.error`
(a `Failed to load resource` line is counted in its own `res404` column, not
as a failure) and a non-empty `#root`. The sample seller / profile is `mia`,
not the mocked viewer, so `/market/u/:seller` renders the seller overlay
instead of bouncing to the own-listings tab. `/login` and `/register` run
logged out, because they are `PublicOnlyRoute`. A load timeout gets one
retry and says so in the detail column; a second miss fails. Prints a
PASS/FAIL table, exits 1 on any FAIL. `--only /tarot,/home` narrows it.

**Interaction smoke** at 390 and 1440: daily (home-page daily card with the
reveal POST mocked to 500: flips within 150 ms, exactly one POST, a second
click sends none, the unsent flip is parked under the person's key and
re-sent once on reload); tarot (tap the deck, take three cards,
three labelled entries, no error: the path the `pick` shadow broke); chat
(open the Mia conversation with its contact card, type and send, echo swaps
the pending bubble, open and close the + panel); boundary (the dev server's
`src/pages/Feedback.jsx` is swapped for a component that throws, so
`/feedback` must show the ErrorBoundary fallback with title, Reload button
and error id, log to `console.error`, and send no POST while
`REPORT_CLIENT_ERRORS` is off). `--only tarot,chat,boundary` narrows it.

**i18n shadow lint** (`node`, no deps; also part of `npm test`, replacing
the old `pickShadow.test.js`): any file that imports a name from `…/i18n`
or a file under it (`…/i18n/dict.js`, where `translate` comes from) and
declares a `const/let/var/function/class` or destructured local of the same
name fails. It first proves itself on `tests/fixtures/i18n-shadow/Bad.jsx`
(the Tarot `pick` regression shape, a renamed import, a `translate` from
`dict.js`) and `Good.jsx`, then scans `src/`. Comments and
strings are blanked before matching; function parameters are out of scope.

**ErrorBoundary** (`src/components/ErrorBoundary.jsx`, wrapped around
`<App />` in `main.jsx`): readable fallback (dict keys `errorBoundary.*`),
Reload, an error id of the form `<time36>-<4 chars>`, `console.error` with
that id. The POST to `/api/client-errors` is written but behind
`REPORT_CLIENT_ERRORS = false` because Flask has no such route yet; flip the
constant when the endpoint lands (payload shape is in `report()`).

**check-deploy** (`scripts/check-deploy.mjs`): fetches `<url>/api/version`,
compares `release.git_sha` with `--sha` on the shorter length (≥ 7), exits
0 on match, 1 on mismatch, 2 on usage or network error; `--wait N` polls
every `--interval` seconds (default 5) through a backend restart. Both must
be non-negative numbers (else exit 2), and a wait during which `/api/version`
never answered is exit 2, not 1.

# Market export (server PNG) + public profile checks

The share card is drawn by Flask (`GET /api/market/export-card.png`,
`Backend/Service/export_card.py`), so these checks run against a real stack,
not a mocked API. macOS holds port 5000 for AirPlay, so Flask goes on 5100
and Vite proxies there through `tests/vite.check.config.js`.

```sh
# 1. sample photos for the seeded listings (any static server)
python3 -m http.server 5199 --bind 127.0.0.1 --directory /path/with/lamp,chair,desk,shelf.jpg
# 2. seed users + listings into _data/market.db, then Flask on 5100
LOCAL_DEV=1 python3 frontend/tests/seed-export-check.py http://127.0.0.1:5199
LOCAL_DEV=1 python3 -c "from app import app, socketio; socketio.run(app, host='127.0.0.1', port=5100, allow_unsafe_werkzeug=True)"
# 3. Vite proxying /api to 5100
cd frontend && API_PORT=5100 npx vite --config tests/vite.check.config.js --host 127.0.0.1 --port 5187
# 4. the checks
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/export-server-check.mjs
```

The seed creates `seller` / `seller-pass` with two active listings (one with
three photos, one with none), one reserved (held for `viewer`), two sold and
one paused; `viewer` / `viewer-pass` and `nobody` have nothing listed.

Export, en + zh at 390 + 1440, `navigator.canShare` forced false and true:
Create image requests `/api/market/export-card.png?lang=<dialog lang>` with
the session cookie and gets `image/png`, 840 px wide; the dialog shows it
from a `blob:` URL; the pending copy names the active count; the footer is
one row (390: green Save / Share only; 1440 with file share: outline Download
+ green Save / Share; 1440 without: green Download); Download yields real PNG
bytes named `arch-bay-listings-YYYY-MM-DD.png`, never reaches
`navigator.share`, and the preview survives it; Save / Share on the phone
reaches the share sheet once with a PNG; closing mid-fetch is a real click on
Close (progress shows inside the dialog, no loading overlay may cover it) and
leaves no error; a guest gets 401. PDF is the default format: Create PDF gets
`application/pdf` with `private, no-store` and a dated filename, the dialog
shows file name / listings / pages / size and an Open link, and the file is
saved as `export-server-listings-<lang>.pdf`. The mocked companion,
`tests/export-pdf-check.mjs` (no backend: `node tests/export-pdf-check.mjs`),
covers en + zh at 390 + 1440: PDF default and remembered format, the ready
summary, share / open / download per device, Export selected sending only the
active ids, a refusal shown inside the dialog, and Close aborting the request. The PNGs themselves are
written as `export-server-card-<lang>-<w>.png` for eyeballing (active rows
only, +N badge, placeholder tile, wrapped CJK/Latin with ellipsis).

Profile `/u/seller` at 390 + 1440: cards in server order (active, reserved,
active, sold, sold), paused absent, sold cards wear `.market-card__img--sold`
+ the white rotated Sold stamp + the Sold badge, no contact text on any card,
heading "Listings", `/u/nobody` shows "No listings yet.". The guest API
response withholds `contact` on sold rows and `reserved_for` everywhere.

Writes `export-server-*.png`, `profile-sold-*.png` and
`export-server-checks.json` to `SHOT_DIR`. The old html2canvas-era script is
in `_archive/frontend-tests/export-png.mjs`.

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

# Market / Wanted filter sheet checks

Same stack (Flask 5100, Vite 5187), its own seed. The worktree's `_data/`
is gitignored, so a fresh checkout gets a fresh database; never point this
at the production file.

```sh
LOCAL_DEV=1 python3 frontend/tests/seed-filter-check.py
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/filter-ux-check.mjs
```

The seed creates `filterseller` with six active listings over the four
conditions, both delivery attributes and four categories (one older than
the just-listed window) and `filterbuyer` (role horizon, for zh) with three
open Wanted posts (any / new / used). Signed in as `filterbuyer`, en + zh,
390 + 1440: one Filters button on the search row and no inline or
horizontal-scroll filter bar; the sheet is a dialog (focus inside, Tab
wraps, Escape closes) with Category / Condition / Delivery / Quick in that
order and Brand new under Condition only; on 390 it is full height with
Apply in view. Picking then Escape changes nothing (URL, chips, grid);
picking Brand new + Pickup then Apply gives `?cond=new&del=pickup`, two
chips, Filters (2) and exactly the two matching cards; a chip's × drops one
param; Reset + Apply yields a clean URL; `?cond=new&cat=furniture&new=1`
hydrates three chips and one card. Pressed pill and count badge contrast
≥ 4.5:1. Wanted keeps its sub-tabs, offers two radio groups, filters to the
one used post, shows the filtered empty state with Clear filters. Writes
`filter-ux-browse-*`, `filter-ux-sheet-*`, `filter-ux-applied-*`,
`filter-ux-wanted-*`, `filter-ux-wanted-sheet-*`, `filter-ux-wanted-empty-*`
and `filter-ux-checks.json`.

# Navigation, invite codes, profile groups + guest detail checks

Same stack as the export checks (seed, Flask 5100, Vite 5187). The admin
part also wants a long user table (20+ rows) so the quick-link scroll can
be proven, and signs in as `horizon` / `horizon` (the local default admin).

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/nav-profile-check.mjs
```

Navigation (en + zh, signed in): on Market the Market label is listed exactly
once and active, in the sidebar at 1440 and in the bottom bar at 390. Admin
(390 + 1440): the Invite Codes quick link scrolls the section into view; a
duplicate code gets 409 and the modal stays open with the server message
inside; the code is trimmed before sending; a good create closes the modal
(no backdrop left), refreshes the table, scrolls to it and resets the form.
Profile (`/u/seller`, guest en + viewer en/zh, 390 + 1440): Listings 3 /
Sold 2 with the right statuses, no collapse toggle, no `¥`; a card opens
the read-only detail via `?track=0` with gallery, prices, category,
condition, delivery, description, seller and status; no contact text, no
member-only buttons, no redirect; sold detail withholds contact. Creates
and deletes its own `chk-*` invite codes. Writes `nav-fix-*`,
`invite-fix-*`, `profile-detail-*` and `nav-profile-checks.json`.

# PWA auto-refresh check

Needs `npm run build` first; serves `dist` on its own port (5191) with no
Flask or Vite behind it. The shell probe (`/?shell=<ts>`) is intercepted to
report an invented build id, while the document keeps serving the real one,
so the worst case is covered: an update the reload can never reach.

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
SHOT_DIR=../Doc/fix-shots/YYYYMMDD \
node tests/pwa-refresh-check.mjs
```

Five scenarios, each in a fresh context so `sessionStorage`, the Cache API
and the service worker cannot leak between them. Document loads are counted
with `page.on('load')`; a client-side router navigation is not a reload.
Visible and idle: exactly one reload, same path and query plus `_v=<build>`,
Cache API emptied, guard written, then banner only and no second reload.
Typing: no reload, the typed text survives, banner shown, reload happens on
the next focus change after the field is left. Focused but empty: reloads
anyway. Nothing new: no reload, no banner, no query added. Chained: a reload
that lands releases the guard, so the next deployment refreshes too. Writes
`pwa-refresh-banner-390.png` and `pwa-refresh-typing-390.png`.

# Friend chat iPhone safe-area check

Same mocked stack as the composer / pill checks (Vite 5193 with
`tests/vite.chatpill.config.js`).

```sh
npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5193
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
node tests/chat-safearea-check.mjs
```

Headless Chromium has no notch, so the script sets a 34px bottom inset through
CDP `Emulation.setSafeAreaInsetsOverride` and proves it took with a probe whose
height is `env(safe-area-inset-bottom)`. 390 light/dark: the open pane's
padding-bottom is 8px (`min(8px, env(...))`), the composer sits 8px above the
pane bottom versus 34px under the replayed 1.0.24 rule; the '+' panel ends at
the same 8px line; the new-message pill stays above the composer; nothing
overflows. Inset 0 (Android) stays at 0px; 1440 is identical with or without
the inset.

# Friend chat iPhone keyboard check

Same mocked stack (Vite 5193 with `tests/vite.chatpill.config.js`).

```sh
npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5193
PLAYWRIGHT_MODULE=/absolute/path/to/playwright-core/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
node tests/chat-keyboard-check.mjs
```

One number sizes the phone chat pane: `visualViewport.height`, published by
Friends.jsx as `--vvh` (pane height = `--vvh` − topbar). Headless Chromium
has no on-screen keyboard, so the keyboard is simulated at the source: an
init script overrides `VisualViewport.prototype.height` / `offsetTop` /
`scale` and the check dispatches a real `resize` / `scroll` event on
`window.visualViewport`, so the Friends.jsx listener publishes `--vvh`
itself. The iOS "reveal the focused input" scroll is simulated with
`window.scrollTo(0, 200)`, a real `focus()` on the composer and the photo
file input, and a 100px visual-viewport pan. 390 light/dark (34px bottom
inset through CDP): `--vvh` is 844px, no `--kbh` exists, the open pane is
`position: fixed` at `top: var(--topbar-h)`, the body is locked
(`useScrollLock`), `scrollY` stays 0 and the topbar / back arrow / header
avatar do not move with the keyboard down or up; with the keyboard up
(height 544) the pane is 484px tall (544 − 60), the composer ends on the
keyboard line with its input 8px above it, messages scroll internally, a
pan triggers exactly one `scrollTo(0, 0)` and a pinch-zoomed pan none, the
'+' panel and the new-message pill stay inside the visible band; keyboard
down restores 60–844; closing the chat releases the lock. 1440: pane
`relative`, body not locked, composer bottom 888 and panel 91px as before,
and a 600px `--vvh` leaves the desktop pane height alone; resizing across
the breakpoint with a chat open engages and releases the lock.

# Loading overlay centring check

Main Vite server (`npm run dev -- --host 127.0.0.1 --port 5181`), fixture
`tests/loading-overlay.html`.

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
node tests/loading-overlay-center.mjs
```

The overlay sizes itself from `visualViewport` (inline top/left/width/height;
`inset: 0` is only the fallback) and pads by the safe-area insets. CDP
supplies iPhone insets (top 47 / bottom 34) and the same init-script
override as the keyboard check supplies the visual viewport. 390 light/dark:
overlay 0–844 and the card centred at (195, 428.5), the centre of the safe
band; keyboard up (544): overlay 0–544, card centred at y 278.5 and above
the keyboard; a 100px pan moves the overlay to 100–644; the default
animation is the three-dot pulse, every dot stays inside the animation box
across sampled frames, contrast ≥ 4.5, focus / role / aria-live / aria-busy
unchanged. Reduced motion shows the static dots. 1440: card centred at
(720, 450) with 24px padding all round.

# Portrait frames and upload crop check

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs \
node tests/image-crop-check.mjs            # --only=en@390 narrows it
```

Starts its own Vite on 5196 (`TEST_URL` overrides), mocked API. 390/1440 ×
en/zh. Covers first: the Groups card and room header and the Places card and
detail hero each get a square logo (`fixtures/square-logo.png`), a portrait
photo and a 16:9 one (`fixtures/wide-bands.png`); the frame measures 16:9, the
first two are shown whole over a blurred copy (the red top band and the blue
bottom band are both read back from a screenshot of the frame), the 16:9 one
fills, groups show the square one as a circle, the status chip / price badge is the top element at its own centre, a
row without a cover keeps its icon, nothing overflows sideways.
`COVER_SHOTS=before` runs only this part without assertions and writes
`before-*.png`, for a checkout that predates the change. Then the Home shelf and Market card frames measure 4:5; a portrait photo
fills (`object-fit: cover`) and a 900×600 one (`fixtures/landscape-bands.png`)
is shown whole over its blurred copy; a 600×900 three-band fixture
(`tests/fixtures/portrait-bands.png`) goes through the crop dialog on Places
(default keeps the middle band, a drag keeps the top, Escape keeps nothing),
Groups (round, arrow keys keep the bottom) and the Profile avatar (square, ring
overlay, the upload body is the cropped `.jpg`). On Places and Groups it is also
zoomed all the way out (a two-finger pinch sent as touch events at 390, the
wheel at 1440, then the slider): the whole photo is in the frame, in a round one
with its corners on the circle, and the file holds its top and bottom bands. `BOOTSTRAP_CSS=/path/to/
bootstrap.min.css` serves a local copy when the CDN is unreachable; without
Bootstrap the dialogs are not positioned and the check is meaningless.

# Bill member friend picker check

```sh
PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs \
CHROME_PATH=/absolute/path/to/chromium \
node tests/bill-friend-picker-check.mjs
```

Mocked API and session, en/zh × 390/1440 on `/bill-split`. The Members tab's
friend picker lists friends by display name only (a username anywhere in the
panel fails the check), a blank display name reads as `common.member`, an
account already on the bill is not offered, Add stays disabled until one
friend is selected and then posts `{username}` in the body, and the loading /
empty / error / failed-add states all show their own dictionary text rather
than the server's. The hand-typed name input is exercised in the same pass so
the old path cannot be lost. Screenshots of the open and selected picker land
in `Doc/fix-shots/20261223-bill-friends/`.

Use the full Chromium (`chrome-mac-arm64`), not the headless shell: the shell
build crashes this page on a second navigation, which is a browser-build
problem and not a page error.

## Travel guides, live (`travel-guides-check.mjs`)

Publish, find by city signed out, copy four ways, update, unpublish, at 390 and
1440 in zh and en against a **real** local backend serving the built app. Needs a
throw-away database with two accounts, as JSON
`{"owner": "password", "reader": "password"}`; the owner's display name must be
Mia Chen. The script refuses any host that is not local. `TG_COVER=/abs/x.jpg`
also publishes a cover, which needs R2 or a stand-in.

```bash
TEST_URL=http://127.0.0.1:5461 TS_ACCOUNTS=/abs/accounts.json SHOT_DIR=/abs/shots \
PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/travel-guides-check.mjs
```

## Online Gomoku, live (`gomoku-live-check.mjs`)

Two players and a watcher in three browser sessions against a **real** local
backend; nothing is mocked. It needs a throw-away database with three accounts
of any role, given as JSON `{"username": "password"}`. Never
point it at real accounts; the script refuses any host that is not local.

```bash
TEST_URL=http://127.0.0.1:5411 GK_ACCOUNTS=/abs/accounts.json \
GK_WIDTH=390 GK_LANG=zh GK_THEME=light SHOT_DIR=/abs/shots \
PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/gomoku-live-check.mjs
```

`GK_PART=link` checks the shared link: signed in, signed out, by way of sign-up,
a full room and a room that is gone (`GK_INVITE`, a valid invite code, adds a real
sign-up). `GK_PART=timeout` checks the loss after a drop; start that server with a short
`gomoku.GRACE_MS`. Runs in parallel need one server (database) each.

## Cats in Place (`cat-puzzle-check.mjs`)

Plays the puzzle with a mocked API at 390 and 1440, light and dark: taps, double
taps, a swipe, hearts, a cleared level, the wait after twenty, the daily clock with a failed save, both
leaderboards, the keyboard. CI runs it in Chromium and WebKit on every pull request
that touches the game (`cat-puzzle-check.yml`) and keeps the stills and recordings
as artifacts.

```bash
SHOT_DIR=/abs/shots PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/cat-puzzle-check.mjs
```

## Game invites, live (`room-invite-live.mjs`)

Four accounts on a **real** local backend, in this order in the JSON: the host, two
friends of the host, and someone who is not a friend. Invites from the three room
games and what the card says later (join, back, watch, started, gone), adding someone
at the table, a contact request answered in Settings. Use a throw-away database: more
than three runs in ten minutes reach the limit on invites to one friend.

```bash
TEST_URL=http://127.0.0.1:5411 RI_ACCOUNTS=/abs/accounts.json \
RI_WIDTH=390 RI_LANG=zh RI_THEME=light SHOT_DIR=/abs/shots \
PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/room-invite-live.mjs
```

## Bill invites, live (`bill-invite-live.mjs`)

The first three accounts of the same JSON; it makes them friends, so run it before
`room-invite-live.mjs`. A bill member invites two friends, one tap in the chat joins the bill, and
the card later says open, closed or expired. Settings as above
(both read `invite-live-lib.mjs`); accounts of the `user` role are right, they must get in too.

## Group invites, live (`group-invite-live.mjs`)

Adding friends to a group both ways: straight in, or a card they tap in the chat; then the card
after joining, after being removed and when the group is full, and the other default in a group of
more than 50. It needs 58 accounts (`live-server.py ACCOUNTS.json 60`). Settings as above;
`BROWSER=webkit` runs either invite check in Safari's engine.
`.github/workflows/invite-live.yml` runs both and keeps the screenshots.

## Who's the Cat King, live (`cat-king-live.mjs`)

A whole match on a **real** local backend, one browser per player at 390 × 844: one
phone goes offline and comes back, one closes the page and opens it again. What it
asserts is at the top of the file. `live-server.py` makes the instance and the
accounts on an empty database, for this script and the Cheese Thief one.

```bash
python frontend/tests/live-server.py /abs/accounts.json 10 5411 &
TEST_URL=http://127.0.0.1:5411 CK_ACCOUNTS=/abs/accounts.json CK_PLAYERS=6 CK_LANG=zh \
SHOT_DIR=/abs/shots PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/cat-king-live.mjs
```

`.github/workflows/party-live.yml` plays it with 2, 6 and 10 players, and one round of
Cheese Thief with 5, when the shared rooms or either game change. Pictures and a
recording of one phone are kept for 14 days.

# Chat actions check

Groups, private chats and friends in three sections that fold, clearing a private
chat (swipe, hover button, menu, all at once), quotes, reactions, recall and the
long press. Two API-shaped chats and two groups come from `chat-fixtures.mjs`.

```sh
BROWSER=chromium node tests/chat-actions-check.mjs   # or BROWSER=webkit
BROWSER=chromium node tests/chat-deal-check.mjs      # the deal bar and its cards: reserve, sold, undo, review, share a listing
```

Takes `PLAYWRIGHT_MODULE`, `CHROME_PATH`, `TEST_URL` and `SHOT_DIR` like the two
gates above (leave `CHROME_PATH` out for WebKit). iPhone 390 light/dark, iPad 834
and desktop 1440 light/dark, zh and en: a tap or a scroll does not open the menu, a
long press does without marking text or following the quote under the finger; the
menu stays inside the message column and every row can be hit, also at the height
left by the keyboard; the fold survives a reload; a reply carries its quote both
ways; a recall also empties the quotes of that message; a picture is copied out of a
message as PNG, and a pasted one waits over the composer until it is sent (Chromium uses
the real clipboard and Ctrl+V, WebKit paste events); touch targets are 44px;
no sideways scroll; no console error. In WebKit the finger is dispatched events,
because Playwright drives only taps there.

`.github/workflows/chat-check.yml` runs it in both engines on every pull request
that touches `frontend/`, and keeps the screenshots for 14 days. The iOS app shows
the live site, so this is what keeps a web change from breaking the chat there.
It does not replace a look on a real iPhone.

`market-review-check.mjs` runs there too, with the same mocks: on Market, My
Listings, the review form opens right after a sale, and a skipped one waits under
the to-review chip until it is written.

# The cat in the shell (`pet-companion-check.mjs`)

A member's cat on the navigation bar and in the top bar, at 390 and 1440; what it
checks is listed at the top of the file. Takes the same variables as the checks
above, plus `RECORD=1` to write one round as frames for `ffmpeg`.
`.github/workflows/pet-preview.yml` runs both and keeps the result for 14 days.
