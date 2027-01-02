> **先读总部（Horizon_agent）**：OpenClaw Mac `/Users/horizon/Horizon_agent`；本地 Claude Code/Codex 用同级 `Horizon_agent` checkout；云端把 `Horizon_agent` 仓库加进会话。先读 `README.md`、`WORKFLOW.md`、`agents/REGISTRY.md`、`constitution/`。本项目验收档案：`Horizon_agent/projects/horisation.md`。通用问题按 `WORKFLOW.md` 的回流规则提 issue。

# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Project Overview

Horisation is a private web platform for close friends. It provides personal tools, a community marketplace, a message board, memos, games, and user management. Access is invitation-only.

**Live site:** https://horizonyhj.com

---

## Architecture

```
Browser → Cloudflare → Nginx → Gunicorn (port 8000) → Flask (API only)
                             → React SPA (frontend/dist/)
```

- Flask is **API-only**. All routes are under `/api/*`.
- React 18 + Vite handles all UI. Built to `frontend/dist/`. `build.target` in `vite.config.js` pins the browser floor at Safari 14; keep it when upgrading Vite.
- Flask serves `frontend/dist/index.html` as a catch-all for non-API routes.

------

## Key Files

### Backend
| File | Purpose |
|------|---------|
| `app.py` | Flask entry point — registers blueprints, ProxyFix, session config, React catch-all |
| `Backend/Controller/auth_controller.py` | `/api/auth/*` — login, logout, session, user CRUD |
| `Backend/Controller/user_manager.py` | JSON-based user/session storage, role checks |
| `Backend/Controller/csvcontroller.py` | `/api/csv/*` — upload, preview, summary |
| `Backend/Controller/memos_controller.py` | `/api/memos/*` — per-user memo CRUD; validates `type` (`MEMO_TYPES`), `due_date`, and the repeat fields; `/complete` returns `next_memo`. Type `grocery` is the shopping list. `?view=` still filters on the server for other callers; the page itself loads `/?limit=5000` once and works its views out in `lib/memoGroups.js` |
| `Backend/Service/username.py` | **The username rule for new accounts, in one place**: `A-Z a-z 0-9 _`, 3–20 (`USERNAME_MIN` / `USERNAME_MAX`). `username_problem(name)` → `(code, params)` or None; `ascii_lower` folds A–Z only, matching SQLite's `lower()`. Both ways of making an account (`signup()`, admin `register()`) reach it through `user_manager.create_user_coded`, which then calls `market_db.db_create_user_if_free`: the case-insensitive duplicate check and the insert share one `BEGIN IMMEDIATE` transaction. **Existing accounts are never checked against it** (older Chinese / punctuated usernames keep signing in). No Flask, no DB; tests in `tests/test_username_rules.py`; read-only count of existing names outside the rule: `scripts/audit_usernames.py`. Mirrored for instant feedback in `frontend/src/lib/username.js`. |
| `frontend/src/i18n/legal.zh.js` / `legal.en.js` + `lib/legal.js` + `components/LegalText.jsx`, `ConsentGate.jsx`, `AiConsent.jsx`, `pages/Legal.jsx` | **Terms, Privacy Policy and the two agreements** (2026-12-30). The two documents are data (`sections` of paragraphs and lists), the same sections in both languages, fetched only when read; `LEGAL_UPDATED` is the date both show. `/terms` and `/privacy` are open to everyone; `LegalDialog` shows one over a form; `LegalLinks` is the pair of links (sign-in, Settings → System). **Sign-up**: a required box (18 or older + both documents), sent as `accepted_terms: true`, stored in `user.terms_accepted_at`. **An account without that date** (older, or made by an admin) gets `needs_terms: true` in its own session payload and meets `ConsentGate`, which only agreeing (`PUT /api/auth/accept-terms`) or signing out closes. **AI**: a route that sends the member's own words or photo to the AI provider carries `@ai_consent_required` (auth_controller) and answers 428 `AI_CONSENT_REQUIRED` until `PUT /api/auth/ai-consent`; `api.js` asks through `AiConsent` and sends the same request again, so pages do nothing. The daily card is not gated: it sends only the card. A new AI route needs the decorator: `tests/test_consent.py` reads the controllers and fails without it. A change to what is stored or sent must be written into both documents. Tests: `tests/test_consent.py`, `lib/__tests__/legal.test.js`; live browser check `frontend/tests/consent-live-check.mjs` (CI: `consent-check.yml`). A live check that signs in with an older account calls `accept-terms` first. |
| `Backend/Service/recurrence.py` | Pure date maths for repeating memos: `normalize_repeat` (validation → error codes) and `advance_due` (every N days / weekday set / every N months on one day, 12 = yearly; anchored on the due date, floored at Chicago today). No Flask, no DB; table-driven tests in `tests/test_recurrence.py`. |
| `Backend/Controller/notes_controller.py` | `/api/notes/*` — per-user notes |
| `Backend/Controller/market_controller.py` | `/api/market/*` — marketplace listings, 72-hour price offers and chat cards |
| `Backend/Controller/feedback_controller.py` | `/api/feedback/*` — threaded message board; optional anonymous posts/replies, scrubbed public/moderation payloads and UTC daily cap |
| `Backend/Controller/market_db.py` | SQLAlchemy models + helpers: User, UserSession, UserSeenMark (`user_seen_marks`: per-user/surface naive-UTC watermark; atomic monotonic touch), Listing, ListingImage, Category, Message, MessageLike, Memo, GameRoom, friends/groups tables, WantedListing (求购 posts: buyer posts, sellers DM, buyer marks fulfilled), **RailImpression** (one row per listing/day/slot shown on the home rail, `UNIQUE(listing_id, day, slot)` — only reason: rotate slot needs “最近 14 天上过首页多少天”, no analytics). **ListingFavorite** (`listing_favorites`: a member's saved listings, `UNIQUE(username, listing_id)`; the rows are read only by that member, the number of them per listing is public: `Listing.favorite_count`, a `column_property` with a correlated count, so every Listing query reads it in its own SELECT and every listing dict carries `favorite_count` beside `view_count`). ListingClick + listings.click_count track deduplicated detail opens; funnel contacts parse listing-specific private_chat_messages interest bubbles. ListingOffer stores negotiable-listing proposals; atomic acceptance reserves the buyer at the offered price and closes competing proposals. Also owns the additive column migrations (`_migrate_columns`, `_migrate_category_labels`). TradeIntent retired 2026-10-29 — I-want-this merged into Message Seller, Reserved is a seller-controlled flag. |
| `Backend/Controller/announcement_controller.py` / `announcement_db.py` | Guest-readable `/api/announcements`, Horizon-only `/api/admin/announcements`; additive `announcements` table, read-time visibility, generic per-user seen watermark. Plain text; editing never re-notifies. See [announcements](Doc/announcements.md). |
| `Backend/Controller/poll_controller.py` / `poll_db.py` | `/api/polls/*` (current poll, vote) and `/api/admin/polls/*` (horizon: create with 2–6 `options`, `multiple` (default false), `duration_hours` 1–720, default 168 / close / delete). Vote body `{option_ids, text?}`. Tables `polls` (`ends_at` deadline; an expired poll is closed on the next read or vote, no scheduler), `poll_options`, `poll_votes` (one ballot per person, first choice), `poll_vote_extras` (further choices of a multiple-choice ballot). `total_votes` counts people. See [polls](Doc/polls.md). **Anonymous**: who voted for what never leaves `poll_db`, not even to horizon. Home card `components/PollCard.jsx` (countdown H:MM:SS from `remaining_seconds`). |
| `Backend/Service/activity.py` + `Backend/Controller/activity_controller.py` | **Activity (1.0.47).** `user.last_seen_at` is written from `login_required` / `login_optional` through `activity.touch_last_seen`: an in-process `{username: epoch}` gate (60 s) and then a conditional `UPDATE … WHERE last_seen_at IS NULL OR last_seen_at < cutoff`, so several gunicorn workers still write at most once a minute per person. `GET /api/admin/activity` (admin or horizon; 403 otherwise) returns recent people by last seen, today's daily-card draws vs turns and the N-day turn rate (`tarot_db.daily_stats`). **`last_seen_at` is deliberately absent from `market_db._user_to_dict`**, so no public profile, self payload or user list can carry it; `tests/test_activity.py` holds the allowlist. Shown only on the System page activity card. |
| `Backend/Controller/birthdays_controller.py` / `birthdays_db.py` | Owner-private solar/lunar birthdays under `/api/birthdays`; derives anniversaries at read time and exports per-row/all `.ics`. `lunar_year` is API-only; stored `solar_year` is Gregorian. See `Doc/data_storage.md`. |
| `Backend/Service/stickers.py` / `frontend/src/lib/stickers.js` / `frontend/src/components/Stickers.jsx` | **Cat stickers.** Stored as `[cat:<id>]` in ordinary message text (friend chat, group chat, Message Board); drawn by `StickerText`. In the composer a sticker is one private-use character drawn by the font `frontend/src/components/cat-stickers.woff` (`useStickerInput`; the field needs the class `stk-field`); after changing a picture or the list run `scripts/build_sticker_font.py`. Any new place that shows message text must use `StickerText` (or `to_words()` for plain text) and `clip()` instead of slicing. Shipped ids are permanent. See `Doc/stickers.md` |
| `Backend/Service/lunar.py` | Date-only `lunar_python` conversion and labels; anniversary leap-month/day-30 fallbacks, separate from strict birth-date validation. |
| `Backend/Service/ics.py` | RFC 5545 escaping, 75-byte UTF-8 folding, date-only events and two local display alarms; lunar exports expand ten years, never RRULE. |
| `Backend/Controller/places_controller.py` / `places_db.py` | `/api/places/*` — login-only reads, Horizon-role CRUD, bulk import from text (`/import`) and one R2 cover; English-only `places` table with category/cuisine pairing and unpublished visibility. Horizon's score = weighted mean of three part ratings (`RATING_WEIGHTS`); the total mixes in members' comment scores, Horizon counting as `HOST_WEIGHT` members; lists sort by it. Comments: one per member, restaurants rated on the same three parts and weights; likes/dislikes as counts, voters readable by Horizon only. See `Doc/places.md`. |
| `Backend/Controller/groups_controller.py` | `/api/groups/*` — 群组：建组/拉人/群聊（独立于好友）。群主加好友有两种：直接拉进群，或发 `[sys:group_invite]` 卡片、对方点加入才进（`/invites`，见 `Doc/groups.md`） |
| `Backend/Controller/friends_controller.py` | `/api/friends/*` — search, requests, private chat, contact-sharing approval, and `/conversations` (every DM room with last line + unread, **non-friends included** — the Chats list). Clearing a private chat moves the caller's `chat_read.cleared_at` and deletes nothing. A **remark** (my private name for a friend) is read back only in the caller's own `/list`: never add it to any other response, socket event, push or export |
| `Backend/Controller/friends_socket.py` | **The app's only `connect`/`disconnect` handler** plus private chat and the push helpers. python-socketio keys handlers by event name, so a second `@socketio.on('connect')` anywhere would silently replace this one — put per-connection work here instead. |
| `Backend/Controller/socketio_instance.py` | Shared `socketio` object and the sid→user registry that the single connect handler fills (`user_for_sid`) |
| `Backend/Service/gomoku.py` / `Backend/Controller/gomoku_db.py` / `game_controller.py` | **Online Gomoku.** Pure rules (state machine, server clock passed in; points and ranks in `gomoku_rank.py`) / storage under `BEGIN IMMEDIATE` with `game_presence` leases and the additive `game_rooms` migration; the write that ends a ranked game also pays it (`gomoku_scores`, the only record of points) / thin `game_*` Socket.IO events plus a one-second deadline worker. One HTTP route: `GET /api/game/leaderboard`. Disconnects arrive through `socketio_instance.on_disconnect`, never a second handler. Rules, events and tests: `Doc/gomoku.md`. |
| `Backend/Controller/cat_puzzle_db.py` / `cat_puzzle_controller.py` | **Cats in Place** (`/api/cat-puzzle/*`). Puzzles from `Backend/data/cat_levels.json` (5 starter, 1000 levels in five tiers, 366 daily; written by `scripts/build-cat-levels.mjs`, never by hand), tables `cat_clears` and `cat_dailies`, answers checked, the level each person is at, twenty levels every six hours, the daily clock, both leaderboards. See `Doc/cat-puzzle.md`. |
| `Backend/Controller/travel_controller.py` / `travel_db.py` / `travel_guide_db.py` | `/api/travel/*` — multi-day itinerary planner, shareable 6-char plan id (**it edits: never expose it publicly**). **Public guides** (`travel_guides`): a snapshot of one trip, published by its creator, browsed by anyone, found through country and city dropdowns that list only places with a guide; members copy the whole guide, one day or one entry through `copy_from`. The public fields are the lists in `_card` / `_snapshot`. A trip has an optional place (`travel_plans.country` / `city`, checked by `travel_guide_db.check_place`; US → a state) and an optional `intro`, separate from its guide's. Its members are its bill's members: `bill_db` keeps `travel_plan_members` in step. See `Doc/travel.md`. |
| `Backend/Controller/public_pages.py` / `Backend/Service/place_names.py` / `site_intro.py` | **What a reader without JavaScript gets, and the preview card of a shared link** (`/u/<name>`, `/market`, `/market/l/<id>`, `/t/<id>`; card pictures are full addresses, PNG or JPEG, so a new preset avatar needs `scripts/build_avatar_png.sh`). `/` and `/home` (the site's introduction in zh and en, `site_intro.py`: short and general on purpose), `/travel/guides` and `/travel/guides/:id` are `index.html` with the page's head tags and its escaped text inside `#root` (hidden once scripts run, replaced by React), the same for every visitor; `/sitemap.xml`, `/robots.txt`, `/llms.txt`. Everything is read as a visitor: guides through `travel_guide_db`, whose field lists decide; a profile, a listing and a trip (name and number of days, for whoever has the link) show only the fields named in their function. Training crawlers: `NO_TRAINING_BOTS`. See `Doc/travel.md`. |
| `frontend/src/pages/BillSplit.jsx` / `frontend/src/components/BillMembersPanel.jsx` (also the travel planner's Members tab) / `BillMembersTable.jsx` | Members, expenses and settlement. Use `members_view` for accounts and guests, with legacy fallback in `lib/billMembers.js`. |
| `Backend/Controller/bill_controller.py` / `bill_db.py` | `/api/bill/*` — bill splitting, shareable 6-char bill id |
| `Backend/Controller/market_task_controller.py` / `market_task_db.py` | `/api/market/tasks/*` — task board. `tasks.kind` is `request` (need help, `bounty`) or `offer` (I can help, `bounty` = the helper's fee, 0 = free / negotiable). Lifecycles differ: request `open → in_progress → completed`, offer `open ⇄ closed`. `_migrate_task_columns` inspects, then adds missing columns; a failure raises. Page `frontend/src/pages/Tasks.jsx`; browser check `frontend/tests/tasks-kind-check.mjs`. |
| `Backend/Controller/weather_controller.py` | `/api/weather` — current weather with WMO and 10 m wind speed/gust in km/h + tomorrow including WMO (Open-Meteo, St. Louis, 10-min cache). `/api/weather/history` — rolling 30-day daily temps `[{date, hi_c, hi_f, lo_c, lo_f, wmo, is_forecast, is_today}, …]` (one call with `past_days=23&forecast_days=7`, 1-hour cache). Both units always, after a 2026-09-20 mislabel incident. |
| `Backend/Controller/r2_manager.py` | Cloudflare R2 upload/delete via boto3 |
| `Backend/Controller/tarot_controller.py` | `/api/tarot/*` — three-card spread. The shuffle runs here, not in the browser: a reading you can re-roll from devtools is not a reading. **The card the reader touches is the card they get** (since 2026-10-09): `/draw` shuffles and hides the order, `/pick` turns over the card at the touched seat. Also the AI reading (`/reading`), rating and history routes — thin: quota, retries and the model call all live in the AI layer. **Upgraded card faces** are here too: `UPGRADED_FACES` lists the cards that have new art, `FACE_STREAK_DAYS` the streak days that win one, and `_dress()` puts a won face on every card sent out. Stored spreads keep the classic `img`. |
| `Backend/Controller/tarot_db.py` | `tarot_readings` table: one row per `/draw` (the hidden shuffled order in `deck_order_json`; the spread grows one card per `/pick`), filled in by `/reading` (question, model text, parsed JSON) and by the rating. Owner-only lookups. **Business data; not the AI layer's table.** Also `tarot_faces`: the upgraded card faces a person has won and whether each is in use; and `tarot_spares`: cards drawn or received again, which can go to a friend. |
| `Backend/Service/export_card.py` | **The Market share card, drawn on the server with Pillow.** `GET /api/market/export-card.png` (login) → 840 px PNG of the caller's *active* listings: Arch Bay wordmark + `horizonyhj.com/u/<username>`, per row a 176 px cover-cropped first photo (+N badge when more), title (2 lines, ellipsis), price / original, category · condition · delivery pills (可自提 / 可免费配送 / 配送费 $x; Pickup / Free delivery / Delivery $x), description (2 lines). No seller name, views or dates. Photos fetched server-side with `requests` (5 s, 4 threads, thumbnail cache, placeholder on failure); finished PNG cached 60 s per user + lang + listing revision. Font: `Backend/assets/fonts/NotoSerifCJKsc-Regular.subset.otf` (OFL, GB2312 + Latin, see the README there; emoji are dropped, uncovered BMP chars render as a box). 400 `NO_ACTIVE_LISTINGS` when nothing is active. Tests: `tests/test_export_card.py`. |
| `Backend/Service/export_pdf.py` | **The My Listings PDF, built on the server with fpdf2** (layout redone 2026-12-24). `GET /api/market/export-listings.pdf?lang=zh\|en` (login) → `application/pdf`, `private, no-store`; `X-Export-Pages` / `X-Export-Count` / `X-Export-Photos-Missing` tell the dialog what it got. US Letter, real selectable text. **Cover**: dark green gradient with grain, arch mark, export date, the seller's **display name** up to 66 pt (username only when it is empty; characters no bundled face has are dropped, never drawn as a box), `闲置` / `FOR SALE`, one outlined profile button linking `horizonyhj.com/u/<username>` (the only place the profile appears), the contact details ticked for this export, total + per-category counts, and a cream panel of up to 15 thumbnails (4 a row up to 8 items, then 5 a row × 3) that jump to the item's page; over 15 says how many more follow. **One page per listing**: up to 3 photos side by side in 3:4 frames (one photo spans the row, ≤ 390 pt; a photo that would lose more than a third is shown whole over its blurred copy), title 27 pt, red price, struck original price, negotiable chip, one row category \| condition \| delivery, the whole description in its own box at 13 pt (a long one continues on the next page, never cut to fit and never set smaller; `DESC_MAX` 6000 chars / 400 lines is an abuse guard that ends with a notice), and one dark green button linking `horizonyhj.com/market/l/<id>`. **No URL is printed anywhere.** A listing with no photo gets the pale arch panel + category icon + 暂无照片; one whose photos all failed says 照片未能加载. Delivery wording is the PDF's own (`pdf_delivery_text`: 仅自提 / 自提 / 配送费 $3.00 / 自提 / 免费配送 / 仅配送 / …); `export_card.delivery_text` is untouched. Text runs through a font chain (Playfair Display SemiBold for Latin + digits, Noto Serif SC SemiBold for CJK titles, Noto Serif CJK Regular for body, Font Awesome solid for icons; all subset, OFL 1.1, see `Backend/assets/fonts/README.md`, rebuilt by `scripts/subset_pdf_fonts.py`). `?contacts=address,phone,wechat` prints those profile fields on the cover: only the ticked ones, only when saved; default none. `?filename=` names the download (`/ \\ : * ? \" < > \|` and control characters removed; empty → `<display name>_<Chicago date>_二手listing.pdf`, `_listings.pdf` in English), sent as `filename*=UTF-8''…` plus an ASCII `filename=`. **The listing's contact text, views and reserved-for never go in; unticked profile contacts never go in.** Optional `ids=a,b,c` (also on `export-card.png`): filtered again on the server to the caller's own *active* listings, at most `BULK_MAX_IDS`. Photos: one thread-pool pass, **first photos queued first**, 10 s deadline, one retry on timeout / 429 / 5xx (`export_card.fetch_bytes`), a truncated JPEG is decoded by closing that one file (`decode_photo`, no global `LOAD_TRUNCATED_IMAGES`), every photo left out is logged with listing id, URL, exception and elapsed time, and a listing whose first photo failed shows the ones that loaded. Re-encoded smaller as the count grows; rebuilt smaller past 10 MB. Built in `eventlet.tpool`; one render at a time per user; cached 60 s per user + lang + day + ids + display name + ticked contacts (by value) + listing revision (a file with any photo left out, late or failed, is served but not cached, so exporting again tries again). 400 `NO_ACTIVE_LISTINGS`, 400 `BULK_TOO_MANY`. Tests: `tests/test_export_pdf.py` (text read back with pypdfium2; `plan_strings` lists every string drawn), `tests/test_export_photos.py`; browser check `frontend/tests/export-pdf-check.mjs`. |
| `Backend/Service/export_collection.py` | **Category display boards (Horizon only).** `GET /api/market/admin/export-collection` (login + role `horizon`, 403 otherwise) → `application/zip` named `market-<YYYY-MM-DD>.zip` with one `<slug>.png` per category that has an *active* listing: a 1080 px, 3-column board (312 px cover-cropped first photo, 2-line title, price) under a category header (monogram badge + zh/en label + wordmark) and a `horizonyhj.com` + date footer. No seller, views or listing dates. Reuses the share card's font, text helpers, photo fetcher and placeholder; photos for every board go through one 8-thread pass with an 8 s deadline (late ones draw as placeholders, the fetch still fills the thumbnail cache), so ~20 listings stay under ~10 s. Result cached 60 s per lang + day + listing revision; an export with a photo past the deadline is served but not cached. Button: Market title row next to *How it works*, shown only to `horizon` (not the My Listings bar, which only renders when the viewer owns a listing). The client rejects a 200 that is not `application/zip`. 400 `NO_ACTIVE_LISTINGS` when the market is empty. Tests: `tests/test_export_collection.py` (`board_plan` lists every string a board draws, so the no-PII assertion reads text, not pixels); browser check `frontend/tests/export-boards-check.mjs` (mocked API, empty `/my`, en/zh at 390/1440, download + 403 + not-a-zip + admin-hidden). |
| `Backend/Service/bazi/` | **八字排盘 — arithmetic only.** `chart.py` builds the whole chart (four pillars, ten gods, hidden stems, 星运/自坐, 空亡, 纳音, common 神煞, 大运/小运/起运) from `lunar_python` plus true solar time (longitude + equation of time + China's 1986–91 DST). Checked against 问真八字. `cities.py` is the name → longitude table. `compat.py` is 合盘 arithmetic (day pillar 合冲, 生肖, 五行互补, 十神, score). The model never computes a pillar or a relation. |
| `Backend/Controller/bazi_controller.py` / `bazi_db.py` | `/api/bazi/*`, the `bazi_readings` table (birth data + chart + reading + the reader's 准/不准 marks) and `bazi_followups` (questions about a chart). Owner-only. **Delete is a hide** (`deleted_at`): the rows stay for analysis, by Horizon's decision 2026-10-12, and the page says so. The reading runs **in the background** (`socketio.start_background_task`) and the page polls — it takes up to 2 min, longer than nginx holds a request. |
| `Backend/Controller/feedback_db.py` | `ai_reading_feedback` — one verdict per (feature, reading, person): `up` / `down` plus reason chips. A second POST updates. **Aggregated chips steer the next prompt; the free-text note never leaves the table** (it can name someone else family or illness). |
| `Backend/Controller/xp_db.py` | **经验值 + 等级.** `user_xp` (one row per person, the running total) and `xp_events` (one row per grant, `UNIQUE(username, kind, ref)` — the whole idempotency story). `LEVELS` is the fixed six-step table (新村民 0 → 村长 30000); the level is computed from the total, never stored. `award(user, kind, ref)` is the only write path and is called from the listing / sold / review / wall / daily-card handlers; `award_daily_sign` also pays the 7-day streak bonus. The streak is read from `tarot_daily`. `hidden_tag_for(created_at)` gives 土著 to accounts older than a year. |
| `Backend/Controller/pet_controller.py` / `pet_db.py` | **电子猫.** `/api/pet/*`. `pets` (one row per owner: breed and name, both changeable, three 0–100 meters, `stage_max`, `last_decay_day`) and `pet_interactions` (`UNIQUE(owner, actor, kind, day)` — feed / play / brush by the owner, `touch` by a visitor, each once a day). **Decay is computed on read** from `last_decay_day` (−12 / −10 / −8 per day), no scheduler. The cat never dies and the stage (幼崽 <40 / 成年 ≥40 bond) never goes back down. **弃养** (`abandon()`) deletes the owner's row and its interactions; the next cat starts at level 1, and `xp_events` stays, so no chore pays twice in a day. **Level (1–10) is computed**, one point per `pet_interactions` row of that owner (`level_for`: level L starts at 3·L·(L−1)), so only 弃养 deletes them. Chores pay +2 XP (`pet_care`), a visitor's pat +1 (`pet_touch`), through `xp_db.award`. |
| `Backend/Controller/farm_config.py` / `farm_db.py` / `farm_controller.py` | **Farm.** Config for 12 crops, 10 additive `farm_*` tables; `BEGIN IMMEDIATE` economy and batch sales, planting/harvest/theft and seven durian cycles, fertilizer, friend visibility/logs, Chicago daily XP and stolen socket/offline push. `farm_purchases` + `_purchase()`: each purchase number is charged once. `cfg.SOILS` + `farm_plots.soil`: four soil levels per field plot, bought one level at a time (`upgrade_plot`). Frontend entry: `/farm`, open to every signed-in member (`farm_controller.FARM_CLOSED_BETA = False`). See [Farm](Doc/farm.md). |
| `Backend/Controller/reading_feedback_controller.py` | `/api/reading-feedback` — POST a verdict (validated against the caller own reading in `tarot_readings` / `bazi_readings`), GET your own. Shared by both readers. |
| `Backend/Service/ai/feedback.py` | **The feedback hook.** `lessons(feature)` turns recent `down` chips into a short correction block appended to the system prompt by `prompts/tarot.py` and `prompts/bazi.py`. Floor: 5+ down votes, 3+ for a single reason. Silent otherwise. |
| `Backend/Controller/bazi_compat_controller.py` / `bazi_compat_db.py` | `/api/bazi/compat/*`, the `bazi_compat_readings` + `bazi_compat_followups` tables. Owner-only; same claim/poll/hide pattern as `bazi_db`. Takes two existing `bazi_readings` ids (left = 本命, right = 对象), stores a snapshot of both charts + the pre-computed `compat` dict, then runs the AI reading in the background. |
| `Backend/Service/mbti/` + `Backend/Controller/mbti_controller.py` + `mbti_db.py` | MBTI test. 25 / 60 public-domain IPIP statements on a five-point scale (`questions.py`, `BANK_VERSION`), five scales incl. the A/T suffix, 16-type + A/T cards (`types.py`); scoring is deterministic — no AI call, no quota. `mbti_results` stores one row per test (users may re-take); `scoring` NULL = old two-choice row, shown without a suffix and never backfilled. `type` stays four letters (image / card / colour key), `label` is what to display. Rules and item table: [Doc/mbti.md](Doc/mbti.md). `visibility` is per-row (`private` / `friends` / `public`). `/api/mbti/user/<username>` honours visibility, using `market_db.are_friends` to see if the viewer is a friend. |
| `Backend/Service/ai/scope.py` + `prompts/scope.md` | **What the tarot and BaZi readers will answer.** Edit the .md, not the code: 只回答 / 不回答 / 拒答话术 go into both system prompts; 拦截词 / 危机词 are checked by the server **before** any model call (no tokens, no quota) — tarot answers 422, a BaZi follow-up is stored as answered by `screen:blocked` / `screen:crisis`. Restart to apply edits. |
| `Backend/Service/ai/` | **The AI layer.** `service.py` is the one entry point (`ai.run(feature, user, role, quota_key, payload)` → `AIResult`); `client.py` the vendor-neutral HTTP call (DeepSeek default, Anthropic supported — raw `requests`, never a vendor SDK, because of eventlet); `quota.py` per-role limits + global daily cap; `usage.py` the `ai_usage` table; `prompts/` versioned prompt builders/parsers; `features/` the registry. Design and the reasons in `Doc/ai_service.md`; tests in `tests/test_ai_service.py`. |

### Frontend
| File | Purpose |
|------|---------|
| `frontend/src/App.jsx` | Router, AuthContext (incl. guest mode + `requireAuth`), ThemeContext, UnreadContext, PrivateRoute / PageRoute / FeatureRoute, the global `SignUpPrompt` |
| `frontend/src/pages/Places.jsx` / `Places.css` + `lib/placeGroups.js` | `/places` (section cards), `/places/c/:section` and `/places/:placeId`: grouped recommendations, addressable detail with comments (`components/PlaceComments.jsx`) and a Chinese-only verdict stamp (`components/verdict/`, one picture per tier), Horizon-only modal form and bulk import (`components/PlacesImport.jsx`). Desktop list fills the page shell; the column size comes from `--card-list-col` in `index.css`, shared with the Groups list (`.gr-page--list`); browser check `frontend/tests/desktop-polish-check.mjs`. Server enums own grouping order. UI checks: `frontend/tests/places-ui-check.mjs`, `places-import-check.mjs`. |
| `frontend/src/api.js` | Fetch wrapper (`credentials: include`). Never throws; every result has `ok`. On a non-2xx response the **whole error body rides along** (`retryable`, `error_kind`, `quota`…), not just `error`. |
| `frontend/src/lib/maintenance.js` + `frontend/public/maintenance.html` | **Deploy maintenance page.** `api.js` sends the app to `/maintenance.html?from=app&next=<path>` only on nginx's HTML 503 (`isMaintenanceResponse`); Flask's JSON 503s (AI cap / disabled, push not configured) stay ordinary errors. The page polls `/?shell=` every 5 s and returns to `next` (`safeNext`: same-origin paths only) once the real index.html answers. nginx must serve the `dist/` copy, see `Doc/server.md`. |
| `release.json` + `scripts/release.mjs` + `scripts/check-release-bump.mjs` | **The one version number.** `release.json` (repo root) is stamped into the bundle by `vite.config.js` (`__APP_VERSION__`) and written to `app_releases` by the deploy. Settings → System shows `GET /api/version` (`lib/release.js` `shownVersion`), with the stamped number as the fallback, and under *Check for updates* the three newest releases from `GET /api/version/history?limit=3` (hidden when that fails or is empty); `frontend/package.json`'s `version` is a `0.0.0` placeholder. **A PR never carries a version number and never edits `release.json`.** After a merge to `main`, `deploy.yml` runs `scripts/auto-release.mjs --commit`: every PR (or direct push) that brought in code since the last bump must have a review record (`Reviewed-by:` / `Unreviewed:` line, PR description first, then the commit message), and the newest PR must have a `## 用户可见更新` section (`- 中文：` / `- English:`). Then it bumps `release.json` one patch and commits `chore(release): 1.0.XX` as `github-actions[bot]`; the workflow pushes that commit only after `npm test` and the build pass, and the server deploys exactly that commit (`DEPLOY_SHA` in `scripts/deploy.sh`). Anything missing fails the run with nothing bumped or deployed. `check-release-bump.mjs` runs next and stops any deploy whose commits since the last bump change deployed files without `[no-release]` on a line of its own. `scripts/release.mjs` stays as the manual path and exports the helpers. PR template: `.github/pull_request_template.md`. Tests: `scripts/__tests__/auto-release.test.mjs`, `scripts/__tests__/check-release-bump.test.mjs`, `frontend/src/lib/__tests__/buildVersion.test.js`; browser check `frontend/tests/version-settings-check.mjs`. See `Doc/dev_workflow.md` 「自动发版」 and 「版本号检查」. |
| `frontend/src/features.js` | Per-role feature flags (`canAccess`) — the frontend half of role gating. `FeatureRoute` lets a `?join=` link through whatever the role |
| `frontend/src/components/StarRating.jsx` / `.css` + `lib/rating.js` | **Half-star ratings**: `StarRating` (read-only, any fraction) and `StarInput` (native range input behind SVG stars, null = empty). `components/ScoreInput.jsx` = the three parts + live total + stamp, one form part for Horizon and members. Used by Places; reuse for new ratings. Colours: `--star-*` in `index.css`. |
| `frontend/src/lib/maps.js` | `mapsUrl(address)`: Google Maps search link, no API key. Travel planner and Places. |
| `frontend/src/nav.js` | **The site map, in one place**: `NAV_SECTIONS`, which the sidebar (desktop) and the glass dock (phone) render. **Five sections at most, Home included, five entries at most in each** (2026-12-27, Horizon's rules): `main` (Home), `community` (Market, Tasks, Housing, FX), `social` (Friends, Groups, Message Board, Places), `fun` (three groups: Tests, Games, Party), `toolkit` (shown as Tools: Memo, Travel, Bill Split). A new feature goes into a section that exists; past five entries a section is split into groups (an item with its own `items`): the sidebar lists the group, its page (`pages/FunGroup.jsx`, `/fun/<group>`) is where one is picked. `NAV_ITEMS` is the flat list. Every item is also on the dock, `dockLabel` is its short name there (a part of the full label). Add a page here. `SETTINGS_ITEM` (`/profile`) is the one settings page: the topbar avatar, the sidebar footer and the phone's logo menu all open it, and it holds the public profile link, the admin links (`admin` permission, web only) and Log Out. See [navigation](Doc/navigation.md). Icons are **Lucide React components** (`import { Home, Store, … } from 'lucide-react'`), passed as the `icon` field. The sidebar renders them as `<Icon size={16} strokeWidth={1.75} />`. |
| `frontend/src/components/PageShell.jsx` | **The one page frame**: `PageShell` / `PageHead` (title at the left edge, optional line under it, actions at the right). **A title is words only, no icon** (Horizon, 2026-12-31): the page's icon is in the sidebar and the bottom bar. That holds for the pages that draw their own `<h1>` too (Tarot, Tarot history, BaZi, Farm, and the raw `h1.page-title` in Market, Places, Bill Split, User Management), and for the name on a Fun group card (`FunGroup.jsx`). `src/lib/__tests__/pageIcons.test.js` reads the page sources, `tests/page-shell-check.mjs` (STRICT=1) counts the icons in the rendered titles. Home (a greeting) and the public profile `/u/<username>` have no page title. |
| `frontend/src/components/LoadState.jsx` | **How every list is read** (2026-12-27): `useLoad(pick, showToast)` and `<LoadState of={list} />`. A refresh (same `key`) keeps what is on screen and a failed one is a toast; a failed first load says so with Retry; "nothing here yet" is only for an answer that was empty (`data` is `null` until then). Never hand-make a `loading` flag for a list. Toasts are `useToast`/`Toast` in `ModuleShell.jsx`. |
| `Backend/Controller/party_rooms.py`, `party_routes.py`, `Backend/Service/party_settings.py` / `frontend/src/components/party/PartyRoom.jsx`, `PartyRoom.css`, `frontend/src/lib/usePartyRoom.js`, `partyRoom.js` | **The waiting room of a party game, once** (Cheese Thief and Who's the Cat King): room code, numbered seats, host controls, settings, invite, "once more", polling on the server's clock, and their routes and error codes. A new seated party game brings two tables, its rules and its own phases, and takes the rest from here; its shared words are `games.party.*`. Change it and both games change: `.github/workflows/party-live.yml` plays both. |
| `Backend/Controller/game_invite_controller.py` / `frontend/src/components/InviteFriends.jsx` / `GameInviteCard.jsx` | **Ask friends into a game room through the chat** (2027-01-01), one button and one card for Cheese Thief, Cat King, Undercover and online Gomoku. The server writes the card through `chat_invites.py`, **the one sender of invite cards** (also bills, `[sys:bill_invite]`, `BillInviteCard.jsx`, and groups, `[sys:group_invite]`, `GroupInviteCard.jsx`): a new kind of invite adds its route, its card on `InviteCard.jsx` and its lines in `Friends.jsx`. A game's is the `[sys:game_invite]` card (`{game, room}`); what the room is like now is read when the card is shown. A new room game adds one line to `GAMES` and puts `<InviteFriends>` in its room; `game` is the `card` key in `nav.js`, and its page must take `?room=`. In a roster, `<AddFriendButton quiet>` lets people add each other. Browser checks `frontend/tests/room-invite-live.mjs`, `bill-invite-live.mjs`, `group-invite-live.mjs`. |
| `frontend/src/components/ShareButton.jsx` / `lib/share.js` | **The one share button** (2026-12-27): the system share sheet, or a copied link where there is none. Give it `path` and `name`; never hand-make a "copy link" button. |
| `frontend/src/components/ModuleShell.jsx` | **The one search box and the one section switch** (2026-12-27): `SearchBox` (`.search`), `TabBar` (`.radio-inputs`; give tabs a `to` when they are pages), `SortToggle` (`.sort-toggle`, newest / oldest first in one button) and `Chips` (`.cat-chips`, pick-one filters). Never hand-make another (the few left over are listed in `Doc/plans/2026-12-27-unify-search-switch.md`), so one change to the look changes the whole site. A search matches text **anywhere** in the field, upper or lower case; in a query use `Column.icontains(q, autoescape=True)`, not a hand-made `%q%`. Also `useToast` / `Toast` and the `ModuleShell` page body. |
| `frontend/src/index.css` | Global design system: tokens, focus ring, badge pairs, market card, dark theme |
| `frontend/src/lib/username.js` | Browser mirror of `Backend/Service/username.py` (`usernameProblem`, same codes) plus the pure state of the line under the Register page's username field (`usernameStatus`, `checkFromResponse`). Used by `pages/Register.jsx` and the Create-user modal in `pages/AdminUsers.jsx`. Unit test `lib/__tests__/username.test.js` (also asserts the limits equal the Python constants); browser check `tests/register-username-check.mjs`. |
| `frontend/src/components/InviteExtendModal.jsx` + `lib/inviteDates.js` | User Management → Invite Codes → *Extend*. Opens on +30 days (from the current end, or from today once expired) with the final date in words; any day from the start date on can be picked. All invite dates are **UTC days**, like the server's check. Unit test `inviteDates.test.js`; browser check `tests/invite-extend-check.mjs`. |
| `frontend/src/lib/enterSubmit.js` | **IME-safe Enter helper.** Exports `isImeEnter(e)` — any Enter keydown handler that submits a chat message / saves a rename / adds a row must gate on `!isImeEnter(e)` before firing, or Chinese pinyin gets posted while the IME is still confirming a candidate. Covers React's `nativeEvent.isComposing`, DOM `isComposing`, and Safari's `keyCode === 229` fallback (WebKit bug 165004 delivers `compositionend` before the confirming Enter). Unit test in `frontend/src/lib/__tests__/enterSubmit.test.js` — `node --test frontend/src/lib/__tests__/enterSubmit.test.js`. |
| `frontend/src/components/AnnouncementsProvider.jsx` / `AnnouncementBanner.jsx` / `AnnouncementsCard.jsx` | Shared snapshot/read state; global signed-in newest-unread banner, full-text Modal, guest-readable Home details; dismiss/socket/foreground sync. `AnnouncementsSection` in System reuses poll durations. |
| `frontend/src/lib/navDock.js` | Pure nav rules shared by the sidebar and the dock: `navAllowed(item, user)` (guest / `feature` / `roleOnly`: the one permission gate), `holds(item, pathname)` (the page itself or, for a group, one of its pages), `sectionsFor(user)` (the sections with what the viewer may open), `inSettings(pathname)`, `countIn(entry, counts)`, and `dockFor(pathname, user)` → `{key, label, items, activeIndex, menu}`: inside a section its entries, elsewhere the sections with `activeIndex` -1. Tests: `navDock.test.js`. |
| `frontend/src/components/GlassDock.jsx` / `GlassDock.css` + `DockItem.jsx`, `DockMenu.jsx` | **The phone's only navigation** (under 768 px, on every page, since 2026-12-28; no hamburger, no drawer): a floating see-through bar. Left: the logo with the name of the section you are in; a tap raises `DockMenu` (Home, the sections, Settings). Right: the section's pages, the current one enlarged with its name on a sliding pill; outside a section the four sections, all named. Red counts on pages and menu rows, a dot on the logo for what waits elsewhere. Rendered by `Layout`; steps aside (slides out, `inert`) for anything in `DOCK_OBSTACLES` (open Friends chat, group chat input, Market batch bar, a Gomoku room, a Cheese Thief round), a focused text field or the keyboard. `body.has-dock` adds a spacer at the end of `.page-content`; `body.dock-up` lifts bottom toasts. Colours are the `--dock-*` tokens in `index.css` (light + dark); solid fallback without `backdrop-filter` or under reduced transparency / more contrast. A new bottom-fixed element must be added to `DOCK_OBSTACLES`. Tests: `glassDock.test.js`, browser check `tests/glass-dock-check.mjs`. See [navigation](Doc/navigation.md). |
| `frontend/src/components/ArchMark.jsx` | The arch logo; `small` is the cut for about 30 px and under. Used by the sidebar and the dock |
| `frontend/src/components/Layout.jsx` | The shell. Desktop: the sidebar is docked and **open by default from 1024 px** (closed on a narrower window), since 2026-12-27. The `«` in its header closes it, the ☰ at the top-left opens it, `[` does both. A choice is remembered in `localStorage['archbay.nav']` as `open`/`closed` and wins over the default. No hover, no rail, no breadcrumb (the owner rejected a hover-revealed spine on 2026-09-20). Phone: no sidebar; `GlassDock` at the bottom of every page. |
| `frontend/src/components/Sidebar.jsx` | The desktop navigation panel, rendered from `nav.js`: Home, then each section under a small grey title without an icon, all unfolded; a section folded by hand is kept in `localStorage['archbay.nav.folded']`. Settings is pinned in the footer. The logo links Home. `inert` while closed, so Tab cannot walk into an invisible menu. |
| `frontend/src/components/Topbar.jsx` | Left: `BackButton` on a phone, the ☰ on a desktop (hidden while the sidebar is open). Right: the avatar, a plain link to Settings. Nothing else, no site name: the space between is the holiday animation's. A guest has no settings page, so language stays in the bar beside log in / sign up |
| `frontend/src/components/DisplaySettings.jsx` + `src/lib/displaySettings.js` | Settings → System: language and appearance (light / dark / system), two `TabBar`s. `lib/displaySettings.js` is the one store for appearance, temperature unit and whether the cat roams (`readSetting` / `writeSetting` / `useSetting`): a choice is kept in `localStorage` (`archbay.theme`, `archbay.weather.tempUnit`, `archbay.pet.roam`; `<key>.by` = whose) and, signed in, on the account (`user.theme`, `user.temp_unit`, `user.pet_roam` through `PATCH /api/auth/me/settings`). `syncSettings(user)` from `AuthProvider`: the account's choice wins, a guest's or the same person's choice moves onto an account that has none, another account's is forgotten. No choice = light, °C and roaming, never written or uploaded (`ThemeProvider` in `App.jsx`, first frame in `index.html`). Dark mode is open to everyone, guests included, since 2026-12-30. Tests: `lib/__tests__/theme.test.js` |
| `frontend/src/components/BackButton.jsx` | The phone's one back button, on every page below the first level. Where it goes comes from `parentOf()` in `lib/navDock.js`, never from a page; a view without an address of its own (an open trip) sets it with `usePageBack()`. A page's own back button, for the desktop, carries the class `back-on-desktop` |
| `frontend/src/components/PageShell.jsx` | **The one page frame** (2026-12-24). `PageShell` / `PageHead`: `.page-shell` is as wide as the content area with no max-width of its own (side margins come from `.page-content` only), and every page opens with one `h1.page-title` at the left edge, actions at the right, optional subtitle. Forms, questionnaires and long text add `page-shell--narrow` (`--page-body-max`, default 760px): only what sits under the head is held and centred. **A new page uses this; never `container`, `container-fluid`, a nested `.page-content` or a page-level `max-width`.** Exceptions, listed in `tests/page-shell-rules.mjs`: Tarot / Tarot history / BaZi paint their own full-bleed surface, Memo is a two-pane tool on a desktop (the open view's head is an `h2.page-title`: `<PageHead as="h2">`), Farm is width-only while its scene is redrawn. Check: `tests/page-shell-check.mjs` (`STRICT=1`). |
| `frontend/src/components/Modal.jsx` | Shared modal shell (Escape, focus trap, scroll lock, `aria-modal`) + `ConfirmDialog`. **Use this for anything that covers the page — never a bare div, never `window.confirm`.** It portals out of its caller's subtree, so a surface with its own palette must redeclare its variables (and scrollbar theming) on the dialog — pass `backdropClassName` for that. |
| `frontend/src/holiday/` | **Holiday themes.** `config.js` is the table (id, days as `yearly` or `dates` by year, `load` = dynamic import); `active.js` is the one decision (`activeHoliday`: `?holiday=` preview, then the site setting, then the America/Chicago calendar day; pure); `HolidayDecor.jsx` is the mount (`<HolidayDecor slot="topbar\|sidebar\|login" />`, one line each in `Topbar.jsx`, `Sidebar.jsx`, `Login.jsx`; slot `nav` in `Sidebar.jsx`, `GlassDock.jsx` holds only the cat). On an ordinary day it renders its `children` (the member's cat, in the top bar and on the navigation bars) and no holiday file is downloaded. `christmas/` (21–27 December): sleigh in the top bar's free space (`Sleigh.jsx`, sized by `fit.js`), lights, sidebar snow, sign-in tree. `springFestival/` (dates listed by year in `config.js`, 2027: 5–11 February; **add the next year's line each year**): lion dance on plum-blossom posts (`LionDance.jsx`, laid out by `layout.js`), two lanterns, firecrackers at both ends, 福 on the sign-in card, and red values for the existing accent tokens scoped to `.topbar` / `.sidebar` / the sign-in page. Site setting: `horizon` picks auto / none / a holiday for everyone in System → Configuration (`site_settings.site_theme`, read through `check-session` into `useAuth().siteTheme`). Preview: `?holiday=<id>` / `?holiday=none`, kept per tab. Add a holiday = one table entry + one folder + its name in both dictionaries. See [Doc/holidays.md](Doc/holidays.md). Tests: `src/holiday/__tests__/`, browser check `tests/holiday-ui-check.mjs`, recordings `tests/holiday-preview.mjs`; `holiday-preview.yml` runs both on a PR. |
| `frontend/src/components/EnvRibbon.jsx` | Marks a non-production instance; renders nothing in production |
| `frontend/src/components/SocketProvider.jsx` | The app's single Socket.IO connection, alive for the whole session. `useSocket()` / `useSocketEvent()`. **Pages attach and detach handlers; a page must never call `socket.disconnect()`** — it would cut off notifications and chat everywhere. |
| frontend/src/components/WeatherCard.jsx | Polls every ten minutes. Reads `/api/weather/history` once for both the 30-day dots (`TempDots.jsx`) and the chart. WeatherCardView puts the text over `ArchScene.jsx`. Home.jsx uses lib/greeting.js above the card. |
| frontend/src/components/WeatherChart.jsx | Lazy; the points come in as `data` from WeatherCard. Plotly high/low lines (orange/blue), dashed forecast, shared unit, weekly comparison from lib/weatherTrend.js and accessible table. |
| frontend/src/lib/weatherScene.js | WMO mapping, wind priority and Chicago night boundaries: 15 weathers by day and night. `sceneArt(scene)` names the layers each one is painted from. |
| frontend/src/components/ArchScene.jsx / .css | The moving Gateway Arch. Still layers in `public/weather/` (`<tall\|wide>-<layer>-<light>.webp`), CSS transform/opacity motion, all of it off under `prefers-reduced-motion` and while scrolled away. New weather: add it to `sceneArt`; a test checks every layer file exists. |
| frontend/src/components/HomeCard.jsx | Home module card: painted icon (`public/home/<art>.webp`), title, tags. Used by AnnouncementsCard and PollCard. Titles, tags and the branch line are `.home-title` / `.home-tag` / `.home-branch` in index.css, shared with the market rail. |
| frontend/src/lib/weatherUnit.js | °C/°F maths and `useTempUnit()` for card and chart; the choice itself is the `temp_unit` setting in `lib/displaySettings.js`, default Celsius. |
| frontend/src/pages/dev/WeatherPreview.jsx | Development only, /dev/weather-preview displays all scenes with mock data. |
| `frontend/src/pages/Friends.jsx` + `Groups.jsx` + `components/ChatParts.jsx` + `components/ChatBubble.jsx` | **Chats (`/friends`): one list, groups in their own section above private chats**, newest first in each (2026-12-30; the Groups heading folds, kept in `localStorage['chats.groupsFolded']`, and shows the unread count while folded; `Friends.jsx` is the page, `Groups.jsx` holds only what the right pane shows for a group). One search box over everything; the round `+` opens Add a friend / Find a group / New group; the first row, Requests, holds friend and group-join requests (a contact request is answered in the chat itself or in Settings › Contact, which also holds who can see your contact info: nothing about contact info goes in Requests); friends with no messages come last. A person's picture is round with an online dot, a group's is square. Someone who is not a friend (Market Reach Out) carries a chip by the name. Everything else about a person or a group is behind `···` as a full sentence. Desktop: list left, conversation right; phone: one at a time with a back arrow. Head, bubbles menu, send button and sticker panel are shared through `ChatParts.jsx`: change them there. A message itself (its quote, reactions, recalled line, the menu a long press / hover `···` opens, the reply bar) is `ChatBubble.jsx`, for both kinds of chat; a new action on a message goes in `messageActions`. A picture pasted into the composer waits over it (`PictureBar`) until Send; a picture message has Copy image; both are in `lib/clipboardPicture.js`, private chat only (groups have no pictures). `frontend/tests/chat-actions-check.mjs` runs all of it at iPhone size in Chromium and WebKit on every PR (`.github/workflows/chat-check.yml`), because the iOS app shows this same site. A friend's remark (`···` → `components/FriendRemark.jsx`) replaces their name wherever only I look: this page, the contact-access list in Profile and the friend pickers, through `lib/friendName.js` `nameForMe`. Anything other people read (group chats, gift and contact cards, bills, games) keeps `display_name`. Under the head of a private chat, `components/DealBar.jsx` holds the next market step (see Market interest, reserved, sold). `/groups` and `/groups?g=<id>` redirect here (`ToChat` in `App.jsx`); `?with=<username>` and `?g=<id>` open that chat. |
| `frontend/src/pages/Bazi.jsx` | `/bazi` — a 算盘 / 合盘 tab shell. 算盘 (default): form → chart (问真-style table, five-element bar, 大运 track) → AI reading laid out as a seal (判词), four slips (用喜忌闲), luck-pillar cards, a 流年 thread and a 准/不准 checklist (saved on the server), then a 追问 button that opens a separate chat drawer (ReadingChat), and a 准/不准 block (ReadingFeedback). A 历史命盘 list reopens or hides past charts. 合盘 is in a separate file. Its own rice-paper palette under `.bazi`, like `.tarot`. |
| `frontend/src/pages/BaziCompat.jsx` | `/bazi` tab 合盘 — pick two of your own charts (left = 本命, right = 对象), click 合盘, see the compat result: double mini-chart row, score seal + verdict + chemistry, day-pillar card with 合冲 tint, five-element compare bars with 互补 chips, ten-god 4-pillar cards, 生肖, strengths / cautions / advice, 验证 checkmarks, 追问. Phone: pair stacks, mini-chart pillars go 2x2, columns collapse. 合盘历史 is a separate list under this tab. |
| `frontend/src/pages/Mbti.jsx` | `/mbti` — three-state page: intro (pick 25 / 60, back to the current result), quiz (progress bar + one statement + a five-option radio group; a tap picks and goes on except on the last question, which only *See my result* hands in; arrows only move the choice; Back / Next; *Start over* refetches the questions after `MBTI_QUESTIONS_CHANGED`), result (XL badge with -A / -T + nickname + description + five percentage bars, four vote bars for old results + strengths / blind-spots + match chips + retake + the list of earlier results, each opens in place). Browser check `frontend/tests/mbti-likert-check.mjs`. |
| `frontend/src/components/TarotRing.jsx` + `lib/tarotRing.js` | **The deck on `/tarot`**: a breathing pile you tap to shuffle, then a ring of all 78 cards (the taken ones leave it), on one canvas with no React render per frame. A swipe only rolls it and another one adds speed; the front card is drawn by tapping it, and a tap beside it rolls that card round. One transparent button lies on the pile, then on the front card: click, Enter, focus ring and the start of the flight all come from it; arrow keys roll a card at a time. `lib/tarotRing.js` is the geometry and the roll. Browser check: `tests/tarot-ring-check.mjs` (CI: `tarot-check.yml`). |
| `frontend/src/pages/TarotHistory.jsx` | `/tarot/history` — your interpreted spreads, newest first, 20 per page (*Older* pages back by `read_at`). Each row is a `<details>`: three thumbnails, date, rating, question; opens to the full reading. Unread draws are not listed. Linked from the Tarot page title row and back. |
| `frontend/src/pages/TarotDeck.jsx` | Two pages. `/tarot/deck` (牌组) — the seven streak steps with the reward days marked, then the deck in use: all 78 cards with the face each one shows you. `/tarot/album` (图鉴, linked from 牌组) — 经典系列, then 墨彩系列, each with its count and a progress bar; a face not won yet is a grey silhouette, one with spares shows ×2 and up. Tap any card on either page to choose its upgraded or classic face; one not won yet cannot be chosen. The same dialog gives a spare to a friend (`components/GiveFace.jsx`: `FriendPickList` in its `single` mode, also opened from a repeat in `FaceReward.jsx`). 牌组 is linked from the Tarot title row, beside 历史, and from the streak strip of the home daily card, which is the same `components/StreakDays.jsx` as here. `components/FaceReward.jsx` is the dialog that hands over the face won by the daily flip. |
| `frontend/src/components/ReadingChat.jsx` | **The question drawer**, shared by tarot and bazi. Right drawer on a desktop, full-height sheet on a phone; Esc closes, body scroll locks, the newest answer scrolls into view. The double-send guard is a ref, so two fast clicks cannot post twice. `inline` puts it in the page (tarot reading, home daily card); `plain` leaves out the empty line and the character count. |
| `frontend/src/components/ReadingFeedback.jsx` | **准 / 不准**, shared by tarot and bazi. 准 saves at once; 不准 reveals reason chips plus an optional line, then 提交. Loads your existing verdict on mount, so reopening shows what you said. |
| `frontend/src/components/TarotReading.jsx` | The "整体解读" section under the three cards: optional question → `POST /api/tarot/reading` → summary / three positions / one next step → 1–5 fit rating. Reads `retryable` off the error body to decide whether to offer *Try again*. |
| `frontend/src/components/FilterSheet.jsx` | **The one filter surface for Market Browse and Wanted** (2026-12-08). `FilterTrigger` (a *Filters* button with the applied count), `FilterChips` (applied criteria as one-tap-removable chips + *Clear all*) and `FilterSheet` (full-height sheet on a phone, centred dialog on a desktop, built on `Modal`: focus trap, Escape, `aria-modal`). The sheet edits a **draft**: Apply commits, Reset clears the draft, closing discards. Sections come from a page schema — `lib/marketFilters.js` has `marketBrowseSchema` (category / condition / delivery / just listed, each a URL param) and `wantedBrowseSchema` (category / wanted condition, in state); the on/off row is `Switch.jsx`, shared with `/pet`; the pure draft helpers are in `lib/filterState.js`. **Condition is its own section; `new` is never a delivery option.** No inline filter bar, no horizontal scrolling. Tests: `node --test src/lib/__tests__/marketFilters.test.js src/components/__tests__/filterSheet.test.js`; browser check `tests/filter-ux-check.mjs`. |
| `frontend/src/components/ImageCropModal.jsx` / `.css` + `lib/cropMath.js` | **The one upload crop step** (2026-12-23) for pictures that land in a fixed-shape frame: Profile avatar (`aspect={1}`, `round`, 640 px), Groups picture (the same, 1080 px), Places and travel guide covers (`aspect={16 / 9}`, 1600 px). Built on `Modal`, portalled to `<body>` because it opens over other dialogs. Drag, slider / wheel / pinch, arrow keys and + −. Opens filling the frame (zoom 1) and zooms out to `minZoom`, where the whole picture fits (corners on the circle when `round`); a blurred copy of the picture (`blurredCopy`, made by shrinking and growing a canvas, Safari has no canvas `filter`) fills the rest and is **baked into the exported file**, so every place that shows it gets a picture of exactly the frame's shape. Confirm returns a JPEG `File` already cut to the aspect, so no upload route changed. The pages clear the file input after reading it so the same photo can be re-picked. Geometry is pure (`minZoom`, `cropRect`, `panBy`, `outputSize`) and unit-tested; no dependency. **Listing photos are not cropped at upload**: Market cards are 4:5 frames handled by `FramedPhoto`; the swipe cards (home shelf, `/market/swipe`) pass it the photo box's own measured shape. Browser check `tests/image-crop-check.mjs`. |
| `frontend/src/components/FramedPhoto.jsx` + `lib/photoFit.js` | **A photo inside a fixed-shape frame.** Reads the real size at load: a photo near the frame's shape fills (`cover`); when filling would hide more than the frame allows it is shown whole (`contain`) over a blurred copy of itself (`img.framed-photo__bg`). Client-side only, so old photos get it too. Two optional props: `frame` (width / height) and `maxCropped`. Defaults are the listing card, 4:5 and a third (Market `ListingCover`, `ProfileListings`: whole when aspect > 1.2, or about 9:17 and longer). Group and place covers pass `COVER_ASPECT` / `COVER_MAX_CROPPED` (16:9, a tenth): Groups card `.gr-card__img` and room header `.gr-room__cover`, Places card `.pl-card__image` and detail `.pl-hero`; 4:3, square and portrait covers are whole, a cover cut to 16:9 at upload still fills. A square photo also gets `framed-photo--square`, which `Groups.css` shows as a circle (group pictures are cut round). The CSS in `index.css` is frame-agnostic (`img.framed-photo__bg[aria-hidden]`, `img.framed-photo.framed-photo--fit`): any positioned, clipping parent works, and it out-ranks a frame's own `.frame img { object-fit: cover }`. Only the Market hover / sold / paused restatements stay frame-specific. Unit test `photoFit.test.js`; browser check in `tests/image-crop-check.mjs`. |
| `frontend/src/components/SwipeDeck.jsx` / `SwipeDeck.css` + `StallStack.jsx`, `pages/MarketSwipe.jsx`, `lib/swipe.js`, `lib/sellerChat.js` | **Today's picks as a swipe deck** (`/market/swipe`, guest-readable; the phone's back button returns to the page you came from). `SwipeDeck` is the stack: the top card and the next two (real listings, `SwipeFace` is the one card face), pointer events for touch, mouse and pen, the drag written to CSS variables on the root (no render per move), `data-nodrag` so `useDragScroll` leaves it alone. Past 28% of the card's width or on a flick the card leaves (`throwDecision`); left skips, right saves to favourites; the ref's `swipe(dir)` runs the same animation for the buttons and the arrow keys; `canSwipe` returning false springs the card back (a guest's save opens the sign-up prompt). With `to` the stack is still, five deep, and every card links there: that is `StallStack`, the home version, upright cards fanned out like a hand so a strip of each back card's photo shows (one behind on each side on a phone, two from 768px; the fan is CSS in `.stall-stack`, `--fan` / `--fan-r`; it lies squared up, opens when 60% of it is on screen and folds again when it leaves at the bottom with under half showing, so scrolling back up the page closes it and going on down does not). `MarketRail.jsx` puts it on Home as the last module (order: greeting, weather, today's tarot card, announcements, poll, shelf; `home-stack--waiting` hides what is under the weather until announcements, poll and shelf have answered, 2 s at most; today's tarot card is not waited for), under the shelf's title and 全部 link: it reads `/rail/deck` and leaves out what today's round already swiped, and the link carries the top card's id as router state (`state.top`), which `/market/swipe` moves to the front, so both show the same card even when two workers cached different picks (everything swiped: the full deck; no listings: nothing renders). **Five cards to a round** (`lib/swipe.js`: the deck request is unchanged, the client deals; `dealt()` = `remaining()` cut to `round.limit` minus the swipes so far, `limit` missing = 5; `deal()` allows five more and notes in `from` how many were saved before; `replay()` un-swipes the latest five that the loaded deck still has, the saved ones too: `back` holds their ids and is then the whole hand, so nothing new joins and a favourite the server dropped after a reload is not replaced; the page remembers those saved ids in a ref (`kept`, not stored: after a reload the server's deck is without the favourites), so Undo of a right swipe on one sends no DELETE, and a save that fails after its card was replayed is reported; with nothing to bring back (the day changed under an open end screen) it deals the first five; `seen()` = photos of the latest five). Home needs none of it: its stack is what remains, so after a finished five it shows the next cards, and when the page is opened with `state.top` still unswiped and not the top of the hand, it deals the next five starting with that card (idempotent; no longer true once that card is swiped, so reload and back deal nothing). A missing or failed photo shows the placeholder icon (`SwipeFace`). The page: skip / message seller / save buttons, one-step Undo (also removes the favourite, after the save's own request has settled; still there on the end screen), an end screen shown inside the stage so the last card flies out over it: no heading, a fan of the photos of the five just seen (saved on top, `aria-hidden`), then three choices in a block 320px wide at most: 看更多 (`market.swipe.more`, primary, takes the focus, Undo beside it) and under it 再看一遍 (`replay()`, hidden when nothing can come back) and 去集市, equal; nothing left to deal: 再看一遍 is the primary and starts the day's deck again from its first five (`replay(…, true)`), 去集市 under it; nothing to replay either: 去集市 alone. After 看更多 / 再看一遍 / Undo there the focus moves to the top card (`SwipeDeck` ref `focus()`). A drag throws only the card it started on; a release after holding still (80 ms) is judged by distance alone. A save the server refuses with 400 / 404 (sold, paused, gone) leaves the card skipped; any other failure brings it back. Skips are not sent to the server: today's round (skipped ids, thumbnails of what was saved, `limit`, `from`) is in `localStorage['archbay.swipe.round:<username>']` (empty name for a guest), one per account, keyed by the Chicago day at the time of each write; the page remounts when the account changes. Message seller builds the Friends draft through `sellerChatState`, shared with Market's `handleReachOut`. No hint text anywhere on these surfaces; the controls carry `aria-label`s. Saved items: Market → `?tab=favorites` (login only) and the heart in `ListingDetailModal`. Tests: `lib/__tests__/swipe.test.js`, `components/__tests__/swipeDeck.test.js`, `tests/test_market_favorites.py`. |
| `frontend/src/pages/Feedback.jsx` + `lib/boardColumns.js` | `/feedback`, the Message Board. The compose box spans the page body (1080 px max); the list measures its own width and is one column below 720 px, two from there up; a phone stays one column on its side too (window short side under 600 px, `PHONE_SHORT_SIDE`). Cards are dealt left, right (`dealColumns`), each column its own stack, so the newest two share the first row and an opened thread grows only its column. DOM order on a desktop is left column, then right. Unit test `boardColumns.test.js`; browser check `tests/board-columns-check.mjs`. |
| `frontend/src/pages/Market.jsx` | The marketplace page: Browse / **Wanted** / Post Item / My Listings / **Meetup** tabs, filters in the query string (`cat`, `cond`, `del`, `new` — chosen in `FilterSheet`, `cond` is a comma list and the old `cond=new` link still works), and the `ListingCard` / `ListingDetailModal` / `SellerModal` surfaces. My Listings is narrowed with `Chips` (all / on sale / sold; the other statuses show under all), and deals the user has not reviewed are behind their own chip, which is there only while there are any; marking an item sold to a buyer opens the review form at once (check: `tests/market-review-check.mjs`). A sold listing renders with a grey mask + rotated `SOLD` stamp over its image (`.market-card__img--sold`, overlay is `pointer-events:none` so the card stays one click target). **Browse returns `status='active'` only** — the sold mask shows on My Listings and a seller's public page, never in Browse (deliberate, per PRODUCT.md 2026-09-28). **`ExportModal`**: fetches the server-drawn share card (`GET /api/market/export-card.png?lang=`, see `Backend/Service/export_card.py`) with the session cookie, shows it from a `blob:` URL and offers Download / Save-Share (phone: Save-Share only). 30 s fetch limit, Escape/close aborts the request, errors show inside the dialog. The dialog picks the format: **PDF (default, remembered in `localStorage['archbay.export.format']`) or image**; the PDF comes from `GET /api/market/export-listings.pdf` (`Backend/Service/export_pdf.py`) and the dialog then shows file name, listing count, pages and size, with Share / Open on a phone and Download / Open on a desktop. Progress shows inside the dialog, never under the full-screen loading overlay, so Close is always reachable and aborts the request. The multi-select bar has *Export selected* (active ones only, the rest are named as left out). Both files are drawn on the server: no html2canvas, no jspdf, no `window.print`, no client-side card DOM (`dict.test.js` enforces it). Browser checks: `tests/export-pdf-check.mjs` (mocked) and `tests/export-server-check.mjs` (real stack). For the PDF the dialog also has a file-name box (prefilled from `GET /api/market/export-options`, forbidden characters dropped as typed, helpers in `lib/exportFile.js`) and three contact ticks (address / phone / WeChat, off by default, disabled with a pointer to Profile when not saved); it reads the name back from `filename*=UTF-8''…` and shows how many photos did not load (`X-Export-Photos-Missing`). |
| `frontend/src/pages/MarketMeetups.jsx` | Market → Meetup: my agenda from `/api/market/meetups/mine` in three groups — Upcoming (accepted, soonest first), Pending (Accept / Decline inline), History (collapsed `<details>`: past, declined, cancelled, superseded). Row actions: Open chat, Add to Calendar (accepted), Reschedule (same `POST /meetup`, so the old slot is superseded), Cancel / Withdraw (confirm first). Owner-only; a guest's `?tab=meetup` falls back to Browse. |
| `frontend/src/components/MeetupTimePicker.jsx` | The one meetup time picker (chat "+" menu, the accepted card's *Propose new time*, the agenda's *Reschedule*): `datetime-local` in device wall time, default now + 1 h, hands the caller a UTC ISO string. Also exports `fmtMeetupAt` (Chicago) and the status label / chip-tone tables both surfaces share. |
| `frontend/src/pages/MarketWanted.jsx` | Market → Wanted sub-panel. Buyers post what they're looking for; sellers DM them (via `navigate('/friends',{state:{openChat,initialMessage}})`, same mechanism as Market's Reach Out). Three sub-tabs (Browse / My / Post). Browse filters (one category, wanted condition any / new / used) go through the shared `FilterSheet`; the server filters by category, the condition is applied on the client. Open to guests for browse; posting / fulfilling / deleting requires login. Fulfilled cards render dimmed with a line-through title. |
| `frontend/src/pages/Pet.jsx` | `/pet`, open to every signed-in member: adopt at the pet shop (`PetShop.jsx`) or care (the big cat on a cream disc, name with a rename pencil, level + stage pill, 换品种 opens the breed cards in a `Modal`, three thin meters, three chore buttons that grey out with 「今天已完成」, the 「到处跑」 switch (`Switch.jsx`, setting `pet_roam`: off = no cat in the shell), and at the bottom 弃养 behind a `ConfirmDialog`, which leads back to the shop). A cat whose breed was taken off the list sees the breed cards first and keeps everything else. **串门**: a friend's cat at `?u=` through the shared `FriendDrawer`, on the same `Stage`, with my own cat beside it; tapping their cat or the button pats it, once a day. A public page shows signed-in visitors the cat (`.pet-visit`), nothing to press. |
| `frontend/src/pages/Farm.jsx` / `Farm.css` + `components/farm/*` | `/farm` (login required): My Farm / Warehouse / Shop / Prices / Log, a friend's farm at `?u=` through the shared `FriendDrawer` (`components/FriendDrawer.jsx` + `lib/useVisit.js`: any page with a friend's place to visit uses these two); server-authoritative actions through one `act()`, per-page socket refresh, privacy-safe visitor cards, shared Modal / ConfirmDialog. My Farm is drawn land: `FarmScene` (SVG backdrop, one palette per sky phase in `SCENE_PALETTES`; measures the rest of the page so the scene fills one desktop screen; hens, sheep, a frog and drifting clouds are CSS keyframes that stop under reduced motion), `LandPlot` (isometric diamond tiles with two side faces that join into one field; no text at rest, everything in `aria-label`, hover tip; the diamond `.farm-hit` is the only tap target), `FieldCrop` (the plants standing in a plot's furrows, placed by `lib/cropField.js`, with their shadows and soil collars drawn by `LandPlot`), `PlotRing` (**the one plot highlight**, used for hover / focus / guide in the page and by the menu at the tile's measured box), `WastePlot` for every plot not bought yet, and `PlotMenu` — the ring menu on the shared `Modal` (seeds on top, shovel 7 / close 6 / hand 5, fertilizer at 12 while growing; stays open after a harvest). `CropArt` draws 12 crops × stages as SVG; `TreeArt` draws the mango and durian tree standing on the lawn beside the field (`TreeGround` is the spot under it); `FarmEffects` has the harvest flight and the unlock / level banner. See [Farm UI](Doc/farm.md#plot-menu-and-growth-stages-2026-12-23-local--unreleased). |
| `frontend/src/lib/cropField.js` | Where the plants of a plot stand, numbers only: `cropField(crop, stage)` gives each plant its ridge position, size and kind (row plant, trellis, tree), back to front; seedlings are the same for every crop. Tests: `cropField.test.js`. |
| `frontend/src/lib/farm.js` | Pure farm presentation helpers: `plotState` never promotes a server-growing crop to ripe; `growthInfo` (stage config `GROWTH_STAGES`, seconds to next stage / to ripe), `fieldStage` (adds `sown`, the seeds shown for the first tenth of the growth time, to what the land draws), `menuModel` (what the plot menu offers per state; a tree pit gets only its tree, a field plot never a tree), `isPit` / `fieldPlots` / `pitOf` / `plotName` for the tree pits beside the field, `plotDetails`, `isWilting`, `stolenBubbles`, `skyPhase` (day / dusk / night, Chicago); `secondsLeft`, `fmtDuration`, `groupShop`, `sellTotal`, `canSteal`. Unit coverage is in the explicit npm test list; browser matrix in `frontend/tests/farm-ui-check.mjs`. |
| `frontend/src/lib/farmPurchase.js` | The number each farm purchase carries: kept until the server says the purchase went through, so a second press after a lost answer repeats it. Tests: `farmPurchase.test.js`. |
| `components/farm/HarvestAll.jsx`, `PriceHistory.jsx`, `components/XpGuide.jsx`, `FarmPlay.css` + `lib/farmHarvest.js`, `farmShop.js`, `farmPrices.js` | Farm: harvest-all button and its summary (and `StealAll`, the one button of a friend's farm, which is otherwise drawn by the same `PlotGrid` / `LandPlot` as your own), unlock distance, XP guide (the same component behind the ! on My Profile), price accordion with an inline SVG chart (7 / 30 days, keyboard, table), which each Warehouse product opens too. Pure helpers are unit-tested; browser check `frontend/tests/farm-gameplay-check.mjs`. |
| `frontend/src/lib/radialMenu.js` | Geometry of the farm plot menu, numbers only: `radialLayout({seeds, width})` (one ring up to 7, 7 + 5 above that, a scrolling row when the screen is too narrow) and `placeMenu` (keeps the menu on screen). Tests: `radialMenu.test.js`. |
| `frontend/src/pages/fun/OnlineGomoku.jsx` / `.css` + `components/gomoku/*` + `lib/gomoku*.js` | Online Gomoku lobby, leaderboard (`?tab=ranks`) and room (`?room=<id>`, so a refresh returns to the game). `Rank.jsx` draws the ranks and the ranked / casual tag. `?ai=easy` / `?ai=medium` plays the computer in the browser alone: `ComputerGame.jsx` feeds the same `Room` from `gomokuLocal.js` (rules) and `gomokuAi.js` (scoring, no LLM). Board, mat, table and ink are canvas-drawn (`gomokuArt.js`), stones are SVG. Live check with three accounts: `frontend/tests/gomoku-live-check.mjs`. See `Doc/gomoku.md`. |
| `frontend/src/pages/fun/CatPuzzle.jsx` / `.css` + `components/catpuzzle/*` + `lib/catPuzzle.js` / `catArt.js` / `catSound.js` | Cats in Place: levels, `?tab=daily`, `?tab=ranks`. `lib/catPuzzle.js` is the solver and the game state, `catArt.js` paints the board, `CatBoard.jsx` takes the finger (tap = cross, double tap = cat, swipe = crosses, or clears them from a cross on), `Puzzle.jsx` is one puzzle with its hearts. In the levels a restart after a wrong cat turns the board and waits longer each time; the game is kept in the browser. Browser check: `tests/cat-puzzle-check.mjs` (CI: `cat-puzzle-check.yml`, which also leaves the screenshots and recordings). |
| `frontend/src/components/RankList.jsx` / `.css` | The one leaderboard list (gomoku, Cats in Place): place, face, name, score, my row. A page sets its colours with `--rank-*`. |
| `frontend/src/lib/sound.js` | The one synthesized-sound player (created inside a click, mute in localStorage); `farmSound.js`, `gomokuSound.js` and `catSound.js` only list their cues, `components/SoundButton.jsx` is their on / off button. |
| `frontend/src/lib/farmSound.js` | Four synthesized farm cues (plant / harvest / uproot / sell), Web Audio only, no files; created inside a click, mute stored in `localStorage['farm.sound.v1']`. Tests: `farmSound.test.js`. |
| `frontend/src/lib/bgm.js` | The one background-music player. A game adds `music: { src, seconds, gain }` to its `createSound`; taps, mute and close reach it from there, and it pauses with a hidden page. The MP3 (`src/assets/*-bgm.mp3`) is the loop with 0.1 s of itself wrapped round both ends, so the seam survives any decoder. Gain: 10 to 12 dB under the game's commonest cue. Tests: `bgm.test.js`; browser check `tests/game-bgm-check.mjs` (CI: `cat-puzzle-check.yml`). |
| `frontend/src/pages/Poker.jsx` / `Poker.css` + `lib/poker.js` + `lib/settle.js` | `/fun/poker`: Texas Hold'em chip scorer for a game at a real table. Setup / Game / Settle tabs on the shared `TabBar`; state in `localStorage`, nothing written to the server; players are typed in or picked from the host's friends through `components/FriendPickList.jsx` (reads `/api/friends/list`, shown by remark or display name with a search box; the table keeps the display name). `lib/poker.js` is the pure state and arithmetic (players, buy-ins, blinds rotation, results); `lib/settle.js` `settleBalances` pairs debtors with creditors (the bill pages' algorithm, generic over the unit). Tests: `poker.test.js`; browser check `frontend/tests/poker-check.mjs`. |
| `frontend/src/pages/TravelGuides.jsx` / `TravelGuide.jsx` + `components/TravelTabs.jsx` / `GuidePublishDialog.jsx` / `PlanDialog.jsx` (new / edit trip) / `PlaceFields.jsx` (country, then region or typed place) | `/travel/guides` (list, country and city dropdowns; names from `lib/countries.js`; regions from `i18n/regions.js`, generated by `scripts/build-regions.py`) and `/travel/guides/:guideId` (read-only days, copy dialogs), both open to visitors; the tabs shared with `/travel`; the owner's publish dialog opened from `TravelPlanner.jsx`. Live browser check `frontend/tests/travel-guides-check.mjs`. |
| `frontend/src/lib/billGroups.js` + `components/ExpenseDateGroups.jsx` | **Folding expense list**, shared by Bill Split (`by="month"`) and the travel planner (by day, the default). `inRange` / `rangeStart` back Bill Split's time filter (`1m` / `3m` / `1y` / `all`, calendar months, cutoff day included, future dates kept, undated only under `all`); `groupExpenses` returns `{key, items, total}` newest first, undated last. The newest group is open unless the reader toggled it. **The filter only hides rows: totals, charts, balances and settlement always read every expense.** Fold state lives in the component unless the page passes `toggled` / `setToggled` (Bill Split does, so it survives a tab switch). See [Bill Split](Doc/bill.md). Tests: `billGroups.test.js`, `expenseDateGroups.test.js`; browser check `frontend/tests/bill-groups-check.mjs`. |
| `frontend/src/components/PetShop.jsx` + `lib/petShop.js` | Adoption: nine kittens in three rows of three cabinets; tap one → it meows → the door swings open and the page moves in → name card. **The shop front is a still image** (`src/assets/pet-shop/phone.webp` + `door-phone.webp`, `wide.webp` + `door.webp`): no cats and no words in it. To replace it, swap the files and set the positions in `lib/petShop.js`, nothing else. One shade layer multiplied over the picture makes the dark theme and dims the cabinets that were not picked. All nine kittens move at once, each on its own clock, drawn by two web workers (`lib/kittenWorker.js`) at the sharpness the device keeps up with; under `prefers-reduced-motion` they are stills. |
| `frontend/src/components/CatArt.jsx` | `<Cat breed stage size />` — a sitting still of the cat drawn by `lib/cat3d.js`. A kitten is the same drawing on a smaller body (`lookOf`), never a second one. `--cat` resizes it from CSS. A breed that is not in `LOOKS` shows the mascot. |
| `frontend/src/components/CatLive.jsx` | The live cat inside the `/pet` stage: one rAF loop picks a clip of `lib/catClips.js`, draws it on a canvas at 30 fps (resolution follows the measured frame time) and writes `transform` on the wrapper (no layout). Pauses while `document.hidden`, clamps to the stage via `ResizeObserver`, holds one pose under `prefers-reduced-motion: reduce`. Tap the floor to call it, tap it to pet it; it never follows the pointer. Two can share a stage (`at`, `follows`). |
| `frontend/src/lib/cat3d.js` + `lib/catClips.js` + `components/CatCanvas.jsx` | The rendered cat, our own drawing and code, no image files or 3D library: `render(pose, look, px)` returns RGBA pixels, `poseAt(clip, t, dir)` is a pure function of time (14 clips), `CatCanvas` places and paints it. `lookOf(breed, stage)` gives a kitten its small round body. **`LOOKS` is the list of breeds** (`blue`, `tuxedo` = 梵色, the site mascot, `calico`, `golden`, `black`, `siamese`, `mainecoon`, `tabby` = 狸花, `ragdoll`): to add one, add its coat there (`shape.fluff` is long fur, `tuft` lynx ears, `rings` a banded tail), its slug to `pet_db.BREEDS`, a cabinet in `lib/petShop.js` and its name to `pet.breed` in both dictionaries (`cat3d.test.js` checks that the three agree). |
| `frontend/src/components/PetCompanion.jsx` + `lib/petRounds.js` + `lib/myPet.js` | **The member's own cat in the shell**, on every page but `/pet`. `<PetCompanion spot="nav" />` in `Sidebar.jsx` and `GlassDock.jsx`, `spot="topbar"` in `Topbar.jsx`, each inside a `HolidayDecor`: no cat in the shell during a holiday, nor with 「到处跑」 off. One cat shared by the lanes: it naps on the navigation bar and runs through the top bar now and then. What it does is `petRounds.js` (pure, unit tested); `myPet.js` asks `/api/pet/me` once per sign-in and `/pet` writes changes to it. No cat, a guest: nothing. No pointer events; still under reduced motion. Browser check and recordings: `tests/pet-companion-check.mjs`, `.github/workflows/pet-preview.yml` |
| `frontend/src/components/ProfileListings.jsx` | The listing grid on `/u/<username>`: renders what `/api/market/user/<username>` returns — active + reserved first, sold last (`market_db.get_profile_listings_by_user`, never paused/removed) — with the Market Sold mask on sold cards and no contact text. Pure, so `npm test` renders it through Vite's `ssrLoadModule` (`components/__tests__/profileListings.test.js`). |
| `frontend/src/pages/` | All page components |

### Data
| Path | Contents | Git tracked? |
|------|----------|-------------|
| `_data/market.db` | SQLite — **all** structured data: users, sessions, listings, images, categories, memos, messages, friends, groups, games, travel, bills, tasks, tarot readings and won card faces (`tarot_faces`, spares in `tarot_spares`), AI usage, XP (`user_xp`, `xp_events`), the cat (`pets`, `pet_interactions`), farm (ten `farm_*` tables; see `Doc/farm.md`) | No (gitignored) |
| `_data/notes/` | Per-user note JSON files | Yes |
| `Backend/data/tarot_deck.json` | 78 Rider–Waite–Smith cards: id, name, arcana, image filename, Waite's 1911 upright text, plus `name_zh` / `keywords_zh`. The Chinese layer is **authored in `scripts/tarot_add_zh.mjs`** (no open Chinese dataset exists) — edit it there and re-run, never in the JSON by hand. | Yes |
| `frontend/public/tarot/*.jpg` | RWS card scans, 78 files (~7.6 MB) from `metabismuth/tarot-json` (MIT); the deck itself is US public domain | Yes |
| `frontend/public/tarot/upgraded/*.jpg` | Upgraded card faces, named by card id, 700 × 1200 (all 78 cards, 20 MB). **To add one: drop `<id>.jpg` here, its `<id>.webp` in `silhouette/` and in `thumb/upgraded/`, and add the id to `UPGRADED_FACES` in `tarot_controller.py`** — a test fails if they differ. To redraw one, replace the file under the same name, and its thumb. A card without one shows its classic scan and is never a reward. Shown to people as 墨彩系列 / Ink series. | Yes |
| `frontend/public/tarot/silhouette/*.webp` | The same 78 as grey silhouettes (350 × 600, 0.25 MB in all): what `/tarot/deck` and `/tarot/album` show for a face not won yet, so the real one is neither shown nor loaded | Yes |
| `frontend/public/tarot/thumb/` | Small copies for `/tarot/album`, which lists 156 cards: `*.webp` of the classic scans, `upgraded/*.webp` of the upgraded faces (196 × 336, WebP quality 72, 3.1 MB in all) | Yes |
| `_data/users.json.migrated` | Pre-March-2026 JSON store, migrated into SQLite and renamed | Yes (inert) |
| `Key/r2_config.json` | Cloudflare R2 credentials | No (gitignored) |
| `Key/ai_config.json` | AI provider + key (`{provider, api_key, model}`; template at `ai_config.example.json`). Env vars `AI_PROVIDER` / `DEEPSEEK_API_KEY` / `ANTHROPIC_API_KEY` / `AI_MODEL` win over the file. `AI_ENABLED=0` is the kill switch. | No (gitignored) |
| `Doc/ai_service.md` | **Reviewed design** for the AI layer (`Backend/Service/ai/`): contract, quota keys, timezone, the eventlet constraint, tarot reading flow, history/rating tables. Read it before touching anything AI. | Yes |
| `PRODUCT.md` | Confirmed product record (users, positioning, brand, principles) used by the `impeccable` design skill | Yes |
| `.impeccable/` | Design-detector config + critique snapshots (`hook.cache.json` is gitignored) | Yes, except the cache |

---

## Development

### Local dev (recommended)
```bash
# Windows
scripts\dev.bat        # starts Flask + Vite, access http://localhost:5173

# Or manually
python app.py          # Flask on :5000
cd frontend && npm run dev   # Vite on :5173 (proxies /api to :5000)
```

## 开发宪法（2026-11-15）

Horizon 对代码的硬要求，每次动手前先过一遍：

1. **通用开发规则**：不重复造轮子、优先生成可复用的一层、先归档再删、交付说明写清复用/删除/归档 —— 统一见 `Horizon_agent/rules/common/general-development.md`；这里不重复。
2. **前端 i18n**：每个新的或改动的用户可见页面/组件，所有 UI 文本都走 `t()` + `frontend/src/i18n/en.js` 与 `zh.js`；在 390 和 1440 下切换中英文都不重载；迫降 `scripts/i18n-budget.json` 里的条目、永远不加。验收清单：`Doc/frontend-i18n-requirements.md`。

### Local production test
```bash
scripts\build-run.bat  # npm build → Flask serves dist/ on :5000
```

---

## Deployment

```bash
# Server (one command)
bash ~/deploy.sh       # calls scripts/deploy.sh in the project

# scripts/deploy.sh does:
# 1. git fetch + reset --hard origin/main
# 2. pip install -r requirements.txt
# 3. npm install + npm run build
# 4. sudo systemctl restart horisation
```

### Server details
- EC2: Amazon Linux 2023
- Python: 3.11 at `/home/ec2-user/venv311/`
- Service: `/etc/systemd/system/horisation.service`
- Nginx config: `/etc/nginx/conf.d/horizonyhj.com.conf`
- R2 config: `/home/ec2-user/Horisation/Key/r2_config.json` (manual, never in git)
- AI config: `/home/ec2-user/Horisation/Key/ai_config.json` (manual, never in git; copy `ai_config.example.json`). Without it every `/reading` answers 503 "config" and nothing else on the site is affected.

---

## API Endpoints

### Bill members

| Method | Path | Behavior |
|---|---|---|
| GET | /api/bill/bills/:id | Includes members_view with account and guest rows. |
| POST | /api/bill/bills/:id/participants | Add a guest by name. |
| POST | /api/bill/bills | Create a bill; the creator is its first participant, linked by `username`. |
| POST | /api/bill/bills/:id/participants/friend | Add friends and grant access. `{usernames: [...]}` (≤ 100) → 200 with `added` `[{username, participant}]` and `failed` `[{username, name, code}]` (`PARTICIPANT_NAME_TAKEN` / `NOT_A_FRIEND`); one refusal does not stop the others. `{username}` is the older single form (400 / 409). |
| POST | /api/bill/bills/:id/join | Open a shared bill and keep it in my list. `{split: true}`, from an invite card, also makes me a participant; access only when the bill is closed or my name is another account's. |
| POST | /api/bill/bills/:id/invites | `{to: [username]}` (≤ 12): a `[sys:bill_invite]` card (`{bill, name}`, **never an amount**) into each friend's chat. Only from someone on an open bill, only to friends; who is skipped is as in Game invites. 404 `BILL_NOT_FOUND`, 403 `NOT_ON_BILL` / `NOT_FRIENDS`, 409 `BILL_CLOSED`. |
| GET | /api/bill/bills/:id/invites | `{closed, joined}` for the card, and nothing else about the bill. |
| PATCH | /api/bill/bills/:id/participants/:name | Rename a guest and update expense references. Creator only; an account row answers `ACCOUNT_NAME_READONLY` 409. |
| DELETE | /api/bill/bills/:id/participants/:name | Remove an unused **guest** by ledger name. A name that belongs to an account answers `ACCOUNT_DELETE_BY_USERNAME` 409 — a share-link account and a guest can render as the same label, so a name cannot say which row was meant. |
| DELETE | /api/bill/bills/:id/members/:username | Remove an account row by username: its linked participant row, its settlement rows and its ledger access. The owner is protected (`MEMBER_IS_OWNER` 403). |

Member mutations (the PATCH and both DELETEs) are the creator's, or the
account's own row — which is how a person leaves a bill. Anybody else gets
`NOT_BILL_OWNER` 403 and nothing changes. The answer order is fixed and pinned
by tests: bill 404 → closed 409 → permission 403 → row checks (owner 403,
in-use 409, account-vs-guest 409, already-gone 200). Reading a bill still takes
only its six-character id; changing who is on it does not.

### Travel guides `/api/travel/`

| Method | Path | Behavior |
|---|---|---|
| GET / POST / DELETE | /api/travel/plans/:id/guide | Creator only. The publish dialog's state (`outdated` when the trip changed since) / publish or update (multipart `country`, `city`, `intro?`, `show_notes=1`, `cover?`, `remove_cover=1`) / unpublish. |
| GET | /api/travel/guides/places | Public. `places: [{country, cities}]` that have a visible guide, and `countries`, every ISO code one can publish under. |
| GET | /api/travel/guides?country=&city=&offset= | Public. Exact filters; `city` can be repeated (any of them). Cards, 24 a page, last updated first. `shared_by` is the display name or null, never the username. |
| GET | /api/travel/guides/:id | Public. The card plus `entries`; no plan id, members or expenses; `notes` only if the owner published them. |
| POST | /api/travel/guides/:id/copy | Login. `{plan_id?, name?, day?, entry_id?, to_day?}` → 201 `plan`. No `plan_id` = new trip; whole guide and one day are appended as new days; one entry goes on an existing `to_day`. 409 `PLAN_FULL` past 30 days, nothing copied. |
| PUT | /api/travel/guides/:id/taken-down | Admin. `{taken_down}`; the owner cannot republish or remove it meanwhile. |
| GET | /travel/guides, /travel/guides/:id | Public HTML with the text in the source. Gone or taken down: the plain shell plus `noindex`. |
| GET | /sitemap.xml, /robots.txt, /llms.txt | Public, built on each request from the visible guides. |

### Weather

| Method | Path | Response |
|---|---|---|
| GET | /api/weather | Public. Current and tomorrow temperatures in both units, legacy labels, wmo, wind_speed_kmh, wind_gusts_kmh and tomorrow.wmo. Missing measurements are null. |
| GET | /api/weather/history | Public. Daily high and low in both units, WMO, today and forecast flags. |

### Auth `/api/auth/`
| Method | Route | Auth | Description |
|--------|-------|------|-------------|
| POST | `/login` | Public | Login. Failures carry `code`: `INVALID_CREDENTIALS` 401 (wrong password, unknown and disabled accounts alike), `CREDENTIALS_REQUIRED` / `INVALID_JSON` 400, `LOGIN_FAILED` 500; `frontend/src/lib/loginError.js` maps them to `auth.*` keys. The typed username is matched exactly first; only if nothing matches is letter case ignored, and only when exactly one account matches. The session and `user.username` carry the stored spelling. |
| POST | `/signup` | Public | Invite-code signup `{username, display_name?, password, invite_code, accepted_terms: true}`; signs the new account in. `display_name` is free text (Chinese, duplicates allowed); empty falls back to the username. Failures carry `code` (`errors.<code>`): `USERNAME_REQUIRED` / `USERNAME_TOO_SHORT` (`min`) / `USERNAME_TOO_LONG` (`max`) / `USERNAME_INVALID_CHARS` 400, `USERNAME_TAKEN` 409 (case-insensitive), `SIGNUP_FIELDS_REQUIRED` 400, `TERMS_REQUIRED` 400 (`accepted_terms` must be the JSON value `true`), `INVITE_INVALID` 403, `RATE_LIMITED` 429 (10 submits / 10 min per client, 40 per invite code), `REGISTRATION_FAILED` 500. A taken name is only reported after the invite code has been accepted. A password that breaks the password rule still answers with the English sentence and no code. |
| POST | `/username-available` | Public + invite code | `{username, invite_code}` → `{ok, available: true}` or `{ok, available: false, code, params?}` (rule broken or taken). Answers nothing about accounts without a valid invite code: 400 `INVITE_REQUIRED`, 403 `INVITE_INVALID`. 429 `RATE_LIMITED`: 20 lookups / 10 min per client (`CF-Connecting-IP`, else `remote_addr`) and 100 per invite code, per gunicorn worker; 500 `LOOKUP_FAILED`. POST so the invite code stays out of URLs. `/signup` checks again. |
| GET / POST | `/invite-codes` | account `horizon` | List / create (`{code, valid_from, valid_to}`, `YYYY-MM-DD`, UTC days; the end day counts through 23:59:59). 409 for a code that exists |
| PATCH | `/invite-codes/<id>` | account `horizon` | `{valid_to}`: move the end date, nothing else; expired codes work again. Returns `invite_code`. 400 `INVALID_JSON` / `INVITE_DATE_INVALID` / `INVITE_DATE_ORDER` (before the start date), 403 `FORBIDDEN` (any other account, `admin` included), 404 `INVITE_CODE_NOT_FOUND` |
| DELETE | `/invite-codes/<id>` | account `horizon` | Delete a code |
| POST | `/logout` | login | Logout |
| GET | `/check-session` | Public | Check session; also carries `site_theme` |
| PUT | `/site-theme` | horizon | Holiday theme for the whole site: `auto`, `none` or a holiday id |
| GET | `/profile` | login | Get own profile |
| GET / PATCH | `/me/settings` | login | Own contact fields and who may see them, plus the choices in `market_db.CHOICE_FIELDS`, columns on `user`: `lang` (`en` / `zh`), `theme` (`light` / `dark` / `system`), `temp_unit` (`c` / `f`), `pet_roam` (`on` / `off`); `''` = never chosen. PATCH takes any subset; one invalid value → 400 and nothing is written. They also ride in the caller's session payload, never in a public profile |
| GET | `/xp` | login | 经验值: `xp`, `level`, `level_name`, `next_level_name`, `next_xp`, `progress` (0–1), `streak_days`, `week` (7 × `{day, drawn}`), `hidden_tag`, and the XP guide's `levels` (each with the `crops` it unlocks) and `xp_sources` |
| GET | `/users/<u>/public` | login | Public card: display name, avatar, bio, plus `level`, `level_name`, `hidden_tag` |
| PUT | `/profile` | login | Update display name / email |
| PUT | `/password` | login | Change own password |
| POST | `/avatar` | login | Upload avatar to R2 |
| POST | `/register` | admin | Create user. Same username rule and codes as `/signup` (both call `user_manager.create_user_coded`), plus `CREDENTIALS_REQUIRED` and `INVALID_ROLE` 400 |
| GET | `/users` | admin | List users |
| PUT | `/users/<u>/role` | admin | Change role |
| PUT | `/users/<u>/status` | admin | Activate/deactivate |
| PUT | `/users/<u>/profile` | admin | Edit name/email |
| PUT | `/users/<u>/password` | admin | Reset password |
| DELETE | `/users/<u>` | admin | Delete user |
| PUT | `/accept-terms`, `/ai-consent` | login | Record the agreement to the Terms / to the AI notice, once (the first date stays). Return `user`, the caller's session payload, which carries `needs_terms` and `ai_consent`. |

### Announcements `/api/announcements` and `/api/admin/announcements`

| Method | Endpoint | Access / behavior |
| --- | --- | --- |
| GET | `/api/announcements` | Optional login; newest ten visible rows, unread_count and server seen_at; guests have no unread state |
| POST | `/api/announcements/seen` | Login; monotonic watermark; `announcements_seen {seen_at}` to own user room |
| GET / POST | `/api/admin/announcements` | Horizon only; all rows with computed visible / create (201), broadcast `announcement_new {id}` |
| PUT | `/api/admin/announcements/<id>` | Horizon; partial content/tone/link/duration/API-only starts_at; no re-notification |
| POST | `/api/admin/announcements/<id>/archive` | Horizon; archive; broadcast `announcement_archived {id}` |
| DELETE | `/api/admin/announcements/<id>` | Horizon; hard delete; same archived broadcast |

Plain text only; per-language title ≤120/body ≤1000, at least one title/body;
info/warning, internal path ≤200, duration whole numeric 1–720 hours or no end.
Visibility filters status/start/end on read, without writes to announcement rows.
The publish form is now-only. Full field/error/expiry contracts: [Doc/announcements.md](Doc/announcements.md).

### CSV `/api/csv/`
| Method | Route | Description |
|--------|-------|-------------|
| POST | `/preview` | Preview first N rows |
| POST | `/summary` | Full file statistics |

### Memos `/api/memos/`
All login required. Full CRUD + `/complete`, `/statistics`.

Pages: `/hormemo` (the outside: Today, Tomorrow, This week, All to-dos, Special days, Shopping list, the projects) and `/hormemo/:view` (`today`, `tomorrow`, `week`, `all`, `shopping`, `birthdays`, or a project id; an unknown one goes back to `/hormemo`). Adding and editing go through one bar, `components/MemoSheet.jsx`, which sits on the phone's keyboard (`--kb`). A memo's `type` is no longer picked: `grocery` is set by the shopping list, and an older memo's type is shown as a tag (`tagsOf`) and stays stored until that tag is taken off (`tagFields`). Pictures: `public/memo/*.webp`. Browser check: `tests/memo-ui-check.mjs`.

### Market `/api/market/`
Failed responses from the category, listing, review, wanted and meetup routes are `{ok: false, code, error, params?}`: `code` is a stable machine-readable key the client translates (`errors.<code>` in `frontend/src/i18n`), `error` stays the English sentence for older clients, `params` carries values the sentence interpolates (`max`, `days`, `name`, `status`). Bulk `skipped` rows carry the same `code`. Sublet routes and the AI autofill passthrough (`error_kind`) are not coded yet; `tests/test_market_error_codes.py` lists them as the only exceptions.

| Method | Route | Auth | Description |
|--------|-------|------|-------------|
| GET | `/new-count` | login | `{ok, count, seen_at}` from the per-user Market watermark; first contact anchors at server now. Legacy `since` is ignored; own listings and moderation exclusions remain excluded. |
| POST | `/seen` | login | No body; monotonically advances the server watermark, returns `{ok, seen_at, count: 0}` and emits `market_seen {seen_at}` only to `user_<username>` for cross-device clearing. |
| GET | `/categories` | login | Active categories for forms (`slug`, `label`, `label_zh`, `order`, `active`, `icon`) |
| GET | `/categories/all` | admin | All categories incl. inactive |
| POST | `/categories` | admin | Create category (`label` = English, `label_zh` = Chinese; both required, 400 `LABEL_ZH_REQUIRED` otherwise) |
| PUT | `/categories/<slug>` | admin | Update label / label_zh / order / active / icon (`label_zh` required, same 400) |
| DELETE | `/categories/<slug>` | admin | Delete category |
| GET | `/listings` | login | All active listings |
| GET | `/rail` | optional | **Today's picks** — three slots `hot` / `fresh` / `rotate` for the home rail (the frontend reads `/rail/deck` since the shelf became a stack; nothing in it calls `/rail`). Chosen once per `(day, seed)`: hot = highest `view_count` (newer wins), fresh = newest `created_at` (not hot), rotate = fewest rail-days in last 14 → fewest views → `hash(day\|seed\|id)` tie-break (not hot/fresh). Only `rotate` depends on seed. The choice (slot + id only) is cached in-process for 5 minutes, per gunicorn worker; every request re-reads those rows (`market_db.get_rail_items`) and picks again if one was deleted, is not `active` or has no photo. Never cache listing data here. Impression row written per slot per call (idempotent). Guest-readable. |
| GET | `/rail/deck` | optional | **The swipe deck** `{ok, day, items}`: the three picks of `/rail` with seed 0 (same selection, same cached choice, `slot` set), then every other candidate in the rotate order (`slot: null`), at most 30 (`DECK_MAX`). Only the three record impressions. The viewer's own listings and the ones they saved are dropped after the selection (before the cut to 30 and before any dict is built), so one person's favourites never move the shared picks. |
| PUT / DELETE | `/listings/<id>/favorite` | login | Save / unsave, both idempotent → `{ok, favorited}`. PUT: 404 `LISTING_NOT_FOUND` (missing, hidden or blocked), 400 `LISTING_UNAVAILABLE` (not active or reserved), 400 `OWN_LISTING`. Table `listing_favorites` (`UNIQUE(username, listing_id)`). **Who saved is private: no payload carries a saver's name. How many saved is public: `favorite_count` on every listing dict** (Market shows it beside the views on the card and in the detail, hidden at 0; not in the stranger's stub of a paused listing). Rows go when the listing or the account is deleted. |
| GET | `/favorites` | login | `{ok, listings}` the caller saved, newest saved first: active, reserved and sold (sold without contact text); paused, removed, hidden and blocked are left out. `GET /listings/<id>` carries `favorited` for a signed-in viewer who is not the seller. |
| POST | `/listings` | login | Create listing (multipart, up to 3 images) |
| GET | `/listings/<id>` | login | Single listing. Increments `view_count` unless `?track=0` |
| PUT | `/listings/<id>` | login | Edit (seller only) |
| POST | `/listings/<id>/images` | login | Append photos (multipart `images`, seller only) up to the 3-photo total; validated and refused before anything reaches R2, R2 objects dropped if the DB step fails. Returns the listing; id, share URL and `view_count` untouched. |
| DELETE | `/listings/<id>/images/<image_id>` | login | Remove one photo (seller only): DB row first, R2 object best-effort. 404 `IMAGE_NOT_FOUND` when the photo is not on this listing. |
| DELETE | `/listings/<id>` | login | Delete + R2 cleanup (seller only) |
| POST | `/listings/<id>/share` | login | `{to}`: the seller puts an active listing of theirs in the chat with `to`, as `[sys:listing]` → 201 `{ok, message}`. 404 `LISTING_NOT_FOUND`, 403 `SELLER_ONLY` / `BLOCKED`, 400 `LISTING_UNAVAILABLE` (not active) / `USER_NOT_FOUND` |
| POST | `/listings/<id>/sold` | login | Mark as sold; a `buyer` opens the deal both sides review, and posts `[sys:sold]` in their chat |
| POST | `/listings/<id>/restore` | login | Restore sold → active; a deal still waiting for a review is called off (`[sys:sold_update]`) |
| POST | `/deals/<id>/review` | login | Buyer or seller reviews the deal, once (409 `ALREADY_REVIEWED`); posts `[sys:reviewed]` in their chat, without rating, tags or note: reviews are blind until both are in or 7 days passed |
| GET | `/my` | login | Current user's listings |
| GET | `/export-card.png` | login | Share card PNG of own active listings; `lang`, optional `ids` (own + active only, ≤ `BULK_MAX_IDS`). Dated filename, `X-Export-Count`. 400 `NO_ACTIVE_LISTINGS` |
| GET | `/export-listings.pdf` | login | The same listings as a PDF: a cover and one page per listing with its photos, full description and one link each; `lang`, optional `ids`, `contacts=address,phone,wechat` (ticked profile details for the cover, default none), `filename` (cleaned; empty = default). `private, no-store`, `Content-Disposition` with `filename*=UTF-8''…`, `X-Export-Pages`, `X-Export-Count`, `X-Export-Photos-Missing`. 400 `NO_ACTIVE_LISTINGS` / `BULK_TOO_MANY` |
| GET | `/deals/pending` | login | `{ok, deals}` the caller has not reviewed yet, as buyer or seller, newest first: `listing_title`, `listing_price`, `thumb` (first photo or null), `my_role`, `counterpart` |
| GET | `/export-options` | login | For the export dialog: `{ok, filename, contacts: {address\|phone\|wechat: {available, value}}}` — the default PDF name for `lang` and which of the caller's own profile contact details exist. Sent only to the caller. |
| POST | `/listings/<id>/click` | optional | `{source}` → `{ok, counted}`; authenticated user/listing/source 10 min, anonymous IP/listing 60 s; check + insert + counter update in one SQLite transaction |
| GET | `/listings/<id>/funnel` | seller/admin/horizon | Rail impressions, clicks, unique/anonymous clicks, distinct interested buyers, CTR and contact rate (capped at 1) |
| GET | `/my/funnel` | login | Batched funnel map for own active + sold listings; three grouped metric queries |
| GET | `/wanted` | optional | Open wanted posts (reverse of listings — buyer posts, sellers reach out). Optional `?category=`. Guests can browse. |
| POST | `/wanted` | login | Create a wanted post `{title, description, category, contact?, price_min?, price_max?, condition='any'|'new'|'used'}` |
| GET | `/wanted/mine` | login | All your wanted posts (open / fulfilled / removed), newest first |
| GET | `/wanted/<id>` | optional | Single wanted post |
| PUT | `/wanted/<id>` | login | Edit (buyer only) |
| POST | `/wanted/<id>/fulfilled` | login | Buyer marks "I found it" — drops out of the open feed |
| POST | `/wanted/<id>/reopen` | login | Undo fulfill |
| DELETE | `/wanted/<id>` | login | Delete |

Reach Out on a wanted post opens a DM with the buyer (same `navigate('/friends',{state:{openChat}})` as listings' Reach Out). No system bubble is posted on wanted (unlike a listing's Message Seller) — the roles are swapped, there is nothing to "interest" in.

#### Meetups (`market_meetups`)
A face-to-face time for a listing between its seller and one buyer. Lifecycle: `pending` → `accepted` | `declined`; `pending`/`accepted` → `cancelled` (either party) or `superseded` (a newer proposal for the same listing + pair). Every transition is a chat card: `[sys:meetup]` for a new time, `[sys:meetup_update]` for a status change; the chat folds the latest update into the original card. `meetup_worker.py` fires the 15-minute reminder for `status='accepted' AND notified_at IS NULL` only.

| Method | Route | Auth | Description |
|--------|-------|------|-------------|
| POST | `/meetup` | login | `{listing_id, at, buyer?}` (buyer when the seller proposes). Retires any live meetup for the same listing + pair as `superseded` (one update card each), then creates the new `pending` row. Returns `meetup`, `superseded`, `message`. |
| POST | `/meetup/<id>/respond` | other party | `{action: accept\|decline}`; 409 unless pending. Accepting also retires an older accepted slot for the pair. |
| POST | `/meetup/<id>/cancel` | participant | pending/accepted → `cancelled`; the proposer withdrawing their own offer uses this too. 409 once declined / cancelled / superseded. |
| GET | `/meetup/<id>.ics` | participant | Calendar file; 400 unless accepted. |
| GET | `/meetup/upcoming` | login | Next 5 accepted, soonest first (chat banner). |
| GET | `/meetups/mine` | login | Every meetup I am in, any status, with `listing_title` and `other_user`; pending first, then newest time first. Feeds Market → Meetup. |

### XP / levels (经验值)
Grants, all idempotent on `(username, kind, ref)`; daily caps count Chicago business days:
`daily_sign` +5 (ref = day) · `listing` +10 (3/day, ref = listing) · `deal` +30 to **both** parties
(ref = listing, so re-marking an item sold cannot pay twice) · `review` +10 to the reviewer (ref = deal) ·
`wall` +2 (3/day, ref = post) · `streak7` +20 when the daily-card streak hits a multiple of 7 ·
`pet_care` +2 (3/day, ref = day:action) · `pet_touch` +1 (3/day, ref = day:owner). Routine day cap is now 50.
Levels: 新村民 0 / 老村民 100 / 村民代表 450 / 村委委员 1500 / 村支书 4000 / 村长 30000.
**FX posting** (`POST /api/market/fx`) is open to `horizon`/`admin`, `fx_qualified`, **or level ≥ 3**
(`FX_POST_MIN_LEVEL` in `fx_controller.py`, mirrored in `Fx.jsx`). No leaderboard, by decision.

### Who Is the Undercover `/api/undercover/`
- `POST /rooms` · `POST /rooms/<code>/join` · `GET /rooms/<code>` · `POST /rooms/<code>/start|reveal|leave`
- 表：`uc_rooms`、`uc_players`；题库 `Backend/data/undercover_words.json`（90 组，没有英文版；每组 `[平民词, 卧底词]`，每个词全库只出现一次、最多 6 个字，检查在 `tests/test_undercover_words.py`）
- 页面 `/fun/undercover`（`?room=<房间码>` 直接进房间）

### Game invites `/api/game-invites`
Login required. Cheese Thief, Cat King, Undercover and online Gomoku (`GAMES` in `game_invite_controller.py`).
- `POST` `{game, room, to: [username]}`: a `[sys:game_invite]` card into each friend's chat. Only from someone sitting in a room that is open, only to friends. A friend already in the room, behind a block, asked into this room in the last 10 minutes, or sent 10 invites in that time is skipped and the answer is still ok. 404 `ROOM_NOT_FOUND`, 403 `NOT_IN_ROOM` / `NOT_FRIENDS`, 409 `ROOM_FULL` / `GAME_STARTED`.
- `GET /<game>/<room>` → `{status: open|full|started, in_room}` and nothing else about the room. Tests: `tests/test_game_invites.py`.

### Cats in Place `/api/cat-puzzle/` (猫猫归位)

Login required. `cats` is the column of the cat in each row. Details: `Doc/cat-puzzle.md`.

| Method | Path | What it does |
|--------|------|--------------|
| GET | `/level` | The level I am at, or when the next ones open (twenty every six hours) |
| POST | `/level/<level>` | `{cats}`: clear it, answers with the next |
| GET / POST | `/daily` | Today's puzzle if I opened it / open it, which starts the clock |
| POST | `/daily/clear` | `{day, cats}`: the first clear sets the time |
| GET | `/leaderboard/<daily\|levels>` | Top 100 and me |

### Cheese Thief `/api/cheese-thief/` (奶酪大盗)
Login required. 4–8 players, one phone each. Full rules, fields and error codes: [Doc/cheese-thief.md](Doc/cheese-thief.md).
- `POST /rooms` · `POST /rooms/<code>/join` · `GET /rooms/<code>` · `POST /rooms/<code>/settings|seat|look|kick|start|night|pick|extend|vote-now|vote|again|leave`
- 表：`ct_rooms`、`ct_players`。**阶段不存库**：只存 `started_at` 和各段时长，读时按服务器时间算（`Backend/Service/cheese_thief.py`）；没有定时任务。
- `GET /rooms/<code>` 只返回调用者此刻该看到的；别人的身份、骰子、同伙、谁拿了奶酪在 `result` 之前不出现。改 `ct_db.state` 必须跑 `tests/test_cheese_thief.py` 的泄密测试。
- 等人时：`seat` 1–8 是老鼠的号码，`look` 是毛色和配件（一桌里毛色不重复），房主可以 `/kick`。
- 只算一次的写入（开始、偷看、选同伙、投票、最后一票出结果、换座位）都是带条件的 UPDATE。
- 页面 `/fun/cheese-thief`（`pages/CheeseThief.jsx`，`components/cheese/`，`lib/cheeseThief.js`，`lib/cheeseSound.js`）。夜里由房主手机的语音带大家睁眼闭眼（16 句口令，键 `games.cheeseThief.say.*`，出声只走 `cheeseSound.call()`），睡着的人不点屏幕；醒着和睡着的画面必须同版式同底色：改夜间面板后跑 `frontend/tests/cheese-thief-live.mjs`。
- 时长的默认值和上下限只在 `cheese_thief.SETTINGS`（每钟头 5–30 秒、讨论 2–10 分钟、投票 15–60 秒）；房主在等人页用 `/settings` 改，开始时抄进 `durations_json`；讨论中 `/extend` 加 1 分钟（`discuss_extra`，一局最多 300 秒）。每个钟头等长，不提前结束。

### Who's the Cat King `/api/cat-king/` (谁是猫猫王)
Login required. 2–10 players, one phone each. Rules, missed turns and states: [Doc/cat-king.md](Doc/cat-king.md).
- `POST /rooms` · `POST /rooms/<code>/join|settings|seat|kick|start|play|take|back|next|again|leave` · `GET /rooms/<code>`
- 表：`ck_rooms`（`match_json` 是整局，含所有人的手牌）、`ck_players`。规则只在 `Backend/Service/cat_king.py`；没有定时任务，有人取状态时才往前走。
- 状态只从 `cat_king.view` 出去：别人的手牌和没翻开的牌不出现在任何响应里。改它必须跑 `tests/test_cat_king.py`。
- 页面 `/fun/cat-king`（`pages/CatKing.jsx`，`lib/catKing.js`，`lib/catFace.js`）。

### Poker Chips（德州扑克计分）
- **没有新接口，没有表，不写服务器。** 唯一的请求是选玩家时读 `GET /api/friends/list`（`components/FriendPickList.jsx`，通用的好友多选列表）。页面 `/fun/poker`（`pages/Poker.jsx`、`Poker.css`），整桌状态存在浏览器 `localStorage['archbay.poker.v1']`。
- 只记筹码：页面上不能出现兑换比率、金额或付款字样（`frontend/tests/poker-check.mjs` 会扫）。
- 规则在 `lib/poker.js`（纯函数）；「谁给谁」用 `lib/settle.js` 的 `settleBalances`，和分账是同一个配对算法。详见 [Doc/poker.md](Doc/poker.md)。

### Truth or Dare `/api/tod/`
- `GET /prompts?level=` · `POST /draw` · `POST /rate` · `GET /stats`
- `adult` 档在页面上写 18+；`random` 也会抽到它。每台设备第一次点这两个中的任何一个时确认一次（localStorage `archbay.tod.adult_ok`）
- 表：`tod_draws`、`tod_ratings`；题库 `Backend/data/tod_prompts.json`（376 条，六个池各至少 60 条不重复；只有中文 `text`）。**旧 ID 不能改、不能换题意**：评分按 ID 存，`tests/fixtures/tod_legacy_prompts.json` 锁着最早的 128 条。意思相同的旧题用 `same_as` 指到同一条，抽题时算一道；新题不许用 `same_as`，重复就换掉
- 抽题在 `frontend/src/lib/todDeal.js`（纯函数，测试 `todDeal.test.js`）：翻开才算用过，换牌、换难度都不清空；某一档的真心话或大冒险用完，只洗那一堆，并避开最近看过的一半。题库检查 `tests/test_tod_bank.py`
- 页面 `/fun/truth-or-dare`（`pages/TruthOrDare.jsx` 选难度，`pages/tod/Table.jsx` 牌桌，爱心和雷雨是 `pages/tod/Scenes.jsx` 的 `CardArt`）：真心话在上、大冒险在下，翻一张另一张退场；点牌上的按钮完成，左滑丢掉换下一张，只有 `adult` 档限 3 次；完成后约三次里有一次出星星，不点也能继续。**牌以外不加按钮，哪里都不加说明文字**，能左滑靠牌自己动一下来表示。牌上所有尺寸用 `--u`；题目分行在 `lib/todLines.js`，一张牌最多 5 行、每行 10 个字
- 改完跑 `frontend/tests/tod-deal-check.mjs`

### Farm `/api/farm/`

All routes require login and are open to every role since 2026-12-25 (guests get 401).
`farm_controller.FARM_CLOSED_BETA = True` would close the API to all but `horizon` again. See [Farm](Doc/farm.md) for fields, tables and errors.

| Method | Route | Description |
| --- | --- | --- |
| GET | `/me` | Own plots (each with `kind: field|tree` and `soil` 0–3), `soils:[{price,bonus,hours_pct}]`, `tree_pits:[{slot,level,crops,unlocked}]`, coins, platform level, inventory counts, unlocks/free seeds and Chicago day |
| GET | `/shop` | Categorized crops, daily prices/hot flag, unlock costs/levels, next plot and fertilizer; `progress`, `levels`, `xp_sources` from `xp_db` for the unlock guide |
| GET | `/prices` | Read-only Chicago daily board for all 12 crops: `day,items:[{slug,zh,en,category,price,prev_price,is_hot}]`; stored prices win, missing ones are computed without DB writes |
| GET | `/prices/history?crop=&days=7\|30` | Read-only `crop,days,today,points:[{day,price}]`, oldest first, ending on the Chicago today and starting no earlier than the first stored day; later days without a stored row are computed. 400 `UNKNOWN_CROP` / `BAD_RANGE` |
| GET | `/warehouse` | Own positive produce stock, today's unit prices, total and cap 200 |
| POST | `/buy` | `{token, item_type:'plot'}` / `{token, item_type:'unlock',crop}` / `{token, item_type:'fertilizer',quantity?:1}`; updated Me + `bought,cost,replayed`. `token` is the purchase number (16–64 letters, digits, hyphens): the same one again returns the first result and charges nothing. 400 `BAD_PURCHASE_TOKEN`, 409 `PURCHASE_TOKEN_REUSED` (same number, other item) |
| POST | `/plant` | `{slot,crop}`; updated Me + planted plot; seed debit / one-time L6 free sapling, level check. No per-crop limit (removed 2026-12-24). Trees (mango, durian) go only in their tree pit: slot 12 (level 5, mango) / 13 (level 6, durian), free rows created at that level; 400 `TREE_NEEDS_PIT` / `PIT_WRONG_CROP`, 404 `PLOT_LOCKED` below the level |
| POST | `/sell` | `{items:[{crop,quantity}]}`; updated Me + `sold:[{crop,quantity,unit_price,coins}],coins_gained`; 400 `BAD_ITEMS` / `NOT_ENOUGH_STOCK` (`crop,have`), 429 shared limiter; atomic batch and per-crop ledger |
| POST | `/harvest` | `{slot}`; updated Me + `gained,crop,farm_xp_awarded,xp_delta`; 200-unit warehouse cap |
| POST | `/harvest_all` | No body. Every ripe plot in one transaction; updated Me + `harvested:[{slot,crop,gained}],skipped:[{slot,code}],gained,farm_xp_awarded,xp_delta`. A plot that does not fit whole stays. 400 `NOTHING_RIPE`; 409 `WAREHOUSE_FULL` when none fits |
| POST | `/steal` | `{owner,slot}`; one per friend/cycle, 30-minute protection, retain half, Chicago cap 10; no owner yield in response |
| POST | `/steal_all` | `{owner}`; every plot that may be taken from, one each, same rules per plot, one transaction. `stolen:[{slot,crop,gained}],skipped:[{slot,code}],gained`; none: 429 `DAILY_LIMIT` / 409 `WAREHOUSE_FULL` / 400 `NOTHING_TO_STEAL`. The only theft the page sends |
| POST | `/use_item` | `{item_type:'fertilizer',slot}`; updated Me + `new_ready_at`; one item per growing plot/cycle |
| POST | `/upgrade_plot` | `{slot,soil}`, `soil` = the level the plot has now; updated Me + `upgraded:{slot,soil},cost`. One level per call, field plots only, all 12 owned first. 400 `NEED_ALL_PLOTS` / `SOIL_MAX` / `PIT_NO_SOIL`, 402 `INSUFFICIENT_COINS`, 409 `PLOT_CHANGED` when the level is not the current one |
| POST | `/uproot` | `{slot,crop_seq}`; updated Me + `uprooted:{slot,crop}`. Growing crops only: 400 `PLOT_EMPTY` / `ALREADY_RIPE`, 409 `PLOT_CHANGED` when `crop_seq` is not the current planting. No refund, yield, XP, ledger or log row; `crop_seq` is not reset |
| GET | `/friends` | Public friend identity + `steal_count` (plots the caller can take from), those first, blocked pairs omitted |
| GET | `/u/<username>` | Friend-only plot view, no yield/fertilizer counts; `stealable,stolen_by_me`; strangers, blocks and self → 404 |
| GET | `/log?limit=50` | Own 30-day activity with display names, newest first (limit 1–100) |

Harvest and theft share `farm_daily` XP (+5, once per Chicago day) after
commit. Theft emits `farm_stolen` to the owner's user room and offline push,
merged per (thief, owner) over 60 minutes using committed log IDs (one notice per batch). A ripe
crop notifies nobody (reminder removed 2026-12-25).

### Tasks `/api/market/tasks/`

Every task payload carries `kind` (`request` or `offer`). Poster-only actions answer 404 for someone else's post, the wrong kind or the wrong status.

| Method | Route | Auth | Description |
|--------|-------|------|-------------|
| GET | `/categories` | optional | Fixed category list |
| GET | `/` | optional | Open posts, newest first. Optional `?category=`, `?search=`, `?kind=` (400 `BAD_KIND` for an unknown kind) |
| POST | `/` | login | `{title, description, category, bounty, location?, due_date?, kind?='request'}` → 201 `task`; 400 `BAD_KIND`. Create and edit share the limits: `AMOUNT_INVALID` (finite, 0–100000), `TITLE_TOO_LONG` 200, `DESCRIPTION_TOO_LONG` 5000, `LOCATION_TOO_LONG` 200, `BAD_DUE_DATE` (over 50 characters), `INVALID_JSON` when the body is not an object |
| GET | `/<id>` | optional | One post |
| PUT | `/<id>` | login | Edit (poster only); `kind` is fixed once posted |
| DELETE | `/<id>` | login | Delete (poster only) |
| POST | `/<id>/in-progress`, `/<id>/complete` | login | Requests only: `open → in_progress`, `open`/`in_progress → completed` |
| POST | `/<id>/close`, `/<id>/reopen` | login | Offers only: `open ⇄ closed`; 404 `TASK_NOT_FOUND` |
| GET | `/my` | login | Own posts, any status |
| GET | `/user/<username>` | login | Someone's open posts |
| GET | `/stats` | login | Own counts per status (incl. `closed`) + `total_paid` |

### Pet `/api/pet/` (电子猫)
Login required. One cat at a time.

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/me` | `pet` (null if none): `breed`, `name`, `hunger` / `mood` / `bond` (0–100, decayed as of today), `stage` / `stage_zh` / `stage_en`, `level` (1–10), `level_left` (points to the next level, null at 10), `today` `{feed, play, brush}` |
| POST | `/adopt` | `{breed, name}` → 201. 400 bad breed / name (1–12 chars), 409 already has one |
| PATCH | `/me` | `{name?, breed?}` — change either or both; level, meters and stage stay. 400 bad breed / name, 404 no cat |
| DELETE | `/me` | 弃养: the cat and its level go, `/adopt` works again. Same answer with no cat |
| POST | `/care` | `{action: feed\|play\|brush}` → `pet`, `applied` (false if already done today), `xp_added`, `xp_delta` |
| GET | `/friends` | `friends`: those of `moderation_db.visitable_friends` with a cat, as `{username, display_name, avatar_url, pet}` (`pet` as on a public page), still to pat today first |
| POST | `/pet` | `{username}`: pat a friend's cat once a day: cat +1 bond, caller +1 XP. 403 own cat, 404 no cat or not a visitable friend |

`GET /api/auth/users/<u>/public` carries `pet: {breed, name, stage, level, touched_today}` when the person has one and the viewer is signed in.

### Feedback `/api/feedback/`

- Named `messages.color_key` values come from `market_db.POST_COLORS` (Lv2+). Anonymous posts always force `default` (grey), regardless of level or client colour.
- All message shapes (including nested `reply_to` / `top_replies`) carry `is_anonymous` and viewer-specific `is_mine`. Anonymous authors serialize as `username: null`, `display_name: ''`, with null avatar/MBTI/zodiac; never link them to a profile.

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/messages` | Paginated top-level messages (6/page, `market_db.BOARD_PAGE_SIZE`; the page counts its pages from the `per_page` it gets back), top-2 replies, `colors`, `can_color`, `anon_left` (null for guests) |
| POST | `/messages` | Login; max 500 chars, existing content filter. Body: `content`, optional `reply_to_id`, `color_key`, `anonymous: bool` (default false). Returns scrubbed `message`, `is_mine: true`, `anon_left`. Anonymous cap: 3 retained posts/replies per person per UTC day; 429 `ANON_LIMIT_REACHED`, `params: {max: 3}`. No level gate or XP change. |
| GET | `/messages/<id>/replies` | Scrubbed replies/quoted parents, `is_mine`, `anon_left`; blocks/hidden exclusions use stored usernames |
| POST | `/messages/<id>/like` | Login; toggle like (unchanged) |
| DELETE | `/messages/<id>` | Login; delete own message by stored username (admin: any). No edit or reveal. |

Moderation report create/list/resolve payloads blank `target_owner` and `target_owner_display_name` for anonymous messages. Missing/deleted message targets also blank them (fail closed); internal moderation still uses the stored owner. Database downloads and Horizon_MCP read-only exports still contain the author: anonymity is an API/UI boundary, not removal from storage. See [storage](Doc/data_storage.md#table-messages-message-board).

### Tarot `/api/tarot/`
Login required, and open to every member — it carries no entry in `features.js`
and no `FeatureRoute`, the same as Market, Tasks, Message Board, Friends and
Groups. It was `['horizon']` only while it was being built (2026-09-08 to
09-10). Do not "re-gate" it by listing all five roles in `FEATURES`; a flag
naming every role is a gate that does nothing.

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/deck` | All 78 cards — the ring stands in this order |
| POST | `/draw` | Shuffles all 78 with `secrets.SystemRandom`, never `random`, stores the order in a new `tarot_readings` row and returns **only** `reading_id`. No card leaves the server here. |
| POST | `/pick` | Body `{reading_id, seat}`; `seat` is the card's index in `/deck` order (0–77), i.e. its place in the ring. Returns the card the server shuffled into that seat, in the next empty position (past → present → future), plus `done`. 409 for a seat already taken, a fourth card, or a lost race (the write is compare-and-swap on `spread_json`). |
| POST | `/reading` | Body `{reading_id, question?}`. The AI reads the spread **the server drew** — nothing about the cards travels up. 404 if the id is not yours; 409 until all three cards are picked. Idempotent: an already-read spread returns the stored reading without a model call or a quota charge. Errors carry `error_kind`, `retryable` and (for quota) `quota`; status 429 quota, 503 global cap / disabled / no key, 502 model failure. |
| POST | `/readings/<id>/rating` | `{rating: 1–5, note?}` — how well it fit. Only after a reading exists. Overwritable. |
| POST | `/daily/reveal` | Turn today's daily card face up (`tarot_daily.revealed_at`, idempotent; 404 `DAILY_NOT_DRAWN` before `/daily`). Pushes `tarot_daily_revealed` to `user_<username>` so the person's other open devices flip too. `GET /daily` carries `revealed`, and `faces: {due, step, reward_days}` (does today's flip win a card face; the day of the streak round, 1–7 once today is drawn; the days that win one), which the home daily card draws as its streak strip. The answer's `won` lists the faces this flip won: one on the first flip ever, one on streak days 3, 5 and 7, then again every 7 days (10, 12, 14 …). The first card is always new; after that 30% (`tarot_db.REPEAT_PERCENT`) is a card they already have, and always once all are won. A repeat carries its `spare` id. |
| GET | `/faces` | Every card with an upgraded face (`won`, `in_use`, `img`, `upgraded_img`, which is null until it is won, and `spares`: ids of the extra copies), plus `reward_days`, `step` (0–7 in the current round), `due` and `next_in`. Used by `/tarot/deck` and `/tarot/album`. |
| PUT | `/faces/<card_id>` | `{in_use: bool}` — show the upgraded or the classic face. 404 `FACE_NOT_WON`, 400 `INVALID_JSON`. |
| POST | `/spares/<id>/give` | `{to: username}`: give that spare copy to a friend, at once. They win the face, or get a spare of their own if they have it, and a `[sys:tarot_gift]` card lands in the chat. The id names one copy, so a repeated request gives nothing more. 403 `NOT_FRIENDS` or `BLOCKED`, 409 `SPARE_GONE`. |
| GET | `/readings` | Own interpreted readings, newest first (`limit` ≤ 50, `before` ISO cursor = last row's `read_at`). Used by `/tarot/history`. |

Upright only — the deck file carries no reversed meanings.

**AI reading.** Quota is per person per Chicago day: `user` 1, `vip`/`svip` 3, `admin`/`horizon` unlimited;
a site-wide cap of 100 ok calls per 24h and `AI_ENABLED=0` sit above that. A failed call is logged but
not charged; one automatic retry on timeout / 5xx. The model answers in JSON (`past`, `present`,
`future`, `summary`, `next_step`); if it breaks the schema the raw text is kept, shown whole, and still
charged. Prompt text lives in `Backend/Service/ai/prompts/tarot.py` and is versioned (`tarot-v1`);
bump `PROMPT_VERSION` whenever the wording changes so ratings stay comparable across versions.

The flow since 2026-12-31: tap the deck (after the one line on screen: hold a question and say it
three times) → shuffle → the ring opens → take three from its front; **each card turns over the moment it lands** and
its reading appears below at once. There is no separate reveal step.

`/draw` is called the moment the shuffle animation starts, before the reader has
touched anything; the card they then pick takes the next card in that order.
Which physical card you touch in a shuffled deck carries no information, so this
is as true as a real reading — but it means **the pick is theatre and the draw is
not**, and the two must not be conflated when changing this page.

### Reading feedback `/api/reading-feedback`
Login required. One verdict per reading, shared by tarot and bazi.

| Method | Path | Does |
|---|---|---|
| POST | `` (root) | `{feature, reading_id, verdict: up|down, reasons?, note?}`. 404 if the reading is not yours, 409 if it has no reading yet. Upserts. |
| GET | ``?feature=&reading_id= | Your own verdict, or `null`. |

Tarot follow-ups: `POST /api/tarot/readings/<rid>/ask`, `GET /api/tarot/followups/<fid>`, `GET /api/tarot/readings/<rid>/followups`. Backed by `tarot_followups`; AI feature `tarot_ask`.

### BaZi `/api/bazi/`
Login required, open to every member. Listed under Tarot in For Fun.

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/cities` | Birth places with longitude (for the datalist) |
| POST | `/chart` | `{date, time, place, longitude?, utc_offset?=8, gender}` → `{reading_id, chart}`. `time` is clock time; the server applies true solar time. Unknown `place` needs `longitude`. Writes a `bazi_readings` row. |
| GET | `/latest` | Your most recent chart + reading state, so the page reopens where you left it |
| GET | `/readings` | Your charts, newest first, one line each (pillars, birth, place, verdict) |
| POST | `/reading` | `{reading_id}` → starts the AI reading in the background, returns at once with `item.state` (`pending`/`done`). A done reading is returned free. Feature `bazi`: no per-person limit, 100/day site cap, 120 s read timeout, 3,500 tokens. |
| GET | `/reading/<id>` (= `/readings/<id>`) | Poll / open one. `item`: chart, `state` (`none` / `pending` / `done` / `error`), reading, `verify`, `followups`. A pending older than 4 min counts as lost and can be restarted. |
| PUT | `/readings/<id>/verify` | `{marks: {"0": "yes", "2": "no"}}` — the reader's 准/不准, whole set replaced |
| POST | `/readings/<id>/ask` | `{question}` (≤ 300 chars) → a follow-up answered in the background (feature `bazi_ask`: no per-person limit, 500/day site cap, 60 s, plain text). The model gets the chart, the reading, the marks and the last 8 Q&A. 409 before the reading exists. |
| GET | `/followups/<id>` | Poll one follow-up |
| DELETE | `/readings/<id>` | Hide one chart from you (row kept) |
| DELETE | `/mine` | Hide every chart of yours (rows kept) |

The prompt (`Backend/Service/ai/prompts/bazi.py`, `bazi-v1`) is Horizon's own persona and four asks (2026-10-12), plus: the chart is handed over finished and must not be recomputed, and the answer is fixed-shape JSON so the page can lay it out.

### BaZi 合盘 `/api/bazi/compat/`
Login required. Operates on two of the caller's own `bazi_readings`. Left = 本命, right = 对象.

| Method | Route | Description |
|--------|-------|-------------|
| POST | `/` (= `/api/bazi/compat`) | `{chart_a_id, chart_b_id}` → `{reading_id, item}`. Loads both charts, runs `compat.build_compat()` (day pillar 合冲, 生肖, 五行互补, 十神, score 0–100), stores a snapshot in `bazi_compat_readings`. 404 if either chart is not yours. |
| POST | `/reading` | `{reading_id}` → starts the AI reading in the background. Feature `bazi_compat`: no per-person limit, 60/day site cap, 120 s, 3,500 tokens. Idempotent via `claim()`. |
| GET | `/reading/<id>` (= `/readings/<id>`) | Poll / open one. `item`: `chart_a`, `chart_b`, `compat`, `reading`, `state`, `verify`, `followups`. |
| GET | `/readings` | Your compat history, newest first (score, both 八字, both birth lines, verdict). |
| PUT | `/readings/<id>/verify` | `{marks: {"0": "yes"}}` — your 准/不准 on the compat verify items. |
| POST | `/readings/<id>/ask` | `{question}` (≤ 300) → follow-up on this pair (feature `bazi_compat_ask`: 300/day site cap, 60 s, text). 409 before the compat reading exists. Scope-screened. |
| GET | `/followups/<id>` | Poll one follow-up. |
| DELETE | `/readings/<id>` | Hide one compat (row kept). |
| DELETE | `/mine` | Hide all your compats (rows kept). |

Prompt `Backend/Service/ai/prompts/bazi_compat.py`, `bazi-compat-v1`. Model sees both finished charts, the pre-computed relations and the gender pair (异性情缘盘 / 同性友情合作盘). JSON shape: `verdict / level / chemistry / day_pillar / complement / ten_god / zodiac / strengths / cautions / advice / verify / summary`.

### MBTI `/api/mbti/`
Deterministic — no AI call. Users may re-take; latest row is "current".

| Method | Route | Auth | Description |
|--------|-------|------|-------------|
| GET | `/questions?mode=short\|full` | optional | `bank` (version) + 25 or 60 bilingual statements; the scoring key is not sent |
| GET | `/types` | optional | `types`: the 16 cards (nickname / tagline / description / strengths / blind spots / common matches); `identities`: the A and T cards |
| POST | `/submit` | login | `{mode, bank, answers:[1..5, ...]}` → `result` (`type`, `identity`, `label`, `counts` in %, `identity_counts`, `scoring`) + `type_card` + `identity_card`. Writes a new `mbti_results` row that keeps the visibility of the previous one (`friends` for a first result). 400 `MBTI_QUESTIONS_CHANGED` (missing / old `bank`), `MBTI_ANSWERS_INVALID` |
| GET | `/me` | login | Caller's latest + full history |
| GET | `/user/<username>` | optional | Someone else's latest. Visibility filter: `public` → everyone; `friends` → viewer must be a friend; `private` → owner only. Null `result` means "not set or not visible to you". |
| PATCH | `/me/visibility` | login | `{visibility: 'private'|'friends'|'public'}` on the latest row |
| DELETE | `/me` | login | Wipe every result for the caller |

### Friends `/api/friends/` — notification surface
| Method | Route | Description |
|--------|-------|-------------|
| GET | `/conversations` | **The Chats list.** Every DM room the caller is in — friends and non-friends — with the other person's identity, `is_friend`, `last_sender` / `last_content` / `last_at`, `unread`; newest first. Added 2026-09-21: before it, a non-friend's message raised the badge but had no row anywhere to open it from. |
| GET | `/notifications` | **Snapshot the client asks for on every socket connect and on a 5-min fallback timer**: unread counts (`unread.by_friend`, `unread.by_group`), pending friend requests, pending contact requests, requests to join groups you own (`group_requests`), all with sender identity attached. This is what makes state self-heal after a reconnect. |
| GET | `/list` | Your friends. `remark` is the private name you gave each one (empty = none); no other read carries it. |
| PUT | `/<username>/remark` | `{remark}`, up to 30 characters, empty clears it. 403 `NOT_FRIENDS` when the two are not friends. |
| DELETE | `/messages/<id>` | Recall your own private message, any time. The row stays with `deleted_at`; every chat API then returns it with empty content. Not for `[sys:` cards. 404 `MESSAGE_GONE` for anything that is not yours or already gone. |
| DELETE | `/<username>/history` | Clear this chat on the caller's side: `chat_read.cleared_at` = now. History, the Chats list and unread counts skip what came before it; the other person and the rows are untouched (reports need them), and a new message brings the chat back. |
| DELETE | `/conversations` | The same for every private chat of the caller. Groups are not touched. |
| PUT | `/messages/<id>/reaction` | `{emoji: <id in frontend/src/lib/reactions.json, or a character in moreReactions.json (the + in the menu)>\|null}`: one reaction per person per message (another one replaces it, null takes it back). |
| GET | `/unread` | Unread message counts only. Superseded by `/notifications`; kept but unused by the SPA. |
| GET | `/requests/pending` | Pending friend requests. Same — superseded, still served. |

**Socket events** (all pushed to the `user_<username>` room):
`friend_request_incoming`, `contact_request_incoming`, `contact_request_resolved`
(sent to **both** parties), `friend_accepted`, `chat_message`, `chat_message_update`
(both people; the whole message after a recall or a reaction), `chat_error`,
`online_list`. `chat_send` takes an optional `reply_to` (message id). Chat messages
of both kinds carry `reply_to: {id, sender, content} | null` (sender and content are
null when the quoted one is recalled, hidden or from someone the viewer blocked) and
`reactions: [{username, emoji}]`. Anything pushed that the client also fetches must carry the
**same shape** — enrich it through `_with_sender_identity` — or a pushed item
renders differently from a fetched one.

**Market interest, reserved, sold** (2026-10-29; deal bar 2027-01-01): the Message Seller button on a
listing posts a system-prefixed chat message `[sys:interest]<json>` from the
buyer in the pair's chat room (same socket channel as a normal message, no
schema change). The seller lands on a card bubble naming the item and price.
Reserved is a seller-controlled flag: `PUT /api/market/listings/<id>/reserve`
and `/unreserve` toggle `active ↔ reserved` and no intent record is kept.
`components/DealBar.jsx` on top of a private chat is the one place in the chat
to reserve, mark sold, undo a sale and review: reserve → sold → both review (a
review needs a deal, and only a sale to a named buyer opens one). Which items it
shows is `lib/chatDeals.js`; what a listing is *now*, for the bar and the cards,
is `lib/listingSnapshots.js`. New chat cards go out through `_send_market_card`.
`[sys:listing]` (「分享商品」 in the chat's plus menu, `components/ListingShare.jsx`) is the
seller offering one of their own; the bar, offers and meetups read its
`listing_id` like any other card's, and it is not counted as interest.
The `[sys:reviewed]` card comes from whoever reviewed; its Review button opens
the bar's form and shows only while that deal is still in `pendingDeals`.

---

## Patterns & Conventions

### Auth decorators
```python
@login_required      # checks session, sets request.current_user
@login_optional      # attaches request.current_user when signed in, else None —
                     #   for GETs a visitor may read (Market, Message Board,
                     #   Tasks, Tarot, BaZi). Writes stay @login_required.
@admin_required      # stacks login_required + admin permission check
```

### User lookup
```python
# Always use _find_user() — dict key ≠ username field
users = user_manager._load_users()
key, user = user_manager._find_user(users, username)
```

### API response format
```python
# Success
return jsonify({'ok': True, ...})
# Error
return jsonify({'ok': False, 'error': 'message'}), 4xx
```

### Frontend API calls
```javascript
api.get('/api/...')
api.post('/api/...', body)
api.put('/api/...', body)
api.delete('/api/...')
api.upload('/api/...', formData)   // for multipart
```

---

## User Roles

Defined in `user_manager.py` `USER_ROLES`. Frontend feature visibility is gated a second
time by `frontend/src/features.js` — a role can pass the backend check and still not see
the entry point.

| Role | Level | Key Permissions |
|------|-------|----------------|
| `horizon` | 100 | admin, read, write, delete, user_manage — cannot be deleted |
| `admin` | 90 | admin, read, write, delete |
| `svip` | 70 | read, write |
| `vip` | 60 | read, write |
| `user` | 10 | read |

---

## Related repositories

- **[HorizonHJY/Horizon_MCP](https://github.com/HorizonHJY/Horizon_MCP)** — MCP server giving an agent
  (OpenClaw on the owner's Mac mini, driven over WhatsApp) read-only access to this site's database:
  `db_status`, `list_tables`, `export_data`, `refresh_data`. It pulls a consistent snapshot of
  `_data/market.db` over SSH (`ssh archbay`, SQLite backup API) and refuses the `user` and `session`
  tables outright. **Nothing in it runs on the EC2 box** and it never writes. If a table is renamed
  here, that repo's tests still pass (they use a throwaway db) but its exports of that table stop
  working — tell whoever maintains it.

---

## Known Limitations / Future Work
- **Passwords stored in plaintext** → needs bcrypt. Anyone with `market.db` (including the
  admin "Download DB" button) has every user's password in the clear. Highest-value fix.
- `SECRET_KEY` hardcoded in `app.py` → should come from the environment
- SQLite single-writer under concurrent writes → PostgreSQL when scale warrants
- CI/CD exists: `.github/workflows/deploy.yml` SSHs to EC2 and runs `~/deploy.sh` on push to `main` — **except** pushes that only touch `*.md`, `Doc/**`, `.impeccable/**`, `.github/**` or `LICENSE` (`paths-ignore`), which restart nothing. The run starts by releasing (`scripts/auto-release.mjs`, then `scripts/check-release-bump.mjs`): it assigns the next `release.json` version from the merged PR's description, and code that still has no new version is not deployed
- Checks on a PR: `frontend-tests.yml` (`npm test` + build, every PR) and `backend-tests.yml` (pytest, skipped when only docs or `frontend/**` changed). `main` has no branch protection yet; how to turn it on is in `Doc/dev_workflow.md`, 「main 的分支保护」

---

## Before Every Push — update the docs

The end-to-end routine (model choice, local verification, deploy checks, report
format) lives in `Doc/dev_workflow.md`, section 「现在的交付流程（2026-11-29）」.


Every push to `main` ships, so the docs ship with it. Before `git push`, update
whichever of these the change touched, and commit them in the same push:

| Doc | Update when |
|-----|-------------|
| The commit body | **Always.** 原因、改法、验证, plus 决定 and 遗留 when there are any: Horizon_agent `constitution/coding.md` Rule 3. `Doc/log.md` is not yours to edit — see rule 1. |
| `CLAUDE.md` | A route, file, table, column or convention changed — the *Key Files* and *API Endpoints* tables must match the code. |
| `PRODUCT.md` | Horizon confirmed a product decision ("Confirmed YYYY-MM-DD: …"). |
| `Doc/ai_service.md` | Anything under `Backend/Service/ai/` or the tarot flow changed. |
| Other `Doc/*.md` | The doc that owns the area (`groups.md`, `server.md`, `data_storage.md`, `mobile_ux_principles.md`, `dev_workflow.md`, `todo.md`). |

### 文档规则（2026-12-19，日志部分 2026-12-27 改）

1. **`Doc/log.md` 只由 CTO 写**：PR 不改它。这条规则合并前已经开的 PR 保留已有条目，照常合并；要 rebase 的，在提交信息里加 `[no-docs]`。改动记在提交正文里，CTO 每天复盘时读当天的提交和分支，写成日志（步骤见 Horizon_agent `agents/cto.md` 的 Daily log）。当天的改动看 `git log`。新条目插在「Latest Summary」标题正下方。「Current Status」固定五行：线上版本、进行中、阻塞、下一步、更新日期（后面跟「已读到 `提交号`」）。超过一个月的条目移到 `Doc/log-archive/年-月.md`（如 `Doc/log-archive/2026-12.md`）。
2. **状态写法**：条目标题写「已合并 · 未上线」或「1.0.XX · 提交号 · 已上线」，不用「Release N+1」这类代号；没合并的分支只在「进行中」写一行，标「未合并」。每个版本至少一条日志。
3. **入口文件**：加或删一个用户能看到的功能时，同时更新 `README.md` 的功能表，每行链接到该功能的文档；删功能时也删掉本文件（`CLAUDE.md`）里对应的接口说明。
4. **新领域**：没有对应文档时，新建 `Doc/<领域>.md` 并加进 `README.md` 的 Project Docs 目录。计划文件放进仓库的 `Doc/plans/`，不引用仓库外的路径。
5. **证据写法（2026-12-24 改）**：测试和验收的图片不进仓库，放到 PR 里。
   - 截图、录屏、样例 PDF 不提交进 git。贴在 PR 描述或评论里，或者作为 CI 附件。本地先存到仓库外的目录；测试脚本默认写 `Doc/fix-shots/` 的，用 `SHOT_DIR` / `SHOTS_DIR` 指到仓库外，或者不要 `git add` 这些文件。
   - 文字结论照旧留在仓库：结果写进提交的「验证」，只写结果和数字；测量数字和评审结论写 `Doc/fix-shots/<日期>-<主题>/verification.md`，这个目录以后只放文字文件。要指向图片时写 PR 链接，不写 `/tmp`、`/Users` 路径和运行编号。
   - 上线前仍然要把 390 和 1440 的截图发给 Horizon 看，等他点头。
   - 产品本身要用的图片（`frontend/public/`、`frontend/src/` 里的图）不受影响。
   - 手上的工具没法把图片传到 PR 时，在 PR 里写明，并提一个可行的做法（例如让 CI 上传附件，或者把图直接发给 Horizon），不要改成提交进仓库。
   - 仓库里已有的旧截图先保留，不删，也不改写历史。

A PreToolUse hook (`.claude/hooks/docs-before-push.sh`) blocks a `git push`
whose new commits change code if none of them has a 「验证：」 line, or if one also
edits `Doc/log.md`. It cannot check that the record is true, that the right docs
moved, or who is pushing — that part is on you. Commit and push in separate
commands: it cannot see a commit made in the same command. For a change that
truly needs no record, put `[no-docs]` in a commit message.

---

## Git Commit (OVERRIDE — Windows environment)

**Never use `git commit` directly.** PyCharm holds file locks on Windows, causing `index file corrupt` and `HEAD.lock` errors. Always use git plumbing:

```bash
# 1. Stage only the target files
rm -f .git/index
GIT_INDEX_FILE=/tmp/commit_index git read-tree HEAD
GIT_INDEX_FILE=/tmp/commit_index git add <file1> <file2> ...
TREE=$(GIT_INDEX_FILE=/tmp/commit_index git write-tree)

# 2. Create the commit object and advance the branch
HEAD_SHA=$(cat .git/refs/heads/main)
COMMIT=$(git commit-tree $TREE -p $HEAD_SHA -F /tmp/commit_msg.txt)  # the file holds the subject and 原因、改法、验证
echo $COMMIT > .git/refs/heads/main

# 3. ALWAYS restore the default index afterward
rm -f .git/index && git read-tree HEAD
```

Skipping step 3 leaves `.git/index` missing — PyCharm then shows every file as "new", making it look like all files were removed and re-added on the next commit.

### Market price offers

Listings default to fixed price (`negotiable=false`). POST `/api/market/listings/<id>/offers` accepts `{amount,message?}`; seller POST `/api/market/offers/<id>/respond` accepts `{action:"accept"|"decline"}`; buyer POST `/api/market/offers/<id>/withdraw` withdraws. GET `/api/market/offers/mine?role=buyer|seller|all` and seller-only GET `/api/market/listings/<id>/offers` return enriched rows. Acceptance reserves rather than sells; `agreed_price` is derived from the accepted offer without changing list price. Pending offers expire on read after 72 hours. Frontend and backend must release together: Friends understands `[sys:offer]` and `[sys:offer_update]`.
