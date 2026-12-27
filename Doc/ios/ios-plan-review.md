# Review: Arch Bay 上架 iOS 计划（Capacitor + TestFlight）

Reviewer: Fable 5.1 (claude-fable-5-1), read-only. Repo: Horisation at `819a0fc` (live 1.0.52). No product code written.

Revision 2 (2026-12-16): Horizon answered every open question (section 0). Section 3 is now the executable Phase 1 spec. Verdict at the end.

---

## 0. Decisions recorded (Horizon, 2026-12-16)

| # | Decision |
|---|---|
| D1 | Account deletion: tombstone the `user` row (personal fields cleared, `role='deleted'`, username permanently reserved). Hard-delete listings and R2 photos, tarot/bazi/memo personal rows. Keep board messages, chats, reviews anonymized as 已注销用户. Password re-entry + confirm. Immediate, no cool-off. Overrides the 2026-10-12 bazi "hide only" rule for the deletion case. |
| D2 | Reports: `admin` and `horizon` resolve. Four actions: ignore, hide, delete content, suspend user. 24-hour SLA. |
| D3 | Blocks: bidirectional, reversible. Existing chat history stays; no new messages, comments, or listing visibility between the pair. |
| D4 | Age rating 18+. Contact `support@horizonyhj.com`. Existing users re-consent to Terms/Privacy on next login. |
| D5 | AI disclosure: Privacy Policy names DeepSeek processing for tarot/bazi; one-time consent before first use. |
| D6 | Reviewer accounts `appreview` / `appreview2`, one invite code, sample listings and messages. Hide Admin in the App via a platform flag. (The "CSV workbench" does not exist in the repo; nothing to hide.) |
| D7 | Personal Apple Developer account. |

---

## 1. Fact-check against the code

| Plan claim | Verdict | Evidence |
|---|---|---|
| Only admin can delete a user: `DELETE /users/<username>` with `@admin_required` | **Correct** | `Backend/Controller/auth_controller.py:721-727`. `user_manager.delete_user` already refuses `horizon` (`user_manager.py:301-306`). No self-delete route exists. |
| `db_delete_user` can be reused for self-deletion | **Misleading** | `market_db.py:848-855` deletes only the `user` row. No FKs or cascades reference `user`; ~60 tables hold the username as a string. Reuse orphans everything and frees the username. D1 replaces it with a tombstone + purge. |
| "代码里没有 `session.permanent`", so set it and sessions last 30 days | **Half right, fix is insufficient** | `app.py:154-162` sets Secure/HttpOnly/SameSite=Lax only. The server-side session in `user_manager.create_session` expires at `now + 24h` (`user_manager.py:144-149`) with no sliding renewal, and the frontend uses only the cookie (`api.js` `credentials: 'include'`; the JSON `session_token` is never stored). Both cookie and server TTL must change. |
| `push_controller.py` only calls `webpush()` | **Correct** | `push_controller.py:155-230`; `notify_push` is the single fan-out. |
| `features.js` can hide pages in the App with "an App switch" | **Wrong mechanism** | `features.js` is role-based (`canAccess(userRole, feature)`), used by `FeatureRoute` and `nav.js`. A platform gate is a new helper. |
| Hide "CSV 工作台" in the App | **Page does not exist** | Not in `frontend/src/pages` or `nav.js`; `csvcontroller.py` named in CLAUDE.md is absent. CLAUDE.md is stale. |
| `UpdatePrompt` works in the App | **Correct** | Polls `/api/version`, not the service worker. |
| "不用 Mac 的打包" | **False premise** | This is a Mac mini, macOS 26.5.2, 81 GB free. Xcode is not installed (CLT only, `xcodebuild` fails, 0 signing identities). Installing Xcode 26 gives local builds, Simulator smoke, automatic signing. |
| `DELETE /api/me` | **Path mismatch** | Auth routes live under `/api/auth/*`. Use `DELETE /api/auth/account`. |
| `deploy.yml` paths-ignore | **Correct, incomplete** | `.github/**` already ignored (`deploy.yml:12-17`). Add `ios/**`, `capacitor.config.ts`. |
| No report/block code | **Correct** | No such table or route in `Backend/`. |
| `viewport-fit=cover` set | **Correct** | `frontend/index.html:8`. |
| Socket.IO reconnect "需要实测" | **Correct** | `SocketProvider.jsx:37` default auto-reconnect; the 24 h server session is the real failure mode after background. |

Other facts: web push UI (`PushToggle.jsx`, `PushPromptBanner.jsx`, `badgeClient.registerServiceWorker`) runs inside WKWebView where service workers are unavailable for remote content; it needs the platform gate. `cors_allowed_origins='*'` on Socket.IO needs no change under `server.url`. Notes are JSON files per user (`notes_manager.py:26`, `_data/notes/<username>_notes.json`), not a table; the purge must delete that file.

---

## 2. App Store review: gaps beyond the four must-haves

1. **1.2 filtering mechanism + published contact.** Covered now by D2 (hide/delete/suspend from the report list), a server-side banned-word check, and `support@horizonyhj.com` in-app and in App Store Connect.
2. **5.1.2(i) third-party AI disclosure.** Covered by D5.
3. **Privacy manifest** (`PrivacyInfo.xcprivacy`) in the App target, tracking = false, and `ITSAppUsesNonExemptEncryption = NO` in Info.plist. Phase 2.
4. **Age rating 18+** (D4). Beta review applies the same rating; TestFlight testers under 18 cannot install.
5. **Reviewer accounts** × 2 plus a reviewer invite code (D6), because reviewers test deletion on the supplied account.
6. **Deletion web link** for App Store Connect: `https://horizonyhj.com/profile?tab=Account`.
7. **Privacy labels**: Contact Info (phone, WeChat, address, postal code, email), User Content (photos, messages), Identifiers (username), Sensitive Info (birthday, gender), Usage Data (XP, last seen). Linked to user; not used for tracking.

Sign in with Apple is not required (no third-party login).

---

## 3. Phase 1 spec (one release, 1.0.53)

Everything here ships to the website first; nothing depends on Apple. Author: Codex per `implementer.md`. Review: Fable 5.1 per the Code Review Gate, one record per PR. Order of PRs is in 3.9.

### 3.1 Schema

All DDL goes through the existing idempotent pattern: new tables via `Base.metadata.create_all` in a module `init_*_db()` called from `app.py`; new columns appended to `market_db._migrate_columns` (`market_db.py:433`).

**`user` (new columns, `_migrate_columns`)**

```sql
ALTER TABLE user ADD COLUMN deleted_at DATETIME            -- set by tombstone; NULL = live
ALTER TABLE user ADD COLUMN terms_accepted_at DATETIME     -- D4; NULL = must re-consent
ALTER TABLE user ADD COLUMN ai_consent_at DATETIME         -- D5; NULL = show consent before first AI call
ALTER TABLE user ADD COLUMN suspended_until DATETIME       -- D2 suspend; NULL = not suspended
```

Tombstone state (D1): `role='deleted'`, `is_active=0`, `deleted_at=now`, `password=''`, `display_name='已注销用户'`, and `NULL`/`''` for `email, avatar_url, contact_info, wechat, phone, address, address2, postal_code, bio, gender, birthday, lang`; `contact_visibility='private'`. Row and `username` stay forever. `USER_ROLES` in `user_manager.py` gains `'deleted': {'permissions': []}` so `check_permission` returns False and `authenticate_user` fails on `is_active`. `db_create_user`/`create_user` must reject a username whose row exists even when tombstoned (already true via the unique index, but add the explicit error text "该用户名已被注销，无法重新注册").

**`reports` (new, `Backend/Controller/moderation_db.py`)**

```sql
CREATE TABLE reports (
  id           VARCHAR(36) PRIMARY KEY,
  reporter     VARCHAR(100) NOT NULL,
  target_type  VARCHAR(20)  NOT NULL,   -- listing | wanted | sublet | task | message | wall_post | private_message | group_message | review | user
  target_id    VARCHAR(100) NOT NULL,   -- row id, or username when target_type='user'
  target_owner VARCHAR(100) NOT NULL,   -- resolved at create time so the list never joins ten tables
  reason       VARCHAR(20)  NOT NULL,   -- spam | scam | harassment | sexual | violence | illegal | privacy | other
  note         VARCHAR(300),
  status       VARCHAR(12)  NOT NULL DEFAULT 'open',   -- open | resolved | dismissed
  action       VARCHAR(16),             -- ignore | hide | delete | suspend  (set on resolve)
  resolved_by  VARCHAR(100),
  resolved_at  DATETIME,
  created_at   DATETIME NOT NULL
);
CREATE UNIQUE INDEX uq_report_open ON reports(reporter, target_type, target_id) WHERE status='open';
CREATE INDEX ix_reports_status_created ON reports(status, created_at);
```

**`blocks` (new, same module)**

```sql
CREATE TABLE blocks (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  blocker    VARCHAR(100) NOT NULL,
  blocked    VARCHAR(100) NOT NULL,
  created_at DATETIME NOT NULL,
  UNIQUE(blocker, blocked)
);
CREATE INDEX ix_blocks_blocked ON blocks(blocked);
```

Unblock deletes the row (reversible, D3).

**`hidden_content` (new, same module)**: the "hide" action from D2 must work on content types that have no `hidden` column (listings, board messages, wall posts, group messages, reviews). One side table avoids ten ALTERs:

```sql
CREATE TABLE hidden_content (
  target_type VARCHAR(20) NOT NULL,
  target_id   VARCHAR(100) NOT NULL,
  hidden_by   VARCHAR(100) NOT NULL,
  report_id   VARCHAR(36),
  created_at  DATETIME NOT NULL,
  PRIMARY KEY (target_type, target_id)
);
```

Read paths exclude anything present here (same hook as block filtering, 3.4). Unhide = delete the row (admin only).

### 3.2 Session lifetime (prerequisite for the App; ships in PR 1)

- `user_manager.create_session`: TTL from `SESSION_TTL_DAYS` env (default 30).
- `user_manager.validate_session`: if `expires_at - now < TTL - 1 day`, extend `expires_at = now + TTL` (one UPDATE per session per day).
- `auth_controller.login()` and `signup()`: `session.permanent = True` before `session['session_token'] = …`.
- `app.py`: `app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)`.
- Tests (`tests/test_auth.py`): a 25 h-old session validates and its `expires_at` moved; a 31-day-old one is deleted; login `Set-Cookie` contains `Expires=`.

### 3.3 Account deletion (D1)

**Backend**

- `Backend/Service/account_purge.py` (new, no Flask): `purge_user(username) -> PurgeReport` (dataclass of counts per table). Steps, each in its own module's session so a failure is reported per module and the whole run is idempotent (re-running on a tombstoned user is a no-op):
  - **Hard delete**: `session`, `web_push_subscription`, `listings` + `listing_images` (+ `r2_manager.delete_image` per key; R2 errors logged, never abort), `listing_clicks` by this user, `rail_impressions` for their listings, `wanted_listings`, `sublets` + `sublet_images` (+ R2), `tasks` (poster), `contact_visibility_users` (both columns), `friend_requests` (both), `friendships` (both), `contact_requests` (both), `chat_read`, `pets`, `pet_interactions` (owner or actor), `user_xp`, `xp_events`, `memos`, `memo_lists`, `_data/notes/<username>_notes.json`, `mbti_results`, `tarot_readings`, `tarot_followups`, `tarot_daily`, `tarot_daily_followups`, `bazi_readings`, `bazi_followups`, `bazi_compat_readings`, `bazi_compat_followups`, `ai_reading_feedback`, `tod_draws`, `tod_ratings`, `uc_players`, `poll_votes`, `travel_plan_members`, `bill_participants`, `bill_members`, `blocks` (both), `reports` where reporter (keep reports *about* them), avatar object in R2.
  - **Anonymize (rows stay, author resolves to the tombstone)**: `messages`, `message_likes`, `profile_wall`, `private_chat_messages`, `group_messages`, `reviews`, `deals`, `fx_posts`, `market_meetups`, `group_join_requests`. No column change needed: these store the username, and `_user_to_dict`/display lookups now return `display_name='已注销用户'`, `avatar_url=None` from the tombstone. Add a `display_name` overwrite only where the row caches it (`messages.display_name`).
  - **Groups**: `groups.owner == username` → transfer to the earliest `group_members` row, else delete the group (`db_delete_group` cascades).
  - **Travel plans / bills created_by**: transfer to another member if one exists, else delete.
  - Finally `market_db.db_tombstone_user(username)`.
- `user_manager.delete_user(username)` (admin path): now calls `purge_user` then tombstone, so admin deletion stops orphaning. Still refuses `horizon`.
- `auth_controller.py`: `DELETE /api/auth/account`, `@login_required`, JSON `{password}`. Steps: refuse `horizon` → 403 `ROOT_ACCOUNT`; `authenticate_user` fails → 401 `INVALID_PASSWORD`; per-user in-process throttle 10 s (same style as `activity.touch_last_seen`) → 429; `purge_user`; `logout_user(token)`; `session.clear()`; 200 `{ok, purged: PurgeReport}`.
- `market_db.db_search_users`, `db_list_users` (admin `GET /users`), `/users/<u>/public`: exclude `role='deleted'` from search; admin list shows them with a 已注销 chip; public profile of a tombstoned user returns 404 `USER_DELETED`.

**Frontend**

- `Profile.jsx` Account tab, bottom "危险区域": button 注销账号 → `Modal` listing consequences (bullets from i18n) → password input → second button active only when a typed `注销` matches → `api.delete('/api/auth/account', {password})` → on success call AuthContext `logout()` and `navigate('/login', {state: {deleted: true}})`; `Login.jsx` shows a one-line "账号已注销" notice from that state.
- Anywhere a username renders with display name: 已注销用户 comes from the server, no client change. Chat list (`Friends.jsx` conversations) hides the input for a room whose peer is deleted (`peer.role === 'deleted'` from `/conversations`; add `peer_role` to that payload).

**i18n** (`zh.js`/`en.js`, under `profile.deleteAccount`): `title, intro, bullet.listings, bullet.readings, bullet.messages, bullet.username, password, typeToConfirm, confirmWord, cancel, confirm, errors.INVALID_PASSWORD, errors.ROOT_ACCOUNT, errors.TOO_MANY, done`. Under `auth`: `accountDeleted`.

**Tests**

- `tests/test_account_purge.py`: fixture seeds one user with one row in every table named above plus a notes file and a group they own with one other member; assert each hard-delete table is empty for them, each anonymize table still has its row, group owner transferred, `user` row tombstoned, second run is a no-op, `horizon` refused, wrong password 401, re-signup of the username rejected, tombstoned login fails, `/users/<u>/public` 404.
- `frontend/tests/interaction-smoke.mjs`: Profile → delete flow with mocked 200 lands on `/login`.

### 3.4 Reports, blocks, hide (D2, D3)

**Backend**

- `Backend/Controller/moderation_db.py`: models above; helpers `create_report`, `list_reports(status, limit, offset)`, `resolve_report(id, action, by)`, `block(a, b)`, `unblock(a, b)`, `list_blocks(a)`, `blocked_pairs(username) -> frozenset[str]` (union of who I blocked and who blocked me), `hide(target_type, target_id, by, report_id)`, `unhide`, `hidden_ids(target_type) -> set`.
- `Backend/Service/visibility.py` (new, pure): `exclude_for(viewer) -> Exclusion(users: frozenset, hidden: dict[type, set])`, cached on `flask.g` per request. One import for every read path.
- `Backend/Controller/moderation_controller.py` (new), prefix `/api/moderation`:
  - `POST /reports` login; body `{target_type, target_id, reason, note?}`; resolves `target_owner`; 409 `ALREADY_REPORTED` if an open one exists; cannot report self; 201.
  - `GET /admin/reports?status=open` `@admin_required` (D2: admin + horizon); returns rows with a `target_preview` (title/first 80 chars) and `age_hours` so the 24 h SLA is visible; rows past 24 h carry `overdue: true`.
  - `PUT /admin/reports/<id>` `@admin_required`; body `{action: ignore|hide|delete|suspend, days?}`. `ignore` → status dismissed. `hide` → `hidden_content` row. `delete` → calls the existing owner-side delete helper for that type (listing, wanted, sublet, task, message, wall post, group message; `private_message` delete removes the row; `review` delete removes the row; `user` type only allows ignore/suspend). `suspend` → `user.suspended_until = now + days (default 7)`; `validate_session` returns None while suspended and `login` answers 403 `SUSPENDED`. All four set status resolved + action + resolved_by/at.
  - `POST /blocks/<username>` login; cannot block self or `horizon`; idempotent 200. `DELETE /blocks/<username>`. `GET /blocks` → my list with display names.
  - `GET /admin/reports/count` `@admin_required` → `{open, overdue}` for the admin nav badge.
- Register in `app.py`; `init_moderation_db()`.

**Filtering hooks** (bidirectional, D3). Each takes `exclude_for(viewer)` and drops rows whose owner is in `users` or whose id is in `hidden[type]`:

| Read path | File:func |
|---|---|
| Market listings, seller page, home rail | `market_controller.list_listings` (`:159`), `market_db` listing queries, rail picker |
| Wanted, sublets, tasks | `market_controller.py:1108`, `:1355`, `market_task_controller.py:43` |
| Board | `feedback_controller.get_messages` (`:45`) → `market_db.get_messages` |
| Wall | `auth_controller.py:665` → `market_db.list_wall_posts` |
| Reviews on a profile | `auth_controller.py:645` |
| Conversations list | `friends_controller.get_conversations` (`:138`) → keep the room, mark `blocked: true` |
| Chat history | `friends_controller.get_history` (`/<username>/history`) → history stays (D3), response carries `blocked: true` |
| Group messages | `groups_controller.py:210` |
| User search | `friends_controller.search_users` (`:40`) |

**Write guards**: `friends_socket.on_chat_send` → `chat_error {code: 'BLOCKED'}` when the pair is blocked; `send_system_card` same; `friends_controller` `POST /requests` and contact requests → 403 `BLOCKED`; wall post on a blocked profile → 403; `notify_push` callers skip when blocked. Listing create/edit, board post, wall post, group message pass through `Backend/Service/content_filter.check(text)` (word list `Backend/data/banned_words.txt`, one per line, case-insensitive substring) → 422 `CONTENT_BLOCKED`.

**Frontend**

- `components/ReportMenu.jsx` (new): a `MoreHorizontal` icon button → sheet with 举报 and 拉黑/取消拉黑; 举报 opens a `Modal` with the eight reasons as radio chips and an optional note. Mounted on: listing detail overlay (`Market.jsx`), wanted/sublet/task cards, board message (`Feedback.jsx`), wall post and profile header (`UserProfile.jsx`), chat header and long-press on a message (`Friends.jsx`), group message (`Groups.jsx`). Hidden when the target is me.
- `Friends.jsx`: when `blocked: true`, the composer is replaced by "你已拉黑对方 / 对方已拉黑你，无法发送" with an unblock link when I am the blocker.
- `Profile.jsx` Contact tab: 已拉黑的人 list with 取消拉黑.
- `AdminUsers.jsx`: new 举报 section above Invite Codes; table of open reports (reporter, type, preview, reason, age with red when overdue), four action buttons, "已处理" toggle. Sidebar admin item shows `open` count badge from `/admin/reports/count`.

**i18n**: `moderation.report.{title, reasons.spam…other, note, submit, done, already}`, `moderation.block.{block, unblock, confirm, blockedYou, youBlocked}`, `admin.reports.{title, open, resolved, overdue, actions.ignore|hide|delete|suspend, suspendDays, empty}`, `errors.CONTENT_BLOCKED`, `errors.SUSPENDED`.

**Tests** (`tests/test_moderation.py`): report create/dedupe/self-refusal; non-admin PUT 403, admin and horizon 200; each of the four actions on a listing and a board message (hide → gone from list, unhide restores; delete → row gone; suspend → login 403 and session invalid; ignore → dismissed); block symmetry on board list, listing list, conversations flag, chat_send refusal both directions, friend request 403, unblock restores; banned word → 422. Route smoke: no new routes. Interaction smoke: report a listing, block from profile.

### 3.5 Terms, Privacy, consent (D4, D5)

- `frontend/src/content/terms.zh.md`, `terms.en.md`, `privacy.zh.md`, `privacy.en.md` (Fable drafts, Horizon confirms). Privacy must state: data stored (profile, contact fields, photos on Cloudflare R2, messages), DeepSeek processing of tarot/bazi questions and birth data (D5), 18+ requirement, deletion path, `support@horizonyhj.com`, no tracking or ads.
- `pages/Terms.jsx`, `pages/Privacy.jsx`: public routes `/terms`, `/privacy` in `App.jsx` outside `PrivateRoute`; render the markdown for the current language. Footer links in `Layout.jsx`, `Login.jsx`, `Register.jsx`.
- `Register.jsx`: required checkbox + 18+ statement ("我已年满 18 岁，并同意 使用条款 和 隐私政策"); `signup()` requires `accepted_terms === true` → 400 `TERMS_REQUIRED`; sets `terms_accepted_at`.
- Re-consent (D4): `check-session` and `login` return `needs_terms: terms_accepted_at IS NULL`. `App.jsx` AuthProvider renders a blocking `ConsentGate` modal when true; `PUT /api/auth/accept-terms` sets the timestamp. Guests unaffected.
- AI consent (D5): `/api/tarot/reading`, `/api/tarot/daily/*` AI calls, `/api/bazi/*` reading routes → 428 `AI_CONSENT_REQUIRED` when `ai_consent_at IS NULL`; `PUT /api/auth/ai-consent` sets it. Frontend: `components/AiConsentModal.jsx` triggered by that code in `Tarot.jsx`, `Bazi.jsx`, `BaziCompat.jsx`, `BaziAsk.jsx`, then retries the call.
- i18n: `legal.{terms, privacy, accept, acceptAge, consentTitle, consentBody, aiConsentTitle, aiConsentBody, agree}`, `errors.TERMS_REQUIRED`, `errors.AI_CONSENT_REQUIRED`.
- Tests: `test_auth.py` signup without flag 400; `check-session` reports `needs_terms`; accept-terms clears it; `tests/test_tarot_pick.py` or new `test_ai_consent.py`: AI route 428 then 200 after consent. Route smoke covers `/terms`, `/privacy` automatically; 390 and 1440 screenshots in the review record.

### 3.6 Platform flag (D6)

- `frontend/src/lib/platform.js`: `isNativeApp()` returns `window.Capacitor?.isNativePlatform?.() === true` (no dependency now; Phase 2 injects Capacitor). `nav.js`: items may carry `webOnly: true`; Sidebar skips them when native. Mark the Admin section `webOnly`. `App.jsx`: `/admin*` routes redirect to `/home` when native. `PushToggle`, `PushPromptBanner`, `badgeClient.registerServiceWorker` early-return when native.
- Test: `frontend/src/lib/__tests__/platform.test.js` (stub `window.Capacitor`), added to the `npm test` list.

### 3.7 Reviewer accounts and seed (D6)

- `scripts/seed_review_account.py`: idempotent; creates `appreview`, `appreview2` (role `user`, terms and AI consent pre-set), one invite code labelled `app-review` (single use, 1 year), two listings each with a photo from `frontend/public/` uploaded to R2, one board post each, a friendship and six chat lines, one wall post. `--deactivate` flips both `is_active`. Documented in `Doc/server.md`.

### 3.8 Acceptance checks (release 1.0.53)

1. `pytest tests/` green incl. `test_account_purge.py`, `test_moderation.py`; `npm test`, `npm run test:gates` green.
2. Staging DB copy: delete a seeded user; `scripts/db_audit.py` shows zero rows for them in hard-delete tables and tombstone in `user`; their chat still readable by the peer as 已注销用户; their username cannot sign up.
3. Block A→B: B's listing, board posts, wall absent for A and vice versa; A cannot message B (chat_error), B cannot friend-request A; unblock restores; history intact.
4. Report → each of four admin actions behaves as in 3.4; overdue flag at 24 h.
5. New signup blocked without checkbox; existing user sees consent gate once; tarot first use shows AI consent once.
6. `/terms`, `/privacy` render at 390 and 1440 with contrast check; footer links present on login.
7. Session: still logged in after 25 h; `Set-Cookie` has Expires.
8. `/api/version` returns 1.0.53 sha after deploy.

### 3.9 PR order (each: Codex implements, Fable reviews, Horizon merges)

| PR | Scope | Why this order |
|---|---|---|
| 1 | 3.2 session lifetime + 3.6 platform flag | Small, independent, unblocks App testing; proves the gate flow |
| 2 | 3.1 schema (user columns, moderation tables) + `visibility.py` + `moderation_db.py` + tests | Pure backend, no UI; other PRs build on it |
| 3 | 3.4 moderation controller + filtering hooks + write guards + content filter + tests | Backend complete before UI |
| 4 | 3.4 frontend: ReportMenu, chat blocked state, Profile blocks, Admin reports | UI review needs screenshots |
| 5 | 3.3 account purge + tombstone + `DELETE /api/auth/account` + Profile UI + tests | Depends on nothing above but is the riskiest; land after moderation is stable |
| 6 | 3.5 terms/privacy pages, signup consent, re-consent gate, AI consent | Needs Horizon's text sign-off; can run in parallel with 4–5 |
| 7 | 3.7 seed script + `Doc/` updates + release bump 1.0.53 | Last |

Estimated 6–8 Codex days plus review turnaround.

---

## 4. Capacitor shell: what the plan misses (Phase 2)

- `server.url` live-load with `cleartext: false` is right. Set `server.errorPath` to the offline page in `webDir` so a failed first load never shows WebKit's white error.
- ATS: default is satisfied (HTTPS only). Never add `NSAllowsArbitraryLoads`.
- Cookies: origin stays horizonyhj.com, so `SameSite=Lax` works. Session cookies without `Expires` do not survive app termination in WKWebView; PR 1 fixes this.
- Info.plist: `NSCameraUsageDescription`, `NSPhotoLibraryUsageDescription`, `NSPhotoLibraryAddUsageDescription`, `ITSAppUsesNonExemptEncryption=false`. Add `PrivacyInfo.xcprivacy`.
- Push entitlement: `aps-environment` in `App.entitlements`, Push capability on the App ID, regenerated profile. `cap add ios` does not do this.
- Keyboard: `interactive-widget=resizes-content` is ignored by WKWebView; use `@capacitor/keyboard` `resize: 'body'`; iPhone confirmation required per AGENTS.md.
- Socket.IO: on `@capacitor/app` `appStateChange` active, call `socket.connect()` if disconnected and refetch unread.
- Status bar style follows the dark toggle (`App.jsx:50`).
- Universal links for `/market/l/:id`, `/u/:username`, `/t/:planId` via `/.well-known/apple-app-site-association` and Associated Domains: Phase 2b, not required for TestFlight.
- Use the current Capacitor major, not "6+".

## 5. Build workflow

- Install Xcode 26 on this Mac mini (81 GB free). Local `npx cap add/sync ios`, Simulator smoke at 390, automatic signing; removes the openssl CSR step.
- CI (`ios-build.yml`, `macos-15`, `workflow_dispatch` + `ios-v*` tags + a 60-day `schedule` for TestFlight expiry): `npm ci`, `npx cap sync ios`, `pod install`, import `.p12` to a temp keychain, `xcodebuild -exportArchive` with committed `ExportOptions.plist`, `xcrun altool --upload-app` with an App Store Connect API key of **Developer** role (never Admin in Secrets). Build number = `github.run_number`. fastlane optional; plain xcodebuild has fewer moving parts.
- `deploy.yml` paths-ignore: add `ios/**`, `capacitor.config.ts`. `.gitignore`: `ios/App/Pods`.

## 6. Cost and sequencing

$99/year only. Horizon today: Apple Developer enrollment (personal, D7; 1–3 days), Bundle ID `com.horizonyhj.archbay`, install Xcode, create the `support@horizonyhj.com` mailbox (Cloudflare Email Routing to his inbox is free). Codex starts PR 1 now; nothing in Phase 1 waits on Apple.

---

## 7. Glossary terms and ADRs implied

Add to the Horisation glossary (create `Doc/GLOSSARY.md`; none exists) and record as ADRs in `Doc/decisions/`:

**Glossary**

- **Tombstone (已注销用户)**: a `user` row with `role='deleted'`, personal fields cleared, username reserved forever. The only representation of a deleted person.
- **Purge**: the one-shot removal/anonymization sweep `account_purge.purge_user` runs before tombstoning. Hard-delete set vs anonymize set are listed in 3.3 and nowhere else.
- **Block (拉黑)**: a directed `blocks` row; visibility is computed on the undirected pair.
- **Hidden content**: a `hidden_content` row; the content exists but no read path returns it. Distinct from the owner's delete.
- **Report (举报)**: a `reports` row; open until an admin applies one of four actions.
- **Exclusion**: the per-request `(users, hidden)` set from `Service/visibility.py` that every list read applies.
- **Consent gate**: the blocking modal shown until `terms_accepted_at` is set.

**ADRs**

- ADR-001 Account deletion is tombstone + purge, not row delete; username reserved; immediate; overrides bazi hide-only for this case. (D1)
- ADR-002 Moderation: admin and horizon resolve; four actions; 24 h SLA; hide via side table. (D2)
- ADR-003 Blocks are bidirectional in effect, directed in storage, reversible, history-preserving. (D3)
- ADR-004 Legal: 18+, support@horizonyhj.com, re-consent on login, third-party AI consent before first use. (D4, D5)
- ADR-005 Platform gating is a runtime flag (`isNativeApp`), separate from role flags in `features.js`. (D6)
- ADR-006 Sessions: 30-day sliding server session with a permanent cookie. (prerequisite)

---

## Verdict

**READY FOR CODEX** for Phase 1, PRs 1–7 in the order above. No blocking question remains.

Residual, non-blocking: (a) Terms/Privacy copy needs Horizon's sign-off before PR 6 merges; (b) `support@horizonyhj.com` must exist before the privacy page goes live; (c) Apple enrollment and Xcode install run in parallel and gate Phase 2 only.
