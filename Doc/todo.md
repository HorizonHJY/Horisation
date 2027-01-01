# Horisation — To-Do List

Last updated: 2026-12-17

---

## 2026-12-17 offers implementation snapshot (not deployed)

- Negotiable/fixed listings, 72-hour offers, accept-to-reserve, chat cards, seller strip/count and buyer Browse block implemented together on `feat/market-offers`.
- Pending manual check: iPhone PWA numeric keypad and Send placement; screenshots/test/review evidence is recorded under `Doc/fix-shots/20261217` and the feature verification report.
- Review P2 backlog: SQLite expiry-read write contention; per-reserved-row price/display-name queries; redundant listing-id prefix index; unused planned helpers/keys and legacy card wrapper; pre-existing 390px owner-footer overlap. Details and Fable PASS record: `Doc/market-offers-verification.md`.
- Later: counter-offers; released-hold chat updates; localized push copy; offers in the Meetup agenda. Existing unreserve keeps accepted-offer history.
- Deployment precondition: back up SQLite using its backup API before startup migrations; rollback restores backup and previous application bundle. No destructive migration is required. Do not deploy backend without the new Friends renderer.

## 2026-12-11 status snapshot

- **Live:** 1.0.44 (`release.json`, released 2026-12-11).
- **Shipped since the 1.0.35 snapshot:** on-screen keyboard resizes the layout viewport (1.0.36); phone chat focus mode, topbar/sidebar hidden while the composer has focus (1.0.37); chat pane pinned to the visual viewport while the keyboard is open (1.0.38); pane and pan reset after the keyboard closes (1.0.39); daily tarot card starts face down and flips on tap (1.0.40); chat attachment panel grows above the composer (1.0.41); EN/ZH sweep of every remaining page and component (1.0.42); memo v2 — due/repeat chips, repeating memos, priority colours, ten memo types, date sections (2026-12-10, after 1.0.42); friend chat sends on Enter again with the IME guard, phone return key labelled send (1.0.44).
- **Earlier (to 1.0.35):** Housing/landlord feed (1.0.11); release log + version card in System (1.0.14–1.0.15); Home feature polls (1.0.20); password hashing + backend CI + certificate sentinel (1.0.21); the 1.0.23–1.0.34 chat keyboard/safe-area iterations; memo due time (1.0.31); home rail hot/fresh rotation and display-name-only UI (1.0.35).
- **Verified:** PWA works on Horizon's device; zodiac badge optional visibility is implemented (`zodiac_visible` + Profile toggle); origin certificate renewed, valid to 2027-03-09 (daily Certificate check workflow, see `Doc/server.md`).
- **Not doing:** super-admin wearable label; Meetup in non-listing chats (shelved 2026-12-09 by Horizon).
- **Open decisions:** the Codex OAuth noted as expiring 2026-12-10 has passed that date; whether it was renewed is not recorded here. Exact model ids for "Opus 5.5 / Sonnet 5.5 / GPT-6.2 Sol" in the Gateway: not re-checked.

Items below were checked against the code on 2026-12-11 (base `e5840b8`, 1.0.44). Anything the code now does moved to *Recently Done*.

---

## In Progress / Near-term

| Priority | Item | Notes |
|----------|------|-------|
| Medium | Verify iPhone chat keyboard and safe area on a device | The layout changed again after this row was written: 1.0.36 lets the keyboard resize the viewport, 1.0.37 hides the topbar while composing, 1.0.38–1.0.39 pin the pane to the visual viewport and reset it on close, 1.0.41 moved the attachment panel above the composer. Needs a check on a notch iPhone: composer above the keyboard, back button reachable, nothing left scrolled after the keyboard closes. |
| Medium | Verify PWA auto-refresh on installed devices | 1.0.23 auto-refreshes once per new build in browser simulation; confirm on iOS Safari home-screen and Android Chrome home-screen. Cannot be checked from the code. |
| Low | Read the first `ai_usage` rows | Needs the production database, not the code. One look at latency / tokens / cost and at the first ratings and 准/不准 verdicts. |
| Low | Tarot: what is still open | History page shipped (`/tarot/history`). Still not built: other spreads (Celtic Cross); Chinese for Waite's long text (the deck has `name_zh` + `keywords_zh` only). Reversed cards stay out by the owner's call. |
| Medium | Horoscope (每日星座运势) | Shelved 2026-10-19 pending MBTI feedback; nothing in the code yet. Plan: profile birthday → derived zodiac; home-page card below weather, collapsed by default; AI feature `horoscope`, cached per (zodiac, date). |
| Low | Feature voting: star backlog | The Home feature poll shipped in 1.0.20 (`poll_controller.py`: one active poll, single or multiple choice, 2–6 options + one custom answer, horizon posts). The bigger idea — a standing backlog anyone can star, flipping to "building" at 50 stars — is not built and stays shelved (2026-10-19). |
| Shelved | Meetup in non-listing chats | Horizon decided 2026-12-09 not to build this. Direct friend chats keep the normal composer without Meetup. |

---

## Tarot section — what shipped (v1, 2026-09-08)

Every decision the sketch below left open, and how it went:

| Open question | Settled as |
|---|---|
| Where the art lives | **Bundled** in `frontend/public/tarot/` — 78 JPEGs, ~7.6 MB, from `metabismuth/tarot-json` (MIT). R2 was rejected: a manual upload step in deploy is a worse tax than 7.6 MB in a repo nobody clones twice. |
| Card text | Waite's *Pictorial Key to the Tarot* (1911), public domain, taken from `ekelen/tarot-api` and merged onto the images by card name. Two names needed aliases to match: `Strength`→`Fortitude`, `Judgement`→`Last Judgment`. 78/78 matched. |
| Reversed cards | **No** — owner's call. `tarot_deck.json` carries upright text only. |
| Deck geometry | Since 2026-12-31 a horizontal ring of all 78 cards seen from a little above; every card stands at one shared angle and only the front one turns square on (`lib/tarotRing.js`). It replaced the fan. |
| Shuffle | Server-side, `secrets.randbelow`, and the response carries only the three drawn cards. |

Verified: 78/78 deck rows point at a real image file; draws never repeat a card
within a spread; every card can come up; the distribution passes chi-square
(χ²=73.0, 77 df, well under the 124.8 threshold) over 1800 drawn slots.

## Tarot section — design sketch (agreed 2026-09-07, superseded by the table above)

**Scope.** One route, `/tarot`, gated to `horizon` in `features.js` the same way
`onlineGomoku` and `travelPlanner` already are. Classic three-card spread only:
past, present, future. No account history, no sharing, no persistence in v1.

**The deck.** 78 cards: 22 Major Arcana plus 56 Minor (four suits x ace–ten,
page, knight, queen, king). Card art is the Rider–Waite–Smith deck, which is
**public domain in the US** (published 1909, US copyright expired). Getting the
images right is most of the work — 78 files, and they must be served from
somewhere the app already trusts. Two options, decide before starting:
- Bundle them in `frontend/public/tarot/` — simple, versioned with the code,
  adds a few MB to the repo.
- Upload to the existing Cloudflare R2 bucket — keeps the repo small, matches
  how listing images already work, but adds a manual upload step to deploy.

**The animation the owner wants.** A fan of face-down cards arcing across the
screen, then three slots that fill and flip. Notes:
- 78 individually animated DOM nodes is a lot. Position with one CSS transform
  per card (rotate + translate off a shared origin) and animate `transform` and
  `opacity` only, so it stays on the compositor.
- The flip is a `rotateY` on a container with two absolutely-positioned faces
  and `backface-visibility: hidden`.
- `prefers-reduced-motion` must land the cards in place without the arc — the
  global rule in `index.css` shortens durations, which is not enough on its own
  for an animation that *is* the interaction.
- Preload only the three drawn faces; the other 75 backs are one shared image.

**Shuffle must be server-side.** `Math.random()` in the browser is fine for a
toy, but the draw is the whole point, so put it behind an endpoint
(`POST /api/tarot/draw` → three cards plus upright/reversed) so the result is
not inspectable or re-rollable from devtools. Reversed cards are half the
readings; decide whether v1 includes them.

**Interface language.** Fully bilingual per PRODUCT.md (2026-12-07). Card names keep the
Chinese name beside the English (`The Star 星星`) in both modes; positions read `Past` or `过去`
according to the chosen language.

## Feature Ideas

| Item | Notes |
|------|-------|
| Avalon board game | Social deduction game; nothing in the code yet. |
| More games | Expand "For Fun". Since added: Who Is the Undercover (`/fun/undercover`), Truth or Dare (`/fun/truth-or-dare`), alongside Gomoku and online Gomoku. |

## Recently Done

| Item | Date | Notes |
|------|------|-------|
| Web push notifications | before 2026-12-11 | `push_controller.py` (VAPID, `web_push_subscription`); offline users get a push for chat messages, friend and contact requests, and the 15-minute meetup reminder. Was under Feature Ideas. |
| Login shows a wrong-password error | before 2026-12-11 | `Login.jsx` renders the server's error (or `auth.invalidCredentials`) in an alert on any failed login. Was the "Login 401 has no visible feedback?" row. |
| Register tagline overlap at ≤600px | before 2026-12-11 | `.login-tagline` no longer exists in `index.css` or `Register.jsx`; the element that overlapped is gone. |
| Tarot history page | before 2026-12-11 | `/tarot/history` (`TarotHistory.jsx`), 20 per page, each row opens to the full reading. |
| Market 分享引导 + 联系方式提示 | before 2026-12-11 | Share buttons on the listing card/detail and *Share my page* on My Listings; when you send interest without contact info, the chat shows `friends.pane.contactHint` linking to Profile. |
| Market 聊天发图片 | before 2026-12-11 | `POST /api/friends/chat/upload` to R2, messages travel as `[img]<url>`, rendered as photos in chat and previews. |
| Market 约时间 + 到时推送 | before 2026-12-11 | Meetups (`market_meetups`, Market → Meetup agenda, `.ics`), and `meetup_worker.py` sends a socket event plus web push 15 minutes before an accepted time. |
| Market 双向评价 + 盲评 + XP | before 2026-12-11 | Reviews are held blind until both sides submit or 7 days pass; reviewee gets 5★ +10 / 4★ +5 / 3★ +2 (`review_recv`), reviewer +10, once per deal. |
| Market 首次使用三步指引 | before 2026-12-11 | `OnboardingModal` in `Market.jsx` (browse → contact → meet), shown once via `localStorage['market_onboarding_seen']`, reopened from a button on the Market page (not from Profile as first planned). |
| Listing photos can be added or removed after posting | before 2026-12-11 | `POST /listings/<id>/images` and `DELETE /listings/<id>/images/<image_id>`; id, URL and view count are kept. |
| Friends 页重做（Teams 式两栏，Chats 默认） | 2026-09-21 | 桌面左栏 Chats / Friends / Requests / Add + 右栏对话，手机一次一栏。Chats 列出所有会话含非好友（新 `GET /api/friends/conversations`，修了非好友私信无处可点的 bug）。好友行五个图标 → 一个文字 chip（View contact / Request contact / Requested · waiting / Contact hidden）+ `···` 整句菜单；眼睛图标没了。删好友走 ConfirmDialog。 |
| 首页天气：华氏 + 摄氏，顺手修了单位错标 | 2026-09-20 | Open-Meteo 默认回摄氏度，后端没传 `temperature_unit`，前端却写 °F——"27°F Overcast" 其实是 27°C。现在后端两种单位都算好返回（key 里带单位），首页显示 `78°F / 26°C`。 |
| Travel Planner 对全员开放 | 2026-09-20 | 同塔罗牌的做法：删 `features.js` 的 `travelPlanner`、路由的 `FeatureRoute`、侧边栏条目的 `feature`。后端 `/api/travel/*` 本来就只查登录和所有权，没有角色门。Bill Split 仍是 vip+。 |
| My Listings 加 "Copy my page link" | 2026-09-20 | Export as image 旁边多一个按钮，复制 `/u/<username>` 公开页链接，方便发群里。 |
| 塔罗牌 v5：AI 整体解读 + 打分 | 2026-09-20 | 三张牌下方新增"整体解读"：可选写问题 → DeepSeek 按 `tarot-v1` prompt 回 JSON（过去/现在/未来/总结/明天一件小事）→ 1–5 贴合度打分。后端新建 AI 层 `Backend/Service/ai/`（统一 `ai.run`、厂商无关 `requests` 调用、按角色配额 user 1 / vip 3 / admin ∞ 每 Chicago 日、全站 100/24h、`AI_ENABLED` 总开关、失败不扣次数并自动重试一次、`ai_usage` 记账）和 `tarot_readings` 表（每次抽牌一行，解读与打分填入，将来做训练集）。14 个单测。顺手修了 `api.js` 把错误 body 的细节字段吞掉的问题。上线还差 key。 |
| 纯文档 push 不再重启生产 | 2026-09-20 | `deploy.yml` 加 `paths-ignore`（`**.md`、`Doc/**`、`.impeccable/**`）。之前每次改文档都会重启 gunicorn，撞上过一次 502。 |
| 导出长图缩略图空白 | 2026-09-20 | 两个根因叠加：R2 桶没有 CORS 策略（控制台加了）；以及 Chrome 把 Market 页面普通加载的无 CORS 头响应缓存在同一个 URL 下，导出时跨域请求撞上它被拒。后者靠代码修：导出用 `?export=1` + `crossOrigin` 单独取一份。用真 R2 图片跑真 html2canvas 验证过缩略图像素方差 81（灰块≈0）。见 `Doc/server.md`。 |
| 侧边栏改为按钮开合 | 2026-09-20 | 书脊 + 悬停 + 面包屑上线九天后被否掉（"不喜欢，路径别显示，不要悬停"）。改成 ChatGPT 式：默认收起、左上角 ☰ 打开并停靠、面板内 « 关闭、`[` 同效、记住。开合不做动画。手机端不变。 |
| 塔罗牌 v4：中文牌义 + 边抽边翻 | 2026-09-12 | 开始前的提示改为"闭上眼，默念问题三次，再点 Start"；按钮 Shuffle the deck → Start；每张牌落位即翻面、释义即时出现，不再攒到最后一起翻。78 张牌加 `name_zh` + `keywords_zh`（`scripts/tarot_add_zh.mjs`，自写，无开源中文数据集）。 |
| 侧边栏收进书脊 | 2026-09-11 | 桌面端默认只剩 14px 书脊（弧标 + 分区点 + 未读红灯），靠边或 `[` 滑出，可钉住并记住。顶栏加面包屑。站点地图抽成 `nav.js`。手机端不变。 |
| 塔罗牌对全员开放 | 2026-09-10 | 删掉 `features.js` 的 `tarot` 项、路由的 `FeatureRoute`、侧边栏条目的 `feature`。仍需登录（站点本身是邀请制）。 |
| 塔罗牌 v3：点开细看 | 2026-09-10 | 翻开的牌位变成按钮，点开后卡片从牌位原地放大（约等于扫描件原尺寸，不做无意义的超采样），指针移动时倾斜并带高光，可翻到背面，三张之间用按钮或 ←/→ 来回翻。走共享 `Modal`（Esc / focus trap / 滚动锁）。 |
| 塔罗牌 v2：自己抽牌 | 2026-09-09 | 先提示心里想一个问题 → 洗牌动画（两次交切后展开成 2/3 行）→ 鼠标划过牌抬起、邻牌让位 → 自己点三张，牌飞入牌位 → 依次翻面 → 牌堆收拢让位给释义。窄屏点空处自动取最近的牌；键盘方向键 + Enter 可走完全程。 |
| 塔罗牌 section v1 | 2026-09-08 | `/tarot`，仅 `horizon` 可见。78 张 RWS 牌扇形展开 → 三张牌阵翻牌 → 正位释义。服务端 `secrets` 洗牌。无逆位、无历史记录。 |
| Group messaging（群组） | 2026-08-22 | 独立建组+按用户名拉人+群聊, `/api/groups`, 见 `Doc/groups.md` |
| Market 设计审查整改 | 2026-09-07 | `/impeccable critique` 14/40 → 5 条 Priority Issues 全部整改。键盘可达、AA 对比度、可寻址 listing 路由、共享 Modal、分类双语。见 `Doc/log.md` |
| `app.py` 提交态截断修复 | 2026-09-07 | 自 `0e91080` 起缺 `__main__` 块，本地 dev 完全跑不起来 |
| 本地/生产环境标识 | 2026-09-07 | 非生产实例显示 LOCAL 带子 + 标题前缀，见 Pattern 12 |
| 全局实时通知 | 2026-09-07 | 一条 session 级 socket + `/api/friends/notifications` 快照；聊天窗口内可直接回复联系方式请求；红点含待处理请求 |
| 单一 connect 处理器 | 2026-09-07 | 修好 game_controller 被覆盖导致联机五子棋一直拿不到用户的问题，见 Pattern 13 |
| CI/CD (GitHub Actions → EC2) | — | `.github/workflows/deploy.yml`，push 到 main 自动部署 |
| Brand rename → Arch Bay | 2026-09-06 | 可见文案 'Horisation'→'Arch Bay'，提交 f0fc7f6；仓库目录未改名 |
| Marketplace 意向成单流 | 2026-09-06 | trade_intents + listing reserved/sold + 两段式成交（待 A/B 实测 & merge main） |

---

## Technical Debt

| Item | Notes |
|------|-------|
| SQLite → PostgreSQL | Better concurrent write safety; low priority for current scale |
| Thread-safety audit | SQLite is fine for now, but review under higher load |

---

## Decided Against (for now)

| Item | Reason |
|------|--------|
| ~~Full bilingual UI (every string in two languages)~~ | **Reversed 2026-12-07.** Full CN/EN switch confirmed by the owner; see `Doc/i18n-design.md` and `Doc/i18n-enterprise.md`. The 2026-09-07 note below is kept for history only. |

> **Superseded 2026-09-07.** The old entry read "Chinese / bilingual UI — all users read English
> fine", but the code had drifted the other way: `Market.jsx` alone carried ~2,168 Chinese
> characters holding load-bearing meaning (category labels, delivery labels, the photo size
> limit, the pre-filled chat message, the whole export dialog), which an English-reading member
> of the circle could not use. The rule confirmed with the owner and recorded in `PRODUCT.md` is
> **English is the interface language; Chinese appears only as a deliberate accent** — a subtitle
> or a smaller companion to an English label, never the only carrier of meaning. Full duplicate
> translation of every string is still not wanted; that is what this row now means.

> **Superseded again 2026-12-07.** The accent rule is withdrawn. The site is fully bilingual with a
> remembered per-account preference; accents survive only on the three whitelisted items.

## Market i18n PR-B (2026-12-07) — both items closed
- `MarketMeetups.jsx` `Done` / `Expired` now go through `t('common.done')` / `t('market.meetups.expired')`.
- `tests/test_xp.py` and `tests/test_profile_settings.py` pass when run together in one process (28 passed, checked 2026-12-11).
