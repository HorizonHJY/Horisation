# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary users are a small, invitation-only circle of close friends around St. Louis. They arrive on
phones as often as on desktop, in short opportunistic sessions rather than long work blocks — checking
what friends posted, answering a message, putting up something to sell, settling a shared bill.

The circle is community-first: people come to be connected to each other, not to operate a tool.
Tools exist because they give the group something concrete to do together. Success for this product
is measured by liveliness — whether the circle keeps showing up, posting, and replying.

Roles are real and enforced, not decorative: `horizon` (owner, level 100), `admin` (90), `svip` (70),
`vip` (60), `user` (10). Higher roles unlock whole features, so the same page can differ per visitor.

## Product Purpose

Arch Bay gives one private group of friends a single place to do everything they already do
together — trade second-hand goods, split bills, plan trips, post bounties, chat one-to-one and in
groups, leave messages on a shared board, and keep personal notes.

## Positioning

The unreplaceable property is **one place for all of it, over one shared friend graph**. The
alternative is a WeChat group plus a resale app plus a document tool plus a bill splitter — four
products that do not know about each other and do not share an identity. Here, the person selling a
couch, the person owed $12 from dinner, and the person in the group chat are the same account, with
the same avatar and the same profile, one click apart.

Design weight therefore belongs on **continuity across modules and on navigation efficiency**: a
visitor should never lose their place or their sense of who they are dealing with when moving between
Market, Friends, Groups, Tasks, Bill Split, and Travel.

## Operating Context

- Access is invitation-only. Self-registration exists but requires an invite code issued by the owner.
- Used on both desktop and mobile browsers. iOS Safari is a first-class target and has historically
  been the source of real layout defects (see `Doc/mobile_ux_principles.md`).
- Breakpoints in active use: ≤600px phones, 601–1024px tablets, >1024px desktop.
- Topbar (60px) always; on desktop the 240px sidebar is closed by default and opened on a button
  (☰ top-left, « in its header to close, `[` on the keyboard), remembered per browser. On mobile the
  same ☰ opens a drawer. Since 2026-09-20 — the owner's call, after nine days with a hover-revealed
  "spine" that they found fussy.
- Real-time surfaces (private chat, online Gomoku) run over Socket.IO; group chat currently polls at 3s.

## Capabilities and Constraints

Shipped surfaces: Home (greeting, weather card with 30-day trend, market shelf and quick access), Market (listings with images, categories,
delivery options, view counts), Tasks (bounty board), Message Board (threaded replies + likes),
Friends (requests, private chat, separately-approved contact sharing), Groups (independent of the
friend graph), Online Gomoku, Tarot (78-card deck, server-side shuffle, three-card spread, optional AI reading with a fit rating), Memo,
Travel Planner (open to all since 2026-09-20), Bill Split (vip+), CSV Workspace, Profile, Admin, and System Management.

Technical constraints future work must respect:

- Flask is strictly API-only under `/api/*`; React owns all UI and routing.
- Bootstrap 5, Font Awesome 6, and Google Fonts load from CDNs in `frontend/index.html`.
- Images live in Cloudflare R2; the database stores only public URLs.
- All structured data is in one SQLite file (`_data/market.db`) via SQLAlchemy.
- Feature visibility is gated twice: backend role permissions and the frontend `FEATURES` map in
  `frontend/src/features.js`.

Decided 2026-12-30: appearance is light, dark or "follow the device", chosen in Settings. Dark
mode is therefore a product surface for everyone, guests included.

Confirmed 2026-12-30 (Horizon), replacing that day's first default: anyone who never chose sees
light, whatever their device uses, a visitor opening a shared link included. The choice, like the
temperature unit, is saved on the account, so it is the same on every device.

Confirmed 2026-09-07: the marketplace uses a two-step trade flow rather than a bare
active/sold toggle. A buyer expresses interest, the seller accepts (the listing becomes
reserved and every other pending interest is auto-declined), and the buyer confirms receipt
to complete the sale. Its interface strings follow the language rule below and exist in both
English and Chinese.

Confirmed 2026-09-07: exporting one's own listings as a shareable image, for posting outside the
circle (e.g. WeChat Moments), is a real product need and not a leftover. It must work on iOS Safari,
which is where it is used most.

Confirmed 2026-09-28: **a sold listing keeps its face.** Marking an item sold does not delete it or
blank it out — the thumbnail stays, desaturated under a grey wash with a rotated `SOLD 已售出` stamp
(the 闲鱼 treatment), on the card and in the detail modal. A seller should be able to see what they've
moved, and a browse past a sold card should read as "gone", not "broken image". The overlay is
`pointer-events: none` so the card remains one click/keyboard target, and a sold card no longer lifts
on hover.

Also confirmed 2026-09-28: **Browse lists active items only.** The browse query stays scoped to
`status='active'` (sold items do not return), so the sold mask is seen on My Listings and a seller's
public page — not in Browse. This is deliberate, not a gap to "fix".

Confirmed 2026-10-16: **Looking is open; doing needs an account.** A signed-out visitor may read the
public surfaces — Home, Market, Message Board, Tasks, Tarot, BaZi — without registering. Every
*use* of them (post, like, reply, contact a seller, draw a spread, cast a chart) requires an
account, and the site says so at that moment rather than walling the door up front. When a guest
clicks a gated action, they get a sign-up prompt over the page they are on; they are never bounced
to `/login` for merely looking. The private surfaces — Memo, Travel Planner, Bill Split, Friends,
Groups, Profile, Admin — stay invisible to guests and bounce to `/login`. One exception, confirmed
2026-12-25: a trip its owner publishes as a **public guide** can be browsed without signing in;
copying from it needs an account. Rationale: the circle is
still invitation-only, but there is nothing secret in the public shelves, and a visitor who can see
the market before signing up is a warmer joiner than one stopped at a login form. Guests see the
public pages only; `Tarot` and `BaZi` show the deck and the chart form but withhold the reading.

Confirmed 2026-10-16: **No explanatory small print. The page should read clean.** The owner's
standing rule: interfaces do not carry little grey captions that explain how the screen works or
restate what the labels already say (e.g. "this trip's costs count as one trip", "type any name, or
pick from your friends"). A control that needs a sentence under it is the wrong control — rename it,
simplify it, or drop it. Keep only text that carries new information the user cannot infer: empty
states, validation errors, counts and totals, and one-time friction notes where a wrong move is
expensive. Rationale: the circle comes to be together, not to read a manual; clutter on every screen
reads as noise on a phone. Cleaned in this round: the guest line under "Continue as guest" on
`/login`, the Market guest banner's Chinese sentence (now "Sign in to buy or sell"), the trip-scope
footnote, the participant and share-ID hints, and the Bill Split subtitle.

Confirmed 2026-11-11: **经验值和等级是村里的资历，不是游戏计分板。** Six titles — 新村民 0 / 老村民 100 /
村民代表 450 / 村委委员 1500 / 村支书 4000 / 村长 30000 — earned by doing the things the circle is for:
the daily card (+5, and +20 every seventh day in a row), posting an item (+10, three a day),
completing a trade (+30 to both sides, once per item), reviewing it (+10), and leaving a note on
someone's wall (+2, three a day). Routine days cap at 41; trades and reviews sit on top. Every grant
is paid once per action, by construction. The title shows beside the name on My Profile (with a
progress bar and the gap to the next title) and on the public page; an account a full year old also
wears 土著, which is not a level. Reaching 村民代表 unlocks FX posting without the admin's stamp —
the level is the track record that stamp stood in for. **No leaderboard**: the number is yours to
see, the title is what others see, and nobody is ranked against a friend.

Confirmed 2026-11-11: **电子猫 is a companion, not a chore.** Every member may adopt one cat (six breeds,
name ≤ 12 characters; name and breed both changeable). Three meters — full, mood, bond — fall a
little each day and three once-a-day chores (feed, play, brush) lift them; each chore pays +2 经验. Bond
alone decides the stage (幼崽 / 成年), and the stage never goes back down. **The cat never dies,
and nobody is punished for staying away**: a long absence only lowers the meters, and
ordinary care brings them back. Visitors see the cat on the public page and may pat it once a day
(+1 bond to the cat, +1 经验 to the visitor); a member cannot pat their own. No leaderboard, no
notifications nagging anyone to come back. Rationale: the circle should have a small, warm reason to
open the site, not a guilt mechanic.

Confirmed 2026-12-30: **the breed can be changed at any time, and the level stays.** It is the same cat
in another coat: name, meters, stage and level all carry over, free, as often as they like. The cat also
has a level, which later decides its body size (next phase, not built). How the level rises, waiting for
the owner's OK: every chore and every visitor's pat is one point, level L starts at 3·L·(L−1) points
(6, 18, 36 … 270), top level 10, about three months at three chores a day. It never goes down.

Confirmed 2026-12-30: **six cats, a pet shop, open to everyone, and a way to start over.** The page offers only
the cats that exist in the new drawing (蓝猫, 梵色 which is the site mascot, 三花, 金渐层, 黑猫, 暹罗); the other
breeds and the old flat drawings are gone, and a breed comes back when it is drawn this way. A cat is a kitten or
an adult; there is no old age. Adoption happens in a pet shop: open a cabinet, name the kitten, take it home. The
shop front is a picture that can be swapped without touching the code around it. Every signed-in member can use `/pet`.
弃养 asks once more, then the cat is gone for good, its level is lost, and the owner adopts a new kitten that
starts at level 1. 经验 already earned stays, and no chore or pat pays twice on the same day. Chosen by the
builder, waiting for the owner's OK: a cat of a retired breed keeps its name, level and bond, and its owner
picks one of the six on the next visit.

Confirmed 2027-01-02: **three more cats, nine in all: 缅因, 狸花, 布偶**, drawn the new way. Chosen by the builder,
waiting for the owner's OK: 狸花 and 布偶 keep their old database names, so a member who still holds one from before
the six simply sees the same breed in the new drawing; 银渐层 and 橘猫 stay retired.

Confirmed 2027-01-01: **the cat walks around the site only if its owner wants it, and never during a holiday theme.**
The switch is on the pet page, on by default and saved on the account. A holiday does not change the switch.

Confirmed 2027-01-01: **a friend's cat is visited on the pet page, not on their profile.** The drawer is the farm's.
Only friends can pat; a profile shows the cat and nothing to press. Chosen by the builder, waiting for the owner's
OK: the visitor's own cat comes along, and a friend without a cat is not in the drawer.

Confirmed 2026-11-19: **The home shelf shows three faces a day, not a live feed.** The home page's
market strip (`Today's picks · 今日推荐`) picks exactly three listings per local day — one by views
(热门), one newest (上新), one least-shown-recently (轮换) — stays the same on refresh, and offers a
`换一批` that only re-rolls the rotate slot. Rationale: with inventory thin, a live "just listed" rail
froze on the same three items for weeks; a daily deterministic pick guarantees a fresh face without
pretending the market is busier than it is.

## Brand Commitments

- **Name in the interface: Arch Bay.** Settled 2026-09-07. The name has flipped twice — the
  repository, the domain (horizonyhj.com) and this document's earlier drafts all said
  "Horisation", and commit `0e195b1` renamed Arch Bay → Horisation before `f0fc7f6` renamed it
  back. The visible product is **Arch Bay**; "Horisation" survives only as the repository and
  host name, which are not user-facing and are not worth churning. Anything a member reads
  says Arch Bay. The CSS class carrying the wordmark is deliberately named `brand-wordmark`
  rather than after either name, so the next rename does not have to touch the stylesheet.
- **Mark:** an arch, drawn as inline SVG (a nod to the St. Louis Gateway Arch).
- **Tagline in use:** "St. Louis private harbor."
- **Type:** Playfair Display and Cinzel for display, Inter for body, Noto Serif SC for Chinese, all
  already committed in `index.html` and tokenized in `index.css`.
- **Language:** The interface is fully bilingual, English and Simplified Chinese, switched by the
  member (Topbar globe / Profile → System Settings) and remembered per account (`users.lang`).
  Confirmed 2026-12-07, superseding the 2026-09-07 "English primary, Chinese accent" rule. In each
  mode the other language does not appear as an accent; the only standing exceptions are tarot
  card names shown with their Chinese name and the `SOLD 已售出` / `Paused 已下架` /
  `Taken 已转出` stamps. Meaning that exists in one language and not the other is a defect in
  either direction. User-generated content is never translated.
- **Frontend i18n requirement (durable).** Every new or changed user-facing page or component must
  read its UI copy through `t()` from the shared dictionary (`frontend/src/i18n/en.js` and
  `zh.js`), and must switch between English and Chinese at 390 and 1440 without a reload. Lower
  the per-file entry in `scripts/i18n-budget.json` as strings are migrated and never raise one
  without a documented reason. Acceptance checklist: `Doc/frontend-i18n-requirements.md`.

## Evidence on Hand

- Live production deployment at https://horizonyhj.com.
- Real user accounts, listings, messages, and chat history in production; none of it is in git.
- `Doc/` carries genuine project history: `log.md` (dated decisions and root-caused bug patterns),
  `data_storage.md`, `project_intro.md`, `server.md`, `groups.md`, `mobile_ux_principles.md`, `todo.md`.
- Several `Doc/` files have drifted behind the code (stale role names, missing modules, "no CI/CD"
  when GitHub Actions is live). Treat code as truth where the two disagree.
- No testimonials, metrics, press, pricing, or customer evidence exist. Do not fabricate any.

## Product Principles

1. **The circle is the product.** Anything that makes the group feel more present to each other
   outranks anything that makes a single tool more capable.
2. **One identity, everywhere.** A person's account, avatar, and profile must read the same in Market,
   Friends, Groups, Tasks, and Bill Split. Divergence between modules is a defect.
3. **Phone-first reality, desktop-first layout.** The layout was built around a fixed sidebar and
   still assumes a desktop's width once it is open, but the traffic arrives on phones. Every
   surface must survive 375px and iOS Safari.
4. **Closed membership, permeable reach.** Joining stays invitation-only, and the design assumes a
   level of trust no public marketplace can — no engagement bait, no stranger-defense patterns.
   Reach, however, is deliberately not sealed: a member may carry a listing outward as a shareable
   image to find a buyer beyond the circle. Outward sharing of one's own content is a confirmed
   product need; inward growth mechanics are still refused.
5. **Two languages, one interface.** Every member reads the whole site in the language they chose;
   neither language is a decoration on the other.

## Accessibility & Inclusion

No formal standard has been adopted. One accessibility commitment is already recorded in project
history: the accent color was chosen to hold WCAG AA (4.5:1) contrast. Treat AA as the working floor
until the owner says otherwise.

## 农场（全员开放）

Confirmed 2026-12-25: 农场对所有登录用户开放；没登录的人不能进。（2026-12-20 起曾为仅 `horizon` 可见的封闭测试。）

Confirmed 2026-12-25: 农场购买不能重复扣金币：等结果时按钮锁住；每次购买有唯一编号，同一编号只扣一次；
扣钱和发货要么都成功，要么都不发生。

Confirmed 2026-12-25: 作物成熟不给任何人发提醒（推送和站内都不发）；被偷菜的通知保留。

## 留言板配色（2026-11-18）
- 解锁条件：等级 ≥ 2（老村民）。
- 可选 8 种颜色，只改「左侧细线 + 作者名字」，正文颜色不变。
- 服务端只接受白名单 key；低等级或未知 key 静默存默认色，不报错。
- 回复可以自选颜色，不继承被回复那条。

## 首页货架（2026-11-26 更新）
- 热：最近 3 天没上过首页的货里浏览最高；排空才允许重复。
- 新：14 天内上架的最新一件；没有新品就用从未上架过的货，再没有用最久没上过的。
- 轮换：14 天内上架天数最少 → 浏览最少 → 日期打散。三位互不重复。

## 真心话大冒险（2026-11-26）
- 三档尺度：简单 / 普通 / 18+，另有随机档；同一局内不重复。
- 随机会抽到 18+。第一次点 18+ 或随机时确认一次，每台设备只问一次。
- Confirmed 2026-12-25：重新发牌和换难度都不清空出过的题，整个题池用完才重新洗牌。旧题 ID 不改。
- 18+ 只到暧昧与成人话题，不含露骨内容。
- 评价：1–5 星 + 可选标签；首次评 +2 经验，每天最多 5 条。
- 平均分低于 2.5 且 ≥5 人评的题自动下架待改写。

## 账单费用（2026-11-26）
- 已记录的费用可以编辑：描述、金额、付款人、分摊人；保存后重新计算结算。

## 账本成员

Confirmed 2026-12-24: 移除非创建者账号时撤销账本访问权限。访客改名时同步更新历史账目的付款人和分摊人。账号显示名由个人资料管理，在账本中只读。

## 谁是卧底（2026-11-27）
- 3 人起，房主开局；每人一张私有词卡，一名卧底拿相近但不同的词。
- v1 只到发牌与揭晓；投票与淘汰后续再加。

Confirmed 2026-12-17: negotiable listings take price offers; accept reserves for that buyer at that price. Fixed price is the default; Mark sold remains separate.


Confirmed 2026-12-20: **Anonymous messages are Message Board (`/feedback`) only**, not the profile wall. Names, avatars and identity badges stay hidden from everyone, including Horizon/admin report payloads (stored author remains available only through raw DB access/exports and internal moderation). Replies may be anonymous and anyone allowed to interact may reply to an anonymous post. Every signed-in member may post up to **3 retained anonymous posts/replies per UTC day**, with no level gate; anonymous cards are uniformly grey and cannot select colours. No edit or later reveal: delete only. Guests cannot post; content filtering, 500-character limit, block/hidden exclusions and XP behavior remain unchanged.


Confirmed 2026-12-20: **Site announcements are Horizon-only curation** (not admin),
bilingual plain text with internal links. Signed-in users get the newest unread
notice in one top-of-every-page banner; explicit Dismiss clears all current unread
notices with one cross-device server watermark. First contact anchors now; editing
does not re-notify. Guests and members can reread visible notices on the Home card.
Publish-now form only (API start column retained), optional 1–720-hour expiry or
until archived; expiry is a read-time filter. No Web Push in MVP.

## Home weather

Confirmed 2026-12-22: The greeting sits above the animated weather card. Of 17 scenes, haze appears only in the development preview at /dev/weather-preview. Clear and partly cloudy have night variants. Wind of at least 40 km/h or gusts of at least 60 km/h replace clear, partly cloudy or overcast scenes only. WMO 95 shows a thunderstorm and 96/99 show hail. One card button controls all temperatures including the 30-day chart. First visits use Celsius and the choice persists under archbay.weather.tempUnit.

Confirmed 2026-12-23: **Listing photos sit in 4:5 frames, filled** (Market cards and the home shelf), because most members shoot upright on a phone. **Avatar, group cover and place cover are cropped by the member at upload** (1:1 and 16:9) instead of being cut by the frame. 2027-01-02: group pictures are cut round (1:1) and shown round, and every crop can be zoomed out until the whole picture fits, over a blurred copy of itself.

Confirmed 2026-12-23: in the 4:5 listing frames, **a photo far from the frame's shape is shown whole over a blurred copy of itself** instead of being cut (landscape shots, very long screenshots); photos near 4:5 still fill. Decided from the picture's size in the browser; uploads are unchanged.

## Home feature voting

Confirmed 2026-12-25: **A poll is single or multiple choice, with 2–6 fixed options.** Each member can still write in one option, and on a multiple-choice poll can send it together with others. Totals and percentages count people who voted. Unchanged: anonymous, one ballot that cannot be changed, counts hidden until you vote, one active poll, no editing after publishing.
