# Horisation

A private web platform for close friends — tools, community, and games in one place.

**Live:** https://horizonyhj.com · Access is invitation-only.

---

## Features

| Feature | Description |
|---------|-------------|
| [**Navigation**](Doc/navigation.md) | Five sections: Home, Community, Social, Fun (Tests, Games, Party) and Tools. On a phone, a floating glass bar at the bottom switches between the pages of the current section |
| **Market** | Second-hand trading — listings with photos, categories, and a two-step deal flow (interest → seller accepts → buyer confirms received). My Listings exports as a PDF document or one long image, drawn on the server; the PDF has a cover and one page per item, and the seller picks its file name and which contact details (address, phone, WeChat) go on the cover, none by default. Today's picks opens as a swipe deck (`/market/swipe`): left skips, right saves to a private Saved tab |
| [**Tasks**](Doc/plans/2026-12-24-tasks-offer-help.md) | Task board with two kinds of post: *Need help* (a job with a bounty) and *I can help* (a service you offer, closed and reopened by you). Filter by kind, message the poster directly |
| [**Message Board**](Doc/data_storage.md#table-messages-message-board) | Threaded replies and likes; optional anonymous posts |
| **[Places](Doc/places.md)** | Restaurants, trails and guides picked by Horizon, one section each, restaurants grouped by cuisine; members add one scored comment per place, and like or dislike others'. The total counts Horizon's score as five members |
| **Terms and privacy** | `/terms` and `/privacy`, open to everyone, in Chinese and English; sign-up asks for agreement, older accounts are asked once, and the first AI reading asks before anything is sent to the AI provider. |
| [**Cat stickers**](Doc/stickers.md) | 17 stickers of Horizon's cat, sent inline in friend chat, group chat and the Message Board |
| [**Holiday themes**](Doc/holidays.md) | Seasonal decoration on the top bar, sidebar and sign-in page; on and off by date (Christmas, 21–27 December; Spring Festival, New Year's Eve to the sixth day), or set for the whole site by Horizon |
| [**Site announcements**](Doc/announcements.md) | Horizon-curated bilingual notices, cross-device unread banner and guest-readable Home card |
| **[Feature voting](Doc/polls.md)** | One Horizon-published poll on the Home page: single or multiple choice, 2–6 options plus one written in by each member, anonymous, one ballot each, results after voting |
| **Chats** | Friends and groups in one list, newest first (two panes on desktop): non-friends too, one Requests row for friend and group-join requests, game invites that open the room, sending one of your own listings as a card, separately-approved contact sharing, a private name for a friend that only you see and can search by, pasting a picture into a private chat and copying one out of it, finding and making groups, adding friends to a group directly or with an invite they accept, clearing one private chat or all of them on your side |
| **Tarot** | 78-card Rider–Waite–Smith deck: shuffle, choose your own three, past / present / future, tap a card to look closer. Shuffle happens server-side. Optional AI reading of the three together (DeepSeek, quota per person per day) with a 1–5 fit rating. Daily card streaks win Ink series faces, and a spare one can be given to a friend; My deck picks which face each card wears, Album shows both series and how much is collected |
| **[Farm](Doc/farm.md)** | Open to every signed-in member: a drawn day/dusk/night farm scene (hills, barn, fence, one tilled field), crops that grow in visible stages, four soil levels to buy per plot, a ring menu on each plot (plant, fertilize, dig up, harvest), first-harvest guide, big shop/warehouse cards, one-tap harvest of every ripe plot, clear unlock requirements with an XP guide, friend visits on the same drawn field with one-tap steal-all and a daily price board with 1-week / 1-month history |
| **Pet** | Open to every signed-in member: adopt one of nine kittens (British Blue, Van, Calico, Golden, Black, Siamese, Maine Coon, Li Hua, Ragdoll) at the pet shop, watch it walk, play and sleep on the page, look after it once a day, level it up, or give it up and start over with a new kitten. On the other pages it naps on the navigation bar and runs through the top bar |
| **[MBTI](Doc/mbti.md)** | 25 or 60 statements on a five-point scale, scored to four letters plus A / T; earlier results stay in a list |
| **[Cheese Thief](Doc/cheese-thief.md)** | Party game for 4–8 people at one table, one phone each: secret roles and dice, a night of six hours led by the host phone's voice (eyes open only in your hour), host-adjustable pace, the thief's accomplices, a simultaneous vote and a card flip |
| **[Who's the Cat King](Doc/cat-king.md)** | Party card game for 2–10 people, one phone each, no talking needed: everyone plays a card at the same moment, the cards line up in four rows, whoever lays a sixth card takes the row and its cat heads, fewest heads wins. Cards of a missing player are played for them until they are back |
| **[Poker Chips](Doc/poker.md)** | Scoreboard for Texas Hold'em played at a real table, on one phone: starting chips and blinds, hand counter with dealer and blinds rotation, recorded loans from the bank, and at the end who won, who lost and who gives whom how many chips. Chips only: no cards dealt, no money |
| **[Online Gomoku](Doc/gomoku.md)** | Five in a Row with a friend on a bamboo board: both get ready, pick then confirm, thinking clocks, one undo by agreement, resign, two minutes to come back after a drop, results and a rematch with colours swapped; others can watch. Ranked games win points, eight ranks and a leaderboard; casual ones do not. Or play the computer |
| **[Cats in Place](Doc/cat-puzzle.md)** | A logic puzzle with the site's cat: one cat in every row, column and colour, none touching. 1000 levels up to 9×9 in five tiers of difficulty that never need a guess, twenty every six hours, a daily puzzle against the clock, and two leaderboards |
| **[Travel Planner](Doc/travel.md)** | Multi-day itineraries with a shareable plan id; public guides that anyone can browse by country and city and members can copy from; each guide's text is in the page source, with a sitemap, for search engines and AI assistants |
| **Memo** | Personal memo & task tracker: Today, Tomorrow, This week and all to-dos, birthdays, a shopping list and your own projects; due date and time, priority, tags and repeats are set from the bar above the keyboard |
| **[Bill Split](Doc/bill.md)** | Split a bill, shareable by id; expenses fold by month with a time filter, balances always count everything; members (accounts and guests) in one table, with rename and access control; invite friends with a card in the chat |
| **CSV Workspace** | Upload, preview, and summarise CSV / Excel files |
| **Profile / Admin** | Profile editing; user management and market categories for admins |

Some features are limited by role — see `frontend/src/features.js`, which is the
only place that decides. A feature with no entry there is open to every member.

---

## Stack

**Backend:** Python 3.11 · Flask · Gunicorn · SQLite (SQLAlchemy) · Cloudflare R2

**Frontend:** React 18 · Vite · React Router v6 · Bootstrap 5

**Infrastructure:** AWS EC2 (Amazon Linux 2023) · Nginx · Cloudflare · Let's Encrypt

---

## Local Development

```bash
# Install Python deps
pip install -r requirements.txt

# Windows — starts Flask + Vite in one step
scripts\dev.bat

# Or manually
python app.py                  # API on :5000
cd frontend && npm run dev     # UI on :5173
```

Open http://localhost:5173

---

## Deploy to Server

```bash
bash ~/deploy.sh
```

Pulls latest code, installs deps, builds frontend, restarts service.

---

## Project Docs

| File | Contents |
|------|----------|
| `Doc/project_intro.md` | Full architecture & feature overview |
| `Doc/data_storage.md` | How and where data is stored |
| [Doc/navigation.md](Doc/navigation.md) | The five sections, the rules for adding a page, and the phone's glass bar at the bottom |
| [Doc/announcements.md](Doc/announcements.md) | Site notices, visibility, shared seen state and admin API |
| [Doc/polls.md](Doc/polls.md) | Home feature voting: rules, counting, tables and API |
| [Doc/stickers.md](Doc/stickers.md) | Cat stickers: how they are stored and drawn, how to add one, tests |
| [Doc/holidays.md](Doc/holidays.md) | Holiday themes: the date table, the mount points, how to add one, the preview parameter |
| [Doc/places.md](Doc/places.md) | Places: sections, the total, comments, likes, API |
| [Doc/travel.md](Doc/travel.md) | Travel Planner: sharing vs publishing, public guides, copying, API |
| [Doc/bill.md](Doc/bill.md) | Bill Split page: month groups, time filter, balances, files and tests |
| [Doc/gomoku.md](Doc/gomoku.md) | Online Gomoku: rules, socket events, files and tests |
| [Doc/cat-puzzle.md](Doc/cat-puzzle.md) | Cats in Place: rules, how the levels are made, API, files and tests |
| [Doc/cheese-thief.md](Doc/cheese-thief.md) | Cheese Thief party game: flow, rules, no-leak API, tables and tests |
| [Doc/cat-king.md](Doc/cat-king.md) | Who's the Cat King: rules, missed turns, secrecy, API, files and tests |
| [Doc/poker.md](Doc/poker.md) | Poker chip scorer: rules, storage, files and tests |
| [Doc/farm.md](Doc/farm.md) | Farm page, growing rules, schema and economy API |
| [Doc/mbti.md](Doc/mbti.md) | MBTI test: scoring rules, item table, item source and licence |
| `Doc/server.md` | Server configuration reference |
| `Doc/ai_service.md` | AI service layer (`Backend/Service/ai/`): design, decisions, and the P0 implementation record. Tarot reading is the first feature |
| `Doc/log.md` | Change log |
| `CLAUDE.md` | Guide for AI-assisted development |

---

## Related repositories

| Repo | What it is |
|------|-----------|
| [HorizonHJY/Horizon_MCP](https://github.com/HorizonHJY/Horizon_MCP) | MCP server that lets an agent (OpenClaw, over WhatsApp) query this site's database **read-only** — status, table listing, on-demand CSV/JSON export. Runs next to OpenClaw on the Mac mini and pulls a snapshot of `market.db` over SSH; never exports `user` or `session`. Separate repo so it deploys with a `git pull` and never touches this one. |
