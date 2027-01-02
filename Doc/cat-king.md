# 谁是猫猫王 / Who's the Cat King

聚会小游戏，路由 `/fun/cat-king`，在玩乐的「聚会」页（`/fun/party`）。2 到 10 人，一人一部手机，不靠说话：大家同时各出一张牌，一起翻开，从小到大放进四行；谁放下一行的第六张，就收走前面五张和上面的猫头。一局结束时猫头最少的人是猫猫王。规则文案和美术是自己写、自己画的。

## 规则

- 104 张牌，号码 1 到 104。每轮每人 10 张，桌上先翻 4 张，各开一行。
- 每一手：所有人先暗出一张，都出了再一起翻开，从小到大依次放。放到「最后一张比它小、而且最接近」的那一行后面。
- 放下的是这一行第六张：收走前五张，这张牌留下来当新的第一张。
- 比四行的最后一张都小：自己选一行收走，这张牌当新的第一张。15 秒没选，收猫头最少的那行（一样多取最上面的）。
- 一张牌的猫头数：55 是 7 个；11 的倍数 5 个；10 的倍数 3 个；5 的倍数 2 个；其余 1 个。全副 171 个。
- 10 手打完算一轮，猫头累加。一轮打完时有人到了上限（默认 66），这一局结束；总数最少的人赢，并列一起赢。没到上限就再发一轮。

### 设置

默认值和上下限只在 `Backend/Service/cat_king.py` 的 `SETTINGS`，前端从接口的 `limits` 读。房主在等人页改，「再来一局」沿用。

| 项 | 默认 | 范围 | 一步 |
|---|---|---|---|
| 每手时间 `turn` | 30 秒 | 15–60 | 15 |
| 猫头上限 `goal` | 66 | 33–99 | 33 |

### 有人锁屏、掉线、离开

- 时间到了还没出牌：桌子替他出一张最稳的（不收牌、离得最近；非收不可就收得最少），其他人照常往下玩。
- 连续两手没出，或点了离开：算「不在」，之后不再等他，牌照样替他出，座位和分数留着。
- 回来：点「我回来了」、直接出牌，或者重新打开房间链接，桌子就继续等他。刷新、关页面、换手机都能接着玩，手牌在服务器上。
- 局没打完时房主不在，别人照玩；到结果页时房主不在，由还在的人接手；出结果 20 秒后，谁都可以点「再来一局」，点的人当房主。轮和轮之间停 20 秒，房主可以直接开始下一轮。
- 中途离开的人，「再来一局」时不带回等人页。

## 保密

发牌、存牌、结算全在服务器。`cat_king.view` 是状态唯一的出口：别人只看得到「出了没有」，手牌和没翻开的牌不发给任何别的手机，也不会出现在报错里。翻牌那一刻起，这一手的牌才一起发出来。不在房间里的人只看得到名单。

## 后端

| 文件 | 内容 |
|---|---|
| `Backend/Service/cat_king.py` | 纯规则：牌、发牌、放牌、收行、替人出牌、算分、时间、`view`。不碰 Flask 和数据库 |
| `Backend/Controller/ck_db.py` | 表 `ck_rooms`（`match_json` 是整局，含手牌）、`ck_players`；每一步先拿 SQLite 写锁，先按钟点往前走，再做这一步 |
| `Backend/Controller/ck_controller.py` | 蓝图 `/api/cat-king` |
| `Backend/Controller/party_rooms.py`、`party_routes.py`、`Backend/Service/party_settings.py` | 和奶酪大盗共用的房间：房间码、座位、请出、房主接手、设置的检查、路由和错误码 |

没有定时任务：有手机来取状态时才往前走。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/rooms`，`/rooms/<code>/join` `start` `settings` `seat` `kick` `again` `leave` | 共用的等人页接口，和奶酪大盗一样；`leave` 在对局中也能用 |
| GET | `/rooms/<code>` | 当前状态 |
| POST | `/rooms/<code>/play` | `{card, round, turn}`：暗出一张，所有人出完之前可以换。`round`、`turn` 是手机上显示的那一手，迟到的请求不算进下一手（409 `WRONG_PHASE`，`take` 一样）。不是自己的牌 400 `NOT_YOUR_CARD` |
| POST | `/rooms/<code>/take` | `{row, round, turn}`，`row` 是 0–3：只有轮到选行的人有效 |
| POST | `/rooms/<code>/back` | 「我回来了」 |
| POST | `/rooms/<code>/next` | 房主，两轮之间：不等了 |

`phase.name`：`lobby`、`choose`（出牌）、`reveal`（翻开、放牌）、`take`（有人选行）、`round`（一轮打完）、`over`。

## 前端

| 文件 | 内容 |
|---|---|
| `frontend/src/pages/CatKing.jsx` / `.css` | 牌桌、四行牌、手牌、出牌条、计分、王座 |
| `frontend/src/lib/catKing.js` | 放牌动画走到第几张、桌上此刻是什么样、名次 |
| `frontend/src/lib/catFace.js` | 座位号对应的猫：宠物页最早的六只猫加网站自己的猫，共用画猫的代码 |
| `frontend/src/components/party/PartyRoom.jsx` / `.css`、`lib/usePartyRoom.js`、`lib/partyRoom.js` | 和奶酪大盗共用：入口、等人页、座位、邀请好友、房主设置、倒计时条、再来一局、取状态和校时 |

- 手机 390 宽、Safari 地址栏露着（可用高度 664）时，四行牌、10 张手牌和出牌按钮在一屏里；牌最小 44 像素。
- 对局中手机底栏让开，和奶酪大盗一样。
- 系统开了「减少动态效果」时不飞牌。

## 测试

- `tests/test_cat_king.py`：规则、整局、保密、没出牌、离开和回来、并发、接口。
- `frontend/src/lib/__tests__/catKing.test.js`。
- `frontend/tests/cat-king-live.mjs`：真服务器、每人一个浏览器，走一整局；`.github/workflows/party-live.yml` 跑 2、6、10 人，并跑一局 5 人的奶酪大盗。
