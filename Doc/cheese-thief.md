# 奶酪大盗 / Cheese Thief

聚会小游戏，路由 `/fun/cheese-thief`，侧栏「游戏」里排在「谁是卧底」后面。4 到 8 人坐在一起，一人一部手机：手机负责发身份、掷骰子、夜里报时、投票和翻牌；讨论靠嘴说。原版规则里的小偷、瞌睡虫、同伙都做了，变体角色没做。美术和文案是自己画、自己写的。

状态：本地实现，未发布（2026-12-24）。真 iPhone 没试过。

## 一局的流程

房主点一次「开始」，之后每一步都按服务器时间自己走，房主锁屏也不影响别人。

| 阶段 | 时长 | 做什么 |
|---|---|---|
| 等人 `lobby` | 不限 | 房间码、名单、复制链接。满 4 人房主可开始，最多 8 人。房主选讨论时长（2 / 3 / 5 分钟，默认 3） |
| 准备 `prep` | 5 秒 | 「把手机拿好」。需求里没有这一步，是加的：等人页 3 秒取一次状态，没有它有人会少看几秒身份 |
| 看身份 `role` | 15 秒 | 按住才显示身份和骰子，松手盖住 |
| 夜里 `night` 1–6 点 | 每钟头 10 秒 | 骰子等于钟点的人醒着。所有人都点一格 |
| 选同伙 `pick` | 12 秒 | 4 人局没有这一步。所有人都点（7、8 人局每人点两格） |
| 再看身份 `recheck` | 8 秒 | 按住看自己现在的身份，以及你知道的人 |
| 讨论 `discuss` | 默认 180 秒 | 房主可以提前开始投票（3 秒后切换） |
| 投票 `vote` | 30 秒 | 不能投自己；全投完马上出结果 |
| 结果 `result` | 不限 | 翻牌、票数、谁赢、昨晚每个钟头发生了什么。房主点「再来一局」，所有人回到等人页，名单不变，不用重新进房间 |

## 规则

- 1 个小偷，其余是瞌睡虫。每人一颗骰子（1–6）；4 人局每人两颗，两颗一样只醒一次。
- 小偷的钟头一到，奶酪自动被拿走；4 人局是小偷较早的那个钟头。同一钟头醒着的人看得到是谁拿的。
- 醒着的人看到：还有谁醒着、奶酪还在不在。
- 偷看：只有自己一个人醒着的瞌睡虫，可以看一个人的一颗骰子。4 人局不能看；两人以上醒着不能看；小偷不能看；一个钟头只能看一次。
- 同伙：4 人没有。5 人：和小偷同一钟头醒着的瞌睡虫，有几个时小偷选一个，没人看见就没有。6 人：小偷选 1 个，互相知道。7 人：选 2 个，两个同伙互相知道，但不知道谁是小偷。8 人：选 2 个，三人互相知道。到时间没选，用发牌时就洗好的顺序补。
- 输赢：最高票翻牌，并列全翻。翻出的人里有小偷，瞌睡虫赢；否则小偷和同伙赢，翻出的是同伙也一样。没投算弃票；一票都没有，小偷赢。

## 不露馅

大家坐在一起，看得到彼此的手机，所以：

- 夜里每个钟头，醒着和睡着的人都要点一次屏幕。两种画面是同一个格子、同一个位置、同样的底色和亮度，只有格子里的小图（羊 / 老鼠头）和两行小字不同。
- 选同伙那一步也一样，所有人点同样的次数。
- 夜里厨房图里的奶酪一直盖在罩子下面：奶酪在不在只有醒着的人知道，不能画在公共画面上。
- 只有房主的手机出声：响铃并念「现在一点」（浏览器自带朗读；不可用就只响铃）。声音在房主点「开始」时解锁，可以静音（`localStorage['cheeseThief.sound.v1']`）。
- 验收脚本比较一张睡着、一张醒着的 390 截图：格子位置、底色、提示框大小、按钮数量必须相同，像素差低于 4%，平均亮度差低于 2。本次 5 人中文局是 3.00%、109.5 对 110.0；7 人局（界面中英混合）是 3.42%、92.1 对 92.5。提示框是固定高度：7 人局第一次跑时英文提示换成两行，把格子往下推了 24px，被这条检查拦住后改的。并排图：`Doc/fix-shots/20261224-cheese-thief/night-pair.png`。

## 后端

照 `uc_controller.py` / `uc_db.py` 的写法，没有改它们。

| 文件 | 内容 |
|---|---|
| `Backend/Service/cheese_thief.py` | 纯规则：时间表、醒的钟点、奶酪状态、能不能偷看、同伙候选和结算、谁知道谁、计票。不碰 Flask 和数据库 |
| `Backend/Controller/ct_db.py` | 表、带条件的写入、`state(code, viewer, now)`：只返回这个人此刻该看到的 |
| `Backend/Controller/ct_controller.py` | 蓝图 `/api/cheese-thief`，全部要登录 |

表（都在 `_data/market.db`，启动时 `create_all`）：

- `ct_rooms`：`code`、`host`、`status`（`lobby` / `playing`）、`round`、`discuss_seconds`、`started_at`、`durations_json`、`n_players`、`thief`、`fallback_json`（发牌时洗好的同伙补位顺序）、`pick_json`、`vote_at`、`result_at`、`created_at`、`updated_at`
- `ct_players`：`room_code` + `username` 唯一、`display_name`、`joined_at`、`die1`、`die2`、`peek_target`、`vote`

阶段不存：只存 `started_at` 和各段时长，读的时候用服务器时间算。`vote_at`（房主提前投票）和 `result_at`（最后一票）只会把边界往前挪。没有后台定时任务，也没有读时写入。

只算一次的写入都是带条件的 `UPDATE`：开始（`status='lobby' AND round=:r` 且人数没变）、偷看 / 投票 / 选同伙（`IS NULL`）、最后一票写 `result_at`（子查询「没有空票」）、加入（`INSERT … SELECT`，房间还在等人且不满 8 人）。重复请求返回第一次的结果。随机数用 `random.SystemRandom`。建新房间时清掉一天没动的房间。

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/rooms` | 建房间，建的人是房主 |
| POST | `/rooms/<code>/join` | 加入；开始后 409 `GAME_STARTED`，满了 409 `ROOM_FULL`；已在房间里则直接返回 |
| GET | `/rooms/<code>` | 当前状态。不在房间里的人只看得到名单 |
| POST | `/rooms/<code>/start` | 房主；`{discuss_seconds?}`（60–600）。不足 4 人 400 `NEED_PLAYERS` |
| POST | `/rooms/<code>/night` | `{hour, target}`：这个钟头点了哪一格。只有能偷看的人，点的那格才算偷看 |
| POST | `/rooms/<code>/pick` | `{targets: [...]}`：只有小偷的选择算数 |
| POST | `/rooms/<code>/vote-now` | 房主在讨论时提前开始投票 |
| POST | `/rooms/<code>/vote` | `{target}`；投自己 400 `NO_SELF_VOTE` |
| POST | `/rooms/<code>/again` | 房主在结果页：回到等人页，回合数加一 |
| POST | `/rooms/<code>/leave` | 只在等人时；开始后 409 `CANNOT_LEAVE` |

失败是 `{ok:false, code, error}`，`code` 有：`ROOM_NOT_FOUND` 404、`NOT_IN_ROOM` 403、`HOST_ONLY` 403、`WRONG_PHASE` 409、`BAD_TARGET` 400、`BAD_REQUEST` 400，以及上面几个。前端按 `games.cheeseThief.err.<code>` 翻译。

`me` 字段按阶段给：`role` → 身份和骰子；`night` → 睡着只有 `awake:false`，醒着有同醒的人、奶酪状态、谁拿的、能不能看、看到了什么；`pick` → 要不要选、候选、已选；`recheck` → 现在的身份和你知道的人；之后是自己的小抄和自己的票。别人的身份、骰子、同伙、谁拿了奶酪在 `result` 之前不出现在任何人的响应里。

## 前端

| 文件 | 内容 |
|---|---|
| `frontend/src/pages/CheeseThief.jsx` / `.css` | 页面：取状态、校时、各阶段面板、夜里和选同伙的格子、声音、屏幕常亮 |
| `frontend/src/components/cheese/KitchenScene.jsx` | 厨房：一张 SVG，按白天的颜色画，夜色是一层罩在上面的蒙版（窗玻璃镂空）；月亮按钟点走，天亮换天色 |
| `frontend/src/components/cheese/MouseArt.jsx` | 八种毛色、八种配件的小老鼠（睡着的全身、头像）、羊、骰子、奶酪 |
| `frontend/src/lib/cheeseThief.js` | 算术：取状态的间隔、校时、倒计时、画面该显示什么、点几格、链接 |
| `frontend/src/lib/cheeseSound.js` | 铃声（Web Audio）和朗读（`speechSynthesis`） |

- 等人、讨论、结果每 3 秒取一次状态，其余每 1 秒。倒计时用服务器时间：取往返最短的那次响应算偏差。
- 夜里申请屏幕常亮（Wake Lock）；浏览器不支持就提示别锁屏。
- 「复制链接」是 `/fun/cheese-thief?room=<码>`。没登录的人被带去登录，登录后回到这个房间并自动加入。
- 动画：罩子盖上 / 揭开、奶酪被叼走、翻牌、天亮。系统开了「减少动态效果」时都换成淡入淡出。

## 测试

- `tests/test_cheese_thief.py`：71 项。时间表、发牌、4–8 人每种同伙规则、奶酪哪个钟头消失、偷看的全部限制、并列、弃票、每个阶段每种身份不泄密、并发（两人同时投最后一票、房主连点开始、连看两个人、加入和开始抢跑）、每条路由未登录 401、HTTP 走完一局。
- `scripts/ct_simulate.py [N]`：4、5、6、7、8 人各 N 局（默认 200）走到结果，输赢和脚本里另写的一套判定对比。pytest 里同一段只跑每种 25 局（`CT_SIM_GAMES` 可调），因为 1000 局要两分多钟。
- `frontend/src/lib/__tests__/cheeseThief.test.js`：8 项，在 `npm test` 清单里。
- `frontend/tests/cheese-thief-live.mjs`：真账号、真浏览器走一局（只接受本地地址），每个阶段截图，做上面的两屏比较。

证据：`Doc/fix-shots/20261224-cheese-thief/`。设计说明：`Doc/plans/2026-12-24-cheese-thief-design.md`。
