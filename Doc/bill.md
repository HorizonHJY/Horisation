# 分账（Bill Split）

页面 `/bill-split`，接口 `/api/bill/*`。一个账本记录一群人的共同开销，用 6 位码或链接分享。旅行计划的费用页用同一套账本数据和记账组件。

## 页面

打开一个账本后有三个标签：

- **成员**：能打开账本的账号，和参与分摊的人。创建者默认就在里面。可以手动填名字，也可以从好友里一次选几个，或者发邀请让好友自己加入。
- **账单**：按类别和按付款人的图表、总计、账单列表；在这里记账、改账、删账。
- **结算**：每个人的余额，以及谁该付给谁。付款人标记「已付」，收款人确认；全部确认后创建者可以关闭账本，关闭后不能再改账。

## 成员规则

- **创建者默认参与分摊**：新建账本时写入一行，关联账号。旧账本在启动时补上，只插入，不改账单和结算。
- **同名访客不合并**：账本里已有和创建者同名的手写访客时，访客和他的账都不动，创建者以「名字 (2)」加入，成员表里写明「账单里显示为…」。旧账单里还提到、但成员已删掉的名字同样避开，否则那几笔账会重新算进结算。1.0.84 及更早的版本每次启动都会把同名访客自动关联到创建者，那时已关联的行无法区分，保持原样。
- **旅行账本不补**：它们从一开始就带创建者；没有，说明有人在旅行页把他移除了。
- **从好友添加**：一次请求加几个人。名字已属于另一个账号的人不加，页面写出是谁，其他人照常加入。手写访客和所选好友同名时，沿用原规则关联到这位好友。
- **邀请好友**：账本里的人都能发，只能发给好友，关闭后不能发。好友在私聊里收到一张卡片，写着账本名，不写金额；点「加入」就能打开账本，也进分摊名单（名字已属于账本里另一个账号时只给访问权）。之前记的账不重新分。规则和游戏房间邀请共用。
- **谁能打开页面**：入口只给 `vip` 以上（`features.js`）；拿到 `?join=` 链接或卡片的人，不论等级都能打开那个账本。

## 账单列表：按月分组和时间筛选

- 按账单自己的日期 `spentAt` 归到月份，最近的在前，每组有笔数和小计。没填日期或日期无效的放在最后一组。
- 默认只展开最近一个月。手动折叠或展开过的月份按用户的选择。
- 筛选：近 1 个月、近 3 个月、过去 1 年、全部，默认全部。按日历月往回数，起点当天算在内；目标月没有这一天时取月底（3-31 往回一个月是 2-28）。未来日期的账单始终显示；没有日期的只在「全部」里出现。
- 新记或改完一笔账，它所在的月份会展开；如果当前筛选会把它藏起来，自动回到「全部」。
- 筛选和折叠状态在切换标签时保留，换账本时重置，不写入服务器或浏览器存储。
- 旅行计划用同一个组件，按天分组，没有筛选。

## 余额规则

**总计、图表、余额和结算始终按账本里的全部账单计算。** 筛选和折叠只决定列表显示哪些行。筛选不是「全部」时，列表上方有一行说明。改这个页面时，不要把筛选后的列表传给图表或结算。

## 文件

| 文件 | 作用 |
|---|---|
| `frontend/src/pages/BillSplit.jsx` | 页面；保存筛选和折叠状态 |
| `frontend/src/components/ExpenseDateGroups.jsx` | 可折叠的分组列表，`by="month"` 或按天 |
| `frontend/src/lib/billGroups.js` | 筛选起点、是否在范围内、分组和小计 |
| `frontend/src/components/ExpenseForm.jsx`、`ExpensePie.jsx`、`SettlementList.jsx`、`MemberChips.jsx` | 记账表单、图表、结算、账号列表 |
| `frontend/src/components/InviteFriends.jsx`、`InviteCard.jsx`、`BillInviteCard.jsx` | 邀请按钮和弹窗、聊天里的卡片 |
| `Backend/Controller/chat_invites.py` | 发邀请卡片，和游戏房间共用 |
| `Backend/Controller/bill_controller.py`、`bill_db.py` | 接口、数据表和结算计算 |

## 测试

- 前端单元测试（`npm test`）：`billGroups.test.js`、`expenseDateGroups.test.js`。
- 浏览器检查，接口是模拟的：`frontend/tests/bill-groups-check.mjs`、`frontend/tests/bill-friend-picker-check.mjs`、`frontend/tests/bill-members-check.mjs`。
- 浏览器检查，真实后端：`frontend/tests/bill-invite-live.mjs`。
- 后端：`tests/test_travel_bill.py`、`tests/test_bill_friends.py`、`tests/test_bill_members_table.py`、`tests/test_bill_creator.py`、`tests/test_bill_invites.py`。

计划：[按月折叠和筛选](plans/2026-12-24-bill-month-groups.md)、[从好友添加成员](plans/2026-12-23-bill-friend-picker.md)、[创建者默认分摊和好友多选](plans/2026-12-25-bill-creator-multiselect.md)、[邀请卡片](plans/2027-01-02-bill-invite.md)。
