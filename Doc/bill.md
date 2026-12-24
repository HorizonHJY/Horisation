# 分账（Bill Split）

页面 `/bill-split`，接口 `/api/bill/*`。一个账本记录一群人的共同开销，用 6 位码或链接分享。旅行计划的费用页用同一套账本数据和记账组件。

## 页面

打开一个账本后有三个标签：

- **成员**：能打开账本的账号，和参与分摊的人。可以手动填名字，也可以从好友里选。
- **账单**：按类别和按付款人的图表、总计、账单列表；在这里记账、改账、删账。
- **结算**：每个人的余额，以及谁该付给谁。付款人标记「已付」，收款人确认；全部确认后创建者可以关闭账本，关闭后不能再改账。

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
| `Backend/Controller/bill_controller.py`、`bill_db.py` | 接口、数据表和结算计算 |

## 测试

- 前端单元测试（`npm test`）：`billGroups.test.js`、`expenseDateGroups.test.js`。
- 浏览器检查，接口是模拟的：`frontend/tests/bill-groups-check.mjs`、`frontend/tests/bill-friend-picker-check.mjs`。
- 后端：`tests/test_travel_bill.py`、`tests/test_bill_friends.py`。

计划：[按月折叠和筛选](plans/2026-12-24-bill-month-groups.md)、[从好友添加成员](plans/2026-12-23-bill-friend-picker.md)。
