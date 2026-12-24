# 账单成员好友选择器（2026-12-23）

## 需求

在账单「成员」标签里，除了现有的手输姓名，再给一个好友选择器：从我的好友列表里挑一个人加进账单，
同时把这个账号写进 `bill_members`，让对方能在自己的账单列表里看到并打开这个账本。

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 成员标签里能拉开好友列表 | 点「从好友添加」展开我的好友，显示 `display_name`，空名回落 `common.member`，任何位置都不显示 username | `frontend/tests/bill-friend-picker-check.mjs`：en/zh × 390/1440，断言弹出列表里不含 username |
| R2 | 选中一个好友后可加入 | 选中态高亮，「添加」按钮可用，提交后参与者里出现对方的显示名 | 同一脚本：选中 → 提交 → 参与者 chip 出现 |
| R3 | 手输姓名的老路径不变 | 输入框、Enter、添加按钮行为不变 | 同一脚本 + 现有 `tests/test_travel_bill.py` 不回归 |
| R4 | 后端只认我的好友 | 非好友 / 不存在的账号 400，不写任何行 | `tests/test_bill_friends.py` |
| R5 | 加入的好友能访问账本 | `bill_members` 多一行，对方 `/api/bill/my` 能看到这个账单 | 同上 |
| R6 | 幂等 | 同一好友点两次只有一个参与者、一行 member | 同上 |
| R7 | 关账后拒绝 | 账簿 `closed_at` 非空时返回 409 | 同上 |
| R8 | 账单载荷不泄露 username 到参与者 | 参与者名来自 `display_name`；`display_name` 为空时回落中性标签 `Member`，任何情况下都不写 username | 同上 |

不做：批量添加、把好友加进出行计划（`travel_controller` 已有自己的那条路径）、
移除成员时同步撤销 `bill_members`、好友搜索框。

## 复用审计

- 后端好友判定复用 `market_db.are_friends` / `db_get_user`，与 `travel_controller.add_plan_participant`
  同一套判定，不新写好友逻辑。
- 参与者与成员落库复用 `bill_db.add_participant` / `bill_db.add_bill_member`，两者本来就幂等。
- 前端好友列表复用 `GET /api/friends/list`（`Groups.jsx` 的邀请弹窗同源），显示名回落复用 `common.member`。
- 不新增依赖。

## 接口契约

```
POST /api/bill/bills/<bill_id>/participants/friend
Body: {"username": "bob"}

200 {"ok": true, "bill": {...}, "participant": "Bob Smith"}
400 {"ok": false, "error": "Not in your friends."}      // 非好友 / 账号不存在 / username 为空
404 {"ok": false, "error": "Bill not found."}
409 {"ok": false, "error": "Ledger is closed."}
```

- username 只从 JSON body 读，不进 URL 路径段，也不用来拼任何路径。
- 参与者名只按 `display_name` 取；为空时回落 `bill_controller.PARTICIPANT_FALLBACK_NAME`（`'Member'`，对齐前端
  `common.member` 与 `farm_db` 既有回落），**不回落 username**：账本对账单上的所有人可见，username 是登录名不是标签。
  后端存的是一个固定字符串，不随添加者的语言翻译，否则同一行参与者名会取决于谁添加的。
  已知取舍：两个都没填显示名的好友会落在同一行参与者上、共用一个余额；`bill_members` 仍是两行，
  任一方填上显示名即可分开。
- 幂等：`add_participant` 按名字去重，`add_bill_member` 有 `UNIQUE(bill_id, username)`。

## 文件计划

| 文件 | 改动 |
|---|---|
| `Backend/Controller/bill_controller.py` | 新增 `add_friend_participant` 路由 |
| `frontend/src/pages/BillSplit.jsx` | `ParticipantsPanel` 增加好友选择器 |
| `frontend/src/index.css` | `.bill-friend-*` 选择器样式 |
| `frontend/src/i18n/en.js` / `zh.js` | `bill.members.friend*` 文案 |
| `tests/test_bill_friends.py` | 新增后端测试（R4–R8） |
| `frontend/tests/bill-friend-picker-check.mjs` | 新增浏览器检查（R1–R3） |

## 验收

- `python -m pytest tests/test_bill_friends.py tests/test_travel_bill.py -q`
- `cd frontend && npm test && npm run build`
- `node tests/bill-friend-picker-check.mjs`（390/1440 截图：列表展开、选中）
