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
| R8 | 账单载荷不泄露 username 到参与者 | 参与者名来自 `market_db.db_display_name`（不是 `db_get_user`）；为空时回落中性标签 `Member`，任何情况下都不写 username | 同上 |
| R9 | 中性标签不合并两个人的钱 | 账本上已有一行 `Member` 且不属于本账号时，再加第二个没填显示名的好友返回 409 `PARTICIPANT_NAME_TAKEN`，不写任何行 | 同上 |

不做：批量添加、把好友加进出行计划（`travel_controller` 已有自己的那条路径）、
移除成员时同步撤销 `bill_members`、好友搜索框。

## 复用审计

- 后端好友判定复用 `market_db.are_friends` / `db_get_user`，与 `travel_controller.add_plan_participant`
  同一套判定，不新写好友逻辑。`db_get_user` 只用来判断账号是否存在：它的序列化器
  （`_user_to_dict`）把空 `display_name` 替换成 username，名字必须走 `market_db.db_display_name`
  （docstring 写明「展示路径不得继承登录名回落」），否则 `PARTICIPANT_FALLBACK_NAME` 永远不会触发。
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
409 {"ok": false, "code": "PARTICIPANT_NAME_TAKEN", "error": "That participant name is already taken. ..."}
```

- username 只从 JSON body 读，不进 URL 路径段，也不用来拼任何路径。
- 参与者名只按 `market_db.db_display_name(username)` 取（读列本身，不经 `_user_to_dict`）；为空时回落
  `bill_controller.PARTICIPANT_FALLBACK_NAME`（`'Member'`，对齐前端 `common.member` 与 `farm_db` 既有回落），
  **不回落 username**：账本对账单上的所有人可见，username 是登录名不是标签。
  后端存的是一个固定字符串，不随添加者的语言翻译，否则同一行参与者名会取决于谁添加的。
- 冲突保护（R9）：参与者按名字做键，所以两个都没填显示名的好友本会落在同一行 `Member` 上、
  共用一个余额。与其悄悄把两个人的钱合在一起，第二次添加直接 409 `PARTICIPANT_NAME_TAKEN`，
  前端提示 `bill.members.friendNameTaken`；任一方填上显示名后即可正常添加。
  判定口径：目标名等于中性标签、账本上已存在这个名字、且该账号还不是本账单的 member。
  因此「同一个人再点一次」仍然是幂等的 200（R6 不受影响）；手输过一行 `Member` 的账本也会拒绝，
  因为手输的参与者不带账号，服务端无法把它和这个好友区分开。
- 幂等：`add_participant` 按名字去重，`add_bill_member` 有 `UNIQUE(bill_id, username)`。

### 选择器列表（`GET /api/friends/list`）

`_enrich_user` 的 `display_name` 继承了同一个 username 回落，而 Friends / Profile 等页面直接渲染这个字段、
自己没有兜底，改掉会让那些行变空。因此该字段保持原样，另加一个 `display_name_raw`：库里存的原值，
没填就是 `''`。选择器读 `display_name_raw`（`?? display_name` 兼容旧前端缓存）并自己回落 `common.member`，
其他消费者不受影响。

已知遗留（本次不改）：`bill_db.bill_members()` 的 `display_name` 同样会回落 username，
但 `members` 载荷本来就带 `username`（头像与资料页链接需要），所以这里不构成新的泄露，只是标签不一致；
`bill_db.create_bill_for_plan()` 把创建者的 username 直接写成参与者，那是出行计划自己的那条路径。

## 文件计划

| 文件 | 改动 |
|---|---|
| `Backend/Controller/bill_controller.py` | 新增 `add_friend_participant` 路由 |
| `frontend/src/pages/BillSplit.jsx` | `ParticipantsPanel` 增加好友选择器 |
| `frontend/src/index.css` | `.bill-friend-*` 选择器样式 |
| `frontend/src/i18n/en.js` / `zh.js` | `bill.members.friend*` 文案 |
| `Backend/Controller/friends_controller.py` | `/list` 增加 `display_name_raw` |
| `tests/test_bill_friends.py` | 新增后端测试（R4–R9）；用真实 `user` 表与真实 accessor，不再 patch `db_get_user` |
| `frontend/tests/bill-friend-picker-check.mjs` | 新增浏览器检查（R1–R3） |

## 验收

- `python -m pytest tests/test_bill_friends.py tests/test_travel_bill.py -q`
- `cd frontend && npm test && npm run build`
- `node tests/bill-friend-picker-check.mjs`（390/1440 截图：列表展开、选中）
