# 邀请码延长有效期

日期：2026-12-25 · 分支 `claude/invite-code-extend-c4dbc5`（从 `origin/main` `0fe9d87` 起）· 作者模型 Opus 5.6

Horizon 原话：「我现在 Horizon 我这个邀请码的话，我没有办法去把它 extend，就是比如说把它延长。」

## 需求和验收

| # | 要求 | 来源 | 怎么验 |
|---|---|---|---|
| R1 | 每个邀请码有延长入口，能改到期日期 | Horizon | 浏览器检查 |
| R2 | 只有 `horizon` 账号能用，`admin` 也不行 | Horizon | 后端测试：401 / 403 |
| R3 | 过期的码能续上，续完能注册 | 默认做法 | 后端测试：真的走一遍 `/signup` |
| R4 | 一键加 30 天，也能自选日期，保存前看清最终日期 | 默认做法 | 浏览器检查 |
| R5 | 不能早于生效日期；算到当天 23:59:59（UTC），和新建一致 | 默认做法 | 后端测试 |
| R6 | 只改截止日期，其他字段不变 | 默认做法 | 后端测试比较整行 |

## 设计

- `PATCH /api/auth/invite-codes/<id>`，`{valid_to}`。一条带条件的 UPDATE，读写之间码被删掉时返回 404。
- 权限沿用另外三个接口的判断（用户名是 `horizon`，不是角色）。
- 加 30 天：没过期从现在的截止日期算，已过期从今天算。否则过期 60 天的码加 30 天还是过期。
- 重复点「加 30 天」不累加，要更久就自己选日期。
- 允许选得比现在早（提前结束）或已经过去的日期，弹窗里写明后果，不拦。
- `valid_to` 是 NOT NULL，没有「永久有效」的码，不用处理。
- 位置：邀请码表格每行右侧，删除按钮旁；弹窗默认关闭。
- 数据库：不改表、不加索引、不迁移。

## 复用

`Modal`、`errText` + `errors.<code>`、`_account_error`、`_text_field`、`smoke-lib.mjs`。页面里原来的 `todayStr` / `plusDaysStr` 和状态判断移到 `lib/inviteDates.js`，新建和延长共用。没有归档文件。

## QA 步骤

1. `python -m pytest tests/test_invite_extend.py -q`
2. `cd frontend && npm test && npm run build`
3. `node tests/invite-extend-check.mjs`（390 / 1440 × 中英，另加 390 深色）
