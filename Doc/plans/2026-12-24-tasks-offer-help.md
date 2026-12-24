# 任务板「我能帮忙」（2026-12-24）

## 需求

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 任务分两种：`request`（找人帮我）、`offer`（我能帮忙） | 已有的行全部读成 `request` | `tests/test_tasks_kind.py` 迁移测试 |
| R2 | 发布时选类型，默认「找人帮我」 | 选「我能帮忙」后标题、提示、示例都换掉；金额变成「收费」，可留空，0 = 免费／可议，不弹确认框 | `frontend/tests/tasks-kind-check.mjs`，en/zh × 390/1440 |
| R3 | 列表能分清并筛选 | 每张卡左上角有文字标签；筛选「全部／找人帮我／我能帮忙」，可与分类、搜索叠加 | 同上 |
| R4 | 直接联系发布人 | 别人的卡片有「发消息」，打开私信并填好一句草稿；自己的卡片没有；访客弹出注册提示 | 同上 |
| R5 | 「我能帮忙」有自己的生命周期 | 见下文；原有流程不变 | `tests/test_tasks_kind.py` |
| R6 | 接口带 `kind` | 见接口契约 | `tests/test_tasks_kind.py` |

不做：编辑时改类型；卡片详情页（现在就没有）；页面外壳（另一个会话在改）。

## 生命周期

- 找人帮我（不变）：`open` → `in_progress` → `completed`，由发布人操作。现有代码里没有「别人接单」这一步，`claimed_by` 没有写入方。
- 我能帮忙：`open` ⇄ `closed`，由发布人关闭或重新开放。它是长期服务，不会因为一个人联系就消失，也不进入 `in_progress`／`completed`，所以不会计入 `/stats` 的 `total_paid`。
- `closed` 是 `status` 列的新取值，不改表结构。关闭后不在浏览列表里，只在「我的任务」里。
- 「有效至」日期只用来显示，到期不自动关闭，和「截止日期」现在的行为一致。

## 复用审计

- 卡片标签用 `index.css` 的 `.badge-pill--info`／`--interest`；筛选按钮用本页分类筛选同样的按钮样式；表单里的类型选择用 `.filter-opt`；「发消息」用 Market 的 `.market-card__btn--reach`。没有新增 CSS，没有新组件。
- 私信跳转用 Market／Wanted 同一套 `navigate('/friends', { state: { openChat, initialMessage } })`；访客提示用 `requireAuth`。
- 筛选状态沿用本页现有做法：存在组件状态里，切换标签时清空，刷新后不保留。
- 迁移写法沿用 `market_db._migrate_memo_repeat`，但先只读查一次列；缺列时才 `BEGIN IMMEDIATE`、再查一次、再加。正常启动不拿写锁。

## 接口契约

```
GET  /api/market/tasks/?kind=request|offer   可选，可与 category、search 叠加；空值 = 不筛选
POST /api/market/tasks/                      body 多一个可选的 kind，不传 = request
POST /api/market/tasks/<id>/close            我能帮忙：open -> closed，仅发布人
POST /api/market/tasks/<id>/reopen           我能帮忙：closed -> open，仅发布人
```

- `kind` 不是这两个值：400 `{"ok": false, "code": "BAD_KIND", "error": "Invalid kind. Must be one of: request, offer"}`。
- 状态或类型不符、不是发布人：404。`/close`、`/reopen` 带 `TASK_NOT_FOUND`；`/in-progress`、`/complete` 沿用原来没有错误码的写法。
- 创建和编辑共用的检查，都是 400：`AMOUNT_INVALID`（必须是 0 到 100000 的有限数字）、`TITLE_TOO_LONG`（200）、`DESCRIPTION_TOO_LONG`（5000）、`LOCATION_TOO_LONG`（200）、`BAD_DUE_DATE`（超过 50 个字符）、`INVALID_JSON`（请求体不是 JSON 对象）。有上限的带 `params.max`。
- `/in-progress`、`/complete` 只接受 `request`。`PUT` 忽略 `kind`。
- 所有任务返回体都带 `kind`；`/stats` 多一个 `closed`。

```json
{
  "id": "6d0c…", "kind": "offer", "status": "open",
  "poster_username": "mia", "poster_display": "Mia Chen", "poster_avatar": null,
  "title": "接机送机", "description": "周末和晚上都可以", "category": "airport",
  "bounty": 0, "location": "STL Airport", "due_date": "", "claimed_by": null,
  "created_at": "2026-12-24T18:00:00", "updated_at": "2026-12-24T18:00:00"
}
```

`bounty` 对 `offer` 表示收费，0 = 免费／可议。

## 数据库影响

- 只动 `tasks` 一张表，只加一列：`ALTER TABLE tasks ADD COLUMN kind VARCHAR(20) NOT NULL DEFAULT 'request'`。SQLite 由默认值补上已有行，不重建表、不改写行。
- 旧的 `_migrate_task_columns` 从来没有生效：它把普通字符串传给 `Session.execute`，SQLAlchemy 2.x 抛 `ArgumentError`（在 2.1.10 上实测），又被 `except: pass` 吞掉。现在改成先查列再加，失败会抛出，整个迁移在一个事务里回滚。原来列出的 `location`、`claimed_by` 也一起按这个办法处理，已有就跳过。
- 不加索引。列表查询是 `status='open' [AND kind=?] ORDER BY created_at DESC`，加列前后的查询计划相同（全表扫描加临时排序）。`kind` 只有两个值，单独建索引用处不大。5000 行（1000 行 open）的临时库上查询约 39 ms。页面自己一次取全部再在前端筛选，`?kind=` 给其他调用方用。表到上万行时应考虑 `(status, created_at)` 索引，与本次改动无关。
- 隐私：`kind` 不含个人信息，可见范围和任务本身一致。
- 上线前：先备份 `market.db`。回滚：退回旧代码即可，列留着；旧代码插入时不写 `kind`，默认值补 `request`（有测试）。旧代码会把「我能帮忙」当普通任务显示。
