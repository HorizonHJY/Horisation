# 任务板「我能帮忙」评审记录（2026-12-24）

评审对象是 `0cdbcd2`。后续修复提交没有再单独评审。

- 代码评审（Fable 5.2，独立）：**SHIP**，无 P1。
- 数据库审查（Fable 5.2，独立）：**SHIP**，无 P1。

## 代码 P2

后续提交已修：

1. `/close`、`/reopen` 的 404 没有错误码：现在是 `TASK_NOT_FOUND`，中英文都有；按钮加了防重复点击，列表刷新完才接受下一次。
2. 金额和文字没有上限，请求体不是对象时报 500：创建和编辑共用同一套检查。金额必须是 0 到 100000 的有限数字（`AMOUNT_INVALID`）；标题 200、描述 5000、地点 200（`*_TOO_LONG`），日期 50（`BAD_DUE_DATE`）；请求体不是 JSON 对象返回 `INVALID_JSON`。以前存进 `Infinity` 会让所有人的任务列表变成无效 JSON。
3. 触屏上筛选按钮不足 44px：类型和分类两排都加到 `--tap-min`，鼠标设备不变。
4. 切回页面时的刷新用的是旧的登录状态：改成读当前状态。

记录，未改：

- 任务路由里其他的错误（必填、分类、`/in-progress`、`/complete`、编辑和删除的 404）仍然没有错误码。
- 后端先更新、浏览器还是旧前端时，「我能帮忙」会显示成普通任务，发布人点「开始」会得到 404。刷新页面即可。

## 数据库 P2

- 每次启动都拿写锁：已修。先只读检查，缺列时才 `BEGIN IMMEDIATE` 并再查一次。测试断言正常启动不发 `BEGIN IMMEDIATE` 和 `ALTER`。
- 回滚期间，旧代码可以把「我能帮忙」改成 `in_progress` 或 `completed`。再升级后这样的行只能删除。用下面的语句检查：
  `SELECT id FROM tasks WHERE kind='offer' AND status NOT IN ('open','closed')`
- 建表分支没有加锁：原有问题，未改。
- `Doc/server.md`（4 个 worker）和 `Doc/ai_service.md`（1 个 worker）对 gunicorn 的说法不一致：未改。

## 部署

1. 先备份：`sqlite3 _data/market.db ".backup '_data/market-before-tasks-kind.db'"`
2. 前端和后端一起发。
3. 启动后确认 `PRAGMA table_info(tasks)` 有 13 列，其中有 `kind`。
4. 顺便查有没有以前存进去的异常金额：`SELECT id, bounty FROM tasks WHERE bounty < 0 OR bounty > 100000`。新检查只管写入，不会清理旧数据。

## 验证的局限

- 评审没有重跑浏览器检查，只有作者跑过。
- 没有用生产数据库的快照验证。
- 评审在本机用 Python 3.13，生产是 3.11；作者的 pytest 用的是 3.11.16。
- 没有真机验证。
