# 留言板：电脑端两列

日期：2026-12-24。提出人：Horizon。

## 需求确认

1. 电脑端留言卡片排成两列。预期：1440 宽时两列等宽，最新两条在第一行。验证：浏览器检查量两列的位置和宽度。
2. 手机保持一列。预期：390 宽时顺序和接口返回的一致。验证：同上。
3. 发言框在上面，占满正文宽度（Horizon 2026-12-24 在两种排法里选的）。
4. 每页 6 条（同时选定）。预期：接口 `per_page` 为 6，手机也是 6。验证：后端测试。
5. 中英文、浅色深色下都没有横向溢出和控制台报错。

位置：`/feedback` 页，发言框下方的留言列表。没有新控件。

## 复用检查

- 页面外壳、标题用 PR 50 的 `page-shell` / `PageHead`，只把 `--page-body-max` 调到 1080 px。
- 卡片、回复、调色板、翻页都是原来的，不新写。
- 没有现成的「按容器宽度分列」的 hook，新写一个只在本页用的 `useColumns`，数字逻辑放在 `frontend/src/lib/boardColumns.js`。

## 接口契约

`GET /api/feedback/messages?page=N`，字段不变：`{ok, messages, total, page, per_page, colors, can_color, anon_left}`。`per_page` 由 5 变 6。新前端用返回的 `per_page` 算页数，配旧后端（每页 5 条）不会算错。旧前端写死每页 5 条，配新后端会多算页数：共 6 条时多出一个空的第 2 页。只影响发布时还开着没刷新的页面，不会漏留言，刷新即可。

## 做法

- 两列用两个独立的纵向栈，卡片按下标奇偶分发。不用 CSS 多栏（顺序变成先竖后横，弹出层会被截断），也不用等高网格（短卡片下面会留空）。
- 列数由列表自身宽度决定（`ResizeObserver`），阈值 720 px。
- 电脑端 DOM 顺序是左列再右列，键盘焦点先走完左列。手机端 DOM 顺序就是接口顺序。

## 风险

- 改列数时卡片会重新挂载：展开的回复状态存在页面上，不丢。
- 每页条数改动影响发帖后本地插入的截断长度：已用 `perPage`。

## QA 步骤

1. `cd frontend && node tests/board-columns-check.mjs`，预期 8 组加两项附加检查全过。
2. `node tests/board-anon-check.mjs`，预期 8 组全过。
3. `npm test`、`npm run build`。
4. `PYTHONUTF8=1 python -m pytest tests/test_board_anonymous.py tests/test_feedback_badges.py -q`。

## 分工

前端一页加一处后端常量，一个开发会话完成；评审由另一个会话做。
