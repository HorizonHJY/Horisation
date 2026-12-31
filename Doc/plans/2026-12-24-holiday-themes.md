# 节日主题：圣诞、春节（2026-12-24）

## 需求确认

Horizon（2026-12-24）：到了节日自动带装饰，过完自动恢复。做成一份配置加一处判断，以后加一个节日只加一组日期和一套装饰。只动侧边栏、顶栏、登录页，主体内容区不动，不做用户可见的开关。分两个 PR：先圣诞（12 月 21 日到 27 日），再春节（除夕到初六）。

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 按日期自动出现和消失 | 按 America/Chicago 的日历日判断，首尾两天都算 | `src/holiday/__tests__/active.test.js`：12-21 00:00 和 12-27 23:59（芝加哥）两个边界 |
| R2 | 一份配置加一处判断 | `holiday/config.js` 一张表；`holiday/active.js` 一个判断函数；加节日不改这两处以外的逻辑 | 春节 PR 只加一条配置和一个装饰目录 |
| R3 | 不在节日时页面和现在一样，也不加载装饰资源 | 没有装饰节点；浏览器不请求节日的 JS 和 CSS | `tests/holiday-ui-check.mjs`：`none` 状态下节点数为 0、节日资源请求数为 0 |
| R4 | 只动三处 | 顶栏、侧边栏、登录页各一个挂载点 | 改动文件只有 `Topbar.jsx`、`Sidebar.jsx`、`Login.jsx` 和 `src/holiday/` |
| R5 | 顶栏雪橇（圣诞重点） | 圣诞老人坐雪橇在左，缰绳往右连到鹿，朝右；停在顶栏左侧空白，跑一趟歇一会儿 | 截图和 GIF |
| R6 | 雪橇不压按钮 | 跑动范围是菜单按钮和右侧控件之间的空白，超出部分被裁掉；装饰层不接收点击、`aria-hidden` | 同一脚本：跑道左右边界不越过菜单按钮和右侧控件；顶栏每个控件的中心点最上层仍是它自己 |
| R7 | 减少动态效果 | 系统开了「减少动态效果」时停在原地，彩灯不闪 | 同一脚本：7 秒内没有正在运行的动画 |
| R8 | 手机 | 按空白宽度缩小，只留一头鹿；空白不够时不画 | `src/holiday/__tests__/fit.test.js`；390 截图 |
| R9 | 圣诞其他装饰 | 顶栏一串细彩灯；侧边栏底部一点积雪；登录页一棵小圣诞树 | 截图 |
| R10 | 预览入口 | 地址栏加 `?holiday=christmas` 强制显示，`?holiday=none` 强制不显示，其他值清除；只对当前标签页有效 | `active.test.js` |
| R11 | 明暗、中英文、390 和 1440 | 都正常，无横向溢出 | 同一脚本 23 项 |
| R12 | 春节（PR 2） | 三处换成红色调；顶栏两个灯笼；登录页一个福字；日期按年份写进配置表 | PR 2 的截图和同一脚本 |
| R13 | 春节顶栏舞狮（Horizon 2026-12-24 补充） | 舞狮和灯笼都要。舞狮踩着一排高低不一的梅花桩一个个跳过去，带一点小动作，后面跟着一小串鞭炮；顶栏空白两端各挂一串鞭炮，一直在炸 | `src/holiday/__tests__/layout.test.js`；截图和 GIF |

不做：后端、数据库、用户开关、`release.json` 和版本号、主体内容区。

## 做法

- `frontend/src/holiday/config.js`：节日表。每条有 `id`、日期（`yearly: ['12-21','12-27']` 或 `dates: {2027: ['2027-02-05','2027-02-11']}`）和 `load`（动态 `import()` 装饰模块）。
- `frontend/src/holiday/active.js`：唯一的判断。纯函数，没有 React，`node --test` 直接跑。
- `frontend/src/holiday/HolidayDecor.jsx`：`<HolidayDecor slot="topbar|sidebar|login" />`。平日返回 `null`；节日才调用 `load`，所以装饰的 JS 和 CSS 是单独的包，平日不下载。
- `frontend/src/holiday/christmas/`：圣诞的画和样式。装饰模块导出 `topbar`、`sidebar`、`login` 三个组件中的任意几个。
- 顶栏雪橇：`HolidayDecor` 放在原来撑开空白的位置，自己占满空白并裁剪，所以不会画到按钮上。位移只用 `transform`。
- 预览参数存在 `sessionStorage`，因为站内第一次跳转会丢掉地址栏参数。

## 复用审计

- 芝加哥日期：站内已有 `lib/greeting.js` 的 `chicagoHour`（只取小时）。这里要的是日历日，新写 `chicagoDay`，放在 `active.js`。
- 浏览器检查：复用 `tests/smoke-lib.mjs` 的假接口、假 socket 和启动方式。
- 依赖：不新增。插画是手写 SVG。

## 和仓库规矩不一致的地方

1. `Doc/dev_workflow.md` 写「样式进 `index.css`」。节日样式放在 `holiday/christmas/christmas.css`，由装饰模块引入。原因：放进 `index.css` 平日也会下载，违反 R3。站内已有 `Farm.css`、`Places.css` 这类跟随页面的样式文件。
2. `Doc/dev_workflow.md` 的收尾流程是 bump `release.json` 后 push `main`。本次按 Horizon 的要求：不动版本号，只开 PR，不合并。

## 风险

- 春节日期每年不同，配置表里没写的年份不会显示。每年要补一行。
- 圣诞只显示到 12 月 27 日，PR 合并晚了当年就看不到；可以用 `?holiday=christmas` 预览。

## 进度

- PR 1 圣诞：见 `Doc/log.md` 2026-12-24 条目。
- PR 2 春节：见 `Doc/log.md` 2026-12-24 条目。日期已核对：2027 年春节是 2 月 6 日，除夕 2 月 5 日，初六 2 月 11 日。梅花桩这个细节来自另一个会话的转述；「舞狮和灯笼都要」「两边鞭炮一直炸」是 Horizon 的原话。
- 2026-12-30 舞狮改成单向循环（Horizon 当天提出）：梅花桩从头铺到尾，狮子从最左跳到最右，跳出画面后立刻从最左边的桩接上，不再转身往回跳，也不再停下来休息。
