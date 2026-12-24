# 手机底部「液态玻璃」切换条 + 拆分「社区」（2026-12-24）

来源：Horizon 2026-12-24 的书面需求（三部分：拆分分组、底部切换条、验收）。需求写得完整，按原文执行，没有再提问；下面「自行决定」里列出原文没写、由开发定的几处，请 Horizon 看 PR 时一并确认。

范围：只改前端的显示和分类。页面组件、路由、后端、`release.json` 都不动。

## 需求确认

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 「社区」拆成「交易」「社交」 | 交易：集市、任务、房源、换汇；社交：留言板、好友、群组、好去处；找乐子、聚会小游戏、实用小工具不变；中英文都有 | `navDock.test.js`；浏览器检查里的菜单断言和 `menu-390-*.png` |
| R2 | 换汇、好去处只在菜单里 | 两页不在切换条上 | `navDock.test.js` |
| R3 | 切换条只在手机宽度出现 | 390 有，1440 没有 | 浏览器检查「no bar on a desktop」 |
| R4 | 进到分组页面，底部浮一条，放该组 3 个主要功能，点一下切换，当前页高亮 | 五组各自的 3 个页面按约定顺序；点击后地址变化、高亮跟着走 | 浏览器检查「bar pages」「tap」 |
| R5 | 每组最多 3 个 | 超过 3 个时只取前 3 个 | `navDock.test.js` |
| R6 | 没有权限的不显示，规则同侧边栏；不到 2 个就不显示 | user 的小游戏 2 个、小工具 2 个；访客在留言板没有切换条 | `navDock.test.js`、浏览器检查「role」「guest」 |
| R7 | 玻璃质感：背景模糊、边缘高光、柔和阴影、选中项滑动过渡，深浅色都好看 | 见 `Doc/navigation.md`「玻璃的做法」 | 截图 + 动图，人看 |
| R8 | 不支持模糊、减少透明度、减少动态效果时有替代样式 | 实色底；不回弹 | `glassDock.test.js` 样式断言；浏览器检查「fallback」 |
| R9 | 避开底部安全区、聊天输入框、键盘、批量操作条；页面底部留空，不挡内容 | 见 `Doc/navigation.md`「什么时候让开」「给内容留位置」 | 浏览器检查「steps aside」「last block clear of the bar」 |
| R10 | 前端测试和 build 全过，补分组和切换条的测试 | `npm test`、`npm run build` 通过 | 命令输出 |
| R11 | 截图：390、1440 × 深色、浅色，每组一张；一段切换动图 | 20 张 + 1 个 GIF，在 `Doc/fix-shots/20261224-glass-dock/` | 文件存在 |
| R12 | 只开一个 PR，写中英文用户可见更新；不合并、不发版、不改 `release.json` | PR 开着 | PR 页面 |

## 自行决定（原文没写）

1. 英文组名用 Trade、Social。
2. 在分组里但不在切换条上的页面（换汇、好去处、宠物、农场）：切换条照常显示，不高亮。理由：原文是「进到某个分组的页面时」。
3. 切换条上三个名字用短名：五子棋／Gomoku、旅行／Travel、Undercover（中文仍是「谁是卧底」）。菜单里的名字不变。
4. 好友、集市的红色数字在切换条上也显示，数字来源和侧边栏相同。
5. 群组房间里有聊天输入框，所以在群组房间内切换条让开；群组列表页照常显示。
6. 任何文本框获得焦点时切换条都让开（不只是聊天）。
7. 底部提示条上移到切换条上方，避免互相盖住。
8. 以前折叠过「社区」的人，两个新组都保持折叠。

## 复用审计

- 地图：`nav.js` 的 `NAV_SECTIONS`，加 `dock`、`dockLabel` 两个字段，不另建一份切换条配置。
- 权限：把 `Sidebar.jsx` 里的 `allowed` 提成 `lib/navDock.js` 的 `navAllowed`，侧边栏和切换条共用。
- 文案：复用 `nav.*`；新增 `nav.trade`、`nav.social`、`nav.dock.*`、`shell.dock`；删掉 `nav.community`。
- 红色数字：`useNotifications()` 的 `badgeTotal`、`marketNew`，和侧边栏同源。
- 图标：`nav.js` 里已有的 Lucide 图标。
- 测试写法：`filterSheet.test.js` 的 `ssrLoadModule` 渲染；`smoke-lib.mjs` 的模拟接口和浏览器启动。
- 没有新增依赖。

## 文件

| 文件 | 改动 |
|---|---|
| `frontend/src/nav.js` | 拆组；`dock`、`dockLabel` |
| `frontend/src/lib/navDock.js`（新） | `navAllowed`、`sectionFor`、`dockFor` |
| `frontend/src/components/GlassDock.jsx`、`GlassDock.css`（新） | 切换条 |
| `frontend/src/components/Layout.jsx` | 渲染切换条；电脑端不渲染，抽屉打开时让开（评审后由「不渲染」改成「让开」） |
| `frontend/src/components/Sidebar.jsx` | 改用 `navAllowed`；折叠状态迁移 |
| `frontend/src/index.css` | `--dock-*` 变量，浅色、深色各一套 |
| `frontend/src/i18n/en.js`、`zh.js` | 文案 |
| `frontend/src/lib/__tests__/navDock.test.js`、`components/__tests__/glassDock.test.js`（新）、`package.json` | 单元测试并加入 `npm test` |
| `frontend/tests/glass-dock-check.mjs`（新）、`nav-profile-check.mjs` | 浏览器检查；旧检查里的组名 |
| `Doc/navigation.md`（新）、`Doc/log.md`、`CLAUDE.md`、`README.md`、`Doc/project_intro.md` | 文档 |

共享文件（`nav.js`、`i18n/*.js`、`index.css`、`Layout.jsx`、`Sidebar.jsx`）由本分支一个作者改。别的会话在改农场和发版；本分支不碰 `pages/`、`components/farm/`、`release.json`。

## 风险

- iPhone PWA 的安全区、键盘、模糊只能真机确认。按项目验收档案，发版前需要一次真机检查。
- 用 `MutationObserver` 找占用底部的元素，回调合并到每帧一次；聊天页变动多，但只做一次 `querySelector`。
- 切换条盖在内容上方 64px。靠页面末尾留白和「让开」规则保证不挡操作；固定在底部的新元素要加进 `DOCK_OBSTACLES`。

## QA 步骤

```sh
cd frontend
npm test
npm run build
PLAYWRIGHT_MODULE=<playwright-core/index.mjs> CHROME_PATH=<chrome> \
SHOT_DIR=../Doc/fix-shots/20261224-glass-dock FRAMES_DIR=<临时目录> VERBOSE=1 \
node tests/glass-dock-check.mjs
PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/route-smoke.mjs
PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/interaction-smoke.mjs
```

预期：全部通过；截图逐张过 `Horizon_agent/agents/lessons/frontend.md` 的样稿关卡。

## 评审安排

作者：Fable 5.2。代码评审：Opus（WORKFLOW：Fable 写的由 Opus 审）；前端审查：Sonnet，跑 token-lint。结论和 P2 记在 `Doc/fix-shots/20261224-glass-dock/verification.md`。
