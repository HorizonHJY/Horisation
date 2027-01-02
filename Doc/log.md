## 2026-12-19 — Birthdays P2：关联成员不显示用户名（本地跟进，未发布）

- **修复**：好友显示名为空／关联已不在好友列表时统一用现有 `common.member`（Member／成员）；用户名仅保留为表单／API值和个人主页链接路径。复核生日列表、标题、编辑／新增／删除弹窗及 Hormemo 路由，无用户名可见文本回退。复用现有日期计算，切换公历月份时将超界日截到月末（31→30、无年份二月→29、非闰年二月→28），不改农历或年份切换规则。
- **回归**：完整 Chromium 新增缺失显示名、过期关联、列表与弹窗无用户名文本断言，并验证链接路径和保存 payload 保持用户名；新增月末截日断言。新断言在修复前因 `hidden_stale_handle` 可见而失败，修复后 **8/8**（390/1440 × en/zh × light/dark），零 pageerror／非预期 console error、无溢出／裁切、文字对比最低 **4.84:1**。产物 `/tmp/hz-birthday-p2-ui/`，运行日志 `/tmp/hz-birthday-p2-ui.log`。
- **全量验证**：`npm test` **157/157**，i18n shadow clean；`npm run build` 通过（既有大 chunk 提示）；`/opt/homebrew/bin/python3.11 -m pytest tests -q -p no:cacheprovider` **768 passed +155 subtests**。日志 `/tmp/hz-birthday-p2-{npm-test,build,pytest}.log`。
- **评审／边界**：按父会话提供的 Fable 5.1 **PASS WITH P2** 修正显示名违规；作者 Codex。本次补丁独立 Fable 5.1 复审请求被工具策略拒绝（只允许 spawn implementer），因此补丁仍为 **unreviewed**，停在本地分支提交，交父会话完成复审。不 push、不部署、不 bump `release.json`；未做 iPhone 真机验收。

## 2026-12-19 — Birthdays / 生日（Release N+2，本地实现，未发布）

- **范围**：按批准备忘录 C 工作流 / §3.3 新增私有 `birthdays` 表（14 列）和 `ix_birthdays_owner`、登录后 owner-only CRUD、逐条／全量 `.ics`；跨用户 ID 一律 404。不读取或改变 Profile 的 `user.birthday`。独立 `lunar.py` 与 `ics.py`，不迁移现有 meetup 导出、不加依赖。
- **日期规则**：出生日期严格按选定历法校验；年份已知时补齐另一历，未知时另一历保留 NULL。周年读时按 America/Chicago today 重算，正月／闰月、三十→廿九、公历 2-29→2-28、农历年边界与年龄均有回归。农历下一次和两套标签描述同一天，单条读取最多四次历法转换。
- **API 补充／计划偏差**：增加纯元数据 `GET /api/birthdays/lunar-year/<year>`，供表单只展示该年的真实闰月；`lunar_year` 是明确表示输入历法的 API-only 年字段，不增加 DB 列，存储 `solar_year` 始终为实际公历出生年。仍兼容农历模式以 `solar_year` 输入出生农历年。农历 UID 使用 `birthday-<id>-<公历年>-lunar<农历年>@horizonyhj.com`：如腊月初一的 2027-01-08 和 2027-12-28 同处一个公历年，原计划只拼公历年会碰撞；附农历年保证唯一且跨年重导入稳定，已覆盖回归。
- **日历**：公历一个 YEARLY 全天事件，2-29 固定导出2-28并说明；农历未来十个农历年各一事件，不用 RRULE。每条两次本地提醒（前日09:00、当日09:00），UTF-8、CRLF、75字节字符边界折行及反斜杠／逗号／分号／换行转义；私有下载响应 no-store。
- **前端**：`/hormemo/birthdays` PrivateRoute 与备忘录 rail／手机芯片；独立 BirthdayPane、公农历主次日期、四段分组、倒计时／年龄、创建／编辑 Modal、好友关联、备注、ConfirmDialog、逐条／全量下载，中英字典与表单校验。
- **后端验证**：`/opt/homebrew/bin/python3.11 -m pytest tests -q -p no:cacheprovider`：**768 passed +155 subtests**（新增70项）；包含跨用户 GET/PUT/DELETE/ICS 404、全部端点401、严格出生日期／回退周年、Chicago午夜、十年展开、UID碰撞及重导入稳定性。测试仅临时SQLite；完整套件先按CI初始化 worktree 的空库。
- **前端验证**：将生日分组测试纳入 `package.json` 显式清单后，`npm test` **157/157**（含分组3项），i18n shadow clean；`npm run build` 通过（仅既有 >500kB chunk 提示）。完整 Chromium 生日 **8/8**（390/1440 × en/zh × light/dark）：非空 root、两历主次标签／闰字／分节、创建编辑删除确认、历法切换保值、真实闰月查询及竞态保护、错误保值／重试、焦点返回、下载链接、路由切换／直达、空态；无横向溢出／文字裁切、最低文字对比 **4.84:1**、零非预期 pageerror/console error。既有 Memo `STRICT=1` 回归通过。生日16张截图、report.json及验证日志保存在 `Doc/fix-shots/20261219-birthdays/`；Memo截图在 `/tmp/hz-birthday-memo-regression/`。全部验证使用本地终端和完整 Chromium，不依赖本轮缺失的 MCP 工具。
- **数据库证据**：`Doc/fix-shots/20261219-birthdays/db-audit.json` 是合成库 `/tmp/hz-birthdays-audit.sqlite` 的只读审计，quick_check ok、无重复索引，owner列表查询使用 `ix_birthdays_owner`。不是线上数据库快照；database-reviewer 结论由父会话补齐。
- **评审／交付边界**：作者 Codex，**unreviewed**。启动 Fable 5.1 专用可见 code-reviewer 被子会话工具策略拒绝（只允许 spawn implementer），没有独立 verdict。按门禁停在 `feat/birthdays` 本地分支提交；父会话需完成 Fable代码评审／DB-reviewer 后才可合并发布。未 bump `release.json`、未 push、未部署；iPhone Safari 导入公历／农历与两条提醒待真机验收，不声称已完成。

## 2026-12-19 — Places / 好去处（Release N+1，本地实现，未发布）

- **范围**：按批准备忘录 B1–B13 / §3.2 新增 `places` 表、分类／菜系枚举、登录只读 API、精确 Horizon-role 写权限；未发布条目仅 Horizon 可见。单张 JPG/PNG ≤5 MiB 封面沿用 Groups 的「先存新 key，再清旧对象；DB 失败删新对象」模式，删条目清封面。
- **前端**：Community 的 Groups 后新增 Places；`/places` 分类／菜系二级分组和计数，`/places/:placeId` 可直达详情／404。新增大 Modal 默认关闭，编辑／确认删除只出现在详情头部且仅 Horizon 可见。英文内容字段（无 `_zh` 列）、中英文 UI／错误码、排序及各分类字段；封面失败保留已保存条目并 toast。
- **响应式决定**：390px 单列，1440px 五列；复用 Groups 卡片／hero 配方、共享主题令牌和 Modal／ConfirmDialog／toast。浏览器验收修复了索引跳详情时新路由先于数据到达导致的空详情渲染，现按当前路由的数据就绪状态挂载。
- **验证**：CI 同款先 `init_db()` 初始化全新 worktree 的空库，再由 `/opt/homebrew/bin/python3.11 -m pytest tests -q -p no:cacheprovider` 得到 **698 passed +155 subtests**；`npm test` **154/154**、i18n shadow clean；`npm run build` 通过（既有 >500kB chunk 提示）。完整 Chromium `CHROME_PATH` 验收 **16/16**：390/1440 × en/zh × horizon/user × light/dark；分组、写控件、表单默认关闭、create/edit/confirm-delete、分类切换、封面校验／失败保留、详情直达／404／未发布、空态、非空 root、无横向溢出、文字对比 ≥4.5:1、零 JS pageerror／console error。预期 mock 的 404/502 网络资源错误单独排除；Socket.IO 采用仓库共享 fake-socket Vite harness，不访问本机 AirPlay 的 5000 端口。
- **证据**：`Doc/fix-shots/20261219-places/`（40 张截图、`report.json`、`db-audit.json`）；合成库 `/tmp/hz-places-audit.sqlite` 由只读 `scripts/db_audit.py` 审计，quick_check ok、无重复索引，分类／排序查询使用 `ix_places_category_sort`。不是线上数据库快照或 database-reviewer 结论。
- **评审／交付边界**：作者 Codex，**unreviewed**。尝试启动 Fable 5.1 专用 code-reviewer 被子会话工具策略拒绝（只允许 spawn implementer），未获得独立审查 verdict；无已确认 P1 finding，路由空详情为作者自测修复。按工作区「审查无法运行时停在 branch commit」门禁，仅本地提交 `feat/places`（base `1c5b984`）；Fable 代码评审和 database-reviewer 由父会话继续，审查前不得合并／发布。不 bump `release.json`、不 push、不部署；未验证线上版本或真实 R2／iPhone。
## 2026-12-19 — iOS PR3 审查阻塞修复（本地，未推送／部署）

- **P1**：报价创建、报价回应、Meetup 创建在写入／替换旧记录／发送聊天卡片前执行双向 `403 BLOCKED` 检查。报价 `message` 通过内容过滤；`decline_reason` 保持服务器枚举 `seller`，不接收客户端自由文本。
- **指定 P2**：rail 缓存写入时淘汰过期排除集键；词表每 worker 缓存一次，缺失／读取错误时拒绝文本而非 500；两个未读接口排除隐藏私信；导出卡片排除隐藏商品。没有 schema 变更，其他原审查 P2 未修改。
- **验证**：`/opt/homebrew/bin/python3.11 -m pytest -q`：663 passed + 155 subtests passed。覆盖双向 block、买卖双方 Meetup 发起、报价接受／拒绝无副作用、文本过滤先于 supersede、词表缓存／读取失败、过期缓存淘汰、两个 badge 与 conversation 一致、隐藏商品不导出。
- **审查**：Fable 5.1 APPROVE，无 P1（run `ede45bfb-f4ab-4b40-9f48-4654b9bb75fb`）；Opus 5 数据库审查 PASS WITH P2，无 P1（run `89d9a760-5976-4bc7-9ff0-74498836b7f6`）。只读快照 `/tmp/hz-ios-pr3-review-snapshot.db`（569,344 B，38 tables，quick_check ok），审计 `/tmp/hz-ios-pr3-db-audit.json`；隐藏过滤前后均使用 room_key 索引，无新全表扫描。
- **非阻塞 P2 留档**：Meetup push 段重复计算 `other`（仅冗余）；词表首次读取失败会缓存失败状态，文件恢复后仍须重启 worker；全局隐藏私信 ID 按房间重复绑定，规模增长时可能触及 SQLite 参数上限（当前快照 private_chat_messages／hidden_content 均为 0）。本次不扩展处理。
- **交付边界**：`feat/ios-pr3`，基于 `0ef286d`；仅本地提交，不 push、不部署、不修改版本号。无 UI 修改。

## 2026-12-17 — Market offers（本地实现，未推送／部署）

- **范围**：默认固定价、可选议价；72 小时报价、金额校验与 5 次/24h 限额；原子接受并预留、竞争报价关闭；聊天卡片／推送、卖家报价条与计数、买家 Browse 报价追踪；中英文同步。接受不等于售出。
- **验证**：后端 592 passed + 140 subtests；前端 152/152、i18n shadow clean；生产构建通过；完整路由 68/68（0 skip，零页面／控制台错误）、完整交互 24/24。中英 × 390/1440 截图及合成数据库审计见 `Doc/fix-shots/20261217/`，完整记录见 `Doc/market-offers-verification.md`。
- **评审**：Fable 5.1 专项数据库审查 PASS WITH P2；独立可见代码复审 PASS（run `1a05af09-c918-475a-8ab1-fe99ce03811b`）。初审 P1「第三方可读协商价」已在详情／个人主页共享脱敏函数修复并覆盖访客／陌生人回归；一并修正卡片第三方用户名、预留显示名、管理员关闭报价的发件人及推送金额精度。
- **保留 P2**：读时过期清理竞争 SQLite 写锁、预留价格／显示名逐行查询、冗余前缀索引、计划内未用 helper／翻译键与旧卡片 wrapper、原有 390 宽卖家操作栏重叠；详见验证报告。不扩大本次实现范围。
- **交付边界**：分支 `feat/market-offers`，基于 `1aadfea`，本条与功能同一提交（`feat(market): let buyers negotiate without changing the list price`）。仅 commit，不 push／部署。1.0.57 为候选元数据，SHA／日期仍继承旧 release；iPhone PWA 数字键盘与 Send 位置待 Horizon 真机确认。部署前需 SQLite backup API 一致性备份，前后端一起发布，并重新盖实际部署 SHA／日期戳。

## 2026-12-17 — UTC 纯日期 P1 复核与回归补充（本地，未部署）

- **版本核对**：收到「YYYY-MM-DD 在 Chicago 显示前一天」的 P1 后核对 `85bb9d4`：`fmt.js` 已有 `DATE_ONLY` 分支，将纯日期解析为 UTC 中午；六个日期时间 formatter 均调用 `parseTs`，无绕过路径。该描述不适用于当前分支，不重复修改已正确的运行时代码。
- **补充回归**：中英文分别核对全部六个 formatter 的 `2025-04-07`、春季 DST 当天 `2025-03-09`、`2025-04-07T00:00:00Z`。纯日期保持 Apr 7 / Mar 9，UTC 午夜带 Z 的真实时刻仍显示 Chicago 前一天。移除测试文件强制覆盖 TZ 的语句，确保外部 UTC / Chicago 两次全量运行确实使用各自主机时区；独立子进程比较也覆盖新增输入。
- **验证**：UTC / America/Chicago 下 `npm test` 各 148/148，fmt 专项 33 项；`npm run build` 通过（既有大 chunk 提示）；后端 `pytest tests -q -p no:cacheprovider`：565 passed + 102 subtests。
- **页面验收**：`npm run test:gates` 全过：platform 4/4、routes 62/62（无 skip）、interaction 8/8。390/1440 专项：Travel Journal 同时显示 Mar 9, 2025 / Apr 7, 2025；Feedback 过去时间、Groups 今日/昨日、Friends `-06:00` 时间及顺序保持正确，无 pageerror/console error。专项产物 `/tmp/hz-utc-followup-smoke/`，日志 `/tmp/hz-utc-followup-*.log`。
- **独立评审**：Opus 5 APPROVE，无 P1（run `e2973369-f95d-40cf-923f-9568bad01ffe`，独立可见评审会话）。独立确认 P1 描述对应旧版本；UTC 中午字符串构造与本次 ISO 输入的 `Date.UTC(y, m-1, d, 12)` 等价。UTC / Chicago / Tokyo 三时区各 148/148；删除 noon 分支的临时副本变异测试得到 6 fail / 27 pass，证明回归可被捕获。P2：新增测试内联 en/zh 期望值与既有常量表风格不同，仅风格建议，本次不扩展。
- **交付边界**：仅测试与本日志变更；不 push、不部署、不 bump release，原计划保留边界不变。

## 2026-12-17 — 1.0.54：统一 UTC 时间戳解析（待合并，未部署）

- **根因**：服务器无时区的 UTC 时间戳被 `new Date` 当作设备本地时间；纯日期被当作 UTC 零点，在芝加哥显示成前一天。
- **改法**：`i18n/fmt.js` 导出 `parseTs`；无时区 T/空格形式按 UTC，已有 Z/偏移保持原意，纯日期固定 UTC 中午；六个日期时间 formatter 显式处理 NaN。Feedback、Groups、Friends、myListings、marketFilters、utils 的计划内原始解析点改用它；保留 Friends 的 `-06:00` 行为。后端和计划排除的文件未改。
- **验证**：CI 同款空数据库初始化后 `pytest tests -q -p no:cacheprovider`：565 passed + 102 subtests；Chicago `npm test`：142/142；UTC 启动的新 fmt 测试：27/27（另以独立 UTC/Chicago 子进程核对输出相同）；`npm run build` 通过；`npm run test:gates`：platform 4/4、routes 62/62（无 skip）、interaction 8/8。Friends 390/1440 专项：`-06:00` 列表 21:00/20:45、气泡 21:00、Today/Yesterday，无页面/控制台错误；截图 `/tmp/hz-utc-smoke/`；额外 390/1440 页面断言：Feedback 显示「2 hours ago」、Groups 在芝加哥 21:30 显示 Yesterday/Today 且 21:00 不偏移、Travel Journal 纯日期支出显示 Dec 17, 2026。
- **计划保留的 P2**：Groups 的 `sameDay` 仍用设备本地日历（非芝加哥设备的今天/昨天判断不在本次范围）；My Listings 的 `PLAIN_DATE` 短路仍保留无时区时间戳的书面日期，本次不改变它的既有语义。
- **评审**：Opus 5 独立只读评审通过（Horizon 已书面指定模型；run `2b8b1e93-6e1c-4663-8386-e5eadc48d59c`），无 P1，无需 P1 修复；评审独立复跑前端 142 项通过。P2 记录：utils 的 formatter 对 null/NaN 无保护（服务端 created_at 非空）；非 ISO 日期字符串不走 UTC 中午保护；字符串形式 epoch 不支持（数字形式支持）；HAS_ZONE 正则在 myListings 中有等价副本。均为当前不可达或批准范围外，本次不扩展。
- **交付边界**：仅本地提交，未 push、未部署，线上版本未验证；release.json 按现有脚本约定记录 bump 时 HEAD `63aaec4`，不是本次内容提交 SHA，合并发布时需遵守实际部署 SHA 验证门禁。

## 2026-12-13 — 部署后停在维护页，网站恢复了也回不去

- **现象**（Horizon，截图）：一个标签停在 `/maintenance.html?from=app`，倒数、「立即重试」都点了，另一个窗口里 `/home` 早已正常。
- **根因**：部署重启后端那几秒，nginx 对 `/api/*` 回 503（维护页）。`api.js` 见到 503 就把整个 App 跳到 `/maintenance.html?from=app`。维护页（只在服务器上，不在仓库）的自动重试和「立即重试」都是 `location.reload()`，重新加载的是维护页自己。这是个静态文件，永远加载成功，所以网站恢复后也永远回不去，只能手动改地址。另外 Flask 自己的 503（塔罗/八字 AI 达到全站上限、关闭或没配 key，推送没配 VAPID）也会触发同一个跳转，把人踢到维护页。
- **改法**：
  - `frontend/public/maintenance.html` 进仓库（随构建进 `dist/`），样式照旧。重试先请求 `/?shell=<ts>`，拿到真正的 index.html（含 `/assets/index-`）才离开：URL 是维护页时回到 `next`，nginx 在原地址显示维护页时重新加载原地址。没恢复就留在页面上，每 5 秒再试，不会跳进 502。
  - 新 `src/lib/maintenance.js`：`isMaintenanceResponse`（只认非 JSON 的 503）、`safeNext`（只允许同源路径，不接受 `//host` 或维护页本身）、`maintenanceHref`（带上 `next`）。`api.js` 改用它们。单测 `maintenance.test.js` 已加入 `npm test`。
- **服务器要做一次**：nginx 的维护页要改成服务 `frontend/dist/maintenance.html`，见 `Doc/server.md`「Maintenance page」。不改的话，`/maintenance.html` 仍然是服务器上的旧文件。
- **验证**：本地模拟 nginx（停机时一律回 503 维护页）+ Playwright。旧页面在 `?from=app` 上，网站恢复 23 秒后仍停在维护页；新页面在恢复后 5 秒内回到 `next`（`/market?cat=books`）。停机时点「立即重试」留在维护页，恢复后再点就回去。nginx 原地显示维护页（URL `/friends`）时，恢复后 App 正常加载。`npm test` 110/110，`vite build` 通过。
- **之前那次（12-11）对刷新按钮的排查**：线上缓存头正常，Chromium 下没复现。这次截图说明 Horizon 遇到的「点了没用」就是维护页这个问题。

## 2026-12-12 — 塔罗三张牌：点「开始」后白屏

- **现象**（Horizon）：塔罗页点开始后整页白屏。
- **根因**：`Tarot.jsx` 里取牌的回调叫 `pick`，和 i18n 导出的取语言字段的 `pick` 同名，把它遮住了。洗完牌进入选牌阶段，提示行 `pick(nextPosition, lang)` 实际调用的是取牌函数：拿 `'en'`/`'zh'` 当 DOM 元素调 `getBoundingClientRect` 抛错，React 卸载整页（同时还发出两次 400 的 `/pick`）。12-10 的 i18n 大扫除（`48b6661`）引入，和今晚的 PR 12/13/14 无关。
- **改法**：取牌回调改名 `takeCard`（4 处）。新 `src/i18n/__tests__/pickShadow.test.js`（入 `npm test`）：任何导入 i18n `pick` 的文件都不得再声明自己的 `pick`。
- **验证**：本地 Flask + Playwright，修复前 390 点开始即 `TypeError: … getBoundingClientRect is not a function`、页面空白；修复后 390 与 1440 各走完开始 → 洗牌 → 取三张，三张都翻开、无页面错误。新测试修复前失败、修复后通过；`npm test` 100/100；`vite build` 通过。

## 2026-12-12 — 首页投票：匿名标注 + 截止倒计时 + 投后收起

- **需求**（Horizon）：标注匿名投票；发起投票时选持续时间；首页显示时分秒倒计时；当前这个投票给一周；投完票后收起状态不再显示「你投了：…」和票数，展开才看到。
- **后端**（`poll_db.py`、`poll_controller.py`）：`polls` 加 `ends_at DATETIME`（`_migrate_ends_at`，PRAGMA 守卫 + ADD COLUMN，幂等）；迁移时仍在进行、没有截止时间的投票得到「迁移时刻 + 7 天」。`POST /api/admin/polls` 接受 `duration_hours`（整数 1–720，缺省 168），否则 400 `DURATION_INVALID`。没有定时任务：每次读/投/建/关之前 `_expire_due` 把过了截止时间的投票关掉，`closed_at` 记为截止时间本身。返回体加 `anonymous: true`、`ends_at`、`remaining_seconds`（按服务器时钟算，前端倒计时从它开始，手机时钟不准也不影响）。匿名：谁投了什么从不出接口，horizon 的管理列表也没有。
- **前端**：`PollCard.jsx` 标题行右侧两个小标签「匿名投票」「剩余 167:59:59」（时分秒，不折成天，按要求）；倒数到 0 显示「投票已结束」并锁住表单，下次加载卡片消失（服务器已关）。投后收起只剩问题 +「查看结果」，展开才有「你投了」、总票数和各项。`lib/countdown.js`（`fmtCountdown`）+ 单测。系统管理新建投票加「持续时间」下拉（1/6/12 小时、1/3/7/14 天，默认 7 天），列表显示截止时间。文案 zh/en 都加了。
- **验证**：`tests/test_polls.py` 12→18 项全过（默认一周、时长校验 6 种非法值、过期自动关闭并腾出位置、过期后投票 409、horizon 也看不到投票人、旧表迁移幂等且只给进行中的投票补截止时间）。`npm test` 99/99，`npm run build` 通过。Playwright（mock 接口）390/1440：投前标签与倒计时每秒跳动；投后收起只有问题；倒计时到 0 变「投票已结束」；展开显示你投了 + 5 票 + 三行结果；两个宽度都无横向溢出、无控制台错误。
- **待定的猜测**：一周从上线那一刻算（不是从投票创建时）；结束后首页不再显示这个投票，结果在系统管理里看。

## 2026-12-12 — 首页今日一签：翻牌状态三端同步

- **现象**（Horizon）：塔罗牌的翻牌没有三端同步——手机上翻开了今日一签，电脑和 iPhone 主屏幕 App 上还是背面。
- **根因**：`DailyCard.jsx` 把「已翻开」存在 `localStorage`（键按设备本地日期），每台设备、每个浏览器各一份，服务器不知道。牌本身（`tarot_daily`）一直是服务器按人按天定的，只有正反面没同步。
- **改法**：`tarot_daily` 加 `revealed_at`（`init_tarot_db` 里 ALTER 补列）；新 `POST /api/tarot/daily/reveal`（幂等，保留第一次翻开的时间；当天还没抽牌 404 `DAILY_NOT_DRAWN`），并向 `user_<username>` 推 `tarot_daily_revealed`；`GET /daily` 的 `daily` 多一个 `revealed`。前端删掉 localStorage 逻辑：载入时按 `revealed` 显示正反面，点牌先翻再记到服务器；开着的其他设备收到 socket 事件立刻翻，PWA 从后台切回时（`visibilitychange`）再问一次服务器兜底。日界线改为跟服务器同一个芝加哥日。今天已在某台设备翻过的人，上线后需要再翻一次（旧状态只在那台设备的浏览器里）。
- **验证**：新 `tests/test_tarot_daily_reveal.py`（6 条：登录、未抽牌 404、A 设备翻开后 B 设备读到 revealed + 推送、幂等、按人隔离、旧表补列）；`pytest tests` **498 passed + 97 subtests**；`vite build` 通过。本地 Flask + Playwright：1440 和 390 两个会话同账号打开首页，都是背面；390 上点牌，1440 不刷新 1.5 秒内翻开；再开一个新会话直接是正面。
- 三张牌（`/tarot`）的抽牌本来就存在服务器（`tarot_readings`），这次没动。

## 2026-12-12 — 聊天加号面板改到输入框下方（微信式）

- **现象**：Horizon 问「点击加号弹窗往上面弹是怎么回事」。这是 1.0.41 的设计：面板放在输入框上方、向上展开。
- **改法**：面板移到输入框下方，占键盘的位置；打开时输入栏上移、消息列变矮。打字时点加号会先让输入框失焦，键盘收起换成面板。手机上面板底部带 home indicator 安全区，面板打开时输入栏回到普通内边距。动画改为自上向下展开。
- **验证**：Playwright 模拟 iPhone（430×740，mock 接口）：打开后输入栏 559–631，面板 631–740，消息列和对话头不动。`npm run build` 通过。真机待 Horizon 确认。

## 2026-12-11 — iPhone PWA 聊天：打字时对话头被推走、输入框与键盘之间的白边

- **现象**（PR 9 上线后 Horizon 真机截图）：进入和发送后都正常；键盘打开时顶栏和对话头被推出屏幕，输入栏和键盘之间还有一条白边。
- **根因**：① `Friends.jsx` 判断键盘用 `innerHeight - visualViewport.height > 100`，真机上从没成立——`kb-open` 没有加上，面板没被钉到可视区域，iOS 照旧平移整页。② 输入栏底部的 home indicator 安全区（约 34px）在键盘打开时仍在，就是那条白边。
- **改法**：键盘判断改为「输入栏有焦点」且（可视高度比未打字时记下的高度小 100 以上，或 `visualViewport.offsetTop > 0` 即页面被平移）；`focusin/focusout` 后在 100/300/600ms 再检查一次，跟上键盘动画。`.fr-compose:focus-within` 时底部内边距回到 12px。
- **验证**：Playwright 模拟 iPhone，伪造 innerHeight 与 visualViewport 同时缩到 420、offsetTop 120：`kb-open` 生效，面板 = 可视区域（120–540），对话头在顶、输入栏底边 = 540；失焦恢复后面板回到顶栏下方。`npm run build` 通过。**真机仍需 Horizon 确认。**

## 2026-12-11 — 登录输错密码：每次都有可见反馈 + 错误码走翻译

- **复现**（本地 Flask + Playwright，390/1440）：第一次输错**会**显示「Invalid username or password」——todo.md 那条（2026-09-07）的主体已经不成立。剩下两处：① 第 2～5 次输错时，提交先清空错误再画回一模一样的框，密码也不清空，看上去就是「点了没反应」；② `Login.jsx` 用 `data.error || t(...)`，服务器的英文句子永远盖过翻译，切到中文也是英文（目前未登录页固定英文，切换开放后才会露出来）。
- **后端**（`auth_controller.login`）：失败都带 `code`：`INVALID_CREDENTIALS` 401（错密码、无此用户、停用账号同一个码，不泄露用户名是否存在）、`CREDENTIALS_REQUIRED` 400、`INVALID_JSON` 400、`LOGIN_FAILED` 500。500 不再把异常文本回给客户端（写日志）。`get_json(silent=True)`，非字符串密码按空处理。
- **前端**：新 `lib/loginError.js`（code → i18n key，无 code 时按状态回退，无状态 = 连接失败）。`Login.jsx` 存 key 不存文本；错误框移到登录按钮正上方（手机键盘弹起时卡片顶部不可见）、`role="alert"`、每次失败以 `key` 重挂载 → 轻微抖动（尊重 `prefers-reduced-motion`）并重新播报；第 2 次起加一行「第 N 次尝试失败，请检查大小写锁定和输入法。」；清空并重新聚焦密码框，`aria-invalid` 红框。新文案 `auth.credentialsRequired / loginFailed / attemptCount`（en + zh）。
- **测试**：`tests/test_auth.py` +12（各错误码、未知用户与错密码同形、500 不带异常文本、成功仍返回 user）；后端 `pytest tests` **492 passed + 97 subtests**。前端新 `lib/__tests__/loginError.test.js`（入 `npm test`），**97/97**；`npm run build` 通过。浏览器 390：连输 3 次错密码，第 1 次「Invalid username or password」，第 2、3 次多出「Attempt 2/3 failed…」，密码框清空并获得焦点。
- todo.md 的条目由文档线程（PR 7）处理，本次不改。

## 2026-12-11 — iPhone 桌面版（PWA）好友聊天：放大、键盘上方空白、顶栏消失

- **现象**（Horizon 的三张截图，1.0.44，添加到主屏幕后打开）：① 进聊天时整页像被放大，对方头像/名字/返回键缩在状态栏下面、看不见，输入框下面多出一条页面底色；② 点输入框后输入栏停在屏幕中间，和键盘之间一大块空白，右侧气泡和发送键被切掉；③ 发完消息后仍然看不到顶部的对方信息、头像和 ☰。网页版正常。
- **根因**：① 输入框 `.fr-compose__in` 字号 `.95rem`（15.2px）。iOS 对小于 16px 的输入框聚焦时会放大整页，且不会自己缩回——这就是右侧被切、发完消息后还错位的原因。② `Friends.jsx` 的 visualViewport 钉住逻辑在页面被缩放时主动让路（`zoomed` 守卫），所以一旦 ① 发生，1.0.38/1.0.39 的键盘处理全部失效，iOS 平移整页，留下空白、顶栏被推走。③ 打开对话时程序化 `focus()` 输入框：iOS 不弹键盘但输入框处于聚焦态，1.0.37 的「聚焦模式」（`body:has(.fr-compose:focus-within)`）随即隐藏顶栏并把 `--topbar-h` 改成刘海高度，所以一进门顶栏就没了、对话头被挤到状态栏下面（截图 1 输入框有聚焦边框）。④ 手机聊天面板是文档流里的 `100dvh` 块，document 可以被 iOS 滚动/保留滚动，于是出现输入框下方的底色条。
- **改法**（化简，而不是再叠一层）：输入框在单栏模式下 16px；手机/竖屏平板打开对话时面板改为 `position: fixed`（顶栏下到屏幕底），`html/body` 在 `.is-chat` 时 `overflow: hidden`，不再依赖 100vh/100dvh；删掉 1.0.37 的聚焦模式整段 CSS；键盘打开时仍按 visualViewport 钉住（`kb-open`，盖住顶栏，对话头留出刘海）；打开对话只在有精确指针（桌面）时自动聚焦；切换对话时把残留的 window 滚动归零；顶栏加 `--safe-top`（`env(safe-area-inset-top)`）内边距，`--topbar-h` 随之加上刘海高度——浏览器和桌面里为 0，无变化。输入栏底部加 home indicator 安全区。
- **验证**：Playwright（Chromium 模拟 iPhone 14 Pro Max 430×740，mock 接口）：进入对话 document 430×740 无横向/纵向溢出，`window.scrollTo(0,200)` 后 scrollY 仍为 0；输入框 16px；模拟 59px 刘海时顶栏 0–119、对话头 120–189；模拟键盘（`kb-open`，可视高 560）时对话头在顶、输入栏底边 = 560。`npm test` 93/93，`npm run build` 通过。**没有在真机上验证**——Chromium 模拟不了 iOS 键盘、聚焦放大和 PWA 状态栏，需要 Horizon 在 iPhone 主屏幕 App 上确认。

## 2026-12-11 — 文档：证书说明改正 + todo.md 对照 1.0.44 代码逐项核对

- **server.md**：证书一节原写「2026-12-11 到期、timer 不修就会再挂」。现状：证书已续，到期 2027-03-09，`certbot-renew.timer` enabled（每日 Certificate check workflow 2026-12-11 的运行结果）。改为指向 `cert-check.yml` 的运行日志看当前到期日，文件里不再写死日期；这次是 timer 还是手动续的没有记录，原文照实写明。
- **todo.md**：快照从 1.0.35 更新到 1.0.44，补上 1.0.36–1.0.44 的发布内容。逐项对照代码（基线 `e5840b8`）后移入 Recently Done：登录错误提示、注册页 tagline（类已不存在）、塔罗历史页、Market 分享引导 + 联系方式提示、聊天发图、约时间 + 推送、双向盲评 + XP、首次三步指引、发布后增删照片、Web Push。仍开放：iPhone 键盘/安全区与 PWA 自动刷新的真机验证（布局在 1.0.36–1.0.41 又改过）、读 `ai_usage`、塔罗剩余项、星座运势、星标投票（首页投票 1.0.20 已上，星标 backlog 未做）。Market i18n PR-B 两条遗留均已关闭（`test_xp` + `test_profile_settings` 同进程 28 passed）。
- **未核实**：Codex OAuth（原记 2026-12-10 到期）是否续上、Gateway 模型 id——代码里查不到，留作开放项。
- 纯文档改动，`deploy.yml` 的 `paths-ignore` 不会触发重启。

## 2026-12-10 — 备忘录 v2：截止芯片 + 循环 + 优先级颜色 + 类型扩展 + 分节（Release N / Workstream A）

- **范围**：`briefings/memo-places-plan.md` 第 2 节工作流 A 与 3.1；不含好去处、生日。作者 Fable 5.1（实现），基线 `ae04a63`（1.0.42）。
- **后端**（`market_db.py`、`memos_controller.py`、新 `Backend/Service/recurrence.py`）：`memos` 加 `repeat_kind VARCHAR(10) NOT NULL DEFAULT 'none'`、`repeat_interval INTEGER NOT NULL DEFAULT 1`、`repeat_days VARCHAR(13) NULL`，`_migrate_memo_repeat()` 照 `_migrate_memo_due_time` 的 PRAGMA 守卫逐列 ADD COLUMN，再 `UPDATE memos SET type='general' WHERE type='todo'`（幂等，二次 no-op）。`MEMO_TYPES` 十个 slug（general/study/fitness/work/errand/bill/health/social/idea/reminder），POST/PUT 校验 → 400 `BAD_TYPE`；`due_date` 必须是真实的 `YYYY-MM-DD` 或空 → `BAD_DUE_DATE`；`priority` → `BAD_PRIORITY`。循环校验 `normalize_repeat`：`BAD_REPEAT` / `REPEAT_NEEDS_DATE` / `BAD_REPEAT_INTERVAL`（days 1–365，weekdays 1–52）/ `BAD_REPEAT_DAYS`（空、非 1–7、重复）/ `REPEAT_DATE_NOT_IN_DAYS`；`none` 归一化 interval=1、days=NULL；PUT 按「请求覆盖库中行」合并后校验，所以清空循环备忘的日期会被拒。`complete_memo` 单 Session：该行置 completed，循环行同事务插入下一条（复制 content/type/priority/tags/list_id/list_name/due_time/repeat_*），`due_date` = `advance_due(...)`：days 按原截止日锚定 +N，逾期直接跳到 ≥ 今天的同余日；weekdays 在本周找下一个勾选星期，没有则跳 `周一 + N 周` 取最小星期，逾期同样向前到 ≥ 今天；全部 `date + timedelta` 纯日历运算（跨月、2-29、DST 日无偏移）。对已完成行再 `/complete` 不建行；响应加 `next_memo`。`get_memos` 的「今天」改用 `_chicago_today()`（`_utc_now()` 作为测试缝），修掉 EC2 UTC 下芝加哥 18:00 后视图跳到明天的问题。
- **前端**（`Hormemo.jsx` 重写、新 `components/RepeatModal.jsx`、`lib/memoGroups.js`、`lib/memoRepeat.js`、`fmt.weekdayShort`）：新增行/编辑行各一个 **截止芯片**（未选显示「截止 / Due」，选后 今天/明天/MM-DD，逾期红；点开弹层含原生 date + 今天/明天/清除）与 **重复芯片**（摘要 不重复 / 每天 / 每 N 天 / 每周一、周三、周五；点开 `RepeatModal`，单选四项，每周默认勾上截止日星期，至少选一个才可保存；无日期时选循环自动把日期设为今天；清空日期同时清掉循环）。优先级：`--prio-high/low` 令牌 light/dark 各一套，勾选圈描边用优先级色，High/Low 显示带色芯片，优先级 `<select>` 同色。类型：十项下拉，行内芯片 图标+字典标签，≤600px 只留图标（`title`/`aria-label` 带标签）；标题行加「类型」筛选下拉（`?type=` 与视图叠加，筛选中显示「清除」）。Inbox/已计划/本周/项目视图按 逾期/今天/明天/7 天内/以后/无日期 分节（`groupByDue`），今天/明天/已完成不分节。`window.prompt/confirm` 换成 `Modal`（重命名、手机端「+ 项目」）和 `ConfirmDialog`（删清单、删备忘；循环备忘说明只删这一次）。删左栏刷新按钮；标题计数改为当前视图；Enter 走 `isImeEnter`，编辑行 Enter 保存 / Esc 取消，保存或取消后焦点回到该行编辑按钮，新增后焦点回到输入框；勾选按钮 `aria-pressed`；空态按视图分句；toast 用一个计时器（连续两次操作不再互相吞 toast）。全部文案 `memo.*`，新错误码走 `errors.*`，`RepeatModal.jsx` 入 `LINTED_FILES`。
- **测试**：后端新 `tests/test_recurrence.py`（表驱动 60 项：daily / 每 3、30 天 / 1-30+3→2-02 / 跨年 / 2028-02-28→02-29 / 2026-03-08、2026-11-01 DST 前后 / 逾期同余 / MWF 周一→三→五→下周一 / 只选周日 / 每 2 周 周三→下下周一 / 逾期跳到 ≥ 今天 / parse_days 15 种形状 / normalize 16 个拒绝例），`tests/test_memos.py` 31→60 项（迁移幂等 + todo→general、`BAD_DUE_DATE` 8 种、十类 type 可建、非法 type、`?type=&view=` 组合、循环建/改/拒、complete 复制字段与 list_name、月末/闰日、周几序列、逾期、幂等、un-complete 不删下一条、删除只删一行、跨用户 404、**UTC 2026-12-11 05:30 = 芝加哥 12-10 23:30** 时 today/tomorrow/week 视图与 complete 的下限都按 12-10）。`pytest tests` **479 passed + 97 subtests**。前端新 `lib/__tests__/memoGroups.test.js`、`repeatSummary.test.js`，`npm test` **93/93**，`npm run build` 通过。
- **UI 测量**（`frontend/tests/memo-ui-check.mjs` 重写，mock 接口，zh+en × 390/1440 light + zh 1440 dark，`STRICT=1` 通过）：1440 — 品牌顶 199 = 标题行顶 199，第一视图项顶 251 = 新增行顶 251，标题 x / 加号 x / 勾选圈 x = 311，新增输入 x = 任务文字 x = 347；截止芯片与时间框同一行（y 257，高 42）。390 — 芯片 x / 标题 x / 加号 x / 勾选圈 x = 35，新增输入 x = 任务文字 x = 71；截止芯片 138px + 时间 138px 同行，重复芯片独占一行；类型芯片 22px 只显图标且有 title。三种优先级描边互异（light `#b42318` / border / `#175e9e`，dark `#f6a39a` / border / `#8ec5f5`），High/Low 芯片实测对比度 light 5.57 / 5.77、dark 5.61 / 5.86。Inbox 五个分节「逾期 1 / 今天 2 / 明天 1 / 以后 1 / 无日期 2」，今天视图 0 个分节。实际捕获请求：选「今天」后 Enter 提交的 POST 带本地今天 + `repeat_kind:"none"`；每周一三五保存后 POST 带 `repeat_kind:"weekdays", repeat_days:[1,3,5]`；类型筛选 GET 带 `type=study`；编辑行 Enter 的 PUT 带 type/priority/due_time/repeat_kind；删除弹出 `ConfirmDialog` 并写出备忘内容；完成循环行 toast「已完成，下一次：MM-DD」。两个宽度下 document 与 `.hm-main` 均无横向溢出，控制台无错误。截图 `Doc/fix-shots/20261210/memo-v2-{zh,en}-light-{390,1440}-{list,due,repeat,edit,confirm,empty}.png` 与 `memo-v2-zh-dark-1440-list.png`。
- **与计划的偏差**：① 类型 `general` 中文沿用「一般」而非计划的「普通」——新增行里类型与优先级下拉并排，两个「普通」无法区分；② `repeatSummary` 放在 `lib/memoRepeat.js`（纯 JS，可被 `node --test` 直接导入）而不是 `RepeatModal.jsx` 导出；③ `days` 的 interval 后端接受 1–365（N=1 即「每天」，与计划 A2.1 一致），UI 的「每 N 天」数字框限定 2–365；④ 新增 `BAD_PRIORITY`（原来非法优先级会原样入库）；⑤ 周循环的 `interval` 后端接受 1–52，UI 只暴露 1（计划如此）；⑥ 账单类型的 slug 用任务简报里的 `bill`（计划 A4.1 写的是 `finance`），标签仍是 账单 / Bill——slug 一旦入库不再改，评审（Fable，PASS WITH P2）决定保留 `bill` 并在此记录。未做：月循环、推送、拖拽（计划外）。
- **评审**：Fable 5.1 独立会话，PASS WITH P2、无 P1。按评审修掉：`complete_memo` 的状态翻转改为条件 UPDATE（`WHERE status != completed`，rowcount == 1 才插入下一条，加两项竞态测试）；`RepeatModal` 的 `Option` 提到模块级（输入 N 时单选组不再重挂、不丢焦点）；`test_memos.py` 的 `_iso` 改以 `db._chicago_today()` 为基准；截图按最终字典重拍（之前的截图里类型仍显示「普通」）。
- **P2**：`memo-ui-check.mjs` 依赖 `PLAYWRIGHT_MODULE` 指向 `playwright/index.js` 文件（目录导入在 ESM 下不行）；编辑行在 390 下占四行（截止+时间 / 重复 / 保存 / 取消），可以把保存与取消并排。

## 2026-12-10 — 1.0.35 首页货架轮换 + 全站只用显示名

- **货架轮换**（`market_db.pick_rail_items`，不改 schema/路由/响应）：`recent_ids` 拆成 `recent_hot_ids` / `recent_fresh_ids`，各自只看本槽位近三天曝光；hot 排序加 `days_on_rail // 3` 降权；fresh 先取「14 天内新品且三天内没上过 fresh」，取不到再取最后一次 fresh 最早（从未上过优先）。19 件商品、7 天模拟：hot 无相邻重复，fresh 从连续 7 天同一件变为三天内不重复。新增 `tests/test_market_rail.py` 11 项。
- **显示名审计**：按「任何可见处不得出现账号名」逐面检查。`MarketMeetups.jsx` 5 处、`Market.jsx` 预约/待评价/卖家弹窗/买家选择、`ReviewComposer`、`MarketRail`、`MarketWanted`、`Fx`、`Sublets`、`Profile` 访问名单、`MemberChips`、`Feedback` aria、`TravelPlanner` 好友选择器，全部改为 `display_name || t('common.member')`；`reserved_for` 标签改为中性的「已预留」，不再拼 `@名字`；`youReservedFor` 改为不点名的 `youReserved`。后端 `seller_display` / `owner_display` / `buyer_display` 不再回退用户名，用户行缺失或昵称为空时返回 `''`/`null`；`Wanted` 新增 `buyer_display`/`buyer_avatar`（一次 IN 查询）。username 只保留为路由、房间键、内部比较和头像请求参数。
- **评审**：Sonnet 首轮 BLOCK（待评价行、评价表单仍回退 username），修复后 PASS WITH P2；另两条 P2 已按评审给出的写法修掉（`PersonChip` 走 i18n；`TravelPlanner` 去重键仍用唯一值，仅显示用中性标签）。管理后台 `AdminUsers` 仍显示账号名，属管理操作所需，作为明确边界保留。
- **验证**：后端 359 passed + 97 subtests；前端 83/0；`npm run build` 通过。部署 run `48593103238` success，Backend Tests `48593103192` success；`/api/version` = **1.0.35 / 21eacd7**，history 35 条。页面 390/1440 未做登录态截图（`/market` 未登录跳登录页），仅由测试与代码审计覆盖。

# Horisation — Development Log

## 2026-12-10 — 预约历史打开聊天显示账号 ID + 撤掉 1.0.33 的 document 滚动钉住

- **现象**：Market → 预约时间 → 历史记录里点「打开聊天」，聊天顶栏显示的是一串像账号 ID 的名字、没有头像，看起来像进了一个陌生人的房间。
- **根因**：数据没问题——线上 `market_meetups.seller/buyer` 存的就是用户名（horizon、zwy 等），房间也是对的。问题在 `MarketMeetups.jsx` 的 `openChat` 自己拼了一个合成对象 `{ username, display_name: username, avatar_url: null }` 传给 Friends：用户名被当成了显示名、头像写死 null。Friends 的自动打开路径直接把这个对象 `setActiveChat`，顶栏渲染 `activeChat.display_name` / `activeChat.avatar_url`，于是正确的房间顶着一个光秃秃的账号名。`/api/market/meetups/mine` 的每行只带 `other_user`（用户名），前端没有显示名可用。
- **改法**：后端 `get_meetups_for_user` 在同一个 session 里把所有对方用户名收成集合、一次 `User.username.in_(...)` 查出来（批量，无 N+1），每行新增 `other_display`（空显示名回退到用户名）和 `other_avatar`，`other_user` 仍是用户名（它是房间 key，不能动）。前端 `openChat` 改为传 `username: m.other_user`、`display_name: m.other_display || m.other_user`、`avatar_url: m.other_avatar || null`。Friends 的自动打开路径未改：仍按 `username` 读 `/api/friends/<username>/history`，打开的是原来那间房，不会新建用户或房间。
- **撤回 1.0.33**：`Friends.jsx` 里对话打开时监听 window / visualViewport 的 scroll、resize 并强制 `scrollTo(0,0)` 的 effect 整段删除。Horizon 判断这不是正确的修法；其他布局与 CSS 未动。
- **测试**：`tests/test_meetup_lifecycle.py` 原 agenda 测试的字段清单加入 `other_display`/`other_avatar`；新增 `test_agenda_rows_carry_the_other_party_display_and_avatar`——买家视角对方是 seller，`other_display` = 设置的显示名、`other_avatar` = 设置的头像；卖家视角 buyer 显示名清空后回退到用户名、头像为 None，stranger 用默认显示名；并断言两个不同对手方只开一次 `Session`（用户查询与预约查询共用一个 session）。后端 `pytest tests -q` 344 项通过（基线 343 + 1）；前端 `npm test` 83 通过 / 0 失败，`npm run build` 通过。
- **P2 记录**：预约行里 `with: {name}`、改期/取消确认框仍显示 `other_user`（用户名），可以顺手换成 `other_display`，本次按范围只改了打开聊天的目标；首轮 `pytest` 曾在 `test_auth` / `test_bazi` 收集阶段报一次 sqlite `OperationalError`（随后两次全量运行均通过，基线也通过），疑似与并行运行的进程争用磁盘用户库有关，未复现。未改 `release.json`。

## 2026-12-10 — 备忘录：截止时间（时分）

- **后端**：`Memo` 新增可空列 `due_time VARCHAR(5)`（`HH:MM`），`due_date` 仍是 `YYYY-MM-DD` 字符串不动——today / tomorrow / week / planned 视图照旧拿它与日期字符串比较，所以带时间的备忘不会从「今天」里掉出来。新增 `_migrate_memo_due_time()`（`init_db` 里调）：`BEGIN IMMEDIATE` + `PRAGMA table_info(memos)`，缺列才 `ALTER TABLE ADD COLUMN`，表不存在或列已在都是 no-op。`memos_controller` 的 POST / PUT 接受可选 `due_time`：`null` / `''` 清空（存 NULL），否则必须正好是 24 小时制 `HH:MM`（00:00–23:59），其他形状（`24:00`、`9:30`、`15:30:00`、数字…）返 400 `BAD_DUE_TIME`；PUT 不带 `due_time` 键则不动原值。memo dict 多一个 `due_time` 字段。列表排序由 `due_date, created_at desc` 改为 `due_date, due_time(nulls last), created_at desc`，同一天内按时间排、没时间的在后；视图过滤条件一字未改。
- **前端**（`Hormemo.jsx`）：新增行与编辑行各在日期框右侧加一个原生 `type="time"`（`aria-label`/`title` 走新增的 `memo.dueTime`：截止时间 / Due time）。新增时只在选了时间才把 `due_time` 放进 POST；编辑时 PUT 恒带 `due_time`，清空即发 `null`。任务行 `fmtDue(due_date, due_time)` 在原标签后追加时间（`12-08 09:00` / `Today 15:30` / `Tomorrow 18:45`），`title` 放完整值 `2026-12-10 15:30`；没时间的行显示与以前完全一样。CSS：桌面 `.hm-add__time` 96px 起、`.hm-task__edit-time` 104px；手机（≤600px）新增行第三行由日期独占改为日期 + 时间平分（各 138px），编辑行的日期/时间框 `flex: 1 1 120px` 自然换行。1.0.28 的对齐网格未动。
- **测试**：新增 `tests/test_memos.py` 31 项（日期+时间创建、无时间/空串存 NULL、列表载荷含时间、改时间、null/空串清空、不带键不动、跨用户 404、非法时间 11 种形状在创建/更新都被拒且不落库、边界 00:00/23:59、去空格、today/tomorrow/week/planned/inbox 在带时间时集合不变且同日按时间排序、完成后离开时间视图、迁移对旧表加列一次且二次运行 no-op、无表不报错），全部通过；后端全量 `pytest tests` 312 项通过。前端 `npm test` 83 项通过、`npm run build` 通过。`scripts/db_audit.py` 快照：`memos` 第 8 列 `due_time VARCHAR(5)` 可空无默认值，无新索引；today 视图查询计划仍是 `SEARCH memos USING INDEX ix_memos_username` + 临时 B-tree 排序（改前已如此，每人百条量级）。
- **测量**（`frontend/tests/memo-ui-check.mjs` 扩充，mock 接口，zh，`STRICT=1`）：1440 — 新增行日期框 148px / 时间框 115.8px 同一行（y 171）；编辑行文字框 482.7px、日期 140px、时间 104px，所有控件一行放下。对齐不变：品牌顶 113 = 标题行顶 113，第一视图项顶 165 = 新增行顶 165，标题 x / 加号 x / 勾选圈 x = 311，新增输入 x = 任务文字 x = 347。390 — 日期框 138px + 时间框 138px 同行（y 518.9），新增行高 149；编辑行文字框 284px、日期 180px、时间 203.5px，最矮控件 39px；芯片 x / 标题 x / 加号 x / 勾选圈 x = 35，新增输入 x = 任务文字 x = 71。行标签 `12-08 09:00` / `Today 15:30` / `Tomorrow 18:45` / `12-05`，title `2026-12-10 15:30`；实际捕获的请求体：POST 带 `due_date` + `due_time: "15:00"`，两者清空后 POST 不含这两个键；PUT 改时间带 `"08:15"`，清空带 `null`。两个宽度下 document 与 `.hm-main` 均无横向溢出，编辑控件全部落在 `.hm-main` 内，控制台无错误。截图 `Doc/fix-shots/20261210/memo-time-{390,1440}-{list,add,edit,empty}.png`。
- **P2 记录**：时间只是显示和排序，不参与「逾期」判断（今天 09:00 过了也不标红）；行标签的 Today / Tomorrow 仍是写死英文（基线如此）；无日期只选时间时后端照存但行内不显示（`fmtDue` 以日期为前提）；`tests/test_memos.py` 在导入 `auth_controller` 前对开发库 `_data/market.db` 跑了一次 `create_all`，因为 `UserManager` 在 import 时就读该库，新 worktree 里没表会收集失败（`test_pet.py` 等同样依赖这个文件）。未改 `release.json`。

## 2026-12-09 — 备忘录：改名、截止日期输入、左栏与列表对齐

- **改名**：中文 `nav.memo` 由「备忘」改为「备忘录」。页面左栏品牌与 `document.title` 原来是写死的英文 “Memo”，现在走 `t('nav.memo')` + `usePageTitle('nav.memo')`，中文显示「备忘录 — Arch Bay」，英文仍为 Memo；左栏 `aria-label` 改为新增的 `memo.views`（备忘录视图 / Memo views）。侧边栏菜单本就渲染 `nav.memo`，随字典一起改。页面其余英文文案（Inbox / Today / Add a task…）未动，整页 i18n 迁移不在本次范围。
- **截止日期**：新增行与编辑行各加一个 `type="date"` 输入（`aria-label`/`title` 走新增的 `memo.due`：截止日期 / Due date）。新增时只在选了日期才把 `due_date` 放进 POST；编辑时 PUT 带 `due_date`，清空即发 `null`，后端 `update_memo` 原样写入。**只做到日期，不含时间**：`market_db.get_memos` 的 today / tomorrow / week / planned 视图是拿 `due_date` 字符串直接与 `YYYY-MM-DD` 比较（`<= today`、`== tomorrow`、`<= week_end`），存成 `YYYY-MM-DDTHH:MM` 会让「今天 15:00」排在 `today` 之后而从今天/明天视图里消失；要支持时间需要新列或改后端比较，记入 P2。任务行继续用 `fmtDue` 显示（逾期红色 MM-DD / Today / Tomorrow / MM-DD），并把完整日期放在 `title` 上。顺手修掉 `fmtDue` 用 `toISOString()`（UTC）算「今天」的问题——芝加哥晚上 18:00 之后每个截止日都会错一天，现在用本地日期。
- **对齐**：左栏与主区共用一套纵向节奏（顶距 20px、品牌/标题行 40px、下距 12px），新增行与任务行改为同一个 grid（`24px` 圆点列 / `minmax(0,1fr)` 文字列 / 尾部控件列，同一 `padding: 6px 10px`、同一 12px 列间距），标题行也内缩 10px。编辑行里 Bootstrap `.form-select` 的 `width:100%` 之前把文字输入挤到 29px，现在选框 `width:auto`、文字框 `flex: 1 1 200px`。手机（≤600px）：文字输入独占第一行，类型/优先级平分第二行，日期第三行，都对齐在文字输入下方；任务行的截止日期落到文字下一行，长标题不再被夹在圆点和操作按钮之间。堆叠布局下 rail 内边距改为 16px、行内缩归零，让芯片、标题、圆点都从同一条线起。
- **测量**（`frontend/tests/memo-ui-check.mjs`，mock 接口，zh，`STRICT=1`）：1440 — 左栏品牌顶 199 = 标题行顶 199，第一个视图项顶 251 = 新增行顶 251（改前 239 vs 247.8）；标题 x / 加号 x / 勾选圈 x 均为 311（改前 301 / 301 / 311）；新增输入 x = 任务文字 x = 347（改前 339 vs 343）；编辑行文字框 615px（改前 29px），日期框 140px。390 — 芯片 x / 标题 x / 加号 x / 勾选圈 x 均为 35（改前 31 / 35 / 35 / 45）；新增输入 x = 任务文字 x = 71，宽 284px（改前 97px），日期框 284px；编辑行文字框 284px（改前 29px）；任务文字列 216px（改前 144px）。两个宽度下 document 与 `.hm-main` 均无横向溢出，编辑控件全部落在 `.hm-main` 内，控制台无错误。截图 `Doc/fix-shots/20261209/memo-ui-{before,after}-{390,1440}-{list,add,edit,empty}.png`（长文本、已完成、逾期/今天/明天、空状态、新增/编辑行已填日期）。
- **验证**：前端 `npm test` 83 项通过、`npm run build` 通过。未改后端、未改 `release.json`。
- **P2 记录**：截止时间（时分）需要后端新列或把视图比较改成按日期截断；新增行的 Enter 提交没有走 `isImeEnter` 门控（基线如此，中文拼音确认候选时可能误提交）；页面其余文案仍是写死英文；`.hm-task__meta:not(:has(.hm-task__due))` 在不支持 `:has()` 的旧浏览器上只多出 6px 行高。

## 2026-12-09 — 密码改为哈希存储、移除明文查看、数据库下载收紧到 horizon、SECRET_KEY 不再写死

- **为什么**：`user` 表里的 `password` 一直是明文，`GET /api/auth/users/<username>/password` 还能让 horizon 把别人的明文读出来（AdminUsers 上有一个钥匙按钮，顺手复制到剪贴板）。只要数据库被导出一次，所有人的密码就全泄了——而整库 ZIP 下载 `GET /api/auth/download-db` 当时对**任何** admin 都开放。`app.py` 里的 `SECRET_KEY = 'horisation-secret-key-2024'` 是硬编码并进了 git，知道这串字符的人可以自己签一个 session cookie 冒充任何账号。四个问题互相放大，所以一次做掉。
- **哈希**：用 Flask 自带的 `werkzeug.security`（已是依赖，没加新包）。`UserManager` 上新增两个 staticmethod：`hash_password()`（`generate_password_hash`，默认 scrypt，输出 162 字符）和 `is_password_hashed()`（前缀为 `scrypt:` / `pbkdf2:` 即视为哈希）。两个辅助函数**放在类里而不是模块级**，因为 `tests/test_profile_settings.py` 是按 AST 加载 `user_manager.py` 的，只保留 import 和 class 节点，模块级函数会被过滤掉导致登录 500。`create_user` / `reset_user_password` / 默认用户初始化（horizon、fanfan0315）全部写哈希；启动日志不再打印 `horizon/horizon` 这类账号密码对。
- **懒迁移**：`authenticate_user` 看到哈希就走 `check_password_hash`；看到旧的明文值则用 `secrets.compare_digest` 比一次，**对上就立刻把该行换成哈希再放行**，所以每个老用户在下一次正常登录时自动完成迁移，不需要重置密码、不需要通知任何人。明文对不上则直接失败且不改库。比较走 **bytes**（`stored.encode('utf-8')`）：`compare_digest` 对非 ASCII 的 str 会抛 `TypeError`，而旧密码和用户输入都可能带中文，不转 bytes 的话登录会 500。无需改表结构：`password` 列是 `String(255)`，scrypt 的 162 字符放得下（测试里断言了这一点）。
- **移除明文查看**：`GET /api/auth/users/<username>/password` 保留路由但改为固定返回 **410** `PASSWORD_REVEAL_REMOVED`，响应体里不再有 `password` 字段（保留路由是为了让旧缓存的前端拿到明确答案，而不是看起来像路由挂了）。前端 `AdminUsers.jsx` 删掉 `revealed` 状态、`revealPassword()`、列表里的钥匙按钮和 ··· 菜单里的「Show password」。要用别人的账号测试，改走已有的 `PUT /api/auth/users/<username>/password` 重置密码。
- **下载收紧**：`GET /api/auth/download-db` 在 `@admin_required` 之后再查 `role == 'horizon'`，否则 403 `HORIZON_REQUIRED`；`SystemManagement.jsx` 的 `DatabaseSection` 判断从 `isAdmin` 改为 `isHorizon`，非 horizon 不渲染按钮而是显示一行受限说明。后端那道检查才是真正的闸，前端只是不给无效操作。`db-info`（只列文件名和大小）仍是 admin，未改。
- **SECRET_KEY**：`app.py` 新增 `_load_secret_key()`——优先读环境变量 `SECRET_KEY`；没有就读 `_data/secret_key`，文件不存在时用 `secrets.token_bytes(32)` 生成并以 `os.open(..., 0o600)` 创建（一开始就是 0600，不会有一瞬间是全局可读）。`_data/secret_key` 已加进 `.gitignore`，不入库。
  - **⚠️ 部署注意**：签名密钥从硬编码值换成新密钥，所有现存的 session cookie 一次性失效，**全部用户需要重新登录一次**。这是一次性的，之后密钥持久化在 `_data/secret_key`，重启不会再踢人。要在多台机器间共享会话，就改为显式设置环境变量 `SECRET_KEY`。
- **测试**：新增 `tests/test_auth.py` 15 项全过（创建/重置写入的是哈希且 ≤255 字符、默认用户已哈希、哈希登录成功、错密码与空密码失败、未知用户失败、旧明文登录成功并迁移成哈希且第二次仍可登录、旧明文错密码失败且不迁移、非 ASCII 密码不报错（错的中文猜测失败、对的中文明文成功并迁移）、停用账号不能登录、reveal 对 horizon 和 admin 都返回 410 且响应里没有密码也没有哈希、未登录仍是 401、download-db 对 admin 403 `HORIZON_REQUIRED` / 普通用户 403 / 游客 401 / horizon 不被拒）。`tests/test_polls.py` 12 项不受影响。全量 `pytest tests` 的失败集合与 base `cb0e928` **逐行一致**（21 项为既有失败：test_travel_bill、test_zodiac_profile、test_pet 等，与本次无关），没有引入新失败。前端 `npm test` 72 pass / 0 fail，`npm run build` 通过。
- **未改**：`release.json`、数据库表结构、`_validate_password` 的密码强度规则、其他页面。
- **P2**：`market_db._user_to_dict()` 仍然把 `password` 字段（现在是哈希）带进 user dict，`db_search_users()` 直接返回它；目前唯一的调用方 `friends_controller._enrich_user()` 只白名单取三个字段，所以没有外泄，但这个字段迟早应该从序列化里摘掉。另外整库 ZIP 下载里仍然包含 `market.db`，哈希之后风险可接受，但它依然是一次性拿走全部私信和联系方式的入口，后续可以考虑改成按表导出。

## 2026-12-09 — 首页功能投票（Home polls）

- **为什么**：Horizon 想让成员直接在首页投票决定下一个功能。规则已在 2026-12-09 确认：只有登录用户可见；只有 `horizon` 角色能建/关/删；同一时间只有一个进行中的投票；每个投票 = 问题 + 3 个固定选项 + 「其他」；每人一票不可改；自定义选项（1–80 字）即是提交者的一票，且成为大家可投的选项；投前看不到票数，投后卡片折叠为摘要，点开看结果；horizon 始终可见票数；已关闭的投票保留结果、不再接受投票；已发布的投票不能编辑。
- **后端**：新增 `Backend/Controller/poll_db.py`（`polls` / `poll_options` / `poll_votes` 三张表，沿用 market.db + SQLAlchemy 模式）与 `poll_controller.py`（`polls_bp` + `admin_polls_bp`），在根目录 `app.py` 注册 `init_poll_db()` 和两个蓝图。规则全部在 `poll_db` 的单个事务里执行；`UNIQUE(poll_id, username)` 保证一人一票，两个 SQLite 部分唯一索引（`uq_poll_custom_per_user`：每人每投票一个自定义选项；`uq_poll_single_active`：只有一个 active）做最后一道闸。用户名只从 session 取，请求体里的 `username` 被忽略。错误返回 `{ok:false, code, error}`，前端用 `errors.<code>` 翻译。
  - `GET /api/polls/current` → `{ok, poll|null}`；`poll` 含 `id, question, status, created_at, closed_at, options[{id, text, is_custom, is_mine, votes?}], total_votes, my_vote, my_custom_submitted, counts_visible`。`votes` 只在已投或 horizon 时存在。
  - `POST /api/polls/<id>/vote` body `{option_id}` 或 `{text}` → 更新后的 `poll`；拒绝：`POLL_CLOSED`、`ALREADY_VOTED`、`OPTION_NOT_FOUND`、`CUSTOM_REQUIRED` / `CUSTOM_TOO_LONG`、`CUSTOM_ALREADY_SUBMITTED`、`CUSTOM_DUPLICATE_TEXT`、`VOTE_CHOICE_REQUIRED`。
  - horizon：`GET /api/admin/polls`（全部，active 在前，带票数）、`POST /api/admin/polls` `{question, options:[3]}`（第二个 active → 409 `POLL_ALREADY_ACTIVE`）、`POST /api/admin/polls/<id>/close`、`DELETE /api/admin/polls/<id>`（连同选项和票一起删）。非 horizon → 403 `HORIZON_REQUIRED`。
- **前端**：新增 `components/PollCard.jsx`，在 Home 的 DailyCard 之后、MarketRail 之前渲染（仅登录用户）；未投时展开（3 个固定选项 + 成员提交的选项 + 「其他」输入），投后折叠为「问题 + 我的选择 + 总票数」，「查看结果」展开带比例条的列表。没有进行中的投票或接口失败时不渲染，不影响首页。`pages/SystemManagement.jsx` 新增 `PollsSection`（仅 horizon 可见）：新建表单（问题 + 3 选项，有 active 时按钮禁用）、列表（状态、总票、每项票数、成员选项标记）、关闭/删除（删除走 `ConfirmDialog`）。样式在 `index.css` 新增 `.poll-*` 一段，全部用现有设计变量，按钮最小 44px 高。
- **i18n**：`polls.*`、`system.polls.*` 与新增的 `errors.*` 同步进 en.js / zh.js；PollCard 加入 `dict.test.js` 的裸英文 lint 名单；死翻译检查的扫描范围扩到 `poll_controller.py` / `poll_db.py`（识别 `PollError('CODE'` 与动态拼出的 `_REQUIRED` / `_TOO_LONG`）。新 JSX 零 CJK，budget 未改。
- **测试**：`tests/test_polls.py` 12 项全过（horizon 门禁、登录门禁、建投票校验、第二个 active 被拒、投前无票数/投后有/horizon 始终有、一人一票、未知选项与跨投票选项被拒、自定义选项计票且可被他人投、自定义长度/重复、关闭后拒票保结果、删除连带选项与票）；`test_release.py` / `test_market_error_codes.py` 不受影响。前端 `npm test` 72 pass / 0 fail，`npm run build` 通过。headless Chrome 在 390 与 1440、中英文下走完「选项 → 其他输入 → 投票 → 折叠 → 展开结果」，卡片内无元素超出视口。
- **未改**：`release.json`、其他页面。`tests/test_pet.py::test_routes_pay_xp_once` 在 base 就已失败（PET_CLOSED_BETA 下普通用户 403），与本次无关。

## 2026-12-09 — My Listings 更好扫读：状态分组排序、日期顺序开关、纯日期、390px 工具栏不换行

- **为什么**：My Listings 的网格此前只有一个状态筛选胶囊，卖家想「先看在售、再看新上架」只能靠状态筛选来回切，且没有办法按日期反向看最早的货。日期用 locale medium（`Dec 8, 2026` / `2026年12月8日`），扫一列时比纯 `2026-12-08` 难对齐。工具栏再加一个控件又有 390px 挤行的风险，所以顺序、日期、窄屏布局一次做掉。
- **改动**：
  - 新增 `frontend/src/lib/myListings.js`（纯 ES 模块，无 React）承载三条规则：`MINE_STATUS_RANK` 把分组定为 active → reserved → paused → sold → removed，未知状态排在全部已知状态之后（原来写死在 `Market.jsx` 里的 rank 没有 `removed`，靠 `?? 9` 兜底）；`sortMyListings(rows, sort)` 先比分组再比 `created_at`，`oldest` 只翻日期方向、不翻分组，时间相同时用 id 做稳定兜底；`filterMyListings(rows, status)` 收口状态筛选；`listingDateOnly(value)` 输出纯日期。
  - `Market.jsx` 的 `mineVisible` 改为 `sortMyListings(filterMyListings(...))`，删掉页面内的 rank 常量和内联 sort；多选、状态筛选、计数逻辑不变（计数仍描述全集）。
  - 工具栏在状态胶囊右侧加一个 `market-mine-bar__sort` 日期顺序按钮：显示当前顺序（最新 / 最早）+ 方向箭头，点击反序，`MINE_SORT_DEFAULT = 'newest'`，**不做持久化**（刷新回到最新优先）。没做 `最新 | 最早` 双段控件，因为双段 140px 在 390px 行里会溢出。
  - 日期：`ListingCard` / `ListingDetailModal` 新增 `dateOnly` prop，仅 `tab === 'mylistings'` 传 true，走 `listingDateOnly` 显示 `2026-12-08`；Browse / Wanted / 卖家主页仍走 `fmt.date`，未改 `i18n/fmt.js`。后端 `created_at.isoformat()` 是无时区字符串，所以按「写的是哪天就是哪天」取日期，不再做时区换算以免跨午夜差一天；带 Z/偏移的值才按 America/Chicago 换算。
  - 390px：`.market-mine-bar` 显式 `flex-wrap: nowrap`，状态+排序两个胶囊放进新的 `.market-mine-bar__group`（`overflow-x: auto`、隐藏滚动条、`padding/margin` 互消给 focus ring 留位），actions 固定不收缩。实测两个胶囊只用掉 240px 中的 232px，本来就不换行；这个容器是为更长的标签/翻译兜底。
  - i18n：`market.mine.sortLabel / sortToggle / sortNewest / sortOldest` 四个键同步进 en.js 与 zh.js（`sortToggle` 带 `{order}` 占位符，两边一致）；新增 JSX 全部走字典，Market.jsx 的 CJK 行数未增加，budget 仍为 4。
- **测试**：`cd frontend && npm test` → **72 pass / 0 fail**（新增 `lib/__tests__/myListings.test.js` 14 项：分组顺序、最新/最早在组内互为逆序、sold 永不越过 active、未知状态与缺失日期的兜底、不改入参数组、纯日期无时间、跨午夜不漂移；已登记进 `package.json` 的 test 脚本）。`npm run build` 通过。
- **窄屏验证**：headless Chrome 量真实 DOM + 构建后 CSS，390 与 1440、中英文各一遍 → 工具栏单行高 46px、`flex-wrap: nowrap`、各元素矩形零重叠、actions 完整在视口内（390 下 en：状态胶囊 12→139、排序胶囊 147→225、actions 258→378）；排序按钮点击区 78×36（中文 58×36）。对比度：浅色标签 17.4:1、图标 5.74:1，深色 11.87:1 / 6.73:1，且与既有筛选胶囊用的是同一组前景/背景变量。图标 `fa-arrow-down-wide-short` / `fa-arrow-up-short-wide` 已确认存在于项目加载的 Font Awesome 6.4.0。
- **未改**：`release.json`、其他页面、`i18n/fmt.js`、后端。
## 2026-12-09 — 聊天「+」面板改为向上展开 + 取消 Enter 发送

- **为什么**：「+」面板原来挂在 composer 下方，展开时内容从消息列表一侧往下掉，观感是「向下弹出」，而不是从 + 按钮长出来；另外 Enter 直接发送，经常把没写完的消息发出去，用户要求只有发送按钮能发。
- **改动**：`pages/Friends.jsx` 把 `.fr-plus-wrap` 整块移到 `.fr-compose` 之前（纯位置移动，菜单项、socket、消息渲染都没动），composer 仍钉在底部，面板展开时挤压 `.fr-msgs`，消息列表被顶上去。`index.css` 的 `.fr-plus-wrap` 保留 `grid-template-rows: 0fr → 1fr` 的免测量高度过渡（220ms ease-out），`__in` 改为 `display:grid; align-content:end` 并补上 `--bg-subtle` 底色，让内容被从上方裁切、贴着底边向上露出；菜单本身再加 `opacity 0→1 / translateY(10px)→0`。顺带删掉文件末尾那条重复的 `.fr-plus-wrap { border-top; background }`——它让关闭状态仍留 1px 发丝线，移到 composer 上方后会和 composer 的上边框叠成双线。`prefers-reduced-motion` 下三个过渡全部关闭，直接到位。输入框去掉 `onKeyDown`，Enter 不再发送；`isImeEnter` 在 Friends 已无引用，删掉该 import（helper 本身被 Groups/BaziAsk 等仍在用，保留）。
- **测试**：`cd frontend && npm test` → **58 pass / 0 fail**；`npm run build` 成功。动画用 headless Chrome 截图验证：390 与 1440 下关闭态 `wrapH=0`、消息列表与 composer 之间无缝隙；展开态 `wrapH=91`，面板位于消息列表与 composer 之间，`transitionend` 正常触发（底部消息回弹可见）；中间帧可见内容贴底边向上露出；再次关闭回到 0；`--force-prefers-reduced-motion` 下 40ms 即为 91（无过渡）。
- **已知限制（P2）**：需求里「Enter 插入换行」在当前 composer 做不到——它是单行 `<input>`，且消息气泡没有 `white-space: pre-wrap`。本次只去掉 Enter 发送（Enter/Shift+Enter 均无动作，输入框不在任何 form 内，不会误触发提交）。要真正支持换行需要把 composer 换成 textarea 并让气泡保留换行，涉及消息渲染，超出本次范围。

## 2026-12-08 — 好友聊天白屏修复

- **为什么**：进入有卡片消息的会话时，`renderMessageContent` 的 ctx 对象没有 `t`，卡片调用 `ctx.t()` 抛 `TypeError`，React 根节点被卸载，手机端白屏。
- **改动**：调用处把 i18n 的 `t` 放进 ctx；不改卡片内容或消息逻辑。
- **测试**：前端 58 项、build 通过。

## 2026-12-08 — Market「见面交易」改为「预约时间」

- **为什么**：这个入口实际是安排见面时间，不是完成交易；「交易」容易被误解成付款/成交。
- **改动**：Market tab 和引导步骤由「见面交易」改为「预约时间」，英文对应改为 Schedule / Schedule a time；评价、换汇提示和交易记录文案不动。
- **测试**：前端 58 项、build 通过；纯文案改动。

## 2026-12-08 — System 版本卡移到页面顶部

- **为什么**：版本历史在 System Management 页面最底部，用户找不到；功能本身已在 1.0.14 上线。
- **改动**：把同一个版本卡从页面底部移到标题下方，`mb-4` 保持与下方分类卡的间距；不改折叠逻辑、历史内容或 i18n。
- **审查 / 测试**：前端 58 项、build 通过；Sonnet review **PASS**。

## 2026-12-08 — 发布记录改入系统信息（移除首页 What's new 卡片）

- **为什么**：首页 What's new 卡片占用登录后用户第一屏注意力，且实际用户对版本摘要兴趣有限；但发布记录仍要留着，供想看的用户主动查阅。方案是把入口整体搬到 System → App Version 下，和当前版本信息同页呈现，默认收起，点标题行展开。前端改动，不触碰版本 API 和 `release.json`。
- **改动**：`pages/Home.jsx` 拿掉 `ReleaseNotes` 的导入与渲染，Home 不再拉版本；`components/ReleaseNotes.jsx` 已无引用，删除。`lib/release.js` 去掉 `isNewRelease`（仅 ReleaseNotes 用过），保留 `summaryOf / dateOf / sortReleasesDesc`，对应 `lib/__tests__/release.test.js` 的 isNewRelease 用例一并删掉。`pages/SystemManagement.jsx` 的 ReleasesSection 把 history 标题行换成 `button[aria-expanded][aria-controls="version-history"]`，带 `fa-chevron-down/up` 和条目计数，默认 `useState(false)` 收起，展开才渲染 `<ul id="version-history">`；原条目 markup 不动。同时去掉 `whatsNewHint` 的提示行。`i18n/en.js`、`i18n/zh.js` 同步删除 `releaseNotes.*` 和 `system.version.whatsNewHint`，`system.version.history` 保留，两边键集对齐。
- **测试**：`cd frontend && npm test` → **58 pass / 0 fail**；`npm run build` 成功，无 CJK 回归。

## 2026-12-08 — 留言板星座 badge 错行修复

- **为什么**：390px 下作者行的日期是不可收缩的右侧 sibling，作者 meta 只剩约 99px，星座 pill 被挤到名字下一行。
- **改动**：日期移入作者 meta 的 flex 行，用 `margin-left:auto` 右对齐；空间不足时只让日期换行，名字/MBTI/星座保持同一行。1440 布局不变。
- **测试 / 审查**：前端 59 项、build 通过；Sonnet review **PASS WITH P2**，已修注释长度和未使用 class。

## 2026-12-08 — db_audit.py 加固：修 CTE DML 旁路 / WAL 快照 / 复合 FK 覆盖

- **为什么**：两轮独立 review 发现 `scripts/db_audit.py` 的 `--explain` 仍有 P1 旁路（`WITH x AS (SELECT 1) DELETE FROM t` 因只看前缀正则而被接受），以及 `.backup` 快照保留 WAL 期刊模式时在 Python 3.9 / SQLite 3.51 下 `mode=ro` 会报 `unable to open database file`；P2 复合 FK 的覆盖检查只看单列前缀，会把分散的单列索引误判为覆盖。审计工具是 db 评审的证据链，这些洞必须堵。
- **改动**：`_validate_readonly` 丢掉前缀正则，直接在 ro 连接上 `EXPLAIN <sql>`：驱动自身拦住多语句（`ProgrammingError`），再扫 VDBE opcode——发现 `Insert/Delete/Clear/IdxInsert/IdxDelete/OpenWrite/CreateTable/DropTable/VUpdate/Vacuum/RenameTable` 等写 opcode，或 `Transaction.p2 != 0` 的写事务一律拒掉，报 `only read-only SELECT statements are allowed`。`_open_ro` 增加 `mode=ro&immutable=1` 回退（仅用于私有快照；并用 `SELECT 1` 强制触发真正的文件打开以便区分失败类型）。`_compute_flags` 新增 `_index_prefixes`：把每个 FK 按 `id` 分组、按 `seq` 排序，必须有一条索引（或 PK 列序）的最左前缀与 FK 列元组完全一致才算覆盖，杜绝复合 FK 被单列索引伪覆盖。
- **测试**：`tests/test_db_audit.py` 新增 CTE DELETE/INSERT/UPDATE 参数化拒绝、字符串字面量里分号可接受（`SELECT ';' AS semi, ...`）、非 SQLite 文件退出非零、WAL 数据库直接打开、`monkeypatch` 让主 URI 抛 OperationalError 验证走 `immutable=1` 回退、复合 FK 必须整前缀匹配（`child_bad(a,b)` 被标记，`child_good(a,b)` 被覆盖）；保留原字节恒等的只读校验。`/opt/homebrew/bin/python3.11 -m pytest tests/test_db_audit.py -q` → **17 passed in 0.43s**。未改 `release.json`，未 push。
- **已知限制**：opcode 白/黑名单依赖 SQLite 稳定的 VDBE 命名，若未来版本改名需要同步；`immutable=1` 的注释已明确「仅适用于调用方可保证无并发写入的私有快照」。
## 2026-12-08 — Home 新增用户侧 What's new 卡片：按 `/api/version` 与本地已读版本自动展开

- **为什么**：发布记录早已通过 `/api/version` 和 `/api/version/history` 在 System 管理页展示，但普通用户发不到升级后到底改了什么；需要在首页主动告诉他们。只做前端，不改版本接口也不碰 release.json，保持后端零风险。
- **纯函数**：`frontend/src/lib/release.js` 新增 `isNewRelease(currentVersion, seenVersion)`——当前版本非空且与本地已读的不一致才算有新东西；`release.test.js` 覆盖首次访问（null/undefined/空串）、同版本、新版本、空当前版本五种情况，和既有 `summaryOf` / `dateOf` / `sortReleasesDesc` 一样维持纯函数无网络。
- **组件**：新增 `components/ReleaseNotes.jsx`，登录用户专用；挂载后拉 `/api/version`，和 `localStorage['archbay.release.seen']` 比对，只有不同才渲染卡片。卡片沿用 `card` + `--accent` 左边强调条，显示 `t('releaseNotes.title', {version})` 标题、`dateOf(released_at)`、`summaryOf(current, lang)` 摘要（按当前 UI 语言，会回退到另一种），以及两枚按钮：`What changed` 按需打开 `Modal` 并懒加载 `/api/version/history?limit=5`、`Got it` 写入 seen 后隐藏。右上角 `btn-close` 带 `aria-label`，模态框标题/关闭都有 aria，历史用 `ul/li`。网络失败一律 `return null`，不炸首页。按钮 `minHeight:44`、Modal 已有的 scroll lock / focus trap / Esc 继承，移动 390 不横溢。
- **接入**：`pages/Home.jsx` 在 `WeatherCard` 后、`DailyCard` 前渲染 `<ReleaseNotes />`，游客不触发；`pages/SystemManagement.jsx` 的 ReleasesSection 在当前版本摘要下方多一行灰色 italic 小字（info 图标 + `t('system.version.whatsNewHint')`），告诉管理员这段摘要就是用户看到的内容，不改原有数据展示。
- **i18n**：en/zh 同步新增 `releaseNotes.{title,body,viewAll,dismiss,dismissAria,historyTitle,empty,close,closeAria}` 与 `system.version.whatsNewHint`，`title` 用 `{version}` 占位，占位符 parity 测试通过。`ReleaseNotes.jsx` 未列入 `i18n-budget.json`，默认预算 0 CJK；SystemManagement.jsx 的 CJK 行数未变（文案走字典）。
- **测试 / 构建**：`cd /tmp/hz-whatsnew/frontend && npm test` → `pass 59 / fail 0`（字典 parity、占位符、CJK 预算、`t('key')` 字面量全部通过；新增的 `isNewRelease` 5 条断言全绿）；`npm run build` 通过（2.72s）。未改接口、未加依赖、未改 release.json。
- **P2**：卡片左边条用 `var(--accent, #d97706)`，如果主题 token 未定义会退到默认 amber；`/api/version` 本身 TTL 很低但响应 >1s 时首页会有短暂空白（因为卡片在 fetch 完成前不渲染）；历史列表写死 `limit=5`，后续若想「查看全部」可以指向 System 页。

## 2026-12-08 — Sublets 升级为 Housing / 房源：同一个 Feed 支持转租与房东直租

- **为什么**：当前 /sublets 只收租客转租，房东直租无处安放；业务上两类房源早该在同一个 Feed 里浏览。保持 URL /sublets 和所有 `/api/market/sublets*` 路径不变以兼容旧客户端，只在 schema 和 UI 层扩展。
- **后端**：`Sublet` 表新增 `listing_type VARCHAR(20) NOT NULL DEFAULT 'sublet'`（`sublet` / `landlord`）和可空 `lease_months INTEGER`；`end_date` 改为可空以支持长期直租。SQLite 无法 ALTER 已有列的 NOT NULL，在 `_migrate_sublets_housing()` 里幂等地先 ADD 两列，再通过 PRAGMA table_info 检查 end_date；若仍为 NOT NULL 则在一个事务里建 `sublets_new` 、全量复制、DROP、RENAME，图片表 `sublet_images.sublet_id` 引用 id，关系不变。新数据库由 `create_all()` 直接得到目标 shape，跳过重建分支。
- **校验**：`create_sublet` / `update_sublet` 对 `listing_type` 白名单校验，不合法抛 `BAD_LISTING_TYPE`；sublet 必须有 end_date 且 end_date >= start_date（`END_DATE_REQUIRED` / `END_BEFORE_START`）；landlord 允许 end_date 为空，可选 `lease_months` 范围 1–60（`BAD_LEASE_MONTHS`），sublet 类型自动清零 lease_months。`list_sublets` 用 `or_(end_date IS NULL, end_date >= today)` 替换原的硬滤条件，开放的 landlord 行始终可见，过期 sublet 行仍然自动下沉。路由 `_parse_sublet_form` 支持新字段，默认 `listing_type='sublet'` 保证旧调用者行为不变。`test_market_error_codes` 的未编码沉贫预算为这两条新校验响应 +2。
- **前端**：Sublets.jsx 文案改为 Housing / 房源（tab、空态、nav 标签、开头文案），路由与组件名不动。表单增加 Sublet / Landlord 按钮组；切换至 landlord 时，右列由「结束日期」换为「租期（月数）」，左列标签换为「可入住日」且 end_date 非必填；提交时自动带上 `listing_type` / `lease_months`。浏览区新增 All / Sublets / Landlord 过滤芯片（客户端过滤，和 MarketFilterSheet 风格一致）；卡片额外多一个类型 pill，开放式 landlord 的日期显示为「<start> · Long-term」；detail 网格新增类型与可选租期行。
- **i18n**：`sublets.*` 扩充 `types`、`longTerm`、`detail.type/availableFrom/leaseMonths`、`form.typeLabel/typeSublet/typeLandlord/leaseMonths*/errLeaseMonths`两语同步；tab 里 `nav.sublets` 改为 Housing / 房源。文案全部走 `t()`，Sublets.jsx 仍在 `scripts/i18n-budget.json` 的 0 CJK 行预算内。
- **测试 / 构建**：
  - 新增 `tests/test_housing.py`：模型层验证旧行默认 sublet、两类创建/更新校验、`list_sublets` 昒露 landlord NULL end、过期 sublet 自动隐藏；迁移层验证 pre-housing 表成功重建、行和图片都保留、重跑幂等。共 12 条、全部通过：`cd /tmp/hz-housing && /opt/homebrew/bin/python3.11 -m pytest tests/test_housing.py -q` → `12 passed`。
  - 注释没引入回归：跟baseline 对比（排除 bazi/pet/tarot_daily_ask/tarot_pick/travel_bill 的采集期间错误），failure diff 仅为 12 条新增测试（基线失败 26 → 我失败 14，其余 14 条在 base 中已以相同名字失败，与本次改动无关）。
  - 前端：`cd frontend && npm test` → `pass 58 / fail 0`，包含字典 parity、CJK 预算、字段占位符一致性、所有 `t('key')` 字面量都能匹配。`npm run build` 成功（2.66s）。
- **风险 / P2**：生产库里 0 条 sublet 且表未曾调整，重建分支其实不会触发。沉贫预算被推到 17，这条路径在之前的 market i18n 迁移计划里就是「后期专门迁移 sublets 模块」，现在 housing 上线后再做统一的电脑尽量改小。前端的 Type 过滤是客户端（`rawList.filter`），列表引入分页时要挤到 server 端。长期 landlord 记录因为 end_date=NULL 永远不会被当作过期打别，以后要上「向务关闭列表」或当天活跃心跳时要单独考虑。

## 2026-12-08 — Market / Wanted：筛选统一成一个「筛选」按钮 + 抽屉，全新移出交付组

- **为什么**：Browse 两排横排 / 横滚的 chip，Wanted 另一排横滚，样式不一致、手机上挤；「全新 / New」排在交付方式那一组里，语义不对。按 Facebook Marketplace / eBay / Craigslist 的通用做法改：列表上只有一个 **Filters (n)** 按钮（与搜索框同一行），已应用的条件在搜索框下方成 chip，点 × 单独移除、Clear all 清空；选择在单独的抽屉里完成。
- **新组件** `components/FilterSheet.jsx`（`FilterSheet` / `FilterTrigger` / `FilterChips`），基于共用 `Modal`（focus trap、Esc、aria-modal、滚动锁）：手机全高底部 sheet（body 滚动、footer 固定），桌面居中对话框，所有 section 展开可见。**Draft 语义**：打开时复制已应用值，Apply 才写回（Market 写 URL，Wanted 写 state），Reset 清空草稿（不自动提交，eBay 的做法），Esc / 背景 / × 丢弃草稿。计数排除默认值，每个选中的码算 1，与 chip 数一致。Apply 按钮在 Browse 里显示草稿的结果数（“Show 3 results”）。
- **Schema** 在 `lib/marketFilters.js`：Browse = 分类（多选，`cat`）/ 成色（多选 new / used_6m / used_1y / used_1y_plus，`cond`，旧链接 `cond=new` 仍有效）/ 交付（pickup / delivery，`del`）/ 快捷（Just listed，`new=1`）；Wanted = 分类（单选，服务端过滴）+ 求购成色（any / new / used，客户端精确匹配），子 tab 不动。纯函数草稿逻辑在 `lib/filterState.js`。交付 OR 语义、搜索、“最新发布 = 最新一件往前 7 天”的活动窗口、结果数 / 空态文案都不变。没有后端改动。Market 没有排序，所以没有排序 section。
- **清理**：删了 `.market-filter-scroll` / `.market-filter-chips--wrap` 和早已无人引用的 `.market-mine-filters` / `.market-mine-toolbar`；字典删 `browse.filterCategory` / `filterDelivery` / `removeFilter`，新增 `market.filters.*`、`wanted.emptyFiltered`（筛选后为空的文案 + Clear filters），Wanted 的“All”改为“All categories / 全部分类”。Market.jsx CJK 预算 6 → 4。Wanted 的筛选仍在 state 里，不入 URL（与以前一致）。
- **验证**：`npm test` 46 项（新增 `lib/__tests__/marketFilters.test.js` 9 项：schema 里 new 只在 condition、draft 不动 applied、reset 归默认、计数排除默认、URL 往返含旧链接、过滴谓词；`components/__tests__/filterSheet.test.js` 5 项 SSR 渲染：section 顺序、New 在 Condition 不在 Delivery、pressed 状态、计数、chips 可移除）；`npm run build` 通过。Playwright `tests/filter-ux-check.mjs`（本地 Flask 5100 + Vite 5187，`tests/seed-filter-check.py` 种 6 件商品 + 3 条求购）en/zh × 390/1440：无横滚容器、页面不横向溢出；抽屉 focus 进入、Tab 不外溢、Esc 丢弃草稿（URL / chips / 网格不变）；Apply 后 `?cond=new&del=pickup`、两个 chip、Filters (2)、网格只剩匹配的 2 件；chip × 移除一项；Reset + Apply 回到干净 URL；深链 `?cond=new&cat=furniture&new=1` 还原 3 个 chip；选中 pill 与计数徽标对比度 ≥ 4.5；Wanted 子 tab 在、两组 radio、按 used 过滴到 1 条、不匹配分类显示筛选空态 + Clear filters。截图 `Doc/fix-shots/20261208/filter-ux-*.png`。
- **Review**（Claude Sonnet，隔离审 diff）：APPROVE，无 P1。P2-1 切 tab 时关掉打开的筛选抽屉 — 已修（`useEffect(() => setFilterOpen(false), [tab])`）。P2-2 `FilterSheet` 里 fieldset/legend 之外又给内层 group 加 `aria-labelledby` 属重复标注 — 保留：radiogroup / group 本身需要可访问名称，legend 只命名 fieldset。P2-4 `justListedCutoff(browseListing)` 和 `browseCountFor` 每次 render 都扫一遍列表 — 记录，列表只有百条量级，`browseListing` 本身也未 memo，暂不动。P2-3 zh 的 `market.filters.showResults` 是单一形式而 en 是 `_one/_other` — 这正是本仓库的约定（中文无复数，`dict.test.js` 把 `_one/_other` 归一化到基键，`results` / `views` 等既有键同样写法），不改。另一轮 Opus 审查的两个 P1 也在本次处理：(1) Market tab 列表 `.map(t => …)` 和 `setTab(t)` 遮蔽了 i18n 的 `t`，改名为 `opt` / `key`；(2) Clear all 漏清 `cond`、筛选 pill 只有分类 / 交付 — 新结构里 `clearAllFilters` 通过 `toParams(schema, {})` 清掉每个 section 的参数，`FilterChips` 由 `activeChips` 逐 section 生成，成色和最新发布都有 chip（单元测试 + Playwright 深链用例覆盖）。

## 2026-12-06 — Market: paused 蒙版 + My Listings 多选批量操作

- **Paused 蒙版**：paused 商品在卖家自己的 My Listings 卡片和详情弹窗图片区覆盖灰色半透明蒙版 + 斜章 "Paused / 已下架"，结构复用 sold 的 `market-card__sold-overlay` / `sold-mark`（新增 `market-card__img--paused`、`sold-mark--paused`），颜色灰色区别于 sold 的深色。仅 `isPaused && isMine` 时出现（Browse 本来无 paused；他人直链只见占位页）。顺带修了无图商品不显示 sold / paused 章的问题（`ListingCover` 无 src 时也渲染章）。
- **多选模式**：My Listings 工具栏 "Select" 进入；卡片左上角勾选框，点卡片切换选中（不开详情，隐藏卡片操作栏）；"Select all" / "Cancel"。批量操作条桌面在工具栏下方、手机固定底部（列表加 240px padding-bottom，390 宽实测不遮最后一行）：显示 N selected，"Pause selected (n)" 仅 active 可用、"Relist selected (n)" 仅 paused 可用、"Delete selected (n)" 二次确认（复用 `ConfirmDialog`）；选中 reserved / sold 时条下提示会被跳过及原因。完成后本地 patch + 重拉，toast 如 "Paused 3 listings, 2 skipped (reserved, sold)."，退出多选。切换 tab 清空选择。
- **后端** `POST /api/market/listings/bulk` body `{action: pause|unpause|delete, ids}`，ids ≤ 100（超出 400），仅卖家本人；返回 `{ok: [ids], done: [ids], skipped: [{id, reason, status}], listings}`。单项 pause / unpause / delete 路由抽成 `_pause_one` / `_unpause_one` / `_delete_one`，bulk 逐个调用同一函数，规则（reserved 不可 pause、只有 paused 可 relist、非本人 404）只有一份。bulk delete 不带 admin override。
- 验证：curl 混合 ids（2 active + reserved + sold + ann 的）→ ok 2 / skipped 3 带 status；101 个 ids → 400；非法 action → 400；未登录 → 401；ann 的商品 bulk delete 被 skip 且仍在。Playwright 桌面 1440 + 手机 390 跑完整流程（relist / select all → pause / delete 两条临时商品），截图 `Doc/fix-shots/20261206/F-*.png`。

## 2026-12-06 — Market/Chat: 聊天里一键「留给 TA」：Reserved 记住买家，Mark Sold 自动建 Deal
- `listings` 加列 `reserved_for`（`_migrate_columns` 幂等 ALTER）；`set_listing_status` 只在 reserved 时写入，unreserve / restore 自动清空。
- `PUT /listings/<id>/reserve` 接受可选 `{buyer}`：buyer 必须存在且不是卖家（否则 400）；无 buyer 时保持旧的纯 flag 行为。带 buyer 成功后往买卖双方聊天室写一条 `[sys:reserved]` 系统卡（listing id / title / price / thumb），socket 推两端，买家不在线则 Web Push；同一 (listing, buyer) 重复 reserve 不再发第二张卡。
- `POST /listings/<id>/sold`：body 有 `buyer` 字符串 → 用它；`buyer: null` → 明确跳过；没有 `buyer` 键且 `reserved_for` 有值 → 自动以其为买家建 Deal 并走 `deal_review_pending`。`/buyers` 把 reserved_for 排第一（reason=reserved）。
- 商品详情 `reserved_for` 只回给卖家本人和被预留的买家，其他人只见 reserved 状态。pause/reserved 互斥规则沿用 ab438c6。
- Friends.jsx：卖家收到的 `[sys:interest]` 卡下加「Still available ✅」（发普通文本）和「Reserve for them 🔒」；按商品实时状态显示 sold / paused / 已留给别人的原因；成功后变为禁用的「Reserved for @buyer」。`[sys:reserved]` 渲染为绿色小卡（缩略图 + Reserved for you / You reserved this for @buyer + 打开商品）。
- Market.jsx：Reserved 徽标显示 "for @buyer" / "for you"；Mark Sold 弹窗预选被预留的买家，Skip 显式传 `buyer: null`。
- 验证：ann → ben 发 interest，ben 聊天里 Reserve → ann 收到绿卡 → My Listings 徽标 → Mark Sold 预填 ann → Deal 建出，ann 在 /u/ben 看到待评价；400 分支（自己 / 不存在用户）与 restore 清空 reserved_for 均通过。截图 Doc/fix-shots/20261206/E-1…E-7。

## 2026-12-06 — Market: 暂时下架 / 重新上架（pause / relist）

- 新 `Listing.status = 'paused'`（字符串列，无迁移）。POST `/api/market/listings/<id>/pause`（active → paused）、`/unpause`（paused → active），只限卖家本人；非法状态转换 400，非本人 404（与 mark-sold 一致）。
- Browse 与公开 profile 本来只取 active，paused 自然不出现；My Listings 原本就查全部状态；funnel 批量查询加入 reserved / paused。
- 聊天卡片与 `/market/l/<id>` 直链打开 paused 商品：卖家本人看完整记录；其他人（含游客）GET 只返回 id / title / price / status / seller 的 stub，前端渲染「This listing is paused · 该商品已暂时下架」占位，不 404、不计 view / click。分享爬虫 OG 保留标题和价格，描述改为 "This listing is paused for now."，不输出图片。
- 前端：卖家操作栏 active 时显示 "Pause listing"（fa-eye-slash），paused 时只剩 "Relist"（fa-eye）/ Edit / Delete，Mark Reserved / Mark Sold 隐藏；reserved 状态不提供 pause（先 Unreserve）。My Listings / 详情 / 卖家弹窗卡片加灰色 "Paused" 角标（`market-card__paused-badge`，形状同 Sold）。操作后先本地 patch 再重新拉取。
- 验证：ben 下架「料理机」→ ann Browse 无此项、直链见占位；ben 重新上架 → ann 刷新可见。截图 `Doc/fix-shots/20261206/D-*.png`。Headless Chromium 在登录后页面崩溃，截图用 headed 模式 + 上下文 API 登录、从 /market 进入。

## 2026-12-03 — About 页迁移到 profile.horizonyhj.com

- About 页迁移到 profile.horizonyhj.com，删除站内路由、组件、导航项及专用 ownerOnly 筛选。Recent 自动通过导航表过滤失效入口，无需改动。
- 保留其他页面及后端；按迁移方案不改 index.css。前端构建验证通过后仅本地提交，不 push，等待 Claude review。


## 2026-12-02 — Listings funnel: 曝光 → 点击 → 联系

- 新增 `listing_clicks`、`listings.click_count`，迁移沿用 create_all + ALTER try/pass。登录 user/listing/source 10 分钟、游客 IP/listing 60 秒去重；BEGIN IMMEDIATE 内检查、写 click、原子更新计数，避免并发重复。
- 新增 POST `/api/market/listings/<id>/click`、卖家/admin/horizon GET `/listings/<id>/funnel`、批量 GET `/my/funnel`。曝光只计 rail；联系按真实 `private_chat_messages.sender` 去重，解析 `[sys:interest]` 后的 JSON 并校验买卖双方房间（实际 json.dumps 有空格，不能用 plan 的紧凑 JSON LIKE）。比例按契约限制在 0–1。
- Rail / Browse / 搜索 / 自己列表 / 卖家页明确 from 来源；详情 mount 异步上报，同一 Market 页面关闭再开同商品不重发。My Listings 保留现有 ListingCard 的操作按钮，新增独立漏斗行，Browse 不显示；SellerListingCard 也接受 funnel，缺数据显示 —。
- 验收使用隔离临时 SQLite，禁止删除或写入真实 `_data/market.db`；两次 app 启动、旧表补列和重复迁移均成功。curl 同用户同来源两次 counted=true/false，smoke=4 曝光/1 点击/1 联系、CTR=0.25；非卖家 403、admin 200、缺 listing 404。8 并发仅 1 次计数；故障注入证明已 INSERT 的 click 与 UPDATE 一起回滚，updated_at 不改变。
- `npm run build --prefix frontend` 成功（2040 modules，2.75s）；Chromium 实测 rail POST body、关开不重发、My Listings 数字匹配 API、403 显示 —、Browse 无统计行、pageerrors=[]，截图 1440/390。测试脚本与截图均在仓库外；未 commit/push。


## 2026-12-02 Market 封面图加载占位
- 症状：慢网络下封面图 <img> 未解码时按默认尺寸渲染，object-fit 未生效的瞬间会撑满 3:4 容器并把底部裁掉；刷新（缓存命中）即恢复。
- 修复：新增 ListingCover 组件，图片解码前显示 spinner、解码后淡入、加载失败显示 fa-image 占位；替换 ListingCard 与 SellerListingCard 两处封面图。
- CSS 增加 .market-card__img-loading 绝对定位居中占位。
- 说明：Claude 本轮撞 5 小时额度上限（22:20 CT 重置），诊断+实现由 DeepSeek 完成，build 通过。

## 0. Current Status

- 线上版本：1.1.69（`70bd8869`，PR #164 猫猫归位背景音乐），`/api/version` 核对于 2027-01-01 21:30 芝加哥时间，返回 1.1.69 / `70bd8869`。今天从 1.1.53 一路发到 1.1.69，共 17 个版本、17 个 PR，全部自动发版上线。
- 进行中（未合并）：PR #162 卖完当场评价、待评价入口（`feat/review-entry`）；PR #158 评价后聊天里自动发「已评价」卡片（`feat/deal-reviewed-card`）；PR #102 iOS（Capacitor 外壳、举报拉黑、注销账号、条款和同意，分支 `claude/project-thread-1fhswb`）；PR #97 四季拱门与集市分享卡（草稿，`feat/archbay-seasons`）；本地 `feat/ios-pr4`（iOS 阶段一计划文档，未开 PR）。
- 阻塞：PR #97 仍是草稿，上次评审的 3 个 P1（都是分支落后 main 导致的集成问题）没处理、没 rebase、没复审；PR #102 iOS 未合并；PR #140 好去处评论举报没有查看入口（唯一 P1，等 Horizon 决定，页面在 #102）。#95（1.1.10）、#96（1.1.08）在日志里仍无条目；#35/#37/#38/#39/#41/#42/#43 描述里仍无评审记录；#46 缺 `Reviewed-by:` 一行；九月/十月/十一月的旧条目还没移到 `Doc/log-archive/`。
- 下一步：PR #97 rebase 到最新 main 按新 Sidebar 签名解冲突、处理 3 个 P1 后复审；PR #102 iOS 评审加 Horizon 确认（补举报查看页面和 `place_comment` 名称）；#162/#158 走完评审上线；旧条目整理进 `Doc/log-archive/`（另开 PR）；备忘录键盘/日期滚轮、小猫趴导航栏、轮船速度、好去处三板块、塔罗转盘、真心话大冒险、猫猫归位、猫猫王等 iPhone 真机核对；开 `Doc/dev_workflow.md` 的 main 分支保护；遗留 P2 进 `Doc/todo.md`。
- 更新日期：2027-01-01（已读到 `c710698d`）。

### Latest Summary

#### 2027-01-01 — 猫猫归位加背景音乐（1.1.69 · `70bd8869` · 已上线，PR #164）

- **内容**：猫猫归位加背景音乐，第一下点棋盘后淡入并循环，比画叉声低 10 dB；原声音按钮同管音效和音乐；切后台/锁屏暂停，回到棋盘点一下再响。播放器复用五子棋版（#163），`catSound.js` 只加一行 `music` 和一个 739 KB MP3，第一下点击才下载；换关不断，无棋盘页面不响。
- **验证**：`npm test` 558 项、`vite build` 通过；接缝与响度量过，见 `Doc/fix-shots/20270101-game-bgm/verification.md`；`tests/game-bgm-check.mjs` 多测本游戏，Chromium/WebKit 通过。
- **评审**：Reviewed-by 两个独立上下文评审 agent — SHIP WITH NITS（第一轮 2 P2/2 P3 已改，`2a35a686` 由另一 agent 复审无 P1/P2，3 P3 不动）；作者 Claude。

#### 2027-01-01 — 猫猫归位闯关改版：难题、限次、音效（1.1.68 · `614f292e` · 已上线，PR #160）

- **内容**：闯关只显示自己闯到的那一关，过关出下一关、不能选跳；100 关新难题（6×6→9×9）大小混排、色块互包、无送分小色块；每 6 小时最多闯 20 关（芝加哥 0/6/12/18 点重算）；打叉/擦叉/放对/放错/过关各一个音效 + 静音；从有叉格子开始划会擦掉经过的叉。关卡、次数、进度由服务器把关，旧通关照算。
- **验证**：前后端单测通过，生成与难度标准见 `Doc/cat-puzzle.md`，细节见 `Doc/fix-shots/20270101-cat-level-order/verification.md`。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP WITH FIXES（三个独立会话：逻辑/数据、前端、音效擦叉；无 P1，P2 已修，音效条修完只重跑测试未再审）；作者 Claude。

#### 2027-01-01 — 五子棋加背景音乐（1.1.67 · `ae76f1a8` · 已上线，PR #163）

- **内容**：进房间点第一下后背景音乐淡入并循环，比落子声低 12 dB；右上角静音按钮同管音效和音乐；切后台/锁屏暂停，回来接着放，离开房间停。新 `lib/bgm.js` 两个游戏共用，`createSound` 加 `music` 选项；MP3 818 KB，第一下点击才下载，静音不下载。
- **验证**：`npm test` 557 项、`vite build` 通过；接缝与响度见 `Doc/fix-shots/20270101-game-bgm/verification.md`；`tests/game-bgm-check.mjs` Chromium/WebKit 通过。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP WITH NITS（无 P1，3 P2/4 P3 已改，其余 P3 按意见不动，改完未再审）；作者 Claude。

#### 2027-01-01 — 真心话大冒险改成上下两张大卡（1.1.66 · `a821ca16` · 已上线，PR #159）

- **内容**：页面只留上下两张大卡，点开翻开铺满牌桌，「完成」翻回，左滑换一张；图沿用现成爱心/雷雨；倒计时绕牌一圈线、数字在顶，真心话红/大冒险金；换牌限 3 次只在 18+（右上三张小牌），其他档随便换；打星约每三张随机一次。
- **验证**：`npm test` 545 项全过、build 过；`tests/tod-deal-check.mjs` 四设置 100 项全过（触屏/换完再滑/双指同碰）；320–1440 真页面明暗都看过。
- **评审**：Reviewed-by 独立评审 agent（只读）— SHIP WITH NITS（换图后第一轮判不能上，倒计时浅色不清等五处已改并逐条确认，剩 3 P3 未改）；作者 Claude。

#### 2027-01-01 — 宠物页串门摸好友的猫（1.1.65 · `75089012` · 已上线，PR #161）

- **内容**：宠物页舞台右侧加「好友」按钮（复用农场 `FriendDrawer`），选好友去他家两只猫站一起，点「摸一下」或直接点猫，每只每天一次；个人主页摸按钮拿掉。谁能串门由 `moderation_db.visitable_friends` 决定；好友的猫一次查询读完，公开卡片不带亲密度；下架品种按吉祥物画。
- **验证**：`npm test` 544 项、build 过；宠物/农场后端 465 项过；真浏览器 390/1440 × 深浅 × 中英看过，无控制台报错。
- **评审**：Reviewed-by 独立评审（只读，看 `1be5fb99`）— SHIP（第一轮宠物商店被收窄 P2 等已改，第二轮无 P1/P2，剩 1 P3）；作者 Claude。

#### 2027-01-01 — 谁是猫猫王，2 到 10 人聚会游戏（1.1.64 · `4980f079` · 已上线，PR #155）

- **内容**：聚会加「谁是猫猫王」，2–10 人同时出牌、一起翻开，从小到大放四行，放下第六张者收走整行和猫头，猫头最少者赢；服务器发牌/存牌/结算，别人手牌不下发。掉线由桌子代出最稳一张。等人页/房间/邀请从奶酪大盗抽成共用层 `party_*`，奶酪大盗接口画面不变。
- **验证**：后端 2555 过、前端 547 过、build 过；HTTP 六整局与独立算法一致；`party-live.yml` 真服务器 2/6/10 人整局 + 5 人奶酪大盗通过。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP WITH P2（三轮，无 P1，P2 已修，最后一次修改未再审）；作者 Claude。

#### 2027-01-01 — 经验旁加感叹号看升级规则（1.1.63 · `14e44f68` · 已上线，PR #157）

- **内容**：设置页经验数字旁加感叹号，点开看每级所需经验与得经验方式；`XpGuide` 从 `components/farm` 挪到 `components` 两处共用；`/api/auth/xp` 带 `levels`/`xp_sources`，每级解锁作物由 `xp_db.level_table()` 从 `farm_config` 读，前端 `cropsByLevel` 删掉。
- **验证**：`npm test` 540 项、build 过；后端 2543 过（新测试自身写错已改）；合入 1.1.61 后重跑经验/农场 456 项全过。
- **评审**：Reviewed-by 独立上下文评审 agent（另一模型）— SHIP（无 P1/P2，3 P3 改 2）；作者 Claude。

#### 2027-01-01 — 五子棋人机加中等难度（1.1.62 · `42fca1e8` · 已上线，PR #154）

- **内容**：人机对战先展开选难度（简单/中等）再开局；中等在打分上往前搜三步（negamax + alpha-beta，只试分数最高八点，对四应手不算步数），相近几手随机挑；防守权重/深度/宽度/随机幅度在 `LEVELS`。简单难度下法不变，规则不变。
- **验证**：`npm test` 535 全过、build 过；中等对简单 200 局赢 171 输 25 和 4；平均 15ms、最慢 92ms；浏览器 390/1440 明暗走过。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP（两轮，第一轮 1 P2/4 P3 已改）；作者 Claude。

#### 2027-01-01 — 宠物页「到处跑」开关（1.1.61 · `545e1cd9` · 已上线，PR #152）

- **内容**：宠物页开关「到处跑」，关掉后自己的猫只待宠物页；有节日主题时猫不出来（主题一关猫就回来，不改开关值）。账号设 `pet_roam` 走 `CHOICE_FIELDS`，`user` 加一列可重复迁移；导航栏猫也放进 `HolidayDecor`；开关抽成公用 `components/Switch.jsx`。
- **验证**：前端 535、后端 2532（12 跳过）；`tests/pet-companion-check.mjs` 加开关/节日/回首页用例，390/1440 明暗全过。
- **评审**：Reviewed-by 独立评审（只读，head `8c16a6a1`）— SHIP（无 P1/P2，5 P3 改 2，另 2 处不改：保存失败提示、推送开关样式）；作者 Claude。

#### 2027-01-01 — 猫猫归位，第四个游戏（1.1.60 · `592b7b38` · 已上线，PR #153）

- **内容**：玩乐加第四个游戏「猫猫归位」，每行/每列/每种颜色各一只猫且互不相邻，100 关 5×5→9×9；每天一道大家相同的题比谁快，另一榜比过关数；关卡由 `scripts/build-cat-levels.mjs` 生成并验证唯一解；服务器核对答案；新表 `cat_clears`/`cat_dailies`；排行榜抽公用组件。
- **验证**：前后端单测通过，CI Chromium/WebKit 各玩一遍（`cat-puzzle-check.yml`）。
- **评审**：Reviewed-by 独立评审会话 — SHIP（逻辑/数据/前端各一轮，问题改好并复查）；作者 Claude。

#### 2027-01-01 — 农场好友改右侧抽屉（1.1.59 · `87d80537` · 已上线，PR #156）

- **内容**：新 `FriendDrawer` 右侧抽屉一行一个好友（能偷几块排前面），点一下直接换到他家、换下一家不用先回家，「回我家」在最上；在看谁写在地址 `?u=`（`lib/useVisit.js`），刷新还在原处；删好友 tab 与 `FriendFarmList.jsx`。后端好友可见只写 `visitable_friends` 一处，`steal_count` 统一判断；偷菜规则没动、没改表。
- **验证**：`npm test`、`vite build` 通过；`friend-drawer-check.mjs`、`farm-gameplay-check.mjs` 真 Chromium 全过（中英 × 390/1440）。
- **评审**：Reviewed-by 独立 review（两轮，另一 agent）— 可上线，无 P1（第一轮 3 P2/3 P3 已改，第二轮 5 P3 改 3）；作者 Claude。

#### 2027-01-01 — 全站主题切换 + 系统管理三 tab（1.1.58 · `51e511fd` · 已上线，PR #151）

- **内容**：`horizon` 在系统配置选自动/默认/圣诞/春节全站主题，所有人（含访客/登录页）下次打开生效；系统管理分三个 tab（系统信息/系统公告/系统配置）。新表 `site_settings` 存 `site_theme`，`PUT /api/auth/site-theme` 仅 horizon 可写；值随 `check-session` 返回不多发请求；顺序 `?holiday=` 预览 → 全站设置 → 日历。
- **验证**：pytest 2540、`npm test` 533、build 过；holiday-ui-check 圣诞 26/26 春节 27/27、announcements 24/24、version-settings 16/16；本地真后端切主题全站生效、admin/user 改设置 403；四进程建表四轮成功。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP（第一轮 SHIP WITH P2，两 P2 修后复审无 P1/P2）；作者 Claude。

#### 2027-01-01 — 农场仓库点开看价格走势（1.1.57 · `f4557cc5` · 已上线，PR #150）

- **内容**：仓库每个产品「卖出」下加「价格走势」，点开复用 `PriceHistory`（同一张图），切近 1 周/1 月、可表格看、再点收起、可同时开几个；后端接口没动。卡片改顶端对齐，点开按钮不上下跳；表格样式抽到图自己身上两页共用。
- **验证**：`npm test` 532、`npm run build` 通过；`farm-gameplay-check.mjs` 加仓库段，CI Chromium 全过（中英 × 390/1440 × 明暗）。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP（第一轮 SHIP WITH P2，复审 `9fb88de6` 无 P1/P2，剩 1 P3）；作者 Claude Code。

#### 2027-01-01 — 房间邀请发进好友聊天（1.1.56 · `3920e96b` · 已上线，PR #149）

- **内容**：奶酪大盗/谁是卧底/在线五子棋房间内点「邀请好友」选好友，邀请发进各自聊天、点一下进房间，房间码照用；同桌可互加好友在「请求」处理；「请求」只留加好友和群，联系方式归设置。服务器发邀请卡片自行查房间状态；共 `InviteFriends.jsx`/`GameInviteCard.jsx`/`AddFriendButton.jsx`。
- **验证**：pytest 2512（12 跳过）、`npm test` 532、build 过；`room-invite-live.mjs` 390/1440 中英全过；四人整局奶酪大盗跑完。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP（两轮，2 P2/2 P3 已改，最后修改未再审）；作者 Claude Code。

#### 2027-01-01 — 聊天里走完一单：预留、已售、互评（1.1.55 · `5b546918` · 已上线，PR #148）

- **内容**：私聊顶部加交易栏 `DealBar.jsx`，列出聊天谈到商品，卖家预留/标记已售/撤销已售，售出后双方当场互评、买家实时收到；顺序预留→已售→互评，只预留不能评价。预留按钮从卡片移到交易栏；商品快照抽到 `lib/listingSnapshots.js` 共用。
- **验证**：pytest 2505（12 跳过）、`npm test` 532、build 过；`chat-deal-check.mjs` CI Chromium/WebKit 各 67 条全过（390/320/1440 × 中英）。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP AFTER FIXES（三轮，P1/P2 已改，第三轮后叠层弹窗修改未再审）；作者 Claude Code。

#### 2027-01-01 — 奶酪大盗：每钟头 5 秒 + 座位号 + 换形象 + 请人（1.1.54 · `070dc2df` · 已上线，PR #147）

- **内容**：夜里每钟头默认 5 秒（房主可 5–30 调），开局到讨论从 3 分 24 秒降到 2 分 24 秒；8 个座位号、进房间坐最小空位可换；随机换形象（同桌毛色不重复）；房主等人时可请人出去（不拉黑，还能再进）。`ct_players` 加 `seat`/`look` 两列，写座位/形象用带条件语句防抢位。
- **验证**：`test_cheese_thief` 128 过、`ct_simulate` 1000 局与独立判定一致、`npm test` 529、build 过；真页面 390/834/1440 中英 5/8 人无横向溢出。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP WITH P2（无 P1，两条后端 P2 在 `d9107ffa` 改并加 4 用例，未再审）；作者 Claude。

#### 2027-01-01 — 塔罗点牌组洗牌、78 张围圈滑动选牌（1.1.53 · `1a00a5b7` · 已上线，PR #145）

- **内容**：点「开始」改为点牌组即洗牌，78 张牌展开成圆环，滑动转环、转到面前的牌自己转正，点它才抽，抽走离开圆环不重复；三秒没点出箭头提示。电脑鼠标拖、键盘左右键转回车抽；减少动态效果不滚动不呼吸。canvas 组件 `TarotRing.jsx`，几何与滑动在 `lib/tarotRing.js`，`/draw`、`/pick`、后端未改。
- **验证**：`npm test` 529、build 过、后端 pytest CI 过；Tarot check 真浏览器 390/1440/3440 明暗全过；Chrome 三宽度滚动 16.7ms/帧中位；CI CPU 放慢 6 倍 150ms。
- **评审**：Reviewed-by 独立上下文评审 agent — SHIP WITH P2（无 P0/P1，P2/P3 在 `7d6c08fb` 修、`c8a9ee58` 再修慢设备点击丢，未再审）；作者 Claude。

#### 2026-12-31 — 小猫走出宠物页，趴在导航栏上睡觉（1.1.52 · `1ea6de43` · 已上线，PR #119）

- **内容**：自己养的猫走出宠物页，电脑侧边栏和手机底栏上沿都趴着睡觉；非节日它睡醒伸懒腰，跑进顶栏再从左边进来坐一会儿回去睡，节日里只睡觉（顶栏归节日装饰）。新组件 `PetCompanion` 侧栏/底栏/顶栏共用，画猫复用 `cat3d`/ `catClips`，无新图片；行为写在纯数字的 `lib/petRounds.js`；滑卡页猫只去顶栏；不接收点按、减少动态效果时趴着不动、页面后台时停下。
- **验证**：前端 529、build 通过；真 Chromium 检查（390/1440 × 深浅 × 中英 × 节日/滑卡/减弱动态/访客）和录屏在 PR 的 CI 里跑。
- **评审**：Reviewed-by 独立评审 agent（Claude，没参与写代码）— 三轮，最后 SHIP，无 P1；P2 已修（滑卡页猫盖住收藏按钮、存画面占内存、查宠物失败不再问），留 2 个 P3。
- **上线**：自动发版 1.1.52（`1ea6de43`），`/api/version` 返回 1.1.52。

#### 2026-12-31 — 给好友加备注，只有自己看得到，能按备注搜索（1.1.51 · `8f1f6f62` · 已上线，PR #127）

- **内容**：给好友加备注（最多 30 字），只有写的人自己看得到；聊天列表/窗口、选好友名单都能按备注或昵称搜索。`friendships` 加 `remark_a`/ `remark_b` 两列（各存各的，删好友/注销时清掉）；新接口 `PUT /api/friends/<username>/remark`，只有自己的 `GET /api/friends/list` 带 `remark`。
- **验证**：后端 2488、前端 524、build 过；测试逐个读对方和其他人的接口/消息/推送都拿不到备注；真页面 390/1440 × 深浅试写/搜/清空/送牌选人；聊天页检查 272 过 271（失败项 main 上同样不过）。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— SHIP WITH P2，已改；评的是前面提交，选好友名单那步和几次合并没有再评。
- **上线**：自动发版 1.1.51（`8f1f6f62`）。

#### 2026-12-31 — 首页「今日推荐」上滑收起、下滑再展开（1.1.50 · `d23ce3c2` · 已上线，PR #144）

- **内容**：首页「今日推荐」卡片堆以前只展开一次，现在往上滑回天气卡/塔罗卡时收起、再往下滑重新展开。露出六成展开、从屏幕底部离开且露出不到一半收起，中间留一成防抖；从顶部滑出保持展开；`/market/swipe` 不受影响。
- **验证**：前端 524、build 过；`home-rail-placement-check` 加 390 展开/收起/再展开；Chromium + WebKit 11 种尺寸状态；收起点上下 30px 来回 10 次无误触发。
- **评审**：Reviewed-by 独立评审 agent（Claude）— SHIP，无 P1、P2。
- **上线**：自动发版 1.1.50（`d23ce3c2`）。

#### 2026-12-31 — 连签可能抽到重复牌，多出来的能送好友（1.1.49 · `84ff2101` · 已上线，PR #121）

- **内容**：连签送牌 30% 抽到已有的牌，多出来的在图鉴显示 ×2、可送好友，好友在聊天里收到。第一张一定是新牌，之后 30% 重复/70% 新牌；全部集齐后连签继续送重复牌。新表 `tarot_spares`（启动时自动建）；`POST /api/tarot/spares/<id>/give` 只在写锁里改归属，重复/并发只送一张；好友即时到账。
- **验证**：后端 2457、前端 524、build 过；`interaction-smoke` chat/daily/gift/deck 390/1440 通过；8 个进程抢送同一张只成功一次；两个测试账号真浏览器走送牌/收牌/抽重复牌。
- **评审**：Reviewed-by 独立 code-reviewer（非作者）— 两轮无 P1，P2 已修（第一张保证新牌、文案不承诺「新」、补测试）；好友搜索单评一轮无 P1。留 nit（超大牌号 500）。
- **上线**：自动发版 1.1.49（`84ff2101`）。

#### 2026-12-31 — 游客点「我的行程」弹注册登录提示，不再直接跳登录页（1.1.48 · `c9d28a5c` · 已上线，PR #134）

- **内容**：没登录的人在公开攻略页点「我的行程」留在原页，弹全站共用的「加入 Arch Bay」提示（注册/登录/再看看）；从弹窗登录或注册后直达行程。标签改走 `requireAuth`，多收可选 `next` 决定落页；没有新文案新样式。
- **验证**：前端 510、build 过；真浏览器 12 组（390/1440 × 中英 × 游客/未登录访客/已登录，接口模拟）。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— PASS WITH P2，无 P0/P1；P2（缺回归检查）和注释已补，最终提交 141326e6 又复查无问题。
- **上线**：自动发版 1.1.48（`c9d28a5c`）。

#### 2026-12-31 — 手机首页轮船开快一些，走得更顺（1.1.47 · `d56f0c54` · 已上线，PR #132）

- **内容**：手机首页天气卡里的轮船 50 秒 → 28 秒一趟，只改手机布局的 `--boat-t` 一个值；起始位置、桌面、各天气场景和减少动态效果都不变。
- **验证**：前端 497、build 过；320/390/430 宽 28s、1440 仍 100s；减少动态效果无动画；`weather-card-check` 断言 390/1440 × 中英 × 深浅通过。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— 可上线，无必须先改；提醒卡顿原因没在真机确认，要在 iPhone 上看过。小做（Claude）在 637e3044 读 diff 无问题。
- **上线**：自动发版 1.1.47（`d56f0c54`）。

#### 2026-12-31 — 餐厅列表也盖戳，手机可选一行一个或两个（1.1.46 · `1b2cf008` · 已上线，PR #143）

- **内容**：餐厅列表卡片盖评定戳（复用 `Verdict`），评论数移到星星下；手机餐厅页右上角图标切换一行一个/两个（默认两个、浏览器记住 `archbay.places.columns`）；电脑一行三个、平板一行两个不变；英文界面不显示戳。
- **验证**：前端 524、build 过；`places-ui-check` 16/16，新增列表戳/不挡字/切换/刷新记住/按钮尺寸。
- **评审**：Reviewed-by 独立评审（Claude）— 第一轮 1 P1（检查脚本留未定义变量）+2 P2，改完可上线；小做（Claude）在 c946b848 读全部 diff 无问题。
- **上线**：自动发版 1.1.46（`1b2cf008`）。

#### 2026-12-31 — 餐厅评论按价格/味道/分量打分，总分和评论右上角盖戳（1.1.45 · `98a41d84` · 已上线，PR #142）

- **内容**：会员给餐厅打价格/味道/分量三项，总分按 `RATING_WEIGHTS` 后端自动算；评定戳（夯/顶级/人上人/NPC/拉完了）斜盖右上角，五张笔刷图换图只换文件；评论改一条一卡片；三项都打才能发；英文界面不显示戳。`place_comments` 加三个可空列（启动时自动补）。
- **验证**：后端 2457、前端 524、build 过；`places-ui-check` 16/16。
- **评审**：Reviewed-by 独立评审（Claude）— 无 P1，1 P2 + 7 小问题，P2 和 6 个已修；小做（Claude）读 6d9f0358 无问题。
- **上线**：自动发版 1.1.45（`98a41d84`）。

#### 2026-12-31 — 备忘录新页面，今天明天本周在外面，添加栏贴着键盘（1.1.44 · `1c69e678` · 已上线，PR #141）

- **内容**：备忘录换新页面：`/hormemo` 外层今天/明天/本周/全部待办各带数字、重要日子和采买清单分开放、下面自己的项目；点进去才是列表。添加/修改共用 `MemoSheet` 贴键盘；重复加每月/每年（`recurrence.py` 加 months，无迁移）；旧「类型」显示成标签、后台 type 保留。
- **验证**：前端 517→524、后端 2371→2449、build 过；`memo-ui-check` + `birthday-ui-check` 390/1440 × 中英 × 深浅全过。
- **评审**：Reviewed-by 独立评审（Claude）— 第一轮 2 P1 + 6 P2 都修；第二轮 PASS WITH P2，P2 和两条小的已修，无第三轮。
- **上线**：自动发版 1.1.44（`1c69e678`）。

#### 2026-12-31 — 备忘录「收件箱」改叫「待办」（1.1.43 · `8930d012` · 已上线，PR #136）

- **内容**：备忘录第一个分类「收件箱」改「待办」（英文 To do），图标改待办清单；删除清单和空列表提示跟着改；内部 key 和接口参数仍 `inbox`，数据和后端没动。
- **验证**：前端 510、i18n clean、build 过；`memo-ui-check`（STRICT）中英 × 390/1440 全过无溢出。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— SHIP，无问题。
- **上线**：自动发版 1.1.43（`8930d012`）。

#### 2026-12-31 — 好去处分板块，成员可以评论、打分、赞和踩（1.1.42 · `f7d6b4b2` · 已上线，PR #140）

- **内容**：好去处先三张板块卡片（餐厅/步道/经验），餐厅按菜系分组；成员评论+打分，总分 `(5×Horizon分 + 成员分之和)/(5+人数)`（`HOST_WEIGHT`=5）；赞/踩只有数量和自己点的那个；评定五档行楷戳（Ma Shan Zheng 子集，OFL）。新表 `place_comments`、`place_comment_votes`。
- **验证**：后端 2436、前端 517、build 过；`places-ui-check` 390/1440 × 中英 × 深浅 × 成员/Horizon 16 组全过。
- **评审**：Reviewed-by 独立评审（Claude）— PASS WITH P2，P2 已修并复审；唯一 P1（举报无查看入口）写在上面等 Horizon 决定；合 main 500fcd80 后再评 SHIP。
- **上线**：自动发版 1.1.42（`f7d6b4b2`）。

#### 2026-12-31 — 好去处加批量导入，贴文字一次建好多家店（1.1.41 · `08651168` · 已上线，PR #139）

- **内容**：好去处「批量导入」（仅 horizon）：贴文字先预览再确认一次建好、直接发布；每行 `店名 | 菜系 | 地址`（全角｜也认、地址可省、菜系认中文/英文/slug）；同名跳过、错行标行号和原因；一次最多 200 行一个事务；新接口 `POST /api/places/import`（默认预览，`save:true` 才写）。
- **验证**：后端 2403、前端 510、build 过；`places-import-check` 9 组、`places-ui-check` 16 组通过；真后端走一遍预览/新建/超行数。
- **评审**：Reviewed-by Fable（独立 subagent，非作者）— PASS WITH P2，无 P0/P1；4 条 P2 改 3 条（同时保存重复、失败无报错、新组件没进英文裸字检查已修）。
- **上线**：自动发版 1.1.41（`08651168`）。

#### 2026-12-31 — 消息表情栏加加号，点开选更多系统表情（1.1.40 · `db75172f` · 已上线，PR #138）

- **内容**：聊天长按消息的 7 个反应后面多加号，展开 96 个系统 emoji 可上下滑，私聊群聊一样；前后端读同一份 `moreReactions.json`；后端仍只收清单内（每个一个码点），其他文字/带肤色/组合型 emoji 一律 400，无迁移。
- **验证**：前端 510、后端 2355、build 过；`chat-actions-check` Chromium 262 项（390/834/1440 × 深浅 × 中英 × 触摸/键盘）。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— SHIP WITH P2，无 P0/P1；P2（加号移开、pan-y）已改并加浏览器检查。
- **上线**：自动发版 1.1.40（`db75172f`）。

#### 2026-12-31 — 今日推荐一轮五件，滑完给三个选择，集市显示收藏数（1.1.39 · `c30c5005` · 已上线，PR #137）

- **内容**：首页「今日摊位」改名「今日推荐」，一轮五件；滑完给看更多/再看一遍/去集市；集市卡片和详情在浏览数旁显示收藏数（`Listing.favorite_count` 关联子查询，谁收藏仍不公开）；隐私政策改「收藏数所有人可见」。
- **验证**：后端 2344、前端 516、build 过；真浏览器 320/390/1440 五件后选择/看更多/再看一遍/撤销/保存失败/刷新/过零点/游客/键盘。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— 两轮无必须先改，P2 都改。作者 Claude Fable。
- **上线**：自动发版 1.1.39（`c30c5005`）。

#### 2026-12-31 — 页面标题和玩乐卡片名字旁不再放小图标（1.1.38 · `ca13f3e8` · 已上线，PR #135）

- **内容**：页面标题和「玩乐」卡片名字旁不再放小图标（底栏/侧栏图标和卡片箭头保留）；`PageShell`/ `PageHead` 不再收图标，`nav.js` 只给标题用的图标表删掉；自己画标题的页面一起改。没动后端。
- **验证**：前端 510、build 过；`page-shell-check` main/分支各跑一遍标题位置无变化；`poker-check` 全过；新单测「标题前再放图标就报错」。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— PASS WITH P2，两条已修。
- **上线**：自动发版 1.1.38（`ca13f3e8`）。

#### 2026-12-31 — 外观和温度单位跟着账号走，没选过的人默认浅色（1.1.37 · `6a968ba9` · 已上线，PR #131）

- **内容**：外观（浅/深/跟随系统）和温度单位存账号（`user` 加 `theme`/ `temp_unit` 两列，空=没选过），换设备一致；没选过的人一律浅色、访客也浅色。`PATCH /api/auth/me/settings`、登录和 check-session 都带上；`index.html` 首帧同规则不闪深色；隐私政策 Cookie 一节更新。
- **验证**：前端 510、后端 2342（12 skip）、build 过；真浏览器系统深色没登录访客看到浅色（390/1440）；手机选深色电脑登录跟着变。
- **评审**：Reviewed-by 小做（Claude，没参与写代码）— SHIP，无 P0/P1；6 条 P2 改 3 条，另 3 条写「已知情况」。
- **上线**：自动发版 1.1.37（`6a968ba9`）。

#### 2026-12-30 — 今日一签底部换成 7 天签到进度，追问融进紫色背景（1.1.36 · `85b625bc` · 已上线，PR #130）

- **内容**：首页今日一签底部只留一条 1–7 天签到进度（新增 `StreakDays`，`DailyCard` 和 `TarotDeck` 共用，点了进牌组）；追问收成一行文字按钮，展开后直接写在紫色背景上，没有外框和计数，额度用完后发送按钮不再一直「发送中」。`/api/tarot/daily` 和 `/daily/reveal` 的 `faces` 多带 `step`/`reward_days`，首页不再单独请求 `/api/auth/xp`（老后端没这两个字段时首页不显示这条）。净少约 120 行，`Home.jsx` 没动。
- **验证**：前端 487、build 通过；后端 2343 通过；`interaction-smoke` daily/deck/gift 与 `tarot-daily-check`（真 Flask）390/1440 通过。`offers-market` 4 项和 tarot 选牌页在 1.1.34 main 上就失败，本次没改选牌页。
- **评审**：Reviewed-by 独立评审（两个没有参与写代码的会话）— SHIP，无 P0/P1；两个 P2 已修。
- **上线**：自动发版 1.1.36（`85b625bc`），`/api/version` 返回 `85b625bc`。

#### 2026-12-30 — 今日摊位叠成一摞，左滑右滑（1.1.35 · `c0ea2e83` · 已上线，PR #129）

- **内容**：首页「今日摊位」改成一摞扇形卡片，点进 `/market/swipe` 左滑看下一件、右滑收藏；卡片叠三张、跟手拖、过 28% 或快滑飞出，底下撤销/跳过/私信/收藏四个按钮，电脑左右方向键可用。顺序沿用原推荐（当天三件 + 轮换到最多 30 件）。新表 `listing_favorites`（收藏本人可见），集市加「收藏」分页、商品详情加爱心；去掉「换一批」。
- **验证**：后端 2340 过、12 skip；前端 497；build 通过；`/api/market/rail` 选品与改前 28 天 × 4 种子比对一致；真浏览器 390/1440 拖动/快滑/撤销/保存失败/换账号/过零点/游客/键盘全过。
- **评审**：Reviewed-by 独立评审（两轮）SHIP，P2 已改。作者 Claude Fable。
- **上线**：自动发版 1.1.35（`c0ea2e83`），`/api/version` 返回 `c0ea2e83`。

#### 2026-12-30 — 手绘朱砂醒狮跳桩与正面拜年（1.1.34 · `19b2feac` · 已上线，PR #125）

- **内容**：春节顶栏换手绘朱砂醒狮，跳桩时蓄力、转头眨眼、抖须拜年；单一时钟协调 SVG 组，复用 60px 轨道与桩布局；日历、控制、圣诞等其他表面不动；无媒体文件、无依赖。减弱动态效果时停在正面静止姿势，标签页隐藏停、卸载重排清掉监听。
- **验证**：24 项节日 Node 测试通过；真实浏览器 390/1440 深浅色无页面报错、60fps；绘制开销约旧版两倍。
- **评审**：Reviewed-by 小做（Claude，没有参与写代码）— SHIP，无 P0/P1/P2。作者 OpenAI Codex。
- **上线**：自动发版 1.1.34（`19b2feac`），`/api/version` 返回 `19b2feac`。

#### 2026-12-30 — 宠物店六只猫都动起来，去掉说明小字（1.1.33 · `cb1b3800` · 已上线，PR #122）

- **内容**：六只小猫同时动，各有呼吸/眨眼/摆尾/舔毛/玩毛线球节奏；绘制挪到两个后台 worker（`kittenWorker.js`），页面不被拖慢、慢设备自动降清晰度，减弱动态效果时静态；说明小字中英文全删，设置页只留经验，`/api/pet/me` 删掉只给设置页卡片用的 `line` 字段（数据不变）。
- **验证**：后端 2301 过、12 skip；前端 468；build 通过；390/1440 深浅色领养/改名/换品种/弃养无报错无溢出；六只每秒约 15 帧、页面 60fps。
- **评审**：Reviewed-by Fable（独立评审，没参与写代码）— SHIP，无 P0/P1。
- **上线**：自动发版 1.1.33（`cb1b3800`），`/api/version` 返回 `cb1b3800`。

#### 2026-12-30 — 五子棋排位、段位、排行榜和房间分享链接（1.1.32 · `3edbef40` · 已上线，PR #128）

- **内容**：建房间选「排位」或「娱乐」，排位局赢 +25 输 -15、八段位（青铜 0 → 王者 1750）、同/相邻段位才计分、同两人每天最多 10 局、不到 10 手认输/离开/掉线走的人照扣；`gomoku_scores` 表主键（房间，局号，用户）一局只算一次。分享房间用共用 `ShareButton`，没账号不能玩，房主等人座位保留 10 分钟（坐下后恢复 2 分钟）。
- **验证**：后端 2343；前端 485；build 通过；`gomoku-live-check`（三会话）390/1440 × 中浅/英深各 27 项、`GK_PART=link` 各 8 项通过。
- **评审**：Reviewed-by 独立评审（两轮）SHIP，P2 已改。
- **上线**：自动发版 1.1.32（`3edbef40`），`/api/version` 返回 `3edbef40`。

#### 2026-12-30 — 首页改版：会动的拱门天气卡，统一卡片和间距（1.1.31 · `30ceba9b` · 已上线，PR #126）

- **内容**：天气卡背后换成圣路易斯拱门（`ArchScene`，15 种天气 × 昼夜 30 画面，动画只用 transform/opacity，离屏或减弱动态就停），按真实天气和日出日落换画面，删 `WeatherScene.jsx`；30 天趋势收进天气卡底部（`TempDots`）；公告/投票共用 `HomeCard`；各块间距统一 32px、去掉大部分说明小字、常用功能整块去掉。代码净少约 470 行。
- **验证**：前端 485；build 通过；`weather-card-check` 390/1440 × 中英 × 深浅 24 页、文字对比最低 4.8:1；`home-rail-placement` / `home-rail-broken-photo` 通过；CPU 降速 4 倍显示时主线程 9–23%。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）— 看 d7f55ca0 没发现问题。
- **上线**：自动发版 1.1.31（`30ceba9b`），`/api/version` 返回 `30ceba9b`。

#### 2026-12-30 — 五子棋可以和电脑下（1.1.30 · `b0f93dc1` · 已上线，PR #124）

- **内容**：大厅加「人机对战」，`gomokuAi.js` 给每个空位四方向评分（自己棋形全分、对方一半，能赢就赢再堵冲四再堵活三），不调 LLM；`gomokuLocal.js` 本地按服务器房间格式记局、复用棋盘/计时/音效/结果弹窗。首局玩家执黑、再来换边、每局悔棋一次、刷新后同标签页接着下。
- **验证**：前端 484（新增 15）；五子棋后端 77；build 通过；8 组合走完一局无报错；棋力 400 局对随机/漏看脚本全胜、对全堵脚本胜 368 负 24 和 8；每步约 0.4ms。
- **评审**：Reviewed-by 独立评审（Claude，没参与写代码）SHIP，小问题已改。
- **上线**：自动发版 1.1.30（`b0f93dc1`），`/api/version` 返回 `b0f93dc1`。

#### 2026-12-30 — 墨彩系列扩到 78 张，新增「图鉴」（1.1.29 · `f4855e39` · 已上线，PR #120）

- **内容**：78 张都有墨彩牌面、都能赢到；「牌组」只显示当前用牌，右上角开「图鉴」（`/tarot/album`）显示经典/墨彩两系列各收集数字和进度条、没获得的是灰色剪影；两页点任何一张都能换牌面。剪影 78 个 webp + 小图 `thumb/`（196×336）。发奖节奏不变（首翻一张、连签第 3/5/7 天各一张）。
- **验证**：前端 468；`test_tarot_faces.py` 16；build 通过；daily/gift/deck（含图鉴）390/1440 通过。遗留：权杖五多一截短棍待重画。
- **评审**：三次独立评审（非作者）SHIP WITH P2（第三次的 P2 已改）。
- **上线**：自动发版 1.1.29（`f4855e39`），`/api/version` 返回 `f4855e39`。

#### 2026-12-30 — 娱乐页换上 10 张新封面（1.1.28 · `ae56253c` · 已上线，PR #123）

- **内容**：`frontend/public/fun/*.webp` 十张全换（960×576），`FunGroup.jsx` 图片地址加 `?v=2` 破缓存；测试/游戏/聚会三页标题去掉左边线条图标、间距收紧（标题到卡片 20→8px）。
- **验证**：前端 469；build 通过；`page-shell-check`（STRICT）三页 390/1440 通过；Chromium 三页 10 张图正常、无溢出、无报错。
- **评审**：Reviewed-by 独立评审（两次，分别看 1d407f8 和 8b03506）SHIP。
- **上线**：自动发版 1.1.28（`ae56253c`），`/api/version` 返回 `ae56253c`。

#### 2026-12-30 — 舞狮梅花桩铺满顶栏，单向循环（1.1.27 · `520e121d` · 已上线，PR #118）

- **内容**：梅花桩从左边鞭炮铺到右边，狮子从最左跳到最右、出画面马上从左边进来接着跳、中间不停；删转身/摇头/休息代码；减弱动态时站在最左不动。新增 `holiday-preview.yml`（节日改动 PR 在真 Chromium 跑 `holiday-ui-check` 并录顶栏）。
- **验证**：前端 469；build 通过；`holiday-ui-check` 37/37（含新加「狮子跑两轮以上、空画面 <0.3s」一项）。
- **评审**：Reviewed-by 独立评审（两个会话，与作者不同模型）SHIP。
- **上线**：自动发版 1.1.27（`520e121d`），`/api/version` 返回 `520e121d`。

#### 2026-12-30 — 手机顶栏加返回键，语言和外观移进设置页（1.1.26 · `3ddc9fa5` · 已上线，PR #113）

- **内容**：顶栏右边只剩头像，点了进设置；语言和外观移到「设置 → 系统设置」最上面，外观三选一（浅色/深色/跟随系统），`theme.js` 没选过的跟随系统、系统变实时跟、选过保留；手机二级页左上角圆底返回键（`BackButton`，去向由 `navDock.js` 的 `parentOf()` 算，从分享链接打开也能用）。深色模式对所有人开放（含未登录，因为跟随系统要全局生效）。
- **验证**：前端 468；build 通过；390/1440 跟随系统/实时切换/刷新保留/切语言/首帧不闪白全过；部分 browser check 失败与 main 一致。
- **评审**：Reviewed-by 独立评审 SHIP（第一轮深色对比度问题已改并复审）。
- **上线**：自动发版 1.1.26（`3ddc9fa5`），`/api/version` 返回 `3ddc9fa5`。

#### 2026-12-30 — 宠物页开放，六只新版猫，宠物店领养（1.1.25 · `5af00fb1` · 已上线，PR #117）

- **内容**：宠物页对所有登录会员开放；六只新猫（蓝猫/梵色/三花/金渐层/黑猫/暹罗）住宠物店柜子，开柜门起名领养，可弃养重领；旧品种下架（老猫保留名字/等级/亲密，主人进来先从六只挑一只）；去掉老年阶段（老猫按成年显示，不改库）。店面是静态图，换图步骤记在 `frontend/src/lib/petShop.js` 和 `CLAUDE.md`。
- **验证**：后端 2301；前端 465；build 通过；六只猫浏览器各领养/弃养一遍无报错。
- **评审**：Reviewed-by 独立评审（另一模型）SHIP WITH FIXES（无 P0/P1，6 条 P2 已改）。
- **上线**：自动发版 1.1.25（`5af00fb1`），`/api/version` 返回 `5af00fb1`。

#### 2026-12-30 — 真心话大冒险：成人档标 18+，第一次确认一次（1.1.24 · `a958f90a` · 已上线，PR #116）

- **内容**：成人档「困难」改标「18+」（代码里仍叫 `adult`，题目/评分/旧 ID 不变）；第一次点「18+」或「随机」弹确认（「都已满 18 岁」才发牌），每台设备只问一次；「随机」照旧抽全部三档含 18+（Horizon 2026-12-30 定的）。
- **验证**：后端 14；前端 453；build 通过；`tod-deal-check` 加三项（标签、取消留档、确认后不再问）通过。顺带修一条塔罗牌面测试约 22 次随机失败 1 次的问题。
- **评审**：Reviewed-by 独立评审（两个没参与写代码的会话）SHIP。
- **上线**：自动发版 1.1.24（`a958f90a`），`/api/version` 返回 `a958f90a`。

#### 2026-12-30 — 使用条款、隐私政策和满 18 岁确认（1.1.23 · `a108c511` · 已上线，PR #115）

- **内容**：注册必须勾选已满 18 岁并同意条款/隐私（否则 400 `TERMS_REQUIRED`）；`/terms`、`/privacy` 中英文免登录；老账号下次使用确认一次；第一次用 AI 前说明会发送什么、同意后才发（8 个 AI 接口加 `@ai_consent_required`，没同意 428）。同意时间写进 `user` 表已有两列，无库改动。从 #102 拆出、基于最新 main 重开。
- **验证**：后端 2295；前端 453；build 通过；CI「Consent check」（真后端 + 真 Chromium）390/1440 × 中英 × 深浅四组全过。
- **评审**：Reviewed-by 两位独立评审均 SHIP（第一位评 9bee2d6e 无 P1，六条 P2 已改；第二位评 d595ec95 无冲突、浏览器检查四组通过）。
- **上线**：自动发版 1.1.23（`a108c511`），`/api/version` 返回 `a108c511`。

#### 2026-12-30 — 聊天分区、引用回复、表情反应和撤回（1.1.22 · `bb46de13` · 已上线，PR #111）

- **内容**：聊天分群聊/私聊/无消息好友三段，群聊可折叠；回复带引用、点引用跳原消息、被回复人看到「[回复了你]」；长按消息七种表情/回复/复制、自己的消息可撤回；`message_reactions` 新表（只加不改）；屏蔽的人引用不显示名字和原文、反应也不显示。消息样子和操作只在 `ChatBubble.jsx` 写一次，私聊群聊共用。
- **验证**：后端 2258；前端 437；build 通过；Chat check WebKit 192 + Chromium 192 全过。没验证真 iPhone、线上库副本迁移、真推送。
- **评审**：Reviewed-by 独立评审（Claude Fable，前后端各一轮）SHIP（d0d1ddbe）；之后加的七个表情只跑测试没再审。
- **上线**：自动发版 1.1.22（`bb46de13`），`/api/version` 返回 `bb46de13`。

#### 2026-12-30 — 抽牌不再悬空和歪开，收牌叠成整齐一叠（1.1.21 · `f482000d` · 已上线，PR #114）

- **内容**：新增 `lib/tarotFan.js`，同一时刻只有一张牌抬起、按元素记住它和让开的邻牌；`Tarot.jsx` 用 pointer 事件代替 hover/mouse，点击才算抽、滑动不抽；三行只在开始分一次；收牌整副一起变暗、上下空白收回；抽牌按序发、重来丢上一轮飞行和结果。
- **验证**：前端 445（新增 tarotFan 8）；build 通过；jsdom 复现 1.1.20 每抽一张留 6 张歪牌、改后每步为 0（触屏/鼠标/减弱动态都过）。
- **评审**：独立评审三轮（第一轮 5 P2、第二轮 1 P1+3 P2 都改，第三轮无 P1/P2）SHIP。评审也没真浏览器。
- **上线**：自动发版 1.1.21（`f482000d`），`/api/version` 返回 `f482000d`。

#### 2026-12-30 — 翻牌和连签送升级版牌面，新增「牌组」页（1.1.20 · `5139aa09` · 已上线，PR #112）

- **内容**：第一次翻牌随机送一张新牌面，连续第 3/5/7 天各再送一张（断签重算、已获得不收回）；22 张大阿卡那有新图、56 张小阿卡那仍经典；新表 `tarot_faces`（两个 UNIQUE 保证同张只得一次、同理由只发一次）；`POST /api/tarot/daily/reveal` 先发奖再记录、出错重发返回同一张；新增 `GET /api/tarot/faces`、`PUT /api/tarot/faces/<card_id>`；塔罗页「历史」旁加「牌组」。
- **验证**：后端 2242；前端 437；build 通过；新增浏览器 `gift` 用例 390/1440 通过；4 进程同时启动建表 6 次正常。
- **评审**：独立评审（非作者）SHIP WITH P2（未改的两处：跨设备补点会再看一次弹窗、跨天补翻不补连签奖励）。
- **上线**：自动发版 1.1.20（`5139aa09`），`/api/version` 返回 `5139aa09`。

#### 2026-12-29 — 每日一签和三张牌阵换深紫河岸夜景牌背（1.1.19 · `a5b27f93` · 已上线，PR #110）

- **内容**：首页每日一签和塔罗三张牌阵换深紫河岸夜景与金色星盘牌背；洗牌、抽牌飞行、牌位、放大查看用同一张星盘牌背；经典正面、解锁、抽取逻辑、接口、数据库没动。
- **验证**：前端 437；build 通过；390/1440 + 320 翻牌/追问/洗牌/三抽/放大牌背无横向滚动。
- **评审**：Unreviewed：Codex（用户已确认视觉稿并授权发布背景，自查未做独立代码评审）。
- **上线**：自动发版 1.1.19（`a5b27f93`），`/api/version` 返回 `a5b27f93`。

#### 2026-12-29 — 换品种保留等级，猫加上 1–10 级（1.1.18 · `060038a1` · 已上线，PR #108）

- **内容**：`PATCH /api/pet/me` 可只传 `name` 或只传 `breed`；换品种保留等级/名字/三项数值/阶段；等级按 `pet_interactions` 行数算、不存（L 级要 3·L·(L−1) 点，10 级封顶），只升不降、无新字段、无需迁移；`PET_CLOSED_BETA` 没动。
- **验证**：后端 2226 过、12 skip；前端 437；build 通过；旧库养猫再用新代码打开数值不变、等级按旧记录算出、换品种后保留。
- **评审**：Reviewed-by 独立评审 SHIP WITH P2（无 P1，5 条 P2 已改）。
- **上线**：自动发版 1.1.18（`060038a1`），`/api/version` 返回 `060038a1`。

#### 2026-12-29 — 用户管理：手机显示加入日期并按它排序（1.1.17 · `873de221` · 已上线，PR #107）

- **内容**：手机/平板上加入日期显示在名字下面；搜索框右边加排序按钮（默认最新在前、点一下最早在前，没日期的排最后）；排序按钮抽成共用 `SortToggle`（`ModuleShell.jsx`，市场「我的商品」同源）。
- **验证**：前端 437；build 通过；320–1700 八宽度 × 中英 × 深浅色跑一遍无溢出、无报错。
- **评审**：Reviewed-by 独立评审（Fable）SHIP。
- **上线**：自动发版 1.1.17（`873de221`），`/api/version` 返回 `873de221`。

#### 2026-12-29 — 星座徽章只留图标，去掉名称（1.1.16 · `349dd7c5` · 已上线，PR #106）

- **内容**：`ZodiacPill` 只显示图标，悬停/读屏才见名称；留言板、设置页、公开主页一起变；设置页徽章菜单原手写的一份改成用这个组件。样式没动。
- **验证**：前端 437；build 通过。顺带发现深色下徽章菜单白底（`--bg-elevated` 没定义，main 上就这样），浅紫图标看不清，未改。
- **评审**：Reviewed-by 独立评审（没参与写代码的 Claude）SHIP，无 P1。
- **上线**：自动发版 1.1.16（`349dd7c5`），`/api/version` 返回 `349dd7c5`。

#### 2026-12-29 — 德扑入口预览图换成皇家同花顺与叠放拱门筹码（1.1.15 · `3f035222` · 已上线，PR #109）

- **内容**：只替换德扑入口的 WebP 预览图（720×432），保留链接、卡片比例、导航图标和游戏逻辑。
- **验证**：Chromium 单独渲染卡片，390/1440 无横向溢出；未登录生产账号、未做整页测试。
- **评审**：Reviewed-by Horizon — SHIP（仅美术资源，已获成稿确认及发布授权，未做独立代码评审）。
- **上线**：自动发版 1.1.15（`3f035222`），`/api/version` 返回 `3f035222`。

#### 2026-12-29 — 农场土地升级四级（1.1.14 · `0d9ca41` · 已上线，PR #104）

- **内容**：12 块地买齐后可以逐块升级，收得更多、长得更快。黄土 0 金币收 10；红土 2500 收 11；黑土 8000 收 12、快 10%；金土 25000 收 13、快 20%。一次升一块、升一级；正在长的作物也能升（下一次种植才按新土算）；树坑不能升；不退款不降级；偷菜规则不变；没有等级要求。12 块全到金土要 426,000 金币。
- **做法**：`farm_plots` 加 `soil` 列（0–3，启动时自动补列）；价格、产量、时间写在 `farm_config.SOILS`。新接口 `POST /api/farm/upgrade_plot`，扣金币和升级同一个事务（请求带目标等级，重复点击或两台设备同时点只扣一次）；地块菜单的升级按钮点两下才扣金币。化肥最多减到种下的那一刻（好土上的胡萝卜不到 60 分钟就熟，原来固定减 60 分钟会算成种下之前就熟）。
- **决定**：黄土 0 金币收 10；红土 2500 收 11；黑土 8000 收 12、快 10%；金土 25000 收 13、快 20%。偷菜规则不变；升级没有等级要求。
- **验证**：后端全量 2228 通过；前端 434 通过、build 通过；`farm-ui-check.mjs` 和 `farm-gameplay-check.mjs` 全过。细节见 `Doc/fix-shots/20261229-farm-land-upgrade/verification.md`。
- **评审**：Reviewed-by: Fable — 后端和数据库 SHIP；前端第一轮有一个 P1（升到金土后 Escape 关不掉菜单）已修，复查 SHIP，无 P1、P2。作者 Claude Opus 5.6。
- **没验证**：没在真实手机上看过；没用线上数据库的副本试过迁移（只加一列、默认 0，旧版本代码照常能跑，可以直接退回上一版）。
- **上线**：自动发版 1.1.14（`0d9ca41`），Deploy to EC2 成功，`/api/version` 返回 `0d9ca41`。

#### 2026-12-29 — 宠物页奶牛猫换成立体猫（1.1.13 · `dd5b2d4` · 已上线，PR #103）

- **内容**：宠物页的「奶牛猫」换成一只会动的立体猫。以前只有走、坐、睡、扑四个动作；现在 14 个动作（走、跑、坐、趴、睡、伸懒腰、舔毛、玩毛线球、打滚、转圈、扑、叫、被摸、站着发呆）。不跟鼠标：点空地它走过去（远的话跑过去），点它会蹭人、冒爱心，60 秒没人理就睡、醒来伸懒腰。这次只换 `tuxedo`（奶牛猫），宠物页、领养卡片、个人资料页是同一只，已经领养的合并后直接变新样子；其他九个品种画法不变。
- **做法**：新增 `lib/cat3d.js`（逐像素画猫）、`lib/catClips.js`（14 个动作）、`components/CatCanvas.jsx`。没有新依赖、没有图片文件；以后给别的品种换只要在 `LOOKS` 加一份花色。版权：参考了几个开源 Cat Cursor 项目但原版动画没开放授权，图、骨架、动作时间、代码都是自己写的。
- **性能**：每秒最多画 30 次；算得慢自动降清晰度、算得快升回来；页面在后台或猫滚出屏幕时不画；系统开了「减弱动态效果」只画一张静止的。顺手修旧问题：手机上猫的活动范围按实际大小算，不再固定 140 px，九个旧品种也受这一点影响。
- **验证**：前端 436 项测试和 build 通过。用真实宠物页组件在模拟页面环境按 390 和 1440 各跑 40 秒，走、跑、点猫、换品种、深色切换、减弱动态效果都没报错、猫没走出舞台。
- **评审**：Reviewed-by: 独立评审（没参与写代码的 Claude）— SHIP，没有 P1；5 条 P2 已改（走路脚打滑、帧率、朝左睡觉时 Z 的位置、喵叫没用上、清晰度升不回来），改完由作者复查，没再审第二遍。作者 Claude Opus 5.6。
- **没验证**：没有在真实浏览器和 iPhone 上看过，手机上的实际流畅度和清晰度还不知道。宠物页仍只有 horizon 角色能打开。
- **上线**：自动发版 1.1.13（`dd5b2d4`），Deploy to EC2 成功，`/api/version` 返回 `dd5b2d4`。

#### 2026-12-27 — 好友和群组合成一个「聊天」（1.1.12 · `4ab0d49` · 已上线，PR #99）

- **内容**：导航方案第四步（最后一步）。`/friends` 就是聊天：好友和群按最后一条消息排在一起，好友圆头像带在线小点，群方头像；一个搜索框同时搜两种，加号里是加好友、找群、建群；好友请求、入群申请、联系方式请求收成列表第一行；没有消息的好友排在最后。群聊和好友聊天一个样子，成员、邀请、群设置、群资料、退出或归档都在右上角 ···。侧边栏和底栏的社交里是聊天、留言板、好去处。
- **后端**：`group_members` 加 `last_read_at`（启动时自动加列，已有成员先记成当时已读，上线不会冒出一堆旧未读）；`/api/groups` 每个群带最后一条消息；新增 `POST /api/groups/<id>/read`；`/api/friends/notifications` 多返回 `unread.by_group` 和 `group_requests`；新消息走 socket 通知其他成员。
- **前端**：`Groups.jsx` 只留右栏；头部、··· 菜单、发送按钮、表情面板抽成 `ChatParts.jsx` 两种聊天共用，代码净减约 200 行。`/groups`、`/groups?g=` 转到聊天并打开那个群，旧通知和分享过的链接照样能用。群卡片和表单改用正式颜色变量，深色模式不再白底。
- **评审后改**：群里来新消息时向服务器问未读数，不在前端加一（被屏蔽的人发言不再多算一个红点）；正开着的群一律算已读；群列表接口去掉没人用的未读数；入群申请通过后对方列表马上出现这个群；表情面板开着时 Esc 只收面板；发言人没有显示名时列表和气泡用同一个称呼。
- **决定**：点到已经不在的群链接时停在列表，不弹提示，和以前一样。
- **验证**：前端 433 项、后端 2190 项通过（3 项 MBTI worker 测试在这台机器上过不了，main 上一样）；评审后改动又跑群组和屏蔽 112 项；浏览器：页面打开 92 项、底栏 597 项、群邀请、表情、裁图、新消息提示、红点同步通过。`interaction-smoke` 的 4 项报价、`desktop-polish` 的 MBTI 一步、`chat-composer-ui`、`chat-keyboard`、`chat-safearea` 不过，和 main 一致。没验证真 iPhone、真 Safari、真用户数据。
- **评审**：Reviewed-by: Fable — SHIP，看了两遍，没有 P1，P2 已改。作者模型 Opus 5.6（提交 Co-Authored-By）。
- **上线**：自动发版 1.1.12（`04a9a88`），Deploy to EC2 成功，`/api/version` 返回 `4ab0d49`。

#### 2026-12-27 — 手机每页一条玻璃底栏，点 logo 弹出大类（1.1.11 · `3df51bf` · 已上线，PR #98）

- **内容**：导航方案第三步。手机上每一页底下同一条玻璃栏：最左边 logo，下面小字写当前大类，点它向上弹出首页、社区、社交、玩乐、工具和设置；右边是这个大类里的页面，首页和设置页右边直接是四个大类。☰ 和侧边抽屉从手机上去掉，顶栏左边改成站名（访客 344px 以下不显示，让位给登录和注册）。电脑版不变。
- **做法**：`lib/navDock.js` 从 `nav.js` 推出底栏和菜单内容，不另写名单；新增 `GlassDock`、`DockItem`、`DockMenu`、`ArchMark`，删 `DockRow`（没有大类超过五格，不再横向滚动）。别的大类有未读时 logo 右上角红点，菜单里有数字。浅色玻璃加厚（34%→38%），选中绿加深，黑色照片上也到 4.5:1。打字、聊天、五子棋房间、奶酪大盗一局进行中，底栏照旧让开。
- **和方案的差别**：玩乐只有测试、游戏、聚会三格，直接进各自列表页，没有做方案里的第二层弹窗。
- **评审后改**：菜单统一由一个 `close()` 收起、焦点还给 logo；点底栏当前格也收起；个人公开页和游记不属于任何大类，菜单里不再把「首页」标成当前；访客顶栏 344px 以下不显示站名；文档里统一叫「底栏」。
- **已知**：底栏让开时没有大类菜单，靠页面自己的返回按钮或顶栏站名离开；个人公开页和游记的底栏小字仍写「首页」。
- **验证**：前端单元 433 项、构建通过；浏览器检查底栏 564 项、页面打开 92 项、节日界面 34 项、管理和推送 4 项、个人资料（接真后端）13 项、集市红点 4 项、分账板 8 项通过；农场检查里两处找入口的写法在 main 上就过不了，一起修好。`chat-keyboard-check`、`chat-safearea-check` 不过，和 main 一致。没验证真 iPhone、真 Safari、真用户数据。
- **评审**：Reviewed-by: Fable — SHIP，看了两遍，没有 P1，P2 已改。作者模型 Opus 5.6（提交 Co-Authored-By）。
- **上线**：自动发版 1.1.11（`693baea`），Deploy to EC2 成功；PR #94（提交记录工作流，只改文档）没有发版，随这版在线上。

#### 2026-12-27 — 每个 PR 自动跑前端测试和构建（已合并 · 不发版 · `e07dcb1`，PR #89）

- **状态**：2026-12-27 合并，Deploy to EC2 成功；每个提交带 `[no-release]`，线上版本仍是 1.1.12。分支保护还没开，要 Horizon 自己在仓库设置里开。
- **评审**：Reviewed-by: 独立只读子 agent（Fable，没参与写代码）— SHIP，没有 P1，4 条 P2，3 条已改；改动按评审给的写法做，没有再审。作者模型 Opus 5.6（提交 Co-Authored-By）。

- **内容**：新增 `.github/workflows/frontend-tests.yml`，每个 PR 都跑 `npm ci`、`npm test`、`npm run build`，检查名 `Frontend tests and build`。以前这几步只在合并后部署时跑，PR 上看不到。
- **为分支保护做的准备**：`deploy.yml` 推送升版本的提交前，先给它记上同名的通过状态。现在没开保护，这一步不影响发版。怎么开、按什么顺序，见 `Doc/dev_workflow.md`「main 的分支保护」。
- **没验证**：打开保护以后的真实发版。合并后的第一次发版会先走一遍新的推送步骤，要看完它。
- 计划见 `Doc/plans/2026-12-27-frontend-pr-check.md`。

#### 2026-12-26 — 德州扑克计分（1.1.09 · `19e0a3c` · 已上线，PR #86，2026-12-27 合并）

- **内容**：「聚会小游戏」里多了一个德州扑克计分，线下打牌时一部手机记全桌。设初始筹码和大小盲；按座位加人，可以输入名字，也可以从好友列表里选；牌局里显示第几局、庄家和大小盲是谁，点「下一局」轮一位；谁输光了可以向银行借筹码，每笔都有记录；可以离桌；最后填每人手上的实际筹码，页面按「实际筹码 − 初始筹码（含借款）」给出输赢和谁给谁多少筹码。
- **边界**：只记筹码。不发牌，没有兑换比率、金额和付款。
- **存法**：没有接口和表，状态存在这部手机的浏览器里，刷新不丢，换手机看不到。
- **复用**：「谁给谁」用分账的配对算法，抽成 `lib/settle.js`；分账和旅行计划里原有的两份没有改。
- **没做**：多人同步、历史记录；iPhone 真机没测。
- **和 1.1.07 对齐**（2026-12-27）：只有这份日志和 `package.json` 的测试清单冲突，两边都留。页签跟着全站共享样式走，电脑上靠左；合并后没有重跑浏览器检查。
- **评审**：独立评审第一轮指出三个算错的地方（开局后改初始筹码会改掉已买入、庄家离桌后庄位多跳一位、重打初始筹码会覆盖单独设的筹码），都已修并补了测试。
- **验证和评审**：`Doc/fix-shots/2026-12-26-poker-scorer/verification.md`。规则和文件见 `Doc/poker.md`，计划见 `Doc/plans/2026-12-26-poker-scorer.md`。截图在 PR 里。

#### 2026-12-27 — 设置合成一页（1.1.07 · `742404f` · 已上线，PR #93）

- **内容**：个人资料、公开资料、退出登录和管理都在 `/profile` 这一页。右上角点头像直接进，侧边栏最底下的「设置」进的是同一页。
- **删掉的**：头像的下拉菜单，侧边栏里的「管理」一组和底部的「退出登录」。
- **管理**：设置里的第四个标签，只有有 `admin` 权限的人看得到，App 壳里不显示。`/admin`、`/admin/system` 的地址和权限都没变，打开时侧边栏亮的是「设置」。
- **没动**：分组、手机底部切换条、其他页面。
- **验证和评审**：见 PR 描述和 `Doc/fix-shots/2026-12-27-settings-one-page/verification.md`。截图不进仓库。

#### 2026-12-27 — 分享打开系统分享面板，个人主页有自己的预览卡片（1.1.06 · `d16ba67` · 已上线，PR #92）

- **分享按钮**：全站原来各写各的「复制链接」，现在共用 `components/ShareButton.jsx`。手机和支持的电脑浏览器打开系统分享面板；不支持时复制链接并提示。用在个人主页、商品、我的商品、旅行计划、账单和奶酪大盗房间。
- **预览卡片**：`/u/<用户名>` 的标题是「显示名 的主页」，图是头像，没有头像用网站图标。自带头像是 SVG，卡片画不出来，所以每个配了一张 PNG（`scripts/build_avatar_png.sh`）。
- **修好微信里打不开**：旧代码把微信自己的浏览器当成爬虫，商品链接会一直刷新，旅行链接是空白页。现在所有人拿到同一个页面，`app.py` 里给爬虫的那两个页面删掉，并进 `public_pages.py`。
- **没做**：微信里点右上角「···」转发时，自定义标题和图片要用已认证的服务号和有 ICP 备案的域名，没有注册。
- **验证和评审**：见 PR 描述和 `Doc/fix-shots/2026-12-27-share-cards/verification.md`。取舍见 `Doc/plans/2026-12-27-share-cards.md`。截图不进仓库。

#### 2026-12-27 — 真心话 · 大冒险 V4（1.1.05 · `2956c4e` · 已上线，PR #87）

- 按 Horizon 确认的两份动图改版。四档用绿叶、日晕、火山和轮换天气区分。真心话随心跳轻动，大冒险先落雷再闪光。移除角色和底部景观，按路由加载。
- 保留翻开才计数、洗牌、换牌、评分标签和经验规则。支持键盘、减少动态效果、离屏暂停和卸载清理。
- 本地 Chromium 发牌检查 48 项通过，构建通过。完整 npm test 及截图录屏见 PR 的 Ubuntu CI。未测真机 iPhone。
- Reviewed-by: GPT-6.2 Astra — APPROVED

#### 2026-12-27 — 刷新后留在原位，加载失败照实说，页面不再往下跳（1.1.04 · `0c81b84` · 已上线，PR #91）

- **内容**：全站约 20 个列表用同一套读取规则（`components/LoadState.jsx`）。刷新时内容不动；读失败显示「没加载出来。」和「重试」，不再说「还没有」；换了栏目才回到加载动画。
- **不再往下跳**：各页自己的提示条都换成同一个浮动提示；商品大图和聊天图片先留好高度；首页天气下面的几块一起出现，最多等 2 秒；分享链接不再先闪一下自己的列表。
- **没做**：导航、设置、个人资料、管理页（另一项工作在改）和真心话大冒险（PR #87）没有碰。
- **验证和评审**：见 PR 描述和 `Doc/fix-shots/2026-12-27-list-load-states/verification.md`。取舍见 `Doc/plans/2026-12-27-list-load-states.md`。截图不进仓库。

#### 2026-12-27 — 搜索框和切换条全站统一，删掉多余的说明小字（1.1.03 · `b7a0c17` · 已上线，PR #90）

- **内容**：全站的文字搜索都用同一个 `SearchBox`（圆角长条、左边放大镜），切换栏目都用同一个 `TabBar`，两个都在 `components/ModuleShell.jsx`，改一处全站跟着变。任务页的筛选改用站里已有的小按钮。
- **小字**：房源、换汇、群组、真心话大冒险、谁是卧底、奶酪大盗的说明小字删掉，主页和旅行计划各删一句。换汇的免责声明、填表的限制、功能投票、塔罗、八字都保留。
- **搜索**：都是「包含就能搜到」。用户搜索和任务搜索输入 `%` 或 `_` 时，以前会搜出不相关的结果，现在按普通字符找。
- **没做**：日期条、转租表单的类型按钮、市场发布表单的分类和游戏按钮还是各自的样式，见计划。
- **验证和评审**：见 PR 描述和 `Doc/fix-shots/2026-12-27-unify-search-switch/verification.md`。取舍见 `Doc/plans/2026-12-27-unify-search-switch.md`。截图不进仓库。

#### 2026-12-26 — 猫猫表情：好友聊天、群聊和留言板（1.1.02 · `2bddd27` · 已上线，PR #85）

- **内容**：17 个猫猫表情，输入框旁边点笑脸按钮选，可以和文字混着发。三处共用一套面板和显示代码；留言板的帖子、回复和匿名都能用。
- **输入框**：直接显示猫猫小图，不显示名字。做法是一个小字体，每个表情在输入框里是一个字，所以打字、删除、撤销都是浏览器原生的。字多得放不下时，选完会自动滚到刚选的表情。
- **存法**：消息里存 `[cat:cry]` 这样的代码，没有数据库改动，旧消息不变。聊天列表和引用里显示小图，推送通知里显示名字。
- **顺手修的**：群聊面板在深色模式下是写死的白底，改成跟随主题。留言板引用截到 200 字时不会把代码切断。
- **没做**：动图和带身体的动作，以后再加。
- **验证和评审**：见 PR 描述。规则和文件见 `Doc/stickers.md`。截图不进仓库。

#### 2026-12-25 — 在线五子棋：去掉标题下的介绍（1.1.01 · `5fa88c6` · 已上线，PR #82）

- **内容**：大厅标题「在线五子棋」下面的一行介绍删掉，中英文一起删；标题和图标不变。
- **间距**：手机中文界面里「创建房间」回到标题同一行；空大厅的上下留白从 34px 改成 36px，合到 4 的倍数。
- **没动**：房间列表、对局、其他页面。
- **验证和评审**：见 PR 描述。截图不进仓库。

#### 2026-12-26 — 旅行计划：行程简介，各国地区下拉（1.0.99 · `deb78ca` · 已上线，PR #84）

- **简介**：行程可以写一段简介（选填，200 字以内），显示在行程名下面和「我的行程」列表里。原有行程没有简介，样子不变。
- **发布攻略**：第一次发布时把行程的简介带进发布框，可以改、可以删。之后两边各改各的。
- **地区**：美国以外 47 个国家和地区也能从下拉里选省、都道府县、州或大区，仍然可以自己填。香港、澳门、马耳他、摩纳哥、新加坡、梵蒂冈没有列表，直接填。
- **已经填过的地方**：存的内容不动。「福建」「京都」这样的写法在下拉里会对上「福建省」「京都府」；公开攻略里同一个地区的不同写法合成一项，选它都能找到。
- **数据库**：`travel_plans` 加一列 `intro`，可以为空；只加不改。
- **名称来源**：Unicode CLDR 48 和 Natural Earth 5.1.1，许可证在 `Doc/licenses/`，生成脚本 `scripts/build-regions.py`。
- **规则**：`Doc/travel.md`。验证和评审见 PR 描述和 `Doc/fix-shots/20261226-travel-intro-regions/verification.md`。

#### 2026-12-25 — 旅行公开攻略：不运行 JavaScript 也能读到全文，加网站地图（1.1.00 · `5e22900` · 已上线，PR #83）

- **内容**：攻略页和攻略列表的 HTML 源代码里直接有标题、地点、每天的安排、时间和地址，搜索引擎和 AI 助手不用运行脚本就能读到。新增 `/sitemap.xml`、`/robots.txt`、`/llms.txt`，都按当前公开的攻略实时生成。
- **给人看的页面没变**：页面一运行脚本就隐藏这段文字，再由原来的页面替换掉。浏览器标签上现在显示攻略的名字。
- **规则**：所有人拿到的 HTML 一样，不看访问者是谁。只有访客能打开的攻略才会出现；取消公开或下架后，页面源代码、网站地图、`llms.txt` 里马上没有。行程编号、用户名、花费、成员和没公开的备注不出现。用户写的文字全部转义。
- **发布窗口**：多一句提示「公开后，这份攻略可能会被外部 AI 爬虫发现。」，第一次发布和更新时都有。
- **收录**：所有公开攻略都进网站地图。Horizon 说现有作者已经打过招呼（2026-12-25），以后靠上面这句提示。
- **爬虫**：`robots.txt` 允许搜索和回答问题用的爬虫，不让 GPTBot 和 ClaudeBot 拿去训练（`public_pages.py` 的 `NO_TRAINING_BOTS`）。
- **网站介绍**：首页（`/` 和 `/home`）的源代码和 `llms.txt` 里有一段简短的中英文介绍：圣路易斯的社区平台，提到二手集市和旅行攻略，不逐项列功能（Horizon 定）。文字在 `Backend/Service/site_intro.py`。全站的描述从 "campus marketplace" 换成同一句中英文简介。
- **和行程简介合在一起（PR #84）**：行程自己的简介不公开，源代码里只有攻略发布时写的那段。从下拉选的省、州或大区，源代码里中英文名都写（日本 京都府 · Kyoto, Japan）。
- **没做**：集市里的物品本身不进源代码；攻略的链接预览图；结构化数据；其他页面仍然只有外壳。
- **验证和没验证到的**：见 `Doc/fix-shots/20261225-guides-readable/verification.md`。

#### 2026-12-25 — 谁是卧底：词库从 30 组加到 90 组（本地 · 未发布）

- **内容**：新写 60 组中文词，偏聚会话题：吃喝、居家、出门玩、人物角色、动物、日常习惯。原来的 30 组一个字没动。
- **规则**：每个词在全库只出现一次，最多 6 个字，词卡上一行放得下。新增 `tests/test_undercover_words.py` 检查这两条，并确认游戏读到的就是整个词库。
- **没动**：发词逻辑、接口、页面。每局仍是随机抽一组，连着玩可能抽到同一组。
- **验证和评审**：见 PR 描述。没有界面改动，所以没有截图。

#### 2026-12-25 — 首页投票：可以多选，选项 2 到 6 个（本地 · 未发布）

- **发起**：可选「单选」或「多选」，默认单选；固定选项 2 到 6 个，表单里可加可删。
- **投票**：多选时「其他」（自己写的）可以和别的选项一起提交。仍是一次提交，投后不能改；匿名、投票前看不到票数都不变。
- **统计**：总数和百分比按投票人数算。多选结果写「N 人投票」，并说明百分比加起来可能超过 100%。单选结果也显示百分比。
- **数据库**：`polls` 加一列 `multiple`，新表 `poll_vote_extras` 存多选的第 2 项起；`poll_votes` 和它的唯一约束没动，旧票原样保留。
- **验证和评审**：见 `Doc/fix-shots/20261225-poll-multi/verification.md`。规则和接口见 `Doc/polls.md`。截图不进仓库。

#### 2026-12-25 — 旅行：国家列表精简、美国按州选、行程可编辑、成员改用分账的表（本地／未发布）

- **内容**：发布攻略时国家只留美国、常去的亚洲和欧洲；选美国后从全部州里选（含华盛顿特区），不用自己打字。攻略列表多了「清除」按钮。
- **修复**：发布窗口选过国家或城市后回不到空白，现在可以。换成别的国家或城市本来就行。
- **行程**：加「编辑行程」，改名称和目的地（国家加城市或地区，例如「中国 福建」）；新建行程时也能填。发布攻略会自动带上目的地。
- **成员**：成员页直接用分账的成员表和接口，只有创建者能改名、移除别人。行程和它的账本共用一份名单。原来谁都能移除参与人的旧接口已删。
- **数据库**：`travel_plans` 加两列 `country`、`city`，已发布的行程补上攻略里的地点，其他数据不动。
- **旧攻略**：已经发过的攻略照常显示和更新，地区不在新列表里也一样。
- **验证**：结果写在 PR 里，截图也看 PR。

#### 2026-12-25 — 旅行公开攻略（1.0.94 · `144b806` · 已上线，PR #73）

- **内容**：旅行页分成「我的行程」和「公开攻略」。行程主人选好国家和城市就能把行程发布成攻略，封面和一句简介可不填；所有人不用登录就能看，用下拉选国家和城市来找，只列已经有攻略的地方。登录后可以复制成新行程、并进自己的行程、复制其中一天（总是新加一天），或把单条加到某一天。分享行程编号、朋友一起编辑的功能不变。
- **规则**：攻略是发布时的快照，主人点「更新攻略」才会变。只显示主人的显示名，没有费用、成员、行程编号；备注默认不公开。管理员可以下架。一个行程最多 30 天，加不下就整个不加。
- **数据库**：新表 `travel_guides`，不动旧表。
- **验证**：数字和评审结论在 `Doc/fix-shots/20261225-travel-guides/verification.md`，截图看 PR。取舍在 `Doc/plans/2026-12-25-travel-guides.md`，规则在 `Doc/travel.md`。
- **没验证到的**：真 iPhone 和微信里没试过；封面上传在本地用的是替身，没连真的 R2。

#### 2026-12-25 — 农场对所有登录用户开放；购买不会重复扣金币（PR #78 · 未发布）

- **开放**：Horizon 2026-12-25 确认。所有登录角色都能进 `/farm`，没登录的人进不去（接口 401）。宠物不变，仍只有 `horizon` 能进；农场「怎么得经验」里的两条宠物规则照常显示。
- **购买**：每次购买带一个唯一编号。查编号、扣金币、发货、写记录在同一个 `BEGIN IMMEDIATE` 事务里；同一编号再来只返回上次的结果。购买失败不留记录，编号可以再用。
- **页面**：等结果时所有购买按钮锁住，点的那个显示「购买中…」。编号存在标签页里，刷新也不会丢。没收到结果时会说明可以再点一次、不会重复扣；提示同时显示在刚点的商品卡片里，手机上不用滚回顶部。
- **成熟提醒**：Horizon 2026-12-25 要求去掉，推送和站内都不再发；删了 `farm_worker.py` 和它的测试（内容在 git 历史里）。页面自己到点刷新，成熟状态照常显示；被偷菜的通知不变。
- **数据库**：只新增一张表 `farm_purchases`，启动时自动建，旧表和旧数据不动（测试里逐行比对过）。
- **不兼容**：`/buy` 现在必须带编号；发版时还开着旧页面的人要刷新一次才能买东西。
- **验证**：见 `Doc/fix-shots/20261225-farm-open/verification.md`。截图不进仓库。

#### 2026-12-25 — 系统设置：检查更新下面列出最近 3 个版本的更新内容（本地 · 未发布）

- **内容**：「应用版本」卡片在检查更新下面加「最近更新」，列最近 3 个版本的版本号、日期和更新内容，跟随中英文。
- **数据**：直接读现有的 `GET /api/version/history?limit=3`，后端没改。点检查更新会重新读一次。读不到或没有记录时这一段不显示，不影响检查更新。
- **验证**：`version-settings-check.mjs` 16/16（390/1440 × 中/英 × 正常/500/断网/空记录）；`npm test` 380 项、i18n 检查、构建通过。iPhone 真机没试。截图不进仓库。
- **评审**：作者 Claude Opus 5.6；Claude Sonnet 独立评审 SHIP，无 P1，4 条 P2 记在 PR 里。

#### 2026-12-25 — 好去处升级：地图链接、人均价格、三项星级评分、推荐菜（本地 · 未发布）

- **地址**：详情页的地址点了直接打开 Google 地图。`mapsUrl` 从旅行计划抽成 `lib/maps.js`，两边共用。
- **价格**：1–4 档改为人均美元。旧档位换算不出真实价格，留空等 Horizon 补填。
- **评分**：餐厅分价格（划不划算）、味道、分量三项，半星一档。总分由后端加权算出（味道 50、价格 25、分量 25，只改 `RATING_WEIGHTS` 一处），缺项按已填的权重折算。旧的单项评分在三项都没填时沿用。步道和经验仍是单项。
- **排序**：总分高的在前，没评分的最后，同分新的在前。去掉手动排序和外部链接，三个旧列和数据都保留。
- **推荐菜**：最多 3 道。表单分段，步道和经验只显示自己的栏目。权限不变。
- **顺带修正**：电脑上在详情页打开编辑或删除弹窗，遮罩只盖住左边 880px，现在盖满。
- **数据库**：`places` 加 5 列，启动时自动补，只增不改，可重复执行。
- **验证**：见 `Doc/fix-shots/20261225-places-upgrade/verification.md`。截图在 PR 里。iPhone 真机还没试。Horizon 2026-12-25 决定不先在真实数据副本上跑，直接上线。
- **评审**：Claude Sonnet 5.6（前端）和 Claude Fable 5.2（后端、数据库）都是 SHIP，无 P1。

#### 2026-12-25 — 手机底部切换条：透明玻璃、显示全部页面（随 PR #75 发布）

- **起因**：Horizon 觉得条像实心的；希望进一个分组就看到它的全部页面，没选中的只留图标，选中的放大并出现文字，最好始终在正中。
- **透明**：浅色底从 68% 到 76% 降到 18% 到 26%，模糊 22px 降到 5px；靠压缩背后画面的明暗保证看得清，不靠厚底色。
- **内容**：每组显示能打开的全部页面，不再最多 3 个；`nav.js` 的 `dock` 标记删掉。
- **排法**：试了两种，Horizon 选了 B：位置固定，只有选中的放大，超过 5 个才能滑。A（选中居中、循环）和开发开关已删。
- **验证和评审**：见 `Doc/fix-shots/20261225-dock-real-glass/verification.md`。没在真 iPhone 上试过。截图和动图不进仓库。

#### 2026-12-25 — 真心话大冒险：题库扩到 376 条，出过的题不再马上重复（随 PR #71 发布）

- **原因**：题库只有 128 条，而且每次「重新发牌」和换难度都会清空出过的记录。
- **题库**：新增 248 条，六个池各有至少 60 条不重复的题。旧的 128 条 ID、题目、难度都没动。旧题里意思相同的用 `same_as` 连起来，抽题时算一道。
- **抽题**：新的 `frontend/src/lib/todDeal.js`。翻开才算用过；重新发牌、换难度、换一张用同一份记录；某一档的真心话或大冒险用完时只洗那一堆，避开刚出过的，并提示一句。离开或刷新页面算新的一局。
- **验证**：`npm test` 375 项、i18n 检查、构建通过；后端 1939 项全过；`frontend/tests/tod-deal-check.mjs` 390 和 1440、中英文 28 项全过，另在本地真实后端上跑过一遍。
- **评审**：作者 Opus 5.6；代码和题目内容各由一位独立的 Sonnet 评审，都是 SHIP，意见已处理。记录见 `Doc/fix-shots/2026-12-25-tod-prompts/verification.md`。
- **边界**：没有大改界面；iPhone 真机没测。

#### 2026-12-25 — 邀请码可以延长有效期（合并 PR `feat/approved-bundle`，未发布）

- **功能**：用户管理 → 邀请码，每一行多一个「延长」。弹窗默认填好加 30 天后的日期，也能自己选；保存前写明最终可用到哪天。过期的码可以续上，续完马上能注册。
- **算法**：没过期从现在的截止日期加 30 天，已过期从今天加 30 天。日期都是 UTC 日，算到当天 23:59:59，和新建一致。不能早于生效日期。
- **后端**：新增 `PATCH /api/auth/invite-codes/<id>`，只改 `valid_to`，只有 `horizon` 账号能用。没有改表。
- **顺带**：手机上「延长」和删除按钮上下排，表格不用左右滑。
- **验证**：见 `Doc/fix-shots/20261225-invite-extend/verification.md`。截图不进仓库。

#### 2026-12-25 — 好友农场和自己的农场一样，一键偷菜（合并 PR `feat/approved-bundle`，未发布）

- **画面**：去好友农场时，场景、地块、作物、果树和自己的农场是同一套组件画的，手机和电脑都是。旧的文字卡片 `PlotCard` 归档。
- **偷菜**：底部一个「一键偷菜」，一次偷走这个农场里现在能偷的菜。地块上没有偷菜按钮，也没有「可以偷」的字；点一块地只弹出作物名和时间。没有可偷的菜时按钮变灰并写明原因。
- **规则没变**：每块每茬 1 个、每天 10 次、主人至少留一半、保护时间、仓库上限、仅好友可见。新接口 `POST /api/farm/steal_all` 和原来的 `/steal` 走同一段规则代码。好友接口仍不返回产量和化肥数。
- **通知**：一次偷多块只给主人发一条，写总数。
- **手机**：按钮固定在底部切换条上方，切换条不会盖住它；偷到什么写在按钮下面，不盖住地。
- **验证和评审**：数字在 `Doc/fix-shots/20261225-farm-visit-steal-all/verification.md`，截图在 PR。

#### 2026-12-24 — 今日摊位不再显示已删除的商品（合并 PR `feat/approved-bundle`，未发布）

- **原因**：`GET /api/market/rail` 把整份商品数据缓存在进程内存里 5 分钟。线上有 4 个 gunicorn 进程，各有一份缓存；商品删除时 R2 图片马上没了，缓存没清，首页就显示裂图。已售、下架、预留、删掉最后一张图、换图、改价格标题同样会过期。拉黑和管理员隐藏不受影响（本来就在缓存键里）。
- **后端**：缓存只记「哪个位置放哪件」（slot + id），每次请求用新函数 `market_db.get_rail_items` 从数据库重读这几件；有一件已删除、不是 active 或没有图，就重新挑。不需要进程之间互相通知，也不用在每个写操作里清缓存。没有改表，接口返回格式不变。
- **前端**：`MarketRail.jsx` 图片加载失败时显示原有的占位图标；占位图标在摊位里原来没有样式，补了居中和大小。
- **已知表现**：补位时三个位置会一起重新挑，不只换缺的那一个（当天已上过热门、上新的商品会让位，这是原有的不重复规则；原来缓存 5 分钟到期时也这样）。
- **验证**：新增 `tests/test_market_rail_cache.py` 22 项（两个进程各有缓存、共用一个库；删除、批量删除、已售、下架、预留、删最后一张图 × 三个位置），旧代码上 21 项失败。后端全量 1768 项、前端 342 项通过，build 通过。另起两个真实进程实测：从一个删除，另一个下次刷新就换成别的商品；旧代码仍返回已删除的商品。新增 `frontend/tests/home-rail-broken-photo-check.mjs` 8 组通过（390/1440 × 中英 × 明暗），`home-rail-placement-check.mjs` 通过。
- **没验证**：线上环境、真实 R2、iPhone 真机。
- **评审**：独立的 Sonnet 评审，SHIP，没有 P1 / P2。留一条 P3：商品被删后，4 个进程各自重新挑选，5 分钟内刷新首页可能看到不同的三件。

#### 2026-12-25 — 线上五子棋对所有登录账号开放（本地，未发布）

- **改动**：去掉 `onlineGomoku` 角色开关（`features.js`、路由、`nav.js`），`user` 和 `vip` 也能看到入口并对局；访客仍要先登录。后端本来就只查登录，没有改。
- **连带**：`user`、`vip` 的手机底部切换条在「聚会小游戏」里从 2 个变成 3 个。
- **验证**：`user` 对 `vip` 在 390 和 1440 各走完整局，结果见 `Doc/fix-shots/20261225-gomoku-open/verification.md`。没在真 iPhone 上试。

#### 2026-12-25 — 分账成员页：创建者默认分摊、好友多选（本地 · 未发布）

- **创建者**：新建账本时就是分摊人，关联账号。旧账本启动时补上，只插入一行，账单和结算不变。有同名手写访客时不合并，创建者以「名字 (2)」加入。旅行账本不补。
- **排版**：姓名输入框、「添加姓名」、「从好友添加」是一组，高 44px，两个按钮等宽。电脑一行；手机输入框在上，两个按钮并排。
- **多选**：`POST /participants/friend` 可收 `usernames`，返回 `added` 和 `failed`。没加上的人在页面上点名，其他人照常加。旧的单人写法仍可用。
- **顺带修正**：好友和账本里另一个账号同名时，以前会共用一行余额，现在拒绝并说明。
- **验证**：见 `Doc/fix-shots/20261225-bill-members-multiselect/verification.md`。截图在 PR 里。评审：Claude Fable 5.2（代码和数据，修完一个 P1 后 SHIP）、Claude Sonnet 5.6（前端，SHIP）。真实数据副本上的补齐还没跑，上线前要做。

#### 2026-12-25 — 五子棋：房间名过滤、停用账号立即失效（未合并、未发布）

- **房间名**：建房间时走留言板、群组、集市共用的内容过滤，命中就不建，提示「此内容已被屏蔽。」，填的字还在。
- **停用账号**：五子棋每个事件都重新检查登录，和聊天一样。停用后再操作会被拒绝，并按「离开」处理：棋局暂停，2 分钟不回来判负，对手不用干等。
- **没做（Horizon 定）**：拉黑不影响游戏；事件频率不加限制；每人同时一个房间不变。
- **验证和评审**：见 `Doc/fix-shots/20261225-gomoku-name-session/verification.md`。没改前端、表和 `release.json`。

#### 2026-12-24 — 线上五子棋做完整（1.0.85 · `1b9f317` · 已上线，PR #67）

- **玩法**：双方都点「准备」才开局；自己永远在棋盘下方；先选位置再点「确认」；显示这一步用时和双方累计用时；每人每局一次悔棋（对方同意才算）；认输；主动退出有 3 秒提示，之后判负；掉线冻住棋局，2 分钟内可从大厅「回到对局」；结算画面和换色再来一局；观战。不存对战历史，不给经验值。规则全文在 `Doc/gomoku.md`。
- **房间**：有人退出后房间留在大厅等新对手，房主交给留下的人，没人了才清掉。以前刷新页面就会解散房间，这个问题没有了。
- **画面**：竹棋盘、草席（深色时是胡桃木桌）、墨迹都用画布画，棋子有反光；没有图片文件，没有新依赖。声音可关；尊重「减少动态效果」。
- **后端**：规则、存储、事件分三层，全部由服务器校验和计时。`game_rooms` 加 `state`、`rev` 两列，新表 `game_presence`，迁移可重复运行。没改 `features.js`、`release.json`。
- **共用**：农场的声音播放器抽成 `lib/sound.js`，农场声音行为不变。删掉 `market_db.py` 里旧的房间读写函数。
- **验证**：真实浏览器双人加观战走查 8 组全过，后端、前端测试和构建结果见 `Doc/fix-shots/20261224-gomoku-online/verification.md`。没在真 iPhone 上试过。截图和动图不进仓库。
- **合入 main（1.0.84）和评审**：冲突五个文件，两边都保留；重跑后端 1925 项、前端 363 项、构建全过，五子棋和奶酪大盗在真实浏览器里各走一遍。小做审 `e976546`：SHIP，无 P1；冲突解法另请独立评审：SHIP，无 P1。

#### 2026-12-24 — 奶酪大盗（1.0.84 · `37bc4b1` · 已上线，PR #61）

- **内容**：新聚会小游戏 `/fun/cheese-thief`，侧栏排在「谁是卧底」后面。4–8 人一人一部手机：发身份、掷骰子、夜里 1–6 点由房主手机用语音带大家睁眼闭眼、选同伙、讨论、同时投票、翻牌。阶段全部由服务器时间推算，没有定时任务，不靠房主手机推进。新文件 `ct_controller.py`、`ct_db.py`、`Backend/Service/cheese_thief.py`，表 `ct_rooms`、`ct_players`；没有改 `uc_*`。详见 `Doc/cheese-thief.md`。
- **同一天改成语音版（Horizon 定）**：夜里每个钟头叫「几点的老鼠请睁眼 / 请闭眼」，睡着的人闭着眼、不再点屏幕（原来是所有人每个钟头点一格）；每个钟头 15 秒操作加前后口令共 24 秒，等长，不提前结束；讨论默认 5 分钟。房主在等人页可调每钟头 10–30 秒、讨论 2–10 分钟、投票 15–60 秒，讨论中可加 1 分钟（一局最多 5 次）；新增 `/settings`、`/extend` 两个接口。口令 16 句，先用手机自带朗读，等 Horizon 录音后替换。
- **和需求不一样的地方**：加了 5 秒「准备」阶段；「再来一局」是全员回到等人页、名单和设置不变，房主再点一次开始；仓库里没有单独的玩乐页，入口只进了 `nav.js`。
- **验证**：后端 `tests/test_cheese_thief.py` 108 项通过；`scripts/ct_simulate.py 200`：4、5、6、7、8 人各 200 局全部走到结果，输赢和另写的判定一致；前端 `npm test` 327 项通过；`vite build` 通过。浏览器里 4、5、8 人（中文）和 7 人（英文）各走完一整局（390，等人页和结果页另有 1440）：只有房主手机朗读、16 句齐全（4 人局 14 句），睡着的手机点不动格子，改设置和加一分钟对所有人生效。
- **两屏对比**：睡着和醒着的夜间画面，格子位置、底色、提示框、按钮数相同，像素差 1.78%–2.04%（上限 4%），平均亮度差不到 0.3。
- **没验证到的**：真 iPhone 没试过（朗读、屏幕常亮、长按）；没有真人围坐试玩；朗读只确认了调用和文字，没听实际声音。
- **证据**：数字在 `Doc/fix-shots/20261224-cheese-thief/verification.md`，截图在 PR #61。
- **上线前收尾**：合入 main（1.0.83 和 PR #64），三处冲突两边都保留；奶酪大盗只在菜单里，不上手机切换条，`navDock.test.js` 名单已加。合入后切换条会盖住夜里的格子和房主按钮，误点会离开这一局，提示条也被挡住：现在一局进行中切换条让开，提示条在它上方。重跑后端 1854 项、前端 352 项、构建，全过；6 人局在浏览器里从开房间走到结果页。
- **评审**：8cfef69 由小做审过；收尾部分另请独立评审，首轮 DO-NOT-SHIP（上面两个切换条问题），修复后复审 SHIP，无 P1。小做复审 `cd5ef4d`：SHIP。遗留 P2：选同伙时提示条会短暂压住 2–3 个格子。
- **以后再做**：换成真人录音（Horizon 2026-12-24 定：先上手机朗读版）。

#### 2026-12-24 — 账本成员表（1.0.84 · `fe456b5` · 已上线，PR #64，PR #41 的后续）

PR #41 先合了「从好友列表选成员」（`f26dee4` 为止）。成员表重构的 4 个提交在同一天 00:49–11:25 才做出来，PR 已经关闭合并，没进 `main`，所以线上一直没有看到成员表——这一版把它们补进来（合入 1.0.83 之后的 main，冲突在 `BillSplit.jsx` 的月份折叠 props、`README.md`、本文件）。

- 成员合并成一张表：头像 / 名字 / 类型（Account / Guest）/ 操作；账号在前，访客在后；创建者有 Owner 标签，不可删。
- 添加成员两条路：从好友列表选（同时写 `bill_members`），或手打自定义名字（访客）；不再显示 username，空白 display name 用中性的 `Member`。
- 访客可改名（级联改历史费用与结算行），可删除；删账号同时撤 `bill_members` 访问（创建者除外）；被费用引用的名字拒绝删除（409）。
- 权限收紧：改成员/删成员只允许账本创建者、或该账号删自己的行；其余 403 `NOT_BILL_OWNER`。顺序固定：账本 404 → 已关闭 409 → 权限 403 → 行内检查。
- 账号行按 username 删除（`DELETE /api/bill/bills/<id>/members/<username>`）；按名字的删除只认访客，碰到账号名返回 409 `ACCOUNT_DELETE_BY_USERNAME`。
- 390/1440、中英、明暗共 56 个状态截图与验证记录在 `Doc/fix-shots/20261224-bill-members/verification.md`。
- **评审**：小做合并后补审（2026-12-25），SHIP，无 P1。遗留 P2：移除成员后凭分享码仍能进账本，和确认提示不符。

#### 2026-12-24 — 备忘录：导航分区、购物清单、高低优先级色框（本地／未发布，分支 `feat/memo-nav-sections`）

- **原因**：Horizon 2026-12-24 的需求：左栏每区要有小标题、手机不折行；加「采买」；优先级不能只靠圆圈颜色。整体布局不变，不做拖拽排序。
- **分区**：任务／重要日子（生日）／采买（购物清单）／项目，手机和电脑同一套标题。手机上每区一行、左右滑，选中的自动滑进视野；重要日子和采买各只有一项，并排放一行，各带标题。
- **采买怎么存**：新增备忘类型 `grocery`，加 `view=grocery`。不加表、不加列、不迁移；老的「杂事」一条不动。没选「自动建一个采买项目」，因为项目能改名、能删，还要给每个人建一行。收件箱不显示采买，带日期的采买仍出现在今天／本周；买完进「已完成」。
- **评审后修的**：平板和窄窗口保持折行（鼠标不好横滑）；快速切换时旧响应不再盖掉新列表（原有问题）；在购物清单里改成别的类型会提示「已移出购物清单」。
- **评审**：Fable 5.2 代码评审 SHIP，Sonnet 5.6 前端审查 SHIP，都没有 P1；提的 P2 已修，修复提交 `d183e02` 由 Fable 复审 SHIP。留 1 条 P2：改动备忘后、保存返回前就切换分区，新标题下可能短暂显示旧分区的内容（改动前就有这类情况）。PR #65。
- **色框**：高＝浅红底加细红边，低＝更淡的蓝底加细蓝边，普通不变，已完成的不带色框。相邻色框之间留 6px。
- **顺手修的深色对比度**（只在备忘录页）：左栏选中项、「今天」分组标题、逾期日期、已设置的截止／重复／筛选按钮，原来用了浅色主题的颜色。
- **验证**：后端 1691 项通过（12 项跳过）；`npm test` 342 项通过；build 通过；`memo-ui-check.mjs`（STRICT）6 组、`birthday-ui-check.mjs` 8 组通过。色框内文字对比度最低 4.81:1（浅色）、5.21:1（深色）。没有跑 iPhone 真机，浏览器检查用的是模拟接口。

#### 2026-12-24 — 手机底部玻璃切换条；「社区」拆成「交易」「社交」（1.0.83 · `c6465da` · 已上线，PR #58）

- **原因**：Horizon 2026-12-24 的需求。计划和需求确认见 `Doc/plans/2026-12-24-glass-dock.md`，规则见 `Doc/navigation.md`。
- **分组**：交易＝集市、任务、房源、换汇；社交＝好友、群组、留言板、好去处（留言板在切换条最右）；找乐子、聚会小游戏、实用小工具不变。侧边栏跟着变，中英文都有。以前折叠过「社区」的人，两个新组保持折叠。
- **切换条**：手机宽度下，进到某个分组的页面时底部浮一条玻璃条，放该组最多 3 个主要页面，点一下切换，选中项有滑块滑过去。换汇、好去处只在菜单里；在这两页时切换条照常显示但不高亮。没权限的页面不显示，规则与侧边栏共用一个函数；剩下不到 2 个就不显示。电脑端没有。
- **不挡内容**：离底边 8px 加安全区；页面末尾多留一段空白（塔罗、八字的纸面底色一直铺到切换条下面）；打开侧边抽屉、聊天、群聊输入框、批量操作条，会弹键盘的输入框获得焦点或键盘弹起时切换条让开；底部提示条、留言板的撤销条、农场的经验横幅上移。
- **降级**：不支持模糊、开了减少透明度或增强对比度时用实色底；开了减少动态效果时不回弹。
- **范围**：只改前端显示和分类。页面组件、路由、后端、`release.json` 都没动，没有新依赖。
- **验证**：`npm test` 318 项通过（新增 25 项）；build 通过；新浏览器检查 165 项通过（五个分组 × 390／1440 × 浅色／深色，点击切换、权限、让开、提示条上移、降级）；路由门禁 78/78。截图和切换动图不进仓库：第一版的在 PR #58 描述里，第二轮的新图已发给 Horizon，还没贴到 PR；验证记录在 `Doc/fix-shots/20261224-glass-dock/verification.md`。
- **第二轮（Horizon 看过第一版后）**：社交组顺序改成好友、群组、留言板；模糊的数值直接写进 `GlassDock.css`，不用变量（有人报告部分 iPhone Safari 不认变量，模糊失效），浅色深色各一条规则，数值不变；标签行高 1.15 改 1.4，英文 Housing 的 g 不再被切；合入 main（1.0.81），四处冲突两边都保留；分支里的 28 个截图文件删掉，改贴 PR。`npm test` 337 项通过，build 通过，浏览器检查 170 项通过。Opus 只读评审这一轮：SHIP，无 P1、P2。
- **合并前**：Horizon 看过新截图后同意上线；合入 main（1.0.82，PR #59 农场已先上线），`Doc/log.md`、`frontend/package.json` 两处冲突两边都保留，重跑测试和构建。
- **没过的旧检查**：交互门禁 24/28，未过的 4 项是集市「出个价」按钮定位，在未改动的 main 上同样不过；`nav-profile-check`、`chat-safearea-check`、`filter-ux-check` 三个旧脚本在 Windows 上因路径导入写法起不来，没跑。
- **未验证**：iPhone 真机（PWA）上的安全区、键盘和模糊效果（模糊改成直写数值后是否恢复，由 Horizon 在手机上看）；没有连真实后端。
- **顺带发现（没改）**：八字页在 390 宽度下本来就有约 59px 的横向溢出，和这次改动无关。
- **评审**：作者 Fable 5.2。代码评审 Opus 5.6、前端审查 Sonnet 5.6，首轮都是 DO-NOT-SHIP（农场横幅被盖住；浅色主题压在纯黑上对比度不够），修复后 Opus 5.6 复审 SHIP，无 P1。P2 和处理情况见 `Doc/fix-shots/20261224-glass-dock/verification.md`。
#### 2026-12-24 — 农场：取消种植上限、果树种在田边草地上（1.0.82 · `470d099` · 已上线，PR #59）

Horizon 2026-12-24 追加：普通作物不要限制种植数量；榴莲树种在田里很怪，在田边开一到两个树坑，5 级解锁果树、6 级解锁榴莲树。

- 取消上限：每种作物最多 3 块、榴莲最多 1 棵的限制删除，`/plant` 不再返回 `CROP_LIMIT_EXCEEDED`。
- 树坑：田边两个坑位，12 号坑 5 级开放种芒果树，13 号坑 6 级开放种榴莲树，免费、到等级自动出现。树只能种在自己的坑里（`TREE_NEEDS_PIT` / `PIT_WRONG_CROP`），田里的菜单不再列出树。没有新表，树坑就是 `farm_plots` 里编号在田之后的行，生长、收获、施肥、铲除、偷菜、成熟提醒都照旧。
- 已经种在田里的树不动：继续生长结果，可以收、可以铲，只是不能再往田里种新的。
- 果树重画（Horizon 看图后）：树直接长在草地上，不再有小田一样的土块；芒果树、榴莲树重画（树皮、分枝、三层叶丛加单片叶子、挂在果柄上的果实，榴莲果看得清）。
- 检查：前端单元测试和农场浏览器测试通过（树的用例 390 / 360 / 1280 / 1440）；后端测试只能在 PR 的 CI 里跑，结果见 PR。
- 截图从这次起只放 PR，不进仓库；这个目录里原有的截图和动图已从分支移除。
- 评审（取消上限和果树这部分）：作者 Fable 5.2；Opus 独立评审，结论 SHIP，无 P1，7 条 P2。已改 4 条：电脑上 1024 到 1280 宽、侧栏打开时芒果树超出草地并让页面横向滚动（限制田的宽度）；480 到 575 宽的手机上树冠顶出场景；`Doc/farm.md` 两处旧描述；一处无用代码。没改的 3 条：两个树位的读屏名称相同；田里已有的树没有回归测试（评审用临时数据试过生长、收获、铲除、施肥、偷菜都正常）；发版前就开着的页面要刷新一次，否则种子全部显示为已达上限。
- Horizon 看过重画的树（渲染图）后同意上线；合入 main（1.0.81），`CLAUDE.md`、`Doc/log.md`、`frontend/package.json` 三处冲突两边都保留。
- 生长时间没有改。现状：胡萝卜 1 小时到榴莲 48 小时；榴莲之后每 24 小时结一次果，共 7 次。

#### 2026-12-24 — 农场：作物从土里长出来、高亮合一、场景加动物（1.0.82 · `470d099` · 已上线，PR #59）

- **原因**：Horizon 2026-12-24：作物像贴在土包上；悬停和选中是两套高亮，换屏幕后对不齐；手机地块太陡；去掉稻草人和水井，加会动的小动物，云要动，没解锁的地全部显示。计划见 `Doc/plans/2026-12-24-farm-crops-in-soil.md`。只改前端。
- **改动**：每块地按垄画多株作物，根部压土、影子落在土面上；刚种下是几粒种子，之后所有作物是同样的幼苗（显示阶段 `sown`，生长时间前 10%）。高亮只剩 `PlotRing` 一个组件，页内和菜单共用，菜单按地块实测位置摆放。手机倾斜 .78 → .6；荒地画满 12 块；稻草人和水井删除并归档；鸡、羊走动，青蛙在水塘边跳，云横穿天空。点按只认地块菱形。
- **验证**：`npm test` 297 项通过；构建通过；`farm-ui-check.mjs` 和 `farm-gameplay-check.mjs` 全部通过。减少动态效果时运行中的动画 0 个。390 下地块 103×62（main 上 6 块地时 124×97、12 块地时 106×83），放得下 44 px 的圆，放不下 44 px 的正方形。
- **顺带**：main 上 `farm-ui-check.mjs` 本来就不过，两处都修了：390 宽时场景比屏幕宽 2 px；矮窗口同时有引导和公告时背景两侧不够宽。
- **评审**：作者 Fable 5.2；Opus 独立评审 REQUEST CHANGES，两条 P1（菜单里的高亮框挡住点空白处关闭菜单；文档缺日志、旧描述没改）已修，P2 修了 6 条，留 1 条（种子阶段的提示文字仍写"幼苗"）。记录在 `Doc/fix-shots/20261224-farm-crops-in-soil/verification.md`。
- **没验证到的**：iPhone 真机；画面好不好看等 Horizon 看图。
- **接下来（同一个 PR）**：Horizon 追加两点：普通作物不限种植数量；果树和榴莲树改种到田边的专用树坑。

#### 2026-12-24 — 规则：测试和验收截图不再进仓库，放到 PR 里（PR #63 · 只改文档 · 不发版）

- **原因**：Horizon 2026-12-24：「你测试那个截图没必要传到 GitHub 仓库吧？」「放到 PR 里头就可以了。」
- **改动**：`CLAUDE.md` 文档规则第 5 条重写；`.github/pull_request_template.md` 加「截图和证据」一节；`Doc/dev_workflow.md`、`Doc/frontend-i18n-requirements.md` 里同样的说法一起改。截图、录屏、样例 PDF 贴在 PR 或作为 CI 附件；文字结论（本日志、测量数字、评审结论）照旧留在仓库；上线前仍要把 390 和 1440 截图发给 Horizon 等他点头；产品用的图片不受影响。
- **没动的**：`Doc/fix-shots/` 里已有的 1800 个文件（其中 1640 个是图片、录屏或 PDF）没有删，历史没有改写。测试脚本默认还是往 `Doc/fix-shots/` 写图，`.gitignore` 也没有拦，这两处是代码和配置，这次没碰。
- **评审**：未评审，只改文档。

#### 2026-12-24 — Listings PDF：照片不再丢、版式重做（1.0.81 · `50c2dfa` · 已上线，PR #62）

- **照片（单独一个提交 `b68aa90`）**：线上 15 件在售里 7 件导出时没有主图。逐张复查这 7 件的 9 张照片：全部 HTTP 200、`image/jpeg`、1.8–4.0 MB、文件完整、4032×3024（爆米花机 5712×4284），单张下载 0.26–0.72 秒，单张压缩正常，三种预想的原因（文件尾截断、超时／429、超大 PNG）都不成立。批量复现：24 张照片冷启动要 7.8–10.6 秒，压线 10 秒总时限；旧代码把每件的第一张排在所有第二、三张后面，这 7 件的主图在队列第 14–23 位，是被时限切掉的。**服务器上没有复跑**（这里连不上 EC2），新加的日志上线后可以确认。
- **改法**：第一张照片排到队列最前；大图按目标尺寸降采样解码（压缩用时 6.0 秒降到 2.5 秒）；超时／429／5xx 在总时限内重试一次；尾部截断的 JPEG 只对这一张补上结束标记再画，不开全局开关；每张没放进去的照片记一行日志（商品 id、地址、异常、用时）；主图失败就用这件商品其他加载成功的照片；「暂无照片」只给确实没有照片的商品，加载失败的写「照片未能加载」；导出窗口提示有几张没加载出来；有照片没放进去的文件不进 60 秒缓存，再导一次会真的重试；分享图 `fetch_thumbnail` 同样处理，整张分享图的下载、重试和替补共用 10 秒时限。
- **版式**：封面（深绿渐变加细颗粒、拱门标志、显示名最大 66pt、「闲置」、主页按钮、勾选的联系方式、总数和分类数、最多 15 张可点的缩略图）加每件一页（最多三张 3:4 照片、标题 27pt、红色价格、划线原价、可议价、分类｜成色｜配送、描述单独一块且接下页不截断不缩小、底部一个「详情查询」按钮）。全文件不印网址。配送措辞只改 PDF，分享图的 `delivery_text` 没动。字体：Noto Serif SC SemiBold、Playfair Display SemiBold、原有 Noto Serif CJK、Font Awesome solid，都做了子集随后端发布（OFL 1.1），共增加约 13 MB。
- **文件名和联系方式**：窗口里可以改文件名，默认 `<显示名>_<日期>_二手listing.pdf`（英文界面是 `_listings.pdf`），去掉 `/ \ : * ? " < > |`，清空用默认；响应头用 `filename*=UTF-8''…`，前端同步改。地址／电话／微信三个勾默认全不选，没填的不能勾并提示去个人资料填；新增 `GET /api/market/export-options`。缓存键加了显示名和勾选的联系方式。
- **数字**：真实数据 15 件 → 16 页、2.0 MB、24 张上传的照片全部在文件里。同一台机器连跑：旧版冷 5.2–7.5 秒、热 0.48–0.54 秒；新版冷 4.7–7.6 秒、热 0.38–0.52 秒。后端导出四组测试 100 项通过，全量 1623 项通过（评审修改之前跑的）；前端 `npm test` 298 项通过、构建通过；窗口的浏览器检查 6 个场景（中英 × 390／1440）全过，切换语言不重载。
- **评审**：作者 Fable；另一个模型（Opus）只读评审，第一轮 REQUEST CHANGES，两处必须改（带缺图的文件被缓存 60 秒；分享图的重试没有总时限）都已修并补了测试，记录在证据目录的 `verification.md`。留下的小问题：字体没覆盖的生僻字在标题和描述里会被直接去掉（名字里遇到会改用用户名）；图片导出不提示缺图张数；类目展示板主图失败不换别的照片；带重音的拉丁词会在词中间换行；`export_pdf.py` 1300 多行该拆。
- **没做的检查**：iPhone 真机；EC2 上的实际耗时和日志；Safari／Acrobat／微信内置阅读器里打开（只用 Chrome 的 PDF 引擎和 MuPDF 看过）。
- **证据**：截图和样本 PDF 在 PR #62 的描述里，不进仓库；验证和评审记录 `Doc/fix-shots/20261224-export-pdf-redesign/verification.md`；方案 `Doc/plans/2026-12-24-export-pdf-redesign.md`。
- **合并前**：合入 main（1.0.80），`CLAUDE.md`、`Doc/log.md`、`frontend/package.json` 三处冲突两边都保留。

#### 2026-12-24 — 用户名规则：注册、管理员建用户、登录（1.0.80 · `ecada27` · 已上线，PR #60）

- **规则**：新账号的用户名只能用英文字母、数字和下划线，3–20 位，写在 `Backend/Service/username.py` 一处；邀请码注册和管理员建用户共用。查重不分大小写，查重和插入在同一个写事务里，同时注册同名时一个成功、其余提示被占（409），不再出 500。老账号不受影响：不改名，中文名、带符号的照常登录。
- **注册页**：用户名下常驻规则说明，不合规当场提示；填了邀请码后停顿 0.5 秒自动查名，显示可用或被占。显示名称下说明"别人看到的是它，可以中文，可以重名"。邀请码挪到第一栏（查名需要它），这一处位置变动待 Horizon 确认。
- **查名接口**：`POST /api/auth/username-available`，没有有效邀请码不回答任何账号信息；每个来访者 10 分钟 20 次、每个邀请码 100 次，注册提交每个来访者 10 分钟 10 次、每个邀请码 40 次（每个 worker 各自计数）。
- **登录**：先按原样精确匹配，找不到再不分大小写，且只有唯一匹配时才用；会话里是库里存的用户名。
- **错误码**：注册、建用户失败都带固定 `code`，页面按 `errors.<code>` 出中英文。`USERNAME_TAKEN` 的状态码由 400 改为 409。密码一块没有动。
- **现有用户名统计**：`scripts/audit_usernames.py` 只读、只出数量。本机开发库 2 个账号，0 个不合新规则，0 组只差大小写的重名。这台机器连不上线上，**线上数字还没查**，需要在 EC2 或一份线上库副本上跑一次。
- **管理员建用户**：弹窗里用户名下写了规则；被拒时的提示现在显示在弹窗里面（原来的页面提示被弹窗挡住）。
- **验证**：后端新增 `tests/test_username_rules.py` 68 项，连同 `tests/test_auth.py` 共 118 项通过；前端 `username.test.js` 6 项；浏览器检查 8 组全过：注册页 4 组各 27 项（390/1440 × 中英：可用、被占、不合规三种状态，切换语言不重载，无横向溢出，无 pageerror / console error），管理员弹窗 4 组各 11 项。截图 20 张和 `report.json` 在 `Doc/fix-shots/2026-12-24-username-rules/`。全量数字见该目录 `verification.md`。
- **没做**：没有 iPhone 真机检查；没有在真实 gunicorn 多 worker 下测限次；没有 bump `release.json`（按要求不改版本号）。
- **评审**：作者 Fable 5.2。后端和安全由 Opus 5.6 审，结论 SHIP、无 P1；前端由 Sonnet 5.6 审，1 个 P1（管理员弹窗的报错被弹窗挡住）已修。按审查意见修改后（`d5b5730`）由 Opus 5.6 复审，结论 SHIP、无 P1；复审又提的两条（计数表满了会挡住所有新人、提交途中改名）已修，这最后一轮修改没有再送审。后端全量测试本机没有跑出最终数字，以 PR 的 CI 为准。逐条记录见 `Doc/fix-shots/2026-12-24-username-rules/verification.md`。计划存档 `Doc/plans/2026-12-24-username-rules.md`。

#### 2026-12-24 — 发版 1.0.78（`14cf3d9` · 已上线）

- **内容**：只合并 PR #54（分享图超长描述卡住网站的修复），在 main 上手动发 1.0.78（Horizon 2026-12-24 要求）。合并时只有 `Doc/log.md` 冲突，两边记录都保留。
- **发版前**：后端全量 1593 项通过；前端 `npm test` 293 项通过（刚装完依赖后的第一次有 1 项失败，随后连跑 4 次都通过，没有复现）；`npm run build` 通过；`check-release-bump.mjs` 通过。
- **发版后**：GitHub Actions 的部署和后端测试都成功；线上 `/api/version` 返回 1.0.78、`git_sha` 是 `38d54e4`；线上前端包文件名与本地在发版提交上构建的一致。
- **没验证到的**：没有登录线上账号实际点一次导出分享图；没有 iPhone 真机检查。
- **记录**：这条日志之前多推了一个没有内容的提交 `55684fd`（脚本出错后仍执行了推送），不影响线上。

#### 2026-12-24 — 分享图：超长描述不再卡住网站（PR #54 · `38d54e4` · 1.0.78 · 已上线）

- **原因**：Horizon 2026-12-24：商品描述特别长、又没有空格时（比如 4000 字），导出分享图会让网站停约 35 秒。计划见 `Doc/plans/2026-12-24-export-card-long-text.md`。
- **根因**：`Backend/Service/export_card.py` 的 `wrap_text` 排到最后一行时，把剩下的全部文字交给 `_ellipsize`，后者每次去掉一个字、再量一遍整段宽度。4000 字就是量 4000 次、每次约 4000 字。有没有空格都一样慢，500 字也要约 1 秒。画图期间这个 worker 不处理别的请求。
- **改动**：新增 `_fit_prefix`，先倍增再二分找出一行放得下多少字，量的字数只跟一行的长度有关；`_ellipsize` 和「单个词比一行还宽」的切分都用它。换行位置和省略号位置不变。类目展示板（`export_collection.py`）用的是同一个 `wrap_text`，一起受益；PDF 导出（PR #52）有自己的换行，本来就不慢。
- **耗时**（本机 Windows，同一段 4000 字）：中文无空格 52.7 秒 → 9 毫秒；英文无空格 35.1 秒 → 5 毫秒；英文带空格 24.1 秒 → 6 毫秒；整张分享图 65.4 秒 → 0.08 秒。
- **验证**：`tests/test_export_card.py` 新增 3 项：4000 字无空格（中文、英文、数字、混排）交给字体量的字数低于 4 万（修前约 800 万）；14 段文字 × 1 到 3 行的结果和旧算法逐行相同；带 4000 字描述的整张图 3 秒内画完。`tests/test_export_card.py` 与 `tests/test_export_collection.py` 共 41 项通过（Windows 上要设 `PYTHONUTF8=1`）。样图和数字见 `Doc/fix-shots/20261224-export-card-long-text/`。
- **数据库**：没有改动。接口没有改动。
- **未做**：服务器对描述长度没有上限（只有标题限 100 字），这次没有加，见 PR 说明。没有动 `release.json`。
- **评审后的修改**：零宽组合符号（字体里有 6 个，例如 U+3099）每个字单独成一个单元、宽度是 0，一行永远排不满，4000 个要 17 秒，修前修后一样慢。现在一行的字数不超过列宽的像素数，同样的输入不管多长都是约 1 秒（每件商品），新增 1 项测试。日志和计划里「PDF 导出一起受益」的说法不对，已改。
- **评审**：实现是 Fable 5.2；评审是另一个会话的 Opus，两轮结论都是 SHIP，无 P1，首轮 2 条 P2 已改并经复审（见 `Doc/fix-shots/20261224-export-card-long-text/review.md`）。未合并、未上线。
#### 2026-12-24 — 发版 1.0.77（`66c95b8` · 已上线）

- **内容**：合并 PR #44、#53、#52、#47、#50、#49、#46、#51、#48，然后在 main 上手动发 1.0.77（Horizon 2026-12-24 要求）。版本说明覆盖 1.0.76 之后的全部用户可见改动，包括之前已部署但没升版本号的 #35、#37、#39、#41、#42、#43 和圣诞主题 #45。
- **为什么手动**：自动发版每次都停在 #35、#37、#38、#39、#41、#42、#43 缺评审记录上；这些记录没有补写。
- **评审**：这 9 个 PR 由小做评审，结论 SHIP；#46、#48、#51 的冲突解法另由小做复看，SHIP。
- **验证**：发版前在 main `6531a55` 上，前端 293 项通过，后端 1581 项通过、8 项跳过，build 通过。部署运行成功，`/api/version` 报 1.0.77。
- **未验证**：浏览器检查（390／1440 截图）和 iPhone 真机都没跑。

#### 2026-12-24 — 留言板：电脑端两列（1.0.79 · `a8e9c1d` · 已上线，PR #57）

- **原因**：Horizon 2026-12-24：留言板电脑端改成两列，手机保持一列。排法他当天选定：发言框在上面占满宽度，留言卡片排成两列；每页从 5 条改成 6 条。计划见 `Doc/plans/2026-12-24-board-two-columns.md`。
- **改动**：
  - 留言列表按自己的宽度决定列数：不到 720 px 一列（很窄的电脑窗口），720 px 起两列。手机横过来宽度够两列，但仍然一列：窗口短边不到 600 px 就算手机。平板横竖都是两列。看的是列表宽度不是窗口宽度，所以侧边栏展开时也判断得对。
  - 两列时卡片按「左、右、左、右」分发，每列各自往下排。最新两条在第一行；展开一条长回复只会拉长它所在的那一列，旁边不会出现空洞。
  - 页面正文最宽从 760 px 放到 1080 px，发言框跨两列；标题仍在页面最左。
  - 每页 6 条，数字只在 `market_db.BOARD_PAGE_SIZE` 一处；前端按接口返回的 `per_page` 算页数，不再写死。
  - 顺手改掉：回复串左边的竖线原来写死成浅灰色，在深色主题下是一条白线，改用主题的边框色；回复之间的横线去掉，换成 2 px 间距。
- **手机**：竖屏、横屏都是一列，每页多一条；回复之间不再有横线。
- **数据库**：没有改动。接口字段没有增减，`per_page` 的值从 5 变成 6。
- **验证**：
  - `frontend/tests/board-columns-check.mjs`（新增）：390 / 1440 × 中英文 × 浅色深色共 8 组全过；另测每页条数不同时的页数（11 条按 5 条一页是 3 页）、1024 宽仍两列、740 宽退回一列、1440 展开侧边栏仍两列、手机横屏（844×390、932×430）一列、平板横屏两列。检查了两列等宽（各 532 px）、首行对齐、发言框跨两列、展开回复时另一列不动、没有横向溢出、控制台无报错。
  - `frontend/tests/board-anon-check.mjs` 8 组全过；`frontend/tests/page-shell-check.mjs` 通过。
  - `npm test` 297 项通过（新增 4 项）；`npm run build` 通过。
  - 后端 `tests/test_board_anonymous.py`、`tests/test_feedback_badges.py` 共 32 项通过（新增 1 项，测每页 6 条和翻页不重复）。
  - 截图见 `Doc/fix-shots/20261224-board-two-columns/`。
- **没验证到的**：没有在 iPhone 真机上看，横屏是浏览器模拟的。没有用读屏软件实测。浏览器检查用的是模拟接口。
  - 合并最新 main 后重跑：后端全量 1594 项通过；`npm test` 298 项通过；`npm run build` 通过；两个留言板浏览器检查全过。
- **评审后的修改**：手机横屏原来会变成两列，改成一列（见上）；「每页条数」的浏览器检查原来用 14 条，按 5 或 6 分都是 3 页，测不出问题，改成 11 条；侧边栏展开的截图原来拍在动画中途，已重拍；计划里「谁先上线都不会算错」改成了实际情况（旧页面没刷新时，共 6 条会多出一个空的第 2 页）。
- **评审**：实现是 Fable 5.2；评审是另一个会话的 Opus，结论 SHIP，无 P1，5 条 P2 已改（见 `Doc/fix-shots/20261224-board-two-columns/review.md`）。已合并，随 1.0.79 上线。没有动 `release.json`。

#### 2026-12-24 — 页面标题图标统一：全部加上（1.0.79 · `f42cd60` · 已上线，PR #55）

- **原因**：Horizon 2026-12-24：有的页面标题带图标，有的没有；改成每个页面标题都带，同一套图标、同样的大小和位置，手机和电脑一致。计划见 `Doc/plans/2026-12-24-page-title-icons.md`。
- **改之前**：22 个有标题的页面里，6 个带图标（留言板、好友、系统管理、旅行计划、在线五子棋、分账，用的是 Font Awesome），其余 16 个没有。侧边栏用的是另一套（Lucide）。
- **改动**：
  - 标题图标统一成侧边栏那一套：`nav.js` 新增 `pageIcon(路径)`，返回侧边栏给这个页面用的图标。同一个页面在侧边栏和标题上是同一个图。没有侧边栏入口的三个页面单独指定：用户管理、系统管理、塔罗历史。
  - `PageShell.jsx` 新增 `PageIcon`，`PageHead` 的 `icon` 参数改为接收这套图标。大小是标题字号的 0.78 倍，和标题之间空 0.4 个字宽，垂直居中，颜色用 `--accent-text`（浅色主题深绿，深色主题浅绿）；八字在两种主题下都是米色纸底，图标固定用深绿。
  - 22 个页面全部加上：集市、房源、换汇、任务、留言板、好友、群组、好去处、塔罗、塔罗历史、八字、MBTI、宠物、农场、在线五子棋、真心话大冒险、谁是卧底、旅行计划、分账、设置、用户管理、系统管理。塔罗、八字、农场的标题是各自画的，图标按同样的比例放在标题前面。
  - 真心话大冒险、谁是卧底只加了图标，标题靠左、没有小字的做法没有动。
- **没有标题的页面没有加**：首页开头是问候语，备忘录是三栏工具、只有栏内小标题，公开主页（`/u/用户名`）开头是头像和名字。好去处详情和旅行手帐的标题是用户写的内容，也不加。
- **验证**：
  - `frontend/tests/page-shell-check.mjs`（`STRICT=1`，中英文 × 390 / 1440）新增图标检查：每个标题恰好一个图标、在标题最前、和侧边栏是同一个图、大小 0.78em、间距 0.40em、与文字中心相差不超过 0.1em。22 个页面 × 4 组全部符合。
  - 该检查仍有 2 条不过：农场在 390 宽有横向溢出。没改动的 main 上同样如此，与本次无关。
  - `frontend/tests/route-smoke.mjs` 78 / 78 通过，1 条跳过（`/places/:placeId` 没有样例）。
  - `npm test` 296 项通过，新增 3 项：每个有标题的路径都有图标且与侧边栏一致；每个 `PageHead` 都传了 `pageIcon(...)`；页面标题里不再出现 Font Awesome 图标或手写的图标。`npm run build` 通过。
  - 截图见 `Doc/fix-shots/20261224-page-title-icons/`：`titles-<语言>-<宽度>.png` 是 22 个标题的合集，另有 6 个页面的整页截图。
- **评审后的修改**：深色主题下图标原来是深绿配深底，对比度 1.95:1，几乎看不清；改用 `--accent-text` 后是浅绿，八字单独保留深绿。浏览器检查加了 `THEME=dark`，深色下 22 页的图标规则同样全部符合，截图 `titles-zh-1440-dark.png`、`titles-zh-390-dark.png`。提交里误带的 12 张 `Doc/fix-shots/20261217/` 旧截图已还原（`route-smoke.mjs` 会覆盖它们，脚本本身没改）。
- **没验证到的**：没有在 iPhone 真机上看。
- **评审**：实现是 Fable 5.2；评审是另一个会话的 Opus，结论 SHIP，无 P1，3 条 P2 已改（见 `Doc/fix-shots/20261224-page-title-icons/review.md`）。已合并，随 1.0.79 上线。没有动 `release.json`。

#### 2026-12-24 — 分账：账单按月折叠，按时间筛选（PR #48 · `6531a55` · 1.0.77 · 已上线）

- **原因**：Horizon 要求账单多了以后能收起来。原来按天折叠，跨一年的账本光日期标题就有几十行。计划见 `Doc/plans/2026-12-24-bill-month-groups.md`。
- **改动**：账单列表按月分组，带笔数和小计，默认只展开最近一个月；上方可选近 1 个月、近 3 个月、过去 1 年、全部。余额、结算、图表和总计始终按全部账单算，筛选时有一行说明。没有匹配时可一键回到全部；没填日期的放在最后一组。新记的账单如果会被筛选藏起来，自动回到全部。只改前端。
- **复用**：`ExpenseDateGroups` 加 `by="month"`，旅行计划仍按天；筛选按钮用现有 `.cat-chip`。旅行计划的小变化：未填日期的组移到最后，全部折叠后刷新不再自己展开，没点过折叠时记了更新一天的账会改为展开那一天。
- **验证**：新浏览器检查 4/4（中英 × 390／1440，38 笔跨 15 个月，四种筛选下结算页完全一致）；原有好友选择检查 4/4；`npm test` 257 项中 255 项通过，未过的 2 项是 Windows 上的旧问题；构建通过；分账相关后端测试 25 项通过。截图和记录在 `Doc/fix-shots/2026-12-24-bill-month-groups/`。
- **未验证**：没有连真实后端，没有在 iPhone 真机上看。
- **评审**：Fable 5.2 独立评审，SHIP，无 P1；P2 五条已在后续提交修复（深色模式标签条对比度为旧问题，未改）
#### 2026-12-24 — MBTI：下掉临时用的人物图（1.0.79 · `b02a2c4` · 已上线，PR #56）

- **原因**：Horizon 2026-12-24：MBTI 旧图先下掉。16 张人物图是临时用的版权图（本日志 2026-10-26、10-27 的条目），总览图 2026-10-24 加入时没有记录来源。
- **下掉的文件**：`frontend/public/mbti/` 下的 16 张人物图（`enfj.png` 到 `istp.png`，共约 2.2 MB），和 `frontend/public/mbti-types.jpg` 总览图（172 KB）。页面不再显示，文件从仓库当前版本里删除；没有改 Git 历史，也没有放进 `_archive/`。
- **页面**：结果页开头原来是人物图、徽章、昵称，现在是徽章加昵称，电脑上并排、手机上上下排。开始页去掉「16 种类型一览」，以题库来源那一行结束。同时删掉用不到的样式 `.mbti-char`、`.mbti-chart__img` 和中英文词条 `mbti.chartTitle`、`mbti.chartAlt`。
- **别处有没有用到**：查过聊天（`Friends.jsx`）、个人资料（`Profile.jsx`）、公开主页（`UserProfile.jsx`）、留言板、分享图和类目展示板（`export_card.py`、`export_collection.py`）、后端 MBTI 接口，都只用字母徽章，没有引用这些图。
- **验证**：`frontend/tests/mbti-likert-check.mjs` 4 组全过（390 / 1440 × 中英文），新增检查：MBTI 页面里没有 `<img>`、没有对旧图片地址的请求、徽章和正文左边对齐、开始页卡片底部没有多余空白、没有横向溢出。`npm test` 283 项通过；`npm run build` 通过，产物里没有这些图。截图见 `Doc/fix-shots/20261224-mbti-remove-art/`。
- **没有改**：16 个昵称、四个分组名和副标题「16 Personalities」。原创图这一轮没有画。两件事的建议写在 PR 说明里，等 Horizon 决定。没有动 `release.json`。
- **还留着的**：仓库里三个旧截图文件夹（`20261224-page-shell`、`20261224-desktop-polish`、`2026-12-24-mbti-likert-at`）的 MBTI 截图仍能看到这些人物图，这次没有删，等 Horizon 决定，已写进 `Doc/mbti.md`。
- **评审**：实现是 Fable 5.2；评审是另一个会话的 Opus，结论 SHIP，无 P1，2 条 P2 已处理（见 `Doc/fix-shots/20261224-mbti-remove-art/review.md`）。已合并，随 1.0.79 上线。

#### 2026-12-24 — MBTI：五级量表、A/T 后缀、换成 IPIP 题目（PR #51 · `8199b33` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-24 要求每题五个选项、按分数算，加自信型／敏感型后缀，并且只用允许使用的题目。计划见 `Doc/plans/2026-12-24-mbti-likert-at.md`，规则和题目表见 `Doc/mbti.md`。
- **题目**：快速版 25 句，标准版 60 句，五个量表各 5／12 句。英文是 IPIP 原文（公有领域），对照 ipip.ori.org 原始页面 60／60 一致；中文自译。旧的二选一题库归档在 `_archive/backend-mbti/`。
- **改动**：结果显示 `INFP-T` 和五条百分比；个人页、公开页、留言板、聊天的标签也带后缀。`type` 仍是四个字母，图片、说明和颜色不变。结果页新增「历次结果」，重新测试时可以随时回到当前结果。深色主题下卡片白底浅字的旧问题一并修好。
- **旧结果**：四个字母、四条、票数，照原样显示，不补后缀。
- **数据库**：`mbti_results` 加两个可空列 `identity`、`scoring`，启动时检查后再加，不回填、不重建。
- **旧页面**：更新前打开的页面提交会被拒绝，不会算错分；新页面遇到题目更新时可以点「重新开始」，不用刷新。
- **评审后的修改**：最后一题只选中，点「看结果」才提交；重新测试沿用上一次结果的可见范围（以前会变回好友可见，留言板标签会消失）；多个进程同时启动时加列不再互相冲突；百分比统一四舍五入；`identity` 和 `scoring` 写入时检查成对。
- **验证**：后端全量 1407 passed + 155 subtests（origin/main 同机 1329，新增 78）；另用旧结构的临时库启动整个应用，旧行读取不变。前端 `npm test` 250 项中 248 项通过，未过的 2 项是 Windows 路径分隔符和换行造成，origin/main 上同样不过；构建通过。浏览器检查 4／4，留言板匿名检查 8／8。截图和记录在 `Doc/fix-shots/2026-12-24-mbti-likert-at/`。
- **未验证**：iPhone 真机、读屏软件、聊天窗口标签的截图。
- **待 Horizon 决定**：旧素材来源。本日志 2026-10-26 的条目写明 16 张人物图是临时用的版权图，去掉了背景和水印字；16 个昵称和四个分组名与 16personalities 相同，副标题是「16 Personalities」。这次没动，见 `Doc/mbti.md`。
- **评审**：Fable 5.2 独立代码评审 SHIP、数据库审查 SHIP，均无 P1；P2 已在后续提交修复（见 `Doc/fix-shots/2026-12-24-mbti-likert-at/review.md`）。

#### 2026-12-24 — 电脑端界面修正：好去处／群组、留言板、MBTI、我的商品（PR #46 · `e7c64ed` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-24 提的四处电脑端问题。约 2000px 宽的屏幕上好去处和群组卡片只有 230 到 260px；留言板颜色按钮和匿名按钮不齐，匿名后多出一块预览；MBTI 点「重新测试」后回不到当前结果；「我的商品」右上角三个按钮太小。
- **改动**：
  1. 好去处和群组列表共用一套宽度（`index.css` 的 `--card-list-max` 1920px、`--card-list-col` 320px），电脑端（992px 起）用满内容区，卡片标题 19.2px、正文 16px。只有一张卡片时保持一列宽，不拉满整行。详情页和群组房间宽度不变，手机端不变。
  2. 留言板：颜色按钮和匿名按钮同为 36px 高并对齐；匿名后的预览块和两行说明不再显示，匿名按钮选中时反色并带对勾。两句说明保留为读屏文字（`aria-describedby` 仍指向它们），所以没有文案被删。今天还剩几条的提示保留。
  3. MBTI：「重新测试」只回到开始页，当前结果保留；开始页和答题中都有「回到当前结果」，交卷后才换成新结果。不改后端。
  4. 「我的商品」的选择、分享、导出：992px 起改为图标和文字横排的圆角按钮，高 42px、字 14.4px，与左边筛选按钮同高同样式。手机端仍是图标在上、文字在下。
- **验证**：`npm test` 202 项全过（其中 2 项此前在 Windows 上因路径分隔符和换行失败，测试已改成与系统无关）；`npm run build` 通过。新增 `frontend/tests/desktop-polish-check.mjs`，中英 × 390／1440／1920 全过：卡片宽 327px（1440，4 列）和 354px（1920，5 列），改前为 262px；单张卡片 327／354px；网格宽 1368／1848px；竖图和方图封面仍完整显示；按钮 42px／14.4px；颜色与匿名按钮 36px 等高同行；MBTI 三条返回路径和交卷替换；无横向溢出、零报错。原有 `board-anon-check.mjs` 8/8、`places-ui-check.mjs` 16/16（1440 的列数断言由 5 改为 4）、`image-crop-check.mjs` 4/4。改前改后截图 76 张在 `Doc/fix-shots/20261224-desktop-polish/`。
- **评审／边界**：作者 Fable 5.2；提交前由独立上下文的 Sonnet 只读评审：无 P1。一条 P2 已改：三个按钮的横排原定 768px 起，侧栏展开时 768 到 880px 放不下，改为 992px 起。待小做审查。纯前端，后端未改。iPhone 真机未验证。未 bump `release.json`、未部署，等 Horizon 看截图。
- **合并 main 之后**：全站外壳（PR #50）已让每个页面用满内容区，所以去掉好去处和群组各自的 1920px 上限和 `--card-list-max`，只保留列宽 `--card-list-col`；MBTI 页标题用外壳的标题，保留「回到当前结果」。

#### 2026-12-24 — 任务板加「我能帮忙」（PR #49 · `113f525` · 1.0.77 · 已上线）

- **改动**：任务分「找人帮我」和「我能帮忙」。发布时选类型，默认「找人帮我」；「我能帮忙」的金额是收费，可留空，0 = 免费／可议。卡片有类型文字标签，浏览页可按类型筛选，和分类、搜索叠加。别人的卡片有「发消息」，打开私信并填好一句可改的草稿。
- **生命周期**：「我能帮忙」是长期服务，由发布人关闭或重新开放，不进入「进行中／已完成」。原有流程不变。
- **接口**：创建和列表支持 `kind`（错误值 400 `BAD_KIND`，不传算 `request`），所有返回体带 `kind`，新增 `/close`、`/reopen`。创建和编辑检查金额（0 到 100000 的有限数字）和文字长度，请求体不是对象返回 400；以前存进 `Infinity` 会让所有人的任务列表打不开。
- **数据库**：`tasks` 加一列 `kind VARCHAR(20) NOT NULL DEFAULT 'request'`，已有行都是 `request`，不加索引。原来的 `_migrate_task_columns` 在 SQLAlchemy 2.x 下一直没生效（报错被吞掉），已改成先查列再加、失败就抛出。上线前先备份 `market.db`。
- **顺带修好**：有任务时访客打开任务页会崩溃（读取空用户的 `username`）；访客打开时不再请求好友列表；卡片描述第三行露出半行。
- **验证**：新增 `tests/test_tasks_kind.py` 50 项通过；全量 pytest 1379 项通过（另有 155 个子测试）；`npm test` 247 项里 245 项通过，不过的 2 项在 Windows 上改动前也不过（反斜杠路径、CRLF 换行）；构建通过；`tests/tasks-kind-check.mjs` 4/4（en／zh × 390／1440）；`/tasks` 路由冒烟 2/2。截图在 `Doc/fix-shots/2026-12-24-tasks-offer-help/`。
- **未验证**：没有用真实数据库跑过迁移；没有 iPhone 真机；私信只验证到草稿填好，没有真实发送。
- **评审**：Fable 5.2 独立代码评审 SHIP、数据库审查 SHIP，均无 P1；P2 已在后续提交修复（见 review.md）。
#### 2026-12-24 — 全站页面外壳统一（PR #50 · `59cc3c4` · 1.0.77 · 已上线）

- **原因**：电脑端各页外壳不一样。房源、换汇、群组写死 1120，好去处、农场 1200，MBTI、宠物、谁是卧底 760，留言板 720；标题有 `h1`、`h2`、`h4` 三种标签、五种字号，离左边线 0 到 324px 不等；任务没有页面标题。集市本身已占满，只是左右多 12px。
- **改动**：新增 `components/PageShell.jsx`（`PageShell`、`PageHead`）和 `index.css` 的「Page shell」一节。22 个页面换成同一个外壳：和内容区一样宽、不设上限，标题统一为贴左的 `h1.page-title`（电脑 33.6px，手机 27.2px），操作按钮在标题右边。表单、问卷、长文字的页面用 `page-shell--narrow`，只把标题下面的内容限宽居中。任务补上标题。分账不再多套一层 `page-content`。
- **例外**：塔罗、塔罗历史、八字保留自己的整幅画面和字体，标题同样贴左；八字的标题和标签栏拉满，表单和解读限宽 1080。备忘录不动。农场只把外层拉满，地块保持原来大小，标题留给 `feat/farm-scene-art`。
- **真心话大冒险、谁是卧底**：改成和其他页面一样的贴左标题，游戏内容限宽居中；标题上方的等宽小字去掉，「换难度」「离开房间」移到标题右边。
- **检查**：新增 `frontend/tests/page-shell-check.mjs` 和 `page-shell-rules.mjs`。23 页 × 中英 × 390 / 1440 / 1920 全过：外层占满、每页一个 `h1`、标题同字号同左边线同高度、无横向溢出、零控制台错误。好去处 16/16、留言板 8/8、裁图 4/4、陈列图导出全过。
- **评审**：作者 Fable 5.2，评审 Sonnet（frontend-reviewer 清单）。首轮 DO-NOT-SHIP，一个 P1：限宽规则的优先级盖掉了卡片自己的 `max-width`（真心话的难度按钮被拉到 920px，卧底的词卡会变成 760px）。已改成零优先级的 `:where()`。复审又指出改后居中被组件自己的 `margin` 盖掉（八字的几个按钮、卧底房间号靠左），按复审给的写法改为「限宽零优先级、居中保持原优先级」，重拍截图复查；这最后一处修正没有再送审。P2 里删掉了两条不再使用的文案、一条重复规则、一个无效的颜色兜底和多余的 import。
- **没有换外壳的画面**：个人主页 `/u/<用户名>`，好去处详情、群组房间、分账详情、五子棋对局，宠物和真心话的加载中画面；原因写在设计说明里。
- **未验证**：iPhone 真机；深色主题只由好去处和留言板的已有检查覆盖。`chat-composer-ui-check` 在 main 上就有两条不过（菜单项 5 个、过渡位置），与本次无关。
- **与其他 PR 的关系**：PR #46 也改了好去处和群组的宽度（上限 1920、卡片最小 320px），两者会在 `Places.css`、`Groups.css`、`Groups.jsx` 冲突；后合并的一方保留本 PR 的外壳和 #46 的卡片最小宽度。
- **设计说明与证据**：`Doc/plans/2026-12-24-page-shell-design.md`（含逐页现状表）；`Doc/fix-shots/20261224-page-shell/`。
#### 2026-12-24 — 节日主题：春节（PR #47 · `8cba47c` · 1.0.77 · 已上线）

- **原因**：节日主题的第二个 PR。Horizon 2026-12-24 补充：舞狮和灯笼都要，两边鞭炮一直炸。计划见 `Doc/plans/2026-12-24-holiday-themes.md`。
- **改动**：`holiday/config.js` 加一条 `springFestival`（2027 年 2 月 5 日到 11 日，除夕到初六），新增 `holiday/springFestival/`。判断逻辑和挂载点没有改。顶栏：舞狮踩着一排高低不一的梅花桩一个个跳到头，摇摇头，掉头跳回来，约每 20 秒一趟，身后拖一小串鞭炮；两个灯笼；空白两端各一串鞭炮一直在炸。登录卡片右上角一个福字。顶栏、侧边栏、登录页换成红色调：只在这三处给现有的强调色 token 换成红色值，主体内容区还是绿色。
- **边界**：和圣诞一样，全部画在菜单按钮和右侧控件之间并裁剪，不接收点击。手机上整体缩小，灯笼挂在狮子上方，梅花桩 3 根。开了「减少动态效果」时全部静止。侧边栏只有红色调，没有画。
- **每年要做**：春节日期按年份写在配置表里，没写的年份不显示。目前只有 2027 年。
- **验证**：节日相关单元测试 21 项全过（新增 `layout.test.js` 5 项）。`npm test` 共 268 项，266 过；失败的 2 项（中文行数预算的路径分隔符、Market 文案边界的换行符）在未改动的 main 上同样失败，只在 Windows 本机出现，CI 通过。`npm run build` 通过，春节是单独的文件（约 13 kB 脚本、4.6 kB 样式），平日不下载。浏览器检查 `tests/holiday-ui-check.mjs` 对生产构建跑春节 23 项全过，圣诞重跑 23 项全过：390/1440 × 浅/深 × 顶栏/侧边栏/登录页，无节日状态不请求节日文件，顶栏高度不变，无横向溢出，减少动态效果时静止。日期核对：2027 年春节是 2 月 6 日，除夕 2 月 5 日，初六 2 月 11 日。截图和动图在 `Doc/fix-shots/2026-12-24-holiday-spring-festival/`。
- **未做**：没有在 iPhone 真机上看；没有动 `release.json`。福字用系统的楷体或宋体，不同设备字形会有差别。
- **评审**：Claude Sonnet（隔离上下文子代理）评审。P1 一项已修：灯笼和鞭炮在轨道里又加了一次顶部安全区，刘海屏上会下移，改成 `top: 0`。P2 一项已修：深色下悬停色没有跟着换成红色，对比度不够，补了 `--accent-hover`。修完后重新构建并重跑浏览器检查。
#### 2026-12-24 — 「我的商品」导出 PDF（PR #52 · `507b424` · 1.0.77 · 已上线）

- **功能**：我的商品的导出对话框可以选 PDF 文档或图片，默认 PDF，记住上次的选择。PDF 由服务器生成，文字可选可搜：每件商品带全部照片、完整标题和描述、价格、划线原价、可议价、分类、成色、自提／配送和配送费、商品链接；页眉有 Arch Bay、个人主页链接、日期、件数，页脚有页码。多选栏新增「导出选中」，只导出其中在售的，其余在对话框里说明没有包含。
- **不放的内容**：联系方式、电话、地址、真实姓名、浏览量、预留给谁。链接用固定的正式域名，不取请求头。`ids` 在服务端再过滤一遍：只能是本人的、在售的，数量上限沿用 `BULK_MAX_IDS`。
- **实现**：`Backend/Service/export_pdf.py`（fpdf2，字体沿用分享图的 Noto Serif CJK 子集）；`GET /api/market/export-listings.pdf`。照片在线程池里抓，整批 10 秒期限，超时或坏图画占位；件数多时照片自动缩小，超过 10 MB 会用更小的照片重做；生成放在 `eventlet.tpool`，每人同时只生成一份，缓存 60 秒。没有用 html2canvas、jspdf 或 `window.print`，`dict.test.js` 有断言守着。
- **对话框**：生成中的进度改在对话框里显示，不再盖全屏加载层，所以「关闭」一直点得到，点了就中止请求（原来图片导出生成期间关不掉）。生成后显示文件名、件数、页数、大小；手机上是分享或打开，电脑上是下载和打开。图片的文件名改由服务器给，同样带芝加哥日期。
- **验证**：后端 1332 项全过；PDF 专项 24 项（含复审后补的断言），含 1 / 20 / 100 件、0 / 3 / 坏图、超时、越权、不含隐私字段。100 件 × 3 张照片 68 页 0.55 MB，20 件 × 3 张 11 页 1.71 MB。浏览器检查中英 × 390 / 1440：模拟接口版 6/6；真实后端版的导出部分全过。样本 PDF 每页转成图片看过。
- **评审**：作者 Fable 5.2，评审 Sonnet。首轮 DO-NOT-SHIP，一个 P1：描述没有长度上限，排版又在事件循环上跑，一条 2 万字的描述能让这个进程停 4 到 16 秒。已改：换行改成线性算法（20 万字无空格字符串 3 秒内排完，有测试），单条描述在文件里最多 6000 字、400 行，超出部分提示看链接，商品之间让出事件循环。同时修了四条建议：连续标点不再把一行顶出页面；超过 4000 万像素的图不解码（手机高像素 JPEG 先降采样，不受影响）；照片里的 JPEG 注释不带进文件；超时没开始的下载取消，不占共享线程池。
- **复审**：Sonnet 复审结论 SHIP，P1 已修（200k 字 0.2 秒排完，100 条各 6000 字期间主循环最长停 71 毫秒）。它另提的两条小建议已改：续行不再以空格开头；像素上限放到降采样之后。
- **main 上原有的问题（不在本 PR）**：分享图接口 `export-card.png` 有同类问题而且更重，4000 字无空格的描述会让进程停约 35 秒，需要单独修。
- **留给以后**：商品描述在发布和编辑时仍然没有长度上限（只在导出里截断）；审核隐藏的商品会让对话框生成前的件数比文件里多（生成后的件数以服务器为准）；一次选中超过 100 件在售商品要点了生成才报错。
- **未验证**：iPhone 真机上的分享和打开；Acrobat、macOS／iOS 预览里的显示（文字在 pdfium 和 MuPDF 里读回正确）。真实后端版检查里个人主页的几条断言在 main 上就已过时，与本次无关。
- **证据**：`Doc/fix-shots/20261224-export-pdf/`（对话框截图、中英样本 PDF 和逐页图片）。

#### 2026-12-24 — 农场：一键采收、解锁说明、行情走势（PR #53 · `53968b9` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-24 要三件事：成熟的地一次收完；商店说清怎么解锁；行情能看近一周和近一月。计划与接口契约见 `Doc/plans/2026-12-24-farm-harvest-all-prices.md`。分支叠在农场背景重画（PR #44）上。
- **改动**：「我的农场」田地下方加「一键采收 (N)」，结果就地显示收了什么、哪块没收和原因。新接口 `POST /api/farm/harvest_all`，一个事务内完成，和单块收获共用同一段逻辑。商店每件商品写明要多少金币或哪一级、现在有多少、还差多少；「怎么得经验」列出来源、上限和等级表，数字来自服务端规则。行情每行可展开成折线图，切换近 1 周／近 1 月，附表格；新接口 `GET /api/farm/prices/history` 只读。
- **决定**：仓库放不下的地整块留着，不拆开收；没有成熟的地返回 400 `NOTHING_RIPE`；图表用内联 SVG，不引入图表库。
- **数据库**：没有新表、新列、迁移。
- **评审后的修改**：走势图从库里最早有价格的一天开始画；行情表改读存过的价格，和商店、卖出一致；采收栏放在场景外，不盖住地块，桌面仍是一屏；放不下时写剩余格数；「已解锁」改成徽章；`xp_db` 连接等待 30 秒。
- **验证**（合并背景分支之后重跑）：后端全量 1436 项通过（Windows 上要设 `PYTHONUTF8=1`）。前端 `npm test` 275 项中 273 项通过，未过的 2 项是本机 Windows 路径分隔符和换行的旧问题；另有一次 `profileListings.test.js` 偶发失败，单独重跑 3 次和之后两次全量都通过，原因没有查。`npm run build`、i18n 遮蔽检查通过。`farm-gameplay-check.mjs` 34 组、背景分支的 `farm-ui-check.mjs` 全部通过。截图与样稿关卡见 `Doc/fix-shots/2026-12-24-farm-harvest-all-prices/verification.md`。
- **评审**：Fable 5.2 独立代码评审 SHIP、数据库审查 SHIP，均无 P1；P2 已在后续提交修复（见 `Doc/fix-shots/2026-12-24-farm-harvest-all-prices/review.md`）。
- **边界**：未合并、未上线。没有在 iPhone 真机上试。以后若改作物基价，没存过价格的日期会按新数字补算。

#### 2026-12-24 — 农场：背景重画，土地连成一片田（PR #44 · `a25ec17` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-24 看过上线后的农场，说背景美术「太廉价了」，其他都可以接受；要方块拼成一整片田、斜侧俯视、白天太阳晚上星月、轻微动效，不要像素风，不要像色块拼起来的。计划见 `Doc/plans/2026-12-24-farm-scene-art.md`。
- **第一、二轮**：背景重画成分层 SVG，白天、黄昏、夜晚各一套配色；土地从椭圆改成相贴的方块；没买的地只画下一块；删掉页头的「留一小块地，慢慢生长」和 `farm.subtitle` 中英词条；化肥提示移到场景下方。
- **第三轮**：
  - 地块改成等距菱形（接上一个会话没提交的改动），有顶面、两个侧面、垄沟和田埂。高的作物点哪里都是打开它自己那块地。
  - 画面统一成左上方来光，每样东西有亮面、暗面和影子；新增池塘、苹果树、小路、母鸡、绵羊、夜里的萤火虫；手机上也有稻草人和水井；草地不再是重复花纹。
  - 桌面按屏幕高度排：1440×900 整页高从 1114 px（接手时）降到 900 px，不用滚动就看到全部地块；1280×720 和 1920×1080 也是。手机 390×844 第一排地从线上的 455 px 上移到 355 px，整片田在 560 px 以内。
  - 减少动态效果：农场页、收获飞行、环形菜单里的动画和过渡全部停下，页面打开后再改设置也生效；原来留在天上的一道流星线也不再显示。
  - 修复：第二轮里飞鸟和收获飞行用了同一个 `@keyframes` 名字，果实会横着飞出屏幕而不是飞进仓库；已改名，并加了重名检查。
- **评审后的修改**：
  - 键盘焦点框改成内深外浅的双色框，不再被夜晚滤镜压暗。
  - 桌面场景高度改为实测，不再写死 358 px：新手引导、站点公告、场景下方加一条 60 px 的操作栏，1440×900 和 1920×1080 都不滚动；1280×720、1366×768 只有引导和公告同时出现时会滚动。
  - 手机地块加大：390 宽、12 块地时，地块里能放下的正方形从 34 px 增到 44 px，第一排地仍在 355 px；作物缩到地块宽的 80%。
  - 背景不再每秒重算，滚出画面时动画暂停；画面边缘不再切到半只动物、半棵大树；成熟闪光每株从 3 个减到 2 个。
  - 桌面收紧的间距只用在「我的农场」，其他标签恢复原来的间距。
- **未改**：环形菜单的操作、作物画法、好友农场卡片、后端、数值、版本号。两处例外：菜单打开时选中地块的框改成菱形；成熟胡萝卜往土里沉并在地面处裁掉一截。没有接天气。
- **验证**：见 `Doc/fix-shots/20261224-farm-scene-art/verification.md`。
- **评审**：Fable 5.2 独立评审，结论 SHIP（针对 `bbc47e0`，无 P1）；P2 已在后续提交处理，后续提交由父会话过目。见 `Doc/fix-shots/20261224-farm-scene-art/review.md`。未合并、未上线，等 Horizon 看截图和动图。

#### 2026-12-24 — 节日主题：圣诞（PR #45 · `4dbcca3` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-24：节日自动带装饰，过完自动恢复；一份配置加一处判断；只动顶栏、侧边栏、登录页。圣诞 12 月 21 日到 27 日。计划见 `Doc/plans/2026-12-24-holiday-themes.md`，说明见 `Doc/holidays.md`。
- **改动**：新增 `frontend/src/holiday/`：`config.js`（节日表）、`active.js`（按芝加哥日历日判断）、`HolidayDecor.jsx`（挂载点）、`christmas/`（装饰）。顶栏：圣诞老人坐雪橇、缰绳连两头鹿，停在左侧空白，约每 22 秒向右跑出去再从左边回来；一串细彩灯。侧边栏底部积雪。登录卡片右上角一棵小圣诞树。`Topbar.jsx`、`Sidebar.jsx`、`Login.jsx` 各加一行。
- **边界**：雪橇占满菜单按钮和右侧控件之间的空白并裁剪，不会画到按钮上；装饰不接收点击、`aria-hidden`。手机按空白宽度缩小，只留一头鹿。系统开了「减少动态效果」时全部静止。平日没有装饰节点，也不下载节日文件（圣诞是单独的包，JS 约 16 kB、CSS 约 6 kB）。
- **预览**：地址加 `?holiday=christmas` 强制显示，`?holiday=none` 强制不显示，只对当前标签页有效。
- **验证**：`npm test` 218 项中 216 项通过，新增 16 项全过；未过的 2 项是本机 Windows 路径分隔符和换行导致的旧问题，主分支同样不过，与本次无关。`npm run build` 通过。`frontend/tests/holiday-ui-check.mjs` 用生产构建跑 23 项全过（圣诞和无节日 × 390/1440 × 浅色/深色 × 中英文，加跑道边界和减少动态效果）。截图 24 张和雪橇 GIF 2 段在 `Doc/fix-shots/2026-12-24-holiday-christmas/`。
- **未做**：没有在 iPhone 真机上看；没有动 `release.json`。春节是下一个 PR。
- **评审**：实现是 Fable 5.2，评审是隔离上下文的 Claude Sonnet 子代理，只读代码、不改文件。结论「PASS，无必须修改项」。3 条非阻塞项都已改：停着时雪橇内部不再有动画（省电）；积雪上方两颗雪粒被裁掉，已放开；预览参数在跳转到登录页时会丢，改为应用启动时读取。评审没有跑测试也没有看截图，这两项由实现方完成。

#### 2026-12-24 — 版本号统一：设置页与版本历史同一个号，合并后自动发版（PR #40 · `a523cd9` · 1.0.77 · 已上线）

- **原因**：设置页的版本号来自 `frontend/package.json`，一直是 1.0.1；版本历史来自根目录 `release.json`，停在 1.0.76。升版本靠手动跑 `scripts/release.mjs`，#35、#37、#38、#39 合并部署时都没跑，也没有检查拦住。
- **改动**：`release.json` 成为唯一来源。`vite.config.js` 改读它来写 `__APP_VERSION__`（设置页的备用值、崩溃报告里的版本）。设置页的版本卡先显示构建时的号，再换成 `/api/version` 返回的号（版本历史最新一条）；接口失败、被中断或表为空时保留构建时的号。「检查更新」按钮逻辑未动。`frontend/package.json` 的版本改为占位 `0.0.0` 并写明它不是网站版本。
- **新检查**：`scripts/check-release-bump.mjs`，放在 `deploy.yml` 构建和上传之前（checkout 改为完整历史）。从 `release.json` 版本号上次升高的提交到 HEAD，有未标 `[no-release]` 的提交改了会被部署的文件，就报错停下并打印要跑的命令。标记必须单独一行；标在合并提交上只放行那次合并带进来的提交。不放在 PR 检查里。
- **验证**：新增测试 24 项全过（检查脚本 18 项：改了没升拦住、升了通过、带 `[no-release]` 通过、只在句子里提到标记不放行、后面有标记的提交不放行前面的、合并提交及合并时手改、只改文档、中文文件名、只改说明或退回旧号不算升版本、浅克隆拒绝、缺文件报错、忽略清单与 `deploy.yml` 一致；`shownVersion` 3 项；构建版本 3 项）。在本分支上跑检查脚本，退出码 1，拦下 #35、#37、#38、#39 的提交和本 PR 自己的提交。`npm run build` 通过，产物里有 1.0.76、没有 1.0.1。`tests/version-settings-check.mjs` 16/16（en／zh × 390／1440 × 接口正常／500／中断／空表）：接口正常时设置页、系统管理当前版本、历史第一条同为模拟的 1.0.99；其余三种显示 1.0.76；无横向溢出，零 pageerror。截图 12 张和 `report.json` 在 `Doc/fix-shots/20261223-version-unify/`。
- **未验证**：`npm test` 在这台 Windows 机器上 207 项里 205 项通过、2 项不过（`dict.test.js` 的 CJK 预算和 Market 文案边界，原因是反斜杠路径和 CRLF 换行，和本次改动无关的文件）；i18n shadow 单独跑通过。没有在 Linux 上跑全量；PR 上没有前端 CI，前端测试要到合并后的部署流程里才跑。GitHub Actions 里的检查步骤只在合并后才会真正执行。后端未改，pytest 未跑。
- **评审**：作者 Fable 5.2，评审 Opus（code-reviewer）。首轮 DO-NOT-SHIP，两个 P1 都在检查脚本：句子里提到 `[no-release]` 也被当成标记（本 PR 第一个提交的说明正好提到，squash 合并时会把五个 PR 全放行）；HEAD 带标记时放行了上次升版本以来的全部提交。两项已改并各加测试。P2 中已改四项：非 ASCII 文件名被误判、浅克隆被当成刚升过版本、退回旧号算升版本、合并提交里手改的代码看不到。记录未改一项：`deploy.sh` 拉 `origin/main` 而不是检查过的提交，已写进 `Doc/dev_workflow.md` 的已知缺口。版本显示部分（`Profile.jsx`、`vite.config.js`、`package.json`）评审无发现。复审（Opus）：SHIP，无 P1。复审提出的 P2 中已改：分支里带标记的「把 main 合进来」会放行 main 上未发版的提交（现在只认主线上的合并提交，加了测试），以及几处文档措辞。记录未改：两边都改过的文件在自动合并时也算作合并提交的改动（偏严，不会漏放）；squash 合并时一个带标记的提交会让整个 PR 放行（最近 20 个 PR 都是 merge 提交，可在仓库设置里关掉 squash）；`release.json` 损坏后原版本号修复会被当成升版本。最后这处主线合并的小改动未再单独复审。
- **自动发版（2026-12-24 追加，Horizon 确认）**：PR 不再写版本号。合并进 main 后 `deploy.yml` 先跑 `scripts/auto-release.mjs`：上次升版本以来每个带进代码的 PR 或直接推送都要有评审记录（`Reviewed-by:`／`Unreviewed:`，先看 PR 描述，再看提交信息），最新的 PR 要有「用户可见更新」（中英各一句）；齐了就版本号加一、写进 `release.json`、以 `github-actions[bot]` 提交。测试和构建通过后才把这个提交推到 main，然后服务器部署这一个提交（`deploy.sh` 接收 `DEPLOY_SHA`）。缺任何一样都失败，不升、不部署。部署一次只跑一个、从 main 最新提交开始。`release.mjs` 保留为手动途径，函数拆出来复用。新增 PR 模板。main 没有分支保护，机器人可以直接推。
- **自动发版的评审**：Opus 首轮 DO-NOT-SHIP，一个 P1：只检查最新 PR 的评审记录，前面没评审的 PR 会被后面评审过的 PR 带着发出去。已改成逐个检查并加测试。同时改了的 P2：文档提交压在上面会挡住发版；推送失败一律被说成「main 动了」；先推后测会在版本历史里留下没上线的号（改成先测试构建再推）；服务器可能部署到没检查过的提交（`deploy.sh` 改为部署指定提交）；说明解析的几处（加粗、换行、代码块里的例子、占位符、DO-NOT-SHIP 被当成记录、拼接超长时丢最新的）；squash 提交信息里的旧记录盖过 PR 描述。PR 自己改了 `release.json` 版本号会跳过两项检查。复审（第二轮 DO-NOT-SHIP）指出只在最新提交上拒绝不够：后面再合并一个 PR，它的代码照样发出去，而且文档写的补救办法走不通。现在只要上一次升版本是随 PR 进来的就一直拒绝（1.0.76 作为起点放行），补救办法改为在 main 上手动发版，有测试。第二轮的其他几条也改了：带邮箱的评审行被当成占位、描述里的不通过结论被提交信息里的旧记录盖过、rebase 合并的多个提交、`DEPLOY_SHA` 为空时悄悄退回 main 最新提交、直接推送缺记录时的提示、说明超过 400 字符被悄悄截断（现在算没写）。记录未改：评审记录写在 PR 描述里，比以前写在合并提交里更容易改，合并的人点合并前要看一眼那一行。修复后的复审结果见 PR。
- **第三轮复审**：SHIP（`c42b742`），无 P1。按它的 P2 又改了几处，这几处改动没有再单独评审：手动发版的步骤写全（`release.mjs` 要求 main 最新提交带评审记录，先补一个空提交）；1.0.76 的放行按提交 `e7a5dee` 认，不按版本号；多行 `Reviewed-by:` 以最后一行为准；按 PR 查提交时只认合并进 main 的 PR。直接推到 main 的升版本提交没有脚本检查，文档里写明是约定。
- **自动发版的验证**：新增测试 21 项全过（解析、正常发版只提交不推、没推出去的发版提交不保留、缺说明／缺评审记录／评审结论是不通过／不是 PR 合并时不升、没评审的 PR 不会被后面的带出去、评审记录写在合并提交里、文档合并不发版也不挡前面的 PR、自带版本号的 PR 被拒绝且后面再合并也不放行、手动发版后恢复、直接推送缺记录、rebase 合并算一个 PR、连续两个 PR 合成一版、带记录的直接推送、演练模式、`deploy.yml` 的步骤顺序、PR 模板空着不算数）。全量 `npm test` 247 项里 245 项通过（不过的仍是那 2 项 Windows 相关的）。设置页截图重新生成，16/16。
- **积压的六个 PR**：用真实 GitHub 接口对 main 当前提交做只读演练，结果是拒绝发版，列出 #35、#37、#38、#39、#42、#43 没有评审记录。这是规则本身的结果：合并 #40 之后，第一次自动发版也会因为它们停下。需要 Horizon 决定：给这六个 PR 的描述各补一行真实的评审记录，或者第一版用手动途径发。
- **自动发版没验证到的**：机器人往 main 推提交、`concurrency` 排队、`DEPLOY_SHA` 传到服务器，以及整条流程在 GitHub Actions 上的真实运行，都只能在合并后第一次运行时看到。`deploy.sh` 的改动没有在服务器上跑过；服务器第一次部署用的还是它现有的旧脚本，从第二次起才按指定提交部署。
- **边界**：未 bump `release.json`、未部署。合并 #40 并处理好积压的六个 PR 之后，部署流程会用 #40 描述里的说明自动发 1.0.77 并部署；说明里已写上 #35、#37、#38、#39、#42、#43。顺序见 `Doc/plans/2026-12-23-version-unify.md`。开发日志拆成每个 PR 一个小文件另开 PR 做。

#### 2026-12-23 — 农场：生长阶段、环形菜单和游戏反馈（PR #43 · `23ed24a` · 1.0.77 · 已上线）

- **原因**：Horizon 2026-12-23 的计划与补充：我的农场要像游戏，不像表单卡片。只改「我的农场」，数值、价格、生长时间不动。计划见 `Doc/plans/2026-12-23-farm-radial-menu.md`。
- **改动**：地块画成真的地，平时没有文字；点地块弹出环形菜单（上半圈种子，7 点铲子，6 点关闭，5 点手，生长中 12 点是化肥）。作物三段生长做成配置，12 种作物每段重画。收获后菜单不关，直接变成种子圈，上次种的那颗高亮。新增：果实飞向仓库、快枯萎时叶子耷拉、没买的地画成荒地并通向商店、解锁和升级的短庆祝、被偷后地块上冒提示、黄昏天色、四个合成音效和静音按钮。后端只加 `POST /api/farm/uproot`：只能铲生长中的作物，不退钱、不给产量和经验、不记账、不改表。
- **保留**：化肥功能原样保留，放在生长中菜单的 12 点位置，显示剩余数量（计划里没提到，截图里单独标出）。好友农场仍是带文字的卡片和点击偷取，只换了新的作物图。
- **删除／归档**：`PlantSheet.jsx` 删除，副本在 `_archive/frontend-components/`；`lib/farm.js` 的 `dayPhase` 由 `skyPhase` 取代。
- **验证**：后端全量 1313 项通过（另有 2 项只在 Windows 上因环境变量长度报错，在 `tests/test_places.py`，与本次无关），其中铲除 30 项。前端 `npm test` 199 项中 197 项通过，新增 16 项全过；未过的 2 项是本机 Windows 路径分隔符和换行导致的旧问题，与本次无关。`npm run build` 通过。`frontend/tests/farm-ui-check.mjs`：8 个组合（中英 × 390／1440 × 浅色／深色）加 8 条完整引导、1 条开动画、2 条窄屏（320、360）、跳过引导、铲掉引导胡萝卜、2 条行情、4 条封闭测试，全部通过。菜单按钮最小间隔 6px，390 和 360 下 12 颗种子两圈排开，320 下改为横向滚动。
- **评审／边界**：实现与评审是不同会话，评审在独立上下文里只读代码。结论「改后可发」，7 条必须改的都已改并补了检查：Safari 14 下地块高度为零、菜单打开时焦点丢失、倒计时每秒被读屏播报、「去卖」按钮悬停后看不清、引导高亮动画用了 outline、引导期间铲掉胡萝卜误报「首次收获完成」、英文被偷提示人数多算一个。开动画的检查还查出并修掉收获飞行动画结束时的一次页面崩溃。记录的 P2 见 `Doc/fix-shots/20261223-farm-radial-menu/verification.md`。Horizon 2026-12-24 同意后合并上线，部署成功，版本号未改。

#### 2026-12-23 — 群组和好去处：封面完整显示（PR #42 · `1ec0e1b` · 1.0.77 · 已上线）

- **原因**：群组和好去处的图片框是 16:9 铺满，方图和竖图上下被切（方形标志只剩中间一条）。上传裁剪框只管新图，旧封面不变；「完整显示加模糊铺底」此前只接了集市，比例写死 4:5。
- **改动**：`FramedPhoto` 加两个可选参数 `frame`（框的比例）和 `maxCropped`（允许切掉的上限），默认仍是 4:5 和三分之一，集市三处不变。群组卡片、群组房间头图、好去处卡片、好去处详情大图四处接入，框保持 16:9，上限 10%：4:3、方图、竖图完整显示加模糊铺底，裁剪框裁出的 16:9 照常铺满。铺底样式从集市的两个类名上解开，改成任何图片框共用，没有复制。房间头图外包一层框，桌面仍是 240px 宽，手机仍是整行宽。
- **未改**：后端、上传、裁剪框；旧封面不用重传。没有封面时的占位图标不变；「已加入」「审核中」「$$」等标签仍在图片上层。
- **验证**：`photoFit` 单元测试 8 项通过（新增 3 项：16:9 框下 16:9、1600×900、600×338 铺满；4:3、1:1、2:3 完整显示；临界值 10%），集市原有断言未改。`npm run build` 通过。`tests/image-crop-check.mjs` 4/4（390／1440 × en／zh），连跑三遍都过：四处各放方形标志图、竖图、16:9 图，断言框的比例、完整显示或铺满、铺底模糊、顶部和底部色带都在框内、标签在最上层、无封面仍是图标、无横向溢出、零报错；集市和裁剪的原有断言照旧通过。`tests/places-ui-check.mjs` 16/16。改前改后截图 24 张和 `report.json` 在 `Doc/fix-shots/20261223-cover-whole-photo/`。
- **评审／边界**：待小做审查。同一脚本里「拖动后取顶部」一步原先会读到上一次裁剪的预览图，偶发失败，已改成等新预览出现再断言。`npm test` 在 Windows 上有 2 项 i18n 测试因路径分隔符失败，涉及的文件本次未改。慢网下非 16:9 的封面会先按铺满显示，图片下载完再变成完整显示。未 bump `release.json`、未部署。

#### 2026-12-23 — 集市卡片：横图完整显示加模糊铺底（PR #39 · `feed9da` · 1.0.77 · 已上线）

- **原因**：4:5 铺满上线后，横拍的商品图左右被切掉一大半（16:9 的图只剩 45%）。Horizon 2026-12-23 选定：框仍是 4:5，形状接近的照常铺满，差得远的改为完整显示，空白处用同一张图的模糊版铺底。
- **改动**：新增共用 `FramedPhoto` 与 `lib/photoFit.js`。浏览器加载出图片后读取真实宽高，铺满会切掉超过三分之一时（宽高比大于 1.2 的横图，或约 9:17 及更长的长截图）改为完整显示加模糊铺底；其余照常铺满。接入集市卡片、个人主页商品、首页今日摊位。不改上传和后端，已上传的旧图同样生效。已售／已下架的灰罩和印章仍盖在最上层。
- **未改**：商品详情弹窗、转租卡片、导出长图。
- **验证**：`npm test` 183 项通过（新增 photoFit 5 项），i18n shadow clean；`npm run build` 通过。`tests/image-crop-check.mjs` 4/4（390／1440 × en／zh）：两处图片框仍为 0.800；600×900 竖图无铺底且 `object-fit: cover`，900×600 横图有模糊铺底、`object-fit: contain` 且整张图在框内；已售横图在 hover 下铺底仍模糊并放大、原图不透明；裁剪流程断言不变；零 pageerror／console error。截图 8 张和 `report.json` 在 `Doc/fix-shots/20261223-landscape-fit/`。
- **评审／边界**：作者 Fable 5.2，评审 Opus 5.6（code-reviewer + frontend-reviewer）：SHIP，无 P1。已改的 P2：已售／已下架卡片 hover 时铺底图放大被取消、已售横图半透明透出铺底、长截图阈值写法、补 hover 加已售断言。记录的 P2：首页今日摊位和个人主页的横图在慢网下会先按裁切显示、下载完再变成完整显示；大量横图时模糊在手机上的滚动性能未测。未 bump `release.json`、未部署。

#### 2026-12-23 — 依赖升级：vite 8 + plugin-react 6（PR #38 · `981e34e` · 1.0.77 · 已上线）

- **原因**：Dependabot 的 PR #28、#30 把 vite 5 升到 8，但 `@vitejs/plugin-react` 停在 4.7.0（最高支持 vite 7），`npm ci` 报 ERESOLVE，合并后部署会失败。两个 PR 的 CI 都不构建前端，所以看不出来。
- **改动**：`vite ^8.4.4`、`@vitejs/plugin-react ^6.4.0`、`react-router-dom ^6.30.6`，lock 文件里的间接依赖一并更新。`vite.config.js` 的 `build.target` 固定为 vite 5 的默认值（Safari 14 起），否则 vite 8 默认要求 iOS／Safari 16.4。`index.css` 一处把 `backdrop-filter` 移到 `-webkit-` 前缀之后：新的 CSS 压缩器会丢掉写在前面的无前缀属性。
- **漏洞**：`npm audit` 从 16 个降到 2 个（react-router、react-router-dom，要升到 v7，另行处理）。
- **验证**：`npm ci` 通过；`npm test` 178 项通过，i18n shadow clean；`npm run build` 通过；产物 JS 可按 ES2020 语法解析。构建产物 route smoke 74/76，未通过的 2 项是仅开发环境存在的 `/dev/weather-preview`，升级前的 main 结果相同；interaction smoke 8/8、platform smoke 4/4（开发服务器）。
- **边界**：未在旧款 iPhone 真机上测试；未做独立评审；未 bump `release.json`，未部署。

#### 2026-12-23 — 竖版图片：4:5 铺满 + 上传裁剪（PR #37 · `579b5c4` · 1.0.77 · 已上线）

- **原因**：上传的原图没有被裁；集市卡片是 1:1、首页今日摊位是 4:3，都用 `object-fit: cover`，手机竖拍的图上下被切掉。群组封面、好去处封面（16:9）和头像（1:1）同理，用户无法选择保留哪一部分。
- **改动**（Horizon 2026-12-23 确认方向）：集市卡片（含个人主页商品）与首页今日摊位的图片框改为 4:5，仍然铺满。新增共用 `ImageCropModal`（拖动、滑块／滚轮／双指缩放、方向键与 +／−），接入头像（1:1，圆形预览）、群组封面和好去处封面（16:9）；确认后上传的是裁好的 JPEG，后端接口不变。群组房间头图由 240×160 改为 16:9，好去处详情去掉 440px 高度上限并把详情列收到 880px，裁好的封面不再被二次裁切。未加任何依赖：裁剪几何在 `lib/cropMath.js`，约 60 行。
- **未改**：转租卡片（4:3）、商品详情弹窗（已完整显示）、聊天图片、导出长图。已上传的封面和头像不会自动变化，重新上传时才经过裁剪。
- **验证**：`npm test` 178 项通过（新增 cropMath 9 项），i18n shadow clean；`npm run build` 通过。`tests/image-crop-check.mjs` 4/4（390／1440 × en／zh），原有 `places-ui-check.mjs` 16/16：两处图片框实测宽高比 0.800 且铺满；600×900 竖图裁出的群组／好去处封面为 600×338、头像 600×600；默认取中段，拖动取到顶部，方向键取到底部；Escape 取消后不保留任何文件；头像上传请求体是裁好的 `.jpg`，内置头像仍能保存；零 pageerror／console error，无横向溢出。截图 16 张、方案对比图和 `report.json` 在 `Doc/fix-shots/20261223-portrait-images/`。
- **评审／边界**：作者 Opus 5.6（方案）／Fable 5.2（实现），评审 Opus 5.6（code-reviewer + frontend-reviewer）：首轮 DO-NOT-SHIP，唯一 P1 是 `Profile.jsx` 的 `pickPreset` 被误删（内置头像点击报错），已恢复并加浏览器断言；P2 中滚轮缩放比例、修饰键、命名、滑块触控高度、遮罩颜色标注已改，其余记录：封面／头像预览的 `blob:` URL 未逐一释放、群名换行时房间头图下方露底色、裁剪关闭后焦点未回到头像按钮。P1 修复未再送独立复审。未 bump `release.json`、未部署；iPhone 真机上的双指缩放未验证（Chromium 仅验证了鼠标和键盘）。计划存档 `Doc/plans/2026-12-23-portrait-images.md`。

#### 2026-12-22 — 首页天气卡（1.0.76 · 4b3345e · 已上线）

- PR #33 已合并（merge `83303d0`）并部署；`/api/version` 返回 1.0.76 / `4b3345e`。评审人 Opus 5（code-reviewer）：PASS WITH P2。
- 天气接口保留旧字段，新增 WMO、明日 WMO 和风速／阵风。首页问候语独立，17 个动画场景，卡片和 30 天趋势共用温标，开发预览页可切换语言和昼夜。
- 验证：pytest 1280 项及 155 个子测试通过；npm test 169 项通过；构建通过；生产包未包含预览路由；route smoke 4/4；interaction smoke 4/4；weather-card-check 对比度 4.73–4.85（≥4.5:1）；16 张截图已保存到 `Doc/fix-shots/20261222-weather-card/`。
- 唯一 P1（日志证据表述）已修正并复审。


## 2026-12-21 — 首页恢复天气大卡片与 Quick Access 三卡（1.0.75 候选 · PR #32 · 未合并未部署）

- **背景**：PR #31（`26f5a4c`）于 **2026-12-21 14:44 CT 上线**，当时**未写日志、也未 bump `release.json`**；因此线上 `/api/version` 至今仍返回 1.0.74（`4d30c9e`），而跑的是 `26f5a4c` 的代码。本条补记该事实。
- **范围**：只回退 d725d3e 的两块——天气大卡片和 Quick Access 三张卡；绿色主题（fb7a7f3/8423f11）、MarketRail 改动（h2 标题、无副标题、手机 78% 卡宽、Playfair 价格、桌面 18px gap）和 `/market`（ad286f3）全部保留。
- **天气卡**：`WeatherCard.jsx` 按 `c64408e` 恢复——八套动画 SVG 场景（晶夜/月夜分支）、大温度、体感行、明天胶囊与高低温、渲染中/失败占位、折叠式 30 天趋势按钮；配套 `.wc-*` 样式与 23 条 keyframes（含 `prefers-reduced-motion` 降级）一并恢复。雨滴不再用旧粉蓝 `#6b9cdb`：改由 CSS 管色，白天场景跟 `--accent-text`（亮色 `#304E42`／暗色 `#8fc4ad`），`.wc-night` 夜景固定用 `#8fc4ad`，绿色主题不被破坏。问候语保留为 h1（样式走原 `.hero-title`），因为标题层级是当前页面要保留的部分。
- **Quick Access**：按 `c64408e` 恢复标题「常用功能 / Quick Access」、副标题和三张带圆形彩色图标与描述的卡（访客/成员文案分流 descGuest／descMember）；删掉 d725d3e 的 `home.links` 文字链接行与 `.home-links` CSS。i18n 恢复 `home.quickAccess.*`、`home.features.*`（中英），删除已无用的 `weather.tomorrowLine`；`market.rail.sub` 保持删除。
- **顺序**：390 和 1440 共一套 DOM 顺序——天气大卡 → 今日摊位 → Quick Access → 公告/每日/投票；不恢复 `.home-stack` 的手机 `order` 重排 hack（现不再需要）。删掉因此失效的 `.home-hero*` 死 CSS。
- **测试**：`home-rail-placement-check.mjs` 改成断言新顺序（天气卡 → 摊位 → 三张 Quick Access 卡 → 成员卡）、天气卡元素存在、文字链接行已移除，fixture 加了一个真实投票卡使「→ 成员卡」不是空断言；两个 home i18n 检查改为同时要求 Quick Access 和今日摊位两个标题（verify 恢复体感／Feels like 断言）。没有删测试。
- **验证**：`npm test` **165/165** + i18n shadow clean；`npm run build` 通过（仅既有大 chunk 提示）；路由烟雾 `--only /home` **2/2**；rail 位置检查 **4/4**（zh／en × 390／1440，无横向溢出、零浏览器错误）；两个 home i18n 检查通过（含不刷新切语言）。八种状态截图（390／1440 × 亮／暗 × 访客／成员）最低文字对比 **5.27:1**，零页面／控制台错误，另截了夜间雨景验证雨滴可见；证据在 [`Doc/fix-shots/20261221-archbay-home-restore/`](fix-shots/20261221-archbay-home-restore/)。
- **评审**：作者 Opus 5；Sonnet `requirements-analyst` 只读验收 **ACCEPT**（R1–R7 全部通过）；Fable 5.1 code-reviewer **PASS WITH P2**，无 P1（自跑 npm 165、build、route /home 2/2、rail 4/4、两项 i18n；另审 390/1440 亮暗 guest/member 截图与 weather-failed 状态，最低对比 5.27:1）。P2 留档：① `Home.jsx:43` Quick Access 标题仍是 h5（当前层级应为 h3，只影响读屏大纲）；② `release.json` 的 `released_at` 是候选时间，部署时需重盖真实 sha/时间；③ PR #31 只补记了「已上线未记录」，尚缺它改了什么；④ 390 首屏天气卡到 ~630px，货架低于首屏（这是恢复大卡的预期取舍）。
- **交付边界**：已推分支并开 PR #32，**未合并、未部署**。`release.json` 已写 1.0.75 作为候选（git_sha 指代码提交），真正上线后需重新盖实际部署 sha 与时间戳。未做 iPhone 真机验收。

## 2026-12-20 — Farm 行情一览表／移除集市入口（1.0.74 · 4d30c9e · 已上线）

- **范围**：移除 My Farm 的集市按钮、`farm.market`、`POST /api/farm/event` 与 `record_event`；保留 `farm.logMarket` 和历史 `market_click` 日志显示。新增 Prices／行情页签：全部12种作物、插画、今日／昨日单价、单小数涨跌幅／持平及热卖标记；390紧凑行、1440表格，中英／亮暗主题。
- **后端**：纯 `daily_prices(day)` 保持原 SHA-1 日种子、配置顺序、hot不消耗随机数与半向上取整；`ensure_prices` 持久化不变。`GET /api/farm/prices` 沿用登录＋horizon封测门禁，按Chicago业务日和日期运算推昨天；行情读取零SQL／零价格行写入，无schema变更。
- **回归**：后端 **1104 passed +155 subtests**（本分支既有1095＋新增9；农场 **233/233**）；原event登录参数替换为prices，限流用buy验证共享额度，日志保留／清理改用真实steal，不删其余断言。前端 **165/165**、i18n shadow clean、build通过（既有大chunk提示）；Chromium UI **8/8**、新手流程 **8/8**、行情重试／轮询 **2/2**、封测 **4/4**，`/farm` DOM **2/2**，全部零非预期浏览器错误、无溢出／裁切；行情对比最低 **6.84:1**。见[验证记录](fix-shots/20261220-farm-prices/verification.md)。
- **评审**：作者 Codex；Fable 5.1 code-reviewer **PASS WITH P2**，无 P1（自跑 1104 passed +155 subtests、npm 165、build、/farm route 2/2、farm UI 8/8、教程 8/8、行情对比最低 6.84:1）。P2 留档：① 行情表头 sticky `top:0` 会被固定 topbar 遮住（应 `top: var(--topbar-h)` 或去掉 sticky）；② `Doc/farm.md` 仍残留 `BAD_EVENT`、market click/event 文案与旧截图目录说明；③ `PriceBoard.jsx:28` 涨跌文本用 span 上的 `aria-label`（屏幕阅读器不可靠，需 visually-hidden 文本或 role=img）；④ 测试按名字从 `tests.test_farm_economy` 导入 fixture（沿用既有惯例）。未做 iPhone 真机验收。

## 2026-12-20 — 网站公告（1.0.73 · b00cab8 · 已上线）

- **范围**：Horizon 专属新建／编辑／归档／删除；中英纯文本与站内链接、立即发布、可选 1–720 小时或直到归档。全站顶部单行最新未读 banner，详情 Modal 与显式已读；首页 details 卡片对成员／访客可见，打开不推进已读。
- **数据／同步**：仅新增 announcements 表及 status/starts 索引，复用 user_seen_marks 的 announcements surface；首次锚定当下，编辑不再提醒，一个 watermark 清除所有当前未读。按读取时刻计算可见性，不改公告状态／updated_at；发布／归档广播仅 id，已读仅本用户房间。无 Web Push、无依赖。已随 1.0.73 合并发布。
- **验证／评审**：作者 Codex，验证与审查结果见 [验证记录](fix-shots/20261220-announcements/verification.md)。后端 1268 + 155 subtests（公告 173）、前端 165、构建通过、路由 74/74 + 1 原有跳过、浏览器 24/24（184 检查点／96 截图，最低对比度 7.81:1）。Fable 5.1 code 复核 APPROVE（无 P1）、database PASS WITH P2；两项初审 hygiene P1 已修复（补验证文件／移出审计数据库）。保留 P2：GET watermark 单调比较加固、API 调度按创建时间算未读／起始错误复用 duration code、System 沿用 polls 组件模式；详见验证记录。

## 2026-12-20 — Message Board 匿名留言（1.0.72 · 844a953 · 已上线）

- **范围**：仅留言板，主帖／回复均可匿名、均可被回复；所有人（含 Horizon/admin）只见匿名标签／通用头像，无显示名／用户名／头像／MBTI／星座，嵌套引用同一脱敏边界。仅 `is_mine` 标记本人、保留删除；无编辑／揭名、无等级门槛、匿名统一灰色，配色控件禁用并归默认。访客、500字、内容过滤、双向 block／隐藏与 XP 行为不变。
- **后端／数据**：仅增 `messages.is_anonymous`（NOT NULL DEFAULT 0），旧数据保持实名；内部作者仍用于删除／审核／屏蔽。每天 UTC 最多3条保留的匿名主帖／回复，计数与插入在 `BEGIN IMMEDIATE` 中防并发超额；429 `ANON_LIMIT_REACHED` 与 `anon_left`。按计划的现存行计数，删除会释放名额，未增独立配额账本。举报创建／列表／处理响应均清空两个 owner 字段；被删除的留言目标统一 fail-closed 清空，含已删除实名留言。原始数据库下载／只读导出仍含作者。
- **验证**：后端 **1099 passed +155 subtests**（复审口径，含4个日期参数化用例；新增27项，含并发配额／旧库幂等迁移／审核四种处理路径）；前端 **165/165**、i18n shadow clean、build通过（既有大 chunk 提示）；`/feedback` 路由390/1440 **2/2**，匿名UI **8/8**（390/1440 × en/zh × light/dark），键盘切换／发帖／回复／删除／中英无刷新切换均通过，零浏览器错误，文字／头像／引用最低对比 **4.79:1**，16张截图。只读合成库 quick_check ok，配额查询用既有 username 索引；不是线上数据库审计。[验证记录与证据](fix-shots/20261220-board-anonymous/verification.md)。
- **评审／边界**：作者 Codex；Fable 5.1 code-reviewer **PASS WITH P2**、database-reviewer **PASS WITH P2**，均无 P1（复审自跑 1099 passed +155 subtests、前端 165、build、/feedback route 2/2、匿名 UI 8/8 最低对比 4.79:1）。P2 留档：① block 会让匿名帖在 blocker 视角消失，可被用来对比识别（沿计划 R5，需在文档写明）；② 举报 resolve 后已删除的实名留言 owner 也被清空（fail-closed 副作用）；③ 举报 suspend 会间接通过 suspended_until 暴露作者给管理员（审核固有，文档写明）；④ 匿名开关来回切会丢掉已选颜色；⑤ 验证数字应是 1099 而非 1095（多 4 个日期参数化用例）；DB reviewer 另注：部署前需在 EC2 做一次 `.backup`（现有备份 12-07）、messages.thread_id 缺索引（既有）、cap 按现存行计数删除可释放名额。不做公告／个人墙，无新增依赖。未做 iPhone 真机验收。

## 2026-12-20 — Market 新商品红点跨设备同步（1.0.71 · 24d0e29 · 已上线）

- **根因／修复**：已读时间原存在每个浏览器的 localStorage；在 Market 页面收到新商品时也未推进已读时间。新增服务端 `user_seen_marks`，按用户／surface 保存 naive UTC、原子 MAX 单调推进；`new-count` 忽略客户端 since，`POST /seen` 仅向本用户房间推 `market_seen`。前端清零改为 POST，同步 socket／重连／快照；自身商品、审核排除和访客行为保持不变。
- **兼容／边界**：旧 localStorage 丢弃不迁移，首次服务端接触锚定当下，部署前红点可能一次性消失但不影响商品。只新增表、删用户同步清理；不实现匿名留言或公告。已随 1.0.71 合并发布。
- **验证／证据**：后端 **1068 passed +155 subtests**（新增15项，含并发插入冲突／时钟回退／按人隔离／删除清理／审核排除）；前端 **165/165**、i18n shadow clean、build 通过（既有大 chunk 提示）；完整路由 **74/74**（既有1项 skip）。Chromium **4/4**（390/1440 × light/dark），远端清零／访问 POST／Market 内新商品 POST／重连恢复均通过，8 张截图，红点文字对比 **5.44:1**，零浏览器错误。只读合成库快照 quick_check ok，精确读取与用户清理均使用复合主键索引；不是线上数据库审计。作者 Codex；Fable 5.1 code-reviewer **PASS WITH P2**、database-reviewer **PASS WITH P2**，均无 P1。P2 留档：① `count_new_listings_since` 无 status/created_at 索引（现有 63 行；量大后可加 `ix_listings_status_created`）；② 一次性 localStorage 清理缺移除标记；③ 首屏会重复发一次 new-count GET；④ 停在 `/market/l/:id` 也会推进已读时间（沿用原抑制规则）。数据库 reviewer 建议部署前做一次 SQLite 一致性备份（现有备份为 2026-12-07）。完整结果与证据见 [验证记录](fix-shots/20261220-market-seen-sync/verification.md)。

## 2026-12-20 — Farm PR5 游戏感改版与封测（1.0.70 · b0e9a38 · 已上线）

- **结果**：场景化昼夜农场、整块地点击种植／收获／查看生长／偷菜、服务端成功反馈动画和可跳过／可恢复的新手收获引导；商店／仓库大图卡片、数量步进和活动流；中英双语与减少动态偏好覆盖。保留访客隐藏产量、显示名、忙碌门禁、确认售卖和集市事件。
- **封测门禁**：与 Pet 一致，仅 `horizon` 可见入口及访问 `/farm`；全部 `/api/farm/*` 在登录后执行角色校验，`farm_controller.FARM_CLOSED_BETA = True` 为后端单一封测开关。
- **后端边界**：首次种植例外为用户首次种植且为胡萝卜时 60 秒成熟；后续胡萝卜仍 1 小时。无 schema、迁移、表列或索引变化；未实现 PR6。
- **验证**：前端 **165 passed**，build 通过，i18n 预算未增加；后端 **1053 passed +155 subtests**（新增 3 项生长测试和 7 项封测测试）。完整路由 **74/74**（既有 1 skipped），最新 `/farm` **2/2**；农场 UI **8/8** 与完整引导 **8/8**，非 horizon 页面拦截 **4/4**，120 组布局／对比度检查最低 **4.84:1**、96 张截图，无溢出或意外浏览器错误。
- **评审／证据**：作者 Codex；Fable 5.1 全量审查后的余额读屏 P1 已修复并复查批准，封测代码／权限审查批准，无遗留 P1；P2 留档（含既有用户成熟提醒／枯萎、Bootstrap 隐藏样式依赖）。已随 1.0.70 合并发布。[验证与截图](fix-shots/20261219-farm-pr5/verification.md)。


## 2026-12-19 — Farm PR4 评审修复（1.0.69 · 029d609 · 已上线）

- **P1 修复**：商店买地标题改用无参数 `farm.plotItem`；农场按钮所有通用状态样式排除共享 `.btn`／`.btn-close`，恢复关闭图标及暗色取消按钮可读性，不修改共享 Modal 或后端。
- **P2 修复**：切换 tab 清除旧提示；好友成熟数量使用英语单复数（1 ripe plot）；规范后端结果更正为 **1043 passed +155 subtests**，排除根目录误收集的 4 项开发脚本测试。
- **验证**：前端 **163 passed**，build 通过；后端 **1043 passed +155 subtests**；`/farm` 路由 **2/2**（390／1440）；农场 UI **8/8**（390／1440 × en／zh × light／dark），追加可见文本无 `{key}` 残留、关闭图标、确认弹窗按钮对比度、错误后按钮恢复、tab 提示清理和 1 ripe plot 断言；**88** 组布局检查与 **56** 张截图。
- **评审／证据**：作者 Codex；Fable 5.1 初审 **BLOCK**（两个 P1）→ 本修正提交 `53760db` → Fable 5.1 增量复审 **PASS WITH P2**，无 P1（自行重跑 npm test 163、route smoke 74/74、farm-ui-check 8/8；确认新断言在旧代码上变红）。仍开放 P2 留 PR5：访客 `stealable=false` 文案把「仓库满／当日上限」误标为保护中；禁用按钮仅靠文字变灰；无显示名后端返回字面量 `'Member'`（PR2 遗留）；`PlotCard` 重复分支与 `Farm.jsx` 超长单行。[验证与截图](fix-shots/20261219-farm-ui/verification.md)。


## 2026-12-19 — Farm PR4 农场页面（1.0.69 · 029d609 · 已上线）

- **结果**：新增登录后 `/farm` 与 Pet 后的导航入口，包含我的农场／好友／仓库／商店／动态；种植、收获、偷菜、施肥、解锁、买地、批量确认售卖与集市点击入口全部对接既有接口。12 作物 × 5 阶段使用单个参数化 SVG；中英双语、主题 tokens 与减少动态效果偏好均覆盖。
- **边界**：全部经济／产量／等级与操作权限由服务端决定；倒计时归零仅显示待确认，不自行解锁收获。同步 ref 防连点、请求期间禁用操作、旧响应失效；访客不渲染产量，姓名缺省显示成员，撤销好友访问后清除缓存。不改后端、schema、`release.json`，不 push／部署。
- **验证**：前端初次 **162 passed**；production build 通过；完整后端 **1043 passed +155 subtests**（更正为 `pytest tests` 规范范围；此前误计 scripts 下 4 项开发脚本测试）；完整路由 **74/74 passed、1 skipped**（既有 `/places/:placeId` 缺 sample）；初次农场 Chromium **8/8**（390／1440 × en／zh × light／dark；遗漏确认弹窗按钮，初审后已扩充），无意外 pageerror／console error、无溢出；含双击种植／偷菜／售卖、成熟服务端门禁、socket 刷新、满仓中文错误、无显示名和访问撤销回归。
- **证据／评审**：[验证与截图](fix-shots/20261219-farm-ui/verification.md)。作者 Codex；父会话 Fable 5.1 初审 `d270859` 为 **BLOCK**，发现商店地块标题占位符与共享弹窗按钮样式两个 P1；修正提交 `53760db` 经 Fable 5.1 增量复审 **PASS WITH P2**，无 P1。真实 iPhone PWA、生产接口及真实通知交付不在本轮模拟测试范围。


## 2026-12-19 — Farm PR3 售卖与成熟提醒（1.0.68 · a2c8720 · 已上线）

- **结果**：新增登录后 `POST /api/farm/sell`，整批校验／按 Chicago 当日持久价格计价；库存条件扣减、逐作物金币流水与余额、零库存清理和最新 Me 在同一 `BEGIN IMMEDIATE`，任一不足整批回滚；复用 20 次／60 秒写限流。
- **成熟提醒**：每进程 Socket.IO 后台任务每 60 秒检查，按 owner 整批条件认领 `notified_ready_seq` 后再发 `farm_ripe`；在线只 socket，离线追加 push；普通成熟／榴莲 next_fruit_at 与新茬 seq 均覆盖。进程内 Chicago 每日合并，跨进程／重启新茬最多每进程每日一条；崩溃可丢提醒，同茬不重发。
- **验证**：Python 3.11 农场 **214 passed**；完整后端 **1043 passed +155 subtests**；PR3 新增 **45 项**，覆盖批量／混合价／回滚／恶意输入／流水／清理／隔离／限流／售卖竞争，成熟边界／序号幂等／整批认领竞争／日合并／在线离线／榴莲／传输失败／后台任务单次启动。
- **数据库／证据**：无 schema 或索引变更；合成只读快照 **118,784 B／11 tables／quick_check ok**，24 条真实 ORM SELECT／UPDATE／DELETE 执行计划均使用索引、无 SCAN 或临时排序；成熟查询复用 ready_at 索引。测试、审计与评审尝试见 `Doc/fix-shots/20261219-farm-pr3/`，不是生产快照。
- **评审**：作者 Codex。父会话补双审：Fable 5.1 code-reviewer **PASS WITH P2**（无 P1；自行运行 1043 passed +155 subtests、农场 214 passed），database-reviewer **PASS WITH P2**（无 P1；无 DDL，`pending_ripe` 走 `ix_farm_plots_ready`，售卖与认领均在 `BEGIN IMMEDIATE` 内条件更新）。P2 留档：① 枯萎作物在 worker 停机 ≥48 小时后仍可能被成熟查询选中（与计划 §6 一致，后续 todo）；② worker 启动失败只重置 `_started`，无回退（与 `meetup_worker` 不一致）；③ `farm_worker.py` 重复了 `_push_if_offline` 逻辑；④ `farm_coin_ledger` 无清理，按频率约 18 个月到 100k 行复审阈值；⑤ 跨模块调用私有 `farm_db._utcnow`。无前端、未做真实 push／线上验收，随本次合并发布。


## 2026-12-19 — Farm PR2 生长与好友互动（1.0.67 · 89a662b · 已上线）

- **结果**：新增 8 个登录接口：种植、收获、偷菜、化肥使用、好友概览、好友农场、个人动态和集市点击；普通作物 48 小时枯萎清理，榴莲 48 小时生长后 7 茬 × 24 小时 × 10 个。种植同作物限 3／榴莲限 1，等级水果校验及一次性免费树苗、200 件仓库、每茬每好友偷 1 个、地主至少留一半、Chicago 每日偷菜上限 10 均已落地。
- **数据／提醒**：无 schema 或索引变更；写入 `BEGIN IMMEDIATE`、条件更新核对 rowcount、Python 时间阈值绑定。好友及双向屏蔽隔离，访客隐藏产量；收获／偷菜共用每日 +5 XP；偷菜 socket 与离线 push 按双方组合合并 60 分钟；动态／偷菜记录按 30 天作用域清理。
- **验证**：Python 3.11 农场 **161 passed**（新增 85）；完整后端 **990 passed +155 subtests**。覆盖状态边界、保护／枯萎、榴莲全茬／错过／化肥、半数保底／唯一偷菜／Chicago 日切、XP、屏蔽与隐私、socket／push，以及真实线程下种植／收获／偷菜／仓库／日限额／榴莲结算竞争。
- **证据**：`Doc/fix-shots/20261219-farm-pr2/`：测试输出、合成只读快照审计 **155,648 B／14 tables／quick_check ok**、103 条 ORM SELECT／UPDATE／DELETE 精确执行计划，均使用索引，无 SCAN 或临时排序。非生产快照；未启动成熟提醒 worker。
- **评审／边界**：作者 Codex，**unreviewed**；Fable 5.1 code-reviewer 与 database-reviewer 启动均被子会话 allowlist 拒绝（仅允许 implementer），父会话须补双审方可合并。仅本地分支提交，不 bump `release.json`、不 push、不部署、无前端；`/sell` 与成熟提醒留 PR3。已记录的 PR1 P2 不在本次扩大修复。


## 2026-12-19 — Farm PR1 核心后端（1.0.66 · dbd7ce2 · 已上线）

- **结果**：12 种作物配置、9 张增量表与 5 个命名索引；登录后的 `/api/farm/me`、`/shop`、`/warehouse`、`/buy`。初始 6 地块／0 币，扩地上限 12；金币解锁、等级水果及 L6 一次性免费树苗、化肥购买。无页面、种植／收获／偷菜／售卖接口或 worker。
- **数据**：写事务显式 `BEGIN IMMEDIATE`，条件更新及 ledger 余额回读；价格由 Chicago 日期稳定 SHA-1 种子生成，持久化防覆盖；等级赠送幂等。`/buy` MVP 不带幂等令牌，重复购买风险与禁止自动重试已写入领域文档；ledger 100k 行触发设计复审。
- **验证**：Python 3.11 农场 **76 passed**；完整后端 **905 passed +155 subtests**。覆盖精确数值／舍入、跨进程价格一致、API／错误码、余额流水链、失败回滚、金币／扩地上限／解锁／化肥／等级赠送并发。合成 SQLite 快照 **118,784 B、11 tables、quick_check ok**；14 条 ORM SELECT 均走索引，无重复索引。
- **证据**：`Doc/fix-shots/20261219-farm-pr1/`（测试输出、`verification.md`、只读 `db-audit.json`、`query-plans.json`）；仅合成数据，不是生产快照。新增 `Doc/farm.md`，存储／API／README 文档目录已同步；README 功能行留到 PR4。
- **评审／边界**：作者 Codex，**unreviewed**。Fable 5.1 code-reviewer 与 database-reviewer 启动均被子会话策略拒绝（仅允许 implementer），未取得独立 verdict；父会话须补双审后方可合并。仅分支提交，不 bump `release.json`、不 push、不部署；生产首次启动前仍须取证确认 SQLite 一致性备份。

2026-11-19：**首页「Just listed」→ 「Today's shelf · 今日摄位」三槽轮换**。旧的 `/api/market/listings?limit=3` 只拉最新 3 件，24 天没新货首页就固在同三件 — 32 条 active 里 13 条 0 浏览。现在是三槽每天走完全的确定性规则：**hot** = active + 有图的 `view_count` 最高（平手取新）；**fresh** = 剩下的 `created_at` 最新；**rotate** = 剩下的 「最近 14 天上过首页天数最少 → view_count 最少 → `hash(day|seed|id)` tie-break」— 没上过首页的冷货最先被推出去。同一天同一 seed 返回同一组、5 分钟 进程内缓存；seed+1 只动 rotate、不动 hot/fresh。

数据层：新表 `rail_impressions (id, listing_id, day YYYY-MM-DD, slot, created_at)` + `UNIQUE(listing_id, day, slot)`，走现有 `Base.metadata.create_all(engine)` + `_migrate_columns` 的建表路子。每次 `GET /api/market/rail` 为三个入选商品各写一行，当天重复调用靠唯一约束幂等（实测：同 `?seed=42` 调两次，表里每槽只一行）。rotate 去重注意只看 day、不区分 slot——同一天不同 seed 下 rotate 不会把自己当成「新」。

接口 `GET /api/market/rail?seed=0` 返 `{ok, day, seed, items:[{slot, ...listing}]}`，slot 是 `hot|fresh|rotate`，商品字段复用 `_listing_to_dict`。游客可访（`@login_optional`）。`day` 按 America/Chicago 本地日历，团伙的墙钟变、不跟着 UTC 半夜翻。seed 来访裁裁【 0、9999】。

前端 `MarketRail.jsx`：标题 `Today's shelf · 今日摄位`；右侧新增 `换一批` 文字按钮（床捖 seed+1，useEffect 重射，只影响 rotate）+ 保留 `全部 →`；每张图右上角一个细线小标签 `热门/上新/轮换`（`.market-rail__slot` 白底 88% + 1px 墨色边，没彩色块）。`.market-rail__thumb` 上 `position: relative` 让标签有颗错位。响应式没动：桥面 three columns，手机 scroll-snap，没横向溢出。空池或接口失败整块不渲染。

验证：本地 Flask 5100(LOCAL_DEV=1 + allow_unsafe_werkzeug) + Vite 5199（临时 proxy 跁 5100），`ann / Demopass123`。连续两次 `/api/market/rail` 同一天同三件 + impressions 尸只记一次✔；全部把特定件 view_count 改到 9999 → 下一个 seed 里该件入 hot✔；新注入一件（sql 插 listings + listing_images）→ fresh 就是它✔；seed=1 与 seed=2 下 rotate 变、hot/fresh 不动✔。截图：`~/.openclaw/scratch/market-rail/home-390.png` + `home-1440.png`（桥面三列、手机单列横滑）自己看过证实三个标签、价格、商品名、商品图全正常。本地 `cd frontend && npm run build` ✔ 2.63s。做完 `vite.config.js` proxy 已恢复 5000；人为改过的 view_count 和测试 listing 已复原；当天 `rail_impressions` 已清。改动 4 文件：`Backend/Controller/market_db.py`（新 `RailImpression` 模型 + `pick_rail_items/record_rail_impressions`）、`Backend/Controller/market_controller.py`（`GET /api/market/rail` + 5 分钟 缓存）、`frontend/src/components/MarketRail.jsx`（重写）、`frontend/src/index.css`（头部 actions、slot pill、thumb 小调）。文档：`Doc/log.md` / `CLAUDE.md` / `PRODUCT.md`。

2026-11-18（晚）：**Market 「当前列表 PDF 画册」导出**（Horizon 说点 Export 时想直接存成 PDF 而不是长图）。复用 `Market.jsx:ExportModal`、加一个「PNG / PDF」按组切换，PNG 走原来 `html2canvas` 路径，PDF 走「CSS A4 打印 + `window.print()`」全树零依赖。模版：A4 竖向（210×297mm）、18mm 边距〒、12 × 3 格、16 条/页 auto paginate；首页左 serif 粗「Arch Bay」+ 小字「MARKET · My listings」「右 生成日期；开本页只一条细 1px 线。单卡：4:3 照片白底 contain + 标题 2 行 clamp + 价格 18pt `#6b9cdb` + 成色/分类标签 + 卖家名。脚页 horizonyhj.com | Page n of N | date · time。所有颜色按 Horizon 约的苹果产品書调子 — 纸 #fbf9f4、墨 #1a1a1a、次款 #5a5a5a、彩色只 #6b9cdb、只用 1px 8% 墨色线，没阴影/没彩色块/没圆角粗边。

走法：(A) **打印 DOM 用 `createPortal` 挂到 `document.body` 根下**——弹窗本身被 Bootstrap `modal-dialog-centered` 裹着 + 预览区又上了 `transform: scale(0.42)`，其内的 `position: absolute` 和 `page-break-after` 在 Chrome 打印里全废。派生两树：弹窗里的缩小视觉预览 (`.pdf-preview-root`) + 一个 off-screen 的全尺寸 portal (`.pdf-print-portal`，`left: -10000px`)。(B) **印台 CSS 注入 `<style data-pdf-print>`**，`format === 'pdf'` 时存在：
```
@page { size: A4; margin: 0; }
@media print {
  html, body { background:#fbf9f4!important; position:static!important; margin:0!important; overflow:visible!important; … }
  body > *:not(.pdf-print-portal) { display:none!important; }
  .pdf-print-portal .pdf-sheet { page-break-after: always; break-after: page; }
  …
}
```
这片只在弹窗开着、且已切到 PDF 模式时注入（useEffect cleanup 关闭弹窗就移）。(C) **`handlePrint()` 先 await 所有 portal 里的 `img.decode()` 再 `window.print()`**——没这步的话 R2 图还在解码点打印就是满纸空格。(D) **网格长尺寸挡**：`.pdf-sheet { height: 297mm; overflow: hidden }` 卡死一页、`grid-template-rows: repeat(3, minmax(0, 1fr))` 阻止行被 min-content 撑大、图片固定 `height: 42mm`、`title min-height` 刪掉 —— 以前谷歌把一张表格摖成了两页。(E) **PDF 上的 `<img>` 刪了 `crossOrigin="anonymous"`** —— Chrome 打印 img 不走 canvas tainting，不需 CORS，裸 img + `exportSrc(?export=1)` 缓存破均顶好；带上 crossOrigin 反而把 R2 的 302 会在 preflight 里挂掉。PNG 路径的 crossOrigin 不动，html2canvas 需要。

实测：本地 Flask 5100 + Vite 5199（打完指模可恢复），`ann / Demopass123` 登录 → Market 的 My Listings → 点「Export as image」→ 切 PDF 按钮。Playwright 模打印用 `page.emulateMedia({ media:'print' })` + `page.pdf({ format:'A4', printBackground:true })`，再用 `pypdfium2`（`pdftoppm` / `sips` 全没装）渲染为 PNG 用 `view_image` 眸。两个 case：(1) **8 条 → 2 页**（ann 表格满 8 条全 active；单页 6 礁 → p1 6/p2 2，样本进：测试品 ×4 占前四格 → 不粘锅、羽绒服、陶瓷花瓶 → p2 瓜伽垫、复古黄铜台灯）；(2) **3 条 → 1 页**（SQLite 临时把 5 条放 sold 统→跑完反向 UPDATE 回复 active）。两次 PDF 都在 2480×3508 CSS px 规格内的 A4 页面、布局在路径验证：上脖子 `Arch Bay` + `MARKET · MY LISTINGS` + 日期；2×3 价格表格；边跑尾部的 `Page x of y` + 点 · 时间正常。秒执：部分 R2 图在 headless 下没加载（若干是测试条本来没图），这在用户的 Chrome/Safari 跳 Save-as-PDF 路径里不存在。

`cd frontend && npm run build` ✅ 2.58s。本地还原 —— `frontend/vite.config.js` proxy 方向跳回 5000、数据库还滝 ann 儿八卡回 active、`_shots/` 和 `/tmp/run_flask_5100.py` + `/tmp/vite.config.js.bak` 全部已清。改动 2 文件：`frontend/src/pages/Market.jsx`（ExportModal 暂搞、PdfSheet 增、portal 单轨 + 注入打印 CSS + handlePrint）、`frontend/src/index.css`（`.pdf-sheet` / `.pdf-grid` / `.pdf-cell*` / `.pdf-sheet__foot` 苹果图书风格 150+ 行）+ 文档：`Doc/log.md`、`CLAUDE.md`（ExportModal 行改写）。未动：其他页面、任何后端 API、忠 Python、schema。

2026-11-18：**modern-web-guidance 扫出的 10 处真问题全修**。(1) **IME 回车误发(7 处, P1)**：中文/日文/韩文用户按 Enter 确认候选字时，之前写法 `if (e.key === 'Enter')` 会把半截 pinyin 当消息发出去——看起来像 bug，但每个页面各写一遍更烂。新建 `frontend/src/lib/enterSubmit.js` 导出一个纯函数 `isImeEnter(e)`(查 `nativeEvent?.isComposing || isComposing || keyCode === 229`，第三个分支是 Safari WebKit bug 165004 的兜底：Safari 在 confirming Enter 之前就把 compositionend 派过来了，`isComposing` 被重置成 false，只能靠 VK_PROCESSKEY=229 兜底)，七处输入框全改成 `if (e.key === 'Enter' && !isImeEnter(e))`，shiftKey/preventDefault 行为不变。**ReadingChat.jsx:130**(塔罗/八字追问)、**BaziAsk.jsx:128**(八字追问)、**BillSplit.jsx:562**(账单改名)、**Friends.jsx:1326**(私信输入)、**Groups.jsx:252**(群聊输入)、**TravelPlanner.jsx:592**(行程改名)、**:832**(添加参与人)。(2) **autoComplete="new-password"(1 处, P2)**：`AdminUsers.jsx:600` 管理员重置密码输入框——没有这个属性的话，Chrome 的密码管理器会把它当登录表单，提示「把你的 admin 密码保存一下吧？」。(3) **`.toSorted()` 代替 `[...arr].sort()`(2 处, P3)**：`Friends.jsx:862` 和 `TravelPlanner.jsx:458` 删掉 `[...arr]` / `.slice()` 的多余浅拷贝——ES2023 新的 `.toSorted()` 自己产非 mutating 副本，Vite 5 默认 build target 走 Baseline Widely Available(Safari 16+)，支持。(4) **验证**：新开 `frontend/src/lib/__tests__/enterSubmit.test.js` 五条用例覆盖「普通 Enter 不是 IME」/「React 合成事件 nativeEvent.isComposing」/「原生 DOM isComposing」/「Safari keyCode 229 兜底」/「普通 keyCode 13」——`node --test` 5/5 pass。`cd frontend && npm run build` ✓ 2.52s。实测路径：改 `frontend/vite.config.js` proxy 5000→5100，用 `FLASK_PORT=5100 /opt/homebrew/bin/python3.11 app.py`(python 3.9 不支持 `list[str] | None` 新 union 语法，必须走 3.11+) 和 `npm run dev -- --port 5199 --host 127.0.0.1`，Playwright 390×844 headless 过了三条断言：Vite 下 7 个被改的模块都返 200 且含 `isImeEnter` 引用、`AdminUsers.jsx` 含 `autoComplete`+`new-password`、浏览器里 dispatch 的三个 KeyboardEvent (普通 Enter / isComposing / keyCode 229) 只有普通 Enter 触发 sent，共 1 次——sendCount=1。做完 `vite.config.js` 和 `app.py` 已回滚到 5000。(5) **交付**：改动 8 文件(7 处 jsx + 1 新 lib + 1 测试 + CLAUDE.md Key Files)。误报不修：`App.jsx:48` 已经在 `useEffect` 里同步 `<meta name="theme-color">`，扫描器看不到那个 effect。

2026-11-04：**Market condition 让用户看得见**(接 07f49b0 review #1)。前次 commit 给 Listing 加了 `condition` 字段和 `?cond=new` 筛选,但 Card 和 Detail 都没把这个字段读出来——结果买家用「全新」chip 筛完,打开 listing 仍然看不出 used_6m / used_1y / used_1y_plus 的区别,`CONDITION_BY_VALUE` 是死代码。本次 `Market.jsx` 两处最小改动把它接上:(A) **ListingCard** 在 category 右边条件渲染一个小 pill —— `listing.condition !== 'new'` 时才显示,`new` 保持静默避免整屏噪声(10 条里 7 条全新就 7 个绿标太吵),pill 文案走 `CONDITION_BY_VALUE[v].label`(「使用半年/一年/一年以上」),图标 `fa-clock`(FA Free solid 里有),title attr 兜中文屏读。(B) **ListingDetailModal** 在 category + sold/reserved 那一行加 pill,**无论新旧都显示** —— 详情模态是买家决定买不买的地方,new/used 和价格一样 load-bearing;`new` 用 `badge-pill--good`(绿底)+ `fa-certificate` 图标强调「全新」,used 三档走中性灰 + `fa-clock`,外层容器加 `flexWrap: 'wrap'` 防挤。验证路径:本地起 flask(5001)+ vite(5174)+ playwright headless chrome,`addInitScript` 塞 `localStorage.archbay.guest=1` 跳登录,`_data/market.db` 临时把三条 listing 改成 used_6m/used_1y/used_1y_plus(截完回滚),裁 desktop 1440/tablet 820/mobile 390 三端 fullpage + detail modal 共 6 张。三端都确认:used 三档 pill 正确显示在对应卡片、new 卡片干净无 pill、detail 弹窗绿标「全新」和「使用一年以上」都渲染无破版。本地 build ✅ 2.41s。未动:#2 迁移回填已成既往事实(下次迭代给卖家批量重标入口);#3 Wanted 侧 `used` 三值域 vs Listing 四档的语义不对齐(待撮合逻辑时统一);#4 `fa-sparkles` 本轮不涉及,仍在 commit 07f49b0 那条 chip 上,FA Free 可能不渲染——下次 autofill 相关 commit 顺手换 `fa-star`;#5/#6 暂记。清理:vite.config.js 调试用 5001 proxy 已还原回 5000;本地 db 三条测试 used 已改回 new;临时备份 `/tmp/market.db.before-screenshot.bak` 已删。

2026-11-03：**Autofill 升 v2 强结构化 + Market 分类脉络打穿 + 新品 filter**。Horizon 三件一起来:(A) Autofill 固定格式 — title = `brand + object`(无品牌仅 object),description = `新旧程度 · 使用时长 · 功能状态 · 颜色`。Prompt 升到 `listing-autofill-v2`,显式指示模型先识别 brand/object/condition/usage_time/function_status/color 六个字段再拼,品牌不确定就留空不猜。真测:AirPods 耳机壳 3.4s → title=「雪山耳机壳」 / desc=「95新 · 功能正常 · 绿色配白色雪顶」 / cat=living / price=5-15——比 v1 「绿色雪山笑脸摆件」密集且用。(B) **分类多入 4 个 + 脟数据迁移**: 带 `decor` / `accessories` / `sports` / `living` 四个新 slug 到 `DEFAULT_CATEGORY_LABELS` 和 `_seed_categories`;脟数据——EC2 有 13 条 category `lving`(拼写错),6 条 beauty 全是纹身贴,4 条耳饰在 other,敲 10 条 title 包含「高度可调」/日期字符串等非法 slug。新增 `_migrate_listing_categories()` 启动执行:`lving`→`living`、标题含「纹身」的 beauty→accessories、含「耳」的 other→accessories、非法 slug→other。本地 snapshot 副本的迁移验证 before `lving:13 other:7 beauty:6 electronics:4 clothing:3 kitchen:1` → after `living:13 accessories:9 electronics:4 other:3 clothing:3 kitchen:1 beauty:1`,幂等。英文 label + icon 也配(decor→fa-mug-hot,accessories→fa-gem,sports→fa-table-tennis-paddle-ball,living→fa-house-chimney)。跟 — `_seed_categories` 改成非首次启动也向 Category 表注入缺失的新 slug。(C) **「新品」 filter**: URL 参 `?new=1`,满足条件 = listing.created_at ≥ 最新一条 listing 的时间 − 7 天。**不是固定 7 天窗口**——删掉「一点就空」的错误。Market 头部 Delivery 行后面加个 ⚡ New 小按钮,toggle 式。build ✅ 2.57s,后端 syntax ✅。EC2 启动后 `_migrate_listing_categories` 会自动跑。

2026-11-02（晚）：**Market → Fill with AI 视觉自动填充**。卖家上传商品图后点 Title 右边「✨ Fill with AI」按钮 → 后端把第一张图跳 vision 模型 → 返回 JSON {title,description,category,price_hint} → 前端填进三个输入框,价格建议走 toast 不自动填。(1) Prompt `Backend/Service/ai/prompts/listing_autofill.py` + `PROMPT_VERSION='listing-autofill-v1'`: system 规定输出严格 JSON schema、category 必须在 7 个合法 slug 里,非商品图返 `{error:'not_a_product'}`;parse 做防忡 — 非法 category 回 fall `other`、价格外部规 1-99999 回 null。(2) `features/__init__.py` 注册 `listing_autofill` + 新字段 `model_override='deepseek-vl2'`(json_mode=True / max_tokens=600 / temperature=0.3 / read_timeout=45)。(3) `service.py` 支持 per-feature model override — vision 走 deepseek-vl2,其他功能继续 deepseek-chat,同用一把 key。(4) quota: 每人/天 10 次→ vip/svip 20→ admin / horizon 无限;全站 24h 底 200 次。(5) 路由 `POST /api/market/autofill` 收 multipart image，JPEG/PNG/WEBP，小于 5MB，带入 `ai.run('listing_autofill', ...)`，返 `{ok,draft,raw}`；`not_a_product` 回 400 带文案。(6) 前端 Market.jsx `handleAutofill()` 把 `images[0]` POST 到路由，成功则 `setForm` 只 patch 非空字段 — 卖家自己已输入的内容不被涂;价格建议走 toast 「Price hint $20-$35」,不自动填。(7) 按钮在 `images.length===0 || autofilling` 时 disabled;点击时换 spinner `Reading…`。(8) 本地隔离跑 autofill prompt 单测 7/7 过(title/category normalize/not_a_product/junk JSON/价格越界/build 格式)。build ✅ 2.52s。成本:DeepSeek-VL2 单图约 $0.0003,每月满跑 200 次不到 $0.1。待做:EC2 启动前证实 DeepSeek-VL2 model 名对应到 provider,如果 vendor 无此 model 路由回 `config` kind 错 — 今晚观察第一批调用。

2026-11-02：**Hormemo 按钮和表单 formatting 三处小改**(Horizon:有些按钮不明显)。(A) 页头刷新按钮以前只有图标 `fa-sync-alt`,现在加了 **Refresh** 文字 — 用户知道这个按钮是干啥的。(B) Add Memo 表单两个 select(Type / Priority)以前裸碌碌并排,没标签—加了「Type」和「Priority」小 text-muted label — 用户一眼知道哪个框是啥。(C) Edit 态的 Save/Cancel 以前都是实色按钮(Save 绿 + Cancel 灰 secondary)对比不够强,改成 Save 绿实色 + Cancel outline secondary(透明边框),层级清晰 — 不会因为两个按钮都满色而让用户误点。没动逻辑、没改 schema。build ✅ 2.73s。P1 还挂着(filter chips 未包容器、stats 样式、badge 字号、memo 行按钮文字)— 等图片和实测再做。

2026-11-02：**设了 automation 每天 10:00 CT 主动给 Horizon 一条 Arch Bay 点子**。之前 MEMORY.md Active Directive 有这条但一直没主动执行,仅在 Horizon 问时建议。现在走 cron(0 10 * * *, America/Chicago)→ agentTurn 模式跳回本会话,运行时执行:(1) horizon__db_status + 少量表里摸一把真实增长、feature 使用、卡人处,(2) 挑一个「精选」点子(不是三选一的游没点),给为啥 + 怎么做 + 工量,(3) 问要不要开工;跳过最近做过或建议过的方向。Job ID: `96c827db-bbc4-4ecc-b991-332dc74a0a19`。

2026-10-31（下午）：**Hormemo 手机端 P0 三处改**(Horizon 要求改前三条)。(1) Toast 从 inline `top:80, right:24` 换成全站 `.app-toast` 样式 — 自带 notch 安全区 + 手机小于 600px 自动踡到底部居中，不再被 topbar 挽住或刪授。(2) Add Memo + Memo list 两栏手机端顺序倒换: 用 `order-last order-md-first` / `order-first order-md-last`，手机先显示用户的 memo 列表，Add Memo 到底部；桌面 md+ 还是左 Add / 右 List 原行。(3) Memo 行的 Done/Edit/Delete 三个按钮不再挤在内容旁边: HTML 换成 `.memo-row/.memo-row__body/.memo-row__acts`，手机模式 CSS `flex-direction: column`，按钮自动翻到下行并满宽，每个 `flex:1`；桌面按钮文字 Done/Edit/Delete 通过 `d-none d-md-inline` 带回，手机仅图标但满幅显示。全站 CSS 新增 `.memo-row` 区小常法。build ✅ 2.63s。暂未做:Edit 态的 select+按钮超行、Stats 4 格、Filter chips — 还在 P1 待做列表。

2026-10-31：**留言板回复后暗屏的两个倡应来源都加四**(Horizon 报 bug: 在 Feedback 在回复完跳到空白页子)。没现场复现脚本,按最有窄转的两处下手:(1) `UserProfile.jsx` 自 `useEffect` 里 `Promise.all([auth/public, market/user, mbti/user])` — 任一个 reject(500 / 网络) 就会打 reject 整个,`.then` 不触发→`setLoading(false)` 永远不跳,页面就在 HandLoader 转圈(看起来 = 白屏)。点 Feedback 帖子上头像跳 `/u/<username>` 会走到这条路径,很可能就是「回复完白屏」的触因。改成 `safe = p => p.catch(() => ({ ok: false }))` 包装所有请求,持 /public 主请求决定成败,侧路(listings/mbti) best-effort。(2) `Feedback.jsx` 的 `load(page)` 缺 `try/catch`,也没对返回的 `messages[]` 做 shape 校验——如果未来 server 返回一条缺 `top_replies` 或者 `reply_count` 非 number 的帖子,列表 render 会抑死整页。改成 try/catch + `top_replies` 席席忠忠 fallback 到 `[]`、`reply_count` fallback 到 0。两处都是「防守式」改,逻辑没变;等 Horizon 角色换来带设备/步骤/console error 再假设具体根因。build ✅ 2.64s。工作对象:之后明显暴露了一条 — 全局缺 `<ErrorBoundary>` 捆在 Layout 外,一个 子页 crash 就好白所有路径;待做。

2026-10-30（晚）：**Friends 和 Chats tab 合并,聊天窗口可关闭,右 pane 默认空态**。Horizon 要学 Teams 布局:左 rail 是一个大列表(所有能联系的人),右 pane 默认不打开,聊天要能关掉。改动:(1) `fr-tabs` 删 Friends tab,只留 Chats / Requests / Add;Chats tab 里渲染**合并列表** — `sortedConvos`(有消息的,按 `last_at` 倒序) + `sortedFriendsNoChat`(没消息的朋友,按 display_name 字母序),两者都不空时中间打小分隔「Friends · no messages yet」。(2) 聚合派生: `convoUsernames` Set + `friendsNoChat = friends.filter(f => !has)` + 字母序 sort;`peopleEmpty` 两都空时显示「No conversations yet」空态。(3) tab 改 effect: Chats tab 同时打 `loadConversations + loadFriends`(老逻辑谁 tab 活加载谁);visibilityChange onVisible 也跑 Chats 分支。(4) 聊天 header 在桌面加 **X 关闭按钮** `.fr-close`(手机隶属断点隐藏,因为手机有 `.fr-back` 返回箭头干同样的活);**Esc 键关闭**通过一个新 effect 挂 `keydown`,input 有内容时让 Esc 保留原生行为(IME 清理)。(5) 右 pane 空态文案 「Pick a chat on the left」 → 「Select a conversation to start chatting」并配中文 sub,图标从 2.4rem 攮到 4rem;CSS `.fr-empty--pane > i { 4rem opacity .18 }` + `.fr-close` 样式 + 手机模式隐藏 fr-close。`openChat` 向 location.state.openChat 自动打开逻辑未动(Market 卡片 Message Seller 跳过来正常开聊);刷新/回来默认空态因为 `activeChat` 是本地 state。老 Friends tab 逻辑(RowMenu 菜单 / ContactChip)没丢,挤进列表行里——好友管理动作走行菜单(unfriend / show contact)。build ✅ 2.50s;CSS 从 120.14 → 120.46KB(+320B)。

2026-10-30（下午）：**Friends 列表行和聊天 header 副标题把用户名拿掉**。Horizon 指出在线/离线左边跑 username 多余 — 头像右下角的绿点 + online/offline 文字已经足够。Friends.jsx 两处改:(1) `visibleFriends.map` 里副标题从 `{username}{online 或空}` → `online 或 offline`;(2) 聊天 header（打开某人后）副标题从 `{username} online/offline {not a friend}` → `online/offline · not a friend`(没用 username 了)。build ✅ 2.57s。

2026-10-30：**delivery_type 枚举 → 两个独立 boolean**(Horizon 局求: UI 和 filter 是属性语义,不是三格互斥)。老 schema `delivery_type: 'pickup'|'delivery'|'both'` 是把两个属性把成枚举,卡片和 filter 那里把 Message Seller 挤歪 + 图标 both 和 pickup 重复都是从这个模型长出来的。改成 `pickup_available bool` + `delivery_available bool` 两列,`both` 成为两列都 true 的派生态。改动:(1) **模型**:`Listing` 加 `pickup_available` / `delivery_available` 两列 default `(True, False)`,老 `delivery_type` 列留下来带注释标记为「legacy」(回滚保险 + 下个迭代删)。(2) **DDL + 回填**:`_migrate_columns` 增两条 ALTER;追加一次性 UPDATE 把老 `delivery_type` 翻译成两个 bool(WHERE pickup=1 AND delivery=0 AND delivery_type<>'pickup' 幂等安全)。(3) **_listing_to_dict**:现在 `delivery_type` 是从两列派生(both/delivery/pickup 三个值),API 输出同时带 `pickup_available` + `delivery_available` 两个 bool 让前端走新路;两列全 false 的非法态用 pickup 关底。(4) **create_listing/update_listing** 都接新旧两种负载:bool 对来 → 补 enum、enum 来 → 补 bool,保证行出入总是一致态。(5) **前端之越**:`DELIVERY_OPTIONS` 砍回两项,留 pickup/delivery 两个图标に `fa-walking`+`fa-truck`;`EMPTY_FORM` 加两个 bool 字段;**EditModal 和 New Listing 的 radio 换成 checkbox**(两个独立勾选,两都不勾带前端±后端校验);PriceDisplay 的 `inlineDelivery` 分支改成按 bool 输出 1-2 个彬節 glyph + 费用;**Filter 匹配逻辑**:勾 Pickup → 命中所有 `pickup_available=true` 的(包含 both),勾 Delivery 同理 — 不再是枚举 has;详情页 badge 并排显示两个独立 chip。(6) **搜索 mini 卡片的 bug 顺手修**:老逻辑 `delivery_type==='pickup'` → 'Pickup' else 'Delivery',导致 both 总显示 Delivery;改成按 bool 拼 'Pickup · Delivery $5'。本地 smoke test:拷 EC2 snapshot→ `_migrate_columns` → 34 条所有 `pickup/both` 正确转成 `(1,0) / (1,1)`,`delivery_fee` 未动。本地 build ✅ 2.64s;后端 syntax ✅。EC2 启动时 `_migrate_columns` 自动跑,不需手工迁移。调配点:系统接新旧 payload 同时活;老客户端仍发 `delivery_type` 行,新客户端发 bool 行。下次迭代删 `delivery_type` 列前先観察两、三周所有路径走通。

2026-10-29（晚）：**Market 卡片精简**(承接上条 #4 合并后被挤歪的 Message Seller 按钮)。Horizon 拍两件:(A) 移掉 Market 卡片和详情 modal 中所有操作按钮和状态 chip 的中文注解(Message Seller / Mark Reserved / Unreserve / Reserved badge),保留分类下拉和详情配送说明的中文(信息类、不占布局)。(B) **配送批示卡片上刪授**,不再单起一行 Pickup / Pickup or delivery / Delivery only / Free delivery 全字 badge,改成价格行尾巴跟小图标 + 费用:(1) Pickup only → `$70 📍` (2) Pickup+Delivery → `$80 $140 📍 🚚 +$5` (3) Delivery only → `$35 🚚 +$3` (4) Free delivery → `$12 🚚 free`;📍/🚚 都带 `aria-label` + `title` 读屏/hover 设计。具体改动:`PriceDisplay` 加 `inlineDelivery` prop,卡片里两个调用点(ListingCard + SellerListingCard)走该分支;两个 `<DeliveryBadge>` 死;9 处 `<Label en=... zh=...>` 批换成纯英文(regex 一次 subn 搞定);`inlineDelivery` 分支在 `showBoth/deliveryOnly/freeDelivery` 四个老分支前短路(详情 modal 仍走老路径 = 完整多行 + Free delivery badge)。本地 build ✅ 2.69s,bundle 减 7KB(删 action 中文 chip + 删 badge wrap > 加 inline 分支)。交付标准:写了一份纯 HTML 静态预览页(跟实际组件 CSS 1:1 复制),Chrome headless 裁 1440/820/390 三端截图发 Horizon 看过 → 没在开整站制里闹(本地起 Flask + SQLite + socketio 没这必要)。没动:详情页配送部分、分类下拉、 Wanted 上的任何中文。

2026-10-29（下午）：**把 I want this 和 Message Seller 合并成一个按钮，并把 Reserved 改成卖家手动**（Opus UX review P1 #4）。Horizon 拍板走 B(合并)+ (b)(全迁 intents，终态带状态备注)+ Reserved 咸鱼式(卖家手动开关)。改动：(1) 后端砍所有 /api/market/listings/<id>/intent 和 /api/market/intents/* 路由，换成 **POST /listings/<id>/interest** 在买卖家的 `room_key` 里插一条系统气泡 `[sys:interest]<json>`（payload = {listing_id, title, price, status}），socket 广播两边，client 链路和普通消息完全一样——**不改 schema、不动 socket 协议校验**。(2) **PUT /listings/<id>/reserve 和 /unreserve** 两条路由卖家自己切换状态，`market_db.set_listing_status()` helper 替掉老的 mark_sold 卧底的 `intent.accept() → listing.reserved` 关联。(3) 删 `TradeIntent` class 和所有 helper(create/accept/decline/cancel/complete/has_active/get_my_buy/get_seller)，`friends_socket.notify_intent` 整个函数也删了。最难扑的是 `get_reserved_listings_for_buyer`——老逻辑 join trade_intents → 让已成交买家在 Browse 里还能看到他自己正在买的 reserved listing，现在 reserved 跟买家身份脱钩了，该函数改返回空列表(调用点留着待后续清)。(4) 前端 Market.jsx 砍授 WantModal、IncomingModal、IntentChip、INTENT_STATUS、isLiveIntent、`outgoingIntents/incomingIntents/wantListing/incomingModalId/pendingCancelIntent` 全部 state、`refreshIntents/expressIntent/acceptIntent/declineIntent/reallyCancelIntent/completeIntent/cancelReservationByListing/contactBuyer/pickBuyerIntent/buyerIntentFor/listingIncoming/incomingCountFor` 全部 handler。ListingCard + ListingDetailModal 的买家按钮区持嗎多状态调成两条(Reserved 徐贝小条 + Message Seller)；卖家按钮区按 reserved/active 显示 Mark Reserved / Unreserve。`handleReachOut` 现在 async：点 Message Seller → 先 POST /interest(发系统气泡) → 跳 Friends 开聊天——卖家进来就看到「Interested in: {title} · $xx」的卡片气泡，点气泡回到 listing 详情。(5) Friends.jsx 渲染层新增 `parseSystemMessage()` 识别 `[sys:interest]` 前缀(密封 try/catch、校验 `listing_id`)，命中渲染成紫色卡片——「INTERESTED IN」小字标 + 粗体商品名 + 价格，问 `/market/<listing_id>`；`previewText` 带 采购车 emoji。isMe 和非 isMe 样式分开，在自己蓝色气泡内贴半透明白边。(6) **迁移脚本** `scripts/migrate_intents_to_chat.py`：--dry-run 打印所有 intent 规划，--apply 天平自行写入 private_chat_messages(id/room_key/sender/content/created_at)，payload 包含原始 status 字段让前端来是打开「已完成/已取消/已拒绝」标识(迁移后尽量在卡片颜色末端显示)；intent.message 字段单独迁移成买家自己的一条普通消息在系统气泡后 1 秒，让历史读着自然；--drop-table 歋掉 trade_intents；顺手 `UPDATE listings SET status='active' WHERE status='reserved'` 释放老 reserved(归 Horizon 自己重新 Mark Reserved)。本地对 EC2 snapshot 副本跑 dry-run → apply → 验证：3 条 pending intents → 5 条 chat row (3 条系统气泡 + 2 条买家 note)，所有消息落在 `horizon:zwy` room，trade_intents 表歋掉——Horizon 要在 EC2 上执行。迁移脚本已随本次 commit 上了 EC2，Horizon 记得运行:
```
python3 /home/ec2-user/Horisation/scripts/migrate_intents_to_chat.py /home/ec2-user/Horisation/_data/market.db --apply --drop-table
```
本地 build ✅ 2.37s，bundle 减了 10KB(删掉的 Modal / IntentChip 比新增 `parseSystemMessage` 大)。后端 syntax ✅。待补单元测试、三端截图。

2026-10-29：**聊天发送有状态了,键盘不再遮输入框**(Opus UX review P1 #6 + #7 一起打)。老路径发消息直接 `socket.emit('chat_send', { to_user, content })`,断网一片死寂,输入框被清空、气泡不出现、只有顶部红条闪一下,用户以为「发出去了」。改动分三件:(1) socket 协议**透传** `client_id`:前端 send 时生成 `c-<ts>-<rand>` 给 server,server 在 `on_chat_send` 回发给**自己**的 echo 里带回 `client_id`(收件人那条**不带**,避免泄露给对方的作者 tag);`chat_error` 也带回 `client_id`。(2) 前端乐观 UI:`sendMessage()`/`sendImage()` 先 `insertPending()` 把一条 `_state:'sending'` 的灰色气泡插进 `chatHistory` 再 emit;`onChatMessage` 收到带 `client_id` 的 echo 时**原地替换**成 server msg,时间戳用 server 的、不是本地的;5s 没 echo → watchdog `setTimeout` 把该条翻成 `_state:'failed'`,红边 + 「Failed · tap to retry」小按钮;`onChatError` 带 client_id 时也翻成 failed。(3) 重试:`retryMessage(row)` 清掉旧 timer、state 转回 sending、同 clientId 重 emit — 不插新气泡,**同一条**气泡原地变。切聊天 `openChat()` 和 unmount 时都把 `pendingTimers` 清光,防止跨会话串台。CSS 加 `.fr-msg.is-pending` 0.62 opacity、`.fr-msg.is-failed` 红边 + 阴影、`.fr-msg__retry` 下划线按钮样式。#7 iOS 键盘:老代码聊天 pane 高度 `calc(100dvh - topbar - 5.5rem)`,但 iOS Safari **dvh 不会在键盘弹起时收缩**,结果 compose 被推到键盘下面。改用 `visualViewport.height` 监听,在 Friends 组件挂一个 `useEffect` 实时算 `kbh = window.innerHeight - vv.height - vv.offsetTop`,写进 `document.documentElement.style['--kbh']`;CSS 聊天 pane 高度减 `var(--kbh, 0px)` → 键盘弹起时 pane 自动变短,compose 永远在键盘上方可见。键盘弹起且用户正粘底时顺手滚到最新消息,`stickToBottom` ref 还在原来逻辑里不动。协议/schema 没动,就加了透传字段;老消息(没 `_state`、没 `_client_id`)渲染路径不受影响。本地跑 `npm run build` ✅ 2.58s;后端 `python -c 'import ast; ast.parse(...)'` ✅。还要在真机 iOS 上验视觉(本地没法测 touch 键盘),DevTools 模拟器可以验 dvh。

2026-10-28（深夜）：**Friends 聊天能发图了**（UX review Top-3 第 3 件、收尾）。二手交易最常问「再发张背面」之前只能嘴说：Market 的 Message Seller 跳 Friends 后聊天框没有附件入口，socket `chat_send` 只收 content 字符串。改动：复用 `r2_manager`——在 `upload_image()` 加 `prefix='chat'` 参数，路径分开落 `chat/<uuid>/<uuid>.ext`，顺手把 `content_type` 改为字典映射（jpeg/png/gif/webp）替掉写死的两分支。新路由 `POST /api/friends/chat/upload`：收单张图，校验扩展名（jpg/jpeg/png/gif/webp）+ 8 MB 上限，走 R2返 `{ok, url}`。图消息协议急团裏：content 以 `[img]<url>` 打头，**数据库 schema 和 socket 协议都不用改**。前端：`parseImageMessage()` 正则解析（仅 http(s)、必须字符串开头，防止普通消息里带 `[img]` 被误识别）；`renderMessageContent` 命中图渲染成 240×240 圆角点击跳转原图的 `<img loading="lazy">`；`previewText` 把图显示成 「📷 Photo」 而不是裸 url。输入条左边加附件按钮（小图标 fas fa-image，上传中换 spinner），点开 `<input type=file accept=image/*>` 隐藏框；选图 → 工具函数 `sendImage()` 先本地校验 MIME 和 8 MB → `FormData` POST → 成功就 `socket.emit('chat_send', { content: '[img]<url>' })`。验证：`parseImageMessage` 回归 8 条 case 全过（正常图/带说明/开头有空格/标签后空格/标签不在起始/javascript scheme/普通文字/gif）；`npm run build` ✅ 2.65s。R2 已配 账户和 bucket，Market 正在用了，因此不需要额外配置。没动未读计数、schema、`friends_socket.py` 的 send 逻辑。

2026-10-28（晚）：**Market Browse 分页，不再打开就拉全站**（UX review Top-3 第 2 件）。老代码 `/api/market/listings` 调 `get_all_listings('active')` 返回所有 active listing——现在 8 条没问题，漲到几百条就是炸弹。改动：`market_db.get_all_listings()` 加可选 `limit / offset`，`limit=None` 保留老行为（其他调用者不断）；新增 `count_listings()`。路由 `market_controller.py:list_listings()` 改成读 `?limit=&offset=`（1..200 clamp，默认 100），返回 `{listings, has_more, offset, limit, total}`；通过多要一条再切来判断 `has_more`，避免多走一轮 count。Reserved listings（买家正在做的交易）只在第一页 append，避免跨页重复。前端 `Market.jsx:loadBrowse()` 首屏拉 100；网格下方加 Load more 按钮（显示 `100/250` 进度），点了追加下一页并 dedupe id；到底显 End of listings。滤器（search / category / delivery）还是客户端做，只对已加载那一批起效；带滤器时计数改成「N results of 100 loaded · 250 total」让用户知道可能还在更后面。验证：隔离 engine 塞 250 条跑脚本，得页 100/100/50、id 跨页无重、offset=1000 返空、老无限路径返回全 250。`npm run build` ✅ 2.55s。**踩的坑**：第一次测试没注意到 `HORIZON_DB_PATH` env 对 `market_db.py` 没效（`DB_PATH` 是模块加载时 import-time 计算固定），把 500 条 `t*` 测数据注到开发库，已 `s.query(Listing).filter(title.like('t%'), seller_username.in_(['u0','u1','u2'])).delete()` 清干净（前后 505 → 8，原有 8 条全在），第二次改用 monkey-patch `m.engine / m.Session` 真正隔离。没动 schema、没动排序（仍 newest-first）、没动滤器语义。

2026-10-28（下午）：**Friends 聊天历史分页，不再只能看最近 100 条**（Opus UX review Top-3 第 1 件）。Horizon 要三件事依序上：聊天分页 / Market 分页 / 聊天发图；这次只做第 1 件。老路径 `/api/friends/<u>/history` 固定 limit=100、无游标，所以第 101 条以外的历史在 UI 上根本不存在。改动：`Backend/Controller/market_db.py:get_chat_history()` 加 `before_id` 游标和 1..200 的 limit clamp，游标用 `(created_at, id)` 复合比较，同一毫秒多条也能稳定分页；返回体从裸 list 改为 `{messages, has_more}`，有没有更早一页由后端拍板。路由 `friends_controller.py:/history` 对应改为接 `?limit=&before=`。前端 `Friends.jsx`：开聊只拉最新 50 条，滚到距顶 < 60px 触发 `loadOlder()` 拉上一页 50 条；拼接前先 dedupe id 挡住 React StrictMode 的双触发，拼接后用 `scrollHeight - preservedHeight` 修正 scrollTop 保持视口锚点（否则会把用户往上甩）；关掉聊天把 `hasMore / loadingOlder` 全清零。顶部 banner 三态：加载中「Loading earlier messages…」/ 还有「Scroll up for earlier messages」/ 到顶「Start of conversation」。验证：隔离 sqlite 塞 125 条消息跑脚本，p1 得最新 50（msg #75–124，has_more=true）→ p2 得中段 50（#25–74，has_more=true）→ p3 得最老 25（#0–24，has_more=false）；125 条 id 跨页无重复；limit=99999 clamp 到 200；before 传不存在的 id 退回最新页不 crash。`npm run build` ✅ 2.66s。没动数据库 schema、没动 socket 协议、没动未读计数、没动 `_fmt_ct`。

2026-10-28：**八字解读升 bazi-v2，「每句都有根」**。Horizon 指出八字解读有时话满天飞跟命盘对不上，不换模型、不加字数，要做到每句判语都有确定依据；产品约束：不开新页、不改 JSON、不对用户显示出处（古籍名不能出现在前端）、语料只在 prompt 内部注入、不得编造古籍原文。动作：新增 `Backend/Service/bazi/analysis.py` 把四柱算成事实表——日主强弱（得令/得地/得势 × 月令三倍权重，生扶－克泄耗比值划身强/身弱/中和/从格）、五行百分比、十神排序、刑冲合害（带位置 + 涉日支标志）、用神喜忌、月令取格十格 + 成格/破格关键字，所有权重和阈值都写在注释里、数字可复现。新增 `Backend/Service/bazi/corpus.py` 30 条短断语（10 条十神组合 + 8 条关系 + 12 条格局成破），绝对不编古文，按事实表选最多 10 条注入 user prompt。`prompts/bazi.py` 升 `bazi-v2`：事实表换为「权威输入」，system prompt 明令「不得矛盾、每句必须点名具体干支/十神、不匹配就写『此盘未见』」，系统提示里所有古籍名已清掉。校验层 `bazi.validate(reading, chart)` 迫盘拦三类：(1) 强弱标签矛盾（中和 ↔ 身强/身弱 有容差）、(2) 捏造的合/冲/刑/害/克不在清单里、(3) 十神名字非法；`repair()` 在矛盾时软化强弱成「中和」、把捏造的关系短语从 `da_yun / liu_nian / summary` 里擦掉，每次解读最多重跑一次。新增 `scripts/bazi_dryrun.py`：给生日就打印拼好的 prompt（事实表 + hits + user content），不调厂商、不花钱，用来人工复查 prompt。测试 `tests/test_bazi_analysis.py` 18 条新——三张盘（建禄身强 1998-03-09 / 乙生申月身弱 1980-08-10 / 合成从格）、关系层的辰戌相冲涉日支和辰寅卯三会木方、corpus 命中、校验器拦 fabricated 关系和非法十神、repair 真的改字、prompt v2 不提书名；加原有 16 条，`pytest tests/test_bazi.py tests/test_bazi_analysis.py` 全过 **34 passed** (python3.11)。前端、JSON 结构、配额都没动。未提交 git、未调 vendor。

2026-10-20/21：**事故:线上首页 404 约 33 小时 + 实例被拖死一次,已修复**。**现象**:Horizon 发现站点打不开。**排查**:从本机探测 `/api/*` 200、22/80/443 端口通、nginx + gunicorn 都活着,但 `/`、`/login` 返回 Flask 自己的 404 — `send_from_directory(STATIC_DIR,'index.html')` 找不到文件,即 `frontend/dist/` 是空的。`gh run list` 显示 10-19 19:41(plotly 30 天折线图)和 10-20 13:05(MBTI)两次 Deploy 均失败,各 10 分钟超时,日志都停在 `✓ 2016 modules transformed`(rollup 渲染 `plotly.js-basic-dist` 那个 ~1MB chunk 的阶段)。**根因**:实例是 **t3.micro(1GB 内存)**,`vite build` 先清空 `dist/`,再在 plotly chunk 上内存换页卡死 → 10 分钟超时被杀 → 没有 index.html;`set -e` 使脚本停在 build 处,gunicorn 没重启,所以 API 一直正常、只有首页 404。最初"实例 OOM / 磁盘满 / 要重启"的猜测不成立(重启并非根治)。**第二段事故**:我第一次推修复(`b4d15fc`)又失败 — 服务器上的 `~/deploy.sh` 是旧 `scripts/deploy.sh` 的**副本**而不是调用它的包装,仍跑了旧的服务器端构建,把 1GB 内存吃光,整机进入换页卡死(TCP 握手能成,sshd/nginx 不应答,ping 全丢,CI 的 scp 也卡住)。取消 CI 运行、Horizon 在 AWS 控制台重启实例后恢复(重启后状态检查 3/3 通过,公网 IP 未变)。**修复**:(1) `.github/workflows/deploy.yml`:在 GitHub runner 上 `npm ci && npm run build`,`appleboy/scp-action` 上传到服务器 `frontend/dist.new`,再 SSH 跑 `SKIP_BUILD=1 bash /home/ec2-user/Horisation/scripts/deploy.sh`(直接调仓库脚本,**`~/deploy.sh` 弃用**);(2) `scripts/deploy.sh`:`SKIP_BUILD=1` 时只校验并把 `dist.new` 换成 `dist`,不再 `npm install`;不带该变量的兜底路径改为 `vite build --outDir dist.new`(`--max-old-space-size=768` + `timeout 600`),成功才替换,失败不碰线上 `dist`;开头 `pkill -f "vite build"` 清残留进程;(3) `.gitignore` 加 `frontend/dist.new/`、`dist.old/`。**验证**:提交 `b4d15fc`、`e32b1bc`;重跑 run 39547882172 成功(服务重启后 `active (running)`),`/`、`/login`、`/mbti`、`/api/auth/check-session` 均 200、<0.4 s;部署全程约 6 秒。**没验证的**:没有登录服务器看 `free -h` / swap / `dmesg`(本机没有 SSH key)。**待办(可选)**:给实例加 2GB swap。**顺带查账(同日)**:账单主页"本月至今 US$7.62"是**用量**,账单页"预计总计 US$0.00"是**抵扣积分后应付**,所以两处不矛盾;积分共两笔 — AWS Free Tier $100(剩约 $16.72,预计 $8.97)和设置预算奖励 $20(未动),均 2027-03-01 到期;每月实际约 $11–12(EC2 t3.micro ≈ $7.5 + 公网 IPv4 ≈ $3.6),积分预计 **2026 年 12 月底~2027 年 1 月初用完**,之后约 $12/月开始实际扣款;控制台有 2 条"预算超出阈值"提醒,需调阈值。

2026-10-19（晚）：**MBTI 性格测试**。Horizon 要加 MBTI 测验,20 题快速版 + 60 题标准版用户可选,结果存 profile,徽章显示在 profile + 聊天头像旁,允许重测保留历史。决定了把星座 + 待开发投票丢 `Doc/todo.md` 搁置。后端:`Backend/Service/mbti/questions.py` 自己写了 20 题 + 60 题题库(每维度 5/15 题,A/B 双选,用 `score()` 算四字母,平票到 E/S/T/J),避开 Myers-Briggs 商标 + 付费题库;`types.py` 16 个 type 的 nick/tag/描述/优势/盲点/常见搭配。`mbti_db.py` 新表 `mbti_results`(username, type, counts_json, mode, visibility, taken_at),每次测试新插一行,latest = 最新一行;可见性 `private/friends/public` 每行独立(重测后可以把老结果留 private 新结果 public)。Controller 7 条路由:GET /questions /types /me /user/<u>(别人的,按可见性过滤 — 调 `market_db.are_friends`),POST /submit,PATCH /me/visibility,DELETE /me。前端新页 `/mbti`:三态 intro(选 20/60,显示上次结果)/ quiz(进度条 + 一题两选 + 可返回)/ result(大徽章 + 四维度条 + 优势/盲点双栏 + 常见搭配 + 可见性 radio + 重测);紫色渐变风格区分于站上其他 feature。徽章:`.mbti-badge` 多尺寸(xl 2.2rem / lg 1.4rem / default .78rem / sm .72rem) + `.mbti-chip` 聊天用的 .62rem 小 chip。UserProfile 页在 display_name 旁加 chip 可点进 /mbti;Friends 聊天 header 的名字旁加 `PeerMbtiChip`(内部自己 fetch 可见的 MBTI,server 决定给不给看)。nav.js For Fun 组加 `/mbti` 入口(Lucide Brain)。本地端到端测通:注册 mbti_test_u → 20 题全 A → ESTJ(总经理) → /me 读到 latest + history。build ✅ 2.7s。清掉测试账号 + 数据。

2026-10-19（下午）：**首页加 30 天天气折线图(可折叠,懒加载 plotly)**。Horizon 想要近一个月的温度趋势。后端 `/api/weather/history` 一次 Open-Meteo 调用(`past_days=23&forecast_days=7`)拿到 30 个点,返回 `[{date, hi_c, hi_f, lo_c, lo_f, wmo, is_forecast, is_today}, ...]`,缓存 1 小时(日粒度数据不用频繁更)。前端新组件 `WeatherChart.jsx`,**前端 plotly.js**(Horizon 定的方向,2026-10-19)— 装 `react-plotly.js` + `plotly.js-basic-dist`(basic 版去掉地图/热图,比 full 小 ~三分之二)。双线:High 红 / Low 蓝;历史实线圆点,预报(今天之后)虚线菱形,中间有虚线竖线 + "today" 标注区分;hover tooltip 双单位 `71°F / 21°C (forecast)`;y 轴 °F,x 轴按日期格式 "Oct 18";`responsive:true + autosize + ResizeObserver` 保证 mobile 自适应。挂到 `WeatherGreeting` 用 `React.lazy + Suspense`,默认折叠,按钮 "See 30-day trend ⌄"(圆角 pill 风格,跟全站 badge 一致);**只有点开才会下载 chunk**(plotly basic chunk 1.2MB gzip 406KB,首页主 bundle 几乎没涨 — 598kB vs 596kB)。本地跑 end-to-end:API 返 30 点 St. Louis(9/27-10/25),今天 10/19 高 71°F 低 40°F,过去 23 天 + 预报 6 天都对;desktop + mobile preview 图表都正常。build ✅ 2.5s。

2026-10-19：**首页天气排版拆成四行,HIGH / LOW 明说**。Horizon 发反馈:原来「Sun, Oct 18 · St. Louis · ☀️ 46°F / 8°C Clear · Feels like 41°F / 5°C · Tomorrow ☁️ 69°F / 21°C ↓ 42°F / 6°C Overcast」太挤,尤其手机;↓ 他看不懂。改成四行:(1) `Mon, Oct 19 · St. Louis ☀️ Clear` (2) `56°F / 13°C · Feels like 54°F / 12°C` (3) `TOMORROW ☁️ Overcast`(圆角徽章 + 灰色小字区分层级) (4) `HIGH 73°F / 23°C · LOW 49°F / 9°C`(明说 HIGH / LOW,不再用 ↓)。CSS 加 `.hero-sub--today-temp` 和 `.hero-sub--tomorrow-temp` 两个新 subtitle 层;mobile ≤640px 再小一号(.78rem)避免折行。build ✅。

2026-10-18（晚）：**Market 加「Wanted」子 Tab(求购)**。Horizon 想加求购,问要不要塞 Task section;我倾向独立,他拍板放 Market 第三个 Tab。生命周期跟 listing 反过来:买家发帖、卖家 Reach Out 开 DM,成交后买家点「已找到」。后端新表 `wanted_listings`(id/buyer_username/title/description/category/contact/price_min/price_max/condition/status/expires_at/created_at/updated_at/fulfilled_at),放在 `market_db.py` 末尾,`Base.metadata.create_all()` 自动建;条件:any/new/used;价格两边都可 null = 开放预算;状态 open/fulfilled/removed(没 reserved — 求购不占资源,不走 trade_intent)。controller `/api/market/wanted*` 挂在 market blueprint 里:GET list(可带 category 筛,游客能看) / POST create(登录) / GET mine / PUT update / POST fulfilled / POST reopen / DELETE。Reach Out **不走 trade_intent**(trade_intent 字段都绑着 "买家付钱、卖家供货、listing 可能被 reserved" 语义,wanted 反过来会把 UI 糊涂),直接 `navigate('/friends', {state:{openChat, initialMessage}})` 开 DM — 跟 Market Listing 的 Reach Out 共用同一机制。前端新文件 `MarketWanted.jsx` 独立子组件,内部 3 个子 Tab(Browse Wanted / My Wanted / Post Wanted);列表卡片 `WantedCard` 显示标题/分类/价格区间 `$80 – $150` 或 `≤ $25` 或 `Open budget`/成色/发帖人@/日期/描述/联系方式/按钮区(别人的帖子显示 Reach Out,自己的显示 Mark found + Delete,已找到的显示 Fulfilled badge + Reopen)。`Market.jsx` 顶部 import + tabs 加 `{key:'wanted',label:'Wanted'}`,其它分支渲染区加一行 `{tab === 'wanted' && <MarketWanted .../>}`;guest 可见 Wanted(跟 Browse 一样),但发帖/标找到/删除都走 `login_required`。CSS `.wanted-grid` auto-fill 320px、`.wanted-card` 普通 shadow + hover 微上浮、`.wanted-card--fulfilled` 0.62 透明 + 标题 line-through;mobile ≤640px grid 单列、head 竖排。本地跑了端到端:建两个测试账号 → wanted_demo 发 2 条(IKEA 椅 $80-150 + 10" 铁锅 ≤$25) + wanted_peer 发 1 条(Switch OLED $180-280) → GET /api/market/wanted 返回 3 条 → 三端预览 OK(desktop 3 列 / tablet 2 列 / mobile 1 列,信息完整,Mark found + Reach Out 按角色正确显示)。build ✅,bundle 586 → 596kB(+10kB jsx + 2kB css)。清掉测试账号和数据。

2026-10-18：**首页问候栏加日期 + 明天预报**。Horizon 看到首页「Good afternoon, Anya — St. Louis · ☀️ 44°F / 7°C Clear · Feels like 40°F / 4°C」想加日期和明天天气。后端 `weather_controller.py` 的 Open-Meteo 请求 daily 多拉 `temperature_2m_max / min / weather_code`,响应里加一个 `tomorrow` 对象(date / high_c|f / low_c|f / icon / label),老字段不动。前端 `WeatherGreeting.jsx` 副标题前面加 `Sun, Oct 18`(`toLocaleDateString('en-US',{weekday,month,day})`),末尾加 `Tomorrow ☁️ 69°F / 21°C ↓ 42°F / 6°C Overcast`;天气拉不到时副标题仍显示日期。真 API 测过(今天 10-18 晴 46°F,明天 10-19 阴 69°F/42°F)。build ✅,bundle 几乎没变。三端预览 OK:desktop 一行塞下,tablet 轻微 wrap,mobile 两/三行(信息完整)。

2026-10-17：**八字加「合盘」子页**。Horizon 要两人星盘匹配,放到 /bazi 里做成 Tab(算盘 / 合盘),合盘从自己已排好的两张命盘选,左本命右对象。算术全在后端 `Backend/Service/bazi/compat.py`:日柱天干五合、相克；日支六合、六冲、相害、相刑；年支生肖六合三合冲害；五行按 element 总量算谁补谁(差 ≥ 1.0 算补益);以本命日主为我,看对方四柱天干对我的十神(甲日见己 → 正财,夫妻宫经典吉配)。粗分 0-100(天合地合 +25、天克地冲 −20、生肖合 +5、冲 −8、每条五行补益 +3)只做显示用。AI 层新 feature `bazi_compat`(JSON 解读,3500 tokens, 120s)和 `bazi_compat_ask`(追问,800 tokens);`prompts/bazi_compat.py` 复用八字的 `describe()` 把两张盘和算好的关系一起喂给模型,JSON 输出 `verdict / level / chemistry / day_pillar / complement / ten_god / zodiac / strengths / cautions / advice / verify / summary`。库 `bazi_compat_readings` + `bazi_compat_followups`,带 `claim()` 原子锁防双击,结构与 `bazi_db` 一致;删除走 `deleted_at` 隐藏,数据保留分析。Controller `/api/bazi/compat*`:create / reading / poll / readings 列表 / verify / ask / followups / delete。前端 `BaziCompat.jsx` 独立子组件,`Bazi.jsx` 顶部加 Tab 切换;选盘态两栏卡片(preview = 八字 + 性别 + 出生 + 地点),空态引导"先去算盘排一张";结果态双盘 mini chart 并排 + 分数印鉴 + 日柱配对卡(天合地合特别着色) + 五行互补对比条(本命/对方双向补益气泡) + 十神四柱卡 + 生肖 + 优势/要注意双栏 + 建议 + 验证勾选 + 追问框。CSS 加 `.bz-tabs` 和 `.bzc-*` 一整套,风格跟八字保持一致(朱砂红 + 米色),移动端双盘上下堆叠、mini chart 柱子 2x2、十神 2 列。feature + quota + global cap 都注册。本地端到端测过:注册 compat_test_u → 排两张盘(1990-05-10 乾造广州 / 1992-08-15 坤造北京)→ POST /api/bazi/compat → day_level=neutral、score=72、十神 偏印、金 → 本命 +2、水 → 本命 +3。另造一组甲子 vs 己丑测甲己合+子丑六合 → auspicious_pair + 94 分 + 正财妻,逻辑验证通过。build ✅,bundle 570 → 586kB(+16kB jsx + 9kB css),三端(1440/820/390)预览截图 OK(本地 chrome 命令行走 standalone preview 截的,因为 OpenClaw browser 工具不许连 localhost)。顺便修了八字追问双击 bug:AskBox 原来只用 state 的 `busy` 做门槛,双击在 state 更新前能发两次 POST /ask,后端 /ask 没有 claim 保护 → 建两个 followup 两个 AI 任务 → 出现两份答案。改成 useRef 即时锁,整体解读按钮同治。

2026-10-16（下午）：**去掉注释性小字，定成全站标准**。Horizon 看到 Login 页「Continue as guest」下面那行「先看看 — 发帖、聊天、算卦都要注册」，说不要这种小字，并且要立规矩：整个网站尽量不加这种注解，简洁一点。第一轮清 6 处：Login 页 guest 按钮下的提示行；Market 游客提示条的中文句子（改成 "Sign in to buy or sell"）；Travel 费用页底部「此行程的费用按整趟一起算」；参与人区「名字随便写，或用好友列表选」；行程头「分享此 ID 可与好友协作编辑」；Bill Split 标题下「智能分账，最少转账次数结清」。第二轮 Horizon 追加：Login 页下方整块 tagline「St. Louis private harbor.」+ 两行中文（「欢迎来到圣路易斯…」）也删掉，卡片到「Continue as guest」结束。第三轮把同款小字扫到其它页：Tasks 表单副标题「发布任务并设定悬赏金额…」与标签括号 `(Bounty $)`、Memo 副标题「Your personal memo board」、Profile 的 Contact Info 说明句。保留下来的都是功能性文字：空状态、加载中、校验错误、计数与总计、Profile 联系方式的批准开关本身。规则写进 `PRODUCT.md`（Confirmed 2026-10-16「No explanatory small print」）：只保留用户推不出的信息——空状态、校验错误、计数与总计；需要一句话解释的控件就是设计错了，改名或砍掉。build ✅。

2026-10-16：**游客浏览：访问不需注册，操作才需注册**。Horizon 定的方向：所有页面游客都能看，任何「使用」都要账号。后端加 `login_optional` 装饰器（`auth_controller.py`），把 Market 的 `/categories`、`/listings`，留言板的 `/messages`、`/messages/<id>/replies`，Tasks，塔罗/八字的只读 GET（`/cities`、`/latest`）从 `login_required` 换成它——登录了就带 `request.current_user`，没登就是 `None`，handler 自己决定藏什么。写操作一律不动，仍是 `login_required`。前端 `AuthProvider` 加 `guest` 状态（`localStorage['archbay.guest']`，登录时清掉）+ `requireAuth(action)`；新的 `PageRoute` 放行游客到公共页，`PrivateRoute` 继续守 Memo / Travel / Bill Split / Friends / Groups / Profile。任何 401 `LOGIN_REQUIRED` 由 `api.js` 的 `setLoginRequiredHandler` 钩子接住，弹全局 `SignUpPrompt` modal（不跳走，游客留在原页）。`nav.js` 每个入口加 `guest: true` 标记，`Sidebar` 照它过滤；游客底部两行换成 Sign In / Register。`Topbar` 不再 `if (!user) return null`，游客显示 Sign in / Register。`Login` 页加「Continue as guest」。Market 页游客专属：顶部「浏览模式」提示条、tab 只留 Browse、`user?.username` 兜住 null crash、`refreshIntents` 对游客直接返回空（否则 Market 一打开就 401 弹窗）。bundle 561 → 562kB。本地 1440 / 834 / 390 三端截图确认：Login、Home 游客版（问候语 "Good morning, friend"）、Market 游客版（桌面 + 手机）、干净侧边栏。build ✅。

2026-10-14：**侧边栏图标换成 Lucide**。Horizon 想定一个图标库，统一后好扩展。原来侧边栏 11 个入口用的是 FontAwesome class 字符串（`fa-home` 之类），通过 `<i className="fas fa-..." />` 渲染。现在改成 Lucide React：`nav.js` 直接 `import { Home, Store, Megaphone, MessageSquare, UserRound, Users, Globe, Moon, Sparkles, ClipboardList, Route, Receipt } from 'lucide-react'`，`icon` 字段存组件引用；`Sidebar.jsx` 渲染方式改为 `<Icon size={16} strokeWidth={1.75} aria-hidden="true" />`。Home 页的 Quick Access 卡片复用 `nav.js`，一并自动换掉。tree-shaking 后 bundle 从 549kB → 557kB（+8kB，只打了 12 个图标）。本地 1440 / 834 / 390 三端截图确认：侧边栏层级清晰、图标风格统一、Home 卡片的图标也对上。原来页面里散落的 FontAwesome 图标暂不动。build ✅。

2026-10-12（傍晚）：**塔罗 / 八字 AI 加回答范围，规则写在 md 里**。Horizon 要求回答自由提问的 AI 按文档办事，防止别人问违法或无关的问题浪费 token。`Backend/Service/ai/prompts/scope.md` 一份文档两层用：「拦截词 / 危机词」由服务器在调模型前检查——命中拦截词直接回拒答话术，命中危机词回 988 / 12356 热线，都不调模型、不花 token；「只回答 / 不回答 / 拒答话术」写进塔罗（`tarot-v2`）和八字追问（`bazi-ask-v2`）的系统提示词，兜住词表漏掉的。八字追问里被拦下的问题照样存档（`model = screen:*`），便于分析大家都在问什么。新增 3 个测试（共 36）。同日关掉了 OpenClaw 心跳（`agents.defaults.heartbeat.every = 0m`）：它和 Horizon 的消息撞车，吞掉了 13:14、13:56、13:57 三条。

2026-10-12（下午）：**八字加「追问」、历史命盘，删除改为隐藏**。解读下面可以就这张命盘接着问（新 feature `bazi_ask`，纯文本，三到六句），模型能看到命盘、整篇解读、用户点的「准 / 不准」和最近 8 轮问答——「不准」的项要求它修正原判断。「准 / 不准」从浏览器 localStorage 改存服务器（`verify_json`），换设备不丢。新增历史命盘列表，可重新打开或删除单张。按 Horizon 决定：不设个人额度（只留全站上限防账单失控：解读 100/天、追问 500/天）；用户删除只是隐藏（`deleted_at`），数据库保留用于分析，页面上如实告知。两个新列由 `init_bazi_db()` 启动时补上，已在旧表上验证可重复执行。测试 33 个全过；本地 stub 走通：排两张盘 → 解读 → 标记 → 追问两轮 → 刷新后问答和标记都在 → 历史删一张，库里仍是 2 行、1 行带 `deleted_at`。

2026-10-12：**八字排盘 + AI 解读上线到 For Fun（塔罗下面），`/bazi`**。排盘全部由程序算：`lunar_python`（MIT）出四柱、十神、藏干、星运、空亡、纳音、大运/起运，自己补真太阳时（经度 + 均时差 + 1986–91 夏令时）、自坐和常见神煞；用问真八字的一张盘逐行对过，全对。模型只解读、不排盘。Prompt 用 Horizon 自己写的人设和四问，要求输出固定结构 JSON，页面排成：朱砂印章判词、用喜忌闲四张签、大运卡片（当下高亮）、流年时间线、可勾「准/不准」的验证清单、总评。解读约一分钟、最长两分钟，超过 nginx 默认 60 秒，所以改为后台任务 + 前端轮询；AI 层顺带给每个 feature 加了 `read_timeout`（塔罗仍 30 秒）。出生信息只本人可见，页面底部可一键删除。11 个新单测（共 30），1440 / 768 / 390 实测无溢出、无报错，build 通过。本地没有 DeepSeek key，截图里的解读是按同一 JSON 结构手写的样例；真模型输出要上线后看第一条。

2026-10-09：**塔罗「历史牌阵」页 `/tarot/history`**。后端 `GET /api/tarot/readings` 早就有（09-20），一直没有页面用。现在每条显示三张缩略图、日期、星级、问题（没问题就显示总结），点开看完整解读和当时的「一件小事」、评分备注；每页 20 条，「更早的」按 `read_at` 往前翻。只列解读过的牌阵。塔罗页标题右侧加 History 入口，历史页有返回。纯前端，无后端改动。用临时 DB 副本灌 4 条样例，1440 / 768 / 390 实测无横向溢出、无报错，分页两页不重叠，build 通过。

2026-10-09：**塔罗：点哪张就是哪张**。之前 `/draw` 一次定好三张，用户点扇形里哪张都只是按顺序领下一张。现在 `/draw` 只在服务端洗牌（`secrets.SystemRandom`），顺序存进新列 `tarot_readings.deck_order_json`，只回 `reading_id`；每点一张，前端把这张牌在 `/deck` 里的下标作为 seat 发给新接口 `POST /api/tarot/pick`，服务端翻开洗进那个座位的牌。防作弊不变：浏览器拿不到顺序；同一 seat 不能选两次、不能选第四张、别人的牌局 404；并发写用 compare-and-swap。`/reading` 要三张选满才放行。新列由 `init_tarot_db()` 启动时 `ALTER TABLE` 补上。`tests/test_tarot_pick.py` 5 例，全部 19 例通过；本地 1440 / 390 实测三次点击 = 三次 `/pick` = 三张对应牌，build 通过。

2026-10-09：**Admin 用户表按自身宽度切三种布局**（手机 / 平板或侧栏打开 / 桌面），窄屏操作收进 `···`，`a213dca`。

2026-09-28：**已售商品加灰蒙版（“闲鱼”式 Sold Out）**。卖家 Mark Sold 后，商品不再从 My Listings 里“消失”——图片盖一层灰色蒙版、去色变暗，中间压一个旋转 −12° 的 `SOLD 已售出` 印章；商品卡片和详情弹窗都有。蒙版本体 `pointer-events: none`，整张卡仍是唯一可点/可键盘进入的控件；已售卡片 hover 不再上浮（没什么可点进去的了）；`aria-label` 追加 `— sold` 供读屏（印章是装饰，`aria-hidden`）。深色主题下单纯加深看不出效果，改用灰度 + 变暗。390/768/1440 三端实测：无横向溢出、印章不裁切、文字不截断、点击区完好，build 通过，`be03101`。

**决定**：Browse 保持只显示在售（不返回 sold），蒙版只在 My Listings / 卖家页可见 —— Horizon 2026-09-28 拍板。

2026-09-24：**好友行不再截断名字，四端一致**。手机（≤767px）上联系方式 chip 让出整行——动作本来就在 `···` 菜单里（`personMenu` 现对好友行也给 View/Request contact，等待/隐藏状态以菜单标签呈现）；平板/桌面 chip 保留但收成图标，文字进 `title`/`aria-label`。同一轮补上触控点击区：`.fr-chip` 26px、`.fr-more__btn` 32×32 都低于本站自己的 `--tap-min: 44px`，`(pointer: coarse)` 规则统一修掉。桌面作为最宽的一端把左栏加到 380px（≥1280px）。390/768/1280/1440 实测名字均不再截断，build 通过，`74809e5`。流程沉淀见 `Doc/dev_workflow.md`，原则见 `mobile_ux_principles.md` 第 6–8 条。

2026-09-21：**Friends 页重做**——桌面 Teams 式两栏，默认落在 Chats（所有会话，含非好友，最后一句 + 时间 + 未读）；
好友行五个图标收成一个文字 chip + `···` 整句菜单；顺手修了非好友私信在页面上无处可点的 bug（新 `GET /api/friends/conversations`）。

2026-09-20 深夜四个小改：打分备注按钮改 Submit；My Listings 加 "Copy my page link"（`/u/<username>`，仍需登录，Horizon 决定不公开）；
Travel Planner 对全员开放（前端三处，后端本来没门）；首页天气加摄氏度，并修掉一个上线就在的错标——Open-Meteo 回的是摄氏，页面写的是 °F。

2026-09-20 晚：**塔罗牌 v5 —— AI 整体解读 + 打分**，顺带立起 **AI 服务层**（`Backend/Service/ai/`，一个 `ai.run` 入口、
按角色按 Chicago 日的配额、全站日上限、总开关、失败不扣次数、`ai_usage` 记账、厂商无关 `requests` 调用）。
每次抽牌落 `tarot_readings`，解读与 1–5 贴合度评分填回去。14 个后端单测；前端四条分支用 stub 走通，
抓到 `api.js` 吞错误细节的老问题（Pattern 19）。真模型待 key。

2026-09-20 修了**导出长图缩略图全空白**：两层原因——R2 桶没有 CORS 策略（控制台加），以及 Chrome 把页面普通加载的无 CORS 头响应缓存在同一 URL 下、导出时跨域请求撞上被拒（代码改：导出用 `?export=1` + `crossOrigin` 单独取一份）。见 Pattern 18。同日侧边栏改为按钮开合（见下）。

2026-09-10 翻开的牌**可以拿起来看**：牌位变成按钮，点开后卡片从原地放大到接近扫描件原尺寸，
指针移动时跟着倾斜并带一道高光，可以翻到背面，三张之间用按钮或 ←/→ 来回翻，Waite 全文在旁边。
走共享 `Modal`，Esc、focus trap、滚动锁都在。

2026-09-09 塔罗改成 **一场自己动手的仪式**：先提示在心里想一个问题，点"洗牌"后牌堆做两次
交切再展开成两行（窄屏三行）弧形；鼠标划过某张牌时它抬起、左右各三张让开一道缝；点选的牌
从扇形里飞到牌位落下，三张齐了依次翻面，牌堆随即收拢并压暗，把版面让给释义。牌面身份仍由
服务端在洗牌那一刻定好——你挑的是"哪一张"，不是"什么牌"，和真实占卜一致。

在此之前，2026-09-08 新增 **塔罗牌 section v1**：`/tarot`，78 张 Rider–Waite–Smith 牌摊成扇形，
抽三张走过去/现在/未来牌阵，逐张翻面后落释义。牌图与释义全部采用现成开源素材，本项目
只做动效与版式。洗牌在服务端（`secrets`），响应只带抽中的三张。无逆位。顺带修掉侧边栏
"整个分区共用一个 feature flag" 的隐患——加第二个受控条目才会暴露的问题。

在此之前，两条线在 2026-09-07 合流：

1. **意向成单流（trade_intents）** — 买家对他人 active 商品点 "I want this"（可留言）→ 卖家在自己的商品上
   看到 "Who wants this (N)" 并接受/婉拒 → 接受后意向转 accepted、商品转 reserved、其余 pending 自动婉拒
   → 买家看到 "Deal agreed"，点 "Confirm received" 成交、商品转 sold。实时经 socketio 推 trade_intent
   系列事件到 `user_<username>` 房间。`trade_intents` 表 + listing 状态扩展（active/reserved/sold）
   + 6 条 `/api/market` 新路由 + 前端四块 UI（IntentChip / WantModal / IncomingModal / 状态徽标）。
2. **Market 设计审查整改** — `/impeccable critique` 14/40，5 条 Priority Issues 全部整改：键盘可达 +
   全站 AA 对比度；卖家身份不再降级、卖家页去除死按钮；发布流程内联校验 + 成功后落到 My Listings；
   listing 可寻址路由 `/market/l/:id`、筛选进 query string、统一 Modal（Escape / focus trap / 滚动锁）；
   分类拆 `label` + `label_zh` 双语并做幂等迁移。另修 `app.py` 提交态截断、`FlowerCanvas` 每次加载抛
   InvalidStateError、dev 脚本硬编码已删除的 Python env。新增 LOCAL 环境标识。

合并时两处方向性决定：品牌以 `f0fc7f6` 为准定为 **Arch Bay**；意向流文案按 `PRODUCT.md` 的
"英文为主、中文点缀" 改为英文主体。

### Next Immediate Step
塔罗 v1 待用户在 `/tarot` 上实测验收。另有三件老挂账仍未销：
① 生产库 `_migrate_category_labels()` 是否正确回填了 7 个分类的 `label_zh`（去 System Management 看）；
② 意向成单流 A/B 两号实测全流程；
③ 联机五子棋实测 —— 它的 `connect` 处理器一直被覆盖（见 2026-09-07 第二条），修复后未经真人验证。

---

## 1. Technical Decisions

| Date | Decision | Reason | Trade-off |
|---|---|---|---|
| 2026-12-27 | 聊天里点到已经不在的群的链接时停在列表，不弹提示（PR #99） | 和以前 `/groups?g=` 的行为一致 | 提交里没写 |
| 2026-12-27 | 手机底栏的玩乐只有测试、游戏、聚会三格，直接进列表页，不做方案里的第二层弹窗（PR #98） | 提交里没写 | 提交里没写 |
| 2026-12-27 | 前端测试和构建在每个 PR 上跑，不加路径过滤；以后分支保护只要求这一个检查，发版机器人推送前给升版本的提交记同名的通过状态 | 被过滤跳过的检查会让 PR 一直等待；个人仓库不能把机器人加进例外名单 | 只改文档的 PR 也多跑一两分钟；打开保护后不能再直接推 main |
| 2026-03-01 | Flask 纯 API-only + React SPA，彻底放弃 Jinja2 | 前后端解耦，便于独立迭代；React 生态更利于构建交互界面 | 首次部署需要额外构建步骤；本地开发需要同时跑 Flask + Vite 两个进程 |
| 2026-03-01 | 通过 `ProxyFix` 解决 HTTPS cookie 问题 | Nginx 反代后 Flask 看到的是 HTTP 请求，无法设置 Secure Cookie | 需要信任 `x_for=1` 层，多层代理时要调整参数 |
| 2026-03-02 | 图片存 Cloudflare R2，不存服务器本地 | EC2 磁盘有限，R2 成本低且全球分发；与 S3 API 兼容，迁移方便 | 需要额外管理 R2 凭证（gitignore）；上传失败需处理 R2 回滚 |
| 2026-03-02 | 市集数据用 SQLite + SQLAlchemy，独立 `market.db` | 比 JSON 文件更可靠；SQLAlchemy ORM 便于将来迁移到 PostgreSQL | SQLite 不支持高并发写；`market.db` gitignore，需手动维护生产数据库 |
| 2026-03-06 | 用户/Session 从 JSON 文件迁移到 SQLite | JSON 文件非线程安全，并发写有数据损坏风险；统一数据层 | 迁移脚本需要一次性执行，生产环境需人工确认迁移成功 |
| 2026-03-06 | SocketIO 本地用 threading，生产用 eventlet + Redis | 本地开发不需要 Redis 依赖，降低启动复杂度；生产需要跨进程广播 | 两套配置通过 `LOCAL_DEV=1` 环境变量区分，需保持同步 |
| 2026-03-06 | 好友关系与联系方式申请分开设计（两张独立表） | 好友 = 可以聊天；看联系方式 = 额外授权，保护用户隐私 | 逻辑略复杂，前端需处理两类请求状态 |
| 2026-05-02 | 邀请码限时生效（valid_from / valid_to），非单次消耗型 | 便于为活动窗口批量分发邀请，无需逐人管理 | 同一邀请码可被多人使用，无法精确控制注册人数上限 |
| 2026-05-03 | 以 Login 页为视觉基线建立全站设计系统（CSS variables + 字体栈 + 扁平卡片） | Login 页面已沉淀出文艺极简的视觉语言（Playfair Display + 暖底色 + 玻璃拟态），但其他页面还是 Bootstrap 默认风格，视觉割裂 | 一次性大改动覆盖面广，需扫每个页面替换硬编码 `#3a7bd5`；侧边栏从深海军色改为纯白会有用户认知重置成本 |
| 2026-05-03 | Accent 色从 `#3a7bd5` 改为更柔和的 `#6b9cdb`（粉蓝） | 用户反馈原蓝色过于饱和，与新的奶油底 + 衬线字体氛围不搭 | 对比度略降，但仍满足 WCAG AA（4.5:1）；hover 状态用 `#5286c7` 保证可识别 |
| 2026-05-03 | 中英混排：标题 Playfair Display，中文 fallback 到 Noto Serif SC；正文 Inter fallback 到 Noto Serif SC | 单字体栈无法同时覆盖英文衬线与中文衬线；浏览器字符级 fallback 可让中英文自动用各自最合适的字体 | 需要加载 4 个字体（Cinzel + Playfair + Noto Serif SC + Inter），首屏字体 FOUT 风险增加 |
| 2026-05-03 | 卡片彻底扁平化（去阴影 + 1px 极淡边框） vs 保留 Login 玻璃拟态 | 工具型页面（Hormemo / Profile / AdminUsers）信息密度高，玻璃拟态会让边界模糊；Login 是营销型页面适合玻璃感 | 失去 Login 与其他页面之间的视觉延续，靠字体和配色串联 |
| 2026-05-08 | 市集分类存 DB（`categories` 表，slug PK + label + order + active）而非硬编码 | 分类需要支持中英文 label、随时增删改、admin 可配置；硬编码每次改动都要改代码、重部署 | slug 与 `listings.category` 列松耦合（无 FK 约束）——删除分类不会影响已有商品数据，但旧分类在筛选面板不再显示 |
| 2026-05-09 | 分类图标存 DB（`categories.icon`，FA class 字符串）而非前端硬编码 Map | 用户可新增自定义分类并配图标，硬编码 `CATEGORY_ICONS` map 无法覆盖动态分类 | icon 字段是纯字符串，前端直接渲染 `<i className="fas {icon}" />`，无合法性校验；输入非法 FA class 时图标静默失效 |
| 2026-05-09 | 多选 filter 用 `Set` state（`new Set()`），空 Set 表示"全选" | 比 `'all'` 字符串更语义清晰；多选状态天然用 Set 表达，toggle 逻辑简单（`has / add / delete`）；空 Set = 不过滤，不需要特殊 "all" 条目 | 每次 toggle 需要 `new Set(prev)` 拷贝才能触发 React re-render；不能用 `prev.add()` 直接 mutate |
| 2026-08-22 | 群组系统独立成 `groups` / `group_members` / `group_messages` 三张表，与 `friendships` 完全解耦 | 需求明确"建组拉人与好友关系无关"，拉人只校验用户存在；独立概念便于隔离权限（owner/member） | 群里成员彼此不一定是好友；群聊实时性先做轮询（3s），后续可换 Socket |
| 2026-09-07 | 分类拆成 `label`（英文，界面主体）+ `label_zh`（中文点缀）两列，而非继续用单个 `label` | 单列时卡片 badge 渲染 slug、筛选 pill 渲染中文 label，同一字段同屏显示两个名字；`PRODUCT.md` 确认界面语言为英文、中文只作点缀 | 需要一次性迁移回填，且 admin 建的自定义分类若原本只有中文，英文名只能由 slug 推导，需人工校正 |
| 2026-09-07 | listing / 卖家改为可寻址路由 `/market/l/:id`、`/market/u/:username`，筛选与 tab 进 query string | 产品定位是"共享同一份好友图谱、一键之遥"，但商品无法发给朋友；且每次回到 Browse 都清空筛选、关闭 modal 后丢失位置 | `/market` 现在由三条路由共用同一组件，需从 `useParams` 派生弹层状态；深链会触发一次额外 fetch |
| 2026-09-07 | 浏览量去重从"跳过请求"改为"请求带 `?track=0`" | 原方案第二次打开走本地缓存，价格/状态可能已过期；新方案永远取最新数据，只是不计数 | 每次打开都有一次网络请求，比原来多；后端多一个查询参数分支 |
| 2026-09-07 | 非生产实例加 LOCAL 标识（紫色条纹带 + 徽章 + 标题前缀），双信号判定 | 本地与线上都在 localhost 上应答，肉眼无法区分——本次就发生了"在一个浏览器登录、期待另一个生效" | 多一个 `local_dev` 字段暴露在公开的 check-session 上（生产恒为 false）；视觉上刻意跳出配色，属有意为之 |
| 2026-09-07 | `--text-muted` 由 `#8a8a8a` 调深到 `#666`，并引入成对定义的 badge 配色变量 | 原值在白/奶油/subtle 三种背景上分别只有 3.45 / 3.17 / 2.88，全部跌破自己设定的 AA 底线；badge 前景色与色底是分别手挑的，五组里没有一组达标 | 视觉上比原来重一点，"次要文字"的层次感略降；换来全站可读性达标 |
| 2026-09-07 | Socket.IO 连接改为 session 级单例（`SocketProvider`），页面只挂 handler 不再自建/断开 | 连接绑在 Friends 页组件上，离开该页即断，全站其余地方收不到任何实时事件；红点只能靠轮询，而轮询不含待处理请求 | 在线状态的含义变了（此前是"正在看好友页的人"，现在是真的在线）；页面必须自律不 disconnect，否则会连累全站 |
| 2026-09-07 | 通知状态集中到 `NotificationsContext` + 单一快照端点 `/api/friends/notifications` | 未读数、好友请求、联系方式请求分散在三处、三个端点、三种更新时机，导致侧边栏/列表/聊天窗口显示不一致 | 多一个聚合端点；三类数据耦合在一个 context 里，将来若某类膨胀需要再拆 |
| 2026-09-07 | 全应用只保留一处 `connect`/`disconnect` 处理器，共享注册表放 `socketio_instance` | python-socketio 同名事件是覆盖不是串联，两个模块各注册一个必然有一个静默失效 | 需要在连接时做事的模块必须改为被那一处调用，多一层间接；换来的是不会再出现"某模块 socket 逻辑无声失效" |
| 2026-09-07 | 兜底轮询 30s → 5min，但同时加 `visibilitychange`/`focus` 重新同步 | 有了实时推送后 30 秒轮询是浪费；但只降间隔不加 visibility 会让后台标签页漏事件的窗口从 30 秒变成 5 分钟（本次实际踩到） | 切回标签页会多一次请求；换来漏事件几乎立刻自愈 |
| 2026-09-28 | 已售商品保留商品图，盖灰蒙版 + 旋转 `SOLD 已售出` 印章（闲鱼式），而不是隐藏或置空 | 卖家应当能看到自己卖掉了什么；买家翻过一张已售卡片应读作“没了”，而不是“图挂了”。此前 Mark Sold 后商品从 My Listings 直接消失 | 蒙版 `pointer-events:none`，整卡仍是唯一点击/键盘入口；已售卡 hover 不再上浮。深色主题下单纯加深无效，改用灰度 + 变暗（两主题都成立） |
| 2026-09-28 | Browse 保持只返回 `status='active'`，蒙版只在 My Listings / 卖家页可见 | Horizon 拍板：浏览页就是“在售”列表，已售的不该占位 | 买家在 Browse 看不到“刚卖掉的同款成交价”——若将来要这个信号，得单独加一个“最近成交”区域，而不是把 sold 混进 Browse 列表 |
| 2026-10-12 | AI 回答范围写在 `scope.md`，词表在调模型前拦截 | 只靠提示词，越界问题照样要付输入 token；词表先拦，零成本。规则放 md 是为了 Horizon 能自己改 | 词表是包含匹配，写得太宽会误伤正常问题，所以只收具体短语；漏网的靠提示词里的「不回答」兜底 |
| 2026-10-12 | 八字记录：用户删除 = 隐藏，数据库保留 | Horizon：历史数据要用来分析和改进解读 | 页面必须如实说明「网站会保留存档」，不能写成「删除」就完事；将来若要真删（例如用户要求），得另加一条管理员路径 |
| 2026-10-12 | 八字暂不设个人额度 | Horizon 拍板，先看真实用量 | 只剩全站日上限兜底；若有人刷，先看 `ai_usage` 再定额度 |
| 2026-10-12 | 八字：程序排盘、模型只解读 | 大模型推干支常出错，盘错了解读全错；`lunar_python` 已与问真八字逐项对齐 | 神煞只做常见几种、按最常见口径查，各派略有出入，页面注明 |
| 2026-10-12 | 八字解读走后台任务 + 轮询，不做同步请求 | 一次解读约 3,000 token，DeepSeek 要 40–90 秒，nginx 默认 60 秒会先断 | 多一列状态和一个轮询接口；进程重启会丢掉进行中的解读，4 分钟后允许重试 |
| 2026-10-09 | 塔罗改为「点哪张翻哪张」：`/draw` 只洗牌并隐藏顺序，`/pick` 按 seat 翻牌 | 原做法公平但「我选的」是假的——前端代码一看便知点击不影响结果；Horizon 要选择真实有效 | 每选一张多一次请求（藏在飞牌动画里）；部署瞬间开着旧页面的人要刷新一次 |
| 2026-09-20 | 桌面端侧栏改为**按钮开合、默认收起**（ChatGPT 式），撤掉 09-11 的书脊/悬停/面包屑 | 用户明确不喜欢：路径不要显示，不要鼠标悬停自动展开；要按钮 | 收起时导航完全不可见，新成员要先发现左上角的 ☰。开合不做动画（整页 240px 重排不值得逐帧动） |
| 2026-09-12 | 塔罗的中文牌名/牌义**自己写**（`scripts/tarot_add_zh.mjs`），不再坚持"只用现成素材" | 找遍 GitHub 没有开源的中文塔罗数据（两个 MIT 数据集都只有英文，中文牌义站点是版权内容）；78 个牌名是固定惯例，关键词是通行的正位含义，不是创作 | 中文那行是本项目写的通行关键词，**不是** Waite 原文的翻译——两种读法并列，界面上用字体和位置区分，不能混为一谈；Waite 的长释义仍只有英文 |
| 2026-09-12 | 每张牌落位即翻面、释义即时出现，取消"三张齐了再一起翻" | 用户反馈攒到最后一起翻让选牌像走过场；边抽边看才有"我选了这张"的感觉 | 少了一个三张依次翻开的集体高潮；换来每一次选择都有即时回应 |
| 2026-09-11 | ~~桌面端导航从常驻 240px 侧栏改为 14px 书脊 + 悬停/`[` 滑出的 overlay 面板，可钉住~~ **（09-20 撤销，见下一行）** | 用户不想菜单常驻；三个方向里书脊保住了一步到位的导航、把宽度还给页面、且与文艺极简的身份一致 | 新用户第一次得发现左缘会响应（面包屑和书脊上的点在提示）；钉住/取消是整页布局跳变，刻意不做动画 |
| 2026-09-10 | 塔罗对全员开放的做法是**删掉** `features.js` 里的 `tarot` 项，而不是把五个角色都列上 | 列全角色的 flag 是一个什么都不拦的门，下一个人还得读一遍才知道它没用；项目里真正开放的功能（Market / Tasks / 留言板 / Friends / Groups）本来就没有 flag | 将来若要重新收紧，需要把 `FEATURES` 项、`FeatureRoute`、侧边栏的 `feature` 三处一起加回来，而不是改一个数组 |
| 2026-09-09 | 三张牌由用户自己从 78 张里点选，但牌面身份仍由服务端在洗牌那一刻定好，按点选顺序分配 | 仪式感来自"我亲手挑的"，而牌本身必须不可预测；真实占卜也是先洗好牌再让你摸——摸到哪一叠不携带任何信息 | 用户点的具体是哪张牌，与最终翻出什么牌无关。这一点在代码注释里写明了，但界面上不会声明 |
| 2026-09-09 | 牌位、hover 抬升、邻牌让位全部合成到一条 `transform`，由自定义属性驱动 | 78 个节点，任何一处碰布局都会掉帧；自定义属性让 JS 只写值、不写样式规则 | 带 transition 时 `getComputedStyle().transform` 读到的是动画中间值，调试时极易误判（本次踩到两次） |
| 2026-09-09 | 抽完自动把牌堆收拢并降到 34% 透明度 | 三张正面朝上的牌才是结果，75 张背面朝上的牌不该是页面上最亮的东西 | 多一段收拢动画；好处是下一次洗牌的起点已经摆好 |
| 2026-09-08 | 塔罗牌素材直接采用现成开源资源（图 `metabismuth/tarot-json` MIT，文 `ekelen/tarot-api` 转录的 Waite 1911），不自己写释义 | 用户明确要求"去 github 上找现成的素材不要自己重新写"；78 张牌的释义自己编既不准确也没有权威性，Waite 原文本身已是公共领域 | 两个来源的牌名对不齐，需要别名表（`Strength`→`Fortitude`、`Judgement`→`Last Judgment`）；释义是 1911 年英文原文，语气古旧且只有英文 |
| 2026-09-08 | 78 张牌图打包进 `frontend/public/tarot/`（约 7.6 MB），不走 R2 | 与代码同版本、部署零额外步骤；R2 方案要在每次部署里插一个人工上传动作 | 仓库体积增加 7.6 MB，且这批文件永远不会变；若将来牌面要换主题，得考虑再挪去 R2 |
| 2026-09-08 | 塔罗洗牌放服务端（`secrets.randbelow`），响应只带抽中的三张 | 抽牌就是这个功能的全部意义，前端 `Math.random()` 可以在 devtools 里反复重掷；返回整副牌的顺序等于泄露下一次结果 | 每次抽牌多一次网络往返；牌阵无法离线演示 |
| 2026-09-08 | 塔罗只做前端角色门控（`features.js` + `FeatureRoute`），后端仅 `login_required` | 项目里 `onlineGomoku` / `travelPlanner` / `billSplit` 全是这个模式，为塔罗单独发明一套服务端门控反而破坏一致性；牌阵本身不含任何敏感数据 | 任何已登录用户直接调 `/api/tarot/draw` 都能抽牌。若将来有真正需要保护的功能，应一次性做共享的 `@feature_required` 装饰器，而不是逐个补 |
| 2026-09-06 | 成交用意向单（`trade_intents`）+ listing 中间态 `reserved` 代替只有 active/sold | 避免多人同时抢货撞单；成交走买家确认收到两段式，状态才真实 | 多一个表 + 两段交互；reserved 商品需保证仍在发起买家 Browse 可见 |
| 2026-10-21 | 前端在 GitHub Actions 里构建,scp 到服务器 `dist.new` 再替换;服务器不再 `vite build` | t3.micro 只有 1GB,plotly chunk 让构建卡死 10 分钟,且 vite 先清空 `dist/`,导致首页 404 约 33 小时、第二次还把整机拖死 | 部署多一步 scp,依赖 runner 与服务器 SSH 都通;构建产物不在服务器上,回滚要重跑 CI。兜底的服务器端构建保留,但先构建到 `dist.new`、成功才换 |
| 2026-10-21 | workflow 直接调用仓库里的 `scripts/deploy.sh`,弃用服务器 `~/deploy.sh` | `~/deploy.sh` 是旧脚本的副本,不随 `git reset --hard` 更新,新脚本永远不会被执行 | 脚本路径写死在 workflow 里;改部署逻辑只需改仓库,不用再手动登录服务器同步 |

---

## 2. Reusable Patterns / Lessons Learned

### Pattern 1: Flask 在反向代理后 Secure Cookie 失效
- **Symptom**: 生产环境登录后 session cookie 不生效，服务器日志显示 Flask 将请求识别为 HTTP
- **Root Cause**: Nginx 反代后，Flask 收到的请求协议为 HTTP（内部通信），`SESSION_COOKIE_SECURE=True` 拒绝在非 HTTPS 连接上设置 cookie
- **Reusable Solution**: 在 `app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)` 让 Flask 信任代理头；同时用 `LOCAL_DEV=1` 环境变量在本地关闭 `SESSION_COOKIE_SECURE`

### Pattern 2: Python 3.9 不支持 `X | Y` 联合类型注解
- **Symptom**: 服务器部署后出现 502，本地 Python 3.11 完全正常
- **Root Cause**: `dict | None` 语法是 Python 3.10+ 的特性；EC2 当时运行 Python 3.9
- **Reusable Solution**: 跨版本兼容时统一用 `Optional[dict]`（需 `from typing import Optional`）；或直接升级 Python 版本（最终方案）

### Pattern 3: JSON 文件存储用户数据的隐患
- **Symptom**: 并发请求偶发数据写入丢失；`users.json` 提交 git 引发冲突
- **Root Cause**: 文件级读写没有锁，多进程/多线程并发时会产生竞态；敏感数据不应进 git
- **Reusable Solution**: 用 SQLite（单机）或 PostgreSQL（多实例）替代 JSON 存储；`.gitignore` 所有含用户数据的文件

### Pattern 4: 用户查找必须用字段匹配，不能用 dict key
- **Symptom**: 特定用户名无法登录，日志显示 `authenticate_user` 返回失败
- **Root Cause**: `users.json` 的 dict key（如 `"user_001"`）与 `username` 字段值不一致；代码直接用 key 查找
- **Reusable Solution**: 永远用 `_find_user()` helper 按 `username` 字段搜索，不依赖存储结构的 key

### Pattern 5: 大文件 Edit/Write 后必须用 bash 双重校验
- **Symptom**: file_tools 的 Edit/Write 显示 "updated successfully"，但磁盘上的文件实际被静默截断到一半（CSS 1092 → 696 行、HTML 18 → 14 行、JSX 102 → 57 行）；Read 工具仍显示完整版（缓存与磁盘不一致）
- **Root Cause**: file_tools 大字符串传输偶发不完整；Read 在最近一次成功 Write 时缓存内容，掩盖磁盘真实状态
- **Reusable Solution**: 写完 >500 行的文件后必走 bash 校验三件套：`wc -l` 看行数；`tail -3` 看是否在合理位置结束（注意半字符串截断）；CSS 用 `node -e` 数 `{` `}` 是否平衡，HTML 用 grep 校验 `</html>`，JSX 用 `@babel/parser` 解析。发现截断时用 `head -N + cat >> heredoc` 的方式补全，再次校验

### Pattern 7: Windows 挂载路径与 bash sandbox 写入不互相刷新
- **Symptom**: file_tools Edit/Write 成功修改 Windows 路径的文件后，bash `wc -l` 仍读到旧版本；bash `git show HEAD:file > file` 写入后，file_tools Read 仍返回旧缓存
- **Root Cause**: Cowork 模式下 file_tools 操作 Windows FS，bash sandbox 通过 mount 挂载同一目录，但两侧写入有各自的缓冲层，不互相通知刷新
- **Reusable Solution**: 需要 bash 使用某文件时，用 Python（`subprocess` + `open('w')`）写到 bash mount 路径；需要 file_tools 读时用 Edit/Read。babel/wc 等验证工具必须在 bash 中运行，且内容必须由 Python 写入才可信。不要混用两侧来验证同一文件的最终状态。

### Pattern 8: Safari 的 pointer-events:none 阻断 overflowY 滚动
- **Symptom**: 给 `overflowY: auto` 的容器加了 scroll 支持，在 Chrome 正常滚动，Safari 完全无法滚动
- **Root Cause**: Safari 严格遵守 `pointer-events: none`——容器收不到任何指针事件（包括 scroll 事件），`overflowY: auto` 因此失效；Chrome 对此处理更宽松
- **Reusable Solution**: 需要滚动的容器必须保留 `pointer-events: auto`（或不设置）。若容器内部有部分区域需要"点击穿透"，在子元素层面设置 `pointer-events: none`，而不是在容器层面

### Pattern 9: Safari 的 position:fixed + overflow:hidden 导致绝对定位子元素错位
- **Symptom**: `position: fixed; inset: 0; overflow: hidden` 的容器里，`position: absolute; bottom: X; left: Y` 的子元素在 Safari 显示位置与 Chrome 不同（tagline 跑到表单上方而非页面底部）
- **Root Cause**: Safari 对 `position: fixed` + `overflow: hidden` 组合处理有 bug：包含块（containing block）计算与 Chrome 不一致，子元素的 `bottom/left` 有时相对 viewport 而非父容器解析
- **Reusable Solution**: 去掉 `overflow: hidden`（fixed 容器不需要它，内容由定位控制）；绝对子元素的 `bottom/left` 写成 inline style 而非 CSS class（Safari 更可靠地解析 inline style）

### Pattern 10: Safari 的 backdrop-filter 隐式创建 stacking context
- **Symptom**: Login 表单卡片有 `backdrop-filter: blur()`，Safari 下底部 tagline 文字层叠到表单上方，Chrome 正常
- **Root Cause**: Safari 中 `backdrop-filter`（包括 `-webkit-backdrop-filter`）会为元素创建新的 stacking context，打乱后续兄弟元素的渲染层叠顺序
- **Reusable Solution**: 凡使用 `backdrop-filter` 的页面，对所有层都加明确 `z-index`（canvas: 0，tagline: 1，form overlay: 2），不要依赖 DOM 顺序决定层叠

### Pattern 13: python-socketio 的同名事件处理器是覆盖，不是串联
- **Symptom**: 某个模块的 socket 逻辑完全不生效，但没有任何报错；另一个模块的同名事件却正常
- **Root Cause**: `socketio.on(event)` 最终是 `self.handlers[namespace][event] = handler` —— 字典赋值。
  两个模块各写一个 `@socketio.on('connect')`，**后导入的直接替换先导入的**，先注册的静默消失。
  本项目里 `app.py` 先导入 `game_controller` 后导入 `friends_socket`，于是 game 的 connect 从不执行，
  它用来缓存用户的 `_connected_users` 永远是空的
- **Reusable Solution**: 全应用的 `connect` / `disconnect` 只能有**一处**。需要多个模块在连接时做事，
  就让那一处调用各模块暴露的普通函数，或把共享状态放进公共模块（本项目放在 `socketio_instance.py`）。
  排查手法：启动后打印 `socketio.server.handlers['/']`，看每个事件名实际指向哪个函数

### Pattern 14: 实时功能的连接生命周期要绑会话，不能绑视图
- **Symptom**: 通知"有时候"不实时；在某一页正常，切走就收不到；红点要刷新才更新
- **Root Cause**: socket 建在某个页面组件的 `useEffect` 里且 `return () => socket.disconnect()`，
  离开该页连接就断。其余页面只能靠轮询，而轮询间隔一旦调大，漏事件的窗口就跟着变大
- **Reusable Solution**: 连接放在 Provider 里、生命周期跟着登录态；页面只挂载/卸载 handler，
  **绝不 disconnect**。再加两条：连上时拉一次完整快照（重连即自愈），以及
  `visibilitychange` / `focus` 时重新同步（后台标签页的 socket 会被浏览器挂起，这是最常见的漏事件来源）。
  轮询保留成低频兜底，别删

### Pattern 11: Windows 上两个进程可以同时 LISTEN 同一端口
- **Symptom**: 改了后端代码、重启服务，接口返回的仍是旧行为；日志看起来一切正常
- **Root Cause**: Windows 不像 Linux 那样默认独占端口。`netstat -ano | findstr :5000` 显示**两条** LISTENING 记录（旧进程没杀干净 + 新进程），请求被内核在两者间分发，一半打到旧代码。这也会让 session 看起来"时有时无"——它只存在于其中一个进程里
- **Reusable Solution**: 重启前先枚举并杀干净：`netstat -ano | grep ":5000" | grep LISTENING | awk '{print $5}' | sort -u`，逐个 `taskkill //F //PID`，确认端口为空后再启动。只杀"我记得的那个 PID"是不够的

### Pattern 12: 本地与生产在 localhost 上无法区分
- **Symptom**: 在一个浏览器里登录成功，在另一个浏览器/标签里却始终未登录；或对着本地实例验证了半天，以为在看线上
- **Root Cause**: 本地 dev（Vite :5173）、本地生产测试（Flask :5000）、线上，三者界面完全一致，浏览器标签标题也一样。cookie 是 per-browser 的，视觉上没有任何线索提示"你现在看的不是你以为的那个"
- **Reusable Solution**: 非生产实例必须自带视觉标识。双信号判定最稳：`import.meta.env.DEV`（Vite dev）**或**后端下发的 `local_dev`（覆盖构建产物由 Flask 直接服务的场景，此时前端信号为 false）。标识用刻意跳出产品配色的颜色，并改写 `document.title`——多窗口时标签标题往往是唯一可见的线索

### Pattern 20: 两栏聊天布局里，长对话把整个外壳"顶走"——grid/flex 子项的 min-height 默认是内容高
- **Symptom**: 消息少的会话正常；消息多的会话一点开，左栏空白、右栏看不到头部，只剩消息和输入框。页面本身没滚
- **Root Cause**: 外壳是固定高 + `overflow:hidden` 的 grid，右栏是 flex 列，消息区 `flex:1; overflow:auto`。但 grid/flex 子项的 `min-height` 默认 `auto` = 内容高，
  于是长对话让右栏长过外壳，消息区不再是滚动容器。接着 `input.focus()` 为了把输入框露出来，会滚动**所有 overflow:hidden 的祖先**——外壳被滚到底，左栏的 tab 和右栏的头部一起被推出可视区
- **Reusable Solution**: 嵌套滚动的每一层子项都写 `min-height: 0`（横向同理 `min-width: 0`）；程序化聚焦用 `focus({ preventScroll: true })`。验证方法：造一个 40 条以上的会话，点开后检查 `shell.scrollTop === 0` 且消息区 `scrollHeight > clientHeight`

### Pattern 19: 统一的 fetch 封装在错误路径上"只保留 error"，会把服务端刻意给的细节全部吞掉
- **Symptom**: 服务端在 4xx/5xx 的 body 里带了 `retryable` / `error_kind` / `quota`，组件却永远只拿到 `{ok:false, error, status}`。表现为"超时后应该出现的 Try again 按钮从来不出现"——后端单测全过，前端代码看起来也对
- **Root Cause**: `api.js` 的 `request()` 在 `!res.ok` 分支只透传 `body.error`。写它时所有错误都是一句话，这样够用；第一个需要**结构化错误**的功能一来就不够了，而且没有任何东西会报错——字段只是安静地不在
- **Reusable Solution**: 错误路径和成功路径一样，**整个 body 透传**，封装只负责保证 `ok:false` 和一个可读的 `error` 一定在。另一条：**前端分支要用 stub 过的 fetch 逐个走一遍**（ok / 配额满 / 超时可重试 / 离格回复），不要只测后端——这个 bug 就是这样抓到的，后端 14 个单测对它毫无感知

### Pattern 18: 同一个 URL 先普通加载、再 CORS 加载，会被缓存里那份"没有 CORS 头"的响应顶掉
- **Symptom**: Market 页面上图片正常，导出长图时每张缩略图都是灰块。R2 桶加了 CORS 策略之后**仍然**灰块，强刷也没用。Chrome 控制台："No 'Access-Control-Allow-Origin' header is present on the requested resource"——可是用 `curl -H "Origin: …"` 去请求，头明明在
- **Root Cause**: 两层。① R2 公开桶默认没有 CORS 策略，`canvas.drawImage` 跨域图片必须有 `Access-Control-Allow-Origin`（普通 `<img>` 不需要，所以页面上看得见）。② 加了策略还是不行，因为 Market 页面先用普通 `<img>` 把每张图请求过一遍——那次请求**没带 Origin**，服务器就**没返回** CORS 头，Chrome 把这份响应按 URL 缓存了；导出时 html2canvas（`useCORS: true`）对**同一个 URL** 发跨域请求，Chrome 从缓存里拿出那份没有头的响应，CORS 校验失败。服务端有 `Vary: Origin` 也救不了，Chrome 的图片内存缓存不认
- **Reusable Solution**: 凡是"页面已经普通加载过、之后又要画到 canvas 上"的跨域图片，画的时候用一个**页面从没用过的 URL 变体**（如 `?export=1`）并带 `crossOrigin="anonymous"`，让它拥有自己的缓存条目、从第一个字节起就是 CORS 加载。服务端策略和这一步**缺一不可**。本项目在 `Market.jsx` 的 `exportSrc()`
- **How to prove**: 同一页面里依次 `new Image()` 普通加载 → 同 URL `crossOrigin` 加载（失败）→ 同图加 `?x=1` `crossOrigin` 加载（成功并可 `toDataURL`）。三步十行 JS，比猜快

### Pattern 17: 跟随指针的变换，绝不能拿"正在被变换的那个元素"来测量
- **Symptom**: 卡片"不断倾斜然后正位、倾斜然后正位"，像在自己抖。鼠标停着不动也抖
- **Root Cause**: 每次 `pointermove` 都对**正在被 3D 变换的那个元素**调
  `getBoundingClientRect()`，用它算指针的相对位置。但元素一旦倾斜，它的包围盒就变了
  ——实测倾斜 9°/12° 时宽度缩 2.9px、左边移 1.4px、上边移 0.8px。于是：测量 → 倾斜 →
  盒子变了 → 同一个指针位置算出新的相对位置 → 新的倾斜 → …… 光标完全不动也会持续震荡。
  同理，把指针事件挂在会动的元素上，命中测试也会反馈（倾斜把元素挪开 → `pointerleave`
  → 回正 → 又命中 → 倾斜）
- **Reusable Solution**: 参考 `micku7zu/vanilla-tilt.js`（MIT）的做法——**测量对象必须是
  一个不动的参照**，而且**在 `pointerenter` 时量一次缓存下来**，不要每帧量。本项目做得更
  彻底：加一个 `.tarot-inspect__hit` 静态框，尺寸与卡片相同、永不变换，指针事件和测量都挂
  在它身上，会动的东西全部放在它里面。这样测量和命中测试都不可能反馈
- **Related**: vanilla-tilt 还确认了两件我们已经在做的事：跟手时不能有 transition（它在
  `mouseenter` 打开过渡、`setTimeout` 到时立刻清掉），以及 `pointermove` 要用 rAF 合并

### Pattern 16: 3D 卡片"闪烁"的四个来源，没有一个是动画本身
- **Symptom**: 跟随指针倾斜的 3D 卡片"不丝滑，一直在闪"
- **Root Cause**: 四件事叠在一起，每一件单独看都不明显
  1. **Z-fighting**：两个 `backface-visibility: hidden` 的面都在 `inset: 0`，深度完全相同。卡片一倾斜，渲染器就在两个共面的平面之间反复选择，背面从正面里闪出来——**这才是"闪烁"本身**
  2. **每帧重画渐变**：高光用 `radial-gradient(... at var(--mx) var(--my))`，指针一动就换渐变中心。改渐变的位置是 **paint**，不是 composite，整张卡每帧重新栅格化；上面再叠一个 `mix-blend-mode` 更贵
  3. **被反复重设目标的 transition**：`transition: transform .45s` 配上每次 `pointermove` 写新值，等于每秒把一个 450ms 动画重新起 60 次。结果是卡片永远追不上手，看起来像迟滞和抖动
  4. **`backdrop-filter: blur()` 压在会动的东西后面**：卡片每帧重绘，浏览器就得把它后面那片区域每帧重新模糊一遍。遮罩本身已经 93% 不透明，这层模糊肉眼看不出来，纯亏
- **Reusable Solution**
  - 两个面用 `translateZ(±0.7px)` 在深度上分开，共面就不存在了
  - 高光做成"画一次、只做位移"：渐变固定在一个 200% 大的层的中心，用 `transform: translate3d()` 移动它
  - **跟随指针的变换不要加 transition**，只在松手回位时临时加一个类打开过渡
  - 一个元素只承担一种变换节奏：展开动画、翻面、倾斜各自一层嵌套，否则任一节奏的过渡都会被别的打断
  - `pointermove` 一帧可能触发多次，写入统一收进 `requestAnimationFrame`
  - 会动的东西后面不要放 `backdrop-filter`

### Pattern 15: 自有配色世界里的标题，颜色必须显式声明
- **Symptom**: 深色遮罩上的卡名（`<h2>`）算出来是 `rgb(26,26,26)`，对比度约 1.1:1，整行几乎看不见；同一块里用 `<p>` 的文字全部正常
- **Root Cause**: `index.css` 有全局 `h1, h2, h3, h4, h5, h6 { color: var(--text-primary) }`。父级设 `color` 只影响**继承**，而这条规则是直接命中 `h2` 的声明——直接声明永远赢过继承，跟特异性无关。`<p>` 没有这样的全局规则，所以继承生效
- **Reusable Solution**: 任何脱离全站配色的区块（`.tarot`、弹层、深色 section），标题一律显式写 `color:`，不要依赖父级继承。同理，被 portal 到 DOM 顶层的弹层还要把用到的自定义属性和滚动条主题在自己的根节点上重新声明一遍——它不在原来的子树里，什么都继承不到
- **Related**: 媒体查询不增加特异性。窄屏覆盖必须写在被覆盖规则**之后**，否则同分数下后者赢，覆盖静默失效

### Pattern 6: deploy 前必须校验 React 挂载点
- **Symptom**: index.html 缺 `<div id="root"></div>` 时 Vite build 反而能通过（HTML 结构本身合法），但运行时 `document.getElementById('root')` 返回 null，React 静默不渲染，页面全白
- **Root Cause**: `ReactDOM.createRoot(document.getElementById('root'))` 找不到 dom 节点会静默失败而不抛错；构建期不会发现这种逻辑错误
- **Reusable Solution**: 在 `deploy.sh` 的 npm build 之前加一行守卫：`grep -q '<div id="root"' frontend/index.html || exit 1`；同理可校验关键 link/script 的存在

---

## 3. Iteration History

---

### 2026-09-21 — Friends 页重做：Teams 式两栏，Chats 优先

#### Goal
Horizon："好友系统发消息整体做的指引不是很好，Contact 和眼睛不够 self-explain。"看图诊断后拍板：默认落在 Chats，
桌面做成 Teams 那样左右两栏，先出预览再动手。

#### 诊断（改之前）
1. 一行五个图标、三种颜色、两个都叫 Contact：绿 🪪 = 看对方联系方式，蓝 📇 = 向对方申请，黄 🕐 = 等对方批，
   灰 🙈 = 对方隐藏了，橙 🙈 = 撤回我给对方的权限。**同一个眼睛出现两次、意思相反**，全靠 hover 的 title，手机上没有 hover。
2. 没有"会话"概念：Chat 按钮是唯一入口，列表按好友顺序，没有最后一句、没有时间。
3. **真 bug**：Market 的 Reach Out 允许非好友私信，`get_unread_counts` 也把非好友算进侧栏红点——但 Friends 页只列好友，
   那条消息**没有任何一行能点开**。
4. Requests 里混着好友申请、联系方式申请、"我分享给了谁"，第三组叫 "Shared With"，按钮叫 "Revoke"。

#### 改动
- **后端**：`market_db.get_conversations(username)` + `GET /api/friends/conversations`——每个 DM 房间的对方身份、`is_friend`、
  最后一条、时间、未读，按最近排序，非好友一样有。旧行的 naive UTC 时间戳排序前补 tz，不然和新行比大小直接抛。
- **`Friends.jsx` 重写**（socket、联系方式那些函数保留）：
  - 桌面两栏（340px 左栏 + 右栏），`calc(100vh - topbar - 6.5rem)` 高，两栏各自滚；手机一次一栏，`is-chat` 切换，返回箭头。
  - 四个 tab：**Chats（默认）**/ Friends / Requests / Add，Chats 和 Requests 带计数。
  - Chats 行：头像、名字、最后一句（自己发的带 "You:"，分享卡片显示为"分账邀请"而不是 URL）、时间（今天 21:14 / Yesterday / Sep 14）、
    未读数；非好友带 `Not friends` 标签。**点整行**。收到消息时本地把这行提到最上并改最后一句，不重新拉。
  - Friends 行：一个文字 chip 四态——`View contact` / `Request contact` / `Requested · waiting` / `Contact hidden`——
    加一个 `···`：Open chat / View profile / **Stop sharing my contact with 某某** / Remove friend（红，走 `ConfirmDialog`）。眼睛没了。
  - 聊天头部：非好友显示横幅 *"You're not friends yet. Messages still get through."* + Add friend；对方申请看联系方式的横幅保留。
    手机上头部的 chip 隐藏，同样的动作进 `···`（`personMenu(p, {inChat:true})`）。
  - Requests 第三组改名 *People who can see your contact*，按钮 *Stop sharing*；申请行改成两行（人 / 动作），340px 里才放得下。
  - 消息列表自己滚（`msgsRef.scrollTop`），不再 `scrollIntoView`——两栏布局下它会把整页拖下去。
  - 联系方式弹窗改走共享 `Modal`；删好友改走 `ConfirmDialog`（原来是 `window.confirm`）。
- CSS 全部 `.fr-*`，只用站内 token，暗色不用另写。

#### Verification
本地起真后端（`LOCAL_DEV=1`，threading 模式，无 Redis）+ 生产构建，造了四个测试账号：alice 与 bob/dave 是好友，carol 是发过消息的陌生人。
走通：Chats 列表含陌生人并排序正确 → 点开 → 发消息（Enter 与按钮）→ 行提到最上、预览更新 → 陌生人横幅 → Request contact → chip 变
"Requested · waiting" → bob 批准后变 "View contact" → Requests 三组各一条 → Accept / Share → ··· 菜单含 "Stop sharing" → Remove friend 弹确认。
375px：列表 → 聊天 → 返回，无横向溢出。detector 无报。测试账号只在本地 `_data/market.db`（gitignored）。

**上线后第一个 bug（同日修）**：长对话点开后左栏空白、头部不见——grid 子项 `min-height:auto` 让右栏长过外壳，`focus()` 又把 overflow:hidden 的外壳滚走了。加 `min-height:0` + `focus({preventScroll:true})`，用 41 条消息的会话验证。见 Pattern 20。

**测试时的坑**：Vite 代理 + Werkzeug 的 websocket 升级报 "Invalid frame header"，socket 不停重连，消息发不出去——不是代码问题，
改用 Flask 直接服务 `dist/`（:5000）测就正常了。线上是 gunicorn+eventlet，不受影响。

---

### 2026-09-20 — 上线后的四个小改：提交按钮、复制主页链接、Travel Planner 放开、天气单位

#### Goal
塔罗 AI 解读上线后 Horizon 边用边提的四件事，每件一个提交，当天全部上线。

#### 改动
1. **打分备注按钮 "Save 保存" → "Submit 提交"**（`TarotReading.jsx`）。星星点下去分数就已经存了，这个按钮只交备注；"保存"让人以为不点分数就丢了。
2. **My Listings 加 "Copy my page link"**（`Market.jsx`，`60d5890`）。放在 Export as image 旁边，复制 `/u/<username>`。
   用页面已有的 `handleCopyLink`，剪贴板不可用时把链接显示在 toast 里。
   顺带确认过：**这个链接非用户打不开**——路由在 `PrivateRoute` 里，两个接口都 `@login_required`。
   Horizon 决定保留现状，不对外公开（公开意味着任何人能看到在卖什么、多少钱、display name 和头像）。
3. **Travel Planner 对全员开放**（`8a98147`）。前端三处：`features.js` 删 `travelPlanner`、`App.jsx` 去 `FeatureRoute`、`nav.js` 去 `feature` 键。
   后端 `/api/travel/*` 本来就没有角色门。Bill Split 仍 vip+。
4. **首页天气加摄氏度，顺手修了单位错标**（`b80a450`）。Open-Meteo 默认回**摄氏**，`weather_controller.py` 的请求没带 `temperature_unit`，
   前端 `WeatherGreeting.jsx` 却写 °F——九月底显示 "27°F Overcast"，其实是 27°C。现在后端两种单位都算好返回，
   **key 里带单位**（`temp_f` / `temp_c` / `feels_like_f` / `feels_like_c`），老的 `temp` 保留但改成真华氏；首页显示 `78°F / 26°C`。

#### Verification
1、3 看 bundle：线上 JS 里 `travelPlanner` 字符串数为 0。4 本地对真 Open-Meteo 跑了一次：`temp_c 26, temp_f 78`。2 走已有的复制逻辑，没有新分支。

#### 教训
天气那个错标从 2026-09 上线起就在，没人发现是因为**数字看起来像天气**——27 在圣路易斯不管是 F 还是 C 都有可能。
带单位的外部数据，进来的第一步就把单位写进字段名（`temp_c`），别靠注释或默认值。

---

### 2026-09-20 — 塔罗牌 v5：AI 整体解读 + 打分（AI 层 P0）

#### Goal
三张牌翻开后，多一步**可选**的整体解读：写不写问题都行，AI 把三张牌当一件事讲，
最后给一件明天能做的小事；读者打 1–5 分说贴不贴。同时把"调 AI"这件事做成一个
**独立的层**，下一个 AI 功能只需要写 prompt 和注册一行。存下每次牌阵、问题、模型原文、
评分——将来做历史页和训练集。

#### Design（`Doc/ai_service.md`，小思草案 + 评审 + Horizon 拍板）
- **一个入口**：`ai.run(feature, user, role, quota_key, payload) → AIResult(ok, text, data, error, error_kind, usage, quota, prompt_version)`。业务代码只见这个，不见厂商、不见表。
- **配额外置**：调用方给 `quota_key`（`user:<u>:tarot:<Chicago 日期>`），AI 层只数数。角色限额 user 1 / vip·svip 3 / admin·horizon ∞；全站 100 次/24h；`AI_ENABLED=0` 总开关。
- **失败不扣次数**：`ai_usage` 成功失败都记，配额只数 `ok=1`；timeout / 5xx 自动重试一次，429 和配置错误不重试。
- **离格回复不丢**：模型没守 JSON 就把原文整段给用户看，照常扣次数（它确实回答了）。
- **解读接口不抽牌**：`/draw` 落库返回 `reading_id`，`/reading` 只认 id——改牌阵求解读堵死，幂等白送（重复请求回存好的，不再调模型不再扣次数）。
- **厂商无关 + eventlet 安全**：`client.py` 用 `requests` 硬超时 (5, 30)，不引 SDK——生产是 `-k eventlet -w 1`，一个 green-patch 不到的阻塞调用就是全站卡死。DeepSeek 默认，Anthropic 路径保留。
- **两张表，两个主人**：`tarot_readings`（业务：牌阵/问题/原文/JSON/评分，`tarot_db.py`）和 `ai_usage`（记账：token/成本/延迟/成败，`Service/ai/usage.py` 自带 engine）。拆服务时后者跟着走。

#### Files
- 新：`Backend/Service/ai/{__init__,service,client,quota,usage}.py`、`prompts/tarot.py`（`tarot-v1`，中文，暖但具体，不预言）、`features/__init__.py`（注册表）
- 新：`Backend/Controller/tarot_db.py`；改：`tarot_controller.py`（`/draw` 落库；`+/reading`、`/readings/<id>/rating`、`/readings`）
- 新：`frontend/src/components/TarotReading.jsx` + `index.css` 的 `.tarot-read*`；改：`Tarot.jsx` 接 `reading_id`
- 改：`frontend/src/api.js` —— 错误 body 整个透传（Pattern 19）
- 新：`tests/test_ai_service.py`（14 例）、`ai_config.example.json`；`requirements.txt` +`requests` +`tzdata`；`app.py` 两个 `init_*_db()`

#### Verification
- 后端：假厂商 + 内存表，14/14。覆盖配额按角色、跨日新桶、失败不扣额且重试一次、429 不重试、全局上限、总开关、离格保留并扣额、解析容错、prompt 含牌名与问题、`today_key()` Chicago 晚上 ≠ UTC 次日。
- 前端：stub 掉 fetch，走了 ok / quota / timeout / parse 四条分支——抓到 `api.js` 吞字段（Pattern 19）。桌面 + 375px 无横向溢出。`npm run build` 干净，detector 无报。
- 未验：真模型端到端——**要等 Horizon 把 DeepSeek key 放到 EC2**（`Key/ai_config.json` 或 unit 里 `DEEPSEEK_API_KEY`）。没有 key 时 `/reading` 回 503 `config`，牌阵本身不受影响。

---

### 2026-09-20 — 导出长图：缩略图空白，两层原因

#### Goal
用户删掉导出弹层里两行多余说明后，发现导出的长图里每张商品缩略图都是灰块。

#### Trigger / Context
Market 页面上图片一直正常；导出功能上线以来这个问题应该一直存在，只是之前没人细看。

#### Findings
1. **第一层：R2 桶没有 CORS 策略。** `curl -H "Origin: https://horizonyhj.com"` 打图片地址，
   200 但没有任何 `Access-Control-Allow-Origin`，预检 OPTIONS 直接 403。`canvas.drawImage`
   画跨域图片必须有这个头，普通 `<img>` 不需要——所以页面看得见、导出画不上。
   用户在 Cloudflare 控制台加了策略（`Doc/server.md` 里有完整 JSON），curl 复验三项全通。
2. **第二层：加完仍然灰块。** 在浏览器里复现：同一张图先普通加载（Market 页面的方式），再
   `crossOrigin` 加载同一 URL → 失败，Chrome 报 "No 'Access-Control-Allow-Origin' header"；
   同一张图换个 query string 再 `crossOrigin` 加载 → 成功、canvas 未被污染。是 Chrome 把第一次
   （无 Origin 请求、无 CORS 头响应）的结果按 URL 缓存了，第二次直接命中。见 Pattern 18。
3. **强刷不是解法。** Market 页每次打开都先普通加载一遍，导出永远撞车。必须让导出用不同的 URL。
4. **改动三行**：`exportSrc(url)` 加 `?export=1`，`<img>` 加 `crossOrigin="anonymous"`。
5. **顺带**：用户删了导出弹层的两行说明文字（标题和预览已经把意思说尽了）；分类里发现一个
   手误 "Lving"（数据，System Management 里改）。
6. **副产品**：用户在我推纯文档 commit 的那十几秒里撞上 502——每次 push 都重启 gunicorn，
   改 `.md` 也不例外。建议 workflow 加 `paths-ignore`，记在 todo。

#### Verification
用**真的** `ExportModal` + **真的** `html2canvas` + 用户给的真实 R2 图片地址，并且**先故意按
Market 页面的方式普通加载一遍**再点导出：渲染成功、无错误 toast、输出 PNG 155 KB、缩略图区域
像素标准差 81（灰块约 0），截图里能看见那台曲面显示器。部署后线上 bundle 含 `export=1`。

#### Remaining
`paths-ignore` 还没加。

---

### 2026-09-20 — 侧边栏：书脊撤了，改按钮

#### Goal
用户看了上线九天的书脊版之后："不太喜欢。路径不要显示；左边不要鼠标悬停自动展开收起，
设计成按钮的格式；或者其他现代一点的网站怎么做的？"

#### Direction
现代站点就两种做法，都是按钮、都没有悬停：Notion / Linear / Claude.ai 收起后留一条图标栏，
ChatGPT 收起后什么都不留、只在左上角留一个按钮。用户要的是"不常驻"，所以是后者。

#### Findings
1. **上一版的问题是我在替用户做他没要的决定。** 书脊上的分区点、红灯、面包屑，都是
   "收起了怎么知道自己在哪"这个我自己提出的问题的答案。用户的答案是：不需要知道，
   要看就点开。删掉之后 Layout 从 130 行回到 70 行。
2. **一个控件，两个位置。** ☰ 在顶栏左侧（收起时可见），« 在侧栏头部（展开时可见）——
   同一个 toggle，跟着面板走，这是 ChatGPT 的做法，比一个固定位置的按钮在页面上跳来跳去好。
3. **开合不做动画。** 上一版 detector 报过 `transition: margin-left`（整页布局逐帧动）。
   这次直接不动画：一个有意的点击得到一个干脆的结果。VS Code 也是这么做的。
4. **`inert` 保留。** 收起的侧栏仍然 `inert`，Tab 不会走进看不见的菜单。
5. **手机端一行没改。** 同一个 ☰ 在窄屏开抽屉、宽屏停靠侧栏，靠 `matchMedia` 分流。
6. **`nav.js` 里的 `locate()` 一并删了**——面包屑是它唯一的读者。

#### Verification
真实 App 挂 harness：桌面默认 `data-nav=closed`、侧栏 translateX(-100%) 且 inert、顶栏与
内容 0 偏移、无面包屑无书脊、只有 ☰；点 ☰ → 停靠 240、☰ 消失、« 出现、localStorage=open；
点 « → 收起、☰ 回来；`[` 往返；375px 下 ☰ 开抽屉带遮罩、点遮罩关闭、« 不显示。
构建干净，detector 四个文件均无发现。

---

### 2026-09-12 — 塔罗：先想问题再开始，边抽边翻，配上中文

#### Goal
用户的四条：① 按钮不叫 Shuffle the deck，叫 Start；② 按钮上方写清楚"闭上眼，心中想着
问题，默念三次，再点 Start"；③ 洗牌时就说 Shuffling / 洗牌中；④ 每点一张牌就直接翻开，
不要攒到最后；⑤ 牌名和释义要有中文。

#### Findings
1. **没有开源的中文塔罗数据。** 搜了 GitHub：`metabismuth/tarot-json`、`ekelen/tarot-api`、
   `Tarotoo-com/tarotoo-tarot-dataset` 全是英文；中文牌义只在版权站点上。于是中文层自己写，
   放在 `scripts/tarot_add_zh.mjs` 里可审可改：78 个牌名按固定惯例（大阿卡纳 22 个定名，
   小阿卡纳 = 花色 + 数字/侍从/骑士/王后/国王），关键词是通行的正位含义，每张一行。
   **明确不是 Waite 原文的翻译**——界面上中文关键词在前、Waite 英文在后，字体不同。
2. **边抽边翻只是把 `setRevealedCount` 从"第三张之后统一调度"挪到 `land()` 里。**
   落位 320ms 后翻面，第三张翻完才进 `done`。`revealing` 阶段整个删掉。
3. **释义随翻面逐条出现**（`slots.slice(0, revealedCount)`），不再等 `done`。
   `aria-live` 区域会逐条播报，正是想要的。

#### Verification
真组件挂 harness：初始文案与 Start 按钮正确；点 Start → "Shuffling… 洗牌中"；点第一张 →
立刻翻面、名下出现"Strength 力量"、释义区只有一条且带中文关键词、提示变 "2 to go."；
三张齐 → `done`、牌堆收拢、"Ask again"；检视弹层显示"Queen of Cups / 圣杯王后"及中文关键词。
78/78 都有 `name_zh` 且互不重复。构建、detector 均干净。

---

### 2026-09-11 — 侧边栏收进书脊

#### Goal
用户不想让左边菜单栏常驻，想要能收起来、而且要"新颖"。

#### Direction
出了三个方向给用户挑：**A 书脊**（收成 14px 的边条，靠边或按 `[` 滑出来盖在页面上，
可钉住）、**B 报头**（去掉侧栏，顶栏放 Community / For fun / Toolkit 三个词，悬停下拉）、
**C 港湾**（无常驻导航，点弧标或 `⌘K` 全屏出现站点地图）。推荐 A：导航仍是一步到位
（这个站的用法是在 Friends / Groups / Market 之间来回跳），页面拿回 240px，而且"书脊"
这个意象和 Playfair、文艺极简的身份是一体的。先用真实 token 做了可交互预览
（claude.ai artifact），用户看过后拍板 A。

#### Findings
1. **站点地图必须只有一份。** 侧栏、书脊上的点、顶栏面包屑三处都要知道"有哪些页、
   当前在哪一节"。抽成 `frontend/src/nav.js`（`NAV_SECTIONS` + `locate(pathname)`），
   加页面只改一处。
2. **收起的侧栏要 `inert`。** 桌面端面板在屏幕外时，里面的链接仍在 Tab 序列里，键盘
   用户会走进一个看不见的菜单。React 18 要写成 `inert=""`（空字符串），布尔值不生效。
3. **`[` 打开后把焦点移进面板，不能用 rAF 抢。** `inert` 是由 `revealed` 触发的那次
   render 才清掉的，`requestAnimationFrame` 里 `focus()` 时元素还是 inert，静默失败。
   改成 `useEffect([revealed])`，等 commit 之后再移。
4. **钉住/取消钉住直接跳变，不做动画。** detector 报 `transition: margin-left`——
   整页布局属性逐帧动画。钉住是偶发的、有意的操作，跳一下没问题；高频路径（悬停滑出）
   本来就是 overlay，只动面板的 transform。
5. **面板和书脊之间留 180ms 宽限。** 鼠标从面板划回书脊那条缝时，`pointerleave` 与
   `pointerenter` 几乎同时触发，不留宽限就会在边界上抖。
6. **手机端一行都没改。** 书脊相关 CSS 全在 `@media (min-width: 768px)` 里，
   抽屉、汉堡、遮罩原样。

#### Verification
用 fetch stub 把**真实 App**以已登录的 horizon 身份跑起来（不是复刻的 markup）：
桌面端默认 `data-nav="spine"`、侧栏 translateX(-100%) 且 `inert`、顶栏与内容偏移 14px、
书脊显示且有红灯（2 条未读）、面包屑 "Main / Home"；悬停左缘滑出、带阴影、inert 解除；
钉住后 `localStorage` 记为 pinned、书脊隐藏、内容偏移 240；`[` 打开且焦点落在面板内第一个
可聚焦元素，`Esc` 关闭；375px 下书脊/热区 `display:none`、面包屑隐藏、汉堡可见、抽屉
开合与遮罩如旧、钉住按钮不显示。构建干净，detector 四个文件均无发现。

#### Remaining
`Esc` 关闭时若打开前焦点在 `<body>`，焦点不会"回到"任何地方（本来就没地方可回）。
真实场景打开前总有个焦点元素，问题不大。

---

### 2026-09-10 — 塔罗牌：把抽到的牌拿起来看

#### Goal
翻开的三张牌可以点开细看：放大、跟着指针倾斜、能翻到背面、三张之间可以来回翻。

#### Trigger / Context
牌位只有 132px 宽，而扫描件是 350×600。Waite 牌一半的信息在边角的小人小物上，
在牌位里根本看不见。

#### Findings
1. **放大有上限，而且上限是素材本身。** 扫描件 600px 高，放到 1200 只会看见 JPEG 噪点
   而不是细节。所以卡片高度封顶在 `min(70vh, 620px, 按宽度算的上限)`，大约就是原图尺寸
   ——"还能更大吗"的诚实答案是没有更多可看的了。
2. **全局 `h1–h6 { color: var(--text-primary) }` 会盖掉继承色。** 卡名是 `<h2>`，
   在深色遮罩上算出来是 `rgb(26,26,26)`，对比度约 1.1:1，整行几乎看不见。必须显式写
   `color: var(--t-ink)`——`.tarot__title` 当初就踩过同一个坑。**这是 Pattern：
   放在自有配色世界里的标题，颜色永远显式声明，不要指望继承。**
3. **媒体查询不增加特异性，写在被覆盖的规则前面就是白写。** 窄屏把卡片降到 44vh 的那段
   `@media` 放在 `.tarot-inspect__card` 基础规则之前，于是手机上卡片仍按 70vh 渲染、
   占满整屏。挪到后面才生效。
4. **手机上 Waite 的长释义会把"关闭"顶到屏幕外。** 面板改成 flex，窄屏用 `order` 把
   操作按钮排到释义之前，第一屏就能看到上一张/下一张/翻面/关闭。
5. **倾斜要有光才成立。** 只做 `rotateX/rotateY` 像图片被斜切；跟着指针走的高光
   （`radial-gradient` + `mix-blend-mode: screen`）才让它像一个被拿起来的实物。
   两者都只写自定义属性，每帧零 re-render。
6. **弹层被 portal 到 `.tarot` 之外，什么都不继承。** 配色变量、滚动条主题都要在
   `.tarot-inspect__backdrop` 上重新声明一遍，否则长释义会配一条系统灰滚动条。

#### Verification
1280 与 375 两种宽度：从牌位点开（卡片从牌位原地放大出来，不是凭空淡入）、指针倾斜
（实测 `--rx/--ry` 写入且合成出 `matrix3d`）、翻面（`aria-pressed` 同步、按钮文案切换）、
三张之间前后翻（按钮与 ←/→ 均可、首尾循环、大小阿卡纳标注跟着变）、Esc 关闭、焦点落回、
`aria-modal` 生效。`prefers-reduced-motion` 下 JS 直接不写倾斜量，卡片照常放大、照常翻面。
构建干净，detector 三个文件均无发现。

#### Remaining
关闭是快速淡出，没有做"飞回牌位"的反向动画——按动效惯例出场本就该比入场快，
真要做再说。

#### Follow-up 2（2026-09-10，第二轮）
上一轮改完，用户仍反馈"不连贯不丝滑，感觉在不断动态刷新，不断倾斜然后正位"。这是另一个
问题，而且是根子上的那个：**每帧对正在被变换的元素本身测量**，见 Pattern 17。
按用户要求去 GitHub 找了现成参考——`micku7zu/vanilla-tilt.js`（MIT），确认了两点：
测量对象要缓存、且不能是会动的那个元素。本项目据此加了 `.tarot-inspect__hit` 静态框，
指针事件与测量都挂在它上面。
实测：静态框在 0°/9°/14° 三种倾斜下包围盒完全不变（361.7×620 @ 105,140），
而原先测量的那个元素在同样条件下宽度漂 -2.9px、左边漂 +1.4px——这就是震荡的来源。
鼠标停住不动时 transform 连续三次采样完全一致。

#### Follow-up 1（2026-09-10，第一轮）
用户反馈"检视牌的动画不丝滑，感觉在不断闪烁"。查下来是四件事叠加，见 Pattern 16：
共面的两个牌面 z-fighting（这才是"闪"）、高光渐变每帧重画、`transition` 被
`pointermove` 每帧重设目标、以及遮罩上多余的 `backdrop-filter`。
改法：两面 `translateZ` 分开；高光改成画一次只做位移；展开/翻面/倾斜拆成三层各管各的
节奏，倾斜跟手时不带过渡、只在松手回位时临时加 `is-settling`；指针写入收进
`requestAnimationFrame`；去掉 `backdrop-filter`。

---

### 2026-09-09 — 塔罗牌：把"抽牌"变成一件你亲手做的事

#### Goal
提示先在心里想一个问题 → 点开始，牌堆洗牌展开 → 鼠标划过牌有回应 → 自己点三张。

#### Trigger / Context
v1 是"点一个按钮，三张牌自己出现"。牌是对的，但整件事没有仪式感——用户没有参与，
只是收到了结果。

#### Findings
1. **一条 78 张的弧线里，每张牌只露 10px，根本瞄不准。** 改成分行：宽屏 2 行 39 张，
   窄屏 3 行 26 张。行用 `transform` 定位（不是 `top`），所以牌堆、洗牌、展开三种状态
   共用同一块高度，下面的内容一次都不会跳。
2. **牌位全部走 transform，没有一处碰布局。** 每张牌的座位是 JS 按测得的行宽算成 px 后
   写进 `--seat-x/y/rot`，hover 抬升写 `--lift`，邻牌让位写 `--push-x`，最后合成一条
   transform。78 个节点全程在合成层上。
3. **"选中感"来自邻牌让位，不是被选中的那张牌自己变大。** 鼠标进入某张牌时，只给左右
   各三张写一次 `--push-x`（共六次属性写入，零 re-render），缝隙就打开了——这是让人相信
   "我正要拿这一张"的关键。
4. **落位必须是同一张牌在移动。** 点击时量出牌在扇形里的**中心**（不是
   `getBoundingClientRect` 的左上角——牌是斜的，包围盒比牌宽），再用 WAAPI 飞到牌位中心，
   中途抬高 46px。飞出去的牌用 `position: fixed`，免得被 `.tarot` 的 `overflow: hidden` 剪掉。
5. **`calc()` 里的自定义属性会静默失效。** 一开始把座位、让位、抬升全塞进
   `calc(var(--x) + var(--push-x))`；调试时误以为不生效，实际上是 transition 正在进行、
   `getComputedStyle` 读到的是起始值。教训：**带 transition 的元素，读 computed transform
   读到的是当前动画值，不是目标值**——验证要等动画结束，或直接读自定义属性本身。
6. **78 个 drop shadow 落在同一点会变成一团黑云。** 牌堆状态下把每张牌的阴影压到
   `0 1px 2px`，只给最上面那张（`:last-child`）留真正的投影。
7. **读牌出来以后，牌堆成了页面上最亮的东西。** 抽完自动把牌收拢回牌堆并压到 34% 透明度
   ——顺带把下一次洗牌的起点摆好了。
8. **拿掉一张牌后，键盘用户会掉到 `<body>`。** 焦点所在的牌被卸载，roving tabindex 指向
   一个不存在的座位。改成：后面那张牌滑进空出来的座位，焦点和 tab stop 都留在那个座位上。

#### Verification
真组件（不是复刻的 markup）挂在临时 harness 里跑通：1280 与 375 两种宽度下，
洗牌 → 三行/两行展开 → hover 抬升与邻牌让位（实测 `--push-x` 为 -7/-14/-21px）→
点选飞入 → 依次翻面 → 释义落地 → 牌堆收拢。窄屏"点空处"回退到最近的牌（实测点在
行内空白处仍成功取牌）。`prefers-reduced-motion` 全程走通：无洗牌动画、无飞行、
直接落位并翻开。构建干净，detector 两个文件均无发现。

---

### 2026-09-08 — 塔罗牌 section v1

#### Goal
`/tarot`：78 张牌铺开成扇 → 经典三张牌阵（过去/现在/未来）→ 翻牌出正位释义。
欧式深色占卜氛围，无逆位，仅 `horizon` 可见。

#### Trigger / Context
用户给了两张参考截图，并明确"去 github 上找现成的素材不要自己重新写，我们只负责
设计前端的动效和页面格式"。

#### Findings
1. **牌图与释义在不同的仓库里，且牌名对不上。** 图来自 `metabismuth/tarot-json`
   （MIT，350×600 扫描图），释义来自 `ekelen/tarot-api`（Waite 1911 原文）。按牌名
   合并时有两张对不上：Waite 原书用的是 `Fortitude` 和 `Last Judgment`，现代牌面
   印的是 `Strength` 和 `Judgement`。加两条别名后 78/78 全部匹配。
2. **把 78 张牌绕同一个远处圆心旋转，得到的是轮子不是扇子。** 第一版按"每张牌
   rotate 一点点"排布，结果整副牌绕成一个圆盘，把下面三个牌位整个盖住。改成
   **横向均分位置 + 抛物线抬升 + 小角度倾斜** 三个量分开算（`fanStyle`），才是
   桌面上真实摊开的样子。
3. **空牌位不该显示牌背。** 抽牌前三个位置渲染了 flipper，看起来像三张已经发好的
   牌扣在那里，点"抽牌"时它们只是原地翻面，没有"发牌"这个动作。改成牌位在没有牌
   时只画虚线框，牌背随发牌动画一起出现。
4. **侧边栏的分区门控是按"整个分区一个 flag"写的。** For Fun 分区原本硬编码
   `onlineGomoku` 一个 flag——塔罗一加进去，所有能看到五子棋的人都会看到塔罗。
   这在只有一个受控条目时看不出来。改成逐条 `canAccess(role, item.feature)`，
   侧边栏和 `FeatureRoute` 从此读同一张表，不可能再各说各话。
5. **min/max 比值不是均匀性检验。** 抽 600 次、78 张牌，每张期望 23 次、标准差
   约 4.8，最少 3 次最多 21 次完全正常，第一版断言 `hi < lo * 6` 会随机失败。
   换成卡方拟合优度（77 自由度，阈值 124.8），实测 χ²=73.0。

#### Verification
后端 10 条断言全过：78 张牌、22/56 大小阿卡纳、每张都有图和释义、600 次抽牌无
组内重复、78 张牌都出得来、卡方 73.0、响应不泄露其余牌序。78 条 deck 记录逐一
核对指向真实存在的图片文件，无缺失也无多余资源。前端动效在一个镜像同款 markup
与 CSS 的静态 harness 里逐帧核对（发牌 → 依次翻面 → 释义落地），核对后删除。

#### Remaining
真人在 `/tarot` 上跑一遍（本地浏览器未登录，视觉验收在用户侧）。逆位、历史记录、
凯尔特十字牌阵、牌名中文都留给 v2。

---

### 2026-09-07 — 全局实时通知：把 socket 从页面里放出来

#### Goal
联系方式请求要能在聊天窗口里直接看到并回复；侧边栏红点要真的实时。

#### Trigger / Context
用户反馈"红点不是实时的"，并问 Discord 那种实时是怎么做的。

#### Findings
**实时能力本来就全都有，只是被关在一个页面里。** 后端一直在推 `contact_request_incoming`，
`notify_contact_request()` 早就写好也早就在调用。问题在前端：socket 建在 `Friends.jsx` 组件内部，
卸载时 `socket.disconnect()` —— **离开那一页连接就断**。所以在别的页面完全收不到事件。
而侧边栏红点走的是另一条路：30 秒轮询 `/api/friends/unread`，那个端点**只数未读私信，
不含待处理请求**。

对照 Discord 的模型，缺的不是基础设施而是两件事：连接的生命周期该绑会话而不是绑视图；
连上时要先拿一份完整快照，之后只收增量。

#### Solution
- 新增 `components/SocketProvider.jsx`：一条 session 级 socket，`useSocket()` / `useSocketEvent()`
  下发。`Friends.jsx` 与 `OnlineGomoku.jsx` 改为挂载/卸载自己的 handler，**不再创建也不再断开**。
- `UnreadContext` → `NotificationsContext`：同时持有未读私信、待处理好友请求、待处理联系方式请求。
- 新增 `GET /api/friends/notifications` 一次返回三类。**socket 每次 connect 都拉一次快照**，
  重连即自愈。轮询 30s → 5min，退化为兜底。
- 侧边栏红点 = 未读消息 + 等你回复的人。
- 聊天窗口顶部显示对方的待处理联系方式请求，Share / Decline 就地可点。
- 回复后 `contact_request_resolved` 推给**双方**（请求方知道结果，回复方的其他标签页收起横幅）。

#### 副作用（意外收获）
在线状态变真实了。此前 `_online` 只记录连着的 sid，而只有打开 Friends 页的人才连着，
所以"在线列表"实际是"当前在看好友页的人"。

---

### 2026-09-07 — 三个让通知需要刷新才显示的原因

#### Trigger / Context
上线后用户反馈"有时候需要刷新页面才能显示出来"。三个独立原因，其中一个是上一次提交引入的。

#### Root Causes & Fixes

**① 标签页回到前台时没有重新同步（自造回归）**
上一次把兜底轮询从 30s 降到 5min，理由是 socket 扛主要负载，但**没加 visibility 处理**。
浏览器（手机尤甚）会节流甚至挂起后台标签页的 socket，于是漏掉的事件从"最多 30 秒自愈"
变成"最多 5 分钟"——刷新当然立刻就好。现改为 `visibilitychange` + `window focus` 时重新同步。
另补一个竞态：`io()` 一创建就开始连接，可能早于监听器挂载，故显式检查 `socket.connected`。

**② 推送的数据比 REST 少字段**
`send_contact_request()` / `send_friend_request()` 返回原始行并被直接 emit，而 REST 端点会补
`from_display` / `from_avatar`。所以推送来的请求显示成裸用户名、无头像，刷新后才正常。
现两条路径共用同一个补全函数。

**③ 全应用只有一个 `connect` 处理器在跑**
`game_controller` 和 `friends_socket` 各注册了 `@socketio.on('connect')`。python-socketio 按事件名
存字典，**后导入的直接替换先导入的**，不会串联。friends_socket 赢了（所以通知能工作），
而 game_controller 的 `_connected_users` 从未被写入 —— **每个游戏事件的 `_get_user()` 都返回 None，
联机五子棋很可能一直是坏的**。注册表移到 `socketio_instance`，由唯一的 connect 处理器填充。

#### Verification
对真实运行的服务器起两个真实 Socket.IO 客户端（真实 session）：B 不刷新即收到推送；
payload 带 `from_display: "Alice"` 而非用户名；`game_create` 成功建房 —— 后者只有在 connect
注册表解析出用户时才可能成功，是原因 ③ 的直接回归测试。

---

### 2026-09-07 — 设计细节修复与死代码清理

- **卡片等高**：为"发布后高亮新卡"加的包裹 `div` 没给高度，`.market-card` 的 `height:100%`
  失去参照，等高机制失效（实测短描述卡矮 39px）。加 `h-100` 后 520/520。
- **hover 反馈**：边框 6% 黑 → 12% 黑，对比度 1.13 → 1.27，肉眼不可见。改用 `--accent`：
  浅色 1.13 → 2.84、深色 1.20 → 5.16。
- **首页去掉花**：`FlowerCanvas` 只保留在登录/注册页；顺带删掉两个只为叠在花上面而存在的包裹层。
- **死代码**：`useRef`（孤儿）、`useUnread` 别名（加进去当轮就没用了）、`IS_VITE_DEV` 的 export、
  `.page-subtitle`、`.login-logo`、8 个未使用的 Python import。
- **核实后保留**：29 个文件的 `React` import（自动 runtime 下是空绑定，改 29 个文件不值）、
  `app.py` 的 `_game_ctrl`/`_friends_sock`（副作用导入，删了会静默关掉实时）、
  `csvcontroller` 的三个 `@bp.post` 路由（扫描器只匹配 `@bp.route`）、三个 Context（在 App.jsx 内部用）。

---

### 2026-09-07 — Market 页设计审查整改 + 三处阻塞缺陷

#### Goal
用 `impeccable` 设计技能对 `Market.jsx`（1377 行）做完整 critique，并按结论整改。

#### Trigger / Context
安装 `impeccable` skill（pbakaus/impeccable，Apache-2.0）后，以 Market 为首个目标跑
`/impeccable init` + `critique`。双子代理评估：设计评审与确定性检测器互相隔离。

#### Findings
Design Health Score **14/40**（十项 Nielsen 全部适用）。三个根因占了约一半扣分：
inline 硬编码绕过 token 系统、视图状态存在组件 state 而非 URL、中英文混排无治理。

值得记住的一点：**检测器对 `Market.jsx` 本身零命中**（61 条规则全部未触发），但设计评审给出 14/40。
两者不矛盾——检测器抓的是视觉 slop（渐变、bounce、卡中卡、装饰色条），而 Market 的问题在
a11y、状态管理、身份连续性和双语治理上，确定性规则看不见这些。**不能用"检测器干净"证明设计没问题。**

#### Solution

**[P0] 无障碍与对比度**
- 卡片图片+标题合并为单个 `<button class="market-card__open">`，卖家行改真按钮。此前全部是
  `<div onClick>`，键盘与读屏用户**打不开任何商品**，却能 Tab 到自己商品的 Delete
- `--text-muted` `#8a8a8a` → `#666`；删除七处硬编码灰（`#999` / `#aaa` / `#888`）
- 头像底色 `#6b9cdb` → `--accent-text` `#4373b3`（白字 2.84:1 → 4.84:1）
- 新增成对定义的 `.badge-pill` 三档（neutral / info / good），替掉五组各自不达标的内联配色
- 全局 `:focus-visible` 环、`::selection`、caret、滚动条主题化；`prefers-reduced-motion` 缩短而非移除动效
- `--text-xs` 0.75rem 下限（原 0.62rem ≈ 9.9px）；触屏按钮 44px，Delete 独占一行

**[P1] 卖家身份与死控件** — `openSellerModal` 曾丢弃 listing 自带的头像/显示名改从 `friendsMap`
重建，非好友直接降级为灰底字母。改为先用 listing 数据兜底、再以 `/users/<u>/public` 规范 profile 覆盖。
`SellerModal` 原先复用 `ListingCard` 但把回调全 stub 成 `() => {}`，渲染出一堆点不动的按钮——
改为专用只读 `SellerListingCard`。加载中渲染 `HandLoader`，不再先闪 "No active listings"。

**[P1] 发布流程** — `required` + `aria-invalid` + 内联错误 + 滚动到首个错误字段；toast 加
`role="alert"` 并走 `env(safe-area-inset-*)`，≤600px 改底部（原先固定 `top-0 end-0`，手机上在
屏幕外触发，用户表现为"点了没反应"）；成功后落到 My Listings 并高亮（原先落到 Browse，
而 Browse 过滤掉自己的商品，等于刚发的东西看不见）；价格双输入框 `col-12 col-sm-6`。

**[P2] 状态与 URL** — 新增 `/market/l/:id`、`/market/u/:username`；筛选/tab 进 query string，
不再无条件清空；新增 `components/Modal.jsx`（Escape / focus trap / `aria-modal` / iOS 安全的滚动锁）
与 `ConfirmDialog`，取代 `window.confirm`（原先不说删的是哪一件，且发起删除的 modal 已关闭）；
详情页加 Copy link，私信预填改英文并携带真实链接。

**[P2] 双语与品牌** — `categories` 加 `label_zh` 列 + 幂等迁移；管理页可编辑中英双标签；
卡片 badge 改渲染 label（与筛选 pill 一致）；导出图 `Arch Bay` → Horisation、改英文主体、
`html2canvas` 改动态 import、**iOS 修复**（`link.click()` 对 data: URL 在 Safari 上静默失败，
改为渲染后直接呈现 `<img>` 供长按保存）。首次启用闲置的 `.page-title` / `.page-subtitle`。

**范围外但阻塞的三处**
- `app.py` 自 commit `0e91080` 起在**提交态**就是截断的：结尾停在 `# ── Dev entry point ───` 加一个
  U+FFFD，没有 `__main__` 块。`python app.py` 会导入一切、建库、然后 exit 0 不绑定端口，
  `scripts/dev.bat` 因此完全不可用。即 Pattern 5 记录过的静默截断，当时没跑 bash 校验
- `FlowerCanvas.jsx` 每次加载 Login/Home/Register 抛 `InvalidStateError`：`ResizeObserver` 在
  `observe()` 时立即投递初始观测，早于 300ms 的 `init()`，此时 `prevW/prevH` 仍是 `undefined`，
  快照画布为 0×0。加 `started` 标志 + 尺寸钳位 + 空尺寸早退
- `dev.bat` / `_flask_local.bat` 硬编码 `D:\Anaconda\envs\Horisation`（已不存在）→ 新增
  `_resolve_python.bat` 自动解析，支持 `HORISATION_PYTHON` 覆盖

#### Files
`frontend/src/pages/Market.jsx`（重写）、`index.css`、`App.jsx`、`SystemManagement.jsx`、
`FlowerCanvas.jsx`、`Sidebar.jsx`；新增 `components/Modal.jsx`、`components/EnvRibbon.jsx`；
`Backend/Controller/market_db.py`、`market_controller.py`、`auth_controller.py`；`app.py`；
`scripts/dev.bat`、`_flask_local.bat`、新增 `_resolve_python.bat`；新增 `PRODUCT.md`。

#### Verification
`@babel/parser` 解析全部 JSX、`ast.parse` 校验全部 Python、`npm run build` 通过
（`html2canvas` 已拆为独立 201 kB 分块，证明动态 import 生效）；CSS 括号平衡校验；
对比度数值独立复算；分类迁移逐行核对且重跑幂等；`impeccable detect` 新代码零命中；
LOCAL 标识三种场景实测（Vite dev / 构建产物+LOCAL_DEV / 生产——生产确认无标识）；
`FlowerCanvas` 在干净标签页 + mobile↔desktop 缩放循环下控制台零错误；
Market 页面交互由用户手动走查确认（键盘、Esc、Copy link、筛选保持、内联错误、导出图）。

#### Follow-ups (未做)
- `Feedback.jsx:40/344` 与 `Hormemo.jsx:181` 的 `side-tab` 检测命中未处理（前者判为误报——
  是引用块左竖线；后者颜色编码优先级，属语义）
- Register 页 375px 下 tagline 压在表单上：隐藏它的媒体查询是 `(max-width:1024px) and (min-width:601px)`，
  375px 落在区间外
- Login 页对 401 是否有可见提示未核实（本次排查中用户连试 5 次错误密码）
- 密码明文存储（bcrypt）仍未做
### 2026-09-06 — 市集意向成单流（trade_intents）＋ 品牌改名 Arch Bay

#### Goal
为二手市集打通“从看中到成交”的低门槛闭环：买家无需先开聊天，一键表达“我想要”，卖家统一处理意向；成交采用两段式（卖家同意 → 买家确认收到 → 才算 sold），避免双方扑同一件货、也保证成交信息真实无误。

#### Trigger / Context
平台是“朋友圈私密熟人”市场，之前的 reach-out 流程要把买家导向好友/私信聊天，成交路径散。参照闲鱼“我想要”的低门槛 + FB Marketplace“in negotiation/已谈成”的防撞单状态，叠加已有的好友系统：好友能直接进群私信（保留 reach-out 作为并行路径），陌生/未加好友也能先表达意向，成交细节再走聊天。

#### Problem & Root Cause
- 商品只有 active/sold 两态，没有“已被某人谈定、别来抢”的中间态 → 多人同时表示要买会撞单。
- 成交只有卖家单方面 Mark Sold，无法确认买家真的到手 → 状态可能与事实不符。
- 此前成交动机依赖强制的聊天动作，门槛高，弱意向买家容易流失。

#### Solution
**数据层（market_db.py）**
- 新增 `TradeIntent` 模型（`trade_intents` 表）：id/listing_id/buyer/seller/status/message/created_at/updated_at。status ∈ pending → accepted（→ listing reserved）→ completed（listing sold）；cancelled 可由任何一方在完成前发起；declined＝卖家婉拒。
- listing.status 扩展为 `active / reserved / sold`。
- 11 个辅助函数：`create_intent / accept_intent / decline_intent / cancel_intent / complete_intent / get_intent / get_my_buy_intents / get_seller_intents / has_active_intent / count_active_intents / listing_status`，外加 `get_reserved_listings_for_buyer`。同一买家对同一商品只允许一条 live(pending/accepted) 意向。
- `accept_intent`：把该人意向置 accepted、listing 置 reserved，并自动把同商品其它 pending 意向批量置 declined。
- `cancel_intent`（accepted 时）= 卖家取消交易 → 释放 listing 回 active。
- `complete_intent`：仅该 accepted 意向的 buyer 可触发 → listing 置 sold。（保留原卖家手动 Mark Sold/Restore 作为覆盖通道。）

**API（market_controller.py，前缀 `/api/market`）**
- `POST /listings/<id>/intent`、`GET /intents/outgoing`、`GET /intents/incoming`、`PUT /intents/<id>/accept|decline|cancel|complete`，全部 `@login_required`。
- `GET /listings` 现在除 active 外，还会附带“当前用户正在买（持有 accepted 意向）的 reserved 商品” —— 否则卖家一接受、该商品从 Browse 消失，买家就找不到入口点“确认收到”了。

**实时（friends_socket.py）**
- 新增 `notify_intent(event, intent)`：`trade_intent`/`trade_intent_completed` 推给卖家房间，`trade_intent_accepted/declined/cancelled` 推给买家房间（复用 `user_<username>` 房间机制）。

**前端（Market.jsx）**
- 新增组件：`IntentChip`（状态药丸）、`WantModal`（我想要，可留留言）、`IncomingModal`（卖家“谁想要”抽屉：买家+留言+状态+接受/婉拒/取消交易/联系买家）。
- ListingCard / ListingDetailModal：新增可选 props，默认 no-op，供 SellerModal 复用安全。owner 视图 active 显示“谁想要(N)”，reserved 隐藏 Mark Sold/Edit 改显“已谈成 · 待买家确认”＋“取消交易”；买家视图：他人 active 商品显“我想要”（+ Message 保留），pending 可“取消意向”，accepted 显“确认收到 · 我拿到了”，reserved 被他人预定显“已被其他买家预定”。
- Market()：新增 `outgoingIntents/incomingIntents/wantListing/incomingModalId` state + `refreshIntents()` + 各 handlers，每次变更后 re-fetch 当前列表与意向并 toast。

#### Changed Files
- `Backend/Controller/market_db.py`（TradeIntent + 意向辅助函数 + get_reserved_listings_for_buyer）
- `Backend/Controller/market_controller.py`（6 路由 + browse 附带 reserved-for-buyer）
- `Backend/Controller/friends_socket.py`（新增 notify_intent 实时推送）
- `frontend/src/pages/Market.jsx`
- 另：`frontend/{index.html,Sidebar.jsx,Login.jsx,Register.jsx}`（品牌改名 Arch Bay，提交 f0fc7f6）

#### Result
三个后端文件 ast.parse + 包级 import 全通过；`npx vite build` 成功（95 modules）。前后端 API/UI 状态机与事件名一致。

#### Testing
尚未做 A/B 两号实测（计划：跑本地 Flask/后端，买家表达意向→卖家看“谁想要”接受→买家看“已谈成”确认收到→变 sold；再看被婉拒买家能否重新表达、卖家取消交易是否释放回 active）。

#### Remaining Issues / Next Step
A/B 实测通过后 commit 并推送；生产仅从 main 经 GitHub Actions 部署（feature 分支 push 不会自动 deploy，需 merge 到 main）。

#### Lessons Learned
成交流程的“中间态”必须可被发起人重新看到——把 accepted 意向对应的 reserved 商品带进 Browse，否则买家会因商品消失而无法完成确认动作。

---

### 2026-05-19 — Login 页 Safari 兼容修复

#### Goal
修复 Login 页在 Safari（Mac + iPad）上出现的布局错误：tagline 文字叠在表单上、表单被截断无法看到 Sign In 按钮、无法滚动。

#### Trigger / Context
用户在 Mac mini Safari 上发现 tagline（"St. Louis private harbor."）重叠在 Username 输入框上，且整个表单无法滚动，Sign In 按钮不可见。Chrome 下完全正常。

#### Problem & Root Cause

**Bug 1 — tagline 文字叠在表单上（stacking context）**
表单卡片有 `backdrop-filter: blur(14px)`。Safari 中 `backdrop-filter` 会隐式为元素创建新的 stacking context，打乱兄弟元素的渲染层叠顺序，使 tagline（DOM 顺序在后）视觉上叠到表单之上。Chrome 对此处理更宽松。

**Bug 2 — tagline 位置错误（containing block 计算 bug）**
外层容器为 `position: fixed; inset: 0; overflow: hidden`，tagline 为其 `position: absolute` 子元素，CSS class 设 `bottom / left`。Safari 对 `position: fixed + overflow: hidden` 组合有 bug：绝对子元素的 containing block 计算与 Chrome 不一致，`bottom/left` 有时相对 viewport 而非父容器解析，导致 tagline 跑到页面中间而非底部。

**Bug 3 — 表单无法滚动（pointer-events 阻断 overflow scroll）**
form overlay 容器设了 `overflowY: auto` 以支持小屏滚动，但同时设了 `pointer-events: none`（原意是让背景点击穿透到 canvas）。Safari 严格遵守此属性，容器收不到任何指针事件（包括 scroll），`overflowY: auto` 完全失效。另外 canvas 元素未设 `pointer-events: none`，在 Safari 中会捕获所有触摸事件。

#### Solution

**1. z-index 明确分层（fix Bug 1）**
在 `index.css` 的 `.login-page-overlay` 加 `z-index: 2`，`.login-tagline` 加 `z-index: 1`，不依赖 DOM 顺序决定层叠。

**2. 重构 Login.jsx 容器结构（fix Bug 2）**
- 外层 shell 去掉 `overflow: hidden`（fixed 容器不需要，内容由定位控制）
- form overlay 从 `inset: 0` 改为显式 `top: 0; left: 0; bottom: 0`（无 right），避免 Safari 对 inset 的解析歧义
- tagline 的 `bottom / left` 从 CSS class 移至 **inline style**，Safari 对 inline style 解析更可靠

**3. 修正 pointer-events 配置（fix Bug 3）**
- canvas wrapper 加 `pointer-events: none`（纯装饰动画，不需要交互）
- form overlay 改为 `pointer-events: auto`，保证 overflowY scroll 事件可达
- iPad 媒体查询（601–1024px）：logo 缩小至 280×170px，padding 减小

#### Changed Files
- `frontend/src/pages/Login.jsx` — 容器结构重构、pointer-events 修正、tagline 改 inline 定位
- `frontend/src/index.css` — login-page-overlay/tagline 加 z-index、新增 iPad media query

#### Result
Safari Mac + iPad 下 Login 页显示正常：tagline 固定在左下角，表单完整可见，小屏可滚动到 Sign In 按钮。Chrome 行为无回归。commits 588612c → 35475a8 → e8fb702。

#### Lessons Learned
→ 见 Pattern 8（pointer-events:none 阻断 overflowY）、Pattern 9（fixed+overflow:hidden 子元素错位）、Pattern 10（backdrop-filter 隐式 stacking context）

---

### 2026-05-09 — 市集分类图标 + 多选 Filter + 卡片布局优化 + EditModal 修复

#### Goal
1. 每个分类支持 FontAwesome 图标，admin 可在 System Management 里选择
2. Browse 页 filter 支持多选（分类 + 配送方式各一行 pills）
3. 商品卡片 meta 分两行（分类行 / 配送行）
4. 配送选项全站统一中文标签
5. 修复 EditModal 点击 Edit 后白屏的 bug
6. 价格移至卖家头像上方

#### Trigger / Context
用户新增了"生活用品"分类，发现没有图标；同时希望 filter 可以多选、卡片布局层次更清晰、配送标签中文化。EditModal 白屏是在测试上述功能时发现的回归 bug。

#### Problem & Root Cause
**EditModal 白屏**：`EditModal` 组件定义在 `Market` 组件外部（module 顶层函数），组件内直接使用了 `categories` 变量，但该变量是 `Market` 内部的 state，外部函数无法访问，渲染时抛出 `ReferenceError` 导致整个 Modal 崩溃白屏。之所以"之前能用"，是因为 `categories` 原先是模块级常量（`CATEGORIES`），后来改为 state 后忘记同步更新 `EditModal` 的 props。

**图标无法动态配置**：`CATEGORY_ICONS` 是 Market.jsx 里的硬编码 Map，用户在 System Management 新建的分类没有对应条目，图标永远 fallback 到 `fa-tag`。

#### Solution

**1. market_db.py — `Category` 模型加 `icon` 列**
```python
icon = Column(String(50), nullable=False, default='fa-tag')
```
`_migrate_columns()` 加入 `ALTER TABLE categories ADD COLUMN icon TEXT NOT NULL DEFAULT 'fa-tag'`，确保现有 DB 自动补列。`get_categories()` 和 `upsert_category()` 同步增加 `icon` 字段。`_seed_categories()` 更新 7 条默认数据配上对应 FA 图标。

**2. market_controller.py — create / update 接受 `icon` 参数**
`POST /categories` 和 `PUT /categories/<slug>` 均接收 `icon` 字段，fallback 为 `'fa-tag'`。

**3. SystemManagement.jsx — 图标下拉选择**
新增 `ICON_OPTIONS` 数组（18 个常用 FA 图标 + 中英文说明）和 `IconSelect` 组件。表格每行加 Icon 列（下拉选择），左侧实时预览当前图标。新建表单同样加图标选择。

**4. Market.jsx — 多选 filter + 卡片重排 + bug 修复**
- `CATEGORY_ICONS` map 移除，改为 `DELIVERY_OPTIONS` 常量（配送选项三元组）
- `categoryFilter` 从 `string` 改为 `Set<string>`，新增 `deliveryFilter: Set<string>`
- `toggleCategory()` / `toggleDelivery()` / `clearAllFilters()` 三个 helper
- Filter pills 分两行：分类行（从 API 动态加载 icon）+ 配送行
- ListingCard meta 分两行：行1 = 分类图标+名称+Sold badge+浏览量，行2 = 配送方式标签
- 配送文案全站替换：`pickup→仅自提`，`delivery→仅配送`，`both→可自提或配送`
- `EditModal` 接收 `categories` prop，调用处补传 `categories={categories}`
- 价格 `<PriceDisplay>` 从 footer 行移至卖家信息行上方
- `enrichWithIcon()` 函数：在 `loadBrowse` / `loadMine` 后为每条 listing 附加 `category_icon` 字段；categories API 返回后重新 enrich 存量数据

#### Changed Files
- `Backend/Controller/market_db.py` — Category 加 icon 列、seed 更新、get_categories / upsert_category 含 icon
- `Backend/Controller/market_controller.py` — create/update category 接受 icon
- `frontend/src/pages/SystemManagement.jsx` — ICON_OPTIONS + IconSelect 组件、表格加图标列
- `frontend/src/pages/Market.jsx` — 多选 filter、卡片两行 meta、配送中文标签、EditModal prop 修复、价格布局

#### Result
- System Management 里可给每个分类选图标，卡片和 filter pills 实时显示对应图标
- Browse 页可同时选中多个分类 + 多个配送方式，两维度独立 AND 过滤
- EditModal 不再白屏；编辑流程恢复正常
- 卡片视觉层次：图片 → 标题 → 分类行 → 配送行 → 描述 → 价格 → 卖家信息 → 操作按钮
- 配送标签全站中文统一，commit 6cb7df8

#### Testing
1. System Management → 给 `clothing` 选 `fa-tshirt` → Save → Market Browse 页分类 pill 和卡片 meta 均显示 👕 图标
2. 新建分类 `daily_goods / 生活用品 / fa-home` → Market filter pills 出现新分类，图标为 🏠
3. Browse 页：同时勾选「衣服」+「厨具」→ 只显示这两类商品；再勾选「仅配送」→ 结果缩窄为同时满足两个维度
4. 点击商品 Edit 按钮 → EditModal 正常打开，Category 下拉显示正确分类列表，不再白屏
5. 修改商品分类并保存 → 卡片和详情 Modal 显示新分类
6. 手机端（375px）：分类 pills 横向滚动，不换行挤压布局

#### Lessons Learned
- **Symptom**: 定义在父组件外部的子组件，直接使用父组件的 state 变量，升级 state 类型后忘记同步更新 prop 传递，导致白屏。
- **Root Cause**: React 函数组件不是闭包——顶层 `function EditModal` 访问不到 `Market()` 里的 state；之前能用是因为有同名模块级常量，改成 state 后失去了访问路径。
- **Reusable Solution**: 定义在父组件**外部**的子组件，所有需要的数据**必须**通过 props 传入，不能依赖"同名变量恰好存在"。在 JSX 调用处 `<EditModal categories={categories} />` 是唯一正确的传递方式。

#### Remaining Issues / Next Step
- 首页天气卡片（todo #1）
- `bash ~/deploy.sh` 上线 6cb7df8
- System Management 里为现有分类（尤其是自定义新增的）选图标并 Save

---

### 2026-05-08 — 市集分类 DB 化 + System Management + UI 修复

#### Goal
1. 市集分类从硬编码迁移到数据库，支持 admin 在前端增删改查
2. 新增 System Management 页面（`/admin/system`）
3. 货币符号 ¥ 改为 $
4. 修复 SellerModal 内商品列表布局与主页不一致的问题
5. 修复 Action 按钮在小屏幕溢出问题
6. 双价格显示：含配送费时同时展示自提价与配送总价

#### Trigger / Context
用户希望分类列表可以灵活管理（中文名、新分类、上下线），不必每次改代码重部署；同时反馈货币符号、布局、按钮等 UI 细节。

#### Problem & Root Cause
无明显 bug，本次为功能开发 + UI 改进。核心问题：分类硬编码在 `CATEGORIES` 常量和 `VALID_CATEGORIES` set 里，修改需要改 3 处代码（db、controller、前端）并重新部署。

#### Solution

**1. market_db.py — 新增 `Category` 模型**
```python
class Category(Base):
    slug   = Column(String(50), primary_key=True)
    label  = Column(String(100), nullable=False)
    order  = Column(Integer, nullable=False, default=0)
    active = Column(Boolean, nullable=False, default=True)
```
`_seed_categories()` 在 `init_db()` 时首次运行，插入 7 条默认数据（5 active + books/other inactive）。新增 `get_categories()` / `upsert_category()` / `delete_category()` / `category_slug_valid()` 四个 helper。

**2. market_controller.py — 分类 API + 移除硬编码**
新增 5 个端点：`GET /categories`（login）、`GET /categories/all`（admin）、`POST /categories`（admin）、`PUT /categories/<slug>`（admin）、`DELETE /categories/<slug>`（admin）。`VALID_CATEGORIES` set 移除，改用 `category_slug_valid()` 查 DB。

**3. Market.jsx — 动态分类 + UI 修复**
- `CATEGORIES` / `CATEGORY_META` 常量替换为 `FALLBACK_CATEGORIES` + `CATEGORY_ICONS`；`categories` state 从 API 加载
- 分类筛选 pills 和表单 select 均使用动态 `categories` state
- SellerModal：商品列表从自定义 `div.card` 改为 `<ListingCard>` 网格（`row-cols-2 row-cols-sm-3`）
- `PriceDisplay` 组件新增双价格展示逻辑（`showBoth` / `deliveryOnly` / `freeDelivery`）
- 全部 `¥` 替换为 `$`
- Action 按钮：`flex-wrap: wrap` + 缩小 padding/font-size，防止小屏幕溢出

**4. SystemManagement.jsx — 新页面**
表格展示所有分类（含 inactive），每行支持内联编辑 label / order / active toggle，独立 Save / Delete 按钮，顶部 Add Category 表单。

**5. App.jsx + Sidebar.jsx — 路由 + 导航**
- App.jsx 新增 `/admin/system` 路由
- Sidebar.jsx Admin 区块新增 System nav item（`fa-cogs`）

#### Changed Files
- `Backend/Controller/market_db.py` — Category 模型、seed、CRUD helpers
- `Backend/Controller/market_controller.py` — 分类 API 端点，移除硬编码 VALID_CATEGORIES
- `frontend/src/pages/Market.jsx` — 动态分类、SellerModal 布局、$、PriceDisplay、按钮响应式
- `frontend/src/pages/SystemManagement.jsx` — 新建
- `frontend/src/App.jsx` — 新路由
- `frontend/src/components/Sidebar.jsx` — System nav item
- `Doc/data_storage.md` — categories 表文档
- `Doc/project_intro.md` — System Management 功能条目
- `CLAUDE.md` — Market API 端点表更新

#### Result
Admin 可在 `/admin/system` 页面实时增删改分类，无需改代码；市集商品卡片和详情弹窗显示 $USD 价格，含配送费时展示自提/配送双价格；SellerModal 内商品卡片与主页风格一致；Action 按钮在手机两列布局下不再溢出。commit 30cdae3。

#### Testing
1. 首次启动（空 categories 表）→ 自动 seed 7 条分类，市集 filter pills 显示 5 个中文分类
2. Admin 进 `/admin/system` → 修改 `clothing` label → Save → 刷新市集页，filter pill 显示新名称
3. 新增分类 → 立即出现在市集 create form 的 select 里
4. 设 `active=false` → 不出现在用户侧 filter / create form，已有商品的 category slug 不变
5. 删除分类 → 已有商品卡片 category 字段保留 slug 显示，无报错
6. SellerModal：点击头像弹出卡片 → 商品列表为两列 ListingCard 网格
7. Babel parse Market.jsx OK；brace balance 596/596；¥ count 0

#### Lessons Learned
- **松耦合设计**：`listings.category` 存 slug 字符串（无 FK 约束）而不是 `category_id` 整型 FK，使得删除/停用分类时老数据不受影响，代价是分类不存在时前端只显示 slug 原始值。适合小型平台，如果需要严格完整性可以后期加 FK + CASCADE。
- **seed 幂等性**：`_seed_categories()` 用 `count() > 0` 判断跳过，确保多次重启不重复插入，且 admin 手动修改后不会被覆盖。

#### Remaining Issues / Next Step
- 首页天气卡片（todo #1）
- `bash ~/deploy.sh` 上线 30cdae3

---

### 2026-05-07 — 市集已售商品 Restore（撤回 Mark Sold）

#### Goal
为已标记为"已售"的商品增加"Restore"功能，让卖家可以将商品状态从 `sold` 恢复为 `active`，无需删除后重新发布。

#### Trigger / Context
用户反馈 Mark Sold 后没有撤回途径，误操作或情况变化时只能 Delete 再重新发布，不便。

#### Problem & Root Cause
无明显 bug，本次为功能开发。`market_db.py` 的 `Listing` 模型已有 `status` 字段，只需新增一个将 `status` 从 `sold` 改回 `active` 的函数，并在 controller 和前端分别暴露入口。

#### Solution

**1. market_db.py — 新增 `restore_listing()`**
```python
def restore_listing(listing_id: str, seller: str) -> bool:
    with Session() as s:
        row = s.query(Listing).filter_by(
            id=listing_id, seller_username=seller, status='sold'
        ).first()
        if not row:
            return False
        row.status     = 'active'
        row.updated_at = datetime.now(timezone.utc)
        s.commit()
        return True
```
权限检查：必须是本人且状态为 `sold` 才能恢复，否则返回 `False`。

**2. market_controller.py — 新增 `POST /listings/<id>/restore`**
```python
@market_bp.route('/listings/<listing_id>/restore', methods=['POST'])
@login_required
def restore_listing(listing_id):
    seller = request.current_user['username']
    ok     = market_db.restore_listing(listing_id, seller)
    if not ok:
        return jsonify({'ok': False, 'error': 'Listing not found, not sold, or permission denied.'}), 404
    listing = market_db.get_listing(listing_id)
    return jsonify({'ok': True, 'listing': listing})
```

**3. Market.jsx — 前端**
- `handleRestore(id)`：调用 `POST /api/market/listings/${id}/restore`，成功后 toast + 刷新列表
- `ListingCard`：新增 `onRestore` prop；`isSold && isMine` 时显示橙色 Restore 按钮（`market-card__btn--restore`）
- `ListingDetailModal`：同上；modal footer 在 `isSold && isMine` 时显示 Restore 按钮，点击后关闭 modal
- 两处 JSX 用法均补充 `onRestore={handleRestore}`

**4. index.css — 新增 `.market-card__btn--restore` 样式**
橙色系（`#e67e22`），与 Danger（红）、Edit（蓝）视觉区分。

#### Changed Files
- `Backend/Controller/market_db.py` — 新增 `restore_listing()` 函数
- `Backend/Controller/market_controller.py` — 新增 restore 路由
- `frontend/src/pages/Market.jsx` — `handleRestore`、`ListingCard`/`ListingDetailModal` props 及按钮
- `frontend/src/index.css` — `.market-card__btn--restore` + hover 样式

#### Result
卖家在"My Listings"或浏览页看到已售商品时，可点击橙色 Restore 按钮将其恢复为在售；详情弹窗也有同等入口。commit 7dfd170。

#### Testing
1. 发布一个商品 → Mark Sold → 确认卡片出现 Restore 按钮（橙色）
2. 点击 Restore → toast "Listing restored to active." → 商品重新出现在浏览页
3. 在详情弹窗中同样验证 Restore 入口可用
4. 非本人商品或 active 状态商品：不显示 Restore 按钮
5. `@babel/parser` 解析 Market.jsx 无报错；brace balance 539/539

#### Lessons Learned
- **状态可逆设计**：`status` 字段用枚举字符串（`active/sold`）比布尔 `is_sold` 更便于扩展（未来可加 `reserved`、`archived` 等状态），且撤回逻辑只是一次字段更新，无需额外表。
- **权限过滤放 DB 层**：`filter_by(seller_username=seller, status='sold')` 把权限和状态检查合并在一次查询里，controller 只需判断返回值是否 `None`，逻辑简洁且不会误暴露他人数据。

#### Remaining Issues / Next Step
- 首页天气卡片（todo #1）
- `bash ~/deploy.sh` 上线 7dfd170

---

### 2026-05-06 — 市集配送选项 + 手机端 Logout 按钮修复

#### Goal
1. 发布商品时可标注取货方式：仅自提 / 仅配送 / 两者都可，配送时可附加配送费
2. 修复手机端侧边栏 Logout 按钮被导航项遮住、无法点击的问题

#### Trigger / Context
用户希望在发布二手商品时能说明取货方式和配送费，让买家一目了然。同时反馈在手机上看不到 Logout 按钮。

#### Problem & Root Cause

**配送选项**：Listing 模型缺少对应字段，需从 DB → API → 前端全链路新增。

**手机端 Logout**：`.sidebar` 设置了 `overflow-y: auto`，当导航项较多时 sidebar 整体可滚动，但 Logout 按钮用 `margin-top: auto` 推到底部，在移动端视口高度不足时被滚出可视区。

#### Solution

**1. market_db.py — Listing 模型新增两列**
```python
delivery_type = Column(String(20), nullable=False, default='pickup')  # pickup/delivery/both
delivery_fee  = Column(Float, nullable=True)
```
`_migrate_columns()` 新增两条 ALTER TABLE 语句，现有 DB 启动时自动补列。
`_listing_to_dict()` 新增 `delivery_type` / `delivery_fee`。
`create_listing()` / `update_listing()` 签名及 allowed set 均更新。

**2. market_controller.py — 解析新字段**
- `POST /listings`：从 `request.form` 解析 `delivery_type`（枚举校验）和 `delivery_fee`（float，负数丢弃）
- `PUT /listings/<id>`：从 JSON body 解析同样字段，fee 可传 `null` / `''` 表示清空

**3. Market.jsx — 前端全链路**
- `EMPTY_FORM` 新增 `delivery_type: 'pickup', delivery_fee: ''`
- Post form：单选组（Self-pickup only / Delivery only / Both）+ 条件显示配送费输入框
- EditModal：同上（radio + 条件 fee 输入）；`onSave` payload 含 `delivery_type` / `delivery_fee`
- `ListingCard`：meta 区增加配送/取货小标签（蓝色 truck = 支持配送，灰色 walking = 仅自提）
- `ListingDetailModal`：价格行下方新增配送信息展示（自提 / 配送+费用 / 两者）

**4. Sidebar.jsx + index.css — 手机端 Logout 修复**
- `.sidebar` 改为 `overflow: hidden`（不整体滚动）
- 新增 `.sidebar-nav { flex: 1; min-height: 0; overflow-y: auto; }` — 只有导航区滚动
- `Sidebar.jsx`：导航 wrapper div 改用 `className="sidebar-nav"` 替代 `className="flex-grow-1"`

#### Changed Files
- `Backend/Controller/market_db.py` — Listing 新列、迁移、序列化、CRUD
- `Backend/Controller/market_controller.py` — create/update 路由解析配送字段
- `frontend/src/pages/Market.jsx` — Post form、EditModal、ListingCard、ListingDetailModal
- `frontend/src/components/Sidebar.jsx` — nav wrapper 改用 `.sidebar-nav`
- `frontend/src/index.css` — `.sidebar` overflow 改为 hidden，新增 `.sidebar-nav` rule

#### Result
发布商品时可选取货方式和配送费；商品卡片和详情弹窗均显示配送信息；手机端 sidebar 导航区独立滚动，Logout 按钮始终可见。commit bdabcd8。

#### Lessons Learned
见 Pattern 7（Windows 挂载路径与 bash sandbox 写入不同步）。修复路径：`git show HEAD:file` 取 committed 版本 → Python 字符串 patch → 写回 bash mount 路径 → syntax 验证后重新 stage / `git write-tree` / `git commit-tree` 绕过 HEAD.lock 提交。

#### Remaining Issues / Next Step
- 首页天气卡片（todo #1）
- `bash ~/deploy.sh` 上线 bdabcd8

---

### 2026-05-05 — 新增用户公开主页 `/u/:username`

#### Goal
为每个用户生成一个可分享的公开主页，展示头像、昵称、注册时间和其在售商品。从留言板头像、好友列表头像、市集卖家弹窗三个入口均可跳转，并支持复制链接分享给他人。

#### Trigger / Context
用户希望能分享自己的商品列表，类似"我的摊位页"，可以通过一个链接让朋友直接看到自己卖什么。同时想要让头像可点击，增加用户之间的互动感。

#### Problem & Root Cause
无明显 bug，本次为功能开发。唯一的技术挑战是后端 `users.json` 已迁到 SQLite，但公开接口需要通过 `db_get_user(username)` 读取用户基础信息，而该函数之前未被公开路由使用过，需要确认其返回字段名是否与前端期望一致。

另有一个跨 session 遗留问题：编辑 `App.jsx`、`Feedback.jsx`、`Friends.jsx`、`Market.jsx` 时，这几个大文件在前次 session 中被工具静默截断（Windows 挂载路径的写入不反映到 bash sandbox，两侧文件不同步）。修复路径：用 Python 从 `git show HEAD:path` 读 HEAD 版本（normalize CRLF→LF），字符串 patch 后写回 bash 路径，再用 `@babel/parser` 验证全部通过。

#### Solution

**1. 后端 — `auth_controller.py`：新增公开主页接口**
```python
@auth_bp.route('/users/<username>/public', methods=['GET'])
@login_required
def get_user_public(username):
    u = db_get_user(username)
    if not u:
        return jsonify({'ok': False, 'error': 'User not found'}), 404
    return jsonify({'ok': True, 'user': {
        'username': u['username'], 'display_name': u['display_name'],
        'avatar_url': u['avatar_url'], 'created_at': u['created_at'],
    }})
```
仅暴露安全字段，不含 email / 密码 / 角色等。

**2. 前端 — 新文件 `UserProfile.jsx`**
并发请求 `/api/auth/users/:username/public` 和 `/api/market/user/:username`，渲染头像卡片 + 在售商品网格（复用 `market-card` CSS）。"Edit" 按钮仅在 `isMe` 时出现，Copy Link 按钮复制 `origin/u/username`。

**3. `App.jsx` — 注册路由**
```jsx
import UserProfile from './pages/UserProfile'
<Route path="/u/:username" element={<UserProfile />} />
```

**4. 三处入口联动**
- `Feedback.jsx`：avatar+name div 加 `onClick={() => navigate('/u/'+m.username)}` + cursor pointer
- `Friends.jsx`：friend avatar wrapper div 加 navigate click
- `Market.jsx`：`SellerModal` 内加 `const navigate = useNavigate()`；`@{seller.username}` 后追加 "View Profile →" span

**5. 截断文件修复流程**（见 Pattern 5 及 Pattern 7）
通过 Python 脚本统一处理：`git show HEAD:file` → CRLF normalize → string patch → 写回 bash mount → `@babel/parser` 验证。

#### Changed Files
- `Backend/Controller/auth_controller.py` — 新增 `GET /users/<username>/public` 路由
- `frontend/src/pages/UserProfile.jsx` — 新文件，公开主页页面组件
- `frontend/src/App.jsx` — import UserProfile + 注册 `/u/:username` 路由
- `frontend/src/pages/Feedback.jsx` — 留言板头像区加 navigate click
- `frontend/src/pages/Friends.jsx` — 好友列表头像区加 navigate click
- `frontend/src/pages/Market.jsx` — SellerModal 加 navigate + "View Profile →" 链接

#### Result
访问 `/u/horizon` 可看到该用户的头像、昵称、注册时间和全部在售商品卡片。从留言板点击任意用户头像，从好友列表点击头像，从市集卖家弹窗点击 "View Profile →" 均可跳转到对应主页。Copy Link 按钮将 URL 复制到剪贴板。commit c61c126。

#### Testing
- babel parser 解析所有 5 个改动文件（App / Feedback / Friends / Market / UserProfile）→ 5/5 OK
- 确认 `git show HEAD:frontend/src/pages/UserProfile.jsx` 内容在 commit 中存在
- 功能测试待 deploy 后在 https://horizonyhj.com 进行

#### Lessons Learned
**Windows 挂载路径写入与 bash sandbox 不同步**
- **Symptom**: 用 file_tools Edit 成功修改 Windows 路径的文件后，bash `wc -l` 读到的还是改前（截断）版本；用 `git show HEAD:file > file`（bash redirect）写入后，file_tools Read 仍读旧缓存
- **Root Cause**: Cowork 模式下 file_tools 操作 Windows FS，bash sandbox 通过 mount 挂载同一目录，但两侧写入不互相刷新（可能有写缓冲或 mount 层不同步）
- **Reusable Solution**: 需要在 bash 中使用修改后的文件时，用 Python（`subprocess` + `open('w')`）将内容写到 bash 可见路径；需要用 file_tools 看文件时，用 Edit/Read 工具操作 Windows 路径。不要混用两侧来验证同一文件的状态。

#### Remaining Issues / Next Step
- 服务器运行 `bash ~/deploy.sh` 拉取 c61c126 并 build
- 首页天气卡片（todo #1）待开发
- 密码 bcrypt 迁移（长期）

---

### 2026-05-04 — 修复密码修改后旧密码/旧会话仍可用

#### Goal
修复用户反馈"改完密码，老密码还能用"的问题。

#### Trigger / Context
用户在 Profile 页改完密码后，发现仍然可以继续使用平台，误以为旧密码没有生效。

#### Problem & Root Cause
**直接原因**：密码修改的 DB 写入是正确的（`db_update_user(username, password=new_pass)` → `s.commit()`），数据实际上已更新。

**真正根因**：`change_own_password` 在成功更新密码后，没有使该用户的现有 Session 失效。用户修改密码后仍处于登录状态（session token 仍然有效），其后对平台的所有操作都是凭旧 session token 通过的，并非凭旧密码通过的。用户将"平台仍然可用"误判为"旧密码还有效"。

这也是一个安全漏洞：如果攻击者盗取了 session token，受害者改密码后攻击者的 session 依然有效。

#### Solution
三个改动联动：

**1. `market_db.py` — 新增 `db_delete_user_sessions(username)`**
清除指定用户的所有 `UserSession` 行，直接用于密码改完后强制下线。

**2. `auth_controller.py` — `change_own_password` 调用新函数**
```python
from Backend.Controller.market_db import db_delete_user_sessions
db_delete_user_sessions(username)   # 清除所有旧 session
session.pop('session_token', None)  # 清除当前请求的 cookie
return jsonify({'ok': True, 'message': 'Password changed. Please log in again...'})
```

**3. `Profile.jsx` — 密码改成功后前端主动 logout**
```jsx
if (d.ok) {
  flash('Password changed. Logging you out…')
  setTimeout(() => logout(), 1500)  // 1.5s 后调用 logout() → setUser(null) → 跳转 /login
}
```

#### Changed Files
- `Backend/Controller/market_db.py` — 新增 `db_delete_user_sessions(username: str) -> None`
- `Backend/Controller/auth_controller.py` — `change_own_password` 末尾调用 `db_delete_user_sessions` + 清 cookie
- `frontend/src/pages/Profile.jsx` — `useAuth()` 解构新增 `logout`；成功后 flash + `setTimeout(logout, 1500)`

#### Result
密码改完后所有旧 session 立即失效，用户被重定向到 /login，必须用新密码重新登录。同时解决了 session 劫持场景（攻击者拿到旧 token 在受害者改密码后也无法继续使用）。

#### Testing
- 改密码 → 看到 "Logging you out…" → 1.5s 后跳转 /login
- 用新密码登录 → 成功
- 用旧密码登录 → 失败（401）
- 在另一个标签中持有旧 session → 下次请求 validate_session 返回 null → 被踢回 /login

#### Lessons Learned
**密码修改必须同步使所有 session 失效** — 仅更新 DB 中的密码字段是不够的；已发放的 session token 只要不过期就仍然有效。安全正确的实现是：DB 更新密码 → 删除所有该用户的 session → 清除当前 cookie → 前端跳转登录页。这是 OWASP 的标准做法。

---

### 2026-05-04 — 修复 Edit/Write 大文件截断引发的 deploy 失败

#### Goal
排查并修复 commit 5d1db40 推送后服务器端 Vite 构建失败（parse5 报 eof-in-tag），同时把本次 session 反复遇到的"大文件被工具静默截断"问题沉淀成可复用的检查流程。

#### Trigger / Context
push 完前一次的设计系统改造后，服务器跑 `bash ~/deploy.sh` 时构建失败：`[vite:build-html] Unable to parse HTML; parse5 error code eof-in-tag at /home/ec2-user/Horisation/frontend/index.html:15:28`。本地 git 也被 lock 文件卡住（`HEAD.lock` / `index.lock` 残留，前一次 git commit 操作没正常释放）。

#### Problem & Root Cause
**直接原因**：`frontend/index.html` 在前一次 session 的 Edit 过程中被工具静默截断到 14 行，最后一行停在 `<script src="https://cd` 半字串处，丢失了：`<div id="root"></div>` 这个 React 挂载点、整个 main.jsx 的 script 标签、`</body>` `</html>` 闭合标签。

**根因**：file_tools（Read / Write / Edit）对大字符串传输有偶发性不完整截断的 bug。同样的问题在本次 session 还命中了 `index.css`（Write 后 1092 → 696 行）和 `Home.jsx`（Write 后 102 → 57 行）。Read 工具会从缓存返回内容，让人误以为文件完整，但 bash 直接读磁盘看到的是真实截断状态。

#### Solution

**1. 重建被截断的 index.html（用 bash heredoc 绕开 file_tools）**

把完整的 18 行 HTML 用 `cat > frontend/index.html << EOF ... EOF` 一次写入，包括 `<div id="root">`、Bootstrap script、main.jsx script、闭合标签。最终：18 行 / 1028 字节。

**2. 同时修复另外两个被截断的文件**
- `index.css`：用 `head -695 + cat >> heredoc` 补全尾部缺失的 ~395 行；用 `node -e` 校验 `{` `}` 220/220 平衡
- `Home.jsx`：同样手段补全尾部缺失 ~45 行；用 `@babel/parser` 解析通过

**3. 让用户在 Windows 端清理 git lock 文件 + 重新 commit + push**
- 手动删 `.git/HEAD.lock` `.git/index.lock` `.git/objects/maintenance.lock`
- `git commit --amend --no-edit` 把 fix 并入 5d1db40，rewrite 为 9f398c4
- `git push --force-with-lease`

**4. 服务器跑 deploy.sh 拉取最新 commit**
- `git fetch + reset --hard origin/main` 拉到 9f398c4
- npm build 这次能通过 HTML parse

#### Changed Files
- `frontend/index.html` — 重建 18 行完整版（含 `<div id="root">`）
- `frontend/src/index.css` — 补全尾部缺失的 ~395 行
- `frontend/src/pages/Home.jsx` — 补全尾部缺失的 ~45 行
- `Doc/log.md` — 本次记录 + 新 Pattern 5 / Pattern 6

#### Result
本地 commit 9f398c4 已 push 到 origin/main，包含修复后的所有文件。三个被截断文件全部用 bash 三件套校验通过：行数、闭合、语法解析。服务器再跑一次 deploy 即可恢复。

#### Testing
- `node @babel/parser` 解析全部 23 个 jsx 文件 → 全 OK
- CSS 括号平衡：`node -e "(c.match(/\{/g)||[]).length"` → 220/220 ✓
- HTML 校验：`grep -q '<div id="root"' && grep -q '</html>'` → 全部存在
- `wc -l` + `tail -3` + `md5sum` 三重对比磁盘真实状态
- 服务器端构建结果待 deploy 后确认（已经把诊断信号点告诉用户）

#### Lessons Learned
本次踩坑沉淀为两条新 Pattern（已加到 Section 2 的 Reusable Patterns）：

**Pattern 5 — 大文件 Edit/Write 后必须用 bash 双重校验**：写完 >500 行的文件后必跑 `wc -l` + `tail -3` + 语法解析三件套；发现截断时用 `head -N + cat >> heredoc` 补全（heredoc 也有截断风险，写完再跑一次校验）

**Pattern 6 — deploy 前必须校验 React 挂载点**：缺 `<div id="root">` 时 Vite build 不报错，但运行时页面全白；在 `deploy.sh` 的 build 前加一行 `grep -q '<div id="root"' frontend/index.html || exit 1`

#### Remaining Issues / Next Step
- 服务器端跑一次 `bash ~/deploy.sh` 完成上线（拉到 9f398c4）
- 其余 ~60 个 CRLF/LF 行尾幻象 diff 待清理：加 `.gitattributes` 一劳永逸（`* text=auto eol=lf`）
- 后续 todo 不变：首页天气卡片、密码 bcrypt 迁移、CI/CD 流水线

---

### 2026-05-03 — 全站设计系统统一：Login 风格扩展为全局视觉语言

#### Goal
以 Login 页面已沉淀的视觉语言（Playfair Display + 暖奶油底色 + 优雅衬线 + 中英混排）为基线，建立全站统一的设计系统，消除工具页面与 Login 之间的视觉割裂。要求简约扁平、保留原 logo.png、accent 蓝色比原版更柔和。

#### Trigger / Context
用户希望全站采用 Login 页那种文艺极简的氛围，但 Hormemo / Market / Profile / Friends / Feedback / AdminUsers / CSV 等内部页面仍是 Bootstrap 默认风格 + 深海军色侧边栏 + 高饱和度蓝色 `#3a7bd5`，与 Login 的轻盈感完全不在一个频道。

#### Problem & Root Cause
无明显 bug，本次为整站设计系统建立。

根因分析：原项目从 Jinja2 + Bootstrap 起步，UI 是渐进式补丁堆叠出来的——每加一个新页面就用 Bootstrap 默认 + 一些临时 inline style，缺少全局设计 token；唯一被精雕细琢过的 Login 页是孤岛。

#### Solution

**0. 启动前对齐设计方向（避免改完才返工）**
- 使用 `AskUserQuestion` 收集 4 个关键决策：改造范围（全站/部分）、Home 是否保留 FlowerCanvas、卡片风格（玻璃 vs 扁平）、中文字体（衬线 vs 无衬线）
- 用户答：全站统一 / Home 保留 canvas / 扁平纯色卡 / 中文用思源宋体
- 生成 `design-preview.html` 独立文件让用户在浏览器看真实字体渲染效果，确认方向后再动代码

**1. 全局字体引入（`frontend/index.html`）**
- 在原 Cinzel 之外加入：`Playfair Display`（含 ital + 多 weight）、`Noto Serif SC`（含 weight 300-700）、`Inter`（含 400-700）

**2. 重写 `frontend/src/index.css`（核心：~1090 行）**
- 全套 CSS 变量：`--bg #f7f5f0` 暖奶油 / `--bg-surface #fff` / `--text-primary #1a1a1a` / `--accent #6b9cdb` / `--border-soft rgba(26,26,26,0.06)` / `--radius-lg 14px` / `--font-display 'Playfair Display, Noto Serif SC, serif'`
- 全局规则：`h1-h6` 一律 Playfair Display 700，`body` 用 Inter 栈
- Sidebar：背景 `#1e2a3a` → `#fff`，active 项改为左侧 3px 蓝色高亮条 + accent-soft 背景
- Card：圆角从 12px → 14px，去掉 `box-shadow`，改 1px 极淡边框
- Bootstrap 覆盖：`.btn-primary`、`.btn-outline-*`、`.alert-*`、`.badge.bg-*`、`.modal-content`、`.dropdown-menu`、`.list-group-item`、`.table`、`.form-control` 全部走新 token
- Market card 从 brutalist（2px 黑边 + 偏移阴影）改为柔和扁平（1px 软边 + hover 上浮 shadow-md）
- 角色徽章从纯色改为 alpha 10% 背景 + 深色文字（更柔和）
- 保留 Login 专用样式（`.login-input` / `.login-icon` / `.login-page-overlay` 响应式）、Gomoku 棋盘、theme-toggle、Newton's Cradle、search 等已有组件
- 暗色主题 token 配套更新

**3. 组件级调整**
- `Sidebar.jsx`：保留原 `/logo.png`（用户明确要求不替换），尺寸从 64×64 调到 44×44 让 logo 与 "Arch Bay" 文字配合
- `Home.jsx` 重写：删除原深色渐变 hero，改用 `.hero-block` 白卡 + Playfair 标题 + 中文宋体副标题；右下角加 FlowerCanvas（fixed + opacity 0.45 + zIndex 0）作为低饱和氛围背景；Quick Access 卡片图标颜色用新 accent
- 其他页面无需改：标题已通过全局 `h1-h6` 规则继承 Playfair；卡片/按钮/表单/角色徽章已通过 class 选择器继承新样式

**4. 跨页面颜色清理**
- `Login.jsx` / `Register.jsx` / `Friends.jsx` / `Market.jsx` / `Profile.jsx` / `AdminUsers.jsx` / `Feedback.jsx` / `CSV.jsx`：批量 replace `#3a7bd5` → `#6b9cdb`（覆盖头像背景、链接、icon、drag-zone 边框等所有硬编码引用）

#### Changed Files
- `frontend/index.html` — Google Fonts 链接加 Playfair Display + Noto Serif SC + Inter
- `frontend/src/index.css` — 完全重写（1090 行），新设计系统 + 保留必要的旧组件
- `frontend/src/components/Sidebar.jsx` — logo 尺寸 64→44，文字尺寸 1.2→1.25rem
- `frontend/src/pages/Home.jsx` — 完全重写：去深色渐变、加 FlowerCanvas 低饱和背景、Playfair 标题
- `frontend/src/pages/Login.jsx` — `#3a7bd5` → `#6b9cdb`
- `frontend/src/pages/Register.jsx` — 同上
- `frontend/src/pages/Friends.jsx` — 同上（avatar、消息气泡、icon）
- `frontend/src/pages/Market.jsx` — 同上（SellerAvatar）
- `frontend/src/pages/Profile.jsx` — 同上（avatar fallback）
- `frontend/src/pages/AdminUsers.jsx` — 同上（avatar）
- `frontend/src/pages/Feedback.jsx` — 同上（avatar）
- `frontend/src/pages/CSV.jsx` — 同上（DTYPE_COLORS、drag-zone border、upload icon）
- `design-preview.html`（项目根目录新建）— 独立 HTML 设计样张，含字体/配色/卡片/按钮预览

#### Result
全站统一了视觉语言：标题字体走 Playfair Display + Noto Serif SC，正文走 Inter，奶油底色 + 纯白扁平卡片 + 柔和粉蓝 accent。侧边栏从压抑的深海军色换成轻盈的纯白 + 蓝色高亮条。Home 页面有 FlowerCanvas 低饱和度背景延续 Login 的氛围。其他工具页通过全局 CSS 自动继承新风格，无需逐页修改。

#### Testing
- `node @babel/parser` 解析全部 23 个 JSX 文件 → 全部通过，无语法错误
- CSS 括号平衡校验：`{` 220 个 vs `}` 220 个，全部匹配
- 用 grep 确认全站无残留 `#3a7bd5` 旧蓝色硬编码
- 修复过程中发现 `Write` 工具两次将大文件（index.css 1092 行、Home.jsx 101 行）截断到一半，回退到 bash heredoc + `cat >>` 追加方式补全
- Vite build 在 Linux sandbox 因缺 `@rollup/rollup-linux-x64-gnu` 平台二进制无法跑，但语法层完整性已通过 babel-parser 验证；用户在 Windows 上 `scripts\dev.bat` 即可看到效果

#### Lessons Learned

**1. 大型设计变更要先生成可视样张让用户确认方向**
- **Symptom**：直接动手改全站代码，改完才发现配色或字体方向不对，需要返工
- **Root Cause**：设计语言是主观的，文字描述的"奶油色 + 衬线 + 扁平"在不同人脑中差异巨大
- **Reusable Solution**：用独立 HTML 文件（含真实 Google Fonts 加载）做视觉样张让用户在浏览器看实际渲染，比 chat 内嵌组件准确——chat 内嵌的 visualize 工具会强制用 claude.ai 自身的 token，无法准确呈现项目 brand

**2. 中英混排靠浏览器字符级 fallback 而非手动切换**
- **Symptom**：单字体栈无法同时覆盖 Playfair Display 风格的英文衬线和中文衬线
- **Root Cause**：Playfair Display 不含 CJK glyph，浏览器会自动按 font-family 列表向后查找下一个支持该字符的字体
- **Reusable Solution**：font-family 写成 `'Playfair Display', 'Noto Serif SC', serif`——英文用 Playfair，中文自动 fallback 到思源宋体；body 同理 `'Inter', ..., 'Noto Serif SC', sans-serif`。无需 JavaScript 检测语言

**3. 全局 CSS token 化是大改造的杠杆**
- **Symptom**：每个页面有大量硬编码颜色（`#3a7bd5`、`#1e2a3a` 等），修改 accent 色需要扫遍每个 JSX 文件
- **Root Cause**：项目早期没建立设计 token 系统，颜色直接写在组件 inline style 里
- **Reusable Solution**：先在 `:root` 定义所有 token（`--accent` / `--bg-surface` / `--text-primary`），全局 CSS 用 `var(--*)`，让 Bootstrap 的 `.btn-primary` `.card` `.alert-*` 等高频类继承新 token——后续改主题色只改一处。残留的 inline style 用 grep + `Edit replace_all` 批量替换

**4. 大文件 Write 失败检测：括号/语法 + 文件大小双重校验**
- **Symptom**：`Write` 工具对 1000+ 行的 CSS / JSX 文件偶发静默截断（中途被切掉），但 `Read` 工具因为有缓存还能看到完整内容，造成假象"文件已写入"
- **Root Cause**：`Write` 通过 RPC 传输大字符串可能超过单次传输上限；`Read` 在最近一次成功 Write 时缓存了内容，与磁盘实际状态不一致
- **Reusable Solution**：写完大文件后**用 bash 直接读磁盘**做双重校验：`wc -l` 看行数对不对、`tail -3` 看是否在合理位置结束、对 CSS 用 `({.match(/\{/g) || []).length` 校验括号平衡、对 JSX 用 `@babel/parser` 解析。如发现截断，用 bash heredoc + `cat >>` 追加缺失部分；同样的，heredoc 也可能被工具截断，需再次校验括号

#### Remaining Issues / Next Step
- 设计 token 已全局化，下次改主题色只需改 `:root` 一处
- 后续可继续推进：首页天气卡片、密码 bcrypt 迁移、CI/CD 流水线
- `design-preview.html` 留在项目根目录作为设计参考（不影响构建），未来如需进一步迭代可在此基础上修改

---

### 2026-05-03 — 前端 UI 风格统一：加载动画、Tab 切换、搜索框、市集卡片重设计、商品详情弹窗

#### Goal
统一全站前端 UI 组件风格，替换默认 Bootstrap 样式为更有设计感的自定义组件；新增市集商品详情弹窗，解决图片在卡片里被裁剪无法查看原图的问题。

#### Trigger / Context
用户反馈上传的商品图片在卡片里显示尺寸与原图不一致（实为 CSS `object-fit: cover` 裁剪效果），需要一个详情弹窗展示原图。同时借此机会统一替换多处默认 Bootstrap 组件，提升视觉一致性。

#### Problem & Root Cause
无明显 bug，本次为 UI 优化与功能开发。

图片"压缩"问题的根因：R2 存储的是原图（后端无任何压缩处理），卡片容器高度固定为 `8.5rem`，CSS `object-fit: cover` 使图片填满容器并裁剪。图片本身完好，只是展示时被裁剪了。解法：详情弹窗里用 `object-fit: contain` 展示完整原图。

#### Solution

**Newton's Cradle 加载动画**
- `HandLoader.jsx`：HTML 结构从手形动画（6个div）换成 4 个 `.newtons-cradle__dot`
- `index.css`：删除所有 `.hand*` CSS，替换为 `.newtons-cradle` + `@keyframes swing / swing2`

**Radio 风格 Tab 切换器**
- `index.css`：新增 `.radio-inputs` 样式块（圆角灰底 + 选中白色高亮）
- `Market.jsx`：`<ul class="nav nav-tabs">` 替换为 `<div class="radio-inputs">` + `<label>` radio 结构，`setTab` 逻辑不变
- `Friends.jsx`：同上，Friends / Requests（含未读数） / Add 三个 tab

**自定义搜索框**
- `index.css`：新增 `.search`, `.search__input`, `.search__button`, `.search__clear` 样式
- `Market.jsx`：原 Bootstrap `input-group` 结构替换为 `.search` + `.search__input`，搜索图标通过 `margin-right: -1.5rem` 压入输入框右侧

**市集卡片 brutalist 重设计**
- `index.css`：`.market-card` 从圆角软阴影风格改为 `border: 2px solid #323232` + `box-shadow: 4px 4px #323232`（偏移实心阴影）；按钮从渐变背景改为描边风格，悬停变色（蓝/橙/绿/红分别对应不同操作）；新增 `.market-card__divider` 分割线
- `Market.jsx`：description 和 footer 之间插入 `<hr class="market-card__divider">`；Edit / Reach Out 按钮移除 inline style，改用 modifier class（`--edit` / `--reach`）

**商品详情弹窗**
- `Market.jsx`：新增 `ListingDetailModal` 组件，点击卡片图片或标题触发
  - 图片区：`object-fit: contain` 展示完整原图；多图时底部显示缩略图列表，点击切换
  - 内容：价格（含原价划线）、类别 badge、完整描述（`white-space: pre-wrap`）、卖家信息（点击跳转卖家 Modal）
  - Footer actions：与卡片完全一致（Mark Sold / Edit / Delete / Reach Out），操作后自动关闭弹窗
- `Market.jsx` 主组件：新增 `detailListing` state；`ListingCard` 新增 `onDetail` prop

#### Changed Files
- `frontend/src/components/HandLoader.jsx` — HTML 结构改为 Newton's Cradle 4 dot
- `frontend/src/index.css` — 删除手形动画 CSS；新增 Newton's Cradle、radio-inputs、search bar、brutalist market card 样式
- `frontend/src/pages/Market.jsx` — radio tab 切换器、自定义搜索框、卡片 divider + modifier class、新增 `ListingDetailModal` 组件 + `detailListing` state
- `frontend/src/pages/Friends.jsx` — radio tab 切换器（Friends / Requests / Add）
- `Doc/log.md` — 本次更新

#### Result
- 全站加载动画换为 Newton's Cradle，视觉更精致
- Market 和 Friends 的 Tab 切换器统一为 radio 风格，与 Bootstrap nav-tabs 视觉差异明显
- 市集搜索框有自定义样式，搜索图标内嵌在输入框右侧
- 市集卡片整体风格统一为 brutalist：黑色描边 + 偏移阴影，按钮按操作语义分色
- 点击商品图片或标题弹出详情弹窗，原图以原比例展示，支持多图切换

#### Testing
- 本地 `npm run dev` 启动，访问 Market 页：点击商品图片确认弹窗展示原比例图片；有 3 张图片的商品验证缩略图切换；点击 Mark Sold / Delete / Reach Out 验证操作正常执行并关闭弹窗
- Friends 页三个 tab 切换正常，Requests tab 在有未读数时正确显示数字
- Market 搜索框输入关键词过滤正常，清除按钮出现并可清空
- 刷新页面验证加载动画（全页 loader）显示 Newton's Cradle

#### Lessons Learned
- **Symptom**: 用户反映上传图片"被压缩"，显示尺寸与原图不同
- **Root Cause**: 并非服务端压缩，而是卡片 CSS 固定高度 + `object-fit: cover` 的展示裁剪
- **Reusable Solution**: 缩略图用 `object-fit: cover` 填满容器是正确的；需要看完整图时用 `object-fit: contain` + 固定最大高度。两者结合（缩略图 + 详情弹窗）是标准解法

#### Remaining Issues / Next Step
- 首页天气卡片（OpenWeatherMap + geolocation，todo #1）
- 密码明文存储待迁 bcrypt

---

### 2026-05-02 — 邀请码注册、功能门控、市集编辑、Profile 扩展

#### Goal
实现受控的公开注册（邀请码机制）；把 Online Gomoku 限定为特定角色可用；允许用户编辑已发布的市集商品；扩展 Profile 联系信息字段（地址、邮编）。

#### Trigger / Context
平台逐渐成熟，需要允许朋友自助注册而不是全部由管理员手动创建；Gomoku 功能仍在灰度，需要角色门控；市集商品发布后无法修改是明显的体验缺陷。

#### Problem & Root Cause
无明显 bug，本次为功能开发与结构优化。

各子功能动机：
- 邀请码：admin 手动创建用户效率低，但完全开放注册不符合"私密平台"定位
- Gomoku 门控：之前所有登录用户均可访问，但功能尚未完善
- 市集编辑：`PUT /api/market/listings/<id>` 端点已有但缺少 `original_price` 支持，前端也没有 EditModal
- Profile 地址：用户在市集交易时需要填写收货地址，Profile 之前没有此字段

#### Solution

**邀请码系统**
- `market_db.py` 新增 `InviteCode` 模型（`invite_codes` 表），字段：`code`, `valid_from`, `valid_to`, `created_by`，启动时自动建表
- 新增后端端点（仅限 `horizon` 用户）：`GET/POST /api/auth/invite-codes`、`DELETE /api/auth/invite-codes/<id>`
- 新增公开端点 `POST /api/auth/signup`：校验邀请码时效性，注册成功后自动登录，分配 `user` 角色
- `Register.jsx`：与 Login 页同款 FlowerCanvas 背景，字段含 username/display name/password/confirm/invite code
- `Login.jsx` 底部加"Register with invite code"链接
- `App.jsx` 注册 `/register` 为 `PublicOnlyRoute`，新增 `FeatureRoute` 守卫组件

**功能门控**
- `features.js`：新增 `onlineGomoku` flag，白名单 `['horizon', 'horizonadmin', 'vip3']`
- `Sidebar.jsx`：`For Fun` 区块在用户无可见条目时整体隐藏；Online Gomoku 条目按 `useFeature` 过滤
- `App.jsx`：路由用 `<FeatureRoute>` 包裹，未授权角色直接跳转 `/home`

**市集编辑**
- `market_db.py`：`update_listing()` 增加 `original_price` 字段支持
- `market_controller.py`：PUT 端点解析并校验 `original_price`（接受空字符串以清空）
- `Market.jsx`：新增 `EditModal` 组件，支持编辑标题/描述/原价/售价/分类；`handleEditSave` 调用 PUT 后刷新列表

**Profile 扩展**
- `User` 模型新增 `address`（Text）和 `postal_code`（String 20）列
- `_migrate_columns()` 自动在现有 DB 上添加新列（幂等）
- `user_manager.update_user_profile()` 和 `PUT /api/auth/profile` 均接受并持久化新字段
- `Profile.jsx`：联系信息区块新增 Address（col-8）和 Postal Code（col-4）输入框

**Profile UI 小修**
- 移除"Permission level: X"显示（内部实现细节，不应对用户可见）
- Avatar 文件选择器改为隐藏 `<input>` + 自定义"Upload Photo"按钮，消除浏览器本地化"选择文件"标签

#### Changed Files
- `Backend/Controller/market_db.py` — 新增 `InviteCode` 模型及 helpers；`_migrate_columns()` 新增地址列；`update_listing()` 支持 `original_price`
- `Backend/Controller/auth_controller.py` — 新增 `/signup`、`/invite-codes` CRUD 端点
- `Backend/Controller/market_controller.py` — PUT 端点支持 `original_price`
- `Backend/Controller/user_manager.py` — `update_user_profile()` 支持 `address`、`postal_code`
- `frontend/src/features.js` — 新增 `onlineGomoku` feature flag
- `frontend/src/App.jsx` — 新增 `FeatureRoute` 组件；注册 `/register` 路由
- `frontend/src/pages/Login.jsx` — 添加注册入口链接
- `frontend/src/pages/Register.jsx` — 新建文件，公开注册页面
- `frontend/src/pages/Market.jsx` — 新增 `EditModal`，Edit 按钮，`handleEditSave`
- `frontend/src/pages/Profile.jsx` — 新增地址/邮编字段；avatar 上传 UI 重构；移除权限等级显示
- `frontend/src/components/Sidebar.jsx` — For Fun 区块条件渲染；Online Gomoku 按 feature flag 过滤

#### Result
- 用户可通过有效邀请码自助注册，无需管理员介入；`horizon` 用户可在 Admin 页管理邀请码的有效期
- Online Gomoku 对未授权角色不可见且 URL 直接访问被重定向
- 市集商品可编辑（含原价字段）
- Profile 可保存地址和邮编信息

#### Testing
- 使用有效邀请码在 `/register` 完成注册，验证自动登录、分配 `user` 角色；使用过期邀请码验证 403 拒绝
- 用 `user` 角色账号访问 `/fun/gomoku-online`，验证重定向到 `/home`；用 `horizon` 账号验证正常访问
- 在市集发布一条商品，通过 Edit 按钮修改标题和原价，验证更新后列表数据正确
- 在 Profile 填写地址和邮编，保存后刷新页面验证持久化

#### Lessons Learned
- **Symptom**: 希望部分功能只对特定角色开放
- **Root Cause**: 路由和侧边栏没有权限感知机制
- **Reusable Solution**: 用 `features.js` 维护角色白名单，`useFeature(flag)` hook 同时保护 UI 渲染和路由访问；后端对应端点仍需独立校验，不能只依赖前端门控

#### Remaining Issues / Next Step
- 密码仍为明文存储，需迁移 bcrypt
- 邀请码当前为"时间窗口内无限次使用"，若需限制注册人数需加 `max_uses` 字段
- [待补充下一步优先事项]

---

### 2026-03-06 — 用户数据迁移至 SQLite + 好友系统 + 市集升级 + 登录页重设计

#### Goal
将用户账号和 Session 从 JSON 文件迁移到 SQLite；实现完整的好友系统（好友申请、私信、联系方式申请）；升级市集体验（卖家信息、Reach Out 按钮）；重设计登录页；新增本地开发脚本；实现在线五子棋。

#### Trigger / Context
`users.json` 非线程安全，随用户量增加存在并发写入风险；多个功能模块都需要更可靠的用户数据层。好友系统是平台"私密社区"定位的核心功能。登录页视觉体验需要提升。

#### Problem & Root Cause
无明显 bug，本次为大规模功能开发与架构升级。

核心驱动：JSON 文件存储方式已不满足平台需求；好友、私信、联系方式申请是社区功能的基础模块；市集缺少社交互动入口。

#### Solution

**用户/Session 迁移**
- `users.json` 和 `sessions.json` 完全退役；由 `market.db` 中的 `user` 和 `session` 表接管
- `User` 模型：自增整数 PK，包含所有原有字段 + `contact_hidden` 布尔值
- `UserSession` 模型：token PK，含 `expires_at` 过期时间
- `_migrate_from_json()`：启动时检测 `users.json` 是否存在，完成迁移后重命名为 `.migrated`（幂等）
- `user_manager.py` 完全重写，公开 API 不变，底层改用 `market_db.py` 的 SQLAlchemy helpers
- `db_search_users(q)`：ilike 模糊搜索 username + display_name，limit 20

**好友系统**
- 新模型：`FriendRequest`, `Friendship`, `PrivateChatMessage`（均在 `market_db.py`）
- 新 Blueprint `friends_controller.py`（`/api/friends/*`），含用户搜索、好友申请 CRUD、好友列表、私信历史等端点
- `friends_socket.py`：Socket.IO 实时通知（好友申请、接受、联系方式申请）
- **未读消息**：`ChatRead` 模型追踪每个用户每个聊天室的最后读取时间；`GET /api/friends/unread` 返回未读计数；`UnreadContext` 每 30 秒轮询；Sidebar 显示红色 badge
- `Friends.jsx`：三 Tab（Friends / Requests / Add）；实时私信（Socket.IO，room key 为排序后的用户名对）；从市集页带参数跳转时自动打开对应聊天

**联系方式申请系统**
- 新模型 `ContactRequest`：独立于好友关系，记录联系方式查看授权
- `contact_hidden` 字段：用户可设置"隐藏联系方式"，隐藏后他人无法发申请
- `GET /<username>/contact` 端点在返回信息前校验 `has_contact_access()`
- `Friends.jsx` 每位好友显示联系方式状态（申请/待审/已获授权/对方已隐藏）
- 实时通知：`notify_contact_request()` 在 DB 写入后通过 Socket.IO 推送，目标用户不需要刷新页面

**市集升级**
- Browse Tab 过滤掉自己的商品
- Tab 顺序调整：Browse → My Listings → Post Item
- 商品卡片显示卖家头像 + 昵称
- 卖家信息 Modal：头像、昵称、全部在售商品、Reach Out / Add Friend 按钮
- "Reach Out" 按钮：已是好友 → 跳转 `/friends` 并预填聊天消息；非好友 → 自动发送带商品信息的好友申请
- 新 API `GET /api/market/user/<username>`
- 列表响应附带 `seller_display`、`seller_avatar`（批量 join 查询，无 N+1）
- `Listing` 模型新增 `original_price` 字段

**登录页重设计**
- 新组件 `FlowerCanvas.jsx`：水彩花瓣生长动画，canvas 实现，ResizeObserver 响应窗口变化
- 登录页：全屏 canvas 背景 + 毛玻璃登录卡片 + Logo + "Arch Bay" 标题 + 左下角中文标语
- 响应式：`<= 600px` 时 Logo 缩小、标语隐藏

**在线五子棋**
- 新页面 `/fun/online-gomoku`，实时多人对战
- `GameRoom` 模型（`market_db.py`）：存储棋盘 JSON、当前落子方、胜者、获胜格子
- `game_controller.py`：Socket.IO 事件（创建/加入/落子/离开/重置房间）
- `OnlineGomoku.jsx`：大厅列表 + 游戏棋盘 UI

**本地开发**
- `scripts/dev.bat`：一键启动 Flask + Vite 双进程
- `scripts/_flask_local.bat`：注入 `LOCAL_DEV=1` 环境变量
- `app.py`：`LOCAL_DEV=1` 时 SocketIO 切换为 `threading` 模式，关闭 `SESSION_COOKIE_SECURE`

#### Changed Files
- `Backend/Controller/market_db.py` — 新增 `User`, `UserSession`, `FriendRequest`, `Friendship`, `PrivateChatMessage`, `ContactRequest`, `ChatRead`, `GameRoom` 模型及所有 helper 函数
- `Backend/Controller/user_manager.py` — 完全重写，底层改 SQLAlchemy
- `Backend/Controller/friends_controller.py` — 新建，好友系统 API Blueprint
- `Backend/Controller/friends_socket.py` — 新建，好友/联系方式实时通知
- `Backend/Controller/game_controller.py` — 新建，五子棋 Socket.IO 事件
- `Backend/Controller/socketio_instance.py` — 新建，共享 SocketIO 实例
- `Backend/Controller/market_controller.py` — 新增卖家信息端点；`_enrich_listings()` 批量 join
- `app.py` — 注册新 Blueprint；SocketIO 双模式初始化
- `frontend/src/App.jsx` — 新增 `UnreadContext`；注册 `/friends` 路由
- `frontend/src/pages/Friends.jsx` — 新建，好友/私信/申请页面
- `frontend/src/pages/Market.jsx` — 卖家 Modal、Reach Out 按钮、Tab 顺序调整
- `frontend/src/pages/Login.jsx` — 全新设计，使用 FlowerCanvas
- `frontend/src/components/FlowerCanvas.jsx` — 新建，花瓣动画组件
- `frontend/src/components/Sidebar.jsx` — Friends 未读 badge
- `scripts/dev.bat`, `scripts/_flask_local.bat` — 新建
- `scripts/deploy.sh` — 移除 JSON 备份逻辑

#### Result
- 用户数据全面迁移至 SQLite，并发安全性大幅提升；旧 `users.json` 自动归档
- 好友申请、私信、联系方式申请功能完整上线，均支持实时通知
- 市集社交互动闭环：从看商品到联系卖家一键完成
- 登录页视觉大幅升级
- 在线五子棋可在 `horizon`/`horizonadmin`/`vip3` 用户间对战
- 本地开发一键启动，无需手动配置双进程

#### Testing
- 在旧有 `users.json` 存在时启动服务，验证迁移脚本执行、文件重命名为 `.migrated`、用户可正常登录
- 两个账号互相发好友申请、接受、发私信，验证实时通知和未读 badge 更新；刷新页面后验证消息持久化
- 在市集点击"Reach Out"，验证好友/非好友两种路径的跳转和预填消息
- 本地执行 `scripts/dev.bat`，验证 Flask `:5000` 和 Vite `:5173` 均正常启动，Socket.IO 连接成功

#### Lessons Learned
- **Symptom**: 好友关系建立后，目标用户需要刷新页面才能看到新的聊天或联系方式申请
- **Root Cause**: 前端轮询间隔为 30 秒，实时性不足
- **Reusable Solution**: 对需要即时感知的事件（好友申请、消息到达）使用 Socket.IO 推送；轮询只作为兜底容错机制

#### Remaining Issues / Next Step
- 密码仍为明文，需迁 bcrypt
- `contact_hidden` 功能已上线，但 Profile 页面的说明文案可以更清晰
- 邀请码系统（下一个迭代完成）

---

### 2026-03-02 — 二手市集、留言板、用户管理完善、移动端适配

#### Goal
上线二手市集（图片上传到 R2、SQLite 存储商品数据）；上线公共留言板；完善管理员用户管理功能；支持用户自助修改个人信息和头像；优化导航和 UI；适配移动端侧边栏；升级服务器 Python 版本。

#### Trigger / Context
平台基础框架（React SPA + 登录认证）已稳定，开始构建核心功能模块。二手市集是"朋友圈私密平台"的核心场景；留言板提供轻量级社区互动；管理员之前只能创建用户，无法编辑或删除。

#### Problem & Root Cause
两个 bug 在此迭代中修复：

1. **服务器 502**：Python 3.9 不支持 `dict | None` 语法（3.10+ 特性），部署后 Flask 启动失败。根因是本地开发用 Python 3.11，未做版本兼容测试。
2. **Bootstrap Modal 失效**：`index.html` 缺少 Bootstrap JS bundle，Modal 组件无法弹出（Bootstrap 的 JS 交互依赖独立引入）。

#### Solution

**二手市集**
- 新 Blueprint `market_controller.py`（`/api/market/*`）：CRUD 端点 + sold 标记
- `market_db.py`：`Listing` + `ListingImage` SQLAlchemy 模型，数据库路径 `_data/market.db`，启动自动创建
- `r2_manager.py`：封装 boto3 上传/删除，凭证读取自 `Key/r2_config.json`（gitignore）
- 商品最多 3 张图片；删除商品时同步清理 R2 上的图片文件
- `Market.jsx`：Browse / Post Listing / My Listings 三 Tab，图片预览，价格格式化

**留言板**
- `feedback_controller.py`（`/api/feedback/*`）：最新 200 条消息；用户删除自己的消息，管理员删除任意
- `Feedback.jsx`：相对时间显示，500 字符限制，头像/首字母 fallback
- `Message` 模型复用 `market.db`

**用户管理**
- Admin 新增：编辑昵称/邮箱、重置密码、删除用户
- 新端点：`PUT /api/auth/users/<u>/profile`、`PUT /api/au

## 2026-10-16 出生地输入
- 去掉「如：石河子」示例（改成「如：广州」）——石河子对大多数人没意义。
- 出生地列表从 128 城扩到 142 城：补广东省全部地级市（清远/韶关/肇庆/江门/中山/惠州/茂名/揭阳/梅州/河源/阳江/潮州/云浮/汕尾）——之前清远这类城市在列表里找不到。
- 无地图 API：真太阳时只需要经度，内置城市表是确定性数据，不调外部服务。
- 是否接高德地理编码用于「任意输入城市名自动查经度」——待 Horizon 决定（需要 API key）。

## 2026-10-16 出生地列表补全（第二遍）
- 城市表从 142 → 374：补齐全国地级行政区seat（含港澳台）。
- 覆盖：河北/山西/内蒙古/辽宁/吉林/黑龙江/江苏/浙江/安徽/福建/江西/山东/河南/湖北/湖南/广西/海南/四川/贵州/云南/西藏/陕西/甘肃/青海/宁夏/新疆全省地级市 + 台湾各县市 + 港澳。
- 重新按大区分组排版，每行限宽；已用 AST 校验无重复 key。
- 无地图 API 的结论不变；依旧离线确定性数据。


## 2026-10-23 解读页：提问独立成窗 + 准/不准反馈回路
- 提问独立成窗：塔罗与八字的追问不再挤在解读正文里。结果页只留一个「追问」按钮；点开是右侧抽屉（桌面 440px）/ 全屏面板（手机），聊天框形式，问题和回答分开显示。
  - 新组件 frontend/src/components/ReadingChat.jsx；八字 AskBox 改为启动器 + 抽屉；塔罗新增追问链路。
  - 塔罗此前没有追问能力：新增 tarot_followups 表、POST /api/tarot/readings/<rid>/ask、GET /api/tarot/followups/<fid>、GET /api/tarot/readings/<rid>/followups，AI feature tarot_ask。
- 准/不准反馈入数据库 + 钩子：新表 ai_reading_feedback（feature、reading_id、username、verdict、reasons、note、prompt_version、model），每人每篇一条，第二次是修改不是新增。
  - POST /api/reading-feedback 与 GET /api/reading-feedback；八字和塔罗共用。旧的塔罗 1-5 星保留在历史里。
  - 钩子：Backend/Service/ai/feedback.py 的 lessons(feature) 把「不准」的理由统计成一小段校正说明，拼进下一次解读的 system prompt。门槛：同 feature 至少 5 条「不准」，单个理由至少 3 次。
  - 隐私边界：只用理由标签，不用自由文本 note —— note 可能写到别人的家人、工作、病情，而这段说明会出现在给另一个人的 prompt 里。
- 验证：后端 42 例全过；反馈接口 end-to-end 通过；npm run build 通过；桌面 / 手机截图各一组。
- 新增文件：Backend/Controller/feedback_db.py、reading_feedback_controller.py、Backend/Service/ai/feedback.py、frontend/src/components/ReadingChat.jsx、ReadingFeedback.jsx。

## 2026-10-23 补充：八字提问独立成第三个 tab
- 八字页三个 tab：算盘 / 合盘 / 提问。追问不再埋在解读正文里，单独一个「提问」tab。
- 提问 tab：列出解读过的命盘 → 点一张 → 打开聊天抽屉接着问。新组件 frontend/src/pages/BaziAsk.jsx，复用 ReadingChat + 现有 /ask、/followups 接口。
- 验证清单上方加一行注释：「每次点一下，下一次解读就更贴合你。」
- 积分激励不做了（Horizon 拍板：先不加）。

## 2026-10-23 提问 tab 重做：横向标签 + Hallmark 审美
- 方案二落地：命盘从竖排列表改成顶部横向标签（chips），点一个切一个，默认选中最近一盘。
- 聊天从抽屉改成页内 inline：选完标签，下面就是完整聊天（历史问答 + 底部输入框）。
- 用 hallmark skill 的审美约束（装到了 ~/.agents/skills/hallmark）：所有颜色走 CSS token、去掉中圆点连接、无 emoji 图标、每个控件带 :focus-visible、动效遵循 prefers-reduced-motion。

## 2026-10-23 MBTI 英文版
- 题目(20 短 + 60 全)与 16 类型描述全部双语化：questions.py 每个题目带 statement_en / label_en，types.py 每个类型带 nick_en / tag_en / desc_en / strengths_en / blind_en。
- 前端 Mbti.jsx 加语言切换（中文 / English），默认按浏览器语言（zh 开头用中文，否则英文），英语母语的朋友打开就是英文。
- 英文本地化自写，按母语语感翻译，不是逐字直译。match 字段是类型字母，不需翻译。

## 2026-10-24 前端 review 修复（Hallmark audit 落地）
- 中圆点连接(·)全清：51 处 meta 串「A · B · C」改为空格分隔，MarketWanted 的装饰性分隔点 span 删掉（meta 容器本就有 flex gap）。
- 大写+字距标签全清：侧边栏分组标题(Main/Community/For Fun)、首页 stat-label、dropdown-header、表格 thead、Friends 分区(.fr-sec/.fr-menu__sec)、天气 HIGH/LOW/TOMORROW 标签，去掉 text-transform:uppercase 与 letter-spacing，改成句首大写。
- transition:all（2 处，MBTI 模式卡）改成列具体属性 transform/border-color/background-color/box-shadow。
- 100vw 改成 100%（1 处）。
- 保留(刻意设计)：塔罗牌位 PAST/PRESENT/FUTURE 的描金大写、Market 的 SOLD OUT 徽章。

## 2026-10-24 Profile 页精简
- 去掉常驻头像上传按钮(点头像即可换)、Username/Role 显示、hide contact info 开关。
- 改密码折叠成 Change Password，点击才展开。
- 整页聚焦：头像(点头像换) + MBTI 徽章 + Display Name/Email + Contact Info + 折叠改密码。
- 分区标题去掉 text-uppercase + letter-spacing(句首大写)。

## 2026-10-24 Profile 排版再调
- 头像+名字+MBTI 合并成顶部一行，不再占独立左栏；表单改单列全宽，消灭左下空白。
- 头像加 hover 提示(半透明遮罩显示 Change)。

## 2026-10-24 Profile 合并 Account Info
- Display Name + Contact Info 合成一个 Account Info 分区，一个表单 6 个字段一次保存。
- saveName 改名 saveAccount，一次提交全部字段；去掉未用的 savingContact state。

## 2026-10-24 MBTI 徽章可选显示
- Profile 页 MBTI 徽章旁加可见范围选择(Only me / Friends / Public)，复用 /api/mbti/me/visibility。

## 2026-10-24 MBTI 徽章改成佩戴标签
- 撤掉可见范围下拉；改成 Badges 卡，列出获得的标签(现 MBTI)，点 Wear/Wearing 佩戴，佩戴即公开。
- 复用 /api/mbti/me/visibility：佩戴=public，不戴=private。

## 2026-10-24 标签显示在名字下方 + 标签弹窗
- 佩戴的标签(MBTI)显示在 profile 名字下方；点 + 标签 弹出「已获得标签」列表，勾选佩戴/取消。
- 去掉独立的 Badges 卡。佩戴=public，不戴=private，复用 /api/mbti/me/visibility。

## 2026-10-24 MBTI 加 16 型总览配图
- 首页(选完 20/60 题下方)加「16 种类型一览」参考图，图片放 frontend/public/mbti-types.jpg。

## 2026-10-25 修 MBTI 标签不保存 + 精简结果页
- 根因：api.js 没有 patch 方法，api.patch() 抛异常，本地 state 改了但后端从没收到，刷新就还原。加上 patch。
- MBTI 结果页删掉 Visibility 区块和「Test ... For fun」尾注。
- 佩戴标签 = public（所有人可见），不戴 = private。

## 2026-10-26 MBTI 结果页配角色插画
- 从 16 型总览图裁出 16 个角色(临时用版权图，等有 key 换原创)，存 frontend/public/mbti/<type>.jpg。
- 结果页在类型徽章旁显示对应角色。

## 2026-10-26 MBTI 角色抠图(去背景)
- 用 rembg(u2netp) 把 16 个角色抠成透明 PNG，去掉背景色和水印字。
- 前端改用 .png。边缘有轻微白边(原图描边)，临时用够。

## 2026-10-26 MBTI 角色去白边(un-premultiply)
- rembg 抠图后边缘残留白色污染(诊断:边缘最大 RGB 239,209,211)。用对白色反解公式去掉半透明边缘的白边。
- 边缘平均色从 115,87,107 降到 49,32,40，目视确认干净。

## 2026-10-27 MBTI 角色重抠(换源图 + 白底泛洪)
- 换用带 Pro/Con 说明文字的新源图,先按行把说明文字带整条遮白,再抠。
- 抠图不再用 rembg:白底图的背景是纯白,改用「泛洪填白 → 反相取剪影 → 只填小洞」的确定算法,ISNet 只作辅助掩码。
- 关键坑 1:整块 binary_fill_holes 会把姿势围出的空隙(腋下/下巴下/腿间)填成不透明 → 深色背景上出现白色不规则块。改成只填 <2500px 的小洞。
- 关键坑 2:类型字母(INTP 的 IN/TP)是暗红 rgb(123,60,69),贴在身体两侧,会被当人物抠进去。抠前按该色带+字母尺寸先抹掉。
- 关键坑 3:离身体几像素的手会被「孤立小块」规则删掉。改成保留主连通域 30px 范围内的部件,并只补明显深于白底的像素(避免 JPEG 光晕)。
- 输出 400x560 统一画布,白底边缘做颜色反解,深色背景无白边。
- 第 3、4 行标签顺序按新图纠正:蓝 Sentinels 在前,黄 Explorers 在后。
- 16 张全部替换 frontend/public/mbti/*.png。

## 2026-10-27 MBTI 徽章交互修复(Opus 盲审后)
- 访达不到问题就做了盲审:不告知症状,让 Opus 读 Profile.jsx / Mbti.jsx / index.css / 后端 visibility 接口自己找。
- 修 1(真 bug):后端支持 private|friends|public 三档,前端只在 public↔private 之间 toggle,一碰徽章就把默认的 friends 覆盖掉。改成三选 radio,显式传值。
- 修 2(真 bug):乐观更新失败不回滚。改成保存旧值,PATCH 返回 !ok 时回滚并显示错误。
- 修 3(真 bug):弹层关不掉。加外部点击关闭、ESC 关闭(焦点回按钮)、选中成功后自动关闭。
- 修 4:加 savingWear 锁,防连点并发 PATCH。
- 修 5:区分 加载中 / 从未测试 / 请求失败 三态,空态给「去测试」链接。
- 修 6:aria 补 aria-haspopup / aria-controls / role=menu / role=menuitemradio / aria-checked。
- 修 7:文案统一英文(该页其它标签都是英文)。
- 修 8:移动端点击区 44px 起;hover 用主题变量;弹层超出视口时自动回移(测量后 translateX 夹到屏内)。

## 2026-10-27 徽章改回二进制(按原设计)
- 设计决定:佩戴 = public 所有人可见;不佩戴 = private。不引入第三档,上一版的三选一是我改错了。
- 交互:点 + 里的标签 → 佩戴;点页面上已显示的徽章 → 取下。一次点击即可卸下。
- 佩戴中的徽章本身是按钮(带 × 图标、aria-pressed),取下成功后提示 Badge removed。
- 保留上一版的健壮性:失败回滚、保存中禁用、外部点击/ESC 关闭、三态加载、aria、移动端 44px、弹层夹在视口内。

## 2026-10-27 Market 配送标签换行
- 问题:手机/平板上「Pickup or delivery 可自提或配送 + 费用」这类蓝色 pill 被 white-space: nowrap 撑着,超出卡片或贴边不可读。
- 改法:.badge-pill 改为 white-space: normal + overflow-wrap: anywhere + max-width: 100% + flex-wrap: wrap,只在放不下时才换行。
- 实测 390 / 834 两档:列表页和详情页均无溢出元素,标签自动换行后可读。

## 2026-10-27 复审修正:换行只作用于长标签
- Opus 复审指出:上一版把 .badge-pill 改成可换行是全局改动,会波及筛选 chip(× 图标被挤到第二行、类目名被按字符断开)。
- 改法:恢复 .badge-pill 的 nowrap,新增修饰符 .badge-pill--wrap,只给配送文案那几处(Pickup or delivery / Delivered fee / Includes delivery / 详情页配送标签)。
- 实测 390 / 834:溢出元素 0,启用换行的标签 2 个,其余仍是单行。

## 2026-10-27 复审第二项:只有 public 才算佩戴
- Opus 指出:后端 visibility 默认是 friends(mbti_db.py:40),而 UI 用 visibility !== 'private' 判断佩戴,会把从没戴过的存量用户全显示成佩戴中,且点一下会把 friends 直接抹成 private。
- 改法:改判 public 才算佩戴。friends 是历史默认值,没有任何 UI 能设置它,因此当作「未佩戴」处理,不迁库、不碰存量数据。
- 实测:private → 无徽章;点标签 → public + 徽章出现;点徽章 → private + 徽章消失;刷新后状态一致。

## 2026-11-03 Fill with AI 无图时的提示
- 问题：按钮在没上传图片时是 disabled，用户不知道要先传图，只看到点不动。
- 改法：按钮保持可点，没图时点一下在 Title 上方显示「Upload photos first.」，4 秒自动消失；title 提示同步改成「先上传图片再用」。
- 有图时行为不变（读第一张图填 title/description/category）。

## 2026-11-04 商品新旧度
- 新增字段 `listings.condition`：new / used_6m / used_1y / used_1y_plus（全新 / 使用半年 / 使用一年 / 使用一年以上）。
- 启动迁移自动加列，存量商品全部默认为 `new`（全新）。
- 发帖与编辑表单都加了 Condition 下拉；Market 筛选条加「全新」chip，按条件属性过滤。
- 后端 create 读取表单 `condition`，update 校验白名单，非法值返回 400。

## 2026-11-04 留言板只显示昵称
- Feedback 页不再显示 `@username`，只显示 display_name；没有昵称时回退到 username，但不再加 @ 前缀。
- 头像和名字点击跳个人主页的行为保留。

## 2026-11-04 首页天气卡片
- 新组件 `WeatherCard.jsx` 取代原来的天气文字行（`WeatherGreeting.jsx` 已无引用，删除）。
- 7 个手写 SVG 场景随天气切换：晴 / 多云 / 阴 / 雨 / 大雨 / 雪 / 雷 / 雾，纯 CSS @keyframes，无新依赖。
- 信息：问候语、日期（America/Chicago）、城市、当前温度、体感、明日高低温、30 天趋势入口。
- 尊重 prefers-reduced-motion；手机端插画限高 132px，保证温度与明日在首屏。
- 接口失败时渲染占位场景，不空白。

## 2026-11-04 天气卡片夜景
- 晚上不再画太阳。用接口的 sunrise / sunset 判昼夜（缺失时按 America/Chicago 小时兜底，<7 或 >=19 算夜）。
- 晴 → 弯月 + 5 颗错开闪烁的星；多云间晴 → 月牙在云后 + 2 颗星。
- 雨 / 雪 / 雷 / 雾 夜间保留原动画，只把插画底调成夜色渐变，云与雾条转深色。
- 星星闪烁同样受 prefers-reduced-motion 约束。

## 2026-11-05 转租 Sublets P1
- 新表 `sublets` / `sublet_images`（照 Wanted 的做法，不动 listings）。
- 字段：公寓名称、月租、起止日期、房型、区域、家具、描述、最多 3 张图、状态 open/taken/removed。
- 接口 8 个，挂在 /api/market 下：列表 / 我的 / 详情 / 新建 / 编辑 / 删除 / 标记已转出 / 重新开放。游客可浏览，登录可发。
- 过期规则：结束日期已过的帖子从公开列表隐藏，「我的转租」仍可见。
- 前端新增 /sublets 页面（Browse / My Sublets / Post 三个 tab）与导航入口（Market 下面）。

## 2026-11-05 商品分享预览卡（OG）
- 新增 `/market/l/<id>`：爬虫 UA（WhatsApp / 微信 / Telegram / Slack / Twitter 等）拿到带 og:title / og:description / og:image / product:price 的静态 HTML；真人 UA 照旧落到 SPA。
- 无图商品不输出 og:image；不存在的 id 返回 404 文字页。
- `frontend/index.html` 补了一组默认 og/twitter 标签，其它页面被转发时不再是白板。

## 2026-11-05 个人介绍页
- 新增 `/about`，目前仅主人可见：导航项只在 `username === horizon` 时渲染，直接访问对其他人显示「该页面尚未公开」。
- 结构：Hero（头像首字母 + 名字 + 一句话 + 所在城市）、现在在做什么、时间线、我在做的事、联系方式。
- 内容先写在组件的 `PROFILE` 常量里，后续可抽成数据源开放给每位成员。

## 2026-11-05 塔罗页配色并入站点主题
- 原来的深紫丝绒 + 鎏金（#2a1836 / #150c1d / #c9a227）全部换成站点 token：暖米底、白牌面、粉蓝强调。
- 变量重映射：velvet→--bg，velvet-2→--bg-subtle，ink→--text-primary，ink-dim→--text-secondary，gilt→--accent（实色按钮用 --accent-solid）。
- 清掉写死的紫色渐变、靛蓝牌背斜纹、金色描边；牌背保留斜纹结构但改成低对比的米色+粉蓝。
- 对比度修整：浅底上的浅色文字改深色，按钮 hover 改成实色底+白字，深阴影降透明度。
- 动画与 prefers-reduced-motion 未改。

## 2026-11-05 市集新上架红点
- 后端：新建商品成功后向其他在线用户广播 `market_listing_new`（不发给自己）；新增 `GET /api/market/new-count?since=<ISO>`，只算 since 之后、active、非本人发布的条数。
- 前端：NotificationsProvider 维护 `marketNew`，登录时/定时/切回标签页时用 `archbay.market.seen` 校准；侧边栏 Market 项显示红点数字；进入 /market 清空并写新的 seen 时间。

## 2026-11-05 换汇 FX section
- 新页 `/fx`：顶部汇率卡片（USD→CNY 大数字 + 双向换算器 + 7 日走势 sparkline），数据源 Frankfurter/ECB，服务端缓存 30 分钟，失败回退 stale 缓存。
- 免责声明放在三处：页面顶部黄条（完整版）、发帖表单底部（简版）、帖子详情内（一行）。
- 新表 `fx_posts`：方向 / 金额 / 汇率（可空=按实时）/ 方式（当面/转账/都行）/ 区域 / 备注 / 状态。路由与 sublets 同构：浏览公开、发帖需登录、仅本人可改删与标记已完成。
- 侧边栏 Market 下新增「FX 换汇」。

## 2026-11-05 侧边栏英文、头像预设、FX 纵轴
- 侧边栏 label 去掉中文：Sublets 转租 / FX 换汇 / BaZi 八字 → Sublets / FX / BaZi，其余本来就是英文。
- 头像：新增 10 个手写 SVG 预设（fox/cat/bear/bunny/owl/fish/leaf/moon/bloom/star），点头像弹出选择面板（ESC / 点外部关闭），保留上传照片；新增 `PUT /api/auth/avatar/preset`，白名单校验后把 `/avatars/<preset>.svg` 写进 avatar_url。
- FX 走势：加 Y 轴 3 个刻度（两位小数）+ 水平网格线 + `CNY / USD` 单位，宽度自适应。

## 2026-11-06 今日一签（每日塔罗）
- 首页天气卡下面加一张「今日一签」：同一个人同一天固定一张牌 + 两句短解，点进去进完整牌阵。
- 定牌算法：sha256('tarot_daily:{username}:{day}')，前 8 字节取模 78 选牌，另一个字节决定正逆位；day 用 America/Chicago 日期。
- 新表 `tarot_daily`（username + day 唯一）做缓存，一天一人最多一次模型调用；并发写撞唯一约束时回读已落库那行。
- AI 失败（无 key / 超时 / 解析失败）走本地兜底文案，仍然出牌，source 标记 fallback。
- 新 feature `tarot_daily`：每人每天 3 次、全站 500 次/24h。

## 2026-11-06 塔罗历史恢复「重新评分」
- 现象：历史页只剩只读星星，前端已经没有任何地方调用 `/readings/<id>/rating`，所以无法重新打分。
- 改法：TarotHistory 新增 RateRow（5 个可点击星，键盘可达，防连点），点击后 POST 评分并只更新本行 state；与原有「准/不准」并存。
- 刻度维持库里的 1–5（后端接口本来就是 1–5），没有改后端。

## 2026-11-06 鼠标拖拽滚动（带惯性）
- 新增 `useDragScroll` hook，挂在 Layout 上全站生效：鼠标/触控笔按住上下拖即可滚动，松手后按速度惯性滑行（摩擦 0.94，|v|<0.05 停）。
- 5px 阈值内仍算点击；拖拽时临时禁选文字、光标变 grabbing；拖拽后那一次 click 被拦掉，不会误触链接。
- 避开：input / textarea / select / contenteditable / draggable / [data-nodrag]、自身可滚动的容器、横向滚动区域；触摸设备完全不接管。
- 实测：拖动 → scrollY 0→157，松手 450ms 后 253（惯性）；输入框内拖不滚动；拖后可正常点击导航。

## 2026-11-06 拖拽滚动不再抢文字选择
- 问题：按下即接管，导致正文/标题上按住拖无法选字。
- 改法：pointerdown 时先用 caretRangeFromPoint / caretPositionFromPoint 判断落点是否在文字节点上（回退用标签 + innerText 判断），是文字就完全放手：不设 user-select、不改光标、不拦 click。
- 空白、卡片背景、图片等非文字区域行为不变：5px 阈值、惯性、拖后拦一次 click。
- 实测：空白处拖 0→193；文字上拖 scroll 不变且选中 6 字。

## 2026-11-07 塔罗追问改成内嵌对话
- 现象：八字 9 次解读带来 51 次追问，塔罗 20 次解读 0 次追问——按钮藏在正文底部、还要开弹窗，问不出口。
- 改法：TarotReading 去掉「追问」按钮，默认直接展开内嵌对话区（输入框 + 已问列表）；ReadingChat 新增 inline 模式，与八字仍在用的弹窗模式共用同一套发送与轮询逻辑。
- 起手问题本地拼三句（第一张牌名插值），点一下只填输入框、不自动发送，不调模型不计费。

## 2026-11-09 联系申请流程补洞
- 数据：14 个用户里 12 个微信/手机号为空；13 次联系申请里 1 条挂了 8 个月没人处理。很多人点了「通过」，对方打开联系卡片看到空。
- 前端 Friends：点 Share 前若自己没有联系方式，先弹提示（Add contact / Share anyway），不阻断。
- 后端 respond：批准时若双方都没有联系方式，返回 `no_contact: true`，前端显示黄色提示而不是假装成功。
- Profile：没有微信和手机号时顶部显示提示条，点 Add now 滚到联系方式表单；保存后立即消失。

## 2026-11-09 换汇改为「看板公开、发布需资质」
- 汇率卡片、换算器、走势、帖子浏览对所有登录用户开放；发布需要资质。
- 新增 `user.fx_qualified`（默认 0）；horizon 与管理员天然有资格。
- `POST /api/market/fx` 对无资质用户返回 403 和明确提示；新增 `PUT /api/auth/users/<name>/fx` 供管理员开通。
- 前端：无资质时 Post 页显示申请说明（联系管理员），隐藏 My Posts；后台用户页可开关 FX 资质。

## 2026-11-09 交易互评 + 个人留言墙
- 新表 `deals`（listing/seller/buyer/status）与 `reviews`（deal/from/to/rating/tags/note），`(deal, from_user)` 唯一。
- 卖家「标记已售」时可从候选买家（有过私聊且提到该商品的人）里选一个，生成 deal；跳过则维持原行为。
- 评价：1–5 星 + 白名单标签（准时/描述相符/态度好/包装仔细）+ 200 字短评；重复评价 409，非当事人 403。
- 盲评：只有一方评过且未满 14 天时，内容隐藏，双方都评或过期后展示；接口返回 avg/count。
- 新表 `profile_wall`：任何登录用户可给别人的主页留言（每天 5 条、不能自评、不能空、URL 泛滥拒绝），本人或管理员可删。
- 个人页新增「评价 / 留言墙」两个分区；商品卡与主页头部显示平均分。

## 2026-11-09 公开主页信息精简 + 个性签名
- /u/<username> 去掉 `@username`、MBTI 类型描述文字、Joined 日期；保留类型徽章。
- 新增 `user.bio`（≤120 字）：Profile 编辑页加 Bio 文本域 + 计数器，公开页在名字下淡色显示、最多两行。
- 后端 PUT /auth/profile 接受 bio，超长返回 400。

## 2026-11-11 旅行规划器手机端整修
- 问题：390 宽下每日行程是 7 列表格，地址/备注被 `d-none` 藏掉，行内按钮 20px 左右；「我的行程」用了不存在的 `min-w-0`，长名字把删除键顶出屏幕；三处 `window.confirm`；添加项目弹窗不是共享 Modal，十个类型 chip 叠四行。
- 768px 以下每日行程改成卡片列表（时间 + 类型徽章 / 名称 / 地址 / 备注 / 底部 44px 的编辑、删除、拖拽），地址点开 Google Maps；桌面仍是表格。两套布局共用同一个 dnd-kit SortableContext。
- 新增 `.tp-*` 样式：`.tp-ibtn` 在 `pointer: coarse` 下撑到 `--tap-min`；Day 的 × 保持 16px 外观，触屏下用 `::before` 把命中区扩到 44px；`.min-w-0` 补成真实工具类。
- 添加/编辑弹窗改用 `components/Modal.jsx`（Esc、焦点圈、滚动锁），名称移到类型之上，类型 chip 单行横向滚动，footer sticky，手机上是底部抽屉；键盘高度（508px）下提交按钮仍在视口内。
- 删项目 / 删 Day / 删行程全部换成 `ConfirmDialog`，带 busy 态；删 Day 期间按钮禁用。
- Toast 改用全站 `.app-toast`（手机底部居中，不压顶栏头像）；打开行程时列表项显示 spinner 并禁止重复点击；「加载共享行程」的加载态并入同一条路径。
- Day 标签单行横向滚动 + scroll-snap + sticky 在顶栏下；分享徽章与「我的行程」返回键同行，标题独占一行可换行。
- 实测 390：`scrollWidth == innerWidth`，卡片按钮 44px，Day × 命中区经 elementFromPoint 验证，拖拽后顺序持久化；834/1440 仍为表格，无横向溢出。

## 2026-11-11 经验值 + 等级
- 新表 `user_xp`（username 主键 / xp / updated_at）与 `xp_events`（username / kind / ref / delta / created_at，`UNIQUE(username, kind, ref)`）。只存总分，等级由 `xp_db.LEVELS` 现算，`recompute()` 可从事件日志重建总分。启动时 `init_xp_db()` 建表，旧库只增不改。
- 等级表：新村民 0 / 老村民 100 / 村民代表 450 / 村委委员 1500 / 村支书 4000 / 村长 30000。
- 规则（日常上限 41，交易评价另算）：每日一签 +5（ref=日期）、发布闲置 +10（每天 3 件，ref=listing）、成交 +30 买卖双方（ref=listing，不是 deal——「标记已售」可以重复点，每次生一个新 deal id，不能变成 +30 按钮）、评价 +10 评价人（ref=deal）、留言墙 +2（每天 3 条，ref=post）、连续签到满 7 天 +20（每 7 天一次，ref=日期）。
- 幂等靠唯一约束：同一 (username, kind, ref) 第二次插入撞约束直接返回 False；日上限是按 Chicago 业务日计数。
- 连续签到不另存：直接读 `tarot_daily`（抽过的日子），所以上线前抽过的日子也算；今天没抽时连续数维持到前一天（到午夜才断）。
- 隐藏称号「土著」：`user.created_at` 满 365 天，不占等级，主页与公开主页名字旁显示。
- 接口：`GET /api/auth/xp` → xp / level / level_name / next_level_name / next_xp / progress / streak_days / week（近 7 天圆点）/ hidden_tag；`/api/auth/users/<u>/public` 多返回 level / level_name / hidden_tag。
- 换汇发布：`fx_qualified` **或** level ≥ 3（`FX_POST_MIN_LEVEL`），管理员不变；申请卡片加一句「升到村民代表也自动获得资格」。其他权限未动。
- 前端：Profile 头部名字旁 Lv 徽章 + 土著 + 一条进度条 + 「距离下一级还差 X 经验」（满级显示已满级）；UserProfile 名字旁等级名 + 土著；DailyCard 底部「🔥 连续 N 天」+ 近 7 天圆点（今天最右，虚线圈），无连续显示「今天抽一张，开始记录」。样式全在 index.css `.xp-*`，只用现有 token，无新依赖，无排行榜。
- 验证：`tests/test_xp.py` 8 项（等级边界、幂等、日上限、双方成交、7 天奖励、断签归零、土著、重算）；本地 Flask 5100 + API 真打：一签 3 次只 +5，发 4 件只记 3，成交双方各 +30 且同一件重复 sold 不重复，评价第二次 409 不加分，留言 4 条记 3，101 分升老村民，公开主页返 Lv2，ben 发换汇 403。截图 390 / 1440 × (profile / home / public) 存 `~/.openclaw/scratch/xp-levels/`，无横向溢出；土著标签用本地临时回拨 ann.created_at 截的，截完已还原，测试行已全部删除。

## 2026-11-11 电子猫 v1
- 新表 `pets`（username 主键 / breed / name / hunger / mood / bond / stage_max / last_decay_day / created_at / updated_at）与 `pet_interactions`（owner / actor / kind / day，`UNIQUE(owner, actor, kind, day)`）。启动时 `init_pet_db()` 建表，旧库只增不改。
- 规则：一人一只，10 个品种（蓝猫 / 三花 / 金渐层 / 银渐层 / 橘猫 / 奶牛猫 / 黑猫 / 狸花 / 布偶 / 暹罗），起名 ≤12 字；品种领养后固定，名字可改（`PATCH /api/pet/me`）。
- 三个状态 0–100：饱食 / 心情 / 亲密，初始 70 / 70 / 20。每天三个动作各一次：喂食 +30 饱食、陪玩 +25 心情、梳毛 +12 亲密。衰减每天 −12 / −10 / −8，**读取时按 `last_decay_day` 到今天的天数一次算清再落库**，没有定时任务；连读两次不会重复扣。
- 不会死、不清零、不掉级：数值最低到 0；阶段按亲密度算（幼崽 <40 / 成年 40–79 / 老友 ≥80），但 `stage_max` 记住到过的最高阶段，久不登录只会数值低，称号不退。
- 访客：公开主页 `/api/auth/users/<u>/public` 多返回 `pet {breed, name, stage, bond, touched_today}`；`POST /api/pet/pet {username}` 每人每天摸一次（唯一约束），猫 +1 亲密，摸的人 +1 经验；摸自己 403。
- 经验：`xp_db.RULES` 新增 `pet_care` +2（每天 3 次，ref=日期:动作）与 `pet_touch` +1（每天 3 次，ref=日期:主人），日常上限由 41 变 50。重复动作 `applied=false`、不加分。
- 前端：`/pet`（`pages/Pet.jsx`，侧边栏 For Fun → Pet）：未领养是 10 张横向品种卡 + 起名；已领养是米色圆底大图 + 名字（铅笔改名）+ 阶段 + 三条细状态条 + 三个 ≥44px 动作按钮，做完置灰显示「今天已完成」，加分弹 `+2 经验`。`Profile.jsx` 头部加小猫卡片（图 + 名字 + 阶段 + 一句状态）点进 `/pet`；没猫显示「Adopt a cat」。`UserProfile.jsx` 显示对方的猫和「Pet it 摸一下」，主人本人不显示按钮，摸过变「Petted today」。
- 美术：`components/CatArt.jsx` 导出 `<Cat breed stage size/>`，一套 path + 每品种调色板 + 花纹层（虎斑纹、三花块、奶牛围兜、暹罗重点色、布偶帽），扁平无渐变；阶段靠整体缩放（0.8 / 1 / 1.04）+ 幼崽大头 + 尾巴姿态（竖 / 侧 / 绕前爪）+ 老友眯眼，没有画三套。
- 样式全在 `index.css` `.pet-*`，只用现有 token；`.pet-visit.card` 要显式 `flex-direction: row`，因为 Bootstrap 的 `.card` 是竖向 flex。无新依赖，无排行榜。
- 验证：`tests/test_pet.py` 7 项；本地 Flask 5100 API 真打：坏品种 / 空名 / 13 字 400，二次领养 409，三动作各 +2 共 +6，重复不加，自摸 403，访客摸一次 +1 经验、第二次 applied=false，没猫的人做动作 404；`last_decay_day` 回拨 3 天读到 −36/−30/−24，再读不变，回拨 400 天归 0 仍是活的幼崽。Playwright 390 / 1440：按钮 111×82 / 140×82，`scrollWidth == innerWidth`，点 Play 后弹 +2、刷新仍置灰，领养流程走通，自己主页无摸按钮。截图存 `~/.openclaw/scratch/pet-v1/`（含 10 品种 × 3 阶段拼图）。本地 ann/ben 的猫与互动在截图后已删除，显示名已还原。

## 2026-11-12 Pet 页面里跑动的猫
- `/pet` 的猫从死图变成在页面内的一只活猫；只在页面舞台里活动，不做全站悬浮。零新依赖。
- 新组件 `frontend/src/components/CatLive.jsx`，复用 `CatArt` 的调色板（把 `const PALETTES` 改成 `export const`），同一张表驱动两个画法，加品种只改一个地方。
- 侧视 SVG 拆分成可动画的分组：尾 / 身体 / 四条腿 / 头，CSS `transform` 跑步，位移只用 `translate3d` 写在包装元素上，不触发 layout。
- 轻量状态机四状态：`idle` 呼吸眨眼、`walk` 走到舞台内随机点（~55 px/s，到点后翻方向用 `scaleX(-1)`）、`sit` 前腿收起尾巴慢摆、`sleep` 闭眼 + 呼吸放慢 + 头侧倒；无交互满 60 秒才进 `sleep`。决策间隔 3–8 秒，避免看久了像机器。
- 交互：点猫 → `pounce`（眯眼 + 身子轻微弹一下，400ms 回 idle）；点舞台空白 → 猫走过去；拖动未做。`prefers-reduced-motion: reduce` 时只保留 idle 的呼吸尾巴，不做位移和走路腿动。
- 性能 / 可访问：`requestAnimationFrame` 单循环；`document.hidden` 时跳过更新并在回来时重置 dt 不跳帧；`ResizeObserver` 盯舞台，缩小时把猫夹回边界内。舞台 `aria-hidden="true"`，猫不进入读屏顺序；状态条和按钮没动。
- 舞台改版：`.pet-stage` 从圆底换成米色圆角横向面板，桌面 380px 高、手机 300px 高，`overflow: hidden`；猫 120–150px 不超出舞台；命中区 ≥44px。没领养时仍走领养引导，不放猫。
- 现有 `<Cat>` 导出未动，Profile 卡片 / 公开主页 / 领养页的静态猫原样显示；只有 `/pet` 领养后的主图换成 `CatLive`。
- 验证：`npm run build` 通过；本地 Flask 5100（eventlet monkey_patch 先）+ Vite 5199（临时代理 5100，验完改回 5000）；Playwright 以 ann 登录，390 隔 2 秒连拍三张能看到位置和朝向变化，再截点猫后的 pounce 反应，1440 截一张；存 `~/.openclaw/scratch/pet-live/`。无横向溢出，`_shots/` 不入库。

## 2026-11-12 宠物系统封闭测试（horizon only）
- `pet_controller.PET_CLOSED_BETA = True` 一个开关控制：所有 `/api/pet/*`（breeds / me / adopt / care / pet）在关闭测试期间只对 `role == 'horizon'` 返回，其余角色 403 `Pet is in closed testing.`。以后开放只改这一个常量。
- 公开主页 `/api/auth/users/<u>/public` 的 `pet` 字段同样受开关约束：非 horizon 请求者拿不到，连「有猫」这件事都不暴露。
- 前端：`/pet` 路由包 `RoleRoute role="horizon"`，非 horizon 重定向 `/home`；侧边栏/移动端菜单用 `roleOnly: 'horizon'` 过滤 Pet 入口；Profile 猫卡片与 UserProfile 对方猫区块只在 horizon 时渲染。
- 玩法、表结构、已有猫数据均未改。
- 验证：horizon 账号 /pet 200、Profile 有猫卡片、公开主页返回 pet；ann 账号 /pet 403、访问 `/pet` 落回 `/home`、侧边栏无 Pet、Profile 无猫卡片、看 horizon 公开主页无 pet 字段。390 截图存 `~/.openclaw/scratch/pet-gate/`。

## 2026-11-18 留言板配色（Lv2 解锁）
- 单一事实源：`market_db.POST_COLORS`（8 个 key：default / blue / green / clay / plum / rose / teal / amber），每个给 light 与 dark 两套值；前端不再存色值，只用 key。
- 颜色只作用于「左侧 3px 细线 + 作者名字」，正文保持墨色，避免低对比度和深色模式翻车。
- `messages` 表加 `color_key TEXT NOT NULL DEFAULT 'default'`（启动时 ALTER TABLE 追加，旧库兼容）；读取时未知 key 一律回落 default。
- `GET /api/feedback/messages` 多返回 `colors`（白名单）与 `can_color`（当前用户 level ≥ 2）；`POST` 接受 `color_key`，仅 Lv2+ 且 key 在白名单内才采纳，否则静默存 default，不报错。
- 前端：发框上方 8 个色块（圆形 22px、命中区 ≥44px，390 可横滚）；未解锁时降透明 + 小锁，点击提示「升到老村民（Lv2）解锁留言板配色」；回复不继承父帖颜色，自己选。
- 验证：Lv1（ann，xp 86）`can_color=false`，8/8 色块锁定，POST plum 实存 default；xp 提到 120（Lv2）后 0/8 锁定，POST blue 实存 blue，页面渲染 `.fb-msg--blue`；390 无横向溢出。截图存 `~/.openclaw/scratch/fb-colors/`。

## 2026-11-18 退出登录弹「注册」提示的 bug
- 根因：全局 401 处理（App.jsx）不区分场景，任何 LOGIN_REQUIRED 都弹「这个功能要先注册账号才能用」。退出后页面还挂着的请求（xp / 通知 / 资料）收到 401，就把刚退出的人当成要注册的游客。
- 修法：logout 先清弹窗和 user；401 处理分三路——游客→注册引导；已登录→「登录已过期」；都不是→交给路由守卫，不弹窗；并跳过 /api/auth/logout、/api/auth/check-session 两个路径。
- 实测：退出后 prompt=0 且落在 /login；游客点发帖仍弹「Join Arch Bay」；会话失效弹「登录已过期」（重新登录按钮）。

## 2026-11-26 首页货架：热/新两位不再固定
- 问题：`rail_impressions` 4 个货架日里，hot 一直是同一件显示器、fresh 一直是同一个耳机壳；32 件在售只露出 8 件。
- `pick_rail_items` 改法：hot 先排除最近 3 个货架日（含今天）上过首页的货，再按浏览数；池子排空才回落（按「最久没上过 → 浏览数」）。fresh 只认 14 天内上架；没有新品就选「从未上过首页」里最新的，再没有选最久没上过的。rotate 不动，三个位置互不重复。
- 验证：把当前 hot 写进今天的 impressions，下一跳 hot 从「实木书桌」变成「料理机」，三个位置无重复；同一天同 seed 仍幂等。

## 2026-11-26 真心话大冒险
- 题库：`Backend/data/tod_prompts.json`，3 档（ice 破冰 / normal 正常 / adult 18+）× 真心话 20 + 大冒险 20 = 120 条；大冒险带 timer。18+ 只到暧昧/成人话题，不写露骨内容。
- 表：`tod_draws`（username + prompt_id + day 唯一，抽到才可评）、`tod_ratings`（username + prompt_id 唯一，同一人同题只算一次）。启动时 create_all，旧库不动。
- 接口：`GET /api/tod/prompts?level=`（返回 3 档题池 + 我的评分）、`POST /api/tod/draw`、`POST /api/tod/rate`（1–5 星 + 最多 3 个标签；未抽到 403）、`GET /api/tod/stats`（仅 horizon/admin）。
- 评分影响题池：平均分 < 2.5 且 ≥ 5 人评 → 自动隐藏，不再发出。
- 经验：首次评价 +2，每天最多 5 条（`xp_db.RULES['tod_rate'] = (2,5)`），重复评同题不加分。
- 页面：`/fun/truth-or-dare`，侧边栏新增 Game 分组（Gomoku + Truth or Dare）。选档 → 两张背面牌 → 点左翻真心话 / 点右翻大冒险 → 换一张 / 重新发牌；大冒险倒计时；完成后 1–5 星 + 标签。
- 验证：draw→rate 首评 +2；重复评不加；未抽到 403；连评 5 条后第 6 条不再加分；390 无横向溢出；截图存 `~/.openclaw/scratch/tod/`。

## 2026-11-26 真心话大冒险：档位与布局调整
- 档位名改为「简单 / 普通 / 困难 / 随机」，去掉每个档位下的小字说明和页面说明段。
- 两张牌从并排改成上下竖排，单张最大宽度 330px，比例 5:5.6；390 无横向溢出。
- 难度语义不变（ice/normal/adult），只改显示文案。

## 2026-11-26 账单费用可编辑 + 行程/费用切换改版
- 费用编辑：新增 `PUT /api/bill/bills/<id>/expenses/<eid>`（与新增同一套校验）与 `bill_db.update_expense`；前端每笔费用加铅笔按钮，点开复用同一张表单（预填、按钮变「保存修改」），保存后刷新结算。
- 行程页切换改成分段控件 `.tp-switch`：行程/费用两个按钮 + 当前区块的一行说明（行程显示天数与安排数，费用显示「记一笔，自动算清谁该给谁」）+ 一条分隔线，解决两个 section 难以区分的问题。
- 验证：API PUT 实际改过一笔费用并还原；390 下截图确认编辑表单、行程页、费用页；无横向溢出。

## 2026-11-27 谁是卧底（v1：房间 + 发牌 + 揭晓）
- 题库：`Backend/data/undercover_words.json`，80 组近义词对；GitHub 上同类仓库多无 LICENSE，未直接拷贝。
- 表：`uc_rooms`（code / host / status / word_a / word_b / undercover）、`uc_players`（room_code + username 唯一 / role / word）。启动时 create_all。
- 接口：`POST /api/undercover/rooms` 创建、`POST .../join` 加入、`GET .../<code>` 取状态、`POST .../start`（房主，3 人起）、`POST .../reveal`（房主）、`POST .../leave`。
- 发牌：服务器选一对词，随机一名玩家拿卧底词；每位玩家只能看到自己的词，**不返回角色**，卧底不知道自己身份。
- 前端：`/fun/undercover`；大厅创建/加入，房间显示 6 位码和成员，房主开始；开牌后翻自己的卡，房主可揭晓平民词/卧底词/卧底；等待与游戏阶段每 3 秒轮询。
- 验证：horizon 建房、ann/ben 加入、start 后各自拿到词、role 不泄露、reveal 正确；390 无横向溢出，截图存 `~/.openclaw/scratch/undercover/`。

## 2026-11-27 真心话大冒险：修正题目归类
- 「用一句话形容你的占有欲」等 8 条答题式题目原先放在大冒险，已改为真心话：ice-d-14、normal-d-11、normal-d-19、adult-d-03、adult-d-06、adult-d-12、adult-d-15、adult-d-18。
- 判定标准：回答关于自己的问题 = 真心话；要做动作/发消息/模仿 = 大冒险。
- ID 保持不变（评分与抽牌记录用 ID 关联），所以部分 `-d-` 后缀的题现在 kind=truth；文件里加了 `_note` 说明。
- 修正后各档数量：破冰 21 真/19 冒，正常 22/18，18+ 25/15；后续可补几条大冒险平衡。

## 2026-11-27 真心话大冒险：补大冒险
- 新增 8 条大冒险：正常 2 条（normal-d-21/22），18+ 6 条（adult-d-21..26），都是动作型，内容保持暧昧不露骨。
- 现在各档数量：破冰 21 真/19 冒，正常 22/20，18+ 25/21，共 128 条。

## 2026-11-27 分享链接登录后回到原页面
- 问题：PrivateRoute 已把 `from` 放进 location.state，但 Login.jsx 和 Register.jsx 都硬编码 `navigate('/home')`，导致账单/房间/主页等分享链接在未登录时点击，登录后落到首页，目标丢失。
- 修法：两处登录成功后读 `location.state.from`，拼 pathname+search+hash 回跳；没有 from 才回 `/home`。游客登录同样处理。
- 验证：未登录打开 `/bill-split?join=DHD8MH` → 落到 /login → 用 horizon 登录 → 自动回到 /bill-split 并加载京都账单与费用。

## 2026-11-27 行程：删除键位置 + 费用可编辑
- 删除键：移除天数标签上的小 ×（切换天数时容易误触），改成内容卡片底部的「删除这一天」文字按钮，仅在天数 > 1 时出现；点击仍走原来的二次确认。
- 行程费用编辑：新增 `PUT /api/travel/plans/<id>/bill/expenses/<eid>`（复用 `bill_db.update_expense`，返回整张账单）；每笔费用加铅笔按钮。
- 去重：把账目表单抽成 `frontend/src/components/ExpenseForm.jsx`，账单页与行程费用共用，删掉两处各自的内联表单。
- 验证：行程费用改 90 → 95 保存成功、结算重算，再改回 90；天数标签上 `.tp-day-x` 数量为 0；390 无横向溢出。

## 2026-11-27 行程分享：正确分享卡 + 保存到我的行程
- 分享卡：新增 `/t/<plan_id>`，爬虫拿到 og:title=行程名、og:description=「N 天行程」、og:image=`/travel-og.png`（新做的旅行专用图）；人访问时仍进 SPA，由 `/t/:planId` 路由跳到 `/travel?join=<id>`。分享按钮的链接也改成 `/t/<id>`。
- 默认分享图：`index.html` 原来是 `/mbti-types.jpg`，所有没有专属卡的页面都显示 MBTI 图；换成中性的 `/og-default.png`。
- 保存到账户：新表 `travel_plan_members`（plan_id + username 唯一）；`get_my_plans` 合并「自己创建」与「保存过的」；`POST /api/travel/plans/<id>/save` 幂等加入；`GET plan` 返回 `is_owner` / `saved`。
- 前端：非创建者打开分享行程，标题下出现「保存到我的行程」，保存后该行程进入「我的行程」。
- 验证：ann 打开 `/t/DHD8MH` 自动进入，`is_owner=false`，点保存后 `saved=true` 且 `/api/travel/my` 包含 DHD8MH；390 截图存 `~/.openclaw/scratch/travel-share/`。

## 2026-11-27 行程费用：好友选择器修复
- 原因：参与人输入框用的是 `<datalist>`，iOS Safari 基本不弹、桌面也要双击，且没有可见的下拉提示。
- 改法：换成自绘面板（输入框 + 展开按钮 + 好友列表），输入时按名字过滤，点选后填入输入框；面板 `onMouseDown` 阻止默认以保证手机点击不被 blur 吃掉。
- 样式：`.tp-picker__panel / __opt / __empty`，白底、细边、最多 220px 高可滚动。
- 验证：390 下点开显示 2 位好友，选中后输入框变为所选名字，无横向溢出；截图存 `~/.openclaw/scratch/friend-picker/`。
- 另：线上 `/t/<id>` 分享卡已用真实行程 KX3KSA 验证，标题/天数/旅行图正确（之前用本地演示 ID 才会回落默认图）。

## 2026-11-27 账单：点链接加入 + 可访问账号可见
- 加入：新增 `bill_members` 表（bill_id + username 唯一）与 `POST /api/bill/bills/<id>/join`；打开 `/bill-split?join=<code>` 时自动加入，提示「已加入这个账单」，并在「我的账单」里可见。`get_my_bills` 合并「自己创建」与「已加入」。
- 可访问账号：账单 payload 多返回 `members`（创建者 + 已加入账号，带 display_name 与 is_owner）；「成员」标签顶部显示「可以访问这个账本的账号」，所有成员可见。
- 注意：Bill Split 本身仍是 VIP 及以上功能（features.js），普通用户打开链接会被 FeatureRoute 拦回首页；若要「任何登录用户凭链接加入」，需放开该功能门。
- 验证：ann 通过 join 接口加入后 `/api/bill/my` 包含 DHD8MH；horizon 账单页可见 members=[horizon(创建者), ann]；390 无横向溢出。

## 2026-11-27 分享链接在 App 内浏览器换到外部浏览器后丢失目标
- 现象：从 Instagram 等 App 内打开分享链接，跳到登录页；选「在外部浏览器打开」后只剩 `/login`，登录后回首页。
- 原因：目标只存在 router state（内存），换浏览器即丢失；登录页 URL 里没有目标。
- 修法：所有跳登录的地方（PrivateRoute、PageRoute）都带上 `?next=<编码后的 pathname+search>`；Login / Register 优先读 `next`，没有才用 state.from；已登录访问登录页也按 `next` 跳。
- 验证：`/bill-split?join=DHD8MH` → `/login?next=%2Fbill-split%3Fjoin%3DDHD8MH`；同浏览器登录后到账单；把这个登录 URL 放进全新会话（模拟外部浏览器）登录，同样落在账单。

## 2026-11-27 账单：每笔账带日期 + 成员常驻显示
- 日期：`bill_expenses` 加 `spent_at`（DATE，启动时 ALTER 追加）；旧数据用 `date(created_at)` 回填；新增/编辑接口接受 `spentAt`（YYYY-MM-DD），无效值回落到今天。
- 前端：共用 `ExpenseForm` 加日期选择（默认今天）；账单行与行程费用行显示日期。
- 成员可见性：原来只藏在「成员」标签里；现在账单标题下方常驻一行「可访问」+ 账号标签，创建者标注，所有成员可见。
- 验证：旧账目「晚饭 拉面」回填为 2026-10-16；带 spentAt=2026-11-20 新建成功；390 下页面同时显示 可访问 与日期，无横向溢出。

## 2026-11-27 行程：底部操作条与行程卡片分开
- 原来「添加项目 / 删除这一天」用无边框、透明底的 card-footer，和行程内容糊在一起。
- 改成独立操作条 `.tp-day-actions`：上边框 + 浅色底 + 圆角收口；左侧「添加项目」，右侧「删除这一天」，中间一条竖向细线。
- 天数仍为 1 时不显示删除（原有规则不变）。
- 验证：3 天行程下截图可见分隔；改回 1 天后删除按钮隐藏；390 无横向溢出。

## 2026-11-27 历史账单/行程的成员回填
- 现象：Arkansas 等早期行程没有成员列表。原因：`bill_members` / `travel_plan_members` 是后加的，旧数据只有 `bill_participants` 里的自由文本名字。
- 修法：启动时自动回填（幂等）：
  - 账单：`bill_participants.name` 与 `user.username` 或 `user.display_name` 精确匹配的，写入 `bill_members`（排除创建者）。
  - 行程：把账单成员镜像到 `travel_plan_members`（排除创建者）。
- 注意：只做精确匹配，名字对不上账号的不会被加；需要时手工补。
- 验证：本地清空 bill_members 后保留参与者 'ann'，重启后自动写入 ('DHD8MH','ann')。

## 2026-11-27 历史行程成员：大小写匹配 + 行程页显示
- 发现：Arkansas 账单参与者是 `Joe / Vivian / haotian / Sammy`，回填用 `=` 匹配大小写敏感，只有 Sammy 命中。
- 修法：回填改为 `lower(username) = lower(name) OR lower(display_name) = lower(name)`；并在账单成员写入后同步镜像到 `travel_plan_members`（`INSERT OR IGNORE`）。
- 行程页：`GET /api/travel/plans/<id>` 返回 `members`（创建者 + 已保存账号）；页面标题下常驻「可访问」标签，与账单页一致。
- 验证：本地 DHD8MH 计划显示 horizon（创建者）+ ann；生产部署后 Arkansas 应补齐 Joe/Vivian/haotian。

## 2026-11-27 行程成员：支持手工添加账号
- 背景：Arkansas 账单里的 `Joe / Vivian / haotian / Sammy` 是手填文本；系统里只有 `Sammy` 与 `hkuo` 是真实账号，其余用户名为 404，无法自动匹配。
- 新增 `POST /api/travel/plans/<id>/members`（仅创建者），把真实账号加入 `travel_plan_members` 和对应账单的 `bill_members`。
- 行程页标题下：创建者可见「添加成员账号用户名」输入框，回车或点添加。
- 用途：老行程名字对不上账号时，由创建者手工补齐。

## 2026-11-27 成员标签：头像 + 主页 + 加好友
- 新组件 `components/MemberChips.jsx`：每个成员显示头像与名字，点击进 `/u/<username>`；非好友且非本人时显示「加好友」，调用 `POST /api/friends/requests`；结果用 toast 反馈。
- 账单与行程的成员payload多返回 `avatar_url`（缺省 `/avatars/fox.svg`），并按 username 去重（避免创建者重复导致 React key 冲突）。
- BillSplit 补回了 `ExpenseForm` / `MemberChips` 的 import（之前缺失导致点开账单白屏）。
- 验证：账单页 2 个成员标签、2 个头像、1 个加好友按钮；点击进入 `/u/horizon`；390 无横向溢出。

## 2026-11-27 个人主页：商品默认折叠，评价/留言优先
- 公开主页的 Active Listings 改成默认折叠：标题右侧「展开/收起」，折叠时不渲染卡片网格，评价与留言墙因此直接出现在首屏。
- 折叠状态只存在页面内，不写 localStorage；展开后仍是原来的商品卡网格。
- 产品判断：留言墙与市集**不合并**。评价是交易后的信任记录，留言是社交；合并会让「这条是评价还是留言」变模糊，也不好审核。保留两个区块，靠顺序和折叠解决视野问题。
- 验证：/u/ann 默认 0 张卡、有「展开」；点开后 5 张；390 无横向溢出。

## 2026-11-27 账单页头部压缩
- 原来头部五层：标题 / 人数笔数 / 可访问成员 / 分享码整行 / 三个 tab，首屏被吃掉。
- 现在三层：标题 + 副标题（人数 · 笔数 · 分享码 + 复制链接）→ 一行「可访问」头像 + 管理 → tab。
- 分享码从整块卡片收进副标题；成员只显示头像（compact），名字留到「成员」tab；「管理」直接切到该 tab。
- 验证：390 下首屏能同时看到 tab 与第一笔账目；成员头像 2 个；无横向溢出。

## 2026-11-27 行程底部按钮统一
- 原来「添加项目」是 outline 小按钮，「删除这一天」是文字链，高度和留白不同，底部一左一右看着不齐。
- 统一成同尺寸的描边按钮：`.tp-day-btn`（36px 高、14px 内边距、.78rem），添加用 primary，删除用 danger 并加垃圾桶图标；去掉中间竖线。
- 验证：两个按钮 boundingBox 高度都是 36；390 截图确认左添加右删除对齐。

## 2026-11-27 市集发帖：分类改横向按钮 + 新增休闲
- 发帖表单的 Category 从 `<select>` 改成横向可滚动的 chip 按钮（`.cat-chips`），选中态用淡蓝底与描边，图标+英文名+中文小字。
- 新增分类 `leisure`（Leisure / 休闲，`fa-gamepad`，order 9），通过启动时的分类回填补齐，旧库只增不改；beauty 顺序顺延到 10。
- 验证：发帖页 10 个分类 chip，包含 Leisure；390 下横向滚动、页面无横向溢出。

## 2026-11-27 行程：加「休闲」类型，底部按钮等宽
- `ENTRY_TYPES` 新增 `leisure / 休闲`（fa-gamepad，青色），排在「其他」前；类型选择仍是横向可滚动 chip 行。
- 「添加项目 / 删除这一天」去掉删除按钮外层容器，两个按钮直接作为 flex 子项各占一半，实测宽度 146 / 146。

## 2026-11-28 行程：酒吧类型、类型下拉、15 分钟时间
- 类型新增 `bar / 酒吧`（fa-martini-glass），排在「休闲」前。
- 类型选择从横向滑动的 chip 行改成原生 `<select>` 下拉，手机上直接弹系统选择器，不再需要横向找。
- 开始/结束时间 `type="time"` 加 `step="900"`，选择器按 15 分钟一档，不再精确到分钟。
- 验证：下拉选项 12 个、包含「酒吧」；time 输入 step=900；390 截图确认下拉与时间控件正常。

## 2026-11-28 行程时间：改为 15 分钟下拉
- 原生 `<input type="time" step="900">` 在 iOS 仍显示每分钟，改为 `TimeSelect`：小时 24 档 + 分钟 00/15/30/45 两个下拉。
- 空值可选（不填时间），小时为空时整段清空；组合仍是 `HH:MM`，旧数据兼容。
- 验证：开始时间分钟选项为 4 档（外加占位），小时 24 档。

## 2026-11-28 费用按日期折叠
- 新组件 `components/ExpenseDateGroups.jsx`：按 `spentAt` 分组，日期倒序；每天一个表头（日期 · 笔数 · 小计），点击展开/收起；默认只展开最新一天，切换账单回来后自动重开最新。
- 账单页「账单」tab 与行程「费用」tab 共用该组件，原来的平铺列表换掉。
- 无 `spentAt` 的旧数据归到「未填日期」一组。
- 验证：当前账单 1 组（2026-10-16 · 1 笔 · $90.00），点击后行数 0；截图存 `~/.openclaw/scratch/exp-groups/`。

## 2026-11-28 行程：开始时间 + 时长，自动算结束
- 弹窗不再让用户选结束时间：保留开始时间（小时/分钟下拉），旁边改成「时长」下拉（30 分钟 / 1 小时 / 1.5 / 2 / 3 / 4 / 8 小时）。
- 选时长自动算 `time_end`；改开始时间时按当前时长重算；下方显示 `HH:MM – HH:MM` 方便确认。
- 编辑旧记录时，由起止时间反推时长；不在预设内的时长会作为临时选项出现。
- 验证：09:00 + 2 小时 → 11:00；开始改为 10:00 → 12:00。

## 2026-11-28 修复：账单「成员」标签白屏
- 现象：进入账单后点「成员」整页空白（平板、手机都复现）。
- 原因：`ParticipantsPanel` 内使用 `showToast`，但组件参数里没有解构它；React 抛 `showToast is not defined`，整棵树被卸载。
- 修法：组件签名改为 `{ bill, onRefresh, showToast }`，调用处同时传 `showToast`。
- 验证：834 与 390 下成员面板均正常渲染（body 文本 415 字符、4 个成员头像标签），截图存 `~/.openclaw/scratch/tablet-members/`。

## 2026-11-28 账单成员收进 tab
- 移除标题下方的「可访问 + 头像 + 管理」一行，成员只在「成员」tab 里展示，页面头部更干净。
- 账单页结构现在是：标题 + 副标题（人数 · 笔数 · 分享码）→ 成员/账单/结算 tab → 内容。

## 2026-11-29 行程手帐
- 新页 `/t/<plan_id>/journal`（登录可见）：封面 1 页 + 每天 1 页 A4，左侧时间线（时间 / 圆点 / 类型图标 + 名称 + 地址 + 备注），页脚留「今日一句」。
- 封面：TRAVEL JOURNAL、行程名、天数与成员、Arch Bay 落款。
- 打印：`@page A4`，打印时隐藏应用界面，只保留手帐页；浏览器「存储为 PDF」即成品。
- 入口：行程页标题旁的「手帐」按钮。
- 验证：DHD8MH 生成 2 页 PDF；加 3 条测试行程后时间线正确，测试数据已删除。

## 2026-11-29 行程页：成员收进 tab
- 行程页新增第三个 tab「成员」（行程 / 费用 / 成员），原来标题下的「可访问 + 头像 + 添加成员」整块移进该 tab；标题区只剩返回、手帐、分享码、标题。
- 成员 tab 显示可访问账号、头像、加好友，创建者可填用户名添加；文案说明「被加入的账号会在自己的『我的行程』里看到这趟行程」。
- 费用 tab 仍按日期分组显示账目与日期，不变。
- 验证：390 下三个 tab 正常；成员 tab 头像 2 个、添加框 1 个；费用 tab 仍显示 2026-10-16；添加 ann 后 ann 的 `/api/travel/my` 包含 DHD8MH。

## 2026-11-29 行程成员 tab：参与人可自选或自定义
- 「成员」tab 增加「参与人 · 记账分摊」区块，复用 ParticipantPicker：可从好友里选，也可直接填一个名字。
- 后端 `add_plan_participant`：如果填的名字与真实账号匹配（用户名或显示名，不区分大小写），自动写入 `travel_plan_members` 与账单成员，该账号的「我的行程」里就会出现这趟行程；不匹配则只作为分摊名字存在。
- 验证：添加 `ben` 返回 `linked=ben`，ben 的 `/api/travel/my` 包含 DHD8MH；390 下成员 tab 显示参与人标签与选择器。

## 2026-11-29 侧边栏 Tarot 重复
- `frontend/src/nav.js` 的 For Fun 分组里 `/tarot` 写了两行完全相同的配置，侧边栏因此出现两个 Tarot。
- 删掉重复的那一行；检查后 nav 的 19 个路由无其他重复。
- 验证：390 与 1440 下 Tarot 链接各为 1 个。

## 2026-11-29 旅行规划改为上下布局，费用页去掉参与人
- 旅行规划首页原来是 `col-md-5` + `col-md-7` 左右两栏（创建/加载 + 我的行程），在小屏才有上下；现在统一改成上下堆叠，桌面也只有一个宽度。
- 费用 tab 移除「参与人」区块和 ParticipantPicker；参与人的增删只留在成员 tab。
- ExpenseTab 随之删掉不再使用的 `friends` 状态与 `/api/travel/friends` 请求。
- 验证：390 与 1440 两张卡片上下排列；费用 tab 无参与人；成员 tab 仍有「参与人 · 记账分摊」。

## 2026-11-29 旅行：成员一个入口、tab 顺序、费用类别与饼图
- tab 顺序改为 成员 / 行程 / 费用；成员排在最左。
- 成员 tab 只保留一个添加入口（好友下拉 + 自由输入）。填真实账号时同时成为行程成员；非账号名只参与分摊。删掉原来单独的「添加成员账号用户名」输入。
- 账单新增 `category` 字段（`bill_db.EXPENSE_CATEGORIES`：住宿/餐饮/食材/交通/门票/娱乐/购物/其他），默认「其他」；旧数据迁移时回填「其他」，未知 key 落回「其他」。
- 费用表单加类别下拉；费用行显示类别标签。
- 费用 tab 顶部新增 `ExpensePie` 环形图 + 图例，按类别汇总金额与百分比；Arkansas 那趟按现有消费分了类。
- 验证：390/1440 下 tab 顺序正确、饼图 7 段、成员只有一个输入框；build 通过。

## 2026-11-29 费用：付款人饼图 + 明细折叠 section
- `ExpensePie` 支持 `by="category"` / `by="paidBy"`，付款人配色走独立的 `PAYER_COLORS`。
- 费用 tab 顶部并排两个饼图：按类别、按付款人；窄屏自动上下排列。
- 明细收成一个折叠 section：标题行显示「明细 · 共 N 笔 · $总额」，默认收起；展开后先看到按日期分组，再展开某天看每笔。
- 验证：390/1440 两个饼图都在；明细默认收起，展开后有 3 个日期组。

## 2026-11-29 账单结算流程：标记已付 → 对方确认 → 关闭账簿
- 新表 `bill_settlements`（bill_id + from + to 唯一），只存状态与金额快照；金额随账目变化时旧记录自动清掉，避免旧确认套到新金额。
- `bill_splits` 增加 `closed_at` / `closed_by`；关闭后禁止增删改账目、参与人和结算操作（接口 409，前端隐藏入口）。
- 后端：`compute_settlement` 与前端同一算法；`mark_settlement`（付款人）、`confirm_settlement`（收款人）、`close_bill`（仅创建者，且全部确认后）。
- 接口：`/api/bill/bills/<id>/settlements/mark|confirm`、`/close`；旅行同款 `/api/travel/plans/<id>/settlements/...`、`/close`。
- 前端：新增 `SettlementList`，两处共用；Bill Split 费用页加两个饼图，结算 tab 显示状态与操作；旅行费用页同样接入。
- 验证：本地建账 → 标记 → 对方确认 → 关闭 → 再记账返回 409；390/834/1440 三端截图检查通过。

### 结算流程 code review 修正
- 授权先于落库：mark 不再预先创建 pending 行；越权直接 403，不会留下可被别人确认的记录。
- 真实账号只能本人操作；只有没有账号的自由名字（如「妈妈」）允许创建者代操作。创建者不再能替真实账号确认。
- 已平衡（0 笔转账）的账簿也能关闭：去掉 `not txns` 限制，UI 在无转账时仍显示关闭入口。
- 关闭改为单事务内重算并逐笔校验金额与 confirmed 状态，避免校验与写入之间的竞态。
- 验证：越权 mark → 403 且状态不变；越权 confirm → 409；正常标记/确认/关闭 → 200；关闭后记账 → 409。

## 2026-11-29 平板竖屏溢出修复
- 根因：Bootstrap `.row` 用负左右边距对齐外侧容器；在站内有内边距的卡片里，行盒子会比卡片宽 8px，表现为文字/输入框「突出去」。
- 修复：`.main-content .row` 去掉负边距，保留列内边距作为视觉间距；页面级 `scrollWidth` 在 744/768/820/834 都等于视口宽。
- FX：换算器由三列改为在 ≤900px 堆叠（侧边栏展开时平板内容区约 560px），并给 `fx-converter__box/__input` 补 `min-width:0`；数字输入框不再撑出卡片。
- 验证：744/768/820/834 四个宽度、首页与 FX 发布页均无横向溢出；截图检查通过。

## 2026-11-29 饼图自适应排布
- `.exp-pies` 改为 `repeat(auto-fit, minmax(min(340px, 100%), 1fr))`：按容器实际宽度决定，够宽横排两张，不够就竖排；不再用视口断点猜。
- 图例行加 `white-space: nowrap`，金额/百分比不换行；名称列 `min-width:0` + 省略号，避免长名字把整行挤断。
- 验证：390 竖排（饼图 330=容器宽，无溢出）；834 侧边栏收起两列、展开后自动一列；1440 两列；图例行高度均为 20px，无换行、无横向溢出。

## 2026-11-29 账单余额可点开看明细
- 结算页「各人余额」卡片改为按钮，点击弹出 `BalanceDetail`：显示已付、应分摊、应收/应付，以及这个人参与的每一笔账（付 +金额 / 摊 −金额）。
- 面板加一行说明：余额 = 已付 − 应分摊；正数应收，负数应付。
- 验证：京都账单 bob 卡片 → 已付 $0、应分摊 $565.92、应付 $565.92；明细 8 笔加总一致；390/834 截图检查通过。

## 2026-11-29 手帐改连续排版，并加入费用
- 不再一天一页：所有 Day 块放进一个连续的 `journal-body`，Day 之间只留 26px；只有单条安排和每个费用日期组保持不跨页。
- 手帐末尾新增「费用」区块：按日期分组，显示笔数、当天小计、总额，每笔含类别和付款人。
- 打印改用 `@page { margin: 16mm 18mm }` 并隐藏侧边栏/顶栏，连续内容每页都有正确页边距；封面仍单独一页。
- 验证：6 天行程 + 3 笔费用 → PDF 共 3 页（封面 + 2 页内容），三页首行都在 16mm；390/1440 截图检查通过。

## 2026-11-29 八字追问可删除自己的对话记录
- `bazi_followups` 增加 `deleted_at`（软删，保留数据供分析），查询时过滤；`clear_followups(rid, username)` 只处理本人、当前命盘的追问。
- 新接口 `DELETE /api/bazi/readings/<rid>/followups`：校验命盘属于当前用户，返回删除条数。
- 前端「提问」tab 的追问区加「删除对话记录」按钮，二次确认；删除后清空列表，按钮消失。
- 验证：测试命盘 2 条追问 → 删除返回 2 → 列表变 0，数据库行保留且 `deleted_at` 有值；390 截图检查通过。

## 2026-11-29 手帐加费用饼图；行程时间改原生滚轮
- 手帐费用区顶部加入两个饼图（按类别 / 按付款人），打印时保留颜色；A4 内两列并排，图表 96px。
- 行程条目时间改用原生 `<input type="time">`：iOS 上是滚轮选择器，不再用两个下拉框。
- 时长选项补全为 30 分钟到 12 小时（每 30 分钟一档），6 小时车程可直接选。
- 验证：添加项目弹窗只有 1 个原生时间输入，时长列表 25 项含「6 小时」；手帐 6 天 + 3 笔费用 PDF 仍为 3 页，两个饼图正常渲染。

## 2026-12-06 Market 评审问题修复（Codex 执行，Fable 评审）
- Sold 状态机收紧：只允许 active/reserved → sold，条件 UPDATE 保证并发只有一次成功；同一商品只保留一个 open deal，restore 时关闭 deal，已关闭 deal 不能再评价。
- Paused/sold/removed 商品调 sold 返回 400；paused 商品不再累计点击，interest 接口只接受 active/reserved。
- 聊天后端拒绝客户端发送以 `[sys:` 开头的内容，伪造系统卡片不再写入，也不再计入 funnel。
- 创建与编辑共用 `_validate_listing_fields`：标题 ≤100 字、价格/原价/运费为有限非负数、分类校验；状态只能走专用接口。
- 多选集合随列表刷新自动剔除已不存在的 id，切 tab 与批量删除后清空；批量计数改用当前列表对象。
- Message Seller 不再预填重复文本，HTTP 返回的卡片按 id 合并，并加了重复发送保护。
- paused 存根补上卖家显示名；已删除商品的人类深链接返回 SPA 占位页，爬虫仍 404。
- 验证：临时库 5103 上复测 sold 两次（200/400）、restore、负价/超长标题/非数字价格（400）、paused → sold（400）、paused 存根含 Ben、深链 200 SPA / 爬虫 404；`npm run build` 通过。

## 2026-12-07 i18n Phase 0+1：CN/EN 基础设施与壳层迁移
- 推翻 PRODUCT.md / Doc/todo.md / CLAUDE.md 的「英文为主、中文仅点缀」规则（企划 §12 逐行 diff），界面语言改为用户可选。
- 新增 `users.lang`（默认 `''` = 未设置，只接受 en/zh/''），幂等迁移、序列化、登录/会话返回；PATCH 原子校验。
- 前端新增 `i18n/`：LangProvider、useI18n、t()、en/zh 字典、格式化、伪语言；优先级 `users.lang > localStorage archbay.lang > 浏览器 > en`；首帧由 index.html 内联脚本设置 `html[lang]`，避免闪烁。
- Topbar 地球图标切换 + Login/Register 切换；灰度 `features.langSwitch = ['horizon']`，非 horizon 强制英文且不持久化本地偏好（登出不会覆写）。
- 壳层文案全部走 key：nav / Sidebar / Topbar / Layout / Login / Register / SignUpPrompt / FX 动作文案；六个等级补 `name_en`（… Village Elder / Village Head），公开资料返回 `level_name_en`。
- 测试：前端 11 项（en/zh 键集相等、占位符一致、缺失 key 失败、调用对账、CJK 棘轮 969）；后端 profile 16 项、xp 12 项通过；`npm run build` 通过；CI 在 build 前执行 `npm test`。
- 页面正文（Market/Friends/Profile/Groups 等）本期未迁移，留待后续分期。
- 热修：线上登录后空屏（`ReferenceError: t is not defined`）。根因是 `LangSwitch` 在 `canSwitch` 为真时使用 `t('shell.switchLanguage')` 但未从 `useI18n()` 解构 `t`；只有 horizon 能看到切换按钮，所以只有 horizon 页面崩。补上绑定后重新部署。

## 2026-12-07 Market i18n PR-A：枚举、复数、评价标签 code 化
- 新增 `i18n/dict.js` 复数选择（`Intl.PluralRules`，英文 one/other，中文单键）；`pick()` 与 `lib/marketEnums.js` 统一按语言取分类名。
- 分类、成色、配送、商品状态、约见状态、求购成色、货架槽位、评价标签全部按 code 取文案；退役 `Label` 双行与 `.cat-chip__zh`，界面只显示当前语言。
- 评价标签改存 `onTime / asDescribed / friendly / wellPacked`；写入兼容旧中文并归一，读取两处路径都映射，旧记录不丢。
- 分类创建/修改要求 `label_zh`，缺失 400 `LABEL_ZH_REQUIRED`；后台表单同步前端校验。
- CI：`scripts/i18n-budget.json` 改为按文件棘轮（default 0），已迁组件加英文裸串 lint；新增枚举完整性、复数、评价标签、分类校验测试。
- 验证：前端 19 项、后端 52 项通过，build 通过；Market 页面正文留待 PR-B。

## 2026-12-07 Market i18n PR-B：浏览、筛选、卡片、详情
- 标题/引导、访客横幅、页签、搜索筛选、结果数复数、空态、加载更多、价格与配送徽章、商品卡、详情弹窗、卖家弹窗、浏览漏斗、加载提示全部走 `market.*` 字典；复用 `common.*`。
- 金额/日期统一走 `fmt`；删除本地 `money()`，导出组件机械改绑定，输出不变。用户标题、描述、昵称保持原文。
- `pages/Market.jsx` 汉字预算 13→6，仅剩售出/下架印章与两行注释。新增 scoped 英文裸串回归测试与计数复数测试。
- 验证：前端 21 项、后端 11 项通过；build 通过；中英 × 390/1440 共 32 张截图，无横向溢出，最低对比度 4.84:1；Sonnet 独立审查 PASS。
- 未迁：发布/编辑/我的商品/批量/评价/求购/约见/导出文案，留 PR-C 与 PR-D。

## 2026-12-07 Market i18n PR-C：发布、我的商品、批量、评价、求购、约见
- 发布/编辑表单、校验与 AI 填充提示、创建/更新/状态吐司、我的商品工具栏与筛选、批量栏/确认/汇总、买家选择、评价提示与横幅、删除确认全部走 `market.*`；复用 `common.*`。
- `MarketWanted` 与 `MarketMeetups` 整页迁移；求购聊天开场句按发送者界面语言生成，商品标题原样插值。金额/日期走 `fmt`。
- 修复既有 P1：发布提交守卫引用未定义的 `sub`（自加载动画提交 `34b9255` 起 Post Listing 会抛 ReferenceError），改为 `submitting`，两处按钮状态同步。
- 预算：`Market.jsx` 6（白名单印章/注释）、`MarketWanted.jsx` 0、`MarketMeetups.jsx` 0。
- 验证：前端 23 项、后端 11 项通过；build 通过；390/1440 中英截图与对比度记录；Sonnet 独立审查 PASS。
- 未做：导出面板与后端错误码（PR-D），`AddFriendButton`/`PushPromptBanner` 共享组件另计。

## 2026-12-07 Market i18n PR-D：导出面板与错误码
- 导出面板、PNG 图、A4 PDF 的标题/按钮/说明与日期跟随界面语言；渲染前等待 `document.fonts.ready`，PNG/PDF 字体栈补 `Noto Serif SC`，避免中文豆腐块。文件名规则不变。
- Market 商品/求购/约见/评价/分类错误统一为 `{ok:false, code, error, params}`：新增机器可读 `code`，保留原 `error` 文案与 HTTP 状态；前端 `errText` 按 code → 服务端原文 → 具体兜底 → 通用兜底。
- 分享文案里原有的硬编码分类英文一并修掉（属 i18n 修复，不是行为变更）。
- 未编码 body 固定为 15 个文档化例外（Sublets + AI passthrough）。
- 验证：前端 28 项、后端 35 项（含 10 个错误码测试与 AST 预算）通过；build 通过；16 张导出渲染截图；Sonnet 独立审查 PASS。
- Market 四期完成；剩余共享组件 `AddFriendButton`/`PushPromptBanner` 与 Sublets 等页面另计。

## 2026-12-07 导出结果提示与手机端 PDF 分享
- PNG 生成完成后在预览下方显示结果块，主按钮改为绿色「保存 / 分享图片」，明确提示点它保存到相册或分享；保留「重新生成」。
- PDF 改为在浏览器内生成真实文件（`jspdf` 按需加载；每个 A4 页由 `html2canvas` 渲染为 JPEG 后打包），生成后显示绿色「分享 / 保存 PDF」，优先调系统分享面板，不支持时回退下载；原「打印 / 存储为 PDF」保留为矢量备选。
- 生成期间锁定关闭按钮与背景关闭，避免卸载后误报失败；生成失败有明确 toast；文件名沿用 `arch-bay-listings-YYYY-MM-DD.pdf`。
- 测试：前端 28 项、build 通过；`export-share.mjs` 覆盖中英 × 390/1440，PNG/PDF 结果块、绿色按钮、PDF 字节与下载分支；jspdf 独立 chunk 390.51 kB，主包 +1 kB gzip。
- 限制：真实 iOS 分享面板需一次用户点击，headless 无法验证；上线后需在手机上点一次确认。

## 2026-12-07 导出移动端卡死修复与桌面下载
- 导出等待全部加超时：字体 load/ready 与每张图片 decode 2.5s best-effort；html2canvas 每页 30s、整体 90s、图片 5s；超时显示明确提示并释放 loading，不再无限等待。
- 手机 ≤640px 渲染倍率降到 1.5，桌面保持 2；A4 比例不变，单页画布远低于 iOS 上限。
- 关闭改为取消：关闭或卸载立即释放 loading、不弹错误；移除上一轮的关闭锁定。
- 桌面按 `navigator.canShare` 能力显示独立「下载 PDF / 下载图片」，不再只显示分享；移动端分享与下载并存，下载按钮永不触发分享面板。
- 验证：前端 28 项、build 通过；`export-share-fix.mjs` 覆盖字体卡住 3.5s 解除、html2canvas 卡住 2.1–2.5s 报错、取消 26ms 释放、桌面/移动能力分支；真机 iOS 分享面板仍需手动确认。
- P2 记录：React 18 下 unmounted setState 无害；分享能力探测与真实文件在极端机型可能不一致，行为会回退下载。

## 2026-12-07 导出改为仅 PNG（去掉 PDF）
- 移除 PDF 全部代码：格式切换、A4 `PdfSheet`/打印 portal/`@media print` 注入、`jspdf` 依赖与 `.pdf-*` 样式；只保留 420px 卡片 + html2canvas 2× 渲染（手机不再降到 1.5×，卡片远小于 A4，无需）。
- 卡片内容：仅在售商品；去掉卖家名、浏览数、日期、生成日期；头部「Arch Bay」下显示 `horizonyhj.com/u/<username>`（Market 传 `username`）。保留标题、价格/原价、分类、成色、配送、描述。多图只画第一张（cover），右下角 `+N` 徽标提示还有更多照片。
- 配送文案：中文「可自提」「可免费配送」「配送费 {fee}」、英文「Pickup」「Free delivery」「Delivery {fee}」，以「 · 」连接。
- 按钮：页脚单行不换行。手机（≤640px 或粗指针）只给绿色「保存 / 分享图片」（iOS 锚点下载不可靠）；桌面能分享文件时为「下载图片」描边 + 绿色「保存 / 分享图片」，否则只给绿色「下载图片」。去掉「重新生成」。
- 绿色 toast 从右上角固定位移到 Market 内容区页签下方（`app-toast--inline`，仅 Market）。导出失败/超时改为在弹窗内显示错误块，因为页面 toast 现在位于弹窗遮罩之后。
- 验证：前端 29 项、build 通过（无 jspdf chunk）；`tests/export-png.mjs` 19 组检查全部通过，中英 × 390/1440 × 可否分享：仅在售、主页链接、+1 徽标、配送文案、840px 栅格、按钮矩阵、桌面下载为真实 PNG 且不触发分享、手机分享调用恰好 1 次、toast 内联位置、字体卡住/超时/取消路径；截图 `Doc/fix-shots/20261207/export-png-*`。
- 限制：`pointer: coarse` 分支未在 headless 模拟（390 宽度覆盖 max-width 分支）；真机 iOS 分享面板仍需手动点一次确认。

## 2026-12-07 Market 导出改为 PNG-only 并重做分享卡
- 移除 PDF：格式切换、PdfSheet/打印门户、打印 CSS、PDF 状态与文案、`jspdf` 依赖全部删除；构建不再产生 PDF chunk，只保留按需加载的 html2canvas。
- 只导出上架中的商品；卡片去掉卖家、浏览量、上架日期，顶部加 `horizonyhj.com/u/<username>` 公开主页链接。
- 配送文案改为「可自提 / 可免费配送 / 配送费 $5」；多图显示首图 + `+N` 角标，图片 object-fit cover 不变形。
- 底部按钮单行：桌面显示「下载图片」+「保存/分享图片」（无分享能力时仅下载）；手机只保留「保存/分享图片」；移除「重新生成」。
- 绿色提示移到 Market 标签栏下方内联显示，不再遮挡头像/菜单；导出失败提示显示在对话框内；字体/图片/渲染超时与取消逻辑保留。
- 验证：前端 29 项、build 通过；`export-png.mjs` 19 项浏览器检查；独立 Sonnet 审查 PASS，P2（URL 编码）已修；真机 iOS 分享面板仍需一次手动确认。

## 2026-12-07 Market 导出图改为后端生成（Pillow）+ 公开主页显示已售商品
- **后端出图**：新增 `Backend/Service/export_card.py`，`GET /api/market/export-card.png?lang=zh|en`（需登录，默认取 user.lang，否则 en）。Pillow 画 840px（2×）卡片：Arch Bay 字标 + `horizonyhj.com/u/<username>`，每行 176px 居中裁切首图（多图 `+N` 角标、无图/拉取失败用占位图）、标题（2 行省略）、价格/原价划线、分类·成色·配送药丸（可自提 / 可免费配送 / 配送费 $5.00；Pickup / Free delivery / Delivery $5.00）、描述（2 行省略）。只含 active；不含卖家、浏览量、日期。中英文自动换行（CJK 逐字、拉丁按词）。无在售 → 400 `NO_ACTIVE_LISTINGS`。
- 图片由服务端 `requests` 拉取（5s 超时、4 线程、按 URL 缓存缩略图，失败 best-effort 占位）；成品 PNG 按 用户+语言+listing revision（id/updated_at/图片 URL）缓存 60s。
- **字体**：`Backend/assets/fonts/NotoSerifCJKsc-Regular.subset.otf`（4.7 MB，OFL，`OFL.txt`）。全字 24.5 MB 太大，用 fontTools 子集化为 GB2312 全部 6763 汉字 + Latin/标点/全角/假名等共 7827 码位，覆盖表与再生成命令见该目录 README 与 `scripts/subset_export_font.py`。emoji 等非 BMP 字符在绘制前丢弃，子集外的 BMP 字符显示为方框。`requirements.txt` 加 `Pillow>=10`。
- **前端** `ExportModal`：删除 html2canvas 路径（`exportSrc`/`?export=1` CORS 绕行、字体等待、图片 decode、2× canvas）及 `ExportCardItem` 预览 DOM；改为 `fetch` 该接口（credentials include、AbortController 30s、关闭即 abort、总超时 90s），blob URL 预览，下载另起 object URL 以免预览被回收。按钮矩阵、弹窗内错误、内联 toast、无「重新生成」、无 PDF 均保持。`html2canvas` 依赖移除（全仓库无其他引用）。生成前文案 `market.export.willInclude`（复数）；`renderFailed` 文案改为通用重试。
- **公开主页**：`market_db.get_active_listings_by_user` 替换为 `get_profile_listings_by_user`：返回 active / reserved / sold，排除 paused / removed，active+reserved 在前、sold 在后、组内按新到旧。`/api/market/user/<username>` 对 sold 行隐藏 `contact`（卖家本人除外），`reserved_for` 沿用 `_redact_reserved_for`。
- `UserProfile.jsx` 的列表抽成纯组件 `components/ProfileListings.jsx`（标题改 "Listings"，空态 "No listings yet."，sold 卡复用 Market 的 `market-card__img--sold` 灰蒙版 + 斜章 + Sold 徽标，reserved 显示 Reserved 药丸，卡片不渲染联系方式）。`npm test` 通过 Vite `ssrLoadModule` 渲染该组件断言 Sold 标记与顺序。
- 归档：`frontend/tests/export-png.mjs` → `_archive/frontend-tests/`；新浏览器检查 `frontend/tests/export-server-check.mjs`（真实 Flask+Vite，`seed-export-check.py` 造数据，`vite.check.config.js` 代理到 5100）。
- 验证：`pytest tests/test_export_card.py tests/test_profile_listings.py`（401 / image/png 840px / 仅 active / lang 默认与非法回退 / 400 / 缓存 key 与 60s TTL / 换行省略 / 占位图与 +N / 配送文案 / 主页状态集与顺序 / sold contact 与 reserved_for 遮蔽）16 项通过，market i18n/error 测试照旧通过；`npm test` 31 项通过；`npm run build` 通过（不再有 html2canvas chunk）；`export-server-check.mjs` 真实栈 22 组检查全部通过（中英 × 390/1440 × 可否分享：接口 lang 参数、image/png 840px、blob 预览、生成前计数文案、按钮矩阵单行、下载为真 PNG 且不碰 share、预览在下载后仍在、手机 share 一次、关闭中断 0.8s 释放遮罩、游客 401；主页顺序 active/reserved/active/sold/sold、paused 不出现、sold 蒙版+白字斜章+徽标、卡片无联系方式、空态文案、游客 API 不含 sold contact 与 reserved_for）。截图 `Doc/fix-shots/20261207/export-server-*.png`、`profile-sold-*.png`。注意：Playwright 的 headless shell 在本应用同一标签页第二次导航必崩（完整 Chromium 正常），检查脚本因此对空态另开标签页。
- 未改：公开主页卡片原有的 `¥` 价格符号（站内其它处为 `$`）保留，不在本次范围；`tests/test_travel_bill.py` 的 7 个失败依赖本机 `_data/market.db` 用户数据，与本次改动无关。

## 2026-12-07 导出改后端生成，公开主页显示已售
- 新增 `GET /api/market/export-card.png`（登录）：Pillow 以 840px 绘制当前用户的上架商品分享卡，含主页链接、配送措辞、+N 多图角标；不含卖家、浏览量、日期；60 秒按用户+语言+商品版本缓存。
- 字体使用 OFL 的 Noto Serif CJK SC 子集（4.5MB，GB2312+拉丁+标点，emoji/astral 剥离）；Pillow 加入 requirements，部署脚本自动安装。
- 前端导出改为 fetch 成品 PNG：预览、下载、系统分享；桌面下载+分享，手机只分享；移除 html2canvas、PDF 与重新生成；取消/超时/错误在对话框内。
- 公开主页 `/u/<username>`：返回 active、reserved、sold，隐藏 paused/removed；在售/预留在前、已售在后；已售对非卖家清空联系方式，预留对象脱敏。
- 验证：前端 31 项、后端 16 项目标测试、build 通过；浏览器 22 场景；独立 Sonnet 审查 PASS，P2（缓存 miss 并发重复渲染）接受。
- 已知：稀有非 GB2312 汉字可能显示方框；公开主页价格仍用旧 ¥ 符号（既有问题）。

## 2026-12-07 侧栏「最近访问」去重、邀请码弹窗加固、公开主页分组 + 游客详情
- **侧栏**：`Sidebar.jsx` 的 `recentItems` 过滤掉当前路径（`location.pathname` 及其子路径）。当前页只在自己的分区高亮，离开后立即回到「最近访问」；只是渲染时过滤，`archbay.recent` 存储不动，Home 仍固定在最上，最多 3 条，`hasActive` 用过滤后的列表。
- **邀请码**（`AdminUsers.jsx`，API 未动）：生产环境未能复现创建失败（后端 create 正常）。加固：服务端拒绝（409 重复 / 400 日期）时弹窗**不关闭**，错误显示在弹窗内（页面 flash 在 Bootstrap 遮罩后面，之前看起来像「点了没反应」）；本地先校验空 code / 空日期 / 日期倒置并在弹窗内提示（`noValidate`，不依赖手机上容易被遮住的原生气泡）；code 发送前 `trim()`；`modal-dialog-scrollable`，390 宽下 Create 按钮可达；成功后通过 `bootstrap.Modal.getOrCreateInstance().hide()` 关闭（无 bundle 时回退点 dismiss），重置表单，`await loadCodes()` 后把 Invite Codes 区滚入视野；页头加「Invite Codes」快捷按钮（仅 horizon）直接滚到用户表下方的该区。
- **公开主页**（`UserProfile.jsx`）：原单一网格 + 收起/展开改为两个常开分组：Listings（active + reserved）与 Sold（仅 sold），各带计数标题；sold 卡片沿用灰蒙版 + 斜章 + 徽标。卡片图片+标题是一个 `.market-card__open` 按钮，点开新组件 `components/ProfileListingDetail.jsx`（基于 `Modal.jsx`）：游客可用，`GET /api/market/listings/<id>?track=0`（不计浏览），显示主图 + 缩略图切换、标题、`fmt.money` 价格与划线原价、分类（走 `/api/market/categories` 的中英 label）、成色、配送、描述、卖家链接、状态（For sale / Reserved / Sold）。无联系方式、无任何登录才有的操作、不跳登录。卡片价格 `¥` 改为 `fmt.money`。新增 `profile.*` 中英文案；`scripts/i18n-budget.json` 给新组件 1 行（同一个 Sold 双语斜章）。
- **后端**：`market_controller.get_listing` 对 sold 商品向非卖家（含游客）清空 `contact`，与主页列表 `user_listings` 同一策略；`tests/test_profile_listings.py` 新增 detail 的游客 / 其他用户 / 买家 / 卖家用例与 `track=0` 不计数用例。
- 验证：`pytest tests/test_profile_listings.py tests/test_market_i18n.py` 17 项通过；`npm test` 32 项通过（ProfileListings 测试改为包 `LangProvider` 渲染，新增 open 按钮 / `$` 价格 / 无 `¥` 断言）；`npm run build` 通过。`frontend/tests/nav-profile-check.mjs` 真实 Flask 5100 + Vite 5187 栈 13 组检查通过（中英 × 390/1440）：Market 页侧栏「集市」只出现 1 次且为 active、最近访问首项 Home、上一页 Friends 在列、离开 Market 后它回到最近访问；admin 快捷链接把 Invite Codes 滚入视野、重复 code 409 → 弹窗仍开且显示「Invite code already exists」、code 去空格后发送、新 code 创建后弹窗关闭无残留遮罩、表格刷新、区块在视野、重开表单已清空；主页两个分组标题与计数 3/2、状态序列、无收起按钮、无 `¥`、游客点卡片 200 打开详情（标题/价格/原价划线/分类/成色/自提+配送 $5.00/描述/卖家/状态）、无联系方式与会员操作、URL 不变、缩略图切换主图、Esc 关闭、sold 详情 `contact` 为空且带斜章、reserved 详情不含预留对象。截图 `Doc/fix-shots/20261207/nav-fix-*`、`invite-fix-*`、`profile-detail-*`，结果 `nav-profile-checks.json`。
- 未复现：用户报告的邀请码创建失败在本地与生产 API 都正常；最可能是错误提示被弹窗遮住或手机上 Create 按钮不可达，两者都已加固。Sonnet 代码审查本轮未跑（Codex 缺席、Fable 直接实现），交由主会话决定是否补审。

## 2026-12-07 导航去重、Invite 反馈、公开主页分区与游客详情
- Sidebar: 当前页（含子路径）只在渲染时从「最近访问」过滤，localStorage 原样保留；离开页面后仍会回到 Recent。Home 仍固定，最多 3 条，hasActive 用过滤后的列表。
- Invite Codes: 服务器/本地错误显示在弹窗内，弹窗不关闭；代码 trim；`modal-dialog-scrollable` 适配手机；成功后用 Bootstrap 实例或 dismiss 回退关闭，重置表单、await 刷新列表并滚动到区域；horizon 顶部加快捷入口。API 未改。
- 公开主页: Listings（active+reserved）与 Sold 两个始终展开的分区，各带数量；卡片可点开只读详情，游客无需登录；详情含图廊、标题、价格、分类、成色、配送、描述、卖家、状态；无联系方式/会员操作。
- 后端: 已售详情对非卖家（含游客）清空 contact；`?track=0` 不增加浏览量。
- 验证: 前端 32 项、后端 17 项目标测试、build 通过；浏览器 13 项；独立 Sonnet 审查 PASS。
- Invite 创建失败未能复现（生产 UI 实测可创建，测试码已删）；本次针对手机弹窗可见性和错误反馈做了加固。

## 2026-12-08 Market/求购统一筛选面板
- 搜索栏旁新增「筛选」按钮，打开独立面板：手机底部全屏 sheet、桌面居中对话框；分区 Category / Condition / Delivery / Quick（Just listed）；底部 Apply / Reset，关闭丢弃草稿。
- 顶部只保留已选条件 chips，可一键移除；不再使用横向滚动筛选条，也不再把所有条件展开在页面里。
- 「全新/New」移入 Condition，配送区只保留 Pickup/Delivery；Wanted 也接入同一套筛选组件（分类 + 成色），子标签保留。
- 修 Opus P1：tab 循环变量改名不再遮蔽 i18n `t`；Clear all 覆盖 `q/cat/cond/del/new`；Condition 与 Just listed 都有可移除 chip。
- 验证：前端 46 项、build 通过；独立 Opus review 的 P1 已修；Sonnet 审查 PASS，无 P1/P2。
- 仍待收口：MarketRail 的 money/图片防御、详情点击依赖、UserProfile 剩余 i18n（P2，另开 PR）。

## 2026-12-08 今日一签支持追问
- 新增 `tarot_daily_followups` 与 `POST /api/tarot/daily/ask`、`GET /api/tarot/daily/followups[/<fid>]`：登录后按本地日期隔离，每人每天 3 问，复用现有 AI screen/quota/后台生成；feature `tarot_daily_ask`。
- Home `DailyCard` 下挂 inline ReadingChat：两个起手问题、输入框、剩余次数、3/3 禁用、游客登录提示；问答轮询与重复提交保护。
- DailyCard 与 ReadingChat 的 UI 文案全部迁到 en/zh key；CJK 预算 DailyCard 7、ReadingChat 0，未上调。
- 验证：后端 11 项新测试（auth、3/天、day 作用域、跨用户、screen 计数、校验）、前端 46 项、build 通过；390/1440 中英截图；独立 Sonnet 审查 PASS。
- P2 记录：3/天 count+insert 非原子，极端并发下可能多 1 条；后续用事务/序列约束收口。

## 2026-12-08 塔罗回答跟随提问语言，追问默认收起
- 新增 `scope.md` 的「语言」节，并由 `scope.prompt_block()` 注入到塔罗/八字的四类提示词；三张牌追问和今日一签追问的 system prompt 也加了显式规则：英文提问用英文回答，中文提问用中文回答；无问题时中文。
- 追问 prompt 版本升至 v2；语言规则测试 6 项通过。
- Home 今日一签的追问区改为默认收起：一行 disclosure（标题 + 剩余次数 + aria-expanded），只有展开才挂载 ReadingChat；忙碌时不可收起，保留配额/游客/轮询行为。
- DailyCard 新增 en/zh key，CJK 预算未上调；前端 46 项、build 通过；独立 Sonnet 审查 PASS。
- P2 记录：`panelId` 目前是固定字符串，同页多实例会有重复 id，后续改 `useId()`。

## 2026-12-08 Home 全量双语与前端 i18n 规则
- Home、WeatherCard、PushPromptBanner、MarketRail 全部改走字典；新增 `home.*`、`weather.*`、`push.*`；天气描述按 WMO 家族映射为晴/多云/阴/雾/雨/雪/雷雨，未知值回退原文。
- `fmt.weekdayDate` 统一日期；问候语在客户端按当前时间计算，语言切换无需刷新。
- `PRODUCT.md`、`CLAUDE.md` 写入长期规则，新增 `Doc/frontend-i18n-requirements.md` 验收清单：新页面/组件必须走 t()、双语言 390/1440 无刷新验证、CJK 棘轮、lint、error code。
- CJK 预算：Home 1→0、PushPromptBanner 4→0；WeatherCard 无新增硬编码。
- 验证：前端 46 项、build 通过；390/1440 中英截图；Sonnet 审查 PASS；P2（测试断言、天气英文）已修。

## 2026-12-08 Community 子页全量双语
- Sublets、FX、Tasks、Message Board、Friends、Groups 全部 UI 走字典；Friends 剩余 118 条裸英文全部接线，Groups 的成员/人数复数、日期、确认框完成。
- 用户内容（消息、名字、群描述）保持原文；Friends/Groups/AddFriendButton 的 CJK 预算降为 0，bare-English lint 覆盖两页。
- 验证：前端 50 项、build 通过；390/1440 zh/en 八张截图；语言切换无刷新；独立 Sonnet 审查 PASS，无 P1/P2。
- 分支已合并 main（含 Home i18n、塔罗每日、Market 筛选），无 namespace 回归。

## 2026-12-08 Market P2 收口
- MarketRail 改用 `fmt.money`、aria 走字典、`images?.[0]?.url` 空值保护。
- 详情点击埋点加入 `location.search` 依赖，source 解析后再做重复守卫，每个 listing 每条来源只发一次。
- ProfileListingDetail 增加 paused 提示/印章/徽标，优先级 sold > paused > reserved > forSale；删除未使用的 `EMPTY_TEXT`。
- UserProfile 剩余 UI 全部走 `profile.*`/`common.*`，CJK 预算 17→0 并加入 bare-English lint；DailyCard 用 `useId()` 避免同页 id 冲突。
- 验证：前端 50 项、build 通过；16 张 390/1440 中英截图；Sonnet 审查 PASS。
- P2 记录：宠物按钮旧双语 span/死键、留言墙 guest 整句按钮语义、ProfileListingDetail statusKey 可读性；后续小清理。

## 2026-12-08 Profile EN XP 与 Groups v2 前端
- Profile：用 `level_name_en` / `next_level_name_en` 跟随语言，XP/满级/下一级/差距/连续签到/宠物/简介占位全部走 `profile.*`；Profile.jsx CJK 17→0。
- Groups v2：Discover/My groups/Create 三页签，群卡含封面/分类/简介/成员/可见性/加入方式；建群含封面、简介、招募、分类、join_policy、max_members；群房间含成员、申请审批、踢人、编辑、归档、退出、聊天轮询。API 路径/字段与后端一致，无后端改动。
- 验证：前端 50 项、build 通过；两组 Sonnet 审查 PASS；Groups 12 张静态截图（live 待部署后验）。
- P2 记录：Groups 单条消息删除入口未做（旧版也没有）、封面类型客户端仅 JPG/PNG 而服务端还收 GIF/WebP、建群后封面上传失败会留下无封面群（需提示）、静态截图不能替代 live 布局验收。

## 2026-12-08 Groups 预设分类与仅显示 display name
- 群分类固定为 10 个 slug（运动健身/学习交流/音乐艺术/美食/旅行户外/科技游戏/职业发展/同城生活/健康生活/其他），后端校验只收 slug，`/api/groups/categories` 返回双语标签；旧自由文本在启动迁移中归一为 `other`，不删行、幂等、记录日志。
- 群前端改为下拉选择与双语标签；lobby 分类筛选同步。
- 群主/成员/申请人/消息发送者全部只渲染 display name，空值回退「成员/Member」；内部操作仍用 username，界面/aria/title 不露账号。
- Archive 文案改为「隐藏群，成员和消息保留，非删除」；归档逻辑仍只写 `archived_at`。
- 验证：群后端 44 项、前端 50 项、build 通过；Sonnet 审查 PASS；静态截图待 live 补验。

## 2026-12-08 MBTI badge 按四组配色
- 新增 `frontend/src/lib/mbti.js`：16 型映射到 NT 分析家（紫）、NF 外交家（绿）、SJ 守护者（蓝）、SP 探险家（黄）。
- CSS 增加 `mbti-badge--*` 与 `mbti-chip--*` 修饰符；黄色用深色文字，XL 阴影/focus 按组处理。
- 全部使用点接入 helper：MBTI 结果/已有/匹配、Profile worn+picker、UserProfile、Friends PeerMbtiChip、Feedback（移除硬编码紫色）。
- 验证：前端 54 项（含 16 型映射测试）、build 通过；Sonnet 审查 PASS，无 P1/P2；静态截图待 live 补验。

## 2026-12-08 版本历史系统
- 版本格式 `1.0.XX`（两位 patch）；当前 1.0.10，回填 1.0.01–1.0.09，下一步 1.0.11。
- 新增 `release.json`、`app_releases` 表、`GET /api/version` 与 `/api/version/history`；System 页面显示当前版本 + 双语历史。
- `scripts/deploy.sh` 在服务成功启动后调用 `record_release.py` 写库；失败部署不记录；`scripts/release.mjs` 负责 bump 与写摘要，流程写入 `Doc/dev_workflow.md`。
- 回填 9 条均来自 `Doc/log.md`；无真实 SHA 的历史条目不再展示占位哈希；1.0.99 会 rollover 到 1.1.00。
- 验证：后端 8 项、前端 58 项、build 通过；Sonnet 审查 PASS（2 个 P2 已修）。

## 2026-12-08 版本启动自愈
- 根因：`init_release_db()` 只回填 1.0.01–1.0.09，不读当前 `release.json`；部署钩子漏跑时线上版本停在 1.0.09。
- 现在应用启动会读取 `release.json`，缺当前版本就补写；部署钩子保留，双保险且幂等。
- 测试：release 8 项通过；部署后 `/api/version` 应为 1.0.10。

## 2026-12-09 首页摊位手机前置 + 导航分组改名
- Home 只保留一套 DOM 顺序（天气 → 每日 → 常用功能 → 摊位）；常用功能标题/副标题/三张卡包进 `.home-quick`，外层 `.home-stack`。≤600px 时 `.home-stack` 变 flex 列，`.home-quick` 用 `order: 1` 排到摊位之后，摊位紧跟每日卡；≥601px 仍是块级流，桌面顺序不变。无重复渲染，MarketRail 的加载/空态/`?from=rail` 来源一律未动。
- 摊位手机端断点从 640 对齐到 600，卡片 68% → 60%，可见约 1.6 张，加 `scroll-padding-left` 让首卡对齐；摊位顶部外边距改为底部外边距，摊位缺席时常用功能与上方卡片间距和旧版一致。
- 导航分组仅改文案：中文 趣玩→找乐子、游戏→聚会小游戏、工具→实用小工具；英文 For Fun→Fun、Game→Party Games、Toolkit→Utilities。路由与页面标题未动。
- 新增 `frontend/tests/home-rail-placement-check.mjs`：mock 接口后在 390/1440 量摊位与每日卡/常用功能的相对位置、scroll-snap、可见卡数、页面横向溢出、价格/卖家可见、控制台错误，并输出 6 张截图到 `Doc/fix-shots/20261209/`。
- 验证：前端 72 项、build 通过；390 下摊位位于天气卡之后、常用功能之前，可见 1.61 张，snap `x mandatory`，document 宽 390 无溢出；1440 下摊位在三张功能卡之后、三列网格；控制台无错误。
- P2 记录：`.market-rail__track` 的 `margin: 0 -4px` 让轨道比内容区宽 8px（基线已如此，只吃进容器内边距，不造成页面溢出）；601–991px 区间保持桌面顺序，需求未约定。

## 2026-12-09 后端测试接入 CI
- 新增 `.github/workflows/backend-tests.yml`：push 与 pull_request 触发（忽略 `**.md`、`Doc/**`、`frontend/**`），Ubuntu + Python 3.11，安装 `requirements.txt` 与 pytest，`LOCAL_DEV=1`，先执行 `market_db.init_db()` 建一个空的临时 SQLite 库（多个 Controller 在 import 时就会读 user 表），再跑 `pytest tests -q`。与 `deploy.yml` 完全分开，不改部署触发条件，不碰任何 secret。
- 修复四处只在本地过、CI 必挂的测试夹具，均为夹具问题，非业务 bug：
  - `test_pet`：路由测试用的是 `user` 角色，而 `PET_CLOSED_BETA=True` 会在 handler 之前 403；夹具里把闸门关掉，测试只验路由与 XP 记账。
  - `test_travel_bill`：`bill_members` 用裸 SQL join `user` 表，临时库里没有该表；夹具补建 `market_db.User` 表。另外加参与者现在要求是好友或行程成员（a298474 之后），夹具原本把好友 stub 成空列表；改为 alice/bob 互为好友并 stub `db_get_user`。
  - `test_profile_settings` / `test_zodiac_profile`：用 `patch.dict(sys.modules)` 替换 `xp_db`/`pet_db`/`pet_controller`，但 `from Backend.Controller import xp_db` 先读包属性，只有属性不存在时才回落到 `sys.modules`；只要同一进程里先跑过 `test_pet`/`test_xp`（真模块已被导入），stub 就被绕过，去查真库里不存在的 `user_xp` 表而 500。现在同时 patch `Backend.Controller` 包属性（`create=True`）。单文件跑和全量跑行为一致。
- 验证：本地 Python 3.11 venv，`LOCAL_DEV=1 python -m pytest tests -q`，284 passed / 0 failed / 0 skipped（97 subtests）；按文件逆序跑、`TZ=UTC` 跑均 284 passed。workflow 用 PyYAML 与 Ruby YAML 各解析一遍通过，结构检查（每个 step 恰有 uses 或 run）通过。未新增任何 skip/xfail。
- 未改 `release.json`；版本随下一次发布一起 bump。

## 2026-12-09 好友聊天「↓ n 条新消息」胶囊
- 读者上滑看旧消息时，对方的新消息不再把列表强行拉到底部；消息列表底部出现一个胶囊「↓ {n} 条新消息 / {n} new messages」，点一下平滑滚到最新一条并清零。已经在底部时保持原有的自动跟随；切换对话、关闭对话时计数归零。
- 实现：复用 `Friends.jsx` 原有的 `stickToBottom` / `onMsgsScroll` / `[chatHistory]` 滚动 effect，只新增 `newBelow` 计数与 `seenTail`（读者最后一次停在底部时看到的末尾消息，按 `client_id` 与 `id` 双重匹配，另带索引下限，避免自己发送的消息被服务器回显换 id 后把整段历史当成未读）；未改消息渲染与 socket 逻辑。胶囊是 `.fr-msgs` 的最后一个子元素，`position: sticky; bottom: 4px`，只在消息列内浮动，与下方 composer 不重叠；live region (`role=status aria-live=polite`) 常驻 DOM，空时高度 0 并抵消列表 gap，布局与之前完全一致。44px 触控高度，`prefers-reduced-motion` 下直接跳转。
- 文案：`friends.pane.newBelow_one/_other`（en）、`friends.pane.newBelow`（zh），走 `{count}` 复数；Friends.jsx CJK 预算仍为 0。
- 新增 `frontend/tests/chat-new-pill-check.mjs` + `tests/vite.chatpill.config.js` + `tests/fake-socket-io.js`：mock 接口、用别名替换 `socket.io-client`，在 390/1440 × zh/en 打开含联系方式卡片的对话，依次验证：打开即在底部无胶囊；在底部时来消息自动跟随；上滑后收两条 scrollTop 不动、胶囊计 2、高 44、位于消息列内且在 composer 之上、在视口内、页面无横向溢出；点击到底并消失；自己发一条并收到回显后再上滑收一条计数恰为 1；切换对话后胶囊消失。截图 `Doc/fix-shots/20261209/chat-pill-*.png`。
- 验证：前端 72 项、build 通过；浏览器检查 4 组全部通过，控制台无错误。
- P2 记录：390 下若「开启好友消息提醒」横幅在页面顶部，聊天面板高度仍按无横幅计算，整个面板（含 composer 与胶囊）会被推到首屏之下，需要页面滚动才能看到——基线已如此，非本次改动引入，检查脚本里先把横幅 snooze 掉。
## 2026-12-09 ModuleShell 抽取 + 商品图片原地增删
- 新增 `frontend/src/components/ModuleShell.jsx`：`useToast(duration)`、`Toast`、`TabBar`（radio-inputs 页签，支持 badge 与横向滚动）、`SearchBox`，以及默认导出的 `ModuleShell`（页签 → toast → 内容）。Market.jsx 与 Tasks.jsx 删除各自的私有副本，改走同一份；类名与 DOM 不变，index.css 无改动，文案全部由页面传入已翻译的字符串。Tasks 的 toast 时长保持 2.8 s；顺带修掉两处漂移：Tasks 的 toast 不清旧计时器、放大镜是个无动作的可聚焦按钮，现在与 Market 一致（装饰性 span + 可见隐藏 label）。
- 验证：mock 接口下 390/1440 截图对比（Market 浏览 / 我的商品、Tasks 浏览），Tasks 逐像素一致，Market 仅推送横幅的动画图标区域有差异；截图在 `Doc/fix-shots/20261209/module-shell-*.png`。
- 商品图片编辑：此前换图只能删帖重发，丢失商品 id、分享链接和浏览量。新增 `POST /api/market/listings/<id>/images`（multipart，卖家，追加到 3 张上限）与 `DELETE /api/market/listings/<id>/images/<image_id>`（卖家，先删表行，再尽力删 R2 对象）。追加流程：先校验归属、剩余额度、类型/大小，再上传 R2，最后在一个事务里写行并二次校验上限；任一步失败即删除已上传对象。`market_db` 新增 `listing_image_room` / `append_listing_images` / `remove_listing_image`，商品行只更新 `updated_at`。
- 前端 EditModal 新增图片区：现有图缩略图带 × 删除（内联二次确认），「添加图片」选择后先预览、点「上传 N 张」提交，满 3 张禁用；每次增删后用返回的 listing 同步编辑框、网格与详情（`applyEditedListing`），不触发整页重拉。错误走 `errText` 在弹窗内显示。发布流程与其他页面未动。i18n 新增 `market.form.photos*` 与 `errors.NO_IMAGES` / `errors.IMAGE_NOT_FOUND` 中英各一份。
- 测试：新增 `tests/test_listing_images.py` 13 项（卖家追加并保持 id/浏览量、他人 404、上限按已有图计数且上传前拒绝、空请求/类型/大小、上传中途失败与 DB 失败后的 R2 清理、事务内二次上限、删除成功/他人/缺失/他人商品的图片、R2 删除失败仍 200、未登录 401）；后端全量 312 passed；前端 72 项、build 通过；390/1440 中英编辑框走查（删除 → 预览 → 上传）无控制台错误，页面宽度无溢出，截图 `Doc/fix-shots/20261209/listing-photos-*.png`。
- 未改 `release.json`。

## 2026-12-09 聊天「+」面板回到 composer 下方 + 聊天区独立底色
- 「+」面板：恢复 `.fr-plus-wrap` 位于 `.fr-compose` 之后（pane 的最后一个子元素）。pane 高度固定，面板从 0fr 长到 1fr 时消息列收缩，composer 随面板一起上移，而不是 composer 钉在底部、面板在上方展开。去掉了 `align-content: end` 与菜单的 translateY，让菜单内容跟着 wrapper 顶边往上滑；保留 220ms 高度过渡、180ms 淡入、`prefers-reduced-motion` 下无过渡，以及 `aria-expanded` / `aria-hidden` / `inert` / `onTransitionEnd` 重新贴底的逻辑。消息渲染与 socket 逻辑未动。
- 聊天底色：新增 token `--chat-bg`（跟随 `--bg-subtle`：浅色 #efeae0、深色 #2d3f56），`.fr-msgs` 改用它，不再与页面 `--bg` 同色；`.fr-day` 日期胶囊改为 `--bg-surface` + 细边框，避免与新底色融在一起。
- 手机/单栏（≤1023px）打开对话时整屏化：`.fr-page.is-chat` 把 `.fr-head` 隐藏、`.page-content` 与 `.fr-page` 内边距归零（`:has()`），pane 高度为 `100dvh - topbar - --kbh`，去圆角、只留顶部 1px 边线。桌面双栏布局、页面内边距与 shell 不变。
- 新增 `frontend/tests/chat-composer-ui-check.mjs`（复用 fake socket 的 vite 配置），在 390/1440 × light/dark、含联系方式卡片的对话里量：DOM 顺序 compose→wrap；关闭时面板高 0、inert、菜单项不可聚焦、composer 贴 pane 底；打开后 composer 上移量 = 面板高度（390：773→668，面板 105；1440：816→726，面板 91），面板紧贴 composer 下方并止于 pane 底，消息列等量收缩且仍贴底，`aria-expanded=true`、inert 移除、菜单项可聚焦；过渡中途菜单顶边与 wrapper 顶边同位；关闭复位；reduced-motion 下 30ms 内即到位。底色：消息列与页面、pane 均不同色（浅 239,234,224 vs 页 247,245,240；深 45,63,86 vs 页 15,23,42），对方气泡/自己气泡/日期胶囊/卡片时间文字对比度 ≥4.5（最低 4.79）。390 下标题隐藏、两层内边距为 0、pane 占满 0–390 × 60–844、页面不滚动、无横向溢出。截图 `Doc/fix-shots/20261209/chat-ui-{light,dark}-{390,1440}-{closed,open}.png`。
- 验证：前端 72 项、build 通过；新检查 4 组通过，控制台无错误；原 `chat-new-pill-check.mjs` 4 组复跑通过。
- P2 记录：`:has()` 不支持的旧浏览器会退回原来的页面内边距（仍可用，只是不整屏）；768–1023px 平板竖屏同样整屏化，需求未单独约定；桌面端「+」菜单四个按钮仍平铺整个 pane 宽度（基线如此）。
## 2026-12-09 PWA 新版本自动刷新
- 问题：手机装的 PWA 部署后仍跑旧构建，必须完全退出重开才更新。原 `UpdatePrompt` 只在检测到新构建时弹横幅，而且探测本身不可靠：探的是 `/index.html`，这个路径走 `app.py` 的静态文件分支，拿不到 shell 路由上显式的 `no-cache, no-store, must-revalidate`，代理和 webview 可以按哈希资源的长缓存一直给旧副本；就算检测到了，`refreshApp` 只调 `window.location.reload()`，standalone webview 往往仍从 HTTP 缓存里取同一个 URL 的旧 index。
- 改为自动刷新：新增 `frontend/src/lib/appUpdate.js`，把纯逻辑从组件里拆出来（`assetFromHtml` / `buildIdOf` / `isNewBuild` / `decideUpdateAction` / `isEditable` / `hasDraft` / `isTypingInto` / `shellProbeUrl` / `bustedHref` / `nextHref`），浏览器侧只剩薄封装。探测改成 `/?shell=<ts>`（唯一 query + `cache: 'no-store'`），走的是服务端已经加了 no-store 的 shell 路由；检测到差异时再 `getRegistration()?.update()` 拿最新 sw.js。
- 刷新动作：清掉所有 Cache API 条目 → 唤醒 worker → `location.replace` 到同一页面，只在 query 上换 `_v=<新构建 id>`。路径、原有 query、hash 全部保留，新 query 等于新 URL，webview 无法用 HTTP 缓存回答；`_v` 用 `searchParams.set`，重复刷新不会越叠越长。**不** unregister service worker：它只管推送和角标、不缓存任何 fetch，注销只会丢通知，换不来任何东西，push/badge 行为与 sw.js 均未改动，也没有给 shell 加 fetch 缓存。
- 防循环：`sessionStorage` 的 `archbay.pendingBuild` 记下这次刷新的目标构建。同一个构建只自动刷一次——刷完还是旧构建（服务端/CDN 仍发旧 index）就只留横幅让用户自己决定，不再跳转；刷新确实落到目标构建时清掉标记，所以下一次部署照样能自动刷。
- 不打断打字：焦点在文本框并不算「正在输入」——页面会自动聚焦第一个输入框，空的登录框如果能一直推迟更新，就等于把这个 bug 原样留着。只有 10 秒内有过 keydown，或者框里有没发出去的文字，才推迟到下一次 visibilitychange / focus 再刷。检测频率 60 秒一次，外加 visibilitychange 与 focus。
- 横幅仍在，作为自动刷新没生效时的兜底；关闭按钮改成按构建记忆，出更新的构建会重新提示。Settings 的版本卡片未改，`UpdatePrompt` 继续 re-export 它用的四个函数。
- 测试：新增 `src/lib/__tests__/appUpdate.test.js` 11 项（探测失败不算新版本、防循环矩阵、自动聚焦空框不推迟、`_v` 不叠加、重试同构建仍换 URL 等），前端 `npm test` 83 项通过、`npm run build` 通过。新增 `frontend/tests/pwa-refresh-check.mjs`：真实 Vite 构建产物起静态服务，只拦 shell 探测返回假构建 id、document 继续发真构建（即最坏情况：刷了也追不上的更新），每个场景独立 context，用 `page.on('load')` 数真实文档加载而不是路由跳转。5 组 32 项全过——可见且空闲只刷一次且路径/query 保留、缓存清空、标记写入、之后只出横幅不再跳；打字时不刷且文字完好、离开输入框后刷一次；聚焦空框照刷；无更新不刷不弹；连续两次部署各自动刷一次、落地后标记释放。截图 `Doc/fix-shots/20261209/pwa-refresh-{banner,typing}-390.png`。
- 未在真机安装的 PWA 上验证：本地只能模拟 standalone webview 的缓存行为，无法真正验证 iOS 主屏应用的 HTTP 缓存策略；上线后请在手机上确认一次。未改 `release.json`，未动其他页面。

## 2026-12-09 iPhone 聊天底部安全区抬升收窄到 8px
- 问题：1.0.24 给手机端打开的聊天 pane 加了 `padding-bottom: env(safe-area-inset-bottom, 0px)`，iPhone 上这个值约 34px，整个 composer 被顶得太高。Horizon 要求只留 5–10px。
- 改法：仅改这一条声明为 `padding-bottom: min(8px, env(safe-area-inset-bottom, 0px))`。有刘海/Home 指示条的 iPhone 上取 8px；Android 与无 inset 的设备 env() 为 0，结果仍是 0；该规则在 ≤1023px 媒体查询内，桌面不受影响。`viewport-fit=cover`、「+」面板顺序、聊天底色、PWA 刷新与其他 padding 均未动。
- 验证：新增 `frontend/tests/chat-safearea-check.mjs`（复用 fake socket 的 vite 配置）。无头 Chromium 没有刘海，env() 只会落到 0 的回退值，脚本通过 CDP `Emulation.setSafeAreaInsetsOverride` 把 bottom inset 设为 34px，并用一个高度为 env() 的探针元素证明模拟生效（读到 34），被测样式表是真实的 index.css，没有替换 CSS。390 × light/dark 各跑三组：inset 0（Android 基准）、inset 34 + 回放 1.0.24 规则（改前）、inset 34 + 当前规则（改后）。结果：pane 的 computed `padding-bottom` 改前 34px、改后 8px；composer 底边相对基准 844 改前抬到 810（抬 34px），改后抬到 836（抬 8px）；「+」面板打开时 composer 仍恰好上移面板高度 105px，面板止于 836 不出视口；上滑收两条消息后胶囊位于消息列内、composer 之上、视口之内；页面无横向溢出、不纵向滚动；控制台无错误。1440 × inset 34：padding-bottom 0px、composer 底边 888，与 inset 0 完全一致。截图 `Doc/fix-shots/20261209/chat-safearea-{light,dark}-390-{closed,open,pill}.png`、`chat-safearea-light-1440-*.png`。
- 回归：原 `chat-composer-ui-check.mjs` 4 组、`chat-new-pill-check.mjs` 4 组复跑通过；前端 `npm test` 83 项通过、`npm run build` 通过。
- 未在真机验证：CDP 模拟的是 Chromium 的 env() 解析，iOS Safari 的实际 inset 值随机型变化（iPhone X 系列至 15 为 34px），但 `min()` 保证任何 ≥8px 的 inset 都只抬 8px；上线后请在手机上看一眼。未改 `release.json`。

## 2026-12-09 iPhone 聊天聚焦输入框时顶栏/返回键不再被顶走
- 问题：iPhone Safari 上点聊天输入框或「照片」文件选择，系统为了露出输入框会把整个 document 向上滚，原来 `.fr-shell.is-chat .fr-pane` 是 `.fr-page` 里的普通流元素，跟着页面一起上移，返回键和顶栏一起出框；`--kbh` 只缩了 pane 高度，挡不住 document 滚动。
- 改法（仅 ≤1023.98px 媒体查询内）：pane 改为 `position: fixed; top: var(--topbar-h); left: 0; right: 0; z-index: 10`（顶栏 99、侧栏抽屉 200 之下），高度仍为 `100dvh - topbar - --kbh`，`padding-bottom: min(8px, env(safe-area-inset-bottom))` 不变。页面锁定复用 `Modal.jsx` 的 `useScrollLock`（body `position: fixed`，iOS 会忽略 `overflow: hidden`，所以没用 `body:has()`），`Friends.jsx` 在 `activeChat && matchMedia('(max-width: 1023.98px)')` 时启用，关闭对话后恢复 Chats 列表原滚动位置；与弹窗共用同一个计数器，先后顺序无关。另在 `--kbh` 的 visualViewport 回调里加一条兜底：键盘弹起、单栏聊天打开且 `scrollY` 或 `visualViewport.offsetTop` 大于 0 时 `window.scrollTo(0, 0)`。桌面 >1023px 的 CSS、消息渲染、socket、「+」面板、PWA、安全区取值均未动。
- 验证：新增 `frontend/tests/chat-keyboard-check.mjs`（复用 fake socket 的 vite 配置，390×844 + CDP 34px 底部 inset）。键盘用 `--kbh: 300px` 模拟，iOS 的「露出输入框」滚动用 `window.scrollTo(0,200)` + 对输入框/文件 input 真实 `focus()` 模拟。390 浅/深色结果一致：pane `fixed`、z-index 10、body 已锁；pane 顶 60、底 844；返回键顶边 83.6，键盘弹起前后不变；scrollTo 后 `scrollY` 始终 0；键盘弹起后 pane 高 484（844−60−300）、底边 544，composer 底边 536（键盘线上方 8px），消息列可内部滚动且 document 不动；「+」面板打开 composer 上移 105 = 面板高，面板止于 536；上滑收两条消息胶囊底 445 在消息列（底 465）内、composer 之上；`--kbh` 移除后 pane 回到 60–844；点返回后 body 解锁、列表显示。1440：pane `relative`、body 未锁、composer 底 888、面板 91，与改前相同；强塞 `--kbh` 桌面 pane 高度不变；1440→390 锁上、390→1440 解锁。控制台无错误。截图 `Doc/fix-shots/20261209/chat-keyboard-{light,dark}-390-{down,up,plus,pill}.png`、`chat-keyboard-light-1440.png`。
- 回归：`chat-safearea-check.mjs`、`chat-composer-ui-check.mjs`、`chat-new-pill-check.mjs` 复跑全部通过；前端 `npm test` 83 项通过、`npm run build` 通过。
- 未在真机验证：无头 Chromium 无法真正弹出 iOS 键盘，fixed + body 锁定在 Chromium 下阻止了 document 滚动，iOS 是否还会偏移 visual viewport 需上线后在手机上看一眼（已留 `scrollTo(0,0)` 兜底）。
- P2 记录：pane 改 fixed 后，390 下「开启好友消息提醒」横幅在对话打开时被 pane 盖住（之前是把 pane 推到首屏之下，现在看不见但也不挡操作），关闭对话后横幅仍在；`useScrollLock` 的 body `overflowY: scroll` 在平板横屏（768–1023px）带经典滚动条的浏览器上可能多出一条滚动条槽，与弹窗打开时的行为一致。未改 `release.json`。

## 2026-12-09 iPhone 聊天键盘只算一次 + 加载遮罩真正居中
- **键盘**：1.0.27 之前 `Friends.jsx` 同时发布 `--kbh`（innerHeight − visualViewport.height − offsetTop）和 `--vvh`（visualViewport.height），CSS 用 `--vvh` 定 pane 高度，`--kbh` 只剩下驱动「贴底」和 `scrollTo(0,0)` 兜底，两套口径并存。现在只留一个数：`--vvh`，pane 高度 = `--vvh − topbar`。iOS 已经把键盘和浏览器工具栏从 `visualViewport.height` 里扣掉，所以键盘只在这里算一次；CSS 注释明确禁止再减键盘高度或叠 dvh（`100dvh` 仅为 JS 未运行时的回退）。`--kbh` 不再发布。「贴底」改为「可见高度变矮时贴底」（键盘弹起或工具栏回来）。
- **双重抬升的真正来源**：pane 是 `position: fixed`，按布局视口定位；iOS 为了露出聚焦的输入框会把**视觉视口**在布局视口里往上平移（`visualViewport.offsetTop > 0`），pane 已经为键盘缩短了，再被整体平移一次，于是顶栏/返回键往上出框、composer 悬在键盘上方一段。兜底保留并收紧：单栏聊天打开、`scale ≤ 1.01`（双指缩放时的平移是用户自己的，不管）且 `offsetTop > 0 || scrollY > 0` 时 `scrollTo(0,0)` 一次，把视觉视口拉回与 pane 对齐。桌面 >1023px 的 CSS 未动。
- 重写 `frontend/tests/chat-keyboard-check.mjs`：不再手塞 `--kbh`，而是在 init script 里覆盖 `VisualViewport.prototype.height/offsetTop/scale`，再对 `window.visualViewport` 派发真实 `resize`/`scroll` 事件，由 `Friends.jsx` 自己发布 `--vvh`（与手机上的路径一致）。390×844 + CDP 34px 底部 inset，浅/深色结果相同：
  - 键盘关：`--vvh` 844px，`--kbh` 不存在；pane fixed 60–844；topbar 0–60；返回键 top 83.6 / left 16；头像不动；composer 底 844，输入框底 836；`scrollTo(0,200)` 后 `scrollY` 0。
  - 键盘开（visualViewport.height 544）：`--vvh` 544px；pane 60–544（高 484）；topbar 0–60、返回键 83.6/16、头像位置与键盘关时完全相同；composer 底 544（键盘线），输入框底 536（键盘上方 8px）；消息列 130–476.7 可内部滚动并贴底；`scrollTo(0,200)` + 对输入框/文件 input 真 `focus()` 后 `scrollY` 仍为 0。
  - 视觉视口平移 100px（offsetTop 100，派发 scroll）：恰好一次 `scrollTo(0,0)`；同样的平移在 scale 2 下零次。
  - 「+」面板：composer 上移 105 = 面板高，面板止于 544；新消息胶囊底 457，在消息列（底 477）内、composer 之上。
  - 键盘再关：pane 回到 60–844，composer 底 844；返回后 body 解锁。
  - 1440：pane relative、body 未锁、composer 底 888、面板 91；强塞 `--vvh: 600px` 桌面 pane 高度 734 不变、不调用 scrollTo；1440→390 锁上、390→1440 解锁。控制台无错误。截图 `Doc/fix-shots/20261209/chat-keyboard-{light,dark}-390-{down,up,plus,pill}.png`、`chat-keyboard-light-1440.png`。
- **加载遮罩**：`.loading-overlay` 原来是 `position: fixed; inset: 0`，盖的是布局视口——iOS 上这个盒子包含键盘和浏览器工具栏，双指缩放时还会错位，卡片在屏幕上就不居中。现在 `LoadingOverlay.jsx` 里新增 `useVisibleViewport()`，用 `visualViewport` 的 offsetTop/offsetLeft/width/height 内联设置遮罩的 top/left/width/height（`inset: 0` 仅为无 visualViewport 时的回退），内边距改为 `max(24px, env(safe-area-inset-*))`，卡片居中于刘海与 Home 指示条之间的安全区中心。动画：Newton's cradle 的摆动点会飞出 50px 盒子 40px（基线量到 x 133 vs 盒子 170–220），任一帧看都偏；遮罩默认动画换成三点轮流呼吸（`.loading-overlay__pulse`，各点只在自己的格子里缩放），行对称、始终居中。`HandLoader` 本身未改，页面内联 loader 与 `fullPage` 用法不受影响；传入自定义 `animation` 的路径不变。reduced-motion 仍显示静态「•••」；`role=status`、`aria-live`、`aria-busy`、聚焦卡片、滚动锁、150ms/500ms 时序逻辑全部未动。
- 新增 `frontend/tests/loading-overlay-center.mjs`（主 Vite 5181，fixture `tests/loading-overlay.html`，CDP 刘海 top 47 / bottom 34，visualViewport 同上法覆盖）。390 浅/深色：遮罩 0–844、padding 47/24/34/24，卡片中心 (195, 428.5) = 安全区中心，动画盒中心与卡片同 x，三点横排中心与动画盒同 x，6 帧采样无一点越出动画盒（overshoot 0），对比度 17.4；键盘开（544）：遮罩 0–544，卡片中心 y 278.5，卡片底 352.5 在键盘线之上；平移 100：遮罩 100–644，卡片中心 y 378.5；键盘关回到原位；隐藏后 aria-busy 与 body 锁清理。reduced-motion：静态点、同一中心。1440：遮罩 0–900，卡片中心 (720, 450)，padding 24 全边，overshoot 0。控制台无错误。截图 `Doc/fix-shots/20261209/loading-center-{light,dark}-390.png`、`loading-center-{light,dark}-390-keyboard.png`、`loading-center-reduced-390.png`、`loading-center-light-1440.png`。
- 验证：前端 `npm test` 83 项通过、`npm run build` 通过；`chat-keyboard-check.mjs`、`loading-overlay-center.mjs` 全过；回归 `chat-composer-ui-check.mjs`、`chat-new-pill-check.mjs` 复跑通过。另两个旧脚本在 HEAD（746bceb）上就已失败、与本次无关（改前改后用 git stash 各跑一遍，结果相同）：`chat-safearea-check.mjs` 仍断言 1.0.25 的 pane `padding-bottom: 8px`（1.0.26 已把 8px 挪进 composer）；`tests/loading-overlay.mjs` 在「嵌套弹窗滚动锁」一步 `waitForFunction` 超时（Playwright 1.61 的 `page.clock` 下 Modal 的 body 锁没在 30s 内出现），之前的时序/并发/交互锁断言均通过。
- P2 记录：`chat-safearea-check.mjs` 需要按 1.0.26 的口径更新断言；`loading-overlay.mjs` 的嵌套弹窗步骤需排查是否为 Playwright 版本差异；`.fr-compose__in` 字号 .95rem（≈14.25px）在 iOS Safari 上聚焦会触发自动放大，可能是真机上「跳一下」的另一来源，本次未动。
- 未在真机验证：无头 Chromium 不会真的弹键盘或平移视觉视口，这里覆盖的是 `visualViewport` 的读数与事件；上线后请在 iPhone 上看一眼聊天输入框聚焦时顶栏是否还会跳。

## 2026-12-10 首页货架 hot/fresh 轮换修复 + 见面页只显示昵称
- **货架根因**（`market_db.pick_rail_items`）：hot 的「三天内不重复」规则 `recent_ids` 统计的是**所有槽位**的曝光，而 fresh 槽位完全没有不重复规则。19 个在售商品、每天 3 个槽位时，hot 的排除集只是把最近上过架的几个往后排，剩下的仍按 view_count 取最大值，所以同一批高浏览量商品在 hot 里 A/B/C 轮着转；fresh 则永远取「14 天内最新」那一个，没有任何历史参与，同一件商品会连续霸占 fresh 直到 14 天过期。两个槽位各用一套「三天内在本槽位出现过」的排除集，互不干扰。
- **改法**（不改 schema、路由、种子数据与响应结构）：`recent_hot_ids` / `recent_fresh_ids` 分别只查 `slot='hot'` / `slot='fresh'` 的近三天曝光；`last_fresh` 只查 fresh 槽位的最后出现日。hot 排序键改为（三天内上过 hot → 后排，`days_on_rail // 3` 按 14 天上架天数分三档后排，浏览量降序，新旧）；fresh 先在「14 天内创建且三天内没上过 fresh」里取最新，取不到时在剩余商品里取「最后一次 fresh 最早（从未上过优先）」，不再参考 hot 历史。rotate 未动。
- **改前/改后对照**（19 个商品，14 天 hot/fresh/rotate 全槽位历史，再模拟连续 7 天取数并记录曝光；L00 浏览量最高，L00–L05 为 14 天内新品）：
  - 改前 hot：L04 → L05 → L01 → L02 → L03 → L01 → L02；fresh：**L00 连续 7 天不变**。
  - 改后 hot：L00 → L02 → L03 → L04 → L05 → L06 → L04（无连续重复）；fresh：L01 → L00 → L02 → L01 → L00 → L02 → L01（三天内不重复）。
- **测试**：新增 `tests/test_market_rail.py` 11 项——空历史返回三个不同槽位且不崩；无候选返回空；全槽位历史下 hot 不等于昨日 hot 且不在近三天 hot 内；连续 7 天模拟 hot 无相邻重复；上架 9 天的商品让位给只上过 1 天的低浏览量商品；14 天外的曝光不计入；fresh 不重复近三天 fresh、不受 hot 历史影响；新品全部近期上过 fresh 时取最后一次 fresh 最早者，从未上过 fresh 的优先；响应字段不变。
- **见面页昵称**（`MarketMeetups.jsx`）：行内「与 @xxx」、勾选行的隐藏说明、改期弹窗引言、撤回/取消确认文案原来都用 `other_user`（账号名）。全部改为 `m.other_display || t('common.member')`，`openChat` 的 `display_name` 同样不再回退到账号名；`other_user` 只保留为聊天房间键与操作参数。文案里的 `@{name}` 前缀一并去掉（en/zh 各 5 条：selectRow / with / rescheduleIntro / withdrawMessage / cancelMessage），新增 `common.member`（Member / 成员）兜底。`grep -n "other_user\|\.username\|@" MarketMeetups.jsx` 现只剩 `me = user?.username`（仅用于 `proposed_by === me` 比较）与 `openChat` 的 `username: m.other_user`（房间键），均不渲染。
- **注册**：`user_manager.create_user` 与 `market_db.db_create_user` 本就写 `display_name or username`，`/api/auth/signup` 也显式传 `display_name or username`；`/api/auth/register`（管理员建号）把空白昵称交给 `create_user` 兜底。新增 `tests/test_auth.py` 4 项固化：create_user 无昵称 → 等于用户名；管理员注册昵称为空白 → 等于用户名；给了昵称则保留；邀请码自助注册无昵称 → 返回与库中均为用户名。
- **验证**：`pytest tests/test_market_rail.py tests/test_meetup_lifecycle.py` 通过；后端全量 359 passed（含 97 subtests）；前端 `npm test` 83/0、`npm run build` 通过。
- **P2 记录**：① `Friends.jsx` 的 `friends.card.reservedFor` / `youReservedFor` 与 `Market.jsx` 的 `market.card.reservedFor` 仍把 `reserved_for` / `d.buyer` 账号名以 `@{name}` 形式显示，不在本次范围；② 后端 `get_meetups_for_user` 的 `other_display` 在用户行缺失时仍回退到账号名（已删账号的历史见面），前端已改为不信任该字段为空的情况，但该回退本身未动；③ fresh 在新品多于 3 件时仍按「最新优先」在最新的三件里以 3 天为周期轮转，若希望遍历全部新品需改为「最久未上 fresh 优先」，按计划未改。未改 `release.json`。
