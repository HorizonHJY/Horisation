# Arch Bay 中英双语（CN/EN）企业级实施方案

日期 2026-12-07 · 作者 Fable 5.1 · 仓库 `hz-i18n-enterprise` 分支 `docs/i18n-enterprise`（基线 main `5e9d533`）· 仅文档，无产品代码。
前置文档：`briefings/i18n-design.md`（架构设计）。本文在其之上做方案选型、企业级运维要求、规则推翻与分期。

## 0. 结论先行

- **选 (A) 自建 React Context + 类型化字典。** 不选 react-i18next / FormatJS。理由见 §2。借用它们的三样东西：ICU 风格 `{n}` 占位、`Intl.PluralRules` 复数、缺键 CI。
- **偏好三层记忆**：`users.lang`（登录用户，跨设备，推送依据）> `localStorage['archbay.lang']`（首帧同步读取，无闪烁）> cookie `archbay_lang`（仅供服务端分享卡/404 页选语言）。
- **切换入口**：Topbar 右侧一个地球图标（DeepSeek 式：点开列表 `中文 / English`，当前项打勾），访客和登录用户都可见；Profile → System Settings 增加一行 Language 作为持久化入口。
- **规则推翻**：按所有者 2026-12-07 确认，`PRODUCT.md:156-158`、`:184`、`:75-76` 与 `Doc/todo.md:138-148` 的"英文界面、中文点缀"改为"中英等价、互不点缀"，白名单只留 Home 氛围句、塔罗牌名、印章（§4、§12）。
- **错误走错误码**，服务端不按 `Accept-Language` 翻译；推送文案**发送时**按 `users.lang` 选；站内无邮件通道，只预留规则。
- **灰度**用 `features.js` 的 `FEATURES.langSwitch: ['horizon']`（`darkMode` 同款先例），全部迁完再删 flag。**回滚**等于关 flag：英文字典永远完整。

## 1. 现状校正（在 i18n-design §1 之上的新发现）

| 项 | 事实 | 来源 |
|---|---|---|
| 含汉字行 | `frontend/src` 的 `.js/.jsx` **976 行**（去掉注释行 961），分布在 41 个文件 | `perl -CSD -ne 'print if /\p{Han}/'` 复测 |
| 中文错误串 | **31 条**（auth 5、market 10、tarot 8、fx 5、travel 1、bazi 1、bazi_compat 1）；全部 `'error':` 共 439 条 | `grep -rn "'error':" Backend` |
| 已有错误码 | `LOGIN_REQUIRED` / `INVALID_SESSION` / `ADMIN_REQUIRED` / `HORIZON_REQUIRED` / `NO_CONTACT` 五个 | `auth_controller.py:38,43,78,570`、`friends_controller.py:268` |
| 推送中文文案 | 在 **`friends_socket.py:149-164`**（好友请求、联系方式请求两条）；`friends_controller.py:274,384` 两条是英文 | i18n-design 写的 `friends_controller.py:360-371` 位置不准，以本行为准 |
| 推送订阅 | `web_push_subscription` 表按 **用户 → 多个浏览器端点**，`notify_push(username, payload)` 对该用户全部端点发同一 payload | `push_controller.py:41-59,155-200` |
| 邮件 | 仓库**没有任何邮件发送通道**（无 smtp/sendgrid/resend 依赖），`User.email` 只是资料字段 | `requirements.txt`、`grep -rn mail Backend` |
| 用户设置端点 | `GET/PATCH /api/auth/me/settings` 目前只管联系方式（`CONTACT_FIELDS` + visibility） | `auth_controller.py:578-590`、`market_db.py:647-700` |
| 登录态用户字段 | `_self_user_dict()` 组装 check-session/login 返回的 `user`，加字段只改这一处 | `user_manager.py:287-306` |
| 列迁移 | `market_db._migrate_columns()` 追加式 `ALTER TABLE`，`app.py:26 init_db()` 启动时执行；无 Alembic | `market_db.py:313-333` |
| 前端测试/CI | 无 ESLint、无 TS；`node --test` 一个用例；`deploy.yml:37-38` 只 `npm ci && npm run build`，不跑测试 | `package.json`、`.github/workflows/deploy.yml` |
| 分析埋点 | **无**任何 analytics（未见 plausible/gtag/umami/posthog） | 全仓 grep |
| 日期本地化偏离 | `Friends.jsx:63-86,2154`、`Groups.jsx:23-33`、`Fx.jsx:43` 用 `zh-CN`；`AdminUsers.jsx:29` 用 `en-GB`；`TarotHistory.jsx:23` 用 `undefined`（跟浏览器）；`utils.js:20-24`、`MeetupTimePicker.jsx:25`、`WeatherCard.jsx:269-287` 用 `en-US` | grep `toLocale|Intl.` |
| `alert/confirm` | 23 处原生对话框，不可能走字典 | grep |
| 首帧 | `index.html:2` 固定 `lang="en"`；Flask `send_from_directory` 原样下发静态 `index.html`（`app.py:98,302-307`），无模板，无 SSR | |

## 2. 方案比较：A 自建 / B react-i18next / C FormatJS

评判对象：Vite SPA、React 18、无 TS、无 SSR、PWA、两种语言、约 1.5k 条文案、2–3 人团队、Socket 推送。

| 维度 | (A) Context + 字典 | (B) react-i18next | (C) FormatJS / react-intl |
|---|---|---|---|
| 运行时体积（gzip） | ≈1 KB 自写 | i18next + react-i18next ≈ 15 KB | react-intl + 依赖 ≈ 20 KB，另需 Intl polyfill 判断 |
| 学习/维护成本 | 与 `ThemeProvider`（`App.jsx:43-67`）同形，团队已懂 | 新概念：namespaces、backend loader、suspense、interpolation 配置 | 新概念：ICU MessageFormat、`defineMessages`、babel 提取插件 |
| 复数/性别 | `Intl.PluralRules` 原生；英文 `_one/_other` 两键，中文一键 | 内建 `_one/_other`，同一思路 | ICU `{n, plural, ...}` 最严谨，但两语言用不上 select/offset |
| 日期/数字 | 直接 `Intl.*`（`utils.js` 已在用） | 需额外 formatter 注册 | 最强，`<FormattedDate>` 等组件 |
| 缺键检测 | 自写 `node --test`（设计稿 §8 四条断言） | `i18next-parser` 提取 + 对账 | `@formatjs/cli extract` + 对账 |
| 译者交接 | 自写 CSV 导出/回灌脚本（30 行） | 生态完善（Locize 等 SaaS） | JSON 交付，生态一般 |
| 按语言拆包 | 不需要（两语字典 <50 KB） | 内建懒加载 | 需自搭 |
| React 之外（`api.js`、SW、`document.title`） | 模块级 `getLang()` 镜像 | `i18next.t` 可用，SW 仍不可 | 需 `createIntl` 单独实例 |
| 无 TS 时的类型安全 | 用 `en.js` 当 schema，测试保证键集合相等 | 同样靠测试 | 同样靠测试 |
| 退出/迁移成本 | 字典保持 JSON 嵌套 + `{var}` 占位 → 可无损导入 i18next | 锁定生态 | 锁定 ICU 语法 |

**结论：A。** 两种语言、无 SSR、无 TS、无 SaaS 译者，B/C 的核心卖点（多语言懒加载、ICU 全功能、SaaS 集成）都用不到，却要付出依赖、学习和 Suspense 边界成本。A 的全部代码约 150 行，和现有三个 Context 并列。
**升级触发条件**（任一成立再评估 B）：第三种语言；接入外部翻译服务；文案超过 5k 条。字典格式从第一天就按 i18next 兼容的嵌套 JSON + `{var}` 写，迁移只是换 Provider。

### 2.1 目录与 API（承接设计稿 §4，补充企业项）

```
frontend/src/i18n/
  en.js  zh.js          嵌套对象，一级键 = 命名空间：common / nav / shell / auth / errors / market / sublets / fx /
                        friends / groups / profile / travel / bill / tarot / bazi / mbti / pet / games / tasks / feedback / admin
  dict.js               translate(lang, key, vars) / flatten / plural / 缺键策略（纯函数）
  store.js              getLang() / setLangExternal() / subscribe()  —— 非 React 代码只读这里
  fmt.js                date / time / number / money 按 lang 取 locale，时区固定 America/Chicago
  pseudo.js             dev-only 伪语言（§9）
  index.jsx             LangProvider / useLang() / LangSwitch / usePageTitle
  __tests__/dict.test.js
scripts/i18n-export.mjs  字典 ⇄ CSV（译者交接）
scripts/i18n-budget.json 汉字棘轮预算
Backend/i18n/messages.py 服务端文案（推送、分享卡），msg(lang, key, **vars)
```

`useLang()` 返回 `{ lang, setLang, t, fmt }`。`t()` 只接字面量键；缺键 dev 渲染 `⟦key⟧` + `console.error`，prod 回退 `en` 再回退键名。

## 3. 偏好记忆与首帧

### 3.1 三层存储与优先级

| 层 | 键 | 作用域 | 用途 | 有效期 |
|---|---|---|---|---|
| 服务端 | `users.lang TEXT NOT NULL DEFAULT ''`（`''` = 未设置，`'en'`/`'zh'`） | 每用户，跨设备 | 真值；推送、分享卡、AI 语言依据 | 永久 |
| 浏览器 | `localStorage['archbay.lang']` | 每浏览器 | 首帧同步读取；访客唯一存储 | 永久 |
| cookie | `archbay_lang=zh; Path=/; Max-Age=31536000; SameSite=Lax; Secure` | 每浏览器，随请求到服务端 | 仅供 `app.py` 的 `/t/<id>`、`/market/l/<id>` 分享卡与 404 页选语言；不参与鉴权 | 1 年 |

启动读取顺序：`localStorage` → `navigator.language`（`zh*` → `zh`，否则 `en`）→ `check-session` 返回的 `user.lang` 非空则覆盖并回写本地两层。
写入：`setLang(x)` → 同步写 localStorage + cookie → 已登录则 `PATCH /api/auth/me/settings {lang:x}`。登录成功：服务端为空 → 把本地值上传一次；非空 → 服务端覆盖本地。

### 3.2 首帧无闪烁

- `LangProvider` 的 `useState` 初始值同步读 localStorage，React 首次渲染即正确（与 `ThemeProvider` 读 `theme` 完全同法）。
- `index.html` `<head>` 加 3 行内联脚本，在 React 加载前把 `localStorage` 值写到 `<html lang>` 和 `data-lang`，避免中文字体栈在首帧按英文算行高。`index.html:2` 保持 `lang="en"` 作兜底。
- `check-session` 期间已有 `HandLoader fullPage`（`App.jsx:359`）全屏遮罩；服务端值与本地不同时的翻转发生在遮罩下，用户看不到。该翻转只在"换设备首次登录"出现一次，之后两层一致。
- 不做 SSR、不做 nginx 按 cookie 分发两份 `index.html`：收益为零（SPA 首帧已正确）。

### 3.3 每设备 vs 每用户：决定

- **登录用户 = 每用户**。理由：推送是服务端生成的（`friends_socket.py:149-164`），只有用户级语言才有依据；换手机、清缓存、PWA 重装后仍记得。
- **访客 = 每设备**。无账号可挂。
- 不提供"仅本设备"开关。一个人两台设备想用两种语言不是本圈子的真实需求（没有证据），加开关只会制造"为什么另一台没变"的困惑。

### 3.4 切换控件

- **Topbar**：在主题开关左侧放一个 `<button aria-haspopup="menu">` 地球图标（lucide `Globe`），点开 Bootstrap dropdown（Topbar 用户菜单已用 `data-bs-toggle="dropdown"`，`Topbar.jsx:74`），两项 `中文` / `English`，当前项前打勾，`aria-checked`。菜单项文字各用自己语言，不随界面翻译。这就是 DeepSeek 的做法：一个图标、一个列表、选完立刻生效并记住。
- **访客也可见**：`Login.jsx` / `Register.jsx` 页面也在 Layout 外，要在这两页顶部复用同一 `LangSwitch`，否则英文访客卡在中文登录页。
- **Profile → System Settings**（`Profile.jsx:15-18` 的 `TABS`）：加一行 Language 单选，和 Topbar 共用 `setLang`，作为"我在哪里改的"的可发现入口。
- 替代 `Mbti.jsx:267-271` 的页内 `role='tablist'` toggle（第 7 期删除）。
- 快捷键不做。

## 4. 点缀退场（所有者已确认）

CN 模式下不出现英文小字，EN 模式下不出现中文小字。`Market.jsx:65` 的 `Label({en, zh})`、16 处 `.label-zh`、`label/label_zh` 的"同时显示"全部改为按 `lang` 取一个值。

**白名单（仅此三类，进棘轮白名单，永不翻译）：**

| 项 | 位置 | 理由 |
|---|---|---|
| Home 氛围句 `常用功能 — 一键直达` | `Home.jsx:54` | 品牌气质，Noto Serif SC 斜体 |
| 塔罗牌名中文并列（`The Star 星星`） | `Tarot.jsx:263,772`、`DailyCard.jsx:39`、`TarotReading.jsx:94` | 牌名是术语，`Doc/todo.md:86` 明文 |
| 印章 `SOLD 已售出` / `Paused 已下架` / `Taken 已转出` | `Market.jsx:403,407,806,821`、`Sublets.jsx:92`（`.zh` class） | 闲鱼式视觉，`PRODUCT.md` 2026-09-28 确认 |

其余所有"英文+中文"并列（`Today's shelf` 与 `今日摊位` 副标题（`MarketRail.jsx:38-39`）、`Past 过去`、`UpdatePrompt.jsx:92` 的一行双语）在各自阶段拆成两个键。

## 5. 服务端错误码

- 新增 helper `Backend/Controller/_errors.py`：`err(code, status=400, **params)` → `({'ok': False, 'code': code, 'error': EN[code].format(**params), 'params': params}, status)`。`error` 保留英文兜底，和 `api.js:52` 原样带回 body 的契约兼容，前端零改动。
- 前端 `errText(d)`：`d.code && has('errors.' + d.code) ? t('errors.' + d.code, d.params) : d.error`。放在 `i18n/dict.js`，页面统一用它渲染 `flash()`。
- 通用码先行（第 0 期）：`LOGIN_REQUIRED`、`INVALID_SESSION`、`ADMIN_REQUIRED`、`HORIZON_REQUIRED`、`FORBIDDEN`、`NOT_FOUND`、`INVALID_JSON`、`RATE_LIMITED`、`NETWORK`（前端自产）、`MAINTENANCE`（`api.js:40` 的 503）。
- 31 条中文错误在各模块期改码；带参数的（`market_controller.py:1236` `MAX_IMAGES`，`auth_controller.py:684` `WALL_MAX_LEN`，`tarot_controller.py:377` `MAX_FOLLOWUP_CHARS`）随 `params` 返回。
- AI 崩溃项（`bazi_controller.py:118`、`bazi_compat_controller.py:41`、`tarot_controller.py:358,365`）保留 `error_kind`/`retryable`，加 `code: 'AI_FAILED'`。
- Socket 事件里的错误（`friends_socket.py`）同样带 `code`；socket 没有请求头，这也是不走 `Accept-Language` 的决定性理由。
- 后端 pytest 加一条：扫描 `Backend/**/*.py` 中 `'error':` 字面量，含汉字即失败（第 8 期后开启）。

## 6. 推送 / 邮件 / AI 的语言：发送时决定

- **推送**：`web_push_subscription` **不加** `lang` 列。订阅是每设备，语言是每用户；在 `_push_if_offline(to_user, payload)` 调用处改为 `msg(lang_of(to_user), 'push.friend_request', from=...)`，`lang_of()` 读 `users.lang`，空则 `'en'`。涉及 `friends_socket.py:149-164` 两条中文、`friends_controller.py:274,384` 两条英文。
- `sw.js:39-40` 的无 payload 兜底改为双语一行 `新消息 · New message`（SW 拿不到 React 状态，且只在 payload 丢失时出现）。
- **邮件**：当前没有发送通道，不做实现。规则预留：任何未来邮件使用同一 `Backend/i18n/messages.py` 的 `msg()`，语言取发送时刻的 `users.lang`，模板按 `key.en.txt / key.zh.txt` 存。
- **AI 输出**：`ai.run` payload 带 `lang`；塔罗无提问时默认界面语言（替换 `prompts/tarot.py:37` 的"没有问题时用中文"）；八字 `prompts/bazi.py:46` 固定中文是否放开见决策 6。
- **服务端分享卡**：`app.py:200-213` 行程卡按 cookie `archbay_lang` 或 `?lang=` 选中英标题，`<html lang>` 随之；`app.py:226` 商品 404 卡同理。

## 7. 日期、数字、货币

| 项 | 规则 | 影响文件 |
|---|---|---|
| 时区 | 固定 `America/Chicago`，不随语言 | `utils.js:17` |
| 日期 | `fmt.date(iso, style)`，locale `zh → 'zh-CN'`、`en → 'en-US'`；今天/昨天/Yesterday 进字典 | `utils.js:20-29`、`Friends.jsx:63-86,2154`、`Groups.jsx:23-33`、`Fx.jsx:43`、`AdminUsers.jsx:29`、`TarotHistory.jsx:23`、`Feedback.jsx:15`、`Market.jsx:1296`、`MeetupTimePicker.jsx:25`、`WeatherCard.jsx:269-287`、`PushPromptBanner.jsx:50` |
| 时间 | 24 小时制两语相同（现 `en-GB` `hour12:false` 已是） | `utils.js:24` |
| 整数/千分位 | `fmt.number(n)` = `Intl.NumberFormat(locale)`；经验值、浏览数、人数都走它 | Profile 经验值卡、Market 浏览数、Fx 汇率 |
| 货币 | 两语都显示 `$12.00`；不用 `Intl.NumberFormat('zh-CN', {currency:'USD'})`（会出 `US$12.00`）。`money()` 从 `Market.jsx:62` 提到 `fmt.money`，41 处 `toFixed(2)` 逐期归并，不阻塞 | |
| 相对时间 | 用 `Intl.RelativeTimeFormat(locale)`，不手写"3 分钟前" | Friends 列表、Groups |
| 排序 | 人名/商品名排序用 `localeCompare(undefined)` 保持现状，不随语言变（避免切换后列表重排） | |

## 8. 用户生成内容与服务端枚举

- UGC（商品标题/描述、聊天、群名、备忘、评价、留言墙、AI 解读正文、宠物名、行程名）**永不翻译、不检测、不标注语言**。切换只影响其周围的 UI 文案。
- 服务端枚举保留 `label / label_zh` 形态（`market_db.py:229-233` categories、`tarot_controller.py:50-52` positions、MBTI `nick/nick_en`、`Pet.jsx:19` 品种），前端统一 `pick(obj, lang, 'label')`。`xp_db.py:48-54` 等级名补 `name_en`（村长等六个称号的英文由 Horizon 定稿，见决策 8）。
- 管理员后台新建分类（`CLAUDE.md:202` `label_zh` 可选）改为**两语必填**，否则中文模式出现英文分类名。

## 9. 翻译工作流

1. **命名空间与键**：`namespace.section.key`，小驼峰，键描述语义不描述文案（`market.filters.condition` 而非 `market.brandNew`）。禁止拼接键；禁止在 JSX 写裸字符串（含 `aria-label`、`title`、`placeholder`、`alt`）。
2. **复数**：英文 `key_one` / `key_other`，中文 `key`；`t()` 按 `Intl.PluralRules(locale).select(n)` 取。
3. **缺键 CI**：`frontend/src/i18n/__tests__/dict.test.js` 四条断言（键集合相等、占位符集合相等、调用对账、汉字棘轮）。`package.json` 加 `"test": "node --test 'src/**/__tests__/*.test.js'"`；`deploy.yml:37-38` 在 `npm run build` 前加 `npm test`。缺键 = 部署阻断。
4. **伪语言 `pseudo`**：仅 dev，`?lang=pseudo` 或 localStorage 置 `pseudo`，把 `en` 每个元音加重音并拉长 35%、首尾加 `⟦⟧`，用来找截断和漏翻（硬编码英文在伪语言下原样显示，一眼可见）。生产构建用 `import.meta.env.DEV` 剔除。
5. **译者交接**：`node scripts/i18n-export.mjs --out i18n.csv` 导出 `key, en, zh, context(文件:行)`；译者填 `zh` 列后 `--import` 回灌；脚本拒绝改键、拒绝改占位符。第一轮译者是 Horizon 本人，脚本仍要，因为它也是 review 工具。
6. **术语表** `Doc/i18n-glossary.md`：Arch Bay（不译）、村民/经验/摊位/转租/留言墙/占卜 等固定译法，译前读。
7. **PR 规则**：同一 PR 内 `en.js` 与 `zh.js` 同时改；Sonnet 审查门新增两条检查：(a) 伪语言截图无 `⟦⟧` 外文本；(b) 中英各一张 390/1440 截图（`AGENTS.md` 既有 UI 规则）。

## 10. 灰度、分析、回滚

### 10.1 灰度
- `features.js` 加 `langSwitch: ['horizon']`；`Topbar`/`Login`/`Profile` 的 `LangSwitch` 用 `useFeature('langSwitch')` 包住。选 `features.js` 而非 `nav.js roleOnly`：切换控件不是导航项，`darkMode` 是同类先例。
- 灰度期间非 horizon 用户：无按钮、`lang` 永远由 `localStorage`/浏览器决定但 **强制 `en`**（Provider 里 `canSwitch ? stored : 'en'`），页面与今天一致，不会看到半翻译的中文。
- 第 9 期把 `langSwitch` 从 `FEATURES` 删除（不是扩成五个角色，见 `features.js:8-13` 注释）。

### 10.2 分析（仓库无埋点，只做最小内建）
- `users.lang` 分布：`SystemManagement` 页加一行 `en / zh / 未设置` 计数，走现有 admin 接口。
- 切换事件：`PATCH /me/settings` 时 `log.info('lang_switch user=%s from=%s to=%s')`，看日志即可。
- 不引入第三方 analytics；私有圈子不需要，`PRODUCT.md` 也写明无指标体系。

### 10.3 回滚
| 层级 | 动作 | 后果 |
|---|---|---|
| 一键 | `FEATURES.langSwitch` 置空数组或 Provider 强制 `'en'` | 全站英文，字典仍在，无数据影响 |
| 单期 | `git revert` 该期 PR（每期一个 PR） | 该模块回到硬编码文案 |
| 数据 | `users.lang` 列保留，无需回滚；取值只有 `''/'en'/'zh'` | 无 |
| 推送 | `msg()` 找不到键回退英文 | 不会发空通知 |

## 11. 风险与对策

| 风险 | 对策 |
|---|---|
| 中文更短/英文更长导致按钮、徽章、侧栏宽度变化（Noto Serif SC vs Inter） | 伪语言 + 两语截图；`.nav-item`、`.badge`、`.btn-sm` 用 `min-width` 而非固定宽；中文模式下 `data-lang="zh"` 可调字体栈 |
| 23 处 `alert/confirm` 无法走字典 | 第 5 期统一换 `ConfirmDialog`（`Modal.jsx:136-141`，`CLAUDE.md` 既有规则） |
| `recent.js` `LABELS` 存英文标签 | 只存路径，渲染时 `t(nav.<key>)`（设计稿 §9 第 1 期） |
| `navigator.language` 为 `zh-TW/zh-HK` | 映射到 `zh`（简体），不做繁体 |
| `Mbti.jsx` 局部 `lang` 与全局冲突 | 第 7 期删除页内 toggle，之前该页忽略全局（已有行为） |
| 半迁移状态泄露给成员 | flag 到第 9 期；棘轮测试；非 horizon 强制 `en` |
| 后端新 PR 继续写中文 `'error':` | 第 8 期后 pytest 扫描阻断 |
| `document.title` 被 `EnvRibbon.jsx:25` 覆盖 | 改为只加 `[LOCAL]` 前缀，标题由 `usePageTitle` 写 |
| 翻译口径不一致（同一概念两种译法） | 术语表 + 导出 CSV 全量复核一次 |
| 字典体积 | 两语合计估 60–80 KB 源码、gzip ≈ 20 KB，随主包；超 50 KB gzip 再拆 |
| cookie 与 localStorage 不一致 | 两者只由 `setLang` 同时写；服务端只读 cookie 做分享卡，不写 |

## 12. 推翻旧规则：精确编辑

### `PRODUCT.md`

`:75-76`（两步交易段末句）
```diff
-to complete the sale. Its interface strings follow the language rule below: English primary,
-Chinese accent.
+to complete the sale. Its interface strings follow the language rule below and exist in both
+English and Chinese.
```

`:156-158`（Brand Commitments → Language）
```diff
-- **Language:** English is the interface language. Chinese appears only as deliberate accent — subtitles
-  and atmosphere, as on the Home page — never as the primary carrier of meaning. Chinese that carries
-  meaning the English does not is a defect.
+- **Language:** The interface is fully bilingual, English and Simplified Chinese, switched by the
+  member (Topbar globe / Profile → System Settings) and remembered per account (`users.lang`).
+  Confirmed 2026-12-07, superseding the 2026-09-07 "English primary, Chinese accent" rule. In each
+  mode the other language does not appear as an accent; the only standing exceptions are the Home
+  atmosphere line (`常用功能 — 一键直达`), tarot card names shown with their Chinese name, and the
+  `SOLD 已售出` / `Paused 已下架` / `Taken 已转出` stamps. Meaning that exists in one language and
+  not the other is a defect in either direction. User-generated content is never translated.
```

`:184`（Product Principles 5）
```diff
-5. **English interface, Chinese warmth.** Accent, never obligation.
+5. **Two languages, one interface.** Every member reads the whole site in the language they chose;
+   neither language is a decoration on the other.
```

### `Doc/todo.md`

`:138-148`（Decided Against 表格行及其附注）
```diff
-| Full bilingual UI (every string in two languages) | Maintenance overhead too high |
-
-> **Superseded 2026-09-07.** The old entry read "Chinese / bilingual UI — all users read English
-> fine", but the code had drifted the other way: ... (保留原段至)
-> **English is the interface language; Chinese appears only as a deliberate accent** — a subtitle
-> or a smaller companion to an English label, never the only carrier of meaning. Full duplicate
-> translation of every string is still not wanted; that is what this row now means.
+| ~~Full bilingual UI (every string in two languages)~~ | **Reversed 2026-12-07.** Full CN/EN
+  switch confirmed by the owner; see `Doc/i18n-design.md` and `Doc/i18n-enterprise.md`. The
+  2026-09-07 note below is kept for history only. |
+
+> **Superseded 2026-09-07 … (原段原样保留)**
+> **Superseded again 2026-12-07.** The accent rule is withdrawn. The site is fully bilingual with a
+> remembered per-account preference; accents survive only on the three whitelisted items.
```

`:86`（Tarot 段 Interface language）
```diff
-**Interface language.** English primary with a Chinese accent, per PRODUCT.md —
-card names read `The Star 星星`, positions read `Past 过去`.
+**Interface language.** Fully bilingual per PRODUCT.md (2026-12-07). Card names keep the
+Chinese name beside the English (`The Star 星星`) in both modes; positions read `Past` or `过去`
+according to the chosen language.
```

### `CLAUDE.md`
`:202` 的 `POST /categories` 说明：`optional label_zh` → `label_zh required`（第 2 期随代码改）。

这三份文件的编辑在**第 0 期 PR** 一并提交（文档先于代码推翻规则，后续 PR 的审查者才有依据）。

## 13. 分期计划

每期一个 PR，走 `AGENTS.md` 的 Sonnet 审查门；UI 期附中/英 × 390/1440 四张截图 + 伪语言一张。期间非 horizon 用户始终英文。

| 期 | 范围 | 退出标准 |
|---|---|---|
| **0 地基** | `i18n/*`（Provider、dict、store、fmt、pseudo、测试）；`App.jsx` 挂 Provider；`index.html` 内联 lang 脚本；`features.js langSwitch`；`Topbar` 地球菜单（flag 内）；`market_db` 加 `users.lang` + `_self_user_dict` 返回 + `/me/settings` 读写 + cookie 写；`_errors.py` 与 10 个通用码；`package.json test` + `deploy.yml npm test`；`PRODUCT.md`/`todo.md`/`CLAUDE.md` 规则改写；`Doc/i18n-glossary.md` | 测试绿；CI 跑测试；只有 horizon 看到按钮；切换后刷新/换设备仍记得 |
| **1 壳** | `nav.js` + `recent.js`、`Sidebar`、`Topbar`、`Layout`、`Modal`（`ConfirmDialog` 默认文案 `Modal.jsx:136-141`）、`SignUpPrompt`（`App.jsx:449-496`）、`UpdatePrompt`、`PushPromptBanner`、`PushToggle`、`EnvRibbon`、`Login`、`Register`（含 LangSwitch）、`Home`、`usePageTitle` | 壳两语完整；伪语言无漏 |
| **2 Market** | `Market`（`Label` 退役、选项表统一）、`MarketWanted`、`MarketMeetups`、`Sublets`、`MarketRail`、`ReviewComposer`、`MeetupTimePicker`；`market_controller` 10 条中文错误改码；categories 两语必填 | Market 预算归 0 |
| **3 Friends + 推送** | `Friends`（合并两套日期函数）、`AddFriendButton`、`UserProfile`；`friends_socket.py:149-164`、`friends_controller.py:274,384` 走 `msg(lang)`；`sw.js` 兜底 | 推送按用户语言发出（人工验两账号） |
| **4 Profile** | `Profile`（含 System Settings 的 Language 行）、`ZodiacPill`、`DailyCard`、`xp_db.LEVELS name_en`；`AdminUsers`、`SystemManagement`（含 lang 分布统计） | |
| **5 Groups** | `Groups`、`MemberChips`；全站 23 处 `alert/confirm` → `ConfirmDialog` | |
| **6 Travel / Bill** | `TravelPlanner`（174 行汉字，最重）、`TravelJournal`、`BillSplit`、`SettlementList`、`ExpenseForm`、`ExpensePie`、`ExpenseDateGroups`、`lib/expenseCategories.js`；`travel_controller.py:73` 改码；`app.py:200-213` 分享卡按 cookie | |
| **7 AI 页** | `Tarot`、`TarotReading`、`TarotHistory`、`Bazi`、`BaziAsk`、`BaziCompat`、`ReadingChat`、`ReadingFeedback`、`Mbti`（删局部 toggle）、`Pet`；`tarot_controller` 8 条、`bazi*` 2 条、`fx_controller` 5 条改码；AI payload 带 `lang` | |
| **8 其余** | `Tasks`、`Fx`、`Feedback`、`Undercover`、`TruthOrDare`、`Gomoku*`、`WeatherCard/Chart`、`Hormemo`；`auth_controller.py:676-688` 留言墙 5 条改码；后端中文错误 pytest 开启 | 棘轮预算全 0 |
| **9 放开** | 删 `FEATURES.langSwitch`；Provider 去掉强制 `en`；`Doc/log.md` 记录；一周后看 `users.lang` 分布 | 所有人可切换 |

预估：第 0–1 期各 1 个 PR 周期；2、6、7 最重；全程约 10 个 PR。文档期（0 的文档部分）可先于代码单独合并。

## 14. 需要 Horizon 确认的决定

1. **方案 A**（自建 Context + 字典），不引入 react-i18next / FormatJS；升级条件按 §2。
2. **默认语言**：无设置时跟浏览器（`zh*` → 中文，其余英文），兜底英文。
3. **每用户记忆**：登录后服务端为准，所有设备同步；不提供"仅本设备"选项。
4. **切换入口**：Topbar 地球菜单（访客也可见）+ Profile → System Settings 一行；Login/Register 页顶部也放。
5. **白名单只三项**（Home 氛围句、塔罗牌名并列、三种印章）；`Today's shelf` + `今日摊位` 这类并列标题拆开。
6. **AI 语言**：塔罗无提问时跟界面语言；**八字是否也跟界面语言**（现固定中文，`prompts/bazi.py:46`）。
7. **错误码**方案，不做 `Accept-Language`。
8. **六个等级称号的英文译法**（新村民/老村民/村民代表/村委委员/村支书/村长），需要你定稿才能进 `xp_db.LEVELS`。建议稿见 §15。
9. **管理页**（AdminUsers、SystemManagement）纳入第 4 期，还是保持英文。
10. **货币**两语都 `$12.00`；时间 24 小时制两语相同。
11. **灰度**用 `features.js langSwitch` 到第 9 期，期间成员见到的页面与今天一致。
12. **第 0 期先改 `PRODUCT.md` / `Doc/todo.md` / `CLAUDE.md`** 三处规则（§12 文字），与代码分开合并。
13. **分期顺序** §13，尤其 Tasks/Fx 排在第 8 期。

---

## 15. 等级称号英文建议稿（决策 8 的候选答案）

按 `xp_db.py:48-54` 定稿表（新村民 0 / 老村民 100 / 村民代表 450 / 村委委员 1500 / 村支书 4000 / 村长 30000），遵守「等级是村里的资历，不是游戏计分板」：不用 Rookie / Elite 一类游戏词，六个词要像同一个村子的一套班子。徽章 `.xp-level` 是 `nowrap` 药丸且前置 `Lv.N`，英文控制在 14 字符内。

| Lv | 中文 | 推荐 `name_en` | 理由 |
|---|---|---|---|
| 1 | 新村民 | New Villager | 与 Lv.2 去掉 New 即升级，和中文 新→老 同构 |
| 2 | 老村民 | Villager | 「老」不能直译，Old Villager 读成年纪大 |
| 3 | 村民代表 | Village Rep | 替村民说话的人；全称 22 字符在 390px 下太长 |
| 4 | 村委委员 | Council Member | 村委会 = village council，英语小镇最自然的说法 |
| 5 | 村支书 | Village Elder | Secretary 读成文员、Party Secretary 对海外成员是政治词；Elder 是村长之下受尊敬的老资格，贴「资历」。备选 Deputy Head（层级更清楚，但变成了职务） |
| 6 | 村长 | Village Head | 最中性的标准译法；Chief 偏部落/老板，Mayor 丢了村 |

整套：New Villager → Villager → Village Rep → Council Member → Village Elder → Village Head。各级否决的备选和理由见 `/Users/horizon/briefings/i18n-level-titles.md`。隐藏标签 土著 不是等级，建议 Old-timer，另行确认。

实施时 `LEVELS` 三元组改四元组 `(level, name, name_en, xp)`，`/xp` 与 `/users/<u>/public` 同时返回 `level_name_en` / `next_level_name_en`，前端 `Profile.jsx:599`、`UserProfile.jsx:193` 用 `pick`；归第 3 期（Profile）落地。
