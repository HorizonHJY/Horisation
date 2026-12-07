# 全站中英切换（CN/EN）架构设计

日期 2026-12-07 · 审阅者 Fable 5.1 · 仓库 `hz-i18n-design` 分支 `docs/i18n-design`（基线 main `5e9d533`）· 仅文档，无产品代码。

## 0. 结论先行

- **推荐 React Context/Provider**（`LangProvider` + `useLang()`），不推荐全局变量/函数。模式照抄现有 `ThemeProvider`（`frontend/src/App.jsx:43-67`）。
- 字典是**纯模块**（`frontend/src/i18n/en.js`、`zh.js`），Provider 只管状态；React 之外的代码（`api.js`、`recent.js`、SW）通过一个模块级 `getLang()` 读当前语言。两种方案各取所长，而不是二选一。
- 语言来源优先级：**服务端用户设置 > `localStorage['archbay.lang']` > `navigator.language` > `en`**。
- 服务端错误走**错误码映射**，不做服务端翻译。
- 切换按钮先以 `roleOnly: 'horizon'` 灰度（`nav.js` 的 Pet 已有先例），全部页面迁完再对所有人可见，这就是"不出现半迁移状态"的办法。
- **冲突必须先确认**：`PRODUCT.md:156-158` 和 `Doc/todo.md:138-148` 明确写着"英文是界面语言，中文只做点缀，不要全量双语"。本设计与之相反，需 Horizon 书面推翻（见 §10 决策 1）。

## 1. 现状审计

### 1.1 已有的语言机制（彼此不通）

| 位置 | 机制 | 说明 |
|---|---|---|
| `App.jsx:43-67` | `ThemeProvider` | 唯一的"偏好持久化"先例：`localStorage['theme']` + `<html data-theme>` + `meta[theme-color]`。语言 Provider 应复刻它。 |
| `pages/Mbti.jsx:18,216,267-271` | 页内 `t(lang, zh, en)`，21 处调用；`lang` 由 `navigator.language` 初始化；页内 `.lang-toggle` 切换 | 唯一真正能切换的页面。状态是局部的，离开页面即失。toggle 用 `role='tablist'`（语义不对，见 §7）。 |
| `pages/Market.jsx:65` | `Label({en, zh})`，9 处 `<Label>` | 英文主、中文 `.label-zh` 小字点缀（`index.css:1001`）。 |
| `.label-zh` span | 16 处，分布在 `TarotReading.jsx`、`Friends.jsx`、`Tarot.jsx`、`TarotHistory.jsx`、`Market.jsx` | 同上，手写不经 `Label`。 |
| 选项表 | `Market.jsx:17-38`（`label/label_zh`，但 `CONDITION_OPTIONS` 反过来是 `label(中)/label_en`）、`MarketWanted.jsx:20`、`Sublets.jsx:15`（`label/zh`）、`Pet.jsx:19`（`zh/en`）、`TravelPlanner.jsx:32`、`Tasks.jsx:12`、`Fx.jsx:14-22`（纯中文） | 四种字段命名，无统一取值函数。 |
| 后端双语数据 | `market_db.py:229-233` categories `label/label_zh`；`tarot_controller.py:50-52` positions `label/label_zh`；`Service/mbti/types.py` `nick/nick_en` 等 | 已是"同一条记录两种语言"的正确形态。 |
| 后端单语数据 | `xp_db.py:48-54` 等级名只有中文（新村民…村长） | 需补英文。 |
| `.zh` class | 6 处（`market-card__sold-mark .zh`、`sl-card__stamp .zh`） | 装饰性中文印章。 |
| `lang="zh"` 属性 | 1 处（`Market.jsx:726`） | |
| `<html lang>` | `index.html:2` 固定 `en`；无人在运行时改 | 屏幕阅读器永远按英文读中文。 |

### 1.2 混用程度（含汉字的行数 / 文件总行数）

前端 `src/` 共 **976 行含汉字**。无 ESLint、无 TS；唯一前端测试是 `node --test src/lib/__tests__/enterSubmit.test.js`（`CLAUDE.md:72`）。

| 文件 | 汉字行 | 总行 | 现状 |
|---|---|---|---|
| `pages/TravelPlanner.jsx` | 151 | 1383 | 几乎全中文 |
| `pages/BaziCompat.jsx` | 79 | 559 | 中文（术语本身是中文） |
| `pages/Fx.jsx` | 73 | 737 | 全中文 |
| `pages/Bazi.jsx` | 71 | 499 | 中文 |
| `pages/Sublets.jsx` | 64 | 640 | 英文主 + zh 点缀 + 中文提示混用 |
| `pages/BillSplit.jsx` | 58 | 630 | 全中文 |
| `pages/Tasks.jsx` | 46 | 763 | 中文分类、英文壳 |
| `pages/Groups.jsx` | 32 | 316 | 全中文，含 `alert/confirm` |
| `pages/Market.jsx` | 31 | 3296 | 英文主，点缀 |
| `pages/Undercover.jsx` / `TruthOrDare.jsx` | 31 / 24 | | 中文 |
| `components/SettlementList.jsx` | 26 | 163 | 中文 |
| `pages/Mbti.jsx` | 24 | 279 | 已双语（局部） |
| `pages/Pet.jsx` | 20 | 268 | 混 |
| `components/TarotReading.jsx` | 19 | 229 | 英主中辅 |
| `pages/UserProfile.jsx` / `SystemManagement.jsx` | 18 / 18 | | 混 |
| `pages/Friends.jsx` | 14 | 2286 | 英文主；两个日期函数一个 `zh-CN` 一个 `en-US`（`Friends.jsx:63-86`） |
| `pages/Profile.jsx` | 11 | 894 | 英文壳 + 中文经验值卡（`:66-79`） |
| `App.jsx` | 7 | 560 | `SignUpPrompt` 全中文（`:470-489`），壳里唯一的中文 |
| `components/UpdatePrompt.jsx:92` | 2 | | 一行双语 |
| `components/PushPromptBanner.jsx:74-115` | 4 | | 中文；`PushToggle.jsx:190-195` 英文 |
| 纯英文（0 汉字） | `nav.js`、`Sidebar.jsx`、`Topbar.jsx`、`Layout.jsx`、`Modal.jsx`、`Login.jsx`、`Register.jsx`、`Hormemo.jsx`、`AdminUsers.jsx`、`MarketMeetups.jsx`、`Gomoku*.jsx`、`utils.js`、`api.js` | | 壳是英文的 |

### 1.3 后端用户可见文案

- `'error':` 字符串 **414 条**，其中含中文 **30 条**：`auth_controller.py` 5（留言墙 `:676-688`）、`market_controller.py` 10（转租 `:5659-5762`）、`fx_controller.py` 5、`tarot_controller.py` 7、`bazi*_controller.py` 各 1、`travel_controller.py` 1。其余英文。
- 已有的错误码先例：`code: 'LOGIN_REQUIRED'`（`api.js:45`），`error_kind: 'provider'` + `retryable`（`bazi_controller.py:1465`）。`api.js:52` 已把整个错误 body 带回调用方，所以加 `code` 字段前端零改动。
- 推送标题/正文服务端写死中文：`friends_controller.py:360-371`；`public/sw.js:39-40` 的兜底是英文。
- AI 输出语言：塔罗"跟随提问语言，无提问用中文"（`Service/ai/prompts/tarot.py:37,175`），八字固定中文（`prompts/bazi.py:46`）。
- 分享卡 HTML：`/t/<plan_id>` 输出 `lang="zh"` 中文标题（`app.py:200-213`），`/market/l/` 输出 `lang="en"`（`app.py:226`）。
- 日期/时区：`utils.js:14-30` 已集中 `Intl.DateTimeFormat`，固定 `en-US` + `America/Chicago`；但 `Friends.jsx:65`、`Groups.jsx:23-33`、`Fx.jsx:43` 各自用 `zh-CN`。货币：`Market.jsx:62` `money()` 为 `$` + `toFixed(2)`，`toFixed(2)` 全站 41 处，无 `Intl.NumberFormat`。

## 2. 方案比较：全局变量/函数 vs Context/Provider

| | 全局 `let lang` + `t(key)` | `LangProvider` + `useLang()` |
|---|---|---|
| 切换后重渲染 | 不会。必须自造订阅（事件总线 / `useSyncExternalStore`），等于手写一个 Provider | 自动，所有消费者随 Context 更新 |
| 与现有代码一致性 | 无先例 | `Theme / Auth / Notifications` 三个 Context 同在 `App.jsx` |
| 测试 | 简单（纯函数） | 组件测试需包 Provider；但字典与 `t` 仍是纯函数，可单测 |
| React 之外（`api.js`、`recent.js`、SW、`document.title`） | 天然可用 | 需要一个模块级镜像 |
| 风险 | 忘了订阅的组件不更新，正是"半切换"的来源 | 几乎没有 |

**推荐：Context 为主，模块镜像为辅。** 字典和 `translate(lang, key, vars)` 放在 `i18n/dict.js`（纯函数，可被 `node --test` 直接测）；`LangProvider` 持有 `lang` 并在 effect 里同步到 `i18n/store.js` 的 `getLang()`、`localStorage`、`<html lang>`、服务端设置。React 之外只读 `getLang()`，从不自行决定语言。

## 3. 语言状态与持久化

```
读取顺序（启动）：
  1. localStorage['archbay.lang']   ← 同步，首帧就正确，避免闪烁
  2. navigator.language 以 zh 开头 → 'zh'，否则 'en'   ← 仅在 1 为空时
  3. check-session 返回 user.lang 非空 → 覆盖 1/2，并回写 localStorage
写入（点击切换）：
  setLang(x) → localStorage 立刻写 → 已登录则 PATCH /api/auth/me/settings {lang:x}
  登录成功时：服务端 lang 为空则把本地值上传一次；非空则以服务端为准
```

- 服务端新增 `users.lang TEXT NOT NULL DEFAULT ''`，走 `market_db._migrate_columns`（`market_db.py:313`）追加式迁移；读写并入现有 `GET/PATCH /api/auth/me/settings`（`auth_controller.py:580-590`，前端 `Profile.jsx:226,420`）。
- 为什么一定要服务端设置：推送通知文案在服务端生成（`friends_controller.py:360`），没有用户语言就只能继续发中文；换设备/清缓存也要记得。
- 访客只有 localStorage。`localStorage` 读写一律 `try/catch`（隐私模式），与 `App.jsx:291,304` 做法一致。
- Provider 同时设置 `document.documentElement.lang`，并在 `data-lang` 上暴露给 CSS（如需按语言切字体栈）。

## 4. 字典与 `t()` API（无 TS，靠约定 + 测试）

目录：
```
frontend/src/i18n/
  en.js  zh.js        每语言一个嵌套对象，按模块分一级键：nav / shell / common / errors / market / friends / profile / groups / travel / bill / tarot / bazi / mbti / pet / games / fx / tasks
  dict.js             translate(lang, key, vars)、flatten、缺键策略；纯函数
  store.js            getLang() / subscribe()，Provider 写、非 React 代码读
  index.jsx           LangProvider、useLang()、LangSwitch
  __tests__/dict.test.js
```

API：
```js
const { t, lang, setLang, fmt } = useLang()
t('market.condition.new')                      // 'Brand new' / '全新'
t('profile.xpGap', { n: 120, level: '老村民' }) // '{n} XP to {level}' 插值
t('friends.requests', { count })               // 英文复数：键 requests_one / requests_other；中文只写 requests
fmt.date(iso, 'med') · fmt.time(iso) · fmt.money(n)   // 见 §6
```

- 键是点分字符串，`t()` 只接受**字面量**（禁止拼接），这样静态扫描能对账。
- 缺键策略：dev 渲染 `⟦key⟧` 并 `console.error`；prod 回退英文，再回退键名。测试里缺键直接失败（§8）。
- 类型：无 TS，用 `en.js` 作为"schema"，`zh.js` 必须键集合完全相等（测试保证）。如将来上 TS，`keyof typeof en` 即可得类型，结构不用改。
- 选项表统一为 `{ value, en, zh }` + `optLabel(opt, lang)`；后端返回的 `label/label_zh`（categories、tarot positions）由同一个 `pick(obj, lang, 'label')` 取。不要再出现 `label_en` 反向命名（`Market.jsx:35`）。

## 5. 服务端错误文案

- 规则：后端每条用户可见错误都带 `code`（`SCREAMING_SNAKE`），`error` 字段保留英文做兜底。新增一个后端 helper `err(code, status, **extra)`，先替换 `Login required / Forbidden / Not found / Invalid JSON data` 这类通用项，再按模块迁移。
- 前端：`errText(d)` = `d.code && has('errors.'+d.code) ? t('errors.'+d.code) : d.error`。`api.js` 不用改，它已把 body 原样带回（`api.js:52`）。
- 带参数的错误（`最多 {MAX_IMAGES} 张图片`，`market_controller.py:5711`）：后端同时返回 `params: {max: 8}`，前端 `t('errors.TOO_MANY_IMAGES', params)`。
- 不走 `Accept-Language` 服务端翻译的原因：会把字典劈成两份、两套测试，且 socket 推送不带请求头。
- 30 条中文错误在各自模块阶段改为 code；AI 的 `_CRASH`（`bazi_controller.py:1465`）保留 `retryable`，只加 code。
- 推送：`friends_controller.py:360-371` 改为按 `users.lang` 选文案；`sw.js:39-40` 的兜底改成双语一行"新消息 · New message"（SW 拿不到 React 状态，且兜底极少触发）。

## 6. 日期、货币、用户内容

- **日期**：`utils.js` 的五个格式化器改为按 `lang` 取 locale（`zh → 'zh-CN'`，`en → 'en-US'`），**时区不变** `America/Chicago`。`fmt` 挂在 `useLang()` 上，页面不再自己 `toLocaleDateString`。今天/昨天/Yesterday 进字典（`Friends.jsx:70-85`、`Groups.jsx:30-32` 现在各写一份）。`MeetupTimePicker.jsx:25`、`WeatherCard.jsx:269-287` 同样归并。
- **货币**：全站只有美元，Fx 页是换汇信息板。决定 `$12.00` 两种语言不变（`Intl.NumberFormat('zh-CN', {currency:'USD'})` 会输出 `US$12.00`，反而突兀）。`money()` 从 `Market.jsx:62` 提到 `utils.js`，41 处 `toFixed(2)` 逐步归并，不是本次阻塞项。
- **用户生成内容**（商品标题、聊天、群名、备忘、评价、留言墙、AI 解读正文）：**永不翻译**。只在它旁边的 UI 文案上切换。
- **服务端枚举/标签**：categories、tarot positions 已双语，前端按 `lang` 取；`xp_db.LEVELS` 补 `name_en`；MBTI 已有 `*_en`；宠物品种 `Pet.jsx:19` 已有 `zh/en`。
- **AI 输出语言**：建议把 `lang` 作为 payload 传进 `ai.run`，塔罗"无提问时默认用界面语言"，八字是否也放开（当前固定中文，`prompts/bazi.py:46`）是产品决定（§10 决策 6）。

## 7. 页面标题、meta、PWA、可访问性

- **标题**：新增 `usePageTitle(key)`，每页调用，写 `document.title = t(key) + ' · Arch Bay'`。`EnvRibbon.jsx:25` 现在直接覆盖 `document.title`，要改成只加 `[LOCAL]` 前缀，否则两者打架。
- **`<html lang>`**：Provider 维护；`index.html:2` 保持 `en` 作为首帧。
- **meta description / OG**：`index.html` 的静态英文保留（爬虫无用户语言）。`app.py:200-213` 的行程分享卡当前中文，可接受 `?lang=` 参数选文案，优先级低。
- **PWA**：`manifest.webmanifest` 的 `name/short_name` 是品牌 "Arch Bay"，两种语言相同，不做两份 manifest。字典随 JS bundle 打包，离线可用，不需要 SW 缓存字典。两种语言总量小，**不要**做按语言拆 chunk；字典超过 50 KB 再议。`UpdatePrompt.jsx:92` 已是双语一行，可改为 `t()`。
- **可访问性**：
  - 切换控件是一个 `role="group"` + 两个 `aria-pressed` 按钮，或 `fieldset/radio`。不要沿用 Mbti 的 `role='tablist'`（没有对应 tabpanel）。
  - 按钮可见文字各用自己的语言（`中文` / `English`），不随界面翻译；`aria-label` 写"切换到中文 / Switch to English"。
  - 切换后焦点留在控件上；`<html lang>` 更新即让读屏器换语音，不需额外 `aria-live`。
  - 现有大量硬编码 `aria-label` / `title`（`Sidebar.jsx:160-186`、`Topbar.jsx:24,54`、`TravelPlanner.jsx:247-256`）一并走 `t()`；lint 扫描要覆盖这两个属性。
  - 对比度：按 `AGENTS.md` 规则，涉及 UI 的阶段在 390 / 1440 渲染检查；中文落在 `Noto Serif SC`，字号不同于 Inter，按钮/徽章宽度要重验。

## 8. 测试与 lint（用 `node --test`，仓库没有 ESLint）

新增 `frontend/src/i18n/__tests__/dict.test.js`，四条断言：
1. **键集合相等**：`flatten(en)` 与 `flatten(zh)` 的键完全一致（多、少都失败）。
2. **值非空**，且同一键的 `{占位符}` 集合两边相同。
3. **调用对账**：正则扫描 `src/**/*.jsx|js` 中所有 `t('...')` 字面量，每个键必须存在于 `en`；同时拒绝 `t(` 后面不是字符串字面量的写法。
4. **汉字棘轮**：`scripts/i18n-budget.json` 记录每个文件允许含汉字的行数；测试逐文件计数，**只能降不能升**；`i18n/` 目录和白名单（品牌氛围行、八字术语常量如 `Bazi.jsx:22-23`、`index.css:3985` 的 `本/对`）除外。每个阶段结束把该文件预算改成 0。

`package.json` 加 `"test": "node --test src/**/__tests__/*.test.js"`；`.github/workflows/deploy.yml:38` 在 `npm run build` 前加 `npm test`，缺键即阻断部署。

## 9. 迁移分期（每期一个 PR，走 Sonnet 审查门）

| 期 | 范围（文件） | 退出标准 |
|---|---|---|
| **0 地基** | `i18n/*`、`App.jsx`（加 Provider）、`Topbar.jsx`（切换按钮，`roleOnly: 'horizon'`）、`utils.js`（`fmt`）、`market_db.py` 加列、`auth_controller.py` settings 读写、测试 + CI | 测试绿；按钮只有 Horizon 可见 |
| **1 壳/导航** | `nav.js`（`recent.js` 只存路径、渲染时查标签，天然兼容）、`Sidebar.jsx`、`Topbar.jsx`、`Layout.jsx`、`Modal.jsx`（`ConfirmDialog` 默认文案 `:136-141`）、`App.jsx` `SignUpPrompt`（`:470-489`）、`UpdatePrompt`、`PushPromptBanner`、`PushToggle`、`EnvRibbon`、`Login`、`Register`、`Home.jsx`、`index.html` | 壳在两种语言下完整；390/1440 截图 |
| **2 Market** | `Market.jsx`（`Label` → `t`，选项表统一）、`MarketWanted`、`MarketMeetups`、`Sublets`、`MarketRail`、`ReviewComposer`、`MeetupTimePicker`；后端 `market_controller.py` 10 条中文错误加 code；categories 按 lang 取 | 预算归 0 |
| **3 Friends** | `Friends.jsx`（合并两个日期函数）、`AddFriendButton`、`UserProfile`；`friends_controller.py:360-371` 推送按 `users.lang` | |
| **4 Profile/Settings** | `Profile.jsx`、`ZodiacPill`、`DailyCard`（在 Home/Profile 出现）、`xp_db.LEVELS` 加 `name_en`；管理页 `AdminUsers`、`SystemManagement` 是否纳入见决策 7 | |
| **5 Groups** | `Groups.jsx`、`Groups.css`、`MemberChips`；顺手把 `alert/confirm`（全站 22 处，10 个文件）换成 `ConfirmDialog`，这是 `CLAUDE.md` 既有规则 | |
| **6 Travel / Bill** | `TravelPlanner`（最重，151 行）、`TravelJournal`、`BillSplit`、`SettlementList`、`ExpenseForm`、`ExpensePie`、`ExpenseDateGroups`、`lib/expenseCategories.js`；`travel_controller` / `bill_controller` 错误加 code；`app.py:200` 分享卡 | |
| **7 AI 页** | `Tarot`、`TarotReading`、`TarotHistory`、`Bazi`、`BaziAsk`、`BaziCompat`、`ReadingChat`、`ReadingFeedback`、`Mbti`（**删掉页内 toggle 和局部 `t`，改用全局**）、`Pet`；`tarot_controller` 7 条中文错误；AI payload 带 `lang` | |
| **8 其余社区/游戏** | `Tasks`、`Fx`、`Feedback`、`Undercover`、`TruthOrDare`、`Gomoku*`、`WeatherCard/Chart`、`Hormemo` | 预算文件全 0 |
| **9 放开** | `Topbar` 去掉 `roleOnly`；`PRODUCT.md`、`Doc/todo.md`、`CLAUDE.md` 更新语言规则 | 对所有人可见 |

半迁移防线：(a) 按钮灰度到期 9；(b) 棘轮测试禁止回退；(c) 每期 PR 只减不增预算；(d) 同一字符串只允许一种机制——`Label`、`.label-zh`、`label_zh`、Mbti 局部 `t` 在各自阶段退役，不与 `t()` 并存。

## 10. `Label en/zh` 复用审计

- `Market.jsx:65 Label` 的语义是"英文 + 中文小字"，这是旧规则的产物。切换上线后它没有存在理由：中文模式下再附英文小字是对称的噪音，英文模式下附中文又回到旧样子。**结论：`Label` 和 16 处 `.label-zh` 在各自阶段改为 `t()`，不改造成"按 lang 选一个"的壳**，否则留下第三种机制。
- 例外保留 `.label-zh` 样式：Home 的 `常用功能 — 一键直达`（`Home.jsx:54`，氛围），塔罗牌名 `The Star 星星`（`Doc/todo.md:86` 明文），`.zh` 印章（`market-card__sold-mark`、`sl-card__stamp`）。这些进棘轮白名单。
- `Mbti.jsx` 的 `t(lang, zh, en)` 三参形态不要推广：文案散在 JSX 里，无法对账。
- 后端 `label/label_zh` 形态保留并推广到 `xp_db.LEVELS`，前端用一个 `pick()`。

## 11. 需要 Horizon 确认的决定

1. **推翻既有产品规则**：`PRODUCT.md:156-158`、`:184` 和 `Doc/todo.md:138-148` 写明"英文界面、中文点缀、不做全量双语"。本设计是全量双语。请书面确认改规则，我才更新这三处。
2. **默认语言**：新访客 / 无设置时用浏览器语言（Mbti 先例）还是固定英文（现规则）。建议浏览器语言，兜底英文。
3. **点缀是否保留**：中文模式下英文小字不出现、英文模式下中文小字不出现，只留 §10 白名单。建议是。
4. **服务端存语言**（`users.lang` 新列）。不存则推送只能继续中文。建议存。
5. **错误文案走 code 映射**（建议）还是 `Accept-Language` 服务端翻译。
6. **AI 解读语言**：塔罗无提问时跟界面语言；八字是否也跟界面语言（现固定中文）。
7. **管理页**（`AdminUsers`、`SystemManagement`）是否纳入，还是保持英文。建议纳入但排最后。
8. **货币**：两种语言都显示 `$12.00`。建议是。
9. **灰度方式**：按钮 `roleOnly: 'horizon'` 直到第 9 期；期间其他成员看到的页面与今天一样。可接受否。
10. **PWA 名称**：`Arch Bay` 两语相同，不做双 manifest。
11. **分期顺序**：§9 的 0→9 顺序，尤其 Tasks/Fx 放到第 8 期（任务书没点名它们）。
