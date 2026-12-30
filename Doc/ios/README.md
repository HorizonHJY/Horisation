# iOS 上架（Phase 1）— 现状与后续

分支 `feat/ios-pr4`，基于 main `0104b98`（1.1.07）。计划原文见同目录 `ios-plan-review.md`，决定见 `decisions.md`，条款草稿见 `terms-draft.md`。

## PR1–PR3 已经做了什么

| PR | 提交（合并） | 发布 | 内容 |
|---|---|---|---|
| PR1 | `8b2c06c` + `43831aa`（合并 `8f8d8b5`） | 1.0.53（12-17） | 30 天滑动会话 + 持久 cookie（`SESSION_TTL_DAYS`）；`frontend/src/lib/platform.js` 的 `isNativeApp()` 平台开关（App 内隐藏 Admin 菜单/路由与 web-push UI/Service Worker）。审查后补：停用账号、管理员重置密码时撤销已发会话；TTL 启动校验；`test:platform` 并入 `test:gates` |
| PR2 | `cbe612f`（合并 `f872d3d`） | 1.0.59（12-18） | schema：`user` 加 `deleted_at`、`terms_accepted_at`、`ai_consent_at`、`suspended_until`；新增 `moderation_db.py`（`reports`、`blocks`、`hidden_content` 等表） |
| PR3 | `0ef286d` + `d5fff51` + `539d6a6`（合并 `04d2cb1`） | 1.0.63 / 1.0.64（12-19） | 审核后端：`/api/moderation`（reports、admin reports、blocks）；`Service/visibility.py` 排除集；`Service/content_filter.py` + `Backend/data/banned_words.txt`；各读写面上的拉黑/隐藏过滤；含 1.0.64 的 CI 修复 |

## PR4–PR7 按这个顺序做（计划 §3.9）

4. **PR4** — 3.4 前端：ReportMenu、聊天被拉黑状态、Profile 拉黑列表、Admin 举报处理页（需 390/1440 截图）。**界面已做（2026-12-29，和外壳在同一个 PR）**：入口在商品详情、求购、任务、租房详情、留言板、个人主页、主页留言、评价、私聊和群聊；检查脚本 `frontend/tests/moderation-live-check.mjs`。
5. **PR5** — 3.3 注销账号：tombstone + purge、`DELETE /api/auth/account`、Profile UI、测试。**已做（2026-12-29）**：`Backend/Service/account_purge.py`、`DELETE /api/auth/account`、设置 → 账号 里的注销卡片；每张表的去留写在该文件的 `PURGE` / `KEEP` 里。和计划不同的三处：整次清理是一个事务（不是每个模块各一个）；账单里的那一行保留但解除和账号的关联（删掉会让别人的账对不上）；换汇帖和发布的攻略按「自己发布的内容」删除。
6. **PR6** — 3.5 使用条款/隐私政策页、注册同意、老用户重新同意、AI 首次使用同意（需 Horizon 签文案，可与 PR4–5 并行） **已做（2026-12-29），文案仍是草稿**：正文在 `frontend/src/i18n/legal.zh.js` / `legal.en.js`（没有用 markdown：项目里没有渲染库，中文也只能放在 `i18n/` 下）；`/terms`、`/privacy`、注册勾选、`ConsentGate`、`AiConsent`、`PUT /api/auth/accept-terms`、`PUT /api/auth/ai-consent`、`@ai_consent_required`。和计划不同：AI 同意由 `api.js` 统一处理（收到 428 就问，同意后重发），页面不用各自接；每日一牌不拦（只发送牌面，没有成员输入的内容）；自动填写商品也拦（会发送照片）；同意弹窗只在前端拦，服务器没有按 `needs_terms` 拒绝请求。上线前要 Horizon 定的：正文、`support@horizonyhj.com` 邮箱、是否写适用法律、备份保留多久。
7. **PR7** — 3.7 审核账号种子脚本、`Doc/` 更新、发版 **脚本已做（2026-12-29）**：`scripts/seed_review_account.py`，用法在 `Doc/server.md`「App Store 审核账号」。和计划不同：邀请码没有「单次使用」和标签这两个字段，所以是一个一年有效的普通邀请码，审核后手动删除；照片用的是网站自带的两张游戏图。还没有在服务器上运行过。

## Phase 2 外壳（2026-12-28 提前做了，为了能上机测试）

Horizon 12-28 要求先把能装到 iPad / Mac mini 上的版本做出来，所以外壳排到了 PR4–PR7 前面。它在 [`ios-app/`](../../ios-app/README.md)，安装和测试步骤也在那份 README 里。

- Capacitor 9（当时的最新主版本），Swift Package，不用 CocoaPods；最低 iOS 16。
- 直接加载 `https://horizonyhj.com`；打不开时显示包里的离线页。
- 有：图标和启动图、相机 / 相册权限说明、隐私清单、`ITSAppUsesNonExemptEncryption = NO`、状态栏文字跟随站内深浅色。
- 和计划 §4、§5 不一样的地方：
  - 目录是 `ios-app/`（自带 `package.json`），不在仓库根目录，网站的依赖里没有 Capacitor。
  - 没装 `@capacitor/keyboard`：不装时 WKWebView 的键盘行为和主屏幕 PWA 一样，聊天页现有的 `visualViewport` 处理是按那个行为调好的。真机上有问题再加。
  - 没装 `@capacitor/app`：Socket.IO 回到前台会自己重连，重连后前端会重新拉未读。
  - 状态栏用 Capacitor 内置的 SystemBars，没装 `@capacitor/status-bar`。
- 还没做：原生推送、签名打包和 TestFlight 上传的 CI、通用链接。都要等开发者账号。
- **外壳不等于可以提交审核**：提交前还要 Horizon 确认条款正文，并在服务器上运行一次审核账号脚本。

## 和计划不一样的地方

- 计划说 Phase 1 一次发 1.0.53；实际拆成三次：1.0.53（PR1）、1.0.59（PR2）、1.0.63 + 1.0.64（PR3）。
- PR1 的评审由 Opus 5 做（Horizon 当时授权替代 Fable 门禁），不是计划里写的 Fable 5.1；评审发现「停用账号的滑动会话未撤销」P1，已在 `43831aa` 修复。
- PR1 顺带加了 `SESSION_TTL_DAYS` 启动校验、把 `test:platform` 并进门禁；PR3 多合入两个修复提交（`d5fff51`、`539d6a6`，报价/Meetup 的先写后拦和词表重试）。
- PR4 的界面、PR5、PR6、PR7 的脚本已做（PR6 的文案待确认）；计划里的 3.5 Terms/Privacy 页面、`Doc/GLOSSARY.md`、`Doc/decisions/` 都还不存在。

## 等 Horizon

- Apple Developer 账号（D7 个人账号）—— 未注册
- Bundle ID 待确认（外壳里先用了计划建议的 `com.horizonyhj.archbay`）
- App 显示名称 —— 未定（外壳里先用了 `Arch Bay`）
- `support@horizonyhj.com` 邮箱 —— 未建（目前域名没有 MX 记录）
- Xcode 未安装（本机只有 CommandLineTools）
- 条款/隐私文案签字（PR6 合并前必须）
