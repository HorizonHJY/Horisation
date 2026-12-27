# iOS 上架（Phase 1）— 现状与后续

分支 `feat/ios-pr4`，基于 main `0104b98`（1.1.07）。计划原文见同目录 `ios-plan-review.md`，决定见 `decisions.md`，条款草稿见 `terms-draft.md`。

## PR1–PR3 已经做了什么

| PR | 提交（合并） | 发布 | 内容 |
|---|---|---|---|
| PR1 | `8b2c06c` + `43831aa`（合并 `8f8d8b5`） | 1.0.53（12-17） | 30 天滑动会话 + 持久 cookie（`SESSION_TTL_DAYS`）；`frontend/src/lib/platform.js` 的 `isNativeApp()` 平台开关（App 内隐藏 Admin 菜单/路由与 web-push UI/Service Worker）。审查后补：停用账号、管理员重置密码时撤销已发会话；TTL 启动校验；`test:platform` 并入 `test:gates` |
| PR2 | `cbe612f`（合并 `f872d3d`） | 1.0.59（12-18） | schema：`user` 加 `deleted_at`、`terms_accepted_at`、`ai_consent_at`、`suspended_until`；新增 `moderation_db.py`（`reports`、`blocks`、`hidden_content` 等表） |
| PR3 | `0ef286d` + `d5fff51` + `539d6a6`（合并 `04d2cb1`） | 1.0.63 / 1.0.64（12-19） | 审核后端：`/api/moderation`（reports、admin reports、blocks）；`Service/visibility.py` 排除集；`Service/content_filter.py` + `Backend/data/banned_words.txt`；各读写面上的拉黑/隐藏过滤；含 1.0.64 的 CI 修复 |

## PR4–PR7 按这个顺序做（计划 §3.9）

4. **PR4** — 3.4 前端：ReportMenu、聊天被拉黑状态、Profile 拉黑列表、Admin 举报处理页（需 390/1440 截图）
5. **PR5** — 3.3 注销账号：tombstone + purge、`DELETE /api/auth/account`、Profile UI、测试
6. **PR6** — 3.5 使用条款/隐私政策页、注册同意、老用户重新同意、AI 首次使用同意（需 Horizon 签文案，可与 PR4–5 并行）
7. **PR7** — 3.7 审核账号种子脚本、`Doc/` 更新、发版

之后是 Phase 2：Capacitor 外壳（`ios/` 工程、Xcode、隐私清单、推送等，见计划 §4）。

## 和计划不一样的地方

- 计划说 Phase 1 一次发 1.0.53；实际拆成三次：1.0.53（PR1）、1.0.59（PR2）、1.0.63 + 1.0.64（PR3）。
- PR1 的评审由 Opus 5 做（Horizon 当时授权替代 Fable 门禁），不是计划里写的 Fable 5.1；评审发现「停用账号的滑动会话未撤销」P1，已在 `43831aa` 修复。
- PR1 顺带加了 `SESSION_TTL_DAYS` 启动校验、把 `test:platform` 并进门禁；PR3 多合入两个修复提交（`d5fff51`、`539d6a6`，报价/Meetup 的先写后拦和词表重试）。
- PR4–PR7 尚未开工；计划里的 3.5 Terms/Privacy 页面、`Doc/GLOSSARY.md`、`Doc/decisions/` 都还不存在。

## 等 Horizon

- Apple Developer 账号（D7 个人账号）—— 未注册
- Bundle ID 待确认（计划建议 `com.horizonyhj.archbay`）
- App 显示名称 —— 未定
- `support@horizonyhj.com` 邮箱 —— 未建（目前域名没有 MX 记录）
- Xcode 未安装（本机只有 CommandLineTools）
- 条款/隐私文案签字（PR6 合并前必须）
