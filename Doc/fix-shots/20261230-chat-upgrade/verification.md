# 聊天升级：验证记录

日期：2026-12-30。截图发给 Horizon 看，不进仓库。计划见 `Doc/plans/2026-12-30-chat-upgrade.md`。

## 自动检查

| 项目 | 结果 |
| --- | --- |
| 后端全量（Linux，空库） | 2258 通过，0 失败 |
| 其中 `tests/test_chat_actions.py`（新） | 20 项：引用、反应、撤回、别人的消息撤不了、屏蔽和被隐藏的消息、未读、推送、旧库迁移 |
| 前端 `npm test` | 437 通过，0 失败；i18n 检查干净，预算未改 |
| `npm run build` | 通过 |
| `chat-actions-check.mjs`（新，Chromium 和 WebKit） | 在 PR 的 Chat check 里跑，结果见 PR |

## 没有验证到的

- 没有在真 iPhone 上看过。WebKit 里的长按是脚本发出的触摸事件，不是手指。
- 没有用线上数据库的副本试过迁移，只用测试造的旧库。迁移只加列和新表，旧版本代码在新库上照常运行。
- 没有发过真的推送。
