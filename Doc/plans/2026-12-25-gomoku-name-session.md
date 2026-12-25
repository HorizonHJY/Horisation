# 五子棋：房间名过滤、停用账号立即失效

日期：2026-12-25 · 分支 `fix/gomoku-name-filter-session`（从 `origin/main` `0fe9d87` 起，PR #70 当时还没合并）

| # | 要求 | 预期结果 | 怎么验 |
|---|---|---|---|
| R1 | 房间名走共用的内容过滤 | 命中词表时不建房间，提示「此内容已被屏蔽。」，输入框内容保留，原来的座位不受影响；空名字不过滤 | `tests/test_gomoku_online.py` + 真实浏览器 390 / 1440 |
| R2 | 停用后已连着的连接不能再玩 | 每个五子棋事件都重新检查登录，不通过就答 `INVALID_SESSION`，棋局不变 | 同上，用管理员接口真停用账号 |
| R3 | 对手不会一直干等 | 被拒绝的连接同时让出房间，按「离开」处理：棋局暂停，2 分钟不回来判负 | 同上 |

改法：只改 `Backend/Controller/game_controller.py`。登录检查照 `friends_socket.on_chat_send` 用 `user_manager.validate_session`。
没有接口、表、依赖或前端改动；两个错误码的中英文文案都是现成的。

Horizon 已定不做：拉黑不影响游戏；事件频率不加限制；每人同时一个房间保持现状。
