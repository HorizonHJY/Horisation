# 线上五子棋对所有登录账号开放

日期：2026-12-25 · 分支 `feat/gomoku-open-to-all`（从 `origin/main` `0fe9d87` 起）

| # | 要求 | 预期结果 | 怎么验 |
|---|---|---|---|
| R1 | 所有登录账号都能玩，不分角色 | `user`、`vip` 在菜单和手机切换条里看到入口，点进去是大厅 | 真实浏览器，390 / 1440 |
| R2 | 普通账号能下完一盘 | `user` 对 `vip`，从建房到五连结算 | `frontend/tests/gomoku-live-check.mjs` |
| R3 | 没登录的访客仍要先登录 | 菜单里没有入口；直接打开网址跳到登录页 | 真实浏览器 + `navDock.test.js` |

改法：删掉 `features.js` 的 `onlineGomoku`、路由的 `FeatureRoute`、`nav.js` 的 `feature`，不把所有角色列进去。
后端本来就只查登录，不改；没有接口、表或依赖的改动。

连带影响：`user`、`vip` 的手机底部切换条在「聚会小游戏」里从 2 个变成 3 个。
