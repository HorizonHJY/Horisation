# 设置合成一页：验证记录（2026-12-27）

图片不在仓库里，直接发给 Horizon。浏览器检查用容器里的 Chromium 和模拟接口。

| 检查 | 结果 |
|---|---|
| `npm test` | 410 项通过，i18n 检查干净 |
| 构建 | 通过 |
| `platform-smoke` | 4/4：点头像进设置，再从「管理」进两个管理页，侧边栏亮「设置」；App 壳里没有「管理」；退出登录回到登录页 |
| `route-smoke` | 84/84，1 个没有样例的路由跳过 |
| `glass-dock-check` | 257 项通过 |
| `holiday-ui-check` | 38/38（原来点头像下拉的一步改成点头像进设置） |
| `page-shell-check`（`STRICT=1 DATA=1`，中英文，390 和 1440） | 通过 |
| `version-settings-check` / `activity-card-check` | 16/16，4/4 |
| `interaction-smoke` | 24/28；没过的是市场出价 4 项，main 上同样没过 |
| 390／1440 截图 | 改前改后，浅色和深色，都看过 |

没验证的：真 iPhone 和 Safari；`nav-profile-check` 要连带测试账号的后端，没有跑；线上站点。
