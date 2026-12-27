# 搜索框和切换条统一：验证记录（2026-12-27）

取舍见 `Doc/plans/2026-12-27-unify-search-switch.md`。图片不在仓库里，直接发给 Horizon。

| 检查 | 结果 |
|---|---|
| `npm test` | 410 项通过，i18n 检查干净 |
| 构建 | 通过 |
| 后端全量 `pytest tests` | 2180 项通过，其中 2 项是新加的（`%`、`_` 按普通字符找） |
| 浏览器检查（Chromium，模拟接口） | 通过：任务、分账成员、选好友、图片裁剪、平台、页面外框、农场玩法、路由、群组邀请、社区和主页的中英文；设置页版本第一次没过，单独再跑 16/16 通过 |
| 和 main 一样没过的 | `glass-dock-check` 1 项（对比度，main 上 4 项没过）；`bill-groups-check` 的「展开全部」按钮高 40px；`interaction-smoke` 的市场出价 4 项；`desktop-polish-check` 的 MBTI 一段 |
| 390／1440 截图 | 改到的每一页，中文浅色两种宽度，另有手机深色和英文 |

没验证的：真 iPhone 和 Safari；`travel-guides-check`、`filter-ux-check`、`nav-profile-check` 要连带测试账号的后端，没有跑（前两个里的选择器已跟着改）；线上站点。
