# 农场做得像游戏：生长阶段动画 + 环形菜单（2026-12-23）

## 需求确认

Horizon 2026-12-23 给出计划和一条补充。只改「我的农场」；商店、仓库、价格、日志的功能和布局不动，只换新的作物图。数值、价格、生长时间一律不改。

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 点任意地块弹出环形菜单 | 上半圈种子，7 点铲子，6 点关闭，5 点手；空地选种子就种，生长中只能铲，成熟用手收 | `frontend/tests/farm-ui-check.mjs`：每个状态下的按钮与请求体 |
| R2 | 菜单不重叠、不出屏 | 按钮 52px，间隔 ≥6px；≤7 颗一圈，更多分内外两圈；窄屏先缩半径，再改成横向滚动 | `radialMenu.test.js`（1／7／8／12 颗 × 360／390）；浏览器里量每个按钮的位置（320／360／390／1440） |
| R3 | 状态决定按钮 | 空地：种子可用，铲和手灰；生长：12 点只有化肥，铲可用；成熟：手可用并强调；确认中：只有关闭 | `farm.test.js` 的 `menuModel`；浏览器检查 |
| R4 | 灰掉的按钮点了有解释、不发请求 | 金币不够说差多少并给「去仓库卖」；到上限说上限 | 浏览器检查：请求数不变、提示文字、按钮跳到仓库 |
| R5 | 铲子两次确认 | 第一次提示「再点一次铲掉，种子钱不退」，3 秒后还原；榴莲提示整棵树 | 浏览器检查：3 秒还原；请求体 `{slot, crop_seq}` |
| R6 | 生长阶段 | 普通作物三段（幼苗 0%／成长 30%／成熟 100%），做成配置；成熟只认服务器；本地倒计时到零显示「正在确认」 | `farm.test.js` 的 `growthInfo`：刚种、30%、快熟、已熟、施肥后、第一颗 60 秒胡萝卜、榴莲各周期 |
| R7 | 作物重画 | 12 种作物三个阶段各有样子，40px 也认得出；地块画成真的地，没有白卡片 | `/dev/farm-preview` 总览图（浅色、深色） |
| R8 | 平时不显示文字 | 地块上没有字和倒计时；悬停或点开才显示作物、阶段、到下一阶段和到成熟的时间 | 浏览器检查：地块无可见文字，`aria-label` 完整 |
| R9 | 动画 | 幼苗摆动、成长随风、成熟弹跳发光；跨阶段弹一下；菜单 150ms 扇开；后台暂停；减少动态时全部静止 | 浏览器检查：减少动态下无运行中的动画 |
| R10 | 后端只加铲除 | `POST /api/farm/uproot {slot, crop_seq}`：只对生长中，不退钱、不给产量和经验、不记账 | `tests/test_farm_uproot.py` |
| S1 | 收获飞向仓库 | 果实飞到「仓库」页签，显示「+N 作物名」，仓库数字跳一下 | 浏览器检查 + 录屏 |
| S2 | 收获后菜单不关 | 直接变成空地的种子圈，上次种的那颗轻微高亮，位置不变 | 浏览器检查 |
| S3 | 仓库满、金币不够 | 「仓库满了」+「去卖」；差多少金币 +「去仓库卖」 | 浏览器检查 |
| S4 | 快枯萎 | 枯萎前 12 小时叶子耷拉，详情写还剩多久 | `farm.test.js`；浏览器检查 |
| S5 | 没买的地 | 画成长草的荒地，点了去商店对应项 | 浏览器检查 |
| S6 | 解锁、升级 | 一次短庆祝，不挡操作 | 浏览器检查 |
| S7 | 被偷 | 回到农场时那块地上冒「某某拿走了 1 个」，只提示新的 | `stolenBubbles` 单测；浏览器检查 |
| S8 | 天色 | 白天／黄昏／夜晚，文字对比度都过 4.5:1 | 浏览器检查逐个文字节点量对比度 |
| S9 | 音效 | 种、收、铲、卖各一个极短合成音，无音频文件，点击后才发声；页面上有静音按钮，默认开，本地保存 | `farmSound.test.js`；浏览器检查按钮与本地存储 |
| S10 | 按下即有反馈 | 等服务器时地块显示进行中；失败还原并说明；不先显示成功再撤回 | 浏览器检查：失败的种植、被拒的收获 |

不做：浇水、一键收获、四五个阶段的植物、种子库存、开放封闭测试、其他页面、任何数值。版本号和 PDF 由另一个会话处理。

## 复用审计

- 弹层：复用 `components/Modal.jsx`（焦点陷阱、Escape、滚动锁、焦点归还），不另写。
- 写操作：复用 `Farm.jsx` 的 `act()`，种、收、施肥、铲除走同一条路，防重复提交只有一处。
- 特效：在 `FarmEffects.jsx` 上加 `HarvestFlight` 和 `Celebration`，`WalletCoins` 不动。
- 被偷提示：读现有 `/api/farm/log`，不加接口、不加表。
- 天色：沿用 `lib/farm.js` 的芝加哥时钟，加一个只管显示的黄昏段。
- 文案：`t()` + `en.js`／`zh.js`，`scripts/i18n-budget.json` 不加条目。
- 浏览器检查：在原 `frontend/tests/farm-ui-check.mjs` 上改，不另起一份。

## 文件计划

| 文件 | 动作 |
|---|---|
| `Backend/Controller/farm_db.py`、`farm_controller.py` | 加 `uproot` |
| `tests/test_farm_uproot.py` | 新增 |
| `frontend/src/lib/farm.js` | 加 `growthInfo`、`menuModel`、`plotDetails`、`stolenBubbles`、`skyPhase` 等纯函数；删 `dayPhase` |
| `frontend/src/lib/radialMenu.js` | 新增：角度与摆放的纯函数 |
| `frontend/src/lib/farmSound.js` | 新增：Web Audio 合成音 |
| `frontend/src/components/farm/PlotMenu.jsx`、`LandPlot.jsx` | 新增 |
| `frontend/src/components/farm/CropArt.jsx` | 重画 |
| `frontend/src/components/farm/PlotGrid.jsx`、`PlotCard.jsx`、`FarmScene.jsx`、`FarmEffects.jsx`、`ShopPanel.jsx` | 改 |
| `frontend/src/pages/Farm.jsx`、`Farm.css` | 改 |
| `frontend/src/components/farm/PlantSheet.jsx` | 删除，副本归档到 `_archive/frontend-components/` |
| `frontend/src/pages/dev/FarmPreview.jsx` | 新增，仅开发环境路由 `/dev/farm-preview` |

## 流程

实现和评审分开：评审在独立上下文里做，不是作者。提 PR，不合并、不推 main。评审过后把截图和录屏交给 Horizon，他点头才上线。证据在 `Doc/fix-shots/20261223-farm-radial-menu/`。
