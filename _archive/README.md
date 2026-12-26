# _archive

被新实现替代的旧代码放这里。**不进构建、不打包、不参与 lint。**

规则：
- 只放「已被替代」的代码，不放临时文件、备份文件、截图。
- 每次归档在下面记一行：日期 / 旧文件 / 替代者 / 一句话原因。
- 归档后不再维护；需要时从这里取回参考。

## 记录

- 2026-12-07 / `frontend/tests/export-png.mjs` / `frontend/tests/export-server-check.mjs` / 导出图改为后端 Pillow 生成（`GET /api/market/export-card.png`），浏览器端 html2canvas 路径及其测试废弃。
- 2026-12-23 / `frontend/src/components/farm/PlantSheet.jsx` / `frontend/src/components/farm/PlotMenu.jsx` / 空地改为在地块上弹环形菜单选种，占满屏的种植弹窗不再使用。
- 2026-12-24 / `Backend/Service/mbti/questions.py`（二选一题库 20／60 题）→ `_archive/backend-mbti/questions_two_choice.py` / 同名文件改为五级量表题库（IPIP 公有领域题目） / 旧结果存的是票数，读取时不需要旧题库，仅留作参考。
- 2026-12-24 / `frontend/src/components/farm/FarmScene.jsx` 里的 `Props`、`Bale`（稻草人、草垛、水井、水壶）→ `_archive/frontend-components/FarmSceneProps.jsx` / 无替代，场景下方两角改放会走动的小动物 / Horizon 说稻草人和水井不要了，画法留作参考。
- 2026-12-25 / `frontend/src/components/farm/PlotCard.jsx` → `_archive/frontend-components/PlotCard.jsx` / `PlotGrid.jsx` + `LandPlot.jsx`（`visitor`） / 好友农场改成和自己的农场同一种画法，文字卡片和每块地的偷菜按钮不再使用。
