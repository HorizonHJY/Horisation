# 农场：一键采收、解锁说明、行情走势（2026-12-24）

分支 `feat/farm-harvest-all-prices`，叠在 `feat/farm-scene-art`（PR #44）上。状态：本地／未发布。

## 需求、预期结果、怎么验证

| 需求 | 预期结果 | 怎么验证 |
|---|---|---|
| A 一键采收 | 「我的农场」有成熟的地时出现「一键采收 (N)」，按一次全收；放不下的地原样留着并说明原因；果实不多不少，经验当天只加一次；好友农场没有这个按钮 | `tests/test_farm_harvest_all.py`（含线程并发）；`farm-gameplay-check.mjs`：按钮数量、连点只发一次、摘要、焦点、田地位置不动 |
| B 解锁说明 | 每件商品写清：要多少金币或哪一级、你现在有多少、还差多少；不能按的按钮旁边有原因；「怎么得经验」列出全部来源、上限和等级表 | `tests/test_farm_shop_unlocks.py`；`farmShop.test.js`；浏览器逐个核对中英文案 |
| C 行情走势 | 点作物行展开折线图，可切近 1 周／近 1 月；有今日、最低、最高、涨跌、表格；没有未来的价格 | `tests/test_farm_price_history.py`；`farmPrices.test.js`；浏览器核对数值、日期标签不重叠、键盘和触屏 |

## 复用盘点

- 复用：单块收获的入仓、清地、榴莲换茬逻辑（抽成 `farm_db._collect`，单收和批量共用）；`_daily_xp`；`daily_prices(day)`；`xp_db.level_for`、`RULES`、`LEVELS`；前端 `plotState`、页面唯一的 `act()`、`HarvestFlight`、`farm-sell-all` 按钮、`.farm-row`、`.farm-badge`、`Modal`、`errText`、`fmt`、现有颜色变量。
- 新增：`lib/farmHarvest.js`、`lib/farmShop.js`、`lib/farmPrices.js`（纯函数）；`HarvestAll`、`XpGuide`、`PriceHistory` 组件；`FarmPlay.css`。
- 删除：文案键 `farm.levelUnlock`（没有地方再用）。没有归档。
- 没有用 Plotly：一条线、7 或 30 个整数，内联 SVG 够用，不用为农场加载整个图表库。

## 接口契约

### `POST /api/farm/harvest_all`

登录 + 封闭测试门（同 `/harvest`），算一次写入限流。请求体忽略，哪些地成熟由服务端定。成功返回 `/me` 的全部字段，再加：

```json
{
  "ok": true,
  "harvested": [{"slot": 0, "crop": "carrot", "gained": 10}, {"slot": 2, "crop": "strawberry", "gained": 8}],
  "skipped": [{"slot": 3, "code": "WAREHOUSE_FULL"}],
  "gained": 18,
  "farm_xp_awarded": true,
  "xp_delta": 5
}
```

| 状态 | code | 何时 |
|---|---|---|
| 400 | `NOTHING_RIPE` | 没有成熟的地。单块收获对空地和未成熟也是 400，保持一致；按钮只在 N ≥ 1 时出现，正常点不到 |
| 409 | `WAREHOUSE_FULL`（`space`） | 有成熟的地，但一块都放不下；与单收相同，不加经验 |
| 429 | 现有限流 | 同其他写接口 |

`WAREHOUSE_FULL` 在界面上写成「放不下：仓库还剩 N 格」，N 为 0 时才写「仓库已满」。

仓库规则：按地块顺序，一块地要么全收要么不动；前面放不下，后面更小的仍可能放得下。榴莲一次只收一茬。其他任何错误整批回滚。

### `GET /api/farm/prices/history?crop=<slug>&days=7|30`

`days` 默认 7。从旧到新，最后一天是服务端的芝加哥今天。

```json
{"ok": true, "crop": "grape", "days": 7, "today": "2026-12-24",
 "points": [{"day": "2026-12-18", "price": 17}, {"day": "2026-12-24", "price": 17}]}
```

错误：400 `UNKNOWN_CROP`、400 `BAD_RANGE`。从库里最早有价格的一天开始，所以可能少于 `days` 个点，图下会写明起始日期。存过的价格优先；之后没人打开农场的那天没有存，用写入时的同一个纯函数补算，不写库。

### `GET /api/farm/shop`（只加字段）

```json
{"progress": {"xp": 240, "level": 2, "level_name": "老村民", "level_name_en": "Villager", "next_xp": 450},
 "levels": [{"level": 1, "name": "新村民", "name_en": "New Villager", "xp": 0}],
 "xp_sources": [{"kind": "listing", "xp": 10, "per_day": 3},
                {"kind": "review_recv", "xp": 10, "per_day": null, "by_rating": {"5": 10, "4": 5, "3": 2}}]}
```

示例省略了部分字段和行。数字都来自 `xp_db` 的规则表，前端不写死。

## 数据库影响

没有新表、新列、新索引，没有迁移。`harvest_all` 写入的表和单收相同，在一个 `BEGIN IMMEDIATE` 里。价格历史是两条 SELECT（最早一天、区间），都走 `(day, crop)` 主键。`GET /prices` 改为先读存过的价格，仍不写库。

## 已知边界

- 存价和补算一致，前提是作物基价、顺序和浮动范围没改过（自 2026-12-19 建表以来没改）。以后改了，补算的空缺日会按新数字算，存过的不变。
- 经验来源里有养猫两项，猫和农场现在都只对 horizon 开放。农场先开放时要重看这张表。
