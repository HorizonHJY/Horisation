# 2026-12-25 — 好去处升级

来源：Horizon 的七条要求。

## 要求

1. 地址点了直接打开地图，和旅行计划一样。
2. 去掉外部链接。
3. 价位改成人均多少美元。
4. 星级评分；餐厅拆成价格、味道、分量。
5. 去掉手动排序；总分由三项加权算出，高的在前。
6. 餐厅最多 3 道推荐菜。
7. 权限不变：只有 `horizon` 角色能写。

不做：其他用户打卡、定位评分。标题、副标题、摘要、正文不动。

## 做法

- `places` 加 `price_per_person`、`rating_value`、`rating_taste`、`rating_portion`、`top_dishes`；`link_url`、`price_level`、`sort_order` 停用但保留数据。
- 权重只在 `places_db.RATING_WEIGHTS`，随接口发给表单做预览；保存后的总分以后端为准。
- 三项都没填时沿用旧 `rating`。餐厅的 `rating` 不能再写：旧页面发来也会被忽略。
- 从餐厅改成别的分类时，清掉餐厅专用的栏目。步道的单项评分不会变成餐厅总分；餐厅的旧总评会留下，当作新分类的评分。

## 接口

```
PUT /api/places/<id>
{"price_per_person": 25, "rating_value": 4, "rating_taste": 5, "rating_portion": null, "top_dishes": ["Soup dumplings"]}
200 {"ok": true, "place": {…, "score": 4.666666666666667}}
```

校验失败是 `BAD_PLACE` 400。字段说明见 `Doc/places.md`。

## 验证

`tests/test_places.py`（校验、加权、排序、旧表迁移）、`npm test`、`frontend/tests/places-ui-check.mjs`（390/1440、中英、深浅色）。

## 上线和回退

1. 上线前，在 EC2 上用 SQLite 备份接口给 `_data/market.db` 做一份带日期的备份。
2. 在这份备份的副本上跑一遍迁移，比较前后的旧列。没通过就不上线。
3. 回退只需退回代码：新列只增不改，旧代码不读它们。备份留作保险。
