# 聊天里分享自己的商品

日期：2027-01-02 · 分支 `feat/chat-share-listing`（从 `origin/main` `3bc5b3b` 起）

Horizon 原话：「是可以分享你自己的那个，分享自己的商品到聊天框里。」

## 要求和验收

| # | 要求 | 来源 | 怎么验 |
|---|---|---|---|
| R1 | 私聊里能把自己的商品发给对方，对方看到卡片，点开是商品页 | Horizon | `tests/test_chat_deal_flow.py`、`chat-deal-check.mjs` |
| R2 | 入口在加号菜单「分享商品」，只列自己在售的商品 | 默认做法 | `chat-deal-check.mjs` |
| R3 | 只有卖家本人能发；打字冒充的卡片发不出去 | 默认做法 | 后端测试；socket 本来就拒收 `[sys:` 开头的文字 |
| R4 | 卡片显示商品现在的价格和状态，卖掉后变灰 | 默认做法 | `chat-deal-check.mjs` |

## 复用

- 发送：`_send_market_card` + `_listing_card`，和 `[sys:reserved]`、`[sys:sold]` 同一个出口，拉黑、实时推送都在里面。
- 卡片：`InviteCard`（账单、游戏邀请那张）。商品现在的样子：`lib/listingSnapshots.js`。
- 选择列表：`FriendPickList` 抽出来的 `PickRows` 和 `DealBar` 的 `DealItem`，弹窗、搜索框、读取状态都是共用组件。

## 接口

`POST /api/market/listings/<id>/share`，登录，`{"to": "mia"}`

201 `{"ok": true, "message": {"id": 12, "sender": "leo", "content": "[sys:listing]{\"listing_id\": \"…\", \"title\": \"书桌\", \"price\": 80.0, \"thumb\": null, \"buyer\": \"mia\", \"seller\": \"leo\"}"}}`

| 状态 | code | 什么时候 |
|---|---|---|
| 404 | `LISTING_NOT_FOUND` | 没有这个商品，或被隐藏 |
| 403 | `SELLER_ONLY` | 不是自己的商品 |
| 400 | `LISTING_UNAVAILABLE` | 不是在售（已预留、已售出、已暂停） |
| 400 | `USER_NOT_FOUND` | 对方不存在，或是自己 |
| 403 | `BLOCKED` | 任一方拉黑了对方 |

数据库：不改表、不迁移。

## 联动

- 顶部交易条：认卡片里的 `listing_id`，所以发出后卖家直接能预留、标记已售，之后互评。
- 出价和约见面：对方看着这张卡就能用，和从商品页过来一样。
- 「我想要」卡片：那是买家发的，会算进联系人数；这张是卖家发的，不算，标记已售时也不把对方列成「咨询过」的人。
- 出价认对方的商品：我后来又分享了自己的，也不影响给对方那件出价。约见面用聊天里最新的那件。
- 聊天列表预览写「商品：标题」；对方不在线时收到推送，点开进这个聊天。
- 已预留、已售出、已暂停、已删除：旧卡片改成现在的状态。

## 测试

后端：本人和非本人、三种不在售状态、对方不存在或是自己、拉黑、隐藏、推送只在离线时发。浏览器检查：390 和 1440，菜单、选择、发送失败、两端只显示一张、卖掉后变灰、没有在售商品。
