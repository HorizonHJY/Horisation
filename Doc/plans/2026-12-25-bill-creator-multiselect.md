# 2026-12-25 — 分账成员页：创建者默认分摊、添加区排版、好友多选

来源：Horizon 在线上 1.0.84 试用后的反馈。

## 要求

1. 新账本一建好，创建者就是分摊人，并关联账号。旧账本补上，不改动已记的账和结算。账本里有同名手写访客时不合并。
2. 「从好友添加」和「添加姓名」排成一组，大小一致；手机和电脑都整齐。
3. 好友多选，一次提交。有人因重名没加上时点名，其他人照常加。

## 做法

- `create_bill` 同时写创建者的 `bill_participants` 行（显示名 + `username`）。
- 启动时 `_backfill_creator_participants` 给旧账本补行，只插入。名字已被访客使用，或旧账单里还提到这个名字，就用「名字 (2)」。旅行账本跳过：它们一直自带创建者，没有就是被人移除的。
- 按名字关联账号的旧迁移，跳过在这个账本里已有自己一行的账号，否则重启会把同名访客并进创建者。
- `POST /participants/friend` 增加 `{usernames: [...]}`，返回 `added` 和 `failed`；`{username}` 保留给还没刷新的页面。
- 名字已属于另一个账号时拒绝，不再共用一行。

## 接口

```
POST /api/bill/bills/ABC123/participants/friend
{"usernames": ["u1", "u2"]}
200 {"ok": true, "bill": {…},
     "added":  [{"username": "u1", "participant": "Mia"}],
     "failed": [{"username": "u2", "name": "Sam", "code": "PARTICIPANT_NAME_TAKEN"}]}
```

`code`：`PARTICIPANT_NAME_TAKEN` 或 `NOT_A_FRIEND`（此时 `name` 为 null）。400 列表无效或超过 100 人，404 没有账本，409 已关闭。

## 验证

`tests/test_bill_creator.py`、`tests/test_bill_friends.py`、`frontend/tests/bill-friend-picker-check.mjs`（390/1440、中英、浅色深色）。上线前在 EC2 的真实数据副本上跑一遍补齐，比较前后的结算。
