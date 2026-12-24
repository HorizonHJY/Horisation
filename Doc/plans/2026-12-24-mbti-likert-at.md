# 2026-12-24 — MBTI 五级量表与 A/T 后缀

来源：Horizon 2026-12-24。分支 `feat/mbti-likert-at`。规则和题目表见 [Doc/mbti.md](../mbti.md)。

## 需求和验证

| # | 需求 | 预期结果 | 验证 |
|---|---|---|---|
| R1 | 每题五个选项，按分数算 | 一句话加五个带文字的选项，结果是百分比 | `test_mbti_likert.py` 计分用例；浏览器检查 |
| R2 | A/T 后缀 | 新结果显示 `INFP-T`，多一条 A/T | 同上 |
| R3 | 只用允许使用的题目 | 60 句 IPIP 原文，来源和许可写明 | 脚本对照 IPIP 原始页面，60/60 |
| R4 | 两种长度 | 25 句 / 60 句 | 题库数量用例 |
| R5 | 服务器计分，严格校验 | 只收 1 到 5 的整数和正确长度，其他 400 | 18 种错误请求用例，且不写入 |
| R6 | 旧结果不变 | 四个字母、四条、无后缀，旧记录都能打开 | 迁移用例、混合历史用例、浏览器检查 |
| R7 | 其他显示类型的地方不坏 | 个人页、公开页、留言板、聊天显示后缀，图片和颜色仍按四个字母 | 可见性用例、徽章用例、浏览器检查 |
| R8 | 390 和 1440 好用，键盘可用，中途切语言不丢 | 选项至少 44px，单选组语义，方向键、回车可用 | `mbti-likert-check.mjs` |

## 复用检查

- 复用：`TYPES`、`mbtiBadgeClass`、`.mbti-badge`、`HandLoader`、`errText`、`fmt.date`、`smoke-lib.mjs`、`bazi_db` 的加列写法。
- 「回到当前结果」的行为、文案和类名与 PR #46 一致，减少合并冲突。
- 删除：二选一题库和 `.mbti-choice` 样式；旧题库归档在 `_archive/backend-mbti/`。

## 接口

`GET /api/mbti/questions?mode=short|full`

```json
{"ok": true, "mode": "short", "bank": "likert-v1",
 "questions": [{"id": 0, "key": "ei01", "statement": "我很容易交到朋友。", "statement_en": "Make friends easily."}]}
```

`POST /api/mbti/submit`（登录）

```json
{"mode": "short", "bank": "likert-v1", "answers": [4, 2, 3]}
```

返回（`GET /me` 的 `result`、`history` 和 `GET /user/<u>` 的 `result` 是同一形状）：

```json
{"ok": true,
 "result": {"id": "…", "username": "ana", "type": "INFP", "identity": "T", "label": "INFP-T",
            "scoring": "likert-v1", "mode": "short", "visibility": "friends", "taken_at": "…",
            "counts": {"E": 35, "I": 65, "S": 20, "N": 80, "T": 25, "F": 75, "J": 45, "P": 55},
            "identity_counts": {"A": 30, "T": 70}},
 "type_card": {}, "identity_card": {"name": "敏感型", "name_en": "Turbulent", "desc": "…", "desc_en": "…"}}
```

旧结果：`identity`、`scoring`、`identity_counts`、`identity_card` 都是 `null`，`label` 等于 `type`，`counts` 是票数。

错误，都是 400：

| code | 什么时候 |
|---|---|
| `MBTI_QUESTIONS_CHANGED` | 没带 `bank` 或版本不对。旧标准版也是 60 题，光看长度分不出来，所以靠版本拒绝 |
| `MBTI_ANSWERS_INVALID` | `mode` 不对、不是列表、长度不对、有 1 到 5 整数以外的值 |

`GET /api/mbti/types` 多返回 `identities`。留言板消息多一个 `mbti_label`，`mbti_type` 不变；匿名留言两个都是 `null`。

## 数据库影响

- 只动 `mbti_results`，加两个可空列，没有默认值，不回填，不重建，不加索引：

```sql
ALTER TABLE mbti_results ADD COLUMN identity VARCHAR(1);
ALTER TABLE mbti_results ADD COLUMN scoring VARCHAR(20);
```

- `init_mbti_db()` 启动时先只读检查 `PRAGMA table_info`；缺列才 `BEGIN IMMEDIATE`、再查一次、加列、提交。多个 gunicorn 进程同时启动也只加一次，平时启动不拿写锁。加列真的失败会报错。
- 新结果沿用同一个人上一行的 `visibility`，第一次是 `friends`。`identity` 和 `scoring` 必须同时有值或同时为空，`record()` 会检查。
- 新行的 `counts_json`：八个字母的百分比，加 `"identity": {"A": 30, "T": 70}`。读取时只看 `scoring` 是否为空来区分新旧。
- 查询没有变化，仍走 `idx_mbti_user_taken`。每次测试一行，增长很慢。
- 回滚：旧代码忽略两个新列，也能读新行（四个字母和八个百分比都在）。上线前按惯例备份数据库。
- 隐私：A/T 跟着整行的可见性走，没有新增公开范围。
