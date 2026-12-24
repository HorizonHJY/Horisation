# MBTI 五级量表与 A/T：评审记录

对象：提交 `fcbb845`。两份评审都由 Fable 5.2 独立完成，作者没有参与。

| 评审 | 结论 | P1 |
|---|---|---|
| 代码评审 | SHIP | 无。60 句 IPIP 原文重新核对，60／60 一致 |
| 数据库审查 | SHIP | 无 |

## 已修的 P2（后续提交，没有再单独评审）

1. 最后一题点一下就提交，点错来不及改。现在只选中，点「看结果」才提交。
2. 答题途中题目更新，只提示刷新。现在有「重新开始」，重新取题目和版本，不用刷新页面。
3. 多个进程同时启动会重复加列（`duplicate column name`），有进程会退出。现在先只读检查，缺列才 `BEGIN IMMEDIATE`、再查一次、加列、提交；写锁最多等 30 秒，真的失败会报错。新增 6 个进程同时启动的用例，用 `fcbb845` 的写法跑 3 次 3 次失败，改后通过；另有用例确认平时启动没有 `ALTER` 和 `BEGIN IMMEDIATE`。迁移用例扩到四个人、三种可见范围。
4. `record()` 检查 `identity` 只能是 A、T 或空，并且和 `scoring` 同时有或同时没有。
5. 百分比改成四舍五入（12.5 → 13），每对相加仍是 100，字母仍按原始分数判断。
6. 删掉两处用不到的 `#111` 备用色。
7. 重新测试沿用上一次结果的可见范围。以前总是变回好友可见，公开的标签会从留言板消失，私密的会被好友看到。

## 记录，没有改

- 快速版每个量表 3 比 2，全部选「非常同意」会得到 ESFP-T。`Doc/mbti.md` 有说明。
- 接口返回的题目编号（如 `ei01`）能看出属于哪个量表。
- 部署时还开着的旧页面，会看到出错页或「题目已经更新」的提示，不会算错分。
- 深色主题下 `.mbti-dim__letter` 的对比度没有测量。
- 和 PR #46 改了相同的文件：`Mbti.jsx`、`index.css`、`en.js`、`zh.js`、`dict.test.js`、`Feedback.jsx`、`CLAUDE.md`、`Doc/log.md`。后合并的一方要解决冲突。
- 分析 `counts_json` 必须先按 `scoring IS NULL` 分开：旧行是票数，新行是百分比。需要告诉 Horizon_MCP 的维护者。

## 部署注意

1. 先备份数据库，前后端一起上线。
2. 上线后检查 `PRAGMA table_info(mbti_results)` 是 9 列。
3. 检查 `SELECT count(*) FROM mbti_results WHERE (scoring IS NULL) != (identity IS NULL)` 是 0。

## 限制

- 评审没有重跑浏览器检查，结果来自作者。
- 没有真机和读屏软件测试。
- 聊天窗口名字旁的标签没有验证。

## 待 Horizon 决定：旧素材来源

以下是仓库里能查到的事实，这个 PR 没有改动这些内容：

- `Doc/log.md` 2026-10-26 的条目写明：16 张人物图是从一张「16 型总览图」裁出来的，「临时用版权图，等有 key 换原创」，抠图时去掉了背景色和水印字；2026-10-27 的条目写明换了另一张源图重抠，并抹掉了图上的说明文字和类型字母。现在的 `frontend/public/mbti/*.png` 就是这批图。
- 开始页的「16 种类型一览」`frontend/public/mbti-types.jpg` 是一张现成的总览图，人物是同一套，图上还有「1/8」页码；2026-10-24 加入时没有记录来源。
- `types.py` 的 16 个昵称（建筑师 Architect、逻辑学家 Logician 等）和 `frontend/src/lib/mbti.js` 的四个分组（analyst、diplomat、sentinel、explorer），与 16personalities 用的名称相同。
- 页面副标题 `mbti.brandSub` 是「16 Personalities」。
