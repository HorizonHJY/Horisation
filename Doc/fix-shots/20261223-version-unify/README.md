# 版本号统一：证据（2026-12-23）

计划：`Doc/plans/2026-12-23-version-unify.md`。作者 Fable 5.2。评审 Opus：首轮 DO-NOT-SHIP（两个 P1，都在检查脚本），已修；复审 SHIP，无 P1；2026-12-24 追加的自动发版部分首轮 DO-NOT-SHIP（一个 P1：只查最新 PR 的评审记录），已修；第二轮 DO-NOT-SHIP（自带版本号的 PR 被拒绝后仍会被后面的 PR 带出去），已修，结论见 PR；详见 `Doc/log.md` 对应条目。

## 截图

来自 `frontend/tests/version-settings-check.mjs`，本地 Vite 开发服务器加模拟接口，`report.json` 是逐项结果（16/16）。

| 文件 | 内容 |
| --- | --- |
| `settings-ok-{en,zh}-{390,1440}.png` | 接口返回模拟的 1.0.99，设置页显示 Arch Bay 1.0.99 |
| `settings-fail-{en,zh}-{390,1440}.png` | 接口返回 500，设置页显示构建的号 Arch Bay 1.0.76 |
| `system-{en,zh}-{390,1440}.png` | 同一次模拟下 System 页的当前版本和历史第一条，都是 v1.0.99 |

截图说明：

- 1.0.99 是为了和构建的号区分而模拟的，不是真实版本。
- 顶部的 LOCAL 标记、「开发版本／Development build」和个人卡片里的 `NaN 经验` 都来自本地开发服务器和通用模拟数据，线上不会出现，也不是本次改动。

## 测试结果

- 新增测试 45 项通过：自动发版 21、检查脚本 18、`shownVersion` 3、构建版本 3。
- 用真实 GitHub 接口对 main 当前提交（#43 的合并）做只读演练：拒绝发版，列出 #35、#37、#38、#39、#42、#43 没有评审记录。这符合规则，也意味着合并后第一次自动发版会因它们停下，要先处理。
- `npm test`（Windows）：247 项，245 通过。不过的 2 项是 `dict.test.js` 的 CJK 预算（路径是反斜杠，对不上预算表的键）和 Market 文案边界（CRLF 换行），涉及的文件本次没有改。i18n shadow 单独跑通过。
- `npm run build` 通过；`dist/assets` 里有 `1.0.76`，没有 `"1.0.1"`。
- 在本分支上跑 `node scripts/check-release-bump.mjs`：退出码 1，列出 `b60f8e9`（#35）、`cadb740`（#37）、`1c547e4`（#38）、`52a440b` 和 `db765f1`（#39）、以及本 PR 自己的提交。

## 没验证到的

- Linux 上的全量 `npm test`。PR 上没有前端 CI，要到合并后的部署流程里才跑。
- `deploy.yml` 里的自动发版和检查步骤在 GitHub Actions 上的实际运行（只在 push main 时触发），包括机器人往 main 推提交、排队、把要部署的提交传给服务器。`scripts/deploy.sh` 的改动没有在服务器上跑过。
- 生产环境三处一致，要等 1.0.77 发版后核对。
- 后端没有改动，没有跑 pytest。
- 没有在 iPhone 真机上看设置页；本次没有改布局。
