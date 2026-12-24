# 版本号统一（2026-12-23）

## 要求

Horizon：用户在设置里看到的版本号，要等于版本历史里最新的那个号。以后每次发版都要更新，两处不能再各写各的。

## 原因

1. 设置页（`Profile.jsx`）显示 `__APP_VERSION__`，由 `vite.config.js` 从 `frontend/package.json` 读，一直是 1.0.1。`ErrorBoundary.jsx` 也用它。
2. 版本历史（System 页）读 `/api/version` 和 `/api/version/history`，来源是根目录 `release.json`，部署成功后写进 `app_releases` 表。
3. `release.json` 停在 1.0.76。升版本靠手动跑 `scripts/release.mjs`，PR #35、#37、#38、#39、#42、#43 合并部署时都没跑，没有检查拦住。

## 复用

- `release.json`、`scripts/release.mjs`、`scripts/record_release.py`、`/api/version`：不改。
- `lib/release.js`：已有 System 页的纯函数，`shownVersion` 加在这里。
- `tests/smoke-lib.mjs`：浏览器检查用它的 mock 和启动逻辑，不另写一套。
- 没有新依赖，没有新接口，没有新表。

## 改动

| 文件 | 改什么 |
| --- | --- |
| `frontend/vite.config.js` | `__APP_VERSION__` 改读 `../release.json` |
| `frontend/src/lib/release.js` | 新增 `shownVersion(apiResult, buildVersion)`：接口有号用接口的，否则用构建的，绝不为空 |
| `frontend/src/pages/Profile.jsx` | 版本卡先显示构建的号，`/api/version` 回来后换成它的号；「检查更新」不动 |
| `frontend/package.json`、`package-lock.json` | `version` 改为占位 `0.0.0`，`description` 写明网站版本在 `release.json` |
| `scripts/check-release-bump.mjs` | 新检查 |
| `scripts/auto-release.mjs` | 合并后自动升版本：读 PR 描述里的「用户可见更新」和评审记录，写 `release.json`，提交并推回 main |
| `scripts/release.mjs` | 函数拆出来供自动发版复用；命令行行为不变，保留为手动途径 |
| `.github/pull_request_template.md` | 新增，带「用户可见更新」和「评审」两段 |
| `.github/workflows/deploy.yml` | checkout main 最新提交、完整历史；`contents: write`；一次只跑一个；构建前先自动发版，再跑检查 |
| `Doc/dev_workflow.md`、`CLAUDE.md`、`Doc/log.md` | 写明新检查；Current Status 改对 |

## 检查的规则

- 基准：`release.json` 的 `version` 上次升高的提交（只改说明文字、退回旧号都不算）。
- 范围：基准到 HEAD 之间的提交；合并提交只看和两边都不一样的文件（含两边都改过的文件）。
- 拦下：有提交改了 `deploy.yml` 的 `paths-ignore` 之外的文件，且没有标 `[no-release]`。
- 放行：`[no-release]` 单独一行才算。标在 main 主线的合并提交上，只放行那次合并带进来的提交；不会放行更早的未发版提交。
- 浅克隆直接报错（退出码 2），不当成「刚升过版本」。
- 脚本里的忽略清单和 `deploy.yml` 的 `paths-ignore` 是两份，测试会读 `deploy.yml` 比对，不一致就失败。
- 不放在 PR 检查里：`release.mjs` 要求合并提交先有评审记录，升版本在合并之后。

## 自动发版（2026-12-24 追加）

Horizon 2026-12-24 确认：PR 描述里写中英各一句「用户可见更新」；合并进 main 后自动升一号、写进版本历史并部署；评审记录检查保留，没有就不升也不部署；开发日志拆文件另开 PR。

- 说明的来源是 PR 描述，不是 commit。commit 格式照旧。
- 评审记录认两处：先看 PR 描述，再看提交信息。原因：GitHub 合并按钮生成的合并提交默认不带这一行，过去的合并提交里都没有；squash 提交的信息会重复每个分支提交的内容，不能盖过描述。
- 用工作流自带的 token 推的提交不会触发新的运行，所以升版本和部署接在同一次运行里。
- 服务器上的 `deploy.sh` 执行 `git reset --hard origin/main`，所以升版本的提交先推上去，再走 SSH 部署。
- 抢号：部署设了 `concurrency`，一次只跑一个；每次运行从 main 最新提交开始。升版本的提交在测试和构建通过后才推；推送被拒就失败，不部署，重跑或由后一个 PR 的运行一起发。
- 服务器部署指定的提交（`DEPLOY_SHA`），不是当时的 `origin/main`。
- main 没有分支保护，也没有规则集（2026-12-24 查过），机器人可以推。
- 评审记录每个未发版的 PR 都要有（评审指出只查最新的会让没评审的 PR 被带出去）。说明只有最新 PR 必须有，更早的有就拼上。
- 积压的 #35、#37、#38、#39、#42、#43 都没有评审记录，第一次自动发版会停下。处理办法由 Horizon 定：给它们的描述各补一行真实记录，或第一版手动发。

## 合并和发版的顺序

1. 评审通过，Horizon 看过设置页 390／1440 截图并点头。
2. 处理积压的六个 PR（见上）。
3. 确认 #40 的描述里有「用户可见更新」和 `Reviewed-by:` 一行，然后合并（merge 或 squash 都可以：评审记录先读 PR 描述）。
4. 合并触发的部署运行会：把版本定为 1.0.77，用 #40 描述里的两句话作说明，测试、构建，`github-actions[bot]` 把 `chore(release): 1.0.77` 推到 main，然后部署。这是机器人第一次往 main 推；如果被拒绝，运行失败，不部署，线上不变，这时改用手动途径 `scripts/release.mjs`。
5. 核对：`/api/version` 返回 1.0.77；设置 → 系统设置、System 页当前版本、版本历史第一条，三处都是 1.0.77。把 `Doc/log.md` 里对应条目改成「1.0.77 · 提交号 · 已上线」。

## QA 脚本

在 `frontend/` 下：

| 要求 | 命令 | 预期 |
| --- | --- | --- |
| 接口正常显示接口的号；失败显示构建的号 | `node --test src/lib/__tests__/release.test.js` | `shownVersion` 3 项通过 |
| 构建的号来自 `release.json`，不再有 1.0.1 | `node --test src/lib/__tests__/buildVersion.test.js`；`npm run build` 后在 `dist/assets` 里搜 `"1.0.1"` | 3 项通过；搜不到 |
| 检查脚本三种情况 | `node --test ../scripts/__tests__/check-release-bump.test.mjs` | 18 项通过 |
| 合并后自动发版；缺说明或缺评审记录不发 | `node --test ../scripts/__tests__/auto-release.test.mjs` | 20 项通过 |
| 设置页实际显示 | `node tests/version-settings-check.mjs`（环境变量见 `tests/smoke-lib.mjs`） | 16/16 |
| 本分支会被拦下 | `node ../scripts/check-release-bump.mjs` | 退出码 1，列出 #35、#37、#38、#39、#42、#43 的提交和本 PR 的提交 |

## 风险

- 机器人往 main 推提交和 `concurrency` 排队只能在合并后的第一次真实运行里验证；失败时不升版本、不部署。
- 以后给 main 加分支保护时，要给 `github-actions[bot]` 留推送权限。
- 先在分支里升版本再合并时，如果 main 上还有别的未发版提交，检查仍会拦下，需要再升一次。
- 检查只看提交信息里的 `[no-release]`，标错了它不知道。
- 服务器上的 `deploy.sh` 拉的是当时的 `origin/main`，不是检查过的提交；部署进行中不要合并。
- 接口返回的号和构建的号在部署进行中的几秒内会不同；一直开着没刷新的旧页面也会不同，直到刷新。两种情况下设置页显示的都是接口的号，也就是版本历史最新一条。
