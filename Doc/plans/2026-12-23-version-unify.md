# 版本号统一（2026-12-23）

## 要求

Horizon：用户在设置里看到的版本号，要等于版本历史里最新的那个号。以后每次发版都要更新，两处不能再各写各的。

## 原因

1. 设置页（`Profile.jsx`）显示 `__APP_VERSION__`，由 `vite.config.js` 从 `frontend/package.json` 读，一直是 1.0.1。`ErrorBoundary.jsx` 也用它。
2. 版本历史（System 页）读 `/api/version` 和 `/api/version/history`，来源是根目录 `release.json`，部署成功后写进 `app_releases` 表。
3. `release.json` 停在 1.0.76。升版本靠手动跑 `scripts/release.mjs`，PR #35、#37、#38、#39、#42 合并部署时都没跑，没有检查拦住。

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
| `.github/workflows/deploy.yml` | checkout 用 `fetch-depth: 0`，构建前跑新检查 |
| `Doc/dev_workflow.md`、`CLAUDE.md`、`Doc/log.md` | 写明新检查；Current Status 改对 |

## 检查的规则

- 基准：`release.json` 的 `version` 上次升高的提交（只改说明文字、退回旧号都不算）。
- 范围：基准到 HEAD 之间的提交；合并提交只看和两边都不一样的文件（含两边都改过的文件）。
- 拦下：有提交改了 `deploy.yml` 的 `paths-ignore` 之外的文件，且没有标 `[no-release]`。
- 放行：`[no-release]` 单独一行才算。标在 main 主线的合并提交上，只放行那次合并带进来的提交；不会放行更早的未发版提交。
- 浅克隆直接报错（退出码 2），不当成「刚升过版本」。
- 脚本里的忽略清单和 `deploy.yml` 的 `paths-ignore` 是两份，测试会读 `deploy.yml` 比对，不一致就失败。
- 不放在 PR 检查里：`release.mjs` 要求合并提交先有评审记录，升版本在合并之后。

## 合并和发版的顺序

这个 PR 自己不升版本。合并后按下面做，不要绕过检查：

1. 评审通过，Horizon 看过设置页 390／1440 截图并点头。
2. 合并 PR，合并提交信息带 `Reviewed-by: <评审人> — <结论>`。
3. 合并触发的那次部署会停在「Release bump check」，Actions 显示失败。这是预期的：`release.json` 还是 1.0.76，而 #35、#37、#38、#39、#42 和本 PR 都改了代码。什么都不会部署，线上不变。
4. 在 main 上跑（说明把四个 PR 一起带上）：

   ```
   node scripts/release.mjs --zh "设置页的版本号与版本历史统一为同一个号；首页各模块间距与顺序调整；集市图片改为 4:5，横图完整显示并用模糊铺底；头像与封面上传可裁剪，群组和好去处的封面完整显示；构建工具升级到 Vite 8。" --en "Settings now shows the same version as the version history. Also in this release: home spacing and section order, 4:5 listing photos with wide shots shown whole over a blurred copy, a crop step for avatars and covers, group and place covers shown whole, and the Vite 8 upgrade."
   ```

5. 提交 `release.json`（`chore(release): 1.0.77 …`，正文带脚本打印的 `Release: 1.0.77`），push main。这次检查通过，正常部署。
6. 核对：`/api/version` 返回 1.0.77；设置 → 系统设置、System 页当前版本、版本历史第一条，三处都是 1.0.77。把 `Doc/log.md` 里对应条目改成「1.0.77 · 提交号 · 已上线」。

## QA 脚本

在 `frontend/` 下：

| 要求 | 命令 | 预期 |
| --- | --- | --- |
| 接口正常显示接口的号；失败显示构建的号 | `node --test src/lib/__tests__/release.test.js` | `shownVersion` 3 项通过 |
| 构建的号来自 `release.json`，不再有 1.0.1 | `node --test src/lib/__tests__/buildVersion.test.js`；`npm run build` 后在 `dist/assets` 里搜 `"1.0.1"` | 3 项通过；搜不到 |
| 检查脚本三种情况 | `node --test ../scripts/__tests__/check-release-bump.test.mjs` | 18 项通过 |
| 设置页实际显示 | `node tests/version-settings-check.mjs`（环境变量见 `tests/smoke-lib.mjs`） | 16/16 |
| 本分支会被拦下 | `node ../scripts/check-release-bump.mjs` | 退出码 1，列出 #35、#37、#38、#39、#42 的提交和本 PR 的提交 |

## 风险

- 合并后的第一次部署会失败一次（见上面的顺序）。
- 先在分支里升版本再合并时，如果 main 上还有别的未发版提交，检查仍会拦下，需要再升一次。
- 检查只看提交信息里的 `[no-release]`，标错了它不知道。
- 服务器上的 `deploy.sh` 拉的是当时的 `origin/main`，不是检查过的提交；部署进行中不要合并。
- 接口返回的号和构建的号在部署进行中的几秒内会不同；一直开着没刷新的旧页面也会不同，直到刷新。两种情况下设置页显示的都是接口的号，也就是版本历史最新一条。
