# Local Dev & Delivery Workflow

How to run Horisation locally, prove a change with real evidence, and ship it.
Written 2026-09-24 after the Friends-mobile work, where three of these rules
each cost a wasted round.

## 0. Always start from the live tip

```bash
cd ~/Horisation
git fetch origin
git status -sb         # must say "## main...origin/main", not "behind N"
```

A screenshot taken from a stale checkout is worthless. On 2026-09-24 a whole
before/after comparison was run on a tree **10 commits behind** `origin/main`,
and the page in those images no longer existed. `git pull --ff-only origin main`
before you touch anything.

## 1. Run it locally

**Backend (Flask API + Socket.IO):**

```bash
cd ~/Horisation
# one-time: python3.11 -m venv .venv-dev && .venv-dev/bin/pip install -r requirements.txt
LOCAL_DEV=1 .venv-dev/bin/python /tmp/run_flask.py   # see below
```

`LOCAL_DEV=1` is **required**. Without it `app.py` takes the production branch
of `socketio.init_app` — `message_queue='redis://', async_mode='eventlet'` —
and dies with *"Redis requires a monkey patched socket library to work with
eventlet"* even though no Redis is installed locally. With it, Socket.IO runs
in `threading` mode.

`/tmp/run_flask.py` (port 5100 because macOS Control Center owns 5000):

```python
import sys, os
sys.path.insert(0, '/Users/horizon/Horisation')
os.environ['LOCAL_DEV'] = '1'
os.chdir('/Users/horizon/Horisation')
import app as A
A.socketio.run(A.app, debug=False, host='127.0.0.1', port=5100, allow_unsafe_werkzeug=True)
```

When new backend dependencies land (the AI layer added `requests`), reinstall:
`.venv-dev/bin/pip install -r requirements.txt`.

**Frontend (Vite):**

```bash
cd ~/Horisation/frontend
npm run dev -- --host 127.0.0.1     # --host 127.0.0.1 matters, see below
```

Vite binds **IPv6-only** by default, so `http://127.0.0.1:5173` is refused while
`http://[::1]:5173` works. `--host 127.0.0.1` makes IPv4 work, which the
screenshot tool below needs.

Point the dev proxy at 5100 in `frontend/vite.config.js` (`/api` and
`/socket.io` → `http://127.0.0.1:5100`). **This is a debug change — revert it
before committing** (see §4).

**Local accounts** (plaintext passwords in the dev DB — bcrypt migration is
still on `todo.md`): `horizon` / `horizon`, `testuser` / `test`,
`fanfan0315` / `yyf`.

## 2. Screenshot it, with no new dependencies

The OpenClaw browser tool refuses `localhost`/private hosts (SSRF policy is a
protected config path). Instead drive the installed Chrome over CDP from Node
26's built-in `WebSocket` — no npm install:

```bash
# headless Chrome on a private debug port
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --disable-gpu --user-data-dir=/tmp/chrome-shot-profile \
  --remote-debugging-port=19222 about:blank &
```

Then a small script that: attaches to a fresh page target, sets
`Emulation.setDeviceMetricsOverride` (width/height/deviceScaleFactor/mobile),
turns on touch emulation for phone widths (so `@media (pointer: coarse)`
applies), injects the session cookie with `Network.setCookie`, navigates,
clicks the tab you need, and `Page.captureScreenshot`. Reference:
`/tmp/shot2.mjs` and `/tmp/measure2.mjs` (they measure element boxes too).

Gotchas that cost time:

- **The login cookie is named `session`**, not `session_token`. `POST
  /api/auth/login` sets a Flask session cookie; the token in the JSON body is
  for API calls, not the browser session.
- **Log in from Python, not the shell.** `curl -d '{"password":"..."}'` was
  intermittently mangled and returned 401; `--data-binary` or a
  `urllib` + `http.cookiejar` snippet is reliable.
- Log in **twice-ish**: a `401` in the log right after startup is often just a
  request racing the server; retry.
- The Friends page defaults to the **Chats** tab (often empty). Click the
  **Friends** tab before measuring the friend rows.
- Measure, don't eyeball: compare `scrollWidth` vs `clientWidth` for
  truncation, and `getBoundingClientRect()` for tap targets. A screenshot
  review is a sanity check, not proof.

## 3. Verify before you claim

Check every surface the change touches — **phone (390), tablet (768), desktop
(1280/1440)**. The project's rule is that all three must be good and the
**desktop experience must be the best**.

For a UI fix, "done" means: build passes, and the specific defect is shown
gone by measurement on each surface.

## 4. Delivery checklist (the standard close-out)

Once the change is approved:

1. **Revert local debug edits** — restore `frontend/vite.config.js` (proxy port
   back to 5000).
2. **Stage only the files this change touches.** Never commit the workspace
   litter (`package.json`, root `node_modules/`, `*.bak`, `business-card.html`).
   Since 2026-10-16 those paths are gitignored and the movable ones are parked
   in `.trash/` (itself ignored) — the root `node_modules/` + `package*.json`
   are a dev-only playwright install, not part of the app.
3. **`npm run build`** in `frontend/` — must pass.
4. **Write the commit message as *why*, not *what*.**
5. **`git push origin main`** — this triggers the GitHub Actions deploy to EC2
   (`.github/workflows/deploy.yml`, `paths-ignore` for docs-only pushes).
6. **Report**: commit hash, screenshots for each surface (attached to the PR,
   not committed — see `CLAUDE.md` 文档规则 5), deploy note, and whether any
   leftover dev processes should be killed.

Documentation updates (log structure, status lines, README feature table, new-domain
docs, evidence paths) follow `CLAUDE.md` → `Before Every Push — update the docs`;
do that before step 5.

Note on naming: Horizon says "master", but this repo's branch is **`main`**
(remote `origin/main`).

## 5. Cross-checking with Claude

When a design decision is wanted, Claude Code CLI can be asked for options, and
can write the code for review:

```bash
claude -p "$(cat /tmp/spec.md)" --model opus --permission-mode acceptEdits
```

Claude runs **read-only tools only** by default in this setup — `npm` and `git`
are denied at the permission layer, so it cannot run the build or the diff. That
is the reviewer's job: run `npm run build`, the screenshots, and the
measurements yourself, and don't take its word for build status.


---

# 现在的交付流程（2026-11-29）

这是 Horizon 和 agent 实际在跑的一套，按顺序执行。

## 1. 接活先回话
收到需求，先回「收到 + 我要做什么 + 需要点时间」，再开工。不要静默半小时。

## 2. 先复用，再新写
动手前找站内已有实现：组件、工具函数、接口、样式 token。
- 能复用就复用，不新写第二套。
- 新功能优先做成可复用的一层。
- 被替代的旧代码从工程删掉；要留的移进 `_archive/`，README 记一行。

## 3. 模型分工
统一见 `Horizon_agent/agents/REGISTRY.md` §1（配置）与 §3（路由）；模型 id 和角色分工不要在这里另写一份。

## 4. 动手的约定
- 后端 Flask + SQLAlchemy；加字段用启动时 `ALTER TABLE`，旧库只增不改。
- 前端 React + Vite；样式进 `index.css`，不引新依赖。
- 文档规则见 `CLAUDE.md` 的「Before Every Push — update the docs」一节（log 结构、状态更新、README 功能表、新领域文档、证据写法）；每次 push 前按那一节执行。

## 5. 本地验证
1. `git fetch`，确认 HEAD 等于 `origin/main`。
2. 后端：`LOCAL_DEV=1`，端口 5100（macOS 占用 5000）。
3. 前端：vite 5199；临时把 `vite.config.js` 的 proxy 指到 5100，**做完改回 5000**。
4. 用 Playwright 在 390 / 834 / 1440 截图，自己用视觉检查一遍。
5. `npm test` 和 `npm run build` 必须通过。开了 PR 以后 GitHub 每次推送都会再跑一遍（`Frontend tests and build`），评审和验收看那个结果，不用再手动跑。

## 6. 收尾上线
1. 还原所有调试改动（proxy、端口、临时脚本）。
2. 精确 `git add` 本次相关文件；不提交 `_shots`、`node_modules`、临时文件，也不提交测试和验收的截图、录屏、样例 PDF（贴到 PR 里）。
3. 版本号不用自己升，也不要在 PR 里改 `release.json`。PR 描述里写好「用户可见更新」（中文、英文各一句）和一行评审记录（`Reviewed-by: <评审人> — <结论>` 或 `Unreviewed: <作者模型>`），合并进 main 后部署流程自动把版本号加一、把这两句写进 `release.json`、测试构建通过后提交回 main，再部署这个新版本，见下面「自动发版」。docs-only / 不带产品改动的提交在提交信息里单独一行写 `[no-release]`。`release.json` 是版本的唯一来源：构建时写进前端包（设置页的备用值），部署成功后写进 `app_releases` 表（失败的部署不写），设置页和 System 页显示的都是这张表的最新一条。`frontend/package.json` 的 `version` 只是占位，不是网站版本。
4. commit 信息写「为什么」，不是「改了什么」。
5. push `main`，触发 GitHub Actions 部署 EC2。
6. 等 Actions 成功，并核对线上 bundle hash 与本地 `dist` 一致；System 页 Version 区应该跟着到新版本。

### 自动发版（2026-12-24）

PR 自己不写版本号，也不改 `release.json`。合并进 main 后，`deploy.yml` 按这个顺序跑：

1. **定版本**（`node scripts/auto-release.mjs --commit`）。上次升版本之后没有会被部署的改动（只改文档，或标了 `[no-release]`）：不升，按原版本部署。有改动：
   - **评审记录，每一个都要有**。上次升版本以来，main 上每个带进了代码的 PR（或直接推的提交）都要有一行 `Reviewed-by: <评审人> — <结论>` 或 `Unreviewed: <作者模型>`。先看 PR 描述，没有再看提交信息。缺一个就停，并列出所有缺的。前面有没评审的 PR，后面合并一个评审过的也不会把它带出去。
   - **用户可见更新，最新的 PR 必须有**。`## 用户可见更新` 小节里的 `- 中文：…` 和 `- English: …` 各一句，原样写进版本历史，不从 commit 里抓。更早的未发版 PR 有就按合并顺序拼上，没有就只在提交信息里列出。
   - 都齐了：版本号加一（1.0.76 → 1.0.77），写进 `release.json`，在运行里以 `github-actions[bot]` 提交 `chore(release): 1.0.77`，这时还没有推。
2. **检查**（`check-release-bump.mjs`，见下一节）。
3. **测试和构建**（`npm ci`、`npm test`、`npm run build`）。
4. **推送升版本的提交到 main**（先记上通过状态，见「main 的分支保护」）。测试和构建过了才推，所以构建失败不会在版本历史里留下一个没上线的号。
5. **上传并部署**。服务器部署的是这次运行发版、测试、构建的那个提交（`DEPLOY_SHA`），不是当时 main 的最新提交。

任何一步失败：不部署，线上不变。缺评审记录或缺说明时，把 PR 描述补好，在 Actions 里重跑这次运行即可（描述是运行时现读的）。

要点：

- PR 模板（`.github/pull_request_template.md`）里有这两段。模板注释、代码块里的例子、`<评审人>` 这样的占位都不算内容。每句说明最多 400 字符，超了算没写。有几行 `Reviewed-by:` 时以最后一行为准；它的结论是 DO-NOT-SHIP 或 REJECT 就不算评审记录，提交信息里的旧记录也不算。复审通过后在下面另加一行 `Reviewed-by: … — SHIP` 即可。
- 评审记录写在 PR 描述里，任何能改描述的人都能写。合并的人在点合并前看一眼那一行是不是真的。发版提交会把当时读到的每一行原样记下来。
- 连续合并两个 PR：部署一次只跑一个，排队的那次从 main 的最新提交开始，所以不会抢同一个号；两个 PR 可能合成一个版本。推送时 main 又动了：推送被拒，运行失败，不部署；重跑，或者等后一个 PR 的运行把两个一起发。
- 不该发版的 PR：在合并提交的信息里单独一行写 `[no-release]`，或者每个提交都写。只有一个提交写了不算。
- **不要在 PR 里改 `release.json` 的版本号**。带着版本号进来的 PR，合并后部署会一直被拒绝（后面再合并别的 PR 也一样），因为它的代码没有被检查过说明和评审记录。出路是有人看过它带进来的改动后，直接在 main 上手动发一版，见下面「手动发版」。1.0.76 那次（`e7a5dee`）是最后一个在 PR 里手动升的号，作为起点放行，按提交认，不按版本号认。
- **手动发版**（直接在 main 上）：`release.mjs` 要求 main 最新提交的信息里有评审记录，GitHub 合并按钮不会加，所以先补一个空提交写明评审了什么：`git commit --allow-empty -m "Reviewed-by: <评审人> — <结论>"`，再跑 `node scripts/release.mjs --zh "…" --en "…"`，提交 `release.json`，push。直接推到 main 的升版本提交本身没有脚本检查，靠这个约定。
- 不经 PR 直接推到 main 的代码：提交信息里要有评审记录，推上去以后补不了，只能手动发版；如果它是最新的未发版改动，自动发版会停下并提示手动跑 `node scripts/release.mjs --zh "…" --en "…"`（要求 HEAD 带评审记录），提交 `release.json` 再推。
- 机器人用工作流自带的 token 推送，这种推送不会再触发新的运行。开了分支保护以后它也要带着通过的检查才推得上去，见下面「main 的分支保护」。
- `release.json` 里的 `git_sha` 是被发布的那个合并提交，不是机器人的升版本提交（提交没法记录自己的号）。
- 服务器上的 `scripts/deploy.sh` 没有收到 `DEPLOY_SHA` 时（手动在服务器上跑）仍然拉 `origin/main`。
- 本地演练：`GITHUB_REPOSITORY=<owner/repo> GITHUB_TOKEN=$(gh auth token) node scripts/auto-release.mjs --dry-run`，只读，不写文件。

### main 的分支保护（2026-12-27 写好，还没打开）

目标：前端测试或构建没过的 PR 合并不了，自动发版照常。只有 Horizon 能在网页上开。

**为什么是这个组合**
- 必须通过的检查只选 `Frontend tests and build`，因为它每个 PR 都跑。被路径过滤跳过的检查会一直停在等待，PR 就合并不了；`pytest (Python 3.11)` 有路径过滤，所以不选它，照旧看结果。
- 别的个人仓库试过，GitHub Actions 机器人加不进例外名单。所以 `deploy.yml` 推送升版本的提交前，先把它放到临时分支 `release-pending`，给它记上同名的通过状态，再推 main。这个状态是真的：同一次运行刚跑完同样的测试和构建。

**顺序**
1. 合并带 `frontend-tests.yml` 的 PR。
2. 已经开着的 PR 各点一次「Update branch」，或者推一个新提交，让新检查跑起来。没跑过的 PR 在打开保护后会停在等待。
3. 仓库 Settings → Rules → Rulesets → New ruleset → New branch ruleset：
   - Ruleset name：`main`
   - Enforcement status：**Active**
   - Bypass list：留空
   - Target branches：Add target → **Include default branch**
   - **Restrict deletions**、**Block force pushes**：保持勾选
   - **Require status checks to pass**：勾上，Add checks 里加 **Frontend tests and build**，来源选 Any source
   - 其他都不勾。特别是 **Require a pull request before merging**（会挡住发版机器人）和 **Require branches to be up to date before merging**（每次发版都会让所有 PR 变旧）
   - Create
4. 下一次发版盯着看完。如果「Publish the release commit」这一步被拒绝，什么都不会部署：把 Enforcement status 改成 Disabled，再重跑这次运行。仓库里如果留下 `release-pending` 分支，删掉就行。

**打开以后**：例外名单是空的，仓库主人也不例外；急着绕过只能先把规则改成 Disabled。不能再直接推 main，只改文档也要走 PR。手动发版的提交也一样：先推到分支开 PR，检查变绿后把同一个提交推上 main。

依据：GitHub 文档 [Troubleshooting required status checks](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/collaborating-on-repositories-with-code-quality-features/troubleshooting-required-status-checks)、[About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。例外名单那一条的实测记录在[这里](https://github.com/TMHSDigital/Blender-Developer-Tools/issues/192)，这个仓库没有试过。

### 版本号检查（2026-12-23）

定版本之后紧接着跑 `node scripts/check-release-bump.mjs`，作为第二道保险：有任何没发版的代码就不构建、不部署。

- **规则**：找到 `release.json` 里版本号上次升高的提交（只改说明、或退回旧号都不算），看它之后到 HEAD 的每个提交。只要有一个改了会被部署的文件（`deploy.yml` 的 `paths-ignore` 之外的文件）而没有标 `[no-release]`，检查失败。被合并进来的提交各自单独判断；合并提交本身只看和两边都不一样的文件（手动解决的冲突，以及两边都改过的文件，后者即使是自动合并也会算进来）。
- **放行**：确实没有用户可见改动的提交，在提交信息里**单独一行**写 `[no-release]`；句子里顺带提到这个词不算。标在合并提交上时，只放行这次合并带进来的提交，而且只认 main 主线上的合并提交（分支里「把 main 合进来」的那种不算）。更早的未发版提交不会因为后面有标记的提交而放行。squash 合并会把各提交的信息拼在一起，其中有单独一行的标记就等于整个 PR 都标了。
- **本地自查**：`node scripts/check-release-bump.mjs`，退出码 0 通过，1 拦下，2 是没法检查（比如浅克隆）。需要完整 git 历史。在还没合并的 PR 分支上跑会是 1，这是正常的：号要合并后才给。
- **上线后核对三处一致**：设置 → 系统设置的版本号、System 页的当前版本、版本历史第一条。

## 7. 到生产环境实际看一眼
Actions 绿了不等于用户能看到。
- 用生产账号打开改动过的页面，确认行为。
- 用户说「没看到」时，先分清三件事：是否已部署、是否是缓存、是否看错了页面。
- 不要只用 Actions 状态回复「已上线」。

## 8. 汇报格式
- commit hash
- 部署状态与 bundle 是否一致
- 改了什么（短句、编号）
- 验证结果（实测数字）
- 截图（贴在 PR 里，不提交进仓库；见 `CLAUDE.md` 文档规则第 5 条）
- 模型说明（谁写的）


## 9. Code review 用隔离上下文的子代理

提交前，让一个**没有对话背景**的子代理只看这次改动，独立判断。目的不是让它夸，也不是让它凑数，是抓我可能漏掉的技术问题。

**怎么做**
1. 先生成这次改动的 diff：`git diff --stat` + 相关文件的 `git diff`（不要整个仓库）。
2. 新起一个子代理，`context: isolated`，不传当前对话历史；模型优先 fable 5.1，其次 Opus，最后 DeepSeek。
3. 给它四样东西：
   - 仓库路径
   - 本次 diff（或改动文件清单）
   - 这次改动**应该做什么**（一两句，不给实现理由）
   - 约束（不改数据库旧数据、不加依赖、手机不能溢出等）
4. 只问技术问题，明确范围：
   - 正确性：边界、空值、并发、重复提交
   - 数据：迁移是否安全、旧数据会不会丢、权限是否漏
   - 安全：越权、注入、泄露
   - 移动端：溢出、点击区域、键盘遮挡
   - 性能：明显的 N+1、无谓重渲染
5. **明确禁止硬找问题**。如果没有真问题，只回一行：
   `PASS — no blocking issues`
   不要为了显得有用去提命名、格式、补测试之类的空话。
6. 我拿到结果后：阻断性问题先修；非阻断的记下来，不阻塞发布。

**什么时候用**
- 必做：动数据库、权限、认证、支付/金额、分享链接、删除逻辑
- 可跳过：纯文案、纯样式微调、单行常量

## 10. 所有代码提交前必须过 Sonnet review

从 2026-12-06 起，这是硬门槛，不再是「建议」。

- 不管代码是 Codex、Sonnet、DeepSeek 还是主 agent 写的，commit + push 之前都要把这次 diff 发给一个隔离上下文的 Claude Sonnet 子代理。
- 子代理只看 diff / 改动文件清单、这次要做什么、约束；不允许改代码。
- 输出 P1 / P2，P1 必须修完再发布；P2 记进 log 或 todo。
- 纯文档、纯错别字可以跳过，但要在汇报里说明跳过了。
- Sonnet 不可用（额度/认证）时停手并说明，不许静默发布。
- 汇报里必须写：reviewer 是谁、结论是什么、P1 修了什么。
