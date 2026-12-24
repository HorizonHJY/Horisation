# 用户名规则（注册 / 管理员建用户 / 登录）

日期：2026-12-24 · 分支 `feat/username-rules`（从 `origin/main` `1093f54` 起）· 作者模型 Fable 5.2

需求来自 Horizon 2026-12-24 的任务说明（长度 3–20 由小做定，可再改）。本文件是需求确认 + 计划 + 接口约定 + QA 步骤的存档。

## 需求确认

| # | 要求 | 预期结果 | 怎么验 |
|---|---|---|---|
| R1 | 规则只写在后端一处，两个入口共用 | `Backend/Service/username.py`；`signup()` 和 `register()` 都经 `user_manager.create_user_coded()` | `tests/test_username_rules.py`：两个入口对同一组名字给出同一个 code |
| R2 | 只允许 `A-Z a-z 0-9 _`，3–20 位 | 中文、空格、符号、全角字母、太短、太长都被拒 | 同上，规则表 |
| R3 | 查重不分大小写 | `Bobby` 存在时 `bobby` / `BOBBY` 得到 `USERNAME_TAKEN` | 同上 |
| R4 | 两人同时注册同名不报 500 | 一个成功，其余 `USERNAME_TAKEN`（409） | 六线程同时注册；另一条用未提交的写事务强制出"先查后插"的交错 |
| R5 | 注册页写清规则、当场提示、填完告知是否被占 | 用户名下常驻规则；不合规立即红字；合规且有邀请码时停顿 0.5 秒后查名 | `frontend/tests/register-username-check.mjs`，390/1440 × 中英 |
| R6 | 查名接口必须带有效邀请码并限次 | 无邀请码 400、无效 403，都不透露名字是否存在；超限 429 | 后端测试 |
| R7 | 提交时后端再查一遍 | `/signup` 重新走规则 + 查重 | 后端测试 |
| R8 | 显示名单独一栏并说明 | 栏下说明：别人看到的是它、可中文、可重名、留空用用户名 | 浏览器检查 + 后端（重名、中文、留空） |
| R9 | 错误用固定 code，中英文翻译 | 响应 `{ok:false, code, error, params?}`；页面用 `errors.<code>` | 后端 + `username.test.js` |
| R10 | 登录大小写写错也能进 | 先精确匹配；没有再不分大小写，且只有唯一匹配才用；会话用库里存的用户名 | 后端测试（含两个只差大小写的老账号：不猜） |
| R11 | 老账号不改名、不拦登录 | 中文名、带符号、过短、过长的老账号照常登录 | 后端测试 |
| R12 | 只读统计现有用户名 | `scripts/audit_usernames.py` 只输出数量 | 见"现有用户名统计" |
| R13 | 不动密码 | `_validate_password`、哈希、改密路由无改动 | diff |

界面位置（需 Horizon 确认）：注册页把**邀请码挪到第一栏**。原因：查名必须带邀请码，邀请码留在最后一栏的话，填用户名时永远查不了。其余栏顺序不变。

## 复用

- 错误码翻译：现成的 `errText()` + `errors.<code>`（Market / Farm 同一做法），没有新造映射表。
- 限次：照 `farm_controller._allow_write` 的进程内滑动窗口写法。
- 原子"先查后插"：照 `farm_db._write_session` 的 `BEGIN IMMEDIATE`。
- 浏览器检查：`frontend/tests/smoke-lib.mjs` 的 mock / 截图工具。
- 没有删除或归档任何文件。

## 接口约定

`POST /api/auth/username-available`（公开；POST 是为了邀请码不进 URL 和访问日志）

```json
// 请求
{"username": "new_friend", "invite_code": "…"}
// 200
{"ok": true, "available": true}
{"ok": true, "available": false, "code": "USERNAME_TAKEN"}
{"ok": true, "available": false, "code": "USERNAME_TOO_SHORT", "params": {"min": 3}}
// 400 INVITE_REQUIRED · 403 INVITE_INVALID · 429 RATE_LIMITED
{"ok": false, "code": "INVITE_INVALID", "error": "Invalid or expired invite code"}
```

`POST /api/auth/signup`、`POST /api/auth/register`：请求体不变。失败改为带 `code`：

| code | HTTP | 出自 |
|---|---|---|
| `USERNAME_REQUIRED` / `USERNAME_TOO_SHORT`(`min`) / `USERNAME_TOO_LONG`(`max`) / `USERNAME_INVALID_CHARS` | 400 | 两个入口 |
| `USERNAME_TAKEN` | 409（原来 400） | 两个入口 |
| `SIGNUP_FIELDS_REQUIRED` | 400 | signup |
| `CREDENTIALS_REQUIRED`、`INVALID_ROLE` | 400 | register |
| `INVITE_INVALID` | 403 | signup |
| `RATE_LIMITED` | 429 | signup、查名 |
| `INVALID_JSON` | 400 | 全部 |
| `REGISTRATION_FAILED` | 500 | signup、register（异常文本只进日志） |
| `LOOKUP_FAILED` | 500 | 查名（异常文本只进日志） |

密码不合规仍是原来的英文句子、没有 code（不动密码那一块；页面在提交前已用同一规则做了翻译过的校验）。

`POST /api/auth/login`：请求、响应形状不变；`user.username` 和会话是库里存的拼写。

限次（每个 gunicorn worker 各自计数，10 分钟滑动窗口）：查名每个来访者 20 次、每个邀请码 100 次；注册提交每个来访者 10 次、每个邀请码 40 次（审查后补）。计数表最多留 5000 个来访者键，超出时丢掉最早的那个（不拒绝新来访者）；邀请码的键不丢。查名接口出异常时回 500 `LOOKUP_FAILED`，页面显示"现在查不了"。来访者取 `CF-Connecting-IP`，没有才用 `remote_addr`（Cloudflare 后面 `remote_addr` 是边缘节点地址）。

共享文件归属：`frontend/src/i18n/en.js`、`zh.js`、`frontend/package.json`、`frontend/src/i18n/__tests__/dict.test.js`、`CLAUDE.md`、`Doc/log.md` 都只加行；别的分支也在加，合并时冲突按"两边都留"处理。

## 数据库

没有改表、加列或加索引。不分大小写的唯一性靠写锁里的"先查后插"保证，没有加 `lower(username)` 唯一索引：线上如果已有只差大小写的老账号，建索引会失败，而且老账号不许动。要不要以后补索引，等线上统计数字出来再定（要过 database-reviewer）。

## QA 步骤

```bash
python -c "from Backend.Controller.market_db import init_db; init_db()"   # 新 worktree 的空库
python -m pytest tests/test_username_rules.py tests/test_auth.py -q
python -m pytest tests -q
cd frontend && npm test && npm run build
PLAYWRIGHT_MODULE=… CHROME_PATH=… SMOKE_PORT=<空闲端口> node tests/register-username-check.mjs
python scripts/audit_usernames.py /path/to/production-copy.db    # 只读，只出数量
```

截图和 `report.json`：`Doc/fix-shots/2026-12-24-username-rules/`。
