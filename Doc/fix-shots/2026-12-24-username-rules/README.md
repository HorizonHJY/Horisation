# 用户名规则：验收证据（2026-12-24）

分支 `feat/username-rules`，从 `origin/main` `1093f54` 起。计划和需求确认：`Doc/plans/2026-12-24-username-rules.md`。评审记录：同目录 `verification.md`。

## 截图

注册页 12 张，文件名 `register-<宽度>-<语言>-<状态>.png`，2 倍像素，整页：

| 状态 | 390 en | 390 zh | 1440 en | 1440 zh |
|---|---|---|---|---|
| 名字可用 | `register-390-en-available.png` | `register-390-zh-available.png` | `register-1440-en-available.png` | `register-1440-zh-available.png` |
| 被占（输入 `Horizon`，库里是 `horizon`） | `…-390-en-taken.png` | `…-390-zh-taken.png` | `…-1440-en-taken.png` | `…-1440-zh-taken.png` |
| 不合规（中文名） | `…-390-en-invalid.png` | `…-390-zh-invalid.png` | `…-1440-en-invalid.png` | `…-1440-zh-invalid.png` |

截图来自 `frontend/tests/register-username-check.mjs`：真实前端代码 + mock 的接口（mock 按真实路由的顺序回答：邀请码、规则、是否被占），本机 Chrome 无头模式。页面顶上的 LOCAL 标签是非生产环境标记，线上没有。

管理员建用户弹窗 8 张，`admin-create-<宽度>-<语言>-<invalid|taken>.png`（只截可视区域）。

## 浏览器检查

`report.json`：注册页 4 组（390/1440 × en/zh）各 27 项，管理员弹窗 4 组各 11 项，全部通过。弹窗检查：规则说明在弹窗里；中文名被拒的提示在弹窗内、在屏幕上、没被遮住，且没有发请求；改名字后提示消失；服务器回"被占"时显示翻译后的句子。注册页每组检查：

- 规则说明和显示名说明常驻；邀请码是第一栏。
- 没填邀请码不发查名请求；不合规的名字不发查名请求。
- 可用、被占、不合规（中文、空格、太短、太长）的文字和颜色标记；被占时输入框 `aria-invalid`。
- 页内切换中英文：提示跟着换，页面不重载，已填内容还在。
- 邀请码错：提示"查不了"，不说名字是否存在。
- 提交：不合规的名字被前端拦下；服务器回 `USERNAME_TAKEN` 时显示翻译后的句子，留在注册页。
- 无横向溢出，三条提示没有被裁切；0 个 pageerror，0 个 console error。

另跑了 `route-smoke.mjs --only /register`、`/login`、`/admin`：390 和 1440 共 6 项通过。

对比度：提示文字用的是登录卡片已有的浅色取值，`#666666` 5.74:1、`#c0392b` 5.44:1、`#1e7e3c` 5.12:1（都是对纯白算的）。卡片是 80% 白的毛玻璃，后面有花的动画，实际背景会略深，**没有逐像素量过**。

## 现有用户名统计（只出数量）

`python scripts/audit_usernames.py <库文件>`，只读打开。

| 库 | 账号数 | 不合新规则 | 只差大小写的重名组 |
|---|---|---|---|
| 本机开发库 | 2 | 0 | 0 |
| 线上 | 没查 | 没查 | 没查 |

这台机器没有连线上的 SSH 配置，Horizon_MCP 又按设计拒绝导出 `user` 表，所以线上数字要在 EC2 上或对一份线上库副本跑一次这个脚本。结果不影响这次改动能否上线（老账号一律不动），只影响以后要不要补不分大小写的唯一索引。

## 测试数字

见 `verification.md` 的「作者自测」一节。

## 没做的检查

- iPhone 真机 / PWA：没做。注册页多了三行提示，390 宽下页面变长，键盘弹起时的表现只在桌面 Chrome 模拟宽度下看过。
- 多 worker：限次是每个 gunicorn worker 各自计数，没有在真实多 worker 下测，实际上限最多是配置值乘以 worker 数。
- 深色主题：注册卡片在两种主题下都是白色面板，提示颜色固定用浅色取值；只截了浅色主题。
- 线上数据：没有碰线上库，没有部署，没有改 `release.json`。
