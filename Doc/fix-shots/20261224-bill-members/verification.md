# 账本成员表验证 · 2026-12-24

本地分支 `feat/bill-friend-picker`，未发布。以下命令从仓库根目录执行。

```sh
python3 -m pytest tests -q
/opt/homebrew/bin/python3.11 -m pytest tests -q
npm test --prefix frontend
npm run build --prefix frontend
CHROME_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" PLAYWRIGHT_MODULE=$HOME/.npm/_npx/e41f203b7505f1fb/node_modules/playwright-core/index.mjs node frontend/tests/bill-members-check.mjs
```

- 系统 Python 3.9 不支持项目使用的联合类型注解，收集阶段出现 21 个错误。Python 3.11 通过 1335 项和 155 项子测试。
- 前端通过 178 项，i18n shadow 检查通过，CJK 预算保持 0。构建通过，仍有大分块提示。
- Playwright 自带浏览器在导航时崩溃，改用本机 Chrome。模拟 API 的 8 组检查均通过，48 个状态无页面横向溢出，无页面异常、控制台错误或资源错误。
- 空态使用空列表。混合态含创建者、好友和两名访客。打开好友列表，输入并提交 Sam，编辑 Jamie 后按 Escape 取消。脚本校验原生确认框的完整本地化撤权提示并接受，删除截图展示 Alex 消失后的页面。原生对话框不在网页截图内。
- 目视复核后修正深色标签栏、提示遮挡和浅色占位符。按 WCAG 相对亮度计算，创建者标签文字浅色和深色分别为 6.22∶1 和 7.08∶1，删除图标分别为 4.99∶1 和 8.64∶1（使用 `--danger-text`，背景为 `--bg-page`）。

## 产品确认与独立评审

Horizon 已确认三项默认行为。移除非创建者账号会撤销账本访问权限，访客改名同步历史账目，账号名由个人资料管理，在账本中只读。

- Fable 5.1 代码评审为 SHIP，0 项 P1、5 项 P2。已修复同名访客删除误撤账号权限的问题，并补充回归测试。
- Sonnet 4.6 前端评审为 DO-NOT-SHIP，1 项 P1、3 项 P2。P1 已修复，操作按钮最小尺寸由 34 × 34 调整为 44 × 44 CSS 像素，浏览器脚本逐一检查可见操作按钮。已更新删除图标颜色、提示安全区和中英文文案。
- 留给 Horizon 评估的两项 P2 保持原状。PATCH 和 DELETE 仍允许知道账本 ID 的登录用户修改成员或撤销访问权限。重复查询 `members_view` 仍保留。
- 未做真机测试。

## 截图

每行按空态、混合、好友、自定义、编辑、删除排列。

| 语言、宽度、主题 | 空态 | 混合 | 好友 | 自定义 | 编辑 | 删除 |
|---|---|---|---|---|---|---|
| en 390 light | [empty](empty-en-390.png) | [mixed](mixed-en-390.png) | [add-from-friends](add-from-friends-en-390.png) | [add-custom](add-custom-en-390.png) | [edit](edit-en-390.png) | [delete](delete-en-390.png) |
| en 390 dark | [empty](empty-en-390-dark.png) | [mixed](mixed-en-390-dark.png) | [add-from-friends](add-from-friends-en-390-dark.png) | [add-custom](add-custom-en-390-dark.png) | [edit](edit-en-390-dark.png) | [delete](delete-en-390-dark.png) |
| en 1440 light | [empty](empty-en-1440.png) | [mixed](mixed-en-1440.png) | [add-from-friends](add-from-friends-en-1440.png) | [add-custom](add-custom-en-1440.png) | [edit](edit-en-1440.png) | [delete](delete-en-1440.png) |
| en 1440 dark | [empty](empty-en-1440-dark.png) | [mixed](mixed-en-1440-dark.png) | [add-from-friends](add-from-friends-en-1440-dark.png) | [add-custom](add-custom-en-1440-dark.png) | [edit](edit-en-1440-dark.png) | [delete](delete-en-1440-dark.png) |
| zh 390 light | [empty](empty-zh-390.png) | [mixed](mixed-zh-390.png) | [add-from-friends](add-from-friends-zh-390.png) | [add-custom](add-custom-zh-390.png) | [edit](edit-zh-390.png) | [delete](delete-zh-390.png) |
| zh 390 dark | [empty](empty-zh-390-dark.png) | [mixed](mixed-zh-390-dark.png) | [add-from-friends](add-from-friends-zh-390-dark.png) | [add-custom](add-custom-zh-390-dark.png) | [edit](edit-zh-390-dark.png) | [delete](delete-zh-390-dark.png) |
| zh 1440 light | [empty](empty-zh-1440.png) | [mixed](mixed-zh-1440.png) | [add-from-friends](add-from-friends-zh-1440.png) | [add-custom](add-custom-zh-1440.png) | [edit](edit-zh-1440.png) | [delete](delete-zh-1440.png) |
| zh 1440 dark | [empty](empty-zh-1440-dark.png) | [mixed](mixed-zh-1440-dark.png) | [add-from-friends](add-from-friends-zh-1440-dark.png) | [add-custom](add-custom-zh-1440-dark.png) | [edit](edit-zh-1440-dark.png) | [delete](delete-zh-1440-dark.png) |
