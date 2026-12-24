# 评审记录：MBTI 旧人物图下掉

- 作者：Claude Fable 5.2。评审：Claude Opus，另一个会话，只读。
- 评审对象：`a650789`，对比 `origin/main`。结论：**SHIP**，无 P1。

## P2 及处理

1. 仓库当前版本的旧截图里还看得到这些图，而仓库是公开的。确认了三张（`20261224-page-shell/after-mbti-en-1440.png`、`20261224-desktop-polish/after-mbti-intro-en-1440.png`、`2026-12-24-mbti-likert-at/after-new-result-en-1440.png`），同文件夹的其他 MBTI 截图很可能也有。处理：事实写进 `Doc/mbti.md` 和日志，截图没有删，由 Horizon 决定。
2. `Doc/mbti.md` 有一句仍说 `type` 是「图片」的键。已改。

## 评审方的其他结论

- 代码里没有残留引用：前端、`index.html`、`public`、后端、脚本、测试都搜过；聊天、个人资料、公开主页、留言板只用字母徽章；分享图不涉及 MBTI。
- 14 张截图页面完整，没有空洞或破图；删掉的样式和词条都已无人使用。
- 新断言有意义：旧页面会被「没有图片」拦下，请求检查能抓到 CSS 背景图这类加载。

## 评审方跑了什么

- `npm test` 283 项通过；`mbti-likert-check.mjs` 4 组全过。

## 限制

- 没有跑 `npm run build`，只确认现有 `dist` 里没有文件名含 mbti 的文件。
- 截图里的结果只有 INFP / INFP-T，其他类型的昵称长度没有逐个看。
- 没有检查线上：发布后 Cloudflare 或浏览器可能还缓存着旧图地址。
