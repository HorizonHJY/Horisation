# 四季拱门实施与验收

同一实现者负责前端（中）、后端（小）和测试。无数据、认证、导航、版本改动。

1. 提取 Login、Register、Sidebar 的 SVG 到 ArchMark，复用 holiday/active.js 和同一节日日历。芝加哥 3/6/9/12 月首日换季。节日覆盖 season，none 关闭，非法值回日历。仅动态导入当季图层，失败保留原图。
2. 按设计稿核对 390、1440，菜单只动三个主体。检查 CSS transform/opacity、浅深底、隐藏暂停、减少动态、不可交互、注册原图和菜单点击。
3. GET /market 保留原 HTML、状态码和 canonical。例 ?holiday=none&season=spring 仅将 og:image 与 twitter:image 换成 /market-og-spring.png。复用原 PNG 左侧和组件静帧。日期、节日及预览逻辑两端共测，避免年份漂移。无新增 API。
4. 根目录 python -m pytest tests/test_public_pages.py -q，frontend 下 npm test、npm run build、node tests/holiday-ui-check.mjs 及四季实测。检查跨年、边界、无效输入、其它分享图。不同模型只读复核，处理阻断项。证据放 PR 或单独交付，不进 git。只开一个 PR，等 Horizon 验收。
