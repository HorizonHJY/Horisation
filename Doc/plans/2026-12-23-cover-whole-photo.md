# 群组和好去处：封面完整显示（2026-12-23）

## 需求确认

Horizon（2026-12-23）：群组和好去处的图片现在不完整，要能完整显示。截图里 WASH 标志上下被切掉，菜品图只剩中间一条。

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 群组卡片封面完整显示 | 方图、竖图、4:3 整张图在 16:9 框内，空白处模糊铺底；16:9 照常铺满 | `tests/image-crop-check.mjs`：`.gr-card__img` 三种图各一张 |
| R2 | 群组房间头图同上 | 同上；桌面 240px 宽、手机整行宽不变 | 同一脚本：`.gr-room__cover` |
| R3 | 好去处卡片封面同上 | 同上 | 同一脚本：`.pl-card__image` |
| R4 | 好去处详情大图同上 | 同上 | 同一脚本：`.pl-hero` |
| R5 | 标签在图片上层 | 「已加入」「审核中」「已满」「$$$」可见且在最上层 | 同一脚本：标签中心点的最上层元素是标签本身 |
| R6 | 集市三处表现不变 | 4:5、三分之一的默认值不变 | `photoFit.test.js` 原有断言不改；同一脚本的集市断言不改 |

不做：后端、上传、裁剪框的改动；旧图重传；没有封面时的占位图标。

## 原因

- 图片框 16:9，`object-fit: cover`，方图和竖图上下被切。
- 上传裁剪框只管新上传的封面。
- `FramedPhoto` + `lib/photoFit.js` 只接了集市、个人主页商品、首页摊位，比例写死 4:5。

## 复用审计

- 判断逻辑：复用 `lib/photoFit.js` 的 `croppedShare` / `photoFit`，只加一个上限参数。
- 组件：复用 `FramedPhoto`，加 `frame`、`maxCropped` 两个可选参数，默认值不变。
- 样式：铺底样式原先绑在 `.market-card__img`、`.market-rail__thumb` 上，改成不绑图片框的共用选择器，不复制。
- 依赖：不新增。

## 接口契约

无后端改动。

```jsx
<FramedPhoto src alt frame={4 / 5} maxCropped={1 / 3} />            // 默认，集市
<FramedPhoto src alt frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />   // 16:9，10%
```

上限 10% 由小做定，比集市严：4:3 铺满会切掉 25%，所以完整显示；裁剪框输出的 16:9 切掉 0%，照常铺满。

## 文件计划

| 文件 | 改动 |
|---|---|
| `frontend/src/lib/photoFit.js` + 测试 | `photoFit` 加 `maxCropped` 参数；导出 `COVER_ASPECT`、`COVER_MAX_CROPPED` |
| `frontend/src/components/FramedPhoto.jsx` | 加 `frame`、`maxCropped` |
| `frontend/src/index.css` | 铺底和完整显示两条规则改成共用选择器；选择器权重高于各图片框自己的 `img { object-fit: cover }` |
| `frontend/src/pages/Groups.jsx` / `Groups.css` | 卡片接入；房间头图外包一层 `.gr-room__cover` 框 |
| `frontend/src/pages/Places.jsx` | `Cover` 接入（卡片和详情共用） |
| `frontend/tests/image-crop-check.mjs` + 两张测试图 | 四处 × 三种图的断言和改前改后截图 |
| `Doc/log.md`、`CLAUDE.md`、`Doc/places.md`、`Doc/groups.md`、`frontend/tests/README.md` | 文档 |

## 验收

- 单元测试：16:9 框下 16:9 和 600×338 铺满；4:3、1:1、2:3 完整显示。
- 浏览器：390／1440 × en／zh，四处各放方图、竖图、16:9；整张图在框内、标签可见、无横向溢出、无报错。`places-ui-check.mjs` 重跑。
- `npm test`、`npm run build`。
- 截图：`Doc/fix-shots/20261223-cover-whole-photo/`，改前改后，390 和 1440，含方形标志图。

## 已知边界

- 慢网下非 16:9 的封面先按铺满显示，下载完再变成完整显示（和集市相同）。
- 版本号不在本 PR 里改。
