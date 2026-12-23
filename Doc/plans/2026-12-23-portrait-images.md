# 竖版图片显示：4:5 铺满 + 上传裁剪（2026-12-23）

## 需求确认

Horizon 原话（2026-12-23）：「4:5 加铺满把 因为大部分人都是手机拍摄，然后群组好去处的包括个人头像上传 让用户做裁剪」。

| # | 需求 | 预期结果 | 验证方法 |
|---|---|---|---|
| R1 | 集市商品卡片的图片框为 4:5，图片铺满 | 竖拍照片在卡片里基本完整；不留空白 | `tests/image-crop-check.mjs`：`/market` 在 390／1440 下 `.market-card__img` 宽高比 0.8，`object-fit: cover` |
| R2 | 首页今日摊位同样 4:5 铺满 | 同上 | 同一脚本：`/home` 的 `.market-rail__thumb` 宽高比 0.8 |
| R3 | 头像上传前可裁剪（1:1） | 选图后弹出裁剪框，确认后头像即所选范围 | 同一脚本：`/profile` 选 600×900 图，预览为正方形，上传请求体为裁好的 JPEG |
| R4 | 群组封面上传前可裁剪（16:9） | 建群／编辑表单选图后弹出裁剪框 | 同一脚本：`/groups` 新建表单，预览宽高比 16:9，方向键可移动范围 |
| R5 | 好去处封面上传前可裁剪（16:9） | 新增／编辑表单选图后弹出裁剪框 | 同一脚本：`/places` 表单，默认取中段、拖动后取顶部、Escape 不保留文件 |
| R6 | 裁好的封面在展示处不再被二次裁切 | 群组房间头图、好去处详情大图与裁剪比例一致 | 样式审查：`.gr-room__cover` 16:9；`.pl-hero` 无高度上限 |

不做：转租卡片、商品详情弹窗、聊天图片、导出长图、对已上传图片的批量处理、集市商品上传时的裁剪。

## 复用审计

- 弹窗：复用 `components/Modal.jsx`（焦点陷阱、Escape、滚动锁）。
- 上传与校验：三个页面原有的类型／大小校验和 `api.upload` 不变；后端 `r2_manager.validate_image` 不变（裁剪结果是 `.jpg`，≤1600px 宽，远小于 5 MB）。
- 依赖：不新增。按 `constitution/dependencies.md` 第 2 条，裁剪几何（约 60 行）自己实现并写测试，导出用 Canvas `drawImage` + `toBlob`。

## 接口契约

无后端改动。前端新增组件契约：

```jsx
<ImageCropModal file={File} aspect={16 / 9} round={false} maxWidth={1600}
  onCancel={() => {}} onConfirm={(croppedJpegFile) => {}} />
```

## 文件计划

| 文件 | 改动 |
|---|---|
| `frontend/src/lib/cropMath.js` + 测试 | 新增：`cropRect`、`clampCenter`、`panBy`、`outputSize`、`croppedName` |
| `frontend/src/components/ImageCropModal.jsx` / `.css` | 新增：共用裁剪弹窗 |
| `frontend/src/pages/Profile.jsx`、`Groups.jsx`、`Places.jsx` | 选图后先进裁剪，再走原有预览／上传 |
| `frontend/src/index.css` | `.market-card__img` 1:1 → 4:5；`.market-rail__thumb` 4:3 → 4:5 |
| `frontend/src/pages/Groups.css`、`Places.css` | 展示框与 16:9 裁剪一致 |
| `frontend/src/i18n/en.js`、`zh.js` | `crop.*` 六个键（共享文件，本 PR 唯一修改者） |
| `frontend/tests/image-crop-check.mjs`、`places-ui-check.mjs` | 新增浏览器检查；好去处检查补上裁剪确认一步 |

## 风险

- 首页今日摊位在 1440 下由约 405px 高变为约 550px 高，下方模块下移。属于所选方案的直接结果。
- 横拍照片在 4:5 框里左右被裁得比以前多。
- iOS 上 Canvas 导出会按 EXIF 方向绘制（现代 WebKit 默认行为）；双指缩放需真机确认。
- 选图后会清空文件输入框的值（这样同一张图可以再选一次重新裁剪），输入框显示「未选择文件」，以预览为准。

## QA dry run

```sh
cd frontend
npm test
npm run build
PLAYWRIGHT_MODULE=/abs/path/to/playwright/index.mjs node tests/image-crop-check.mjs
```

预期：178 项单测通过；构建通过；浏览器检查 4 行全部 PASS，rail／card 列为 0.800，place／group 列为 600×338，avatar 列为 600×600。
