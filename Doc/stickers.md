# 猫猫表情

17 个猫猫表情，像文字一样夹在消息里。三处能用：好友聊天、群聊、留言板（帖子和回复，包括匿名）。

## 存法

- 消息内容里存 `[cat:<id>]`，例如 `[cat:cry]`。就是普通文字，没有新表、新字段、新接口。
- 旧消息不受影响。不认识的写法（`[cat:abc]`、大写、带空格）照原样显示成文字。
- 每个表情按存的代码计入长度上限（聊天 1000 字，留言板 500 字）。留言板的计数器显示的也是这个长度。
- `id` 一旦上线就不能改名或删除，否则旧消息会变回文字。换图可以，文件名不变。
- 好友聊天里表情紧跟在链接后面时，先拆表情再认链接（`lib/chatText.js`），代码不会混进网址。

## 看到的样子

| 位置 | 显示 |
|------|------|
| 聊天气泡、帖子、回复、引用、聊天列表最后一条 | 小图，大小跟着周围文字走（`1.95em`） |
| 输入框里 | 名字，例如 `[猫猫大哭]`／`[Crying cat]`；删掉其中一个字就删掉整个（不靠按键判断，安卓键盘也行） |
| 推送通知、举报预览 | 名字；推送按收件人的语言 |

## 文件

| 文件 | 作用 |
|------|------|
| `frontend/public/stickers/cat/<id>.webp` | 图片，128 px，共约 74 KB |
| `frontend/src/lib/stickers.js` | 表情清单和顺序、代码与名字互转、插入、删除、长度 |
| `frontend/src/components/Stickers.jsx` / `.css` | 共用的显示、按钮、面板和输入框逻辑（`useStickerInput`） |
| `frontend/src/i18n/en.js` / `zh.js` 的 `stickers` | 名字 |
| `Backend/Service/stickers.py` | 推送和举报预览用的名字；`clip()` 截断文字时不切断代码 |

## 加一个表情

1. 放一张 128 px 透明底 `.webp`，文件名就是 id（小写字母）。
2. 在 `STICKERS`、两个语言文件、`Backend/Service/stickers.py` 各加一行。漏了哪一处，测试会报错。

## 测试

- `tests/test_stickers.py`：前后端名字和图片一致、推送显示名字、内容过滤不误伤、三处存取原样。
- `frontend/src/lib/__tests__/stickers.test.js`：拆分、互转、插入、删除、长度。
- `frontend/tests/cat-stickers-check.mjs`：浏览器检查和截图，三处 × 390／1440 × 浅色／深色。截图写到 `SHOT_DIR`，不进仓库。
