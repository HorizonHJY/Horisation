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
| 输入框里 | 小图，`1.55em`，和文字排在一行（做法见下一节） |
| 从输入框复制出去、读屏 | 名字，例如 `[猫猫大哭]`／`[Crying cat]`；粘贴回输入框又变回小图 |
| 推送通知、举报预览 | 名字；推送按收件人的语言 |

## 输入框里怎么显示小图

输入框（`<input>`／`<textarea>`）只能放字符，放不了图片。所以在输入框里，一个表情就是**一个字符**：Unicode 私用区从 `U+EE00` 起，按 `STICKERS` 的顺序排。字体 `cat-stickers.woff` 把这些字符画成对应的猫。

- 对浏览器来说它就是一个普通的字，所以拼音输入、光标、选中、删除、撤销都是原生的，没有改写，也不会删掉半个。
- 这个字符只在输入框里用，发送时换成 `[cat:<id>]`，不会存进消息。
- 选表情用 `execCommand('insertText')` 插入，这样能撤销。手机上输入框没有焦点（表情面板占着键盘的位置），改成直接改内容。
- 正在打拼音时选表情，先把没打完的字母留下，再插入。
- 复制和剪切时换成名字，因为别的地方没有这个字体。粘贴时，中英文名字和 `[cat:…]` 代码都换回小图，其余只留纯文字。
- 字体里是彩色矢量（COLR v0，Safari、Chrome、Edge、Firefox 都支持），约 115 KB，第一次打开面板时才下载。`unicode-range` 限定了范围，不影响别的字。
- 系统禁用网页字体时（例如 iPhone 的锁定模式），输入框里会显示成方框，发出去仍然正常。

## 文件

| 文件 | 作用 |
|------|------|
| `frontend/public/stickers/cat/<id>.webp` | 图片，128 px，共约 74 KB |
| `frontend/src/lib/stickers.js` | 表情清单和顺序、代码／字符／名字互转、长度 |
| `frontend/src/components/Stickers.jsx` / `.css` | 共用的显示、按钮、面板和输入框逻辑（`useStickerInput`） |
| `frontend/src/components/cat-stickers.woff` | 输入框用的字体，由脚本生成，不要手改 |
| `scripts/build_sticker_font.py` | 从图片生成字体；需要 fontTools、Pillow、numpy、opencv-python-headless |
| `frontend/src/i18n/en.js` / `zh.js` 的 `stickers` | 名字 |
| `Backend/Service/stickers.py` | 推送和举报预览用的名字；`clip()` 截断文字时不切断代码 |

## 加一个表情

1. 放一张 128 px 透明底 `.webp`，文件名就是 id（小写字母）。
2. 在 `STICKERS`、两个语言文件、`Backend/Service/stickers.py` 各加一行，新的加在最后。
3. 运行 `python scripts/build_sticker_font.py` 重新生成字体。换图、调顺序也要跑。

漏了哪一步，测试会报错。

## 测试

- `tests/test_stickers.py`：前后端名字和图片一致、字体和图片及顺序一致、推送显示名字、内容过滤不误伤、三处存取原样。
- `frontend/src/lib/__tests__/stickers.test.js`：拆分、互转、长度。
- `frontend/tests/cat-stickers-check.mjs`：浏览器检查和截图，三处 × 390／1440 × 浅色／深色。电脑宽度还会测输入框：拼音、前后和中间打字、选中、删除、撤销、复制剪切粘贴、回车、字数上限。真手机的键盘测不了，要用真机看。截图写到 `SHOT_DIR`，不进仓库。
