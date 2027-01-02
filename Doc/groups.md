# Horisation — Groups（群组）设计文档

Last updated: 2027-01-02

---

## 需求（P0）

独立建组、按用户拉人进组、群聊。**与好友关系无关** —— 不要求互为好友即可拉人（按用户 id/用户名搜索添加）。

一句话：用户可创建群，通过搜索用户名把任意平台用户拉进群，群里可实时群聊。

## 概念边界

- 独立概念：群组成员 ≠ 好友关系。拉人只校验用户存在，不校验 friendship。
- 建组者是 owner（可踢人/改群名/解散群）；成员可退出群。
- 与 `friendships` / `friend_requests` 完全解耦。

---

## 数据结构（DB）

新增两张表（追加到 `market_db.py` 的模型区 + `Doc/data_storage.md`）。

### Table: `groups`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| name | TEXT | 群名，max 50 字符 |
| owner | TEXT | 建组者 username |
| created_at | DATETIME | UTC |

### Table: `group_members`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| group_id | TEXT (UUID) | FK → groups.id (cascade delete) |
| username | TEXT | 成员 username，indexed |
| role | TEXT | `owner` / `member` |
| joined_at | DATETIME | UTC |

> `group_id + username` 唯一（一名成员在一组只能有一条记录）。owner 同时是 member 表里 role=owner 的一行。

### 群聊消息表 `group_messages`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT (UUID) | PK |
| group_id | TEXT (UUID) | FK → groups.id (cascade delete)，indexed |
| sender | TEXT | 发送者 username |
| content | TEXT | max 1000 chars |
| created_at | DATETIME | UTC |

---

## API 设计（blueprint: `/api/groups`）

| Method | Path | 说明 | 权限 |
|--------|------|------|------|
| GET | `/api/groups` | 我加入的群列表，每个带 `last_sender`、`last_sender_display`、`last_content`、`last_at` | login_required |
| POST | `/api/groups` | 建组 `{name}`，建完自动加入(owner) | login_required |
| GET | `/api/groups/<id>` | 群详情 + 成员列表 | 成员 |
| PUT | `/api/groups/<id>` | 改群名 `{name}` | owner |
| DELETE | `/api/groups/<id>` | 解散群 | owner |
| GET | `/api/groups/<id>/messages` | 群聊历史 | 成员 |
| POST | `/api/groups/<id>/messages` | 发消息 `{content}` | 成员 |
| POST | `/api/groups/<id>/members` | 拉人 `{username}` | owner |
| POST | `/api/groups/<id>/invites` | 给好友发进群邀请 `{to: [username]}`（最多 12 人） | owner |
| GET | `/api/groups/<id>/invites` | 邀请卡片要的现状 `{joined, full, name, cover_url, member_count}`；其他人、被归档或解散的群一律 404 `GROUP_NOT_FOUND` | 成员、被邀请的人 |
| POST | `/api/groups/<id>/join` | 加入 `{message?, invited?}`；被群主邀请过的人直接进，不看群是否私密、仅限邀请 | 登录 |
| POST | `/api/groups/<id>/read` | 标记这个群已读（`group_members.last_read_at`） | 成员 |
| DELETE | `/api/groups/<id>/members/<username>` | 踢人 / 退出 | owner 踢人；本人可退出 |

入参校验：群名非空且 ≤50；消息非空且 ≤1000；username 必须存在且非本人（拉人）。

---

## 拉人的两种方式（2027-01-02）

群主在「邀请好友」里自己选，默认按人数定，都能改：

| 方式 | 默认用在 | 走的接口 | 对方 |
|------|------|------|------|
| 直接拉进群 | 50 人以内（含 50） | `POST /members` | 马上在群里，可以自己退 |
| 发送邀请 | 超过 50 人 | `POST /invites` | 私聊里收到 `[sys:group_invite]` 卡片，点「加入」才进群 |

- 邀请记在 `group_join_requests`，`status='invited'`；进了群就用掉（改成 `accepted`），被移出的人要重新邀请。重复邀请不会多一条记录。
- 加入时服务器重新查：真的有邀请、群还在、没满、双方没有拉黑。卡片加入时带 `invited: true`，邀请用过了就回 404，不会变成一条普通的入群申请。之后解除好友不影响已发的邀请。
- 卡片只存群 id 和当时的群名，显示时再问现状：加入 / 打开 / 人满了 / 已失效。加入只能靠点卡片，不能靠链接，否则一个网址就能把人拉进群。
- 卡片和分账、游戏房间的邀请共用 `chat_invites.py` 和 `InviteCard.jsx`。
- 浏览器检查：`frontend/tests/group-invite-live.mjs`，由 `.github/workflows/invite-live.yml` 跑。

---

## 前端设计

- 2026-12-28 起没有单独的群组页，群和好友在同一个「聊天」里（`/friends`）。`/groups`、`/groups?g=<id>` 会转过去。
- `frontend/src/pages/Groups.jsx` 只留右边那一栏的内容：群聊、找群、建群；列表在 `Friends.jsx`，两边共用的头部、菜单、发送按钮在 `components/ChatParts.jsx`。
- 成员、邀请、群设置、群资料、退出或归档都在群聊右上角的 `···` 里；入群申请在列表第一行的「请求」里。
- 新消息走 socket `group_message`，前端收到后重新拉列表和消息。

---

## 注意事项

- 所有校验放 controller 层，返回 `ok:false` + `error`
- 越权操作（非成员读群、非 owner 踢人）返回 403
- 删除群时级联删除 `group_members` + `group_messages`
- 拉人前校验用户存在且 `is_active`

## 封面显示（2026-12-23）

- 2027-01-02 起群头像用圆形取景裁剪（共用 `ImageCropModal`，`aspect={1} round`），能缩小到整张图都在圆里，空白处是同一张图的模糊版，一起存进图片。聊天列表、聊天顶部、群卡片和群资料都显示成圆的。以前的封面不用重传：16:9 的在聊天列表里只露中间，方的四个角被圆切掉，重新选图就能放下整张。
- 找群的卡片和群资料里的封面，图片框都是 16:9。形状接近的封面铺满；铺满会切掉超过 10% 的（4:3、方图、竖图）改为完整显示，空白处用同一张图的模糊版铺底（共用 `FramedPhoto`，传 `COVER_ASPECT` / `COVER_MAX_CROPPED`）。
- 在浏览器里按图片真实宽高判断，不改上传和后端，旧封面不用重传。
- 「已加入」「审核中」「已满」标签在图片上层；没有封面时仍是占位图标。
