# 好友发现 + 加好友入口：侦查与最小实施方案

日期：2026-12-05。范围：当前工作树静态代码侦查；只新增本文档，不改业务代码、不 commit、不读取用户记录或凭据。下列行号均为侦查时的代码位置。没有运行页面、调用接口或统计生产数据，功能结论是代码层面的。

## 一、现状与证据

### 1. 加好友并非只有用户名搜索，但主要发现入口依赖搜索

- `frontend/src/pages/Friends.jsx:1124`：Add 区域搜索表单；至少 2 字符，调用 `GET /api/friends/users?q=...`（1130）；提示明确支持 username 或 name（1134）。结果展示头像、显示名、username、好友/已发送/加好友状态（1146–1169）。
- `Backend/Controller/friends_controller.py:38`：搜索需要登录，排除自己和 inactive 用户；`Backend/Controller/market_db.py:549`：username/display_name 模糊查询，最多取 20 条，再由控制器过滤。
- 发送请求是 `POST /api/friends/requests`，JSON `{to_user: username}`，可附 `message`；前端 `Friends.jsx:566`，后端 `friends_controller.py:51`。成功返回 201 与 request；自己、已有好友、双方任一方向 pending 均被拒绝（`market_db.py:1925`）。接受/拒绝是 `PUT /api/friends/requests/:id`，body `{action: 'accept'|'reject'}`（控制器 98）。
- 非搜索入口已存在：Friends 联系人菜单（`Friends.jsx:838`）、非好友聊天栏（1226）；账单和旅行成员组件 `MemberChips.jsx:20`、47，分别在 `BillSplit.jsx:100`、`TravelPlanner.jsx:755` 使用。因此不能报告“完全只能搜索”。

### 2. Market 有两个层级，均没有直接加好友按钮

- 商品卡卖家行 `Market.jsx:483`、商品详情卖家行 742，调用 openSeller；1714 导航到 `/market/u/:username`。
- 该路线显示 `SellerModal`（887、2022）；头部有头像/名字、View Profile（899）和 Message（908），没有 Add friend。
- View Profile 在 2032 导航 `/u/:username`；UserProfile 同样没有好友状态或加好友逻辑。
- 不是只能去 Friends 搜索：Market 的 Message 经 `handleReachOut`（1929–1954）直接打开 `/friends` 指定对象聊天，聊天栏已有 Add friend。现有绕行是“Message → 聊天中加好友”，不要求重新搜索。
- Market 1592–1601 已为登录用户加载 friendsMap，但仅好友列表不足以区分双向 pending。

### 3. Message Board 已能点头像到主页；缺的是目的页加好友动作

- `/feedback` 路由在 `App.jsx:520`，页面是 `Feedback.jsx`。
- `Feedback.jsx:68` 的 MsgCard 通用于主帖与回复；76–80 的头像已经是按钮，77 导航 `/u/` + `m.username`。头像不是不可点击，也不需要新增作者字段。
- 帖子模型 `market_db.py:114` 有 username、display_name、content、reply_to_id、thread_id 等；`feedback_controller.py:31` 返回主帖/预览回复，47、22 补头像；97 的完整回复接口也补头像。作者 canonical username 已在前端使用。
- `feedback_db.py` 实际是 AI reading feedback，不是留言板存储，勿改错文件。
- `/feedback` 可游客浏览；`/u/:username` 是 PrivateRoute（`App.jsx:536`），公开资料 API 仍需要登录（`auth_controller.py:525`）。所谓 public 指公开字段，不是免登录接口。

### 4. UserProfile 内容与 MemberChips 复用现状

- `UserProfile.jsx:153`：头像、显示名、等级/老用户标识、MBTI、交易评分、bio；226 的操作区仅本人 Edit 和 Copy Link。
- 240：条件显示宠物及互动；267：在售商品；339：交易评价、待评价交易和个人留言墙。个人留言墙与 Message Board 是不同功能。
- 没有导入 MemberChips，没有 `/api/friends/*` 请求或好友状态。公开资料 API `auth_controller.py:534` 只返回公开身份/等级等，没有 relationship。
- `MemberChips.jsx:14` 加载好友列表，20 发送请求，47 控制按钮。可以抽取动作，但不能原样抽取逻辑：25 把“请求已发送”加入 friends Set，把 pending 当成好友；未查询 sent/incoming；47 还把 `is_owner` 排除，导致其他成员无法从这里加创建者。is_owner 是这个界面的现有规则，不应成为通用按钮规则。

### 5. 后端没有找到通用好友推荐

检查 friends_controller 全部路由、friendship/request 数据函数及 Backend/frontend/src 中共同好友/可能认识/推荐相关关键词，未找到好友推荐 API、共同好友候选计算或对应 UI。

易混淆项：`market_db.py:2996` 的 get_candidate_buyers 是交易买家候选（涉及商品的聊天对象，空时用已有好友），不是“可能认识的人”，不能直接当好友推荐。

## 二、最小实现方案（均为建议，未实现）

### 1. 通用 AddFriendButton：复用动作，正确拆分状态

建议新增 `frontend/src/components/AddFriendButton.jsx`，参数 username、compact、反馈回调；以 canonical username 为唯一身份，不用 display_name。组件只承担展示和动作，由页面级共享 hook/provider 提供关系快照；不要每个帖子/按钮独立请求三次接口。

可完全使用已有 API：

- 好友：`GET /api/friends/list`（控制器 116）。
- 我发出的申请：`GET /api/friends/requests/sent`（91）；结果包含历史记录，必须只取 status=pending，现有 `Friends.jsx:365` 已这样做。
- 收到的申请：复用 `useNotifications().friendRequests`（`App.jsx:76`、119），或页面级 `GET /api/friends/requests/pending`（控制器 83）。
- 状态：自己不展示；未登录不主动加载受限接口；loading/加载失败不误显示可发送；好友显示“已是好友”；outgoing 显示“已发送”；incoming 显示“处理申请”（最小方案去 Friends 请求区，或调用已有 PUT 接受）；陌生人显示“加好友”；发送中禁用。
- 成功只写 outgoing pending，不写 friends；重复申请/已是好友的响应触发快照刷新；失败保留重试。按登录账号隔离/清空缓存；同一用户名在多个帖子上即时同步；返回页面及 friend_accepted 后刷新，避免跨页面状态陈旧。已有 socket 接入可参考 `App.jsx:200`、`Friends.jsx:470`。
- 先替换 MemberChips 的请求/状态代码，再用于下面两处。是否保留 MemberChips 隐藏创建者的规则可独立决定，不影响本需求。

### 2. Market 和统一主页

- **必要且最小**：`UserProfile.jsx:226` 操作区插入 AddFriendButton(username)。原有 `isMe` 在145，身份由 useAuth 提供。该改动同时让 Market → View Profile、留言板头像 → Profile 两条路径能直接加好友。
- **建议一起做**：`Market.jsx:908` 的 Message 按钮旁加同一组件，传 seller.username；挂载点在 2023 的 SellerModal，可传共享关系状态。这样用户无需先点 View Profile。
- 不改发请求后端，不改变 Message 可给非好友发私信的行为。游客打开 Market 不加载好友状态，主动点动作再走现有登录提示（`api.js:18`、41）；不通过后台自动请求触发登录弹窗。

### 3. Message Board 头像入口

- **最小交付，不必改 Feedback**：保留 `Feedback.jsx:77` 现有导航，在 UserProfile 加按钮即可完成“点作者头像 → 加好友”，无新增 API、无帖子 schema 改动。
- **可选就地一键**：在 MsgCard 作者行 `Feedback.jsx:81–88` 加紧凑 AddFriendButton，与头像按钮并列，绝不嵌套按钮；339 的 sharedProps 或共享 hook 传状态，覆盖主帖和回复，同作者重复出现共享 pending。
- 不建议首版新建作者弹层：增加焦点管理/关闭交互，却不是实现当前目标的必要项。若用户明确要求点头像直接弹出加好友菜单，再单独做。
- 若触及导航，将 username 用 encodeURIComponent 编码；不是为此新增后端字段。

## 三、好友推荐：现有数据能做什么

### 首选：共同好友（好友的好友）

`market_db.py:1728` Friendship 用排序后的 user_a/user_b 表示无向边，1973 已支持取得某人的直接好友。因此无需新增资料字段，即可在服务器做两跳候选。

建议新增 `GET /api/friends/suggestions?limit=10`（名称是提案，不是现有接口），在 friends_controller.py 中加登录路由、market_db.py 关系函数区加批量查询：

1. 取自己的邻居，两跳得到候选；无向边两个方向都处理。
2. 排除自己、直接好友、inactive/不存在用户、任一方向 pending。
3. 每个候选按不同共同好友数排序，username 作稳定并列排序；limit 设服务端上限。用集合/批量 SQL 聚合，避免逐人读取整个好友列表的 N+1。
4. 仅返回 username、display_name、avatar_url、mutual_count；首版无需暴露共同好友姓名或整张关系网。
5. Friends Add 区域 `Friends.jsx:1124` 搜索框下增加推荐列表，复用按钮；无候选显示空态/搜索，不冒充随机用户为“可能认识”。不引入 AI、向量、定时任务或新表。

### 其他可行信号及限制

- **同账单/同行程**：BillMember (`bill_db.py:49`) 与 TravelPlanMember (`travel_db.py:58`) 有真实 username；创建者在各自主记录 created_by，不在成员表，需要并入（travel_db.py:196 已这样做）。可作为二期或冷启动补充，只使用本人已加入的账单/行程成员；不是同校证据。BillParticipant（bill_db.py:63）的 name 是展示名，不能当账号关联。
- **已聊过但非好友**：已有 `/api/friends/conversations`（friends_controller.py:130）返回身份及 is_friend；可先纯前端增加“聊过的人”区域，但不等于真正共同好友推荐，也不应扫描私信内容来猜现实关系。
- **留言板活跃作者**：有 username，但活跃不等于认识；若采用应标“社区成员”，不是“可能认识”，默认不加。
- **同城**：User 仅有 address/postal_code（market_db.py:47），没有规范 city/country 字段；这类联系人信息不在 public 响应，已有好友联系人权限另行控制（friends_controller.py:158）。不要从地址/邮编或 bio 擅自推断城市；若要同城，需要独立可公开、可选择的城市字段和规则。
- **同校/同学**：当前 User 模型（market_db.py:32–51）及资料更新白名单（559）没有 school/university/班级字段；代码检索未找到结构化同校来源。需要新增资料与用户选择，不能假定有学校数据。

## 四、分阶段与工作量

估算按熟悉仓库的工程师、含针对性验证，不含部署等待/产品反复；不是实测工时。

1. **阶段 A：纯前端入口 + 状态正确**：通用按钮/共享关系快照、MemberChips 迁移、UserProfile、SellerModal；留言板沿现有头像导航受益。约 1–1.5 人日；无需后端改动。
2. **阶段 A 可选：留言板就地按钮**：主帖/回复共用，验证多作者/同作者状态与游客行为。约 0.25–0.5 人日。若只需头像→主页路径，则不做。
3. **阶段 B：真正的共同好友推荐**：后端批量两跳查询/API + Friends 推荐区 + 空态/关系刷新。约 1–2 人日；使用现有表，通常不需迁移。
4. **阶段 C 可选**：同账单/同行程冷启动约 0.5–1 人日；“聊过的人”纯前端区域约 0.25–0.5 人日。同城/同校需独立需求和 schema，不纳入首版估算。

验证清单：自己/好友/陌生人/双向 pending；发送后刷新仍显示已发送；对方接受后更新；重复点击、失败重试；游客浏览不弹登录、主动动作可登录；Market 两种资料入口；留言板主帖/回复；共同好友图的无向边、去重、排序、排除 inactive/已有好友/pending、无候选；推荐响应不返回联系人信息。

## 五、未知与需要拍板的产品选择

- **代码无法证明**：当前线上版本是否与工作树一致；活跃用户数量、好友图密度、两跳覆盖率；成员记录覆盖率。未读取个人数据或运行生产统计，不能保证共同好友方案一定有足够推荐。
- **建议默认，可由用户调整**：首版共同好友、无候选不强行填充；只显示共同好友数量、不显示姓名。
- **需要产品确认**：是否接受把共同好友数量作为推荐理由；冷启动是否允许同账单/同行程或“聊过的人”；留言板只要“点头像进主页加好友”，还是一定要原地按钮/弹层。
- 同城/同校没有现成可靠结构化数据；若选择它们，需要另开资料采集/可见性需求，不应阻塞阶段 A。

## 六、交付边界

本次仅新增 `Doc/friend-discovery-plan.md`。没有修改应用代码、数据库、配置或既有文档；没有 commit。未启动构建/自动测试：本次无代码变更，结论来自逐段静态阅读和代码搜索。
