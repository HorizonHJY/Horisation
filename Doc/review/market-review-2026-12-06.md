# Market 板块代码评审 — 2026-12-06

只读评审。范围:`git diff 9b4f27e^..HEAD` 中的 Market 相关 commit(25081c6 funnel、9b4f27e 封面占位、af61b87 PWA 存图、46f7bce/4ae7034/785efbb/02e97b7 聊天卡片、f785b45 公开 profile、ab438c6 pause/relist、1255347 reserve-for-buyer、5036bbd paused overlay + bulk),以及当前版本 `Backend/Controller/market_controller.py`、`market_db.py`(Market 部分)、`frontend/src/pages/Market.jsx`、`Friends.jsx`(商品卡片部分)、`app.py`(OG 分享卡)、`friends_socket.py`(chat_send)。

严重度:P0 = 安全/数据丢失,P1 = 功能错误,P2 = 体验/一致性,Nit = 风格。行号以 HEAD(5036bbd)为准。

## 验证方法

- 静态通读以上文件,逐 commit 看 diff。
- 动态验证:把 `_data/market.db` 用 `sqlite3 .backup` 拷到 `/tmp`,用一个临时 launcher 把 `market_db.engine/Session` 指向该副本、把 `xp_db.award` 打成空操作,`LOCAL_DEV=1` 在 5102 端口起后端,用 curl 以 horizon / ann / ben / 游客四种身份打接口。开发库 `_data/market.db` 前后 sha1 一致(`ce404f29…`),未被写入;5100 端口的开发服务未动;临时文件已删。
- 下文标 **[已验证]** 的结论来自 5102 上的实际请求;标 **待确认** 的是从代码推断、未能或不便验证的。

## 总体

- 权限边界基本守住了:bulk 对他人 listing 一律报 `not_found` 且不会删(**[已验证]**);`/funnel`、`/buyers` 非卖家 403(**[已验证]**);`reserved_for` 对第三方和游客打成 `null`(**[已验证]**);paused 存根只给 6 个字段(**[已验证]**);bulk 的 ids 非字符串 / 超过 100 条都 400(**[已验证]**)。
- 没有发现 P0。
- 主要问题集中在 **状态机没有在 DB 层收口**(mark sold 可重复、可从 paused 直接 sold、restore 不处理 Deal)、**聊天系统卡片可被普通消息伪造**、以及 **编辑接口校验与创建接口不对齐**。
- 各 commit 中未发现 `console.log` / `print` / `TEMP` 等调试残留(唯一的 `console.log` 在 `PushPromptBanner.jsx`,有 `__ARCHBAY_PUSH_DEBUG` 门控,不属于 Market)。但 `listing_funnel` 的 docstring 里留着一段给 Codex 的规划笔记,见 Nit。

---

## P1 — 功能错误

- `[P1] Backend/Controller/market_controller.py:480-502` + `market_db.py:1339-1351, 2923-2932` — **Mark Sold 可以重复执行,每次都新建一条 Deal** — `market_db.mark_sold` 不检查当前状态,`create_deal` 不查重;`buyer` 省略时回落到 `reserved_for`,而 `mark_sold` 又特意保留 `reserved_for`,所以同一 listing 连打两次 `/sold` 就产生两条 open deal,买家的「待评价」里出现两条同一商品 **[已验证:deals=2,ben 的 pending=2]**。两个请求并发时也会撞到同一路径(`before` 读 + `mark_sold` 写之间无锁)。XP 虽然按 listing 去重了,但 Deal / 评价提示没有。 — **建议**:`mark_sold` 的查询加 `status.in_(['active','reserved'])`,已 sold 返回 False → 路由回 409;`create_deal` 先查 `(listing_id, seller, buyer, status='open')`,存在则直接返回已有的。
- `[P1] Backend/Controller/market_db.py:1339-1351` — **paused 商品可以通过 API 直接标记 sold** — UI 在 paused 态隐藏了 Mark Sold(Market.jsx:582-588、950-955),但 DB 层 `mark_sold` 不过滤状态,`paused → sold` 合法 **[已验证]**。违背 ab438c6 的设计("paused 不提供 reserve/sold")。 — **建议**:同上一条,状态过滤放进 `mark_sold`,让单项 / 并发 / 未来的 bulk 都走同一规则(和 `pause_listing`/`unpause_listing` 在 DB 层过滤 status 的做法保持一致)。
- `[P1] Backend/Controller/market_controller.py:587-595` + `market_db.py:1353-1363` — **restore 一个带 Deal 的 sold 商品后,Deal 仍是 open** — restore 清了 `reserved_for`,但 `deals` 表不动,买卖双方的「待评价」继续显示一笔已被撤销的交易,双方仍可互评 **[已验证:restore 后 deal.status 仍为 open]**。 — **建议**:restore 时把该 listing 下 `status='open'` 且双方都未评价的 deal 置为 `closed`(或新增 `cancelled`),已有一方评价的则保留并提示;`get_pending_deals_for` 顺手过滤 listing 已 active 的 deal 作为兜底。
- `[P1] Backend/Controller/friends_socket.py:51-71` + `frontend/src/pages/Friends.jsx:117-131, 222-227` — **普通聊天消息可以伪造 `[sys:reserved]` / `[sys:interest]` 卡片** — `on_chat_send` 只校验非空和 ≤1000 字,任何用户发一条以 `[sys:reserved]{"listing_id":…,"buyer":"<对方>",…}` 开头的文本,对方就会看到一张正式的「Reserved for you」绿卡,标题、价格、缩略图全由发送方编;伪造的 `[sys:interest]` 还会被 `_get_funnels` 计入 contacts(`market_db.py:1196-1203`,只要 sender ≠ seller 且 room 匹配)。 — **建议**:`on_chat_send` 对 `content.startswith('[sys:')` 直接 `chat_error` 拒绝(这些前缀只允许服务端写入);有图片等其它服务端前缀的也一并列入白名单检查。
- `[P1] Backend/Controller/market_controller.py:393-440` — **编辑接口没有和创建接口对齐的校验** — 创建拒绝 `price < 0`、要求 title/description 非空、前端 `maxLength=100`;编辑接口 `fields['price'] = float(...)` 不检查符号,`title` 不限长也允许清空 **[已验证:price=-5、500 字 title 均 200 并落库]**。后果直接进 OG 分享卡(`app.py:238`,实际输出 `og:title="xxxx… · $-5"`)和 Browse 卡片。 — **建议**:抽一个 `_validate_listing_fields()` 给 create/update 共用:`price >= 0`、`original_price >= 0`、`title.strip()` 非空且 `[:100]`、`description.strip()` 非空、`delivery_fee >= 0`。
- `[P1 待确认] Backend/Controller/market_controller.py:95-131, 817-823` + `market_db.py:921-937, 1111-1119, 1238-1243` — **reserved 商品对除卖家外的所有人从 Browse、公开 profile、Home rail 消失** — Browse 只查 `status='active'`,`get_reserved_listings_for_buyer` 已退化为固定返回 `[]`,公开 profile 的 `get_active_listings_by_user` 也只取 active **[已验证:reserve 后 ben 的 Browse 和 horizon 的公开列表都没有该商品]**。但 `reserve_listing_route` 的 docstring 写的是 "so other buyers see it is held",Market.jsx 为买家侧准备了「Reserved / Reserved for you」徽章 + Message Seller 按钮(ListingCard:632-650、Detail:988-1001),这些 UI 现在只有通过聊天卡片或分享直链才到得了;被保留的买家也找不到入口(只能靠 `[sys:reserved]` 卡片)。 — **建议**:先定产品意图。若 reserved 应该可见,Browse / rail / `get_active_listings_by_user` 改为 `status.in_(['active','reserved'])` 并按 active 优先排序;若不应可见,删掉买家侧 reserved UI 并修 docstring。
  - **决定 2026-12-06(Horizon)**:保持现状。reserved 商品不对所有买家可见,只有卖家和被预留的买家通过聊天卡片或直链看到;买家侧 reserved 卡片保留,docstring 与死代码留待后续清理。

## P2 — 体验 / 一致性

- `[P2] frontend/src/pages/Friends.jsx:222-262` — **`[sys:reserved]` 卡片是静态快照,商品 unreserve / sold / relist / 删除后依旧显示「Reserved for you」** — interest 卡片通过 `useListingSnapshot`(144-159)拿到实时状态来决定卖家按钮,reserved 卡片没有接这条链路,所以 seller 释放预留后买家那边仍是一张绿卡。 — **建议**:reserved 卡片同样调 `useListingSnapshot(d.listing_id)`;当 `listing.status !== 'reserved' || listing.reserved_for !== d.buyer` 时把标题改灰并写「No longer reserved」/「Sold」;snapshot 为 null(已删除)时写「Listing removed」。interest 卡片同理可以在 snapshot 为 null 时提示,而不是点进去吃一个 404 toast 再被弹回 `/market`。
- `[P2] Backend/Controller/market_db.py:1152-1172` + `market_controller.py:771-779` — **paused 商品的 click / interest 仍被 funnel 计数** — `record_click` 只检查 listing 存在,不看 status;`send_interest_route` 只拦 `sold`。前端虽然在 paused 存根上跳过了 click(Market.jsx:672),但接口层不拦 **[已验证:游客对 paused 商品 POST /click 返回 `counted:true`;ann 对 paused 商品 POST /interest 返回 201 并写入聊天]**。paused 商品被人「表达兴趣」会在卖家聊天里出现一张可点的 interest 卡,卖家点 Reserve 又会被 `_pause_one` 规则挡住,体验割裂。 — **建议**:`record_click` 的 `s.get(Listing)` 之后加 `status in ('active','reserved')` 才计数;`send_interest_route` 把 `status not in ('active','reserved')` 一律 400。
- `[P2] frontend/src/pages/Market.jsx:2190-2217, 2367, 2574` — **select mode 的 `selectedIds` 可能含已不存在的 id,计数与实际不一致** — `selectedIds` 只在退出 select mode 时清空;`loadMine()` 重拉(visibilitychange、另一处删除、另一端操作)后被删掉的 id 仍留在集合里。结果:确认框标题 `Delete ${selectedIds.size}` 大于实际会删的 `bulkCounts.delete`(来自 `selectedListings`);`runBulk` 用 `[...selectedIds]` 发请求,服务端把这些 id 报成 `not_found` → toast 显示「skipped (not yours)」,对自己的商品说"不是你的"很突兀;`Select all` 的 disabled 判断 `selectedIds.size === myListings.length` 也可能在没全选时成立。 — **建议**:`setMy` 之后同步 `setSelectedIds(prev => new Set([...prev].filter(id => rows.some(l => l.id === id))))`;`runBulk` 从 `selectedListings.map(l => l.id)` 取 ids;确认框标题用 `selectedListings.length`。
- `[P2] Backend/Controller/market_controller.py:817-879` — **Reserve for 可以把 `[sys:reserved]` 卡片推进任意用户(非好友、从未聊过)的私聊** — 只校验 `db_get_user(buyer)` 存在 **[已验证:horizon 与 ben 无 friendships 记录,仍成功写入 `horizon:ben` room 并触发 push]**。这和 `chat_send` 本身不校验好友关系是一致的,所以不算越权,但卖家由此多了一条向任意用户发推送 + 投递卡片的途径。 — **建议 待确认**:若产品上聊天本就允许非好友互发,保持现状即可;否则 reserve 的 buyer 限定为「与该 listing 有 `[sys:interest]` 记录或是好友」(`get_candidate_buyers` 已经算出这个集合,可复用)。
- `[P2] frontend/src/pages/Friends.jsx:772-781, 945-957` + `Market.jsx:2256` — **一次「Message Seller」产生两条内容重复的消息** — 发送时先 POST `/interest` 落一张系统卡片(标题 + 价格),再把预填文本 `I'm interested in: {title} — $xx` 作为普通消息发出,卖家看到卡片和文字各说一遍。另外 `interest` 接口返回的 `message` 被丢弃,只靠 socket 回显;socket 断开时买家本地看不到卡片,刷新才出现。 — **建议**:预填改成空或一句不重复卡片信息的开场白("Hi! Is this still available?");`/interest` 成功后把返回的 `msg` 直接 `setChatHistory` 追加(socket 回显再按 id 去重)。
- `[P2] frontend/src/pages/Market.jsx:1013-1018` — **funnel 文案中英混用,且「浏览」与已有的 view_count 语义冲突** — 卡片同时显示 `👁 12`(view_count,详情打开次数)和 `3 次浏览 · 5 次点开 · 1 次联系`(impressions = rail 曝光);两个「浏览/view」指不同东西,卖家无法分辨,而且整页其它文案是英文(PRODUCT.md:界面语言英文)。 — **建议**:改为 `3 shelf views · 5 opens · 1 contact`,或在 `title` 属性里写清定义;考虑在 funnel 旁隐藏 view_count 避免双计数视觉。
- `[P2] Backend/Controller/market_controller.py:379-380` — **paused 存根的 `seller_display_name` 永远是 `None`** — `_listing_to_dict` 的键是 `seller_display`(market_db.py:655),存根取 `seller_display_name` 取不到 **[已验证:返回 `"seller_display_name": null`]**。当前占位 UI 不渲染卖家所以看不出来,但任何后续用到这个字段的地方都会拿到空。 — **建议**:键改成 `seller_display`,或在存根里明确不含卖家显示名。
- `[P2] app.py:216-231` — **已删除商品的直链对人类访客返回裸 404 HTML,而不是 SPA** — 非爬虫访问不存在的 `/market/l/<id>` 直接得到一个无样式的「Listing not found」页 **[已验证 404]**,而 SPA 内部对同样情况是 toast + 回到 `/market` 并保留筛选。 — **建议**:`listing is None and not _is_share_crawler()` 时仍返回 `index.html`,让前端统一处理;爬虫才给 404 页。
- `[P2] frontend/src/pages/Market.jsx:711` — **paused 占位文案一句话里中英拼接**("该商品已暂时下架。The seller has taken it off the shelf…")— 与「英文为主、中文作 accent」的约定不符,读屏也会连读两种语言。 — **建议**:英文主句 + `<span className="zh">` 的小字中文,复用 Sold/Paused 盖章的写法。

## Nit — 风格 / 清理

- `[Nit] Backend/Controller/market_controller.py:738-747` — `listing_funnel` 的 docstring 是一段任务规划笔记,含「**Codex 先 grep 确认 message 内容真实 prefix 格式**」和一条已被实现否定的伪 SQL(`FROM message … username`),与实际实现(`private_chat_messages.sender` + `json_extract`)不符。 — 建议改成两行描述返回字段的 docstring。
- `[Nit] Backend/Controller/market_controller.py:95-131` + `market_db.py:1111-1119` — `list_listings` 的 docstring 仍说「Reserved listings owned by the signed-in buyer are appended on the first page」,但 `get_reserved_listings_for_buyer` 已固定返回 `[]`,调用点和函数都是死代码。 — 建议一起删,或按上面的 P1 待确认结论重新实现。
- `[Nit] Backend/Controller/market_controller.py:703` — bulk 响应用 `ok` 字段放列表(`{'ok': done, 'done': done, …}`),全站其它接口 `ok` 都是布尔;`api.js` 的归一化 `{ ok: body.ok !== false, ...body }` 会被 spread 覆盖回列表,`runBulk` 不得不写 `Array.isArray(d.ok)` 来区分。注释自己也承认是「agreed contract」的兼容写法。 — 建议 `ok: true` + `done`,前端只读 `done`。
- `[Nit] Backend/Controller/market_db.py:1174-1203` + `3076-3095` — `_get_funnels` 对每个请求全表扫 `private_chat_messages` 并逐行 `json_extract`;`get_candidate_buyers` 用 `content LIKE '%<listing_id>%'`。消息量上万后 `/my/funnel`(My Listings 每次打开都调)会变慢。 — 建议给 `content` 加前缀过滤 `startswith('[sys:interest]')` 后再 json 解析(已有),并考虑在写入 interest 时把 `listing_id` 落一列或单独一张 `listing_contacts` 表。
- `[Nit] app.py:236-241` — OG 标题的价格 `f"${price}"` 对非整数输出 `$12.5`,与前端 `money()` 的两位小数不一致;配合上面 P1 的负价会出现 `$-5`。 — 建议 `f"${price:.2f}".rstrip('0').rstrip('.')` 或直接复用两位小数。
- `[Nit] frontend/src/pages/Market.jsx:547` — 评分数「`{count}条`」是中文量词,卡片其余文案是英文。 — 建议 `· {count} reviews` 或去掉量词。
- `[Nit] frontend/src/pages/Market.jsx`(整体,2994 行;`Market()` 组件约 1350 行)— ListingCard / ListingDetailModal / ExportModal / BuyerPickerModal / 主组件都在一个文件,5036bbd 又加了 select mode 的 6 个 state 和 bulk 逻辑。 — 建议至少把 `ExportModal`(+ PdfSheet)和 `ListingDetailModal` 拆成独立文件,主组件里的 bulk 逻辑抽成 `useBulkSelect()` hook。
- `[Nit] frontend/src/pages/Market.jsx:2127-2143` + `2190-2217` — pause/unpause/bulk 先 `patchListingLocal` 再 `reloadAfterMutation()`,两步都会触发重渲染且后者会短暂 `setLoading(true)` 把整格换成 HandLoader,乐观更新的效果被覆盖掉。 — 建议 `loadMine()` 加一个 `silent` 参数,在已有数据时不切 loading 态。
- `[Nit] Backend/Controller/market_controller.py:661-703` — bulk delete 对最多 100 条逐条开 Session 并同步调 R2 删图(每条最多 3 张),整个请求串行执行,最差 300 次外网调用。 — 建议 R2 删除放到 `socketio.start_background_task`(与 `_schedule_push` 同款)或至少批量。

## 本次确认没有问题的点(避免重复排查)

- 所有写接口(PUT/DELETE/sold/restore/pause/unpause/reserve/unreserve/bulk)都在 DB 查询里带 `seller_username` 或在路由里比对 seller;admin 覆盖只在单条 DELETE,bulk 明确关掉 **[已验证]**。
- `_redact_reserved_for` 对第三方、游客生效;`[sys:reserved]` 的 payload 只写进买卖双方的 room。
- 公开 profile(f785b45)放开的三个 GET(`/public`、`/reviews`、`/wall`)和 `/api/market/user/<u>` 返回的字段不含 email/contact/password;`/users/<u>/password` 仍是 horizon-only 403。
- paused 商品:Browse / rail / 公开 profile 都不出现;非卖家 GET 得到 6 字段存根;OG 卡隐藏图片和描述(**[已验证]**);`view_count` 不增加。
- `restore_listing` 只允许 `sold → active` 并清 `reserved_for`;`set_listing_status` 非 reserved 状态一律清 `reserved_for`;`_pause_one` 拒绝 reserved。
- ListingDetailModal 的所有 hooks 都在 paused 早返回之前,不会触发 hooks 顺序错误;select mode 切 tab 时会清空选择(Market.jsx:2154)。
- 移动端 bulk bar 固定在底部并有 `safe-area-inset-bottom`,网格补了 240px 底部 padding(index.css:907-922)。
- `saveImage` 在 Share API 失败 / 取消 / CORS 失败时都有回退路径;`fetch(url, {credentials:'omit'})` 不会把 cookie 带给 R2。

## 我会先修哪三条

1. **Mark Sold 状态机收口**(P1 前三条一起):`market_db.mark_sold` 加状态过滤、`create_deal` 查重、`restore_listing` 关闭未评价的 open deal。三处改动都在 `market_db.py` 同一段,一次修完就消灭了重复 Deal、paused→sold、restore 残留 Deal 三个问题,并且让并发请求也走同一道闸。
2. **`on_chat_send` 拒绝 `[sys:` 前缀**:一行判断,堵住伪造「Reserved for you」卡片和污染 funnel contacts 的口子。这是目前唯一一个普通用户可以利用来误导他人的点。
3. **编辑接口校验与创建对齐**(负价 / 空标题 / 超长标题):抽共用校验函数,顺带修掉 OG 卡上出现 `$-5` 的可能。

reserved 商品是否应该在 Browse 可见(P1 待确认)建议先拍产品决定,再决定是补查询还是删 UI。
