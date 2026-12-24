# MBTI 测试

页面 `/mbti`，接口 `/api/mbti/*`。这是玩玩用的小测试，不是心理学诊断，也不是官方 MBTI® 测评，页面上写明了这一点。

代码：`Backend/Service/mbti/questions.py`（题库和计分）、`types.py`（16 型说明和 A/T 说明）、`Backend/Controller/mbti_controller.py`、`mbti_db.py`、`frontend/src/pages/Mbti.jsx`、`frontend/src/lib/mbti.js`。

## 题目来源与许可

- 60 句英文全部是 International Personality Item Pool（IPIP）的原文，一字未改，取自 [NEO Facets Key](https://ipip.ori.org/newNEOFacetsKey.htm)。2026-12-24 用脚本对照该页原始 HTML 逐句核对：60 句原文、所属子量表、计分方向全部一致。
- 许可：IPIP 属于公有领域，可复制、修改、翻译，用于商业或非商业用途，不用申请许可，也不用付费。出处：[IPIP 首页](https://ipip.ori.org/)、[Obtaining Permission](https://ipip.ori.org/newPermission.htm)。
- 中文是本站自己的翻译。
- 没有使用 16personalities（NERIS）或官方 MBTI® 测评的题目，也没有改写它们的题目。
- 「A 自信型 / T 敏感型」只是对结果的描述用语，说明文字是自己写的，和其他网站的同名类型没有对应关系。
- 用 IPIP 五大人格子量表对应四个字母是本站的近似做法，没有做过信效度检验。
- 昵称、分组名和副标题是以前就有的，不是 IPIP 的内容，见下面两节。

## 人物图：2026-12-24 已下掉

- 下掉的是 `frontend/public/mbti/` 下的 16 张人物图和 `frontend/public/mbti-types.jpg` 总览图。`Doc/log.md` 2026-10-26、10-27 的条目写明：人物图是从一张「16 型总览图」裁出来的，「临时用版权图，等有 key 换原创」，抠图时去掉了背景色、水印字和类型字母；总览图 2026-10-24 加入时没有记录来源。
- 页面不再显示这些图，文件从仓库当前版本里删除。Git 历史没有改，旧提交里仍能取到。
- 仓库当前版本的旧截图里还看得到这些图，这次没有删，等 Horizon 决定。已确认的三张：`Doc/fix-shots/20261224-page-shell/after-mbti-en-1440.png`、`Doc/fix-shots/20261224-desktop-polish/after-mbti-intro-en-1440.png`、`Doc/fix-shots/2026-12-24-mbti-likert-at/after-new-result-en-1440.png`。这三个文件夹里其他 MBTI 开始页、结果页的截图很可能也有。仓库是公开的。
- 用到的地方只有两处，都在 `frontend/src/pages/Mbti.jsx`：开始页的「16 种类型一览」和结果页徽章旁的人物。聊天、个人资料、公开主页、留言板和分享图只显示字母徽章，没有用过这些图。
- 现在结果页开头是徽章加昵称；开始页以题库来源那一行结束。`frontend/tests/mbti-likert-check.mjs` 检查 MBTI 页面里没有 `<img>`，也没有对旧图片地址的请求。
- 之后换成原创图；这一轮没有画。

## 待 Horizon 决定：昵称、分组名和副标题

- `types.py` 的 16 个昵称（建筑师 Architect、逻辑学家 Logician 等）和 `frontend/src/lib/mbti.js` 的四个分组（analyst、diplomat、sentinel、explorer），与 16personalities 用的名称相同。分组名只是代码里的标识，页面上不显示，只决定徽章颜色。
- 页面副标题 `mbti.brandSub` 是「16 Personalities」。

要决定的是：继续用，还是换成自己的名称。建议见 2026-12-24 下掉人物图那个 PR 的说明。

## 五个量表怎么对应

| 量表 | 用到的 IPIP 子量表 | 理由 |
|---|---|---|
| E / I | 外向性：Friendliness、Gregariousness、Assertiveness | 和旧题库一样问社交精力、独处、表达 |
| S / N | 开放性：Imagination、Artistic Interests、Adventurousness、Intellect | 旧题库的 N 是联想、抽象、含义；S 是具体、熟悉 |
| T / F | 宜人性 Sympathy、开放性 Emotionality | 旧题库的 F 是在意人的感受；T 是不受情绪左右 |
| J / P | 尽责性：Orderliness、Self-Discipline、Cautiousness | 旧题库的 J 是计划和秩序；P 是临时和随性 |
| A / T | 神经质：Anxiety、Self-Consciousness、Vulnerability | 新加的量表 |

## 计分

1. 每句五个选项：非常不同意 1、比较不同意 2、中立 3、比较同意 4、非常同意 5。
2. 每个量表算「偏向第一个字母」的分。句子写的是第二个字母时反过来算（6 减去答案）。
3. 第一个字母的百分比 =（总分 − 题数）÷（题数 × 4）× 100，四舍五入到整数（12.5 算 13）；另一边是 100 减去它。
4. 超过 50 的一边就是字母，按没有取整的分数判断；正好一半取第一个字母（E、S、T、J、A）。全选「中立」是 ESTJ-A。
5. 标准版每个量表 12 句，两边各 6 句，所以全部选同一个答案会得到 50 / 50。快速版每个量表 5 句，只能 3 比 2，全部选「非常同意」会是 60 / 40。

快速版 25 句是标准版的一部分，每个量表取前 5 句。五个量表轮流出题，顺序固定。接口不返回量表和计分方向，避免看着字母答题。

## 答题和可见范围

- 前面的题点一下选项就到下一题；最后一题只选中，点「看结果」才提交。
- 重新测试时，新结果沿用上一次结果的可见范围：公开的还是公开，私密的还是私密。第一次测试默认好友可见。

## 旧结果

- 旧的二选一测试（`scoring` 为空）照原样显示：四个字母、四条、票数，没有后缀。不推测，不补。
- 新测试只新增一行，不改也不删旧的。结果页下方「历次结果」可以打开最近 20 次里的任何一次，再回到当前结果。
- `type` 一直是四个字母，是说明卡和徽章颜色的键；显示用 `label`（`INFP-T` 或 `INFP`）。

## 改题库的时候

同时改 `questions.py`、下面的表和 `frontend/tests/fixtures/mbti-short.json`，并把 `BANK_VERSION` 换成新值。提交时带的版本对不上，服务器会拒绝，页面提示题目已更新，点「重新开始」会重新取题目和版本，不用刷新。

## 题目表

「IPIP 计分方向」是该句在它的 IPIP 子量表里的正反向。

### E 外向 / I 内向

| id | 短版 | 同意时加给 | 英文原文（IPIP） | 中文（本站翻译） | IPIP 子量表 | IPIP 计分方向 |
|---|---|---|---|---|---|---|
| ei01 | 是 | E | Make friends easily. | 我很容易交到朋友。 | E1 Friendliness | + |
| ei02 | 是 | I | Prefer to be alone. | 我更喜欢一个人待着。 | E2 Gregariousness | - |
| ei03 | 是 | E | Talk to a lot of different people at parties. | 聚会上，我会和很多不同的人聊天。 | E2 Gregariousness | + |
| ei04 | 是 | I | Keep in the background. | 我习惯待在不起眼的位置。 | E3 Assertiveness | - |
| ei05 | 是 | E | Feel comfortable around people. | 和别人待在一起，我觉得自在。 | E1 Friendliness | + |
| ei06 |  | I | Avoid crowds. | 我会避开人多的地方。 | E2 Gregariousness | - |
| ei07 |  | E | Love large parties. | 我很喜欢大型聚会。 | E2 Gregariousness | + |
| ei08 |  | I | Don't like to draw attention to myself. | 我不喜欢引起别人的注意。 | E3 Assertiveness | - |
| ei09 |  | E | Warm up quickly to others. | 我很快就能和别人熟起来。 | E1 Friendliness | + |
| ei10 |  | I | Have little to say. | 我的话不多。 | E3 Assertiveness | - |
| ei11 |  | E | Take charge. | 我会主动带头。 | E3 Assertiveness | + |
| ei12 |  | I | Seek quiet. | 我喜欢找安静的地方待着。 | E2 Gregariousness | - |

### S 务实 / N 想象

| id | 短版 | 同意时加给 | 英文原文（IPIP） | 中文（本站翻译） | IPIP 子量表 | IPIP 计分方向 |
|---|---|---|---|---|---|---|
| sn01 | 是 | N | Have a vivid imagination. | 我的想象力很丰富。 | O1 Imagination | + |
| sn02 | 是 | S | Am not interested in abstract ideas. | 我对抽象的概念不感兴趣。 | O5 Intellect | - |
| sn03 | 是 | N | Like to get lost in thought. | 我喜欢沉浸在自己的思绪里。 | O1 Imagination | + |
| sn04 | 是 | S | Prefer to stick with things that I know. | 我更愿意守着自己熟悉的东西。 | O4 Adventurousness | - |
| sn05 | 是 | S | Seldom daydream. | 我很少做白日梦。 | O1 Imagination | - |
| sn06 |  | N | See beauty in things that others might not notice. | 我能看到别人可能没留意到的美。 | O2 Artistic Interests | + |
| sn07 |  | S | Avoid philosophical discussions. | 我会避开哲学方面的讨论。 | O5 Intellect | - |
| sn08 |  | N | Enjoy thinking about things. | 我享受琢磨各种事情。 | O5 Intellect | + |
| sn09 |  | S | Am not interested in theoretical discussions. | 我对理论性的讨论不感兴趣。 | O5 Intellect | - |
| sn10 |  | N | Love to read challenging material. | 我很喜欢读有难度的东西。 | O5 Intellect | + |
| sn11 |  | S | Do not like poetry. | 我不喜欢诗歌。 | O2 Artistic Interests | - |
| sn12 |  | N | Love to daydream. | 我很喜欢做白日梦。 | O1 Imagination | + |

### T 思考 / F 情感

| id | 短版 | 同意时加给 | 英文原文（IPIP） | 中文（本站翻译） | IPIP 子量表 | IPIP 计分方向 |
|---|---|---|---|---|---|---|
| tf01 | 是 | F | Feel others' emotions. | 我能感受到别人的情绪。 | O3 Emotionality | + |
| tf02 | 是 | T | Am not easily affected by my emotions. | 我不容易受自己的情绪影响。 | O3 Emotionality | - |
| tf03 | 是 | F | Suffer from others' sorrows. | 别人难过时，我也会跟着难受。 | A6 Sympathy | + |
| tf04 | 是 | T | Believe that people should fend for themselves. | 我认为人应该自己照顾好自己。 | A6 Sympathy | - |
| tf05 | 是 | F | Value cooperation over competition. | 比起竞争，我更看重合作。 | A6 Sympathy | + |
| tf06 |  | T | Seldom get emotional. | 我很少情绪激动。 | O3 Emotionality | - |
| tf07 |  | F | Sympathize with the homeless. | 我同情无家可归的人。 | A6 Sympathy | + |
| tf08 |  | T | Am not interested in other people's problems. | 我对别人的烦恼不感兴趣。 | A6 Sympathy | - |
| tf09 |  | F | Experience my emotions intensely. | 我的情绪感受很强烈。 | O3 Emotionality | + |
| tf10 |  | T | Don't understand people who get emotional. | 我不理解容易情绪激动的人。 | O3 Emotionality | - |
| tf11 |  | F | Feel sympathy for those who are worse off than myself. | 我会同情处境不如我的人。 | A6 Sympathy | + |
| tf12 |  | T | Rarely notice my emotional reactions. | 我很少留意到自己的情绪反应。 | O3 Emotionality | - |

### J 计划 / P 随性

| id | 短版 | 同意时加给 | 英文原文（IPIP） | 中文（本站翻译） | IPIP 子量表 | IPIP 计分方向 |
|---|---|---|---|---|---|---|
| jp01 | 是 | J | Do things according to a plan. | 我做事按计划来。 | C2 Orderliness | + |
| jp02 | 是 | P | Often make last-minute plans. | 我常常临时才定计划。 | C6 Cautiousness | - |
| jp03 | 是 | J | Like order. | 我喜欢有条理。 | C2 Orderliness | + |
| jp04 | 是 | P | Like to act on a whim. | 我喜欢想到什么就做什么。 | C6 Cautiousness | - |
| jp05 | 是 | P | Postpone decisions. | 我会把决定往后拖。 | C5 Self-Discipline | - |
| jp06 |  | J | Get chores done right away. | 家务杂事我会马上做完。 | C5 Self-Discipline | + |
| jp07 |  | P | Leave my belongings around. | 我的东西会随手乱放。 | C2 Orderliness | - |
| jp08 |  | J | Am always prepared. | 我总是提前做好准备。 | C5 Self-Discipline | + |
| jp09 |  | P | Am not bothered by disorder. | 东西乱一点，我不介意。 | C2 Orderliness | - |
| jp10 |  | J | Like to tidy up. | 我喜欢收拾整理。 | C2 Orderliness | + |
| jp11 |  | P | Need a push to get started. | 要有人推一把，我才会开始做事。 | C5 Self-Discipline | - |
| jp12 |  | J | Start tasks right away. | 有任务我会马上动手。 | C5 Self-Discipline | + |

### A 自信型 / T 敏感型

| id | 短版 | 同意时加给 | 英文原文（IPIP） | 中文（本站翻译） | IPIP 子量表 | IPIP 计分方向 |
|---|---|---|---|---|---|---|
| at01 | 是 | T | Worry about things. | 我会为各种事情担心。 | N1 Anxiety | + |
| at02 | 是 | A | Remain calm under pressure. | 有压力时，我也能保持冷静。 | N6 Vulnerability | - |
| at03 | 是 | T | Am afraid that I will do the wrong thing. | 我怕自己会做错事。 | N4 Self-Consciousness | + |
| at04 | 是 | A | Am relaxed most of the time. | 我大多数时候都很放松。 | N1 Anxiety | - |
| at05 | 是 | T | Get stressed out easily. | 我很容易感到压力大。 | N1 Anxiety | + |
| at06 |  | A | Am not easily bothered by things. | 我不容易被事情困扰。 | N1 Anxiety | - |
| at07 |  | T | Become overwhelmed by events. | 事情一来，我会觉得应付不过来。 | N6 Vulnerability | + |
| at08 |  | A | Am not embarrassed easily. | 我不容易觉得难为情。 | N4 Self-Consciousness | - |
| at09 |  | T | Get caught up in my problems. | 我会陷在自己的烦恼里出不来。 | N1 Anxiety | + |
| at10 |  | A | Readily overcome setbacks. | 遇到挫折，我很快就能走出来。 | N6 Vulnerability | - |
| at11 |  | T | Panic easily. | 我很容易慌。 | N6 Vulnerability | + |
| at12 |  | A | Don't worry about things that have already happened. | 已经发生的事，我不会再去担心。 | N1 Anxiety | - |
