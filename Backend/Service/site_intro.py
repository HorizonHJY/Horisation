"""
site_intro.py
What Arch Bay is, in Chinese and English, for a reader without JavaScript: the
source of the home page and llms.txt (public_pages.py). People see the app.

Say only what the code does today, and put a feature under "without an account"
only if a guest can open it (`guest: true` in frontend/src/nav.js).
List lines start with the feature's name in `**`. Everything else is plain text.
"""

SUMMARY_ZH = '圣路易斯的社区网站：二手买卖、找房、换汇、互相帮忙和旅行攻略。'
SUMMARY_EN = ('A community site in St. Louis, Missouri: second-hand market, housing, currency exchange, '
              'help between members and travel guides.')

# (language, heading, first paragraph, [(subheading, [line, ...]), ...])
INTRO = (
    ('zh-CN', 'Arch Bay：圣路易斯的社区网站',
     'Arch Bay 是圣路易斯（St. Louis）的一个社区网站。大家在这里买卖二手、找房、换汇、互相帮忙、分享旅行攻略。'
     '网站有中文和英文。',
     [('不用账号就能看（在登录页选「以访客身份浏览」）', [
         '**二手集市**：卖东西的人发照片、价格和说明，买东西的人按分类浏览或搜索，也可以看别人的求购。',
         '**房源**：转租和房东直租，写明租金、日期、房型和区域。',
         '**换汇**：美元兑人民币的参考汇率，以及成员发布的换汇信息。',
         '**任务**：有人找帮手，也有人写自己能帮什么忙。',
         '**留言板**：公开的留言和回复。',
         '**公开旅行攻略**：按天列出时间、地点和地址，不用登录，打开链接就能看。']),
      ('有账号以后', [
         '**在圣路易斯卖二手**：在集市发布物品，买家在站内给你发消息或表示想要，你可以为对方预留，卖出后标记为已售。',
         '**买二手**：直接给卖家发消息，或者发一条求购。',
         '**一起用**：好友聊天、群组、好去处推荐、行程计划和备忘录。分账对部分会员开放。',
         '**一起玩**：塔罗、八字、MBTI、农场，还有在线五子棋、谁是卧底、真心话大冒险和奶酪大盗。']),
      ('怎么加入', ['注册需要邀请码。'])]),
    ('en', 'Arch Bay: a community site in St. Louis',
     'Arch Bay is a community site in St. Louis, Missouri. People use it to buy and sell second-hand things, find '
     'housing, exchange currency, help each other and share travel guides. The site is in Chinese and English.',
     [('Open without an account (choose "Continue as guest" on the sign-in page)', [
         '**Second-hand market**: sellers post photos, a price and a description; buyers browse by category or search, '
         'and can also read what others are looking for.',
         '**Housing**: sublets and rentals direct from landlords, with rent, dates, layout and area.',
         '**Currency exchange**: a reference rate for the US dollar and Chinese yuan, and exchange posts from members.',
         '**Tasks**: people asking for help, and people saying what they can help with.',
         '**Message board**: public messages and replies.',
         '**Public travel guides**: times, places and addresses day by day. Open the link and read, no sign-in.']),
      ('With an account', [
         '**Sell second-hand in St. Louis**: post an item in the market. Buyers message you on the site or say they '
         'want it. You can reserve it for one of them, and mark it sold when it is gone.',
         '**Buy second-hand**: message the seller, or post what you are looking for.',
         '**Do things together**: chat with friends, groups, recommended places, trip plans and memos. Bill splitting '
         'is open to some members.',
         '**Play**: tarot, BaZi, MBTI and a farm, plus online Gomoku, Who Is Undercover, Truth or Dare and Cheese Thief.']),
      ('How to join', ['Signing up needs an invite code.'])]),
)
