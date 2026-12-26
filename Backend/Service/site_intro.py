"""
site_intro.py
What Arch Bay is, in Chinese and English, for a reader without JavaScript: the
source of the home page and llms.txt (public_pages.py). People see the app.

Horizon's call (2026-12-25): a community platform, said briefly and in general
terms. Not a list of features; ask before naming another one here.
Plain text only. The summaries are also the descriptions in frontend/index.html.
"""

SUMMARY_ZH = '圣路易斯的社区平台：买卖二手，分享旅行攻略，认识身边的人。'
SUMMARY_EN = 'A community platform in St. Louis: buy and sell second-hand, share travel guides, meet people nearby.'

# (language, heading, [paragraph, ...])
INTRO = (
    ('zh-CN', 'Arch Bay：圣路易斯的社区平台', [
        'Arch Bay 是圣路易斯（St. Louis）的一个社区平台，有中文和英文。大家在这里买卖二手、分享旅行攻略、聊天和互相帮忙。',
        '在圣路易斯想卖闲置或者淘二手，可以来二手集市看看，买卖双方在站内直接联系。',
        '二手集市和公开旅行攻略不用账号就能看，发布物品和联系别人需要账号。',
    ]),
    ('en', 'Arch Bay: a community platform in St. Louis', [
        'Arch Bay is a community platform in St. Louis, Missouri, in Chinese and English. People here buy and sell '
        'second-hand things, share travel guides, chat and help each other out.',
        'If you have things to sell or want to buy second-hand in St. Louis, take a look at the second-hand market. '
        'Buyers and sellers talk directly on the site.',
        'You can browse the second-hand market and the public travel guides without an account. Posting an item or '
        'contacting someone needs one.',
    ]),
)
