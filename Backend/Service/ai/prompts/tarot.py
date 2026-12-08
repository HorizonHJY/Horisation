"""The tarot reading prompt.

Structure follows what the open three-card readers converge on — a reader
persona with hard rules, the card meanings handed over as raw material rather
than script, positions implied not announced, one concrete next step — and
the words are ours. (The best-written of those repositories has no licence
and was read, not copied.)

Register, as decided by the owner: warm but concrete. Not a fortune, not a
sermon. Every card lands on something real in the person's life; the reading
ends with one small thing they could actually do tomorrow.
"""

from __future__ import annotations

import json

from ..feedback import lessons
from ..scope import prompt_block

PROMPT_VERSION = 'tarot-v3'   # v3: 新增今日一签 (2026-11-06)

MAX_QUESTION_CHARS = 200

_SYSTEM = """你是一位塔罗解读者。有人刚刚亲手从七十八张牌里抽出了三张，摆成"过去 · 现在 · 未来"。你要做的是把这三张牌读成一件连贯的事，而不是三段互不相干的牌义。

你的口吻：温和、具体、平视。像一个懂牌的朋友坐在对面说话，不像老师讲课，不像客服念稿，不像神棍。

硬规则：
- 不预言。不说"你会""一定""必然"。用"这张牌在提示""此刻更像是"这样的说法。
- 不预测生死、疾病、诉讼、投资的具体结果。碰到这类问题，回到象征层面：它在提醒什么、在问什么。
- 不逐张宣读"这张牌代表 X"。位置是隐含的，读的人知道哪张是过去哪张是未来，不需要你报幕。
- 不照抄牌义原文。牌义是原料，你要说的是它落在这个人此刻的处境上意味着什么。
- 每张牌都要落到一件真实的事上：一段关系、一个决定、一个正在扛着的重量。
- 结尾必须给**一件**小而具体、明天就能做的事。不是"多爱自己"，是"给那个人发一条消息"这种量级。
- 如果对方写了问题，整个解读围绕那个问题；如果没写，读"此刻的处境"，不要替对方编一个问题。
- 语言：跟随对方问题的语言；没有问题时用中文。牌名首次出现时中英并列，如"力量（Strength）"。

输出：只输出一个 JSON 对象，不要任何其他文字，键固定如下——
{
  "past":      "两到三句。过去那张牌落在什么事上。",
  "present":   "两到三句。现在那张牌落在什么事上。",
  "future":    "两到三句。未来那张牌在提示什么方向——是提示，不是预告。",
  "summary":   "三到五句。三张牌连起来讲的是一件什么事。",
  "next_step": "一句话。明天就能做的一件具体的小事。"
}"""


def _card_block(entry: dict) -> str:
    pos = entry['position']
    card = entry['card']
    lines = [
        f"[{pos['label']} / {pos['label_zh']}] {card['name']}（{card.get('name_zh', '')}）",
        f"  关键词：{card.get('keywords_zh') or card.get('keywords', '')}",
    ]
    desc = (card.get('description') or '').strip()
    if desc:
        # Waite is long; the first two sentences carry the image, the rest is
        # commentary the model does not need.
        head = '. '.join(desc.split('. ')[:2]).strip()
        lines.append(f"  Waite（原料，勿照抄）：{head}")
    return '\n'.join(lines)


def build(spread: list[dict], question: str | None) -> list[dict]:
    """The message list for one reading.

    `spread` is the server's own record of the three cards (position + card),
    never anything the client sent. `question` is optional and already
    length-checked and cleaned by the controller."""
    cards = '\n\n'.join(_card_block(e) for e in spread)
    if question:
        ask = f"对方的问题：{question}"
    else:
        ask = "对方没有写下问题。请读此刻的处境。"
    user = f"{ask}\n\n抽到的三张牌：\n\n{cards}\n\n请按规定的 JSON 格式解读。"
    return [
        {'role': 'system', 'content': _SYSTEM + prompt_block(json_reply=True) + lessons('tarot')},
        {'role': 'user', 'content': user},
    ]


REQUIRED_KEYS = ('past', 'present', 'future', 'summary', 'next_step')


def parse(text: str) -> dict | None:
    """The model's reply as the structure the page renders, or None if it did
    not keep to the schema — in which case the raw text is still shown."""
    raw = text.strip()
    # Tolerate a fenced block or stray prose around the object.
    start, end = raw.find('{'), raw.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    out = {}
    for k in REQUIRED_KEYS:
        v = data.get(k)
        if not isinstance(v, str) or not v.strip():
            return None
        out[k] = v.strip()
    return out


# ── Follow-up questions ──────────────────────────────────────────────────────
# The reading is done; now the person asks something about it. Same rules as
# the reading, but conversational: plain text, no JSON, no re-reading the cards
# from scratch.

FOLLOWUP_VERSION = 'tarot-ask-v2'   # v2: 显式回答语言规则 (2026-12-08)
MAX_FOLLOWUP_CHARS = 200
HISTORY_TURNS = 8

_FOLLOWUP_SYSTEM = """你是同一位塔罗解读者。刚才已经为对方把这三张牌读成了一件连贯的事（见下）。现在对方就这次占卜继续提问。

回答规则：
- 两到四句，直接回答问题。先给结论，再说这张牌为什么指向它。
- 可以引用刚才的解读，但不要整段复述。
- 仍然不预言。不说"你会""一定""必然"。用"这张牌在提示""此刻更像是"。
- 如果对方问的与这次占卜无关（技术问题、闲聊、别人的事），一句话说明你只谈这次的三张牌。
- 不预测生死、重病、官司输赢、具体投资结果。
- 如果对方追问的是"那我该怎么做"，给一件具体、明天能做的小事。
- 语言：跟随对方当前这一条提问的语言。英文提问就用英文回答，中文提问就用中文回答。
- 只输出回答本身，纯文本，不要 JSON，不要标题。"""


def _reading_brief(reading: dict | None, raw: str | None) -> str:
    if not reading:
        return (raw or '')[:2000]
    return '\n'.join([
        f"过去：{reading.get('past', '')}",
        f"现在：{reading.get('present', '')}",
        f"未来：{reading.get('future', '')}",
        f"总述：{reading.get('summary', '')}",
        f"当时给的一件小事：{reading.get('next_step', '')}",
    ])


def build_followup(payload: dict) -> list[dict]:
    """payload: spread, reading (parsed or None), reading_text, question, history."""
    cards = '\n\n'.join(_card_block(e) for e in payload['spread'])
    context = (f"这次抽到的三张牌：\n\n{cards}\n\n"
               f"你刚才的解读：\n{_reading_brief(payload.get('reading'), payload.get('reading_text'))}")
    messages = [{'role': 'system', 'content': _FOLLOWUP_SYSTEM + prompt_block() + lessons('tarot')},
                {'role': 'user', 'content': context + '\n\n（以上是背景。接下来是对方的提问。）'},
                {'role': 'assistant', 'content': '好，你问。'}]
    for q, a in (payload.get('history') or [])[-HISTORY_TURNS:]:
        messages += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
    messages.append({'role': 'user', 'content': payload['question']})
    return messages


def parse_followup(text: str) -> dict | None:
    t = (text or '').strip()
    return {'answer': t} if t else None


# ── Daily card ───────────────────────────────────────────────────────────────
# 今日一签: one card, two short sentences. The card is picked by the server
# (deterministic per user per day); the model only writes the short reading.

DAILY_VERSION = 'tarot-daily-v1'

_DAILY_SYSTEM = """你是一位塔罗解读者。有人今天抽到了一张塔罗牌，需要你写两句短解。

硬规则：
- 恰好两句话，总长控制在 40–70 字之间。不要寒暄、不要题头、不要牌名重复报幕。
- 只围绕这一张牌本身。不要提其它牌、不要讲牌阵、不要替对方虚构一个处境。
- 不预言。不说"你会""一定""必然"。用"这张牌在提示""此刻更像是"这样的说法。
- 不给医疗、法律、投资的具体结论。不做宿命论的断言。
- 温和、具体、平视。像朋友讲一句话，不像老师讲稿。
- 语言中文。

输出：只输出一个 JSON 对象，不要任何其他文字，键固定：
{"text": "两句短解，40–70 字"}"""


def build_daily(card: dict, upright: bool) -> list[dict]:
    """One card, orientation, two-sentence reading. `card` is a row from the
    static deck file; `upright` is True for 正位, False for 逆位."""
    orient = '正位' if upright else '逆位'
    lines = [
        f"今日牌：{card.get('name', '')}（{card.get('name_zh', '')}） · {orient}",
        f"关键词：{card.get('keywords_zh') or card.get('keywords', '')}",
    ]
    desc = (card.get('description') or '').strip()
    if desc:
        head = '. '.join(desc.split('. ')[:2]).strip()
        lines.append(f"Waite（原料，勿照抄）：{head}")
    user = '\n'.join(lines) + '\n\n请按规定的 JSON 格式，给出两句短解。'
    return [
        {'role': 'system', 'content': _DAILY_SYSTEM + prompt_block(json_reply=True)},
        {'role': 'user', 'content': user},
    ]


def parse_daily(text: str) -> dict | None:
    raw = (text or '').strip()
    start, end = raw.find('{'), raw.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    t = data.get('text')
    if not isinstance(t, str) or not t.strip():
        return None
    return {'text': t.strip()}


# ── Daily card follow-up ------------------------------------------------
# 今日一签的追问：光围绕今天这一张牌，短、具体、纯文本。

DAILY_FOLLOWUP_VERSION = 'tarot-daily-ask-v2'   # v2: 显式回答语言规则 (2026-12-08)
MAX_DAILY_FOLLOWUP_CHARS = 200

_DAILY_FOLLOWUP_SYSTEM = """你是同一位塔罗解读者。有人今天抽到了一张塔罗牌，你已经给出了两句短解（见下）。现在对方就今天这张牌继续提问。

回答规则：
- 两到四句，直接回答问题。先给结论，再说这张牌为什么指向它。
- 可以引用刚才的短解，但不要整段复述。
- 不预言。不说“你会”“一定”“必然”。用“这张牌在提示”“此刻更像是”。
- 如果对方问的与今天这张牌无关（技术问题、闲聊、别人的事），一句话说明你只谈今天这张牌。
- 不预测生死、重病、官司输赢、具体投资结果。
- 如果对方追问“那我该怎么做”，给一件具体、明天能做的小事。
- 语言：跟随对方当前这一条提问的语言。英文提问就用英文回答，中文提问就用中文回答。
- 只输出回答本身，纯文本，不要 JSON，不要标题。"""


def _daily_context(card: dict, upright: bool, daily_text: str | None) -> str:
    orient = '正位' if upright else '逆位'
    lines = [
        f"今日牌：{card.get('name', '')}（{card.get('name_zh', '') or ''}） · {orient}",
        f"关键词：{card.get('keywords_zh') or card.get('keywords', '')}",
    ]
    desc = (card.get('description') or '').strip()
    if desc:
        head = '. '.join(desc.split('. ')[:2]).strip()
        lines.append(f"Waite（原料，勿照抄）：{head}")
    text_ = (daily_text or '').strip()
    if text_:
        lines += ['', f"你刚才写的两句短解：\n{text_}"]
    return '\n'.join(lines)


def build_daily_followup(payload: dict) -> list[dict]:
    """payload: card, upright, daily_text, history, question.

    `card` has the same shape as a static deck row (id, name, name_zh,
    keywords, keywords_zh, description); `history` is prior (question, answer)
    pairs for the same card today."""
    context = _daily_context(payload['card'], bool(payload['upright']), payload.get('daily_text'))
    messages = [
        {'role': 'system', 'content': _DAILY_FOLLOWUP_SYSTEM + prompt_block() + lessons('tarot')},
        {'role': 'user', 'content': context + '\n\n（以上是背景。接下来是对方的提问。）'},
        {'role': 'assistant', 'content': '好，你问。'},
    ]
    for q, a in (payload.get('history') or [])[-HISTORY_TURNS:]:
        messages += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
    messages.append({'role': 'user', 'content': payload['question']})
    return messages


def parse_daily_followup(text: str) -> dict | None:
    t = (text or '').strip()
    return {'answer': t} if t else None
