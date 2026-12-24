"""MBTI-style question bank + scoring (five-point Likert). Bilingual.

Every question is one statement answered 1..5 (strongly disagree .. strongly
agree). Five scales: E/I, S/N, T/F, J/P and the A/T suffix (assertive /
turbulent). Two lengths:
  - 'short' 25 questions, 5 per scale (a subset of the full form)
  - 'full'  60 questions, 12 per scale, 6 keyed toward each pole

The English is verbatim from the International Personality Item Pool (IPIP,
https://ipip.ori.org), which is in the public domain. The Chinese is our own
translation. No MBTI(R) or 16personalities / NERIS item is used. The item table,
the source facet of each item and the scoring rules are in Doc/mbti.md; change
an item there and here together, and bump BANK_VERSION.

This is a casual-use tool, not a certified instrument; the page says so.
"""

from __future__ import annotations

# Stored on each result and echoed by the client on submit, so answers to an
# older bank are refused instead of being scored against the wrong questions.
BANK_VERSION = 'likert-v1'

MODES = ('short', 'full')
MIN_ANSWER, MAX_ANSWER = 1, 5

# (scale id, first pole, second pole). An exact tie falls to the first pole.
SCALES = [
    ('EI', 'E', 'I'),
    ('SN', 'S', 'N'),
    ('TF', 'T', 'F'),
    ('JP', 'J', 'P'),
    ('AT', 'A', 'T'),
]
IDENTITY_SCALE = 'AT'

# scale -> [(pole that agreeing supports, English IPIP item, Chinese, IPIP facet)]
# The first SHORT_PER_SCALE rows of each scale make up the short form.
SHORT_PER_SCALE = 5
_ITEMS: dict[str, list[tuple[str, str, str, str]]] = {
    'EI': [
        ('E', "Make friends easily.", '我很容易交到朋友。', 'E1 Friendliness'),
        ('I', "Prefer to be alone.", '我更喜欢一个人待着。', 'E2 Gregariousness'),
        ('E', "Talk to a lot of different people at parties.", '聚会上，我会和很多不同的人聊天。', 'E2 Gregariousness'),
        ('I', "Keep in the background.", '我习惯待在不起眼的位置。', 'E3 Assertiveness'),
        ('E', "Feel comfortable around people.", '和别人待在一起，我觉得自在。', 'E1 Friendliness'),
        ('I', "Avoid crowds.", '我会避开人多的地方。', 'E2 Gregariousness'),
        ('E', "Love large parties.", '我很喜欢大型聚会。', 'E2 Gregariousness'),
        ('I', "Don't like to draw attention to myself.", '我不喜欢引起别人的注意。', 'E3 Assertiveness'),
        ('E', "Warm up quickly to others.", '我很快就能和别人熟起来。', 'E1 Friendliness'),
        ('I', "Have little to say.", '我的话不多。', 'E3 Assertiveness'),
        ('E', "Take charge.", '我会主动带头。', 'E3 Assertiveness'),
        ('I', "Seek quiet.", '我喜欢找安静的地方待着。', 'E2 Gregariousness'),
    ],
    'SN': [
        ('N', "Have a vivid imagination.", '我的想象力很丰富。', 'O1 Imagination'),
        ('S', "Am not interested in abstract ideas.", '我对抽象的概念不感兴趣。', 'O5 Intellect'),
        ('N', "Like to get lost in thought.", '我喜欢沉浸在自己的思绪里。', 'O1 Imagination'),
        ('S', "Prefer to stick with things that I know.", '我更愿意守着自己熟悉的东西。', 'O4 Adventurousness'),
        ('S', "Seldom daydream.", '我很少做白日梦。', 'O1 Imagination'),
        ('N', "See beauty in things that others might not notice.", '我能看到别人可能没留意到的美。', 'O2 Artistic Interests'),
        ('S', "Avoid philosophical discussions.", '我会避开哲学方面的讨论。', 'O5 Intellect'),
        ('N', "Enjoy thinking about things.", '我享受琢磨各种事情。', 'O5 Intellect'),
        ('S', "Am not interested in theoretical discussions.", '我对理论性的讨论不感兴趣。', 'O5 Intellect'),
        ('N', "Love to read challenging material.", '我很喜欢读有难度的东西。', 'O5 Intellect'),
        ('S', "Do not like poetry.", '我不喜欢诗歌。', 'O2 Artistic Interests'),
        ('N', "Love to daydream.", '我很喜欢做白日梦。', 'O1 Imagination'),
    ],
    'TF': [
        ('F', "Feel others' emotions.", '我能感受到别人的情绪。', 'O3 Emotionality'),
        ('T', "Am not easily affected by my emotions.", '我不容易受自己的情绪影响。', 'O3 Emotionality'),
        ('F', "Suffer from others' sorrows.", '别人难过时，我也会跟着难受。', 'A6 Sympathy'),
        ('T', "Believe that people should fend for themselves.", '我认为人应该自己照顾好自己。', 'A6 Sympathy'),
        ('F', "Value cooperation over competition.", '比起竞争，我更看重合作。', 'A6 Sympathy'),
        ('T', "Seldom get emotional.", '我很少情绪激动。', 'O3 Emotionality'),
        ('F', "Sympathize with the homeless.", '我同情无家可归的人。', 'A6 Sympathy'),
        ('T', "Am not interested in other people's problems.", '我对别人的烦恼不感兴趣。', 'A6 Sympathy'),
        ('F', "Experience my emotions intensely.", '我的情绪感受很强烈。', 'O3 Emotionality'),
        ('T', "Don't understand people who get emotional.", '我不理解容易情绪激动的人。', 'O3 Emotionality'),
        ('F', "Feel sympathy for those who are worse off than myself.", '我会同情处境不如我的人。', 'A6 Sympathy'),
        ('T', "Rarely notice my emotional reactions.", '我很少留意到自己的情绪反应。', 'O3 Emotionality'),
    ],
    'JP': [
        ('J', "Do things according to a plan.", '我做事按计划来。', 'C2 Orderliness'),
        ('P', "Often make last-minute plans.", '我常常临时才定计划。', 'C6 Cautiousness'),
        ('J', "Like order.", '我喜欢有条理。', 'C2 Orderliness'),
        ('P', "Like to act on a whim.", '我喜欢想到什么就做什么。', 'C6 Cautiousness'),
        ('P', "Postpone decisions.", '我会把决定往后拖。', 'C5 Self-Discipline'),
        ('J', "Get chores done right away.", '家务杂事我会马上做完。', 'C5 Self-Discipline'),
        ('P', "Leave my belongings around.", '我的东西会随手乱放。', 'C2 Orderliness'),
        ('J', "Am always prepared.", '我总是提前做好准备。', 'C5 Self-Discipline'),
        ('P', "Am not bothered by disorder.", '东西乱一点，我不介意。', 'C2 Orderliness'),
        ('J', "Like to tidy up.", '我喜欢收拾整理。', 'C2 Orderliness'),
        ('P', "Need a push to get started.", '要有人推一把，我才会开始做事。', 'C5 Self-Discipline'),
        ('J', "Start tasks right away.", '有任务我会马上动手。', 'C5 Self-Discipline'),
    ],
    'AT': [
        ('T', "Worry about things.", '我会为各种事情担心。', 'N1 Anxiety'),
        ('A', "Remain calm under pressure.", '有压力时，我也能保持冷静。', 'N6 Vulnerability'),
        ('T', "Am afraid that I will do the wrong thing.", '我怕自己会做错事。', 'N4 Self-Consciousness'),
        ('A', "Am relaxed most of the time.", '我大多数时候都很放松。', 'N1 Anxiety'),
        ('T', "Get stressed out easily.", '我很容易感到压力大。', 'N1 Anxiety'),
        ('A', "Am not easily bothered by things.", '我不容易被事情困扰。', 'N1 Anxiety'),
        ('T', "Become overwhelmed by events.", '事情一来，我会觉得应付不过来。', 'N6 Vulnerability'),
        ('A', "Am not embarrassed easily.", '我不容易觉得难为情。', 'N4 Self-Consciousness'),
        ('T', "Get caught up in my problems.", '我会陷在自己的烦恼里出不来。', 'N1 Anxiety'),
        ('A', "Readily overcome setbacks.", '遇到挫折，我很快就能走出来。', 'N6 Vulnerability'),
        ('T', "Panic easily.", '我很容易慌。', 'N6 Vulnerability'),
        ('A', "Don't worry about things that have already happened.", '已经发生的事，我不会再去担心。', 'N1 Anxiety'),
    ],
}


def _build(per_scale: int) -> list[dict]:
    """Interleave the scales (EI1, SN1, TF1, JP1, AT1, EI2, ...) so one topic
    never comes in a block. The order is fixed: answers are sent by position."""
    bank = []
    for n in range(per_scale):
        for scale, _, _ in SCALES:
            pole, text_en, text_zh, facet = _ITEMS[scale][n]
            bank.append({'key': f'{scale.lower()}{n + 1:02d}', 'scale': scale,
                         'pole': pole, 'statement': text_zh,
                         'statement_en': text_en, 'facet': facet})
    return bank


_BANKS = {'short': _build(SHORT_PER_SCALE),
          'full':  _build(len(_ITEMS['EI']))}


def _bank(mode: str) -> list[dict]:
    if mode not in _BANKS:
        raise ValueError(f'unknown mbti mode: {mode}')
    return _BANKS[mode]


def get_bank(mode: str) -> list[dict]:
    """What the page needs. The scale and the key direction stay on the
    server: showing which letter an answer supports would steer it."""
    return [{'id': i, 'key': q['key'], 'statement': q['statement'],
             'statement_en': q['statement_en']}
            for i, q in enumerate(_bank(mode))]


def score(mode: str, answers: list[int]) -> dict:
    """`answers`: one integer 1..5 per question, in bank order.

    Returns {type: 'INFP', identity: 'T', counts: {E: 40, I: 60, ...},
    identity_counts: {A: 30, T: 70}, scoring, mode}. The counts are
    percentages; each pair adds up to 100. A/T has its own dict because the
    letter T is already Thinking in `counts`."""
    bank = _bank(mode)
    if len(answers) != len(bank):
        raise ValueError(f'expected {len(bank)} answers, got {len(answers)}')
    first_pole = {scale: first for scale, first, _ in SCALES}
    points = {scale: 0 for scale, _, _ in SCALES}
    sizes  = {scale: 0 for scale, _, _ in SCALES}
    for q, a in zip(bank, answers):
        # bool is an int in Python; true is not an answer.
        if type(a) is not int or not MIN_ANSWER <= a <= MAX_ANSWER:
            raise ValueError(f'each answer must be an integer {MIN_ANSWER}-{MAX_ANSWER}')
        toward_first = a if q['pole'] == first_pole[q['scale']] else MIN_ANSWER + MAX_ANSWER - a
        points[q['scale']] += toward_first - MIN_ANSWER
        sizes[q['scale']]  += MAX_ANSWER - MIN_ANSWER

    letters, counts, identity, identity_counts = [], {}, None, {}
    for scale, first, second in SCALES:
        # Decided on the raw points, so rounding can never flip a letter.
        letter = first if points[scale] * 2 >= sizes[scale] else second
        # Half rounds up (12.5 -> 13); round() would give the even 12.
        pct = (points[scale] * 200 + sizes[scale]) // (2 * sizes[scale])
        pair = {first: pct, second: 100 - pct}
        if scale == IDENTITY_SCALE:
            identity, identity_counts = letter, pair
        else:
            letters.append(letter)
            counts.update(pair)
    return {
        'type':            ''.join(letters),
        'identity':        identity,
        'counts':          counts,
        'identity_counts': identity_counts,
        'scoring':         BANK_VERSION,
        'mode':            mode,
    }
