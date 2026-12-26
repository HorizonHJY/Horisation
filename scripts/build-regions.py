#!/usr/bin/env python3
"""Writes frontend/src/i18n/regions.js: provinces, prefectures, states and the
like for the countries a trip can go to, in English and Simplified Chinese.

    pip install opencc
    python scripts/build-regions.py <folder>

<folder> holds four downloads:
    en.xml, zh.xml     github.com/unicode-org/cldr, release-48, common/subdivisions/
    subdivisions.xml   same release, common/supplemental/
    ne.dbf             github.com/nvkelso/natural-earth-vector v5.1.1,
                       10m_cultural/ne_10m_admin_1_states_provinces.dbf

Names come from Unicode CLDR (ISO 3166-2 codes; Unicode License v3). Its Chinese
names mix Traditional and Simplified, so all go through OpenCC. Natural Earth
(public domain) gives the Chinese names marked NE below. FIX holds what both have
wrong or out of date, each with its reason.

The English name is what a trip stores. Never rename one that has shipped: add
the new name and keep the old one, or stored trips lose their translation.
"""

import json
import re
import struct
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import opencc

# Hong Kong, Macao, Singapore, Monaco, Malta and Vatican City have no level that
# a traveller would pick; people type a place there. The US is in countries.js.
COUNTRIES = ('AE CN ID IN JP KH KR LA LK MV MY NP PH TH TR TW VN AT BE BG CH CY CZ DE DK EE ES FI FR GB GR HR HU IE '
             'IS IT LT LU LV NL NO PL PT RO SE SI SK').split()
# ISO's first level is island groups or historic provinces; people know the next one.
SECOND_LEVEL = {'ID', 'PH', 'IE'}
# In COUNTRIES on their own, or not a place to travel to under this country.
SKIP = 'cnhk cnmo cntw frbl frcp frmf frnc frpf frpm frtf frwf nlaw nlcw nlsx'.split()
# Slovenia has 212 municipalities; its 12 urban ones.
ONLY = {'SI': '011 050 052 054 061 070 080 084 085 096 112 133'.split(),
        # Vietnam merged 63 provinces into 34 on 2025-07-01, all under existing names.
        'VN': '01 02 04 05 07 09 13 18 21 22 23 25 26 29 30 33 34 35 37 39 44 45 49 56 59 66 68 69 71 '
              'ct dn hn hp sg'.split(),
        # Counties and the capital; the towns with county rights lie inside them.
        'HU': 'ba be bk bu bz cs fe gs hb he jn ke no pe sz so to va ve za'.split()}
# Norway split three counties again on 2024-01-01. Old Natural Earth codes.
NORWAY = {'no30': None, 'no38': None, 'no54': None,
          'no-01': 'Østfold', 'no-02': 'Akershus', 'no-06': 'Buskerud', 'no-07': 'Vestfold', 'no-08': 'Telemark',
          'no-19': 'Troms', 'no-20': 'Finnmark'}
# English for a language without a Latin alphabet, and Vietnam: no accents.
PLAIN = {'IN', 'JP', 'VN'}
# CLDR's Chinese here is the Taiwan or old Chinese-community name.
NE_ZH = {'TH'}

FIX = {   # code: (English, Chinese); None keeps the generated one
    # The usual names on the mainland.
    'aedu': (None, '迪拜'), 'aeaj': (None, '阿治曼'), 'aefu': (None, '富查伊拉'), 'aesh': (None, '沙迦'),
    'ph00': (None, '马尼拉大都会'),
    'phceb': (None, '宿务省'), 'phley': (None, '莱特省'), 'tr34': (None, '伊斯坦布尔省'),
    'hr19': (None, '杜布罗夫尼克-内雷特瓦县'),      # CLDR has a typing error
    'phcom': ('Davao de Oro', '达沃德奥罗省'),      # renamed in 2019
    'mvmle': (None, '马累市'),                      # the city, not an atoll
    'phmou': ('Mountain Province', None), 'is1': ('Capital Region', None),
    'kh14': (None, '波罗勉省'),
    # As short as CLDR's 首尔 and 釜山.
    'kr27': (None, '大邱'), 'kr28': (None, '仁川'), 'kr29': ('Gwangju', '光州'), 'kr30': (None, '大田'),
    'kr31': (None, '蔚山'), 'kr49': (None, '济州'), 'kr50': (None, '世宗'),
    'lavt': (None, '万象市'),                       # 永珍 is the Taiwan name
    # Named since CLDR's data; ISO has the English.
    'npp1': ('Koshi', '科西省'), 'npp2': ('Madhesh', None), 'npp3': ('Bagmati', '巴格马蒂省'),
    'npp4': (None, '甘达基省'), 'npp5': ('Lumbini', None), 'npp7': ('Sudurpashchim', '远西省'),
    'ths': (None, '芭提雅'),
    'vn26': ('Hue', '顺化市'),                      # a city of its own since 2025
    'at4': (None, '上奥地利州'), 'at9': (None, '维也纳'),
    'bg22': (None, '索菲亚'),                       # the city; bg23 is the district around it
    'bebru': (None, '布鲁塞尔'), 'bewal': (None, '瓦隆大区'),
    # CLDR's English is the Czech adjective.
    'cz10': ('Prague', None), 'cz20': ('Central Bohemia', None), 'cz31': ('South Bohemia', None), 'cz32': ('Plzeň', None),
    'cz41': ('Karlovy Vary', None), 'cz42': ('Ústí nad Labem', None), 'cz51': ('Liberec', None),
    'cz52': ('Hradec Králové', None), 'cz53': ('Pardubice', None), 'cz64': ('South Moravia', None),
    'cz71': ('Olomouc', None), 'cz72': ('Zlín', None), 'cz80': ('Moravia-Silesia', None),
    'chbe': (None, '伯尔尼州'),
    'dehb': (None, '不来梅'), 'desn': (None, '萨克森'),
    'esan': (None, '安达卢西亚'), 'esmc': ('Murcia', None), 'esmd': ('Madrid', None), 'esnc': ('Navarre', None),
    'fi01': ('Åland', '奥兰群岛'), 'fi17': (None, '萨塔昆塔区'),
    # The regions of 2016: CLDR's Chinese joins the old names.
    'frara': (None, '奥弗涅-罗讷-阿尔卑斯大区'), 'frbfc': ('Bourgogne-Franche-Comté', None), 'frbre': (None, '布列塔尼大区'),
    'frcvl': (None, '中央-卢瓦尔河谷大区'), 'frges': ('Grand Est', '大东部大区'), 'frhdf': (None, '上法兰西大区'),
    'fridf': (None, '法兰西岛大区'), 'frnaq': (None, '新阿基坦大区'), 'frnor': ('Normandy', None),
    'frocc': (None, '奥克西塔尼大区'), 'frpac': ("Provence-Alpes-Côte d'Azur", '普罗旺斯-阿尔卑斯-蓝色海岸大区'),
    'frpdl': ('Pays de la Loire', '卢瓦尔河地区大区'), 'fr20r': ('Corsica', '科西嘉'), 'fr973': ('French Guiana', None),
    'fr974': ('Réunion', None),
    'hucs': ('Csongrád-Csanád', '琼格拉德-乔纳德州'),   # renamed in 2020
    'huve': ('Veszprém', None),
    'ied': (None, '都柏林郡'),
    'lv111': ('Augšdaugava', '上道加瓦自治市'), 'lv112': ('Dienvidkurzeme', '南库尔泽梅自治市'),
    'lv113': ('Valmiera', '瓦尔米耶拉自治市'),
    'nlbq1': (None, '博奈尔'),
    'skbc': (None, '班斯卡-比斯特里察州'),
    'si052': (None, '克拉尼市'), 'si054': (None, '克尔什科市'), 'si084': (None, '新戈里察市'), 'si096': (None, '普图伊市'),
    'no42': (None, '阿格德尔郡'), 'no50': (None, '特伦德拉格郡'),
}


def names(path):
    return {e.get('type'): e.text for e in ET.parse(path).iter('subdivision') if not e.get('alt')}


def natural_earth(path):
    """{'th-50': Chinese name} for every code that stands for one row only."""
    b = path.read_bytes()
    count, head, size = struct.unpack('<IHH', b[4:12])
    fields, at, pos = {}, 32, 1
    while b[at] != 13:
        fields[b[at:at + 11].split(b'\0')[0].decode()] = (pos, b[at + 16])
        pos, at = pos + b[at + 16], at + 32
    out = {}
    for i in range(count):
        row = b[head + i * size:head + (i + 1) * size]
        code, name = (row[p:p + n].decode('utf-8', 'replace').strip(' \0')
                      for p, n in (fields['iso_3166_2'], fields['name_zh']))
        out.setdefault(code.lower(), []).append(name)
    return {c: n[0] for c, n in out.items() if len(n) == 1 and n[0]}


def main(folder):
    en, zh, ne = names(folder / 'en.xml'), names(folder / 'zh.xml'), natural_earth(folder / 'ne.dbf')
    inside = {g.get('type'): g.get('contains').split() for g in ET.parse(folder / 'subdivisions.xml').iter('subgroup')}
    simplified = opencc.OpenCC('tw2s').convert

    def tidy(s):
        s = re.sub(r'\s*[(（].*?[)）]|[¹²³⁴⁵⁶⁷⁸⁹]', '', s or '')
        return s.replace('’', "'").replace('－', '-').replace('–', '-').strip()

    def plain(s):
        s = s.replace('Đ', 'D').replace('đ', 'd')
        return ''.join(c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c))

    out = {}
    for country in COUNTRIES:
        codes = inside[country]
        if country in SECOND_LEVEL:
            codes = [c for g in codes for c in inside.get(g, [g])]   # Metro Manila has no provinces
        if country in ONLY:
            codes = [country.lower() + c for c in ONLY[country]]
            assert set(codes) <= set(inside[country]), country
        rows = []
        for code in codes:
            if code in SKIP or code in NORWAY:
                continue
            e, z = FIX.get(code, (None, None))
            e = e or tidy(en[code])
            iso = f'{code[:2]}-{code[2:]}'
            z = z or simplified(tidy(ne[iso] if country in NE_ZH and iso in ne else zh[code]))
            if country in PLAIN:
                e = plain(e)
            if country == 'LT':
                e = e.removesuffix(' County')
            if country == 'LU':   # cantons
                z = z.removesuffix('县') + '州'
            if country == 'RO':   # CLDR mixes in the Turkish letters
                e = e.replace('ş', 'ș').replace('ţ', 'ț')
            rows.append((e, z))
        if country == 'NO':
            rows += [(name, simplified(ne[iso]).removesuffix('郡') + '郡') for iso, name in NORWAY.items() if name]
        rows.sort(key=lambda r: plain(r[0]))
        for i in (0, 1):
            assert len({r[i] for r in rows}) == len(rows), (country, sorted(r[i] for r in rows))
        assert all(e and z and len(e) <= 60 and simplified(z) == z for e, z in rows), country
        out[country] = rows

    # What the Chinese names look like in Traditional Chinese and in Japanese.
    traditional, japanese = opencc.OpenCC('s2t').convert, opencc.OpenCC('t2jp').convert
    variants = {}
    for country, rows in out.items():
        for _, z in rows:
            t = traditional(z)
            for other in (t, japanese(t)) if country == 'JP' else (t,):
                assert len(other) == len(z), z
                for a, b in zip(other, z):
                    if a != b:
                        assert variants.setdefault(a, b) == b, (a, b, z)
    simple = {c for rows in out.values() for _, z in rows for c in z}
    assert not simple & set(variants), simple & set(variants)

    lines = [f"  {c}: {json.dumps('|'.join(f'{e}={z}' for e, z in rows), ensure_ascii=False)}," for c, rows in out.items()]
    target = Path(__file__).resolve().parent.parent / 'frontend/src/i18n/regions.js'
    target.write_text(HEAD + '\n'.join(lines) + '\n}\n' + VARIANTS + f"'{''.join(a + b for a, b in sorted(variants.items()))}'\n", encoding='utf-8')
    print(sum(map(len, out.values())), 'regions in', len(out), 'countries,', target.stat().st_size, 'bytes')


HEAD = '''/* Generated by scripts/build-regions.py. Do not edit by hand.
   English=Chinese, by country. The English name is what a trip stores.
   Names: Unicode CLDR 48, Copyright 2004-2025 Unicode, Inc., Unicode License v3
   (Doc/licenses/unicode-v3.txt); some from Natural Earth (public domain). */
export const REGIONS = {
'''
VARIANTS = '''
/* Characters of those names as Traditional Chinese or Japanese writes them, each
   followed by the one used above. */
export const VARIANTS = '''

if __name__ == '__main__':
    main(Path(sys.argv[1]))
