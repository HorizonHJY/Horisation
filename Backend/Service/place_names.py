"""
place_names.py
Country, US state and region names for pages the server writes itself (public_pages.py).

The app names places in the browser (frontend/src/lib/countries.js, Intl). A page
read without JavaScript cannot, and the database holds only the ISO code and the
state's or region's English name. Same names as the browser's; regions are read
from the browser's own list. test_public_pages.py checks that every listed place
is here.
"""

import re
from pathlib import Path

_REGIONS_JS = Path(__file__).resolve().parents[2] / 'frontend/src/i18n/regions.js'

# code: (Chinese, English)
COUNTRY_NAMES = {
    'US': ('美国', 'United States'), 'AE': ('阿拉伯联合酋长国', 'United Arab Emirates'),
    'CN': ('中国', 'China'), 'HK': ('中国香港特别行政区', 'Hong Kong SAR China'),
    'ID': ('印度尼西亚', 'Indonesia'), 'IN': ('印度', 'India'), 'JP': ('日本', 'Japan'),
    'KH': ('柬埔寨', 'Cambodia'), 'KR': ('韩国', 'South Korea'), 'LA': ('老挝', 'Laos'),
    'LK': ('斯里兰卡', 'Sri Lanka'), 'MO': ('中国澳门特别行政区', 'Macao SAR China'),
    'MV': ('马尔代夫', 'Maldives'), 'MY': ('马来西亚', 'Malaysia'), 'NP': ('尼泊尔', 'Nepal'),
    'PH': ('菲律宾', 'Philippines'), 'SG': ('新加坡', 'Singapore'), 'TH': ('泰国', 'Thailand'),
    'TR': ('土耳其', 'Türkiye'), 'TW': ('台湾', 'Taiwan'), 'VN': ('越南', 'Vietnam'),
    'AT': ('奥地利', 'Austria'), 'BE': ('比利时', 'Belgium'), 'BG': ('保加利亚', 'Bulgaria'),
    'CH': ('瑞士', 'Switzerland'), 'CY': ('塞浦路斯', 'Cyprus'), 'CZ': ('捷克', 'Czechia'),
    'DE': ('德国', 'Germany'), 'DK': ('丹麦', 'Denmark'), 'EE': ('爱沙尼亚', 'Estonia'),
    'ES': ('西班牙', 'Spain'), 'FI': ('芬兰', 'Finland'), 'FR': ('法国', 'France'),
    'GB': ('英国', 'United Kingdom'), 'GR': ('希腊', 'Greece'), 'HR': ('克罗地亚', 'Croatia'),
    'HU': ('匈牙利', 'Hungary'), 'IE': ('爱尔兰', 'Ireland'), 'IS': ('冰岛', 'Iceland'),
    'IT': ('意大利', 'Italy'), 'LT': ('立陶宛', 'Lithuania'), 'LU': ('卢森堡', 'Luxembourg'),
    'LV': ('拉脱维亚', 'Latvia'), 'MC': ('摩纳哥', 'Monaco'), 'MT': ('马耳他', 'Malta'),
    'NL': ('荷兰', 'Netherlands'), 'NO': ('挪威', 'Norway'), 'PL': ('波兰', 'Poland'),
    'PT': ('葡萄牙', 'Portugal'), 'RO': ('罗马尼亚', 'Romania'), 'SE': ('瑞典', 'Sweden'),
    'SI': ('斯洛文尼亚', 'Slovenia'), 'SK': ('斯洛伐克', 'Slovakia'), 'VA': ('梵蒂冈', 'Vatican City'),
}

STATE_NAMES_ZH = {
    'Alabama': '阿拉巴马州', 'Alaska': '阿拉斯加州', 'Arizona': '亚利桑那州', 'Arkansas': '阿肯色州',
    'California': '加利福尼亚州', 'Colorado': '科罗拉多州', 'Connecticut': '康涅狄格州', 'Delaware': '特拉华州',
    'District of Columbia': '华盛顿特区', 'Florida': '佛罗里达州', 'Georgia': '佐治亚州', 'Hawaii': '夏威夷州',
    'Idaho': '爱达荷州', 'Illinois': '伊利诺伊州', 'Indiana': '印第安纳州', 'Iowa': '艾奥瓦州',
    'Kansas': '堪萨斯州', 'Kentucky': '肯塔基州', 'Louisiana': '路易斯安那州', 'Maine': '缅因州',
    'Maryland': '马里兰州', 'Massachusetts': '马萨诸塞州', 'Michigan': '密歇根州', 'Minnesota': '明尼苏达州',
    'Mississippi': '密西西比州', 'Missouri': '密苏里州', 'Montana': '蒙大拿州', 'Nebraska': '内布拉斯加州',
    'Nevada': '内华达州', 'New Hampshire': '新罕布什尔州', 'New Jersey': '新泽西州', 'New Mexico': '新墨西哥州',
    'New York': '纽约州', 'North Carolina': '北卡罗来纳州', 'North Dakota': '北达科他州', 'Ohio': '俄亥俄州',
    'Oklahoma': '俄克拉何马州', 'Oregon': '俄勒冈州', 'Pennsylvania': '宾夕法尼亚州',
    'Rhode Island': '罗得岛州', 'South Carolina': '南卡罗来纳州', 'South Dakota': '南达科他州',
    'Tennessee': '田纳西州', 'Texas': '得克萨斯州', 'Utah': '犹他州', 'Vermont': '佛蒙特州',
    'Virginia': '弗吉尼亚州', 'Washington': '华盛顿州', 'West Virginia': '西弗吉尼亚州',
    'Wisconsin': '威斯康星州', 'Wyoming': '怀俄明州',
}


def _regions():
    """{country: {English: Chinese}} out of the generated regions.js. What is
    not there, or not in that form, is only written in English."""
    try:
        text = _REGIONS_JS.read_text(encoding='utf-8')
    except OSError:
        return {}
    return {code: dict(r.split('=', 1) for r in rows.split('|') if '=' in r)
            for code, rows in re.findall(r'^  ([A-Z]{2}): "(.*)",$', text, re.M)}


REGION_NAMES_ZH = {'US': STATE_NAMES_ZH, **_regions()}


def place_label(country, city):
    """'日本 京都 · 京都, Japan': both languages, because a reader without
    JavaScript cannot switch. An unlisted place is written as it is stored."""
    zh, en = COUNTRY_NAMES.get(country, (country, country))
    city_zh = REGION_NAMES_ZH.get(country, {}).get(city, city)
    if not city:
        return f'{zh} · {en}'
    return f'{zh} {city_zh} · {city}, {en}'
