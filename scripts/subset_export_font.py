"""Subset Noto Serif CJK SC Regular to GB2312 hanzi + Latin + punctuation.

Usage: python3.11 -I subset.py <in.otf> <out.otf> <coverage.txt>
"""
import sys
from fontTools import subset

src, dst, cov = sys.argv[1:4]

RANGES = [
    (0x0020, 0x007E, 'Basic Latin'),
    (0x00A0, 0x00FF, 'Latin-1 Supplement'),
    (0x0100, 0x017F, 'Latin Extended-A'),
    (0x2000, 0x206F, 'General Punctuation'),
    (0x20A0, 0x20CF, 'Currency Symbols'),
    (0x2100, 0x214F, 'Letterlike Symbols'),
    (0x2190, 0x21FF, 'Arrows'),
    (0x2460, 0x24FF, 'Enclosed Alphanumerics'),
    (0x25A0, 0x25FF, 'Geometric Shapes'),
    (0x2600, 0x26FF, 'Miscellaneous Symbols'),
    (0x2700, 0x27BF, 'Dingbats'),
    (0x3000, 0x303F, 'CJK Symbols and Punctuation'),
    (0x3040, 0x30FF, 'Hiragana + Katakana'),
    (0xFF00, 0xFFEF, 'Halfwidth and Fullwidth Forms'),
]

cps = set()
for lo, hi, _ in RANGES:
    cps.update(range(lo, hi + 1))
gb = 0
for cp in range(0x4E00, 0x9FFF + 1):
    try:
        chr(cp).encode('gb2312')
    except UnicodeEncodeError:
        continue
    cps.add(cp)
    gb += 1
cps.add(0xFFFD)

opts = subset.Options()
opts.layout_features = ['kern', 'liga', 'palt', 'vert', 'vrt2', 'ccmp', 'locl']
opts.name_IDs = ['*']
opts.name_legacy = True
opts.notdef_outline = True
opts.recalc_bounds = True
opts.drop_tables += ['vhea', 'vmtx', 'VORG']
font = subset.load_font(src, opts)
sub = subset.Subsetter(opts)
sub.populate(unicodes=sorted(cps))
sub.subset(font)
subset.save_font(font, dst, opts)

kept = {cp for t in font['cmap'].tables for cp in t.cmap}
with open(cov, 'w') as f:
    f.write('Codepoints kept in NotoSerifCJKsc-Regular.subset.otf\n\n')
    for lo, hi, name in RANGES:
        n = sum(1 for cp in range(lo, hi + 1) if cp in kept)
        f.write(f'U+{lo:04X}-U+{hi:04X}  {name}: {n} glyphs\n')
    f.write(f'U+4E00-U+9FFF  CJK Unified Ideographs, GB2312 level 1+2: {sum(1 for cp in range(0x4E00, 0xA000) if cp in kept)} of {gb} requested\n')
    f.write(f'\nTotal mapped codepoints: {len(kept)}\n')
print('requested', len(cps), 'kept', len(kept), 'gb2312 hanzi', gb)
