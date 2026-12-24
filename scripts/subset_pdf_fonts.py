"""Build the three extra faces the listings PDF uses (Backend/Service/export_pdf.py).

Usage:
    python scripts/subset_pdf_fonts.py <NotoSerifCJKsc-SemiBold.otf> <PlayfairDisplay[wght].ttf> \
        <fa-solid-900.ttf> <fontawesome all.css> <out dir>

Writes into <out dir> (Backend/assets/fonts):
    NotoSerifCJKsc-SemiBold.subset.ttf   titles; same ranges as the Regular subset
                                         plus the 5 401 Big5 level-1 hanzi, so a
                                         display name in traditional characters
                                         is not a row of boxes
    NotoSerifCJKsc-Regular.subset.ttf    running text: the share card's
                                         NotoSerifCJKsc-Regular.subset.otf (already
                                         in <out dir>) with TrueType outlines
    PlayfairDisplay-SemiBold.subset.ttf  the wght=600 instance, Latin only; digits
                                         are the lining forms (the face defaults
                                         to old-style figures, wrong for prices)
    FontAwesome6Free-Solid.subset.ttf    every free solid icon (a category's icon
                                         is free text set by an admin), hinting
                                         and unused tables dropped
    fa-solid-map.json                    icon name -> codepoint, read from all.css

The two Noto faces are stored with TrueType (quadratic) outlines, converted
from the CFF originals with cu2qu at 1/1000 em. fpdf2 re-subsets every face
each time a PDF is written, and for CFF that means interpreting charstrings:
with both faces as CFF a 15-listing file took 0.65 s to build, with TrueType
outlines 0.48 s (the one-face layout it replaces took 0.49 s).

Sources and licences are listed in Backend/assets/fonts/README.md.
Needs fontTools (`pip install fonttools`).
"""
import json
import re
import sys
from pathlib import Path

from fontTools import subset
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.varLib import instancer

noto_src, playfair_src, fa_src, fa_css, out_dir = sys.argv[1:6]
out = Path(out_dir)

TEXT_RANGES = [
    (0x0020, 0x007E), (0x00A0, 0x00FF), (0x0100, 0x017F), (0x2000, 0x206F), (0x20A0, 0x20CF),
    (0x2100, 0x214F), (0x2190, 0x21FF), (0x2460, 0x24FF), (0x25A0, 0x25FF), (0x2600, 0x26FF),
    (0x2700, 0x27BF), (0x3000, 0x303F), (0x3040, 0x30FF), (0xFF00, 0xFFEF),
]


def _encodable(cp: int, codec: str) -> bytes | None:
    try:
        return chr(cp).encode(codec)
    except UnicodeEncodeError:
        return None


def noto_codepoints() -> set[int]:
    cps = {cp for lo, hi in TEXT_RANGES for cp in range(lo, hi + 1)}
    for cp in range(0x4E00, 0xA000):
        if _encodable(cp, 'gb2312'):
            cps.add(cp)
            continue
        b = _encodable(cp, 'big5')
        if b and len(b) == 2 and 0xA4 <= b[0] <= 0xC6:       # Big5 level 1: the common 5 401
            cps.add(cp)
    cps.add(0xFFFD)
    return cps


def _subset(font: TTFont, unicodes, dst: Path, *, features=(), hinting=True):
    opts = subset.Options()
    opts.layout_features = list(features)
    opts.name_IDs = ['*']
    opts.name_legacy = True
    opts.notdef_outline = True
    opts.recalc_bounds = True
    opts.hinting = hinting
    opts.glyph_names = False
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=sorted(unicodes))
    sub.subset(font)
    subset.save_font(font, str(dst), opts)
    return {cp for t in TTFont(str(dst))['cmap'].tables for cp in t.cmap}


def otf_to_ttf(src: Path, dst: Path, max_err: float = 1.0):
    """CFF outlines -> TrueType outlines, everything else kept."""
    font = TTFont(str(src))
    order = font.getGlyphOrder()
    glyphs = font.getGlyphSet()
    glyf = newTable('glyf')
    glyf.glyphOrder = order
    glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    font['loca'] = newTable('loca')
    font['glyf'] = glyf
    del font['CFF ']
    if 'VORG' in font:
        del font['VORG']
    font['head'].glyphDataFormat = 0
    maxp = font['maxp']
    maxp.tableVersion = 0x00010000
    for field in ('maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs', 'maxStackElements',
                  'maxSizeOfInstructions', 'maxComponentElements', 'maxPoints', 'maxContours',
                  'maxCompositePoints', 'maxCompositeContours', 'maxComponentDepth'):
        setattr(maxp, field, 0)
    maxp.maxZones = 1
    font['post'].formatType = 3.0
    font.sfntVersion = '\x00\x01\x00\x00'
    font.save(str(dst))


# ── Noto Serif CJK SC SemiBold ────────────────────────────────────────────────
opts = subset.Options()
opts.drop_tables += ['vhea', 'vmtx', 'VORG']
font = subset.load_font(noto_src, opts)
tmp = out / '_noto-semibold.otf'
kept = _subset(font, noto_codepoints(), tmp, features=['kern', 'liga', 'palt', 'ccmp', 'locl'])
otf_to_ttf(tmp, out / 'NotoSerifCJKsc-SemiBold.subset.ttf')
tmp.unlink()
print('NotoSerifCJKsc-SemiBold.subset.ttf', len(kept), 'codepoints')

# ── Noto Serif CJK SC Regular: the share card's subset, TrueType outlines ─────
otf_to_ttf(out / 'NotoSerifCJKsc-Regular.subset.otf', out / 'NotoSerifCJKsc-Regular.subset.ttf')
print('NotoSerifCJKsc-Regular.subset.ttf', len(TTFont(str(out / 'NotoSerifCJKsc-Regular.subset.ttf')).getBestCmap()), 'codepoints')

# ── Playfair Display SemiBold (static instance of the variable face) ──────────
vf = TTFont(playfair_src)
static = instancer.instantiateVariableFont(vf, {'wght': 600})
# Lining figures by default: point the digits at the glyphs `lnum` would pick.
cmap = static.getBestCmap()
lnum = {}
gsub = static['GSUB'].table
for rec in gsub.FeatureList.FeatureRecord:
    if rec.FeatureTag == 'lnum':
        for idx in rec.Feature.LookupListIndex:
            for st in gsub.LookupList.Lookup[idx].SubTable:
                st = getattr(st, 'ExtSubTable', st)
                lnum.update(getattr(st, 'mapping', {}))
swapped = 0
for table in static['cmap'].tables:
    for cp in range(0x30, 0x3A):
        g = table.cmap.get(cp)
        if g in lnum:
            table.cmap[cp] = lnum[g]
            swapped += 1
tmp = out / '_playfair-static.ttf'
static.save(str(tmp))
latin = {cp for lo, hi in [(0x20, 0x7E), (0xA0, 0xFF), (0x100, 0x17F), (0x2010, 0x2027), (0x2030, 0x203A), (0x20A0, 0x20CF)]
         for cp in range(lo, hi + 1)}
kept = _subset(TTFont(str(tmp)), latin, out / 'PlayfairDisplay-SemiBold.subset.ttf', features=['kern', 'liga'], hinting=False)
tmp.unlink()
print('PlayfairDisplay-SemiBold.subset.ttf', len(kept), 'codepoints,', 'digits remapped to lining' if swapped else 'digits already lining')

# ── Font Awesome 6 Free Solid ─────────────────────────────────────────────────
fa = TTFont(fa_src)
have = set(fa.getBestCmap())
css = Path(fa_css).read_text(encoding='utf-8')
names: dict[str, int] = {}
for block in re.finditer(r'((?:\.fa-[a-z0-9-]+:{1,2}before\s*,?\s*)+)\{\s*content:\s*"\\([0-9a-f]+)"', css):
    cp = int(block.group(2), 16)
    if cp in have:
        for name in re.findall(r'\.fa-([a-z0-9-]+):', block.group(1)):
            names[name] = cp
kept = _subset(fa, set(names.values()), out / 'FontAwesome6Free-Solid.subset.ttf', hinting=False)
(out / 'fa-solid-map.json').write_text(
    json.dumps({k: f'{v:04x}' for k, v in sorted(names.items()) if v in kept}, separators=(',', ':')) + '\n', encoding='utf-8')
print('FontAwesome6Free-Solid.subset.ttf', len(kept), 'icons,', len(names), 'names')
