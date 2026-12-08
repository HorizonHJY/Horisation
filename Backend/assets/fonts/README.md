# Fonts bundled with the backend

## NotoSerifCJKsc-Regular.subset.otf

Noto Serif CJK SC Regular, subset for `Backend/Service/export_card.py` (the
server-drawn Market share card). Licensed under the SIL Open Font License 1.1,
see `OFL.txt`. Source: https://github.com/notofonts/noto-cjk
(`Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf`, 24.5 MB).

The full face is too large to version, so it is cut down to 4.7 MB with
fontTools (`scripts/subset_export_font.py`). Coverage, 7 827 codepoints:

| Range | Block | Glyphs |
|---|---|---|
| U+0020–U+007E | Basic Latin | 95 |
| U+00A0–U+00FF | Latin-1 Supplement | 96 |
| U+0100–U+017F | Latin Extended-A | 30 |
| U+2000–U+206F | General Punctuation (incl. … – — ‘ ’ “ ”) | 34 |
| U+20A0–U+20CF | Currency Symbols | 3 |
| U+2100–U+214F | Letterlike Symbols | 16 |
| U+2190–U+21FF | Arrows | 25 |
| U+2460–U+24FF | Enclosed Alphanumerics | 160 |
| U+25A0–U+25FF | Geometric Shapes | 39 |
| U+2600–U+26FF | Miscellaneous Symbols | 50 |
| U+2700–U+27BF | Dingbats | 38 |
| U+3000–U+303F | CJK Symbols and Punctuation | 64 |
| U+3040–U+30FF | Hiragana + Katakana | 189 |
| U+4E00–U+9FFF | CJK Unified Ideographs, all 6 763 GB2312 hanzi | 6763 |
| U+FF00–U+FFEF | Halfwidth and Fullwidth Forms | 225 |

Not covered: hanzi outside GB2312 (most traditional-only forms, rare
characters), Hangul, Cyrillic, Greek, emoji. The renderer drops emoji and
other astral-plane characters before drawing; a BMP character the subset
lacks renders as the font's .notdef box.

Regenerate (needs `pip install fonttools`):

```sh
curl -L -o /tmp/NotoSerifCJKsc-Regular.otf \
  https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf
python3 scripts/subset_export_font.py /tmp/NotoSerifCJKsc-Regular.otf \
  Backend/assets/fonts/NotoSerifCJKsc-Regular.subset.otf /tmp/coverage.txt
```
