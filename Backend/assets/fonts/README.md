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

## Faces for the listings PDF (`Backend/Service/export_pdf.py`)

All four are subsets, shipped with the backend, and licensed under the
**SIL Open Font License 1.1** (`OFL.txt`); the Font Awesome icon designs are
additionally CC BY 4.0. They are rebuilt by `scripts/subset_pdf_fonts.py`
(needs `pip install fonttools brotli`).

| File | Face | Used for | Source | Size | Coverage |
|---|---|---|---|---|---|
| `NotoSerifCJKsc-SemiBold.subset.ttf` | Noto Serif CJK SC SemiBold | Chinese in titles, the cover name, values | https://github.com/notofonts/noto-cjk (`Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-SemiBold.otf`) | 7.7 MB | the ranges in the table above plus the Big5 level-1 hanzi (common traditional forms), 9 900 codepoints |
| `NotoSerifCJKsc-Regular.subset.ttf` | Noto Serif CJK SC Regular | body text, labels | the `.subset.otf` above, same 7 827 codepoints | 5.3 MB | as above |
| `PlayfairDisplay-SemiBold.subset.ttf` | Playfair Display, static instance at wght 600 | Latin letters and digits in titles, prices, the cover | https://github.com/google/fonts (`ofl/playfairdisplay/PlayfairDisplay[wght].ttf`) | 56 KB | Basic Latin, Latin-1, Latin Extended-A, punctuation, 338 codepoints; digits are the lining figures |
| `FontAwesome6Free-Solid.subset.ttf` + `fa-solid-map.json` | Font Awesome 6 Free Solid 6.4.0 | category icons, arrows, contact icons | npm `@fortawesome/fontawesome-free@6.4.0` (`webfonts/fa-solid-900.ttf`, names from `css/all.css`) | 357 KB | 1 390 icons; the JSON maps `fa-couch` style names to codepoints |

The two Noto faces are stored with TrueType outlines (converted from the CFF
originals with fontTools' cu2qu). fpdf2 re-subsets every face on each build,
and the CFF path made a 16-page file take twice as long; the Regular `.ttf`
therefore duplicates the `.otf` the share card still uses.

The PDF draws each character with the first face in its chain that has it
(Playfair → Noto SemiBold → Noto Regular for titles). A character none of
them has (emoji, Hangul, rare hanzi) is left out of the PDF rather than drawn
as a box.
