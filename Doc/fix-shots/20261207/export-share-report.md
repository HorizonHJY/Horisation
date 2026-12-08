# Market export share UX — verification

Branch `feat/export-share-ux` on base `617f163`. Scope: the Export dialog on
My Listings only. Listing data, print CSS and every other flow are untouched.

## What changed

- **PNG.** After Create image the body shows an "Image ready / 图片已生成"
  block (check icon + hint pointing at the green button). Footer: Close,
  secondary "Generate again / 重新生成" (returns to the preview), green
  `btn-success` "Save / Share image / 保存 / 分享图片" which calls the existing
  `saveImage()` from the tap, so iOS can open its share sheet.
- **PDF.** New primary "Generate PDF / 生成 PDF": each full-size `.pdf-sheet`
  in the print portal is rasterised with html2canvas (scale 2, CORS,
  `fonts.ready`, image `decode()`), added to a jsPDF A4 page as JPEG, and
  stored in state as `arch-bay-listings-YYYY-MM-DD.pdf`. The body then shows
  "PDF ready / PDF 已生成" and the green "Share / Save PDF / 分享 / 保存 PDF"
  button hands the File to `navigator.share` when `canShare` accepts it,
  otherwise downloads the blob (object URL revoked 10 s later). A dismissed
  share sheet (AbortError) is silent; a failed generation toasts
  `pdfFailed`. "Print / Save as PDF" stays as the secondary button.
- `jspdf` ^4.2.1 (installed 4.2.1) is imported with `import()` inside
  `handleCreatePdf` only.
- The PDF sheet photo now carries `crossOrigin="anonymous"` so the first
  `?export=1` load is a CORS request; otherwise Chrome caches it without the
  CORS header and html2canvas paints a grey box (same trap `exportSrc`
  documents for the PNG).
- The file-name date is now the local calendar day (both PNG and PDF); the
  PNG used the UTC day, which is tomorrow for an evening export in Chicago.
- i18n: `imageReady`, `imageReadyHint`, `saveShareImage`, `regenerate`,
  `createPdf`, `creatingPdf`, `pdfReady`, `pdfReadyHint`, `shareSavePdf`,
  `pdfFailed`, `printHint` added in en + zh; `pdfHint` reworded; the now
  unused `saveToPhotos` / `download` removed. `common.close` reused.

## Automated checks

- `cd frontend && npm test`: 28 passed (en/zh key parity, placeholders,
  CJK budget, bare-English lint on the export surface).
- `cd frontend && npm run build`: passed. Chunks (raw / gzip):

  | chunk | base 617f163 | this branch |
  |---|---|---|
  | index (main) | 894.50 kB / 262.53 kB | 898.44 kB / 263.59 kB |
  | html2canvas.esm | 201.42 kB / 47.70 kB | 201.42 kB / 47.70 kB |
  | jspdf.es.min | — | 390.51 kB / 127.29 kB (dynamic) |
  | index.es (canvg, jspdf's own lazy dep) | — | 150.87 kB / 51.43 kB (dynamic) |
  | purify.es (dompurify, jspdf's own lazy dep) | — | 32.02 kB / 12.38 kB (dynamic) |

  The main bundle grew by about 4 kB raw / 1 kB gzip (the new UI and
  strings). jspdf and its two optional helpers are loaded only when someone
  taps Generate PDF.

## Browser evidence

`frontend/tests/export-share.mjs` (Playwright, headless Chrome for Testing,
Vite on 127.0.0.1:5187, mocked API, no account data). en + zh × 390 + 1440:

- `export-share-png-ready-<lang>-<width>.png`: "Image ready" block, image,
  Generate again, green Save / Share image.
- `export-share-pdf-before-<lang>-<width>.png`: PDF tab before generation
  (hint, Print as secondary, Generate PDF primary).
- `export-share-pdf-ready-<lang>-<width>.png`: "PDF ready" block, green
  Share / Save PDF, Print kept as secondary.
- `export-share-pdf-ready-dark-zh-390.png`: dark theme contrast pass.
- `export-share-checks.json`: all assertions, 0 problems.

Asserted per run: result-block title text and icon; exactly one
`.btn-success` with the expected label and computed background
`rgb(30,126,60)` (`--success`); Generate again clears the block; the PDF
file name; the PDF is `%PDF-`, has 4 `/Page` objects for 4 sheets and 4
JPEG streams; page 1 decodes at 1588×2246 (A4 at scale 2), with text ink
and 6.3 % of pixels in the fixture photo colour (a grey-box or blank
render fails this); no page errors and no console errors; WCAG contrast of
the block text, hint and footer buttons ≥ 4.96:1 (dark ≥ 5.87:1).

Branches: at 390 `navigator.share`/`canShare` are mocked — the PNG and the
PDF each arrive as one File of the right type and name, a first PDF share
that throws AbortError produces no toast, and the second succeeds. At 1440
share is removed to model a desktop browser, and both buttons produce a
real download whose bytes are inspected.

**Not testable headlessly:** the real iOS share sheet (and Save to Files /
Save Image inside it). The check stops at the `navigator.share` call with
the File. Please try once on a phone after deploy.

## Independent review

Isolated Claude Sonnet 4.6 review of the diff (code-reviewer persona):
**APPROVE**, no P1. P2 notes and what was done:

- Detached-node capture if the portal unmounts mid-generation: added an
  `isConnected` guard in the sheet loop, so it fails to a toast instead of a
  blank page. (The loading overlay already blocks interaction during the run.)
- `withLoading` must re-throw for the `pdfFailed` toast to fire: confirmed,
  it is `try { return await promise } finally { hide() }`.
- Removed `saveToPhotos` / `download` keys: confirmed unused repo-wide.
- Harness asserted on a raw share-call count: now filters by
  `application/pdf`.
- `showToast` after the dialog closes mid-generation: left as is; it only
  sets Market page state.

## Deviations / notes

- Added `createPdf` and `printHint` keys beyond the requested list: the
  primary button needs a label and the old hint only described the print
  path.
- The PDF ready block sits above the scaled preview, which is kept because
  the print portal must stay mounted for Print and for a second share.
- Bootstrap's own hover shade for `.btn-success` (#157347) is slightly
  different from `--success`; pre-existing for every green button.
- No push, no deploy.
