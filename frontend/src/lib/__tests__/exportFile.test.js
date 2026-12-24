// CJK is written as escapes: this file is not UI copy and must not count against the i18n budget.
import test from 'node:test'
import assert from 'node:assert/strict'
import { cleanExportName, dispositionName, requestedExportName } from '../exportFile.js'

test('the RFC 5987 name wins over the ASCII one', () => {
  const header = `inline; filename="arch-bay-listings-2026-12-24.pdf"; filename*=UTF-8''Anya_2026-12-24_%E4%BA%8C%E6%89%8Blisting.pdf`
  assert.equal(dispositionName(header), 'Anya_2026-12-24_\u4e8c\u624blisting.pdf')
})

test('a header with only filename="…" still works', () => {
  assert.equal(dispositionName('inline; filename="arch-bay-listings-2026-12-24.png"'), 'arch-bay-listings-2026-12-24.png')
  assert.equal(dispositionName('attachment; filename="market-2026-12-24.zip"'), 'market-2026-12-24.zip')
})

test('a broken escape falls back to the plain name; nothing at all is null', () => {
  assert.equal(dispositionName(`inline; filename="a.pdf"; filename*=UTF-8''%E4%ZZ`), 'a.pdf')
  assert.equal(dispositionName(''), null)
  assert.equal(dispositionName(null), null)
})

test('the nine forbidden characters and control characters are dropped', () => {
  assert.equal(cleanExportName('a/b\\c:d*e?f"g<h>i|j'), 'abcdefghij')
  assert.equal(cleanExportName('\u6211\u7684\t\u95f2\u7f6e\n\u6e05\u5355'), '\u6211\u7684\u95f2\u7f6e\u6e05\u5355')
  assert.equal(cleanExportName('Anya \u7684\u95f2\u7f6e (12\u6708).pdf'), 'Anya \u7684\u95f2\u7f6e (12\u6708).pdf')
})

test('an emptied box asks for the default name', () => {
  assert.equal(requestedExportName(''), null)
  assert.equal(requestedExportName('  ///  '), null)
  assert.equal(requestedExportName('.pdf'), null)
  assert.equal(requestedExportName(' \u6211\u7684\u95f2\u7f6e.PDF '), '\u6211\u7684\u95f2\u7f6e')
})
