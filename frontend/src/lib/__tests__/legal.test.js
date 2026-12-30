import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

import en from '../../i18n/legal.en.js'
import zh from '../../i18n/legal.zh.js'
import { LEGAL_DOCS, LEGAL_UPDATED, blockKind, isLegalPath, legalPath, loadLegal, showConsentGate } from '../legal.js'
import { needsAiConsent } from '../../api.js'

test('both languages have both documents, section for section', () => {
  for (const doc of LEGAL_DOCS) {
    assert.ok(en[doc].title && zh[doc].title && en[doc].intro && zh[doc].intro)
    assert.equal(en[doc].sections.length, zh[doc].sections.length, doc)
    en[doc].sections.forEach((section, i) => {
      const other = zh[doc].sections[i]
      assert.ok(section.h && other.h)
      assert.deepEqual(section.body.map(blockKind), other.body.map(blockKind), `${doc} section ${i + 1}`)
      section.body.forEach((block, j) => {
        if (Array.isArray(block)) assert.equal(block.length, other.body[j].length, `${doc} section ${i + 1} list`)
      })
    })
  }
})

test('the Chinese text is Chinese and the English text is not', () => {
  const han = /\p{Script=Han}/u
  for (const doc of LEGAL_DOCS) {
    assert.ok(han.test(JSON.stringify(zh[doc])))
    assert.ok(!han.test(JSON.stringify(en[doc])))
  }
})

test('the points review asks for are in the text', () => {
  const terms = JSON.stringify(en.terms)
  const privacy = JSON.stringify(en.privacy)
  assert.match(terms, /18 or older/)
  assert.match(terms, /no tolerance for objectionable content/)
  assert.match(terms, /within 24 hours/)
  assert.match(privacy, /DeepSeek/)
  assert.match(privacy, /Cloudflare R2/)
  assert.match(privacy, /Delete account/)
  assert.match(privacy, /does not track you/)
  for (const text of [terms, privacy, JSON.stringify(zh.terms), JSON.stringify(zh.privacy)]) {
    assert.match(text, /support@horizonyhj\.com/)
  }
})

test('loadLegal picks the language, English for anything else', async () => {
  assert.equal(await loadLegal('zh'), zh)
  assert.equal(await loadLegal('en'), en)
  assert.equal(await loadLegal('fr'), en)
})

test('the date is a real day', () => {
  assert.match(LEGAL_UPDATED, /^\d{4}-\d{2}-\d{2}$/)
  assert.ok(!Number.isNaN(Date.parse(LEGAL_UPDATED)))
})

test('the gate: signed in, not agreed, and not on a document', () => {
  assert.equal(showConsentGate({ needs_terms: true }, '/home'), true)
  assert.equal(showConsentGate({ needs_terms: true }, legalPath('terms')), false)
  assert.equal(showConsentGate({ needs_terms: true }, '/privacy'), false)
  assert.equal(showConsentGate({ needs_terms: false }, '/home'), false)
  assert.equal(showConsentGate({}, '/home'), false)        // an older server: never lock the app
  assert.equal(showConsentGate(null, '/home'), false)      // guests are not asked
  assert.equal(isLegalPath('/terms/x'), false)
})

test('only the coded 428 asks for the AI agreement', () => {
  assert.equal(needsAiConsent(428, { code: 'AI_CONSENT_REQUIRED' }), true)
  assert.equal(needsAiConsent(428, { code: 'OTHER' }), false)
  assert.equal(needsAiConsent(429, { code: 'AI_CONSENT_REQUIRED' }), false)
  assert.equal(needsAiConsent(428, undefined), false)
})

test('every AI page gets the question through api.js, none handles 428 itself', () => {
  for (const page of ['Tarot.jsx', 'Bazi.jsx', 'BaziCompat.jsx']) {
    const source = readFileSync(new URL(`../../pages/${page}`, import.meta.url), 'utf8')
    assert.ok(!source.includes('AI_CONSENT_REQUIRED'), page)
  }
})
