import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { breakLines, hang } from '../todLines.js'

const BANK = JSON.parse(readFileSync(
  new URL('../../../../Backend/data/tod_prompts.json', import.meta.url), 'utf8')).prompts
const bare = (s) => s.replace(/\s/g, '')

test('every prompt fits its card: five lines of ten characters, nothing lost', () => {
  for (const { id, text } of BANK) {
    const lines = breakLines(text)
    assert.ok(lines.length <= 5, `${id}: ${lines.length} lines`)
    assert.equal(bare(lines.join('')), bare(text), id)
    for (const line of lines) {
      const latin = [...line].filter(c => c < '\u2000').length
      assert.ok([...line].length - latin * .45 <= 10, `${id}: ${line}`)
      assert.ok(!/^[，。？！：；、）》」]/.test(line), `${id}: ${line}`)
    }
  }
})

const lengths = (id) => breakLines(BANK.find(p => p.id === id).text).map(line => line.length)

test('lines end where the sentence pauses, and keep a quotation whole', () => {
  assert.deepEqual(lengths('ice-d-61'), [8, 7])     // after its comma
  assert.deepEqual(lengths('adult-d-08'), [5, 6])   // before its opening mark
})

test('the closing mark hangs outside the line', () => {
  assert.deepEqual(hang('why？'), ['why', '？'])
  assert.deepEqual(hang('why'), ['why', ''])
})
