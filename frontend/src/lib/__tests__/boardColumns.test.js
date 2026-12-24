import test from 'node:test'
import assert from 'node:assert/strict'
import { BOARD_PAGE_SIZE, PHONE_SHORT_SIDE, TWO_COLUMN_MIN, columnCount, dealColumns, pageCount } from '../boardColumns.js'

test('one column below the threshold, two from it up', () => {
  assert.equal(columnCount(390), 1)
  assert.equal(columnCount(TWO_COLUMN_MIN - 1), 1)
  assert.equal(columnCount(TWO_COLUMN_MIN), 2)
  assert.equal(columnCount(1080), 2)
  assert.equal(columnCount(undefined), 1)
  assert.equal(columnCount(0), 1)
})

test('cards are dealt left, right in reading order', () => {
  assert.deepEqual(dealColumns([1, 2, 3, 4, 5, 6], 2), [[1, 3, 5], [2, 4, 6]])
  assert.deepEqual(dealColumns([1, 2, 3], 2), [[1, 3], [2]])
  assert.deepEqual(dealColumns([1], 2), [[1], []])
  assert.deepEqual(dealColumns([], 2), [[], []])
})

test('one column keeps the list whole and in order', () => {
  assert.deepEqual(dealColumns([1, 2, 3], 1), [[1, 2, 3]])
  assert.deepEqual(dealColumns([1, 2], 0), [[1, 2]])
  assert.deepEqual(dealColumns(null, 1), [[]])
})

test('page count follows the size the server reports', () => {
  assert.equal(BOARD_PAGE_SIZE % 2, 0, 'an even page fills both columns')
  assert.equal(pageCount(0, 6), 0)
  assert.equal(pageCount(6, 6), 1)
  assert.equal(pageCount(7, 6), 2)
  assert.equal(pageCount(11, 5), 3, 'an older server still paging by 5')
  assert.equal(pageCount(13, undefined), 3, 'no size in the response: the built-in one')
})

test('a phone is one column on its side too; a tablet or desktop is not', () => {
  assert.equal(columnCount(808, 390), 1)                    // 844 × 390
  assert.equal(columnCount(896, 430), 1)                    // 932 × 430
  assert.equal(columnCount(900, PHONE_SHORT_SIDE - 1), 1)
  assert.equal(columnCount(900, PHONE_SHORT_SIDE), 2)
  assert.equal(columnCount(988, 768), 2)                    // tablet, landscape
  assert.equal(columnCount(720, 768), 2)                    // tablet, portrait
  assert.equal(columnCount(390, 390), 1)
})
