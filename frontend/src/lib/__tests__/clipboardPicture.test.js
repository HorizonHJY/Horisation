import test from 'node:test'
import assert from 'node:assert/strict'
import { pastedPicture } from '../clipboardPicture.js'

const shot = { name: 'image.png', type: 'image/png' }
const paste = (files, text = '', html = '') => pastedPicture({ files, getData: type => type === 'text/plain' ? text : html })

test('a screenshot, or a picture copied from a page', () => {
  assert.equal(paste([shot]), shot)
  assert.equal(paste([shot], 'https://a.test/b.jpg', '<img src="https://a.test/b.jpg">'), shot)
})

test('a picture file copied in Finder comes with its name as text', () => {
  const file = { name: 'trip 1.jpg', type: 'image/jpeg' }
  assert.equal(paste([file], 'trip 1.jpg'), file)
})

test('cells or a paragraph stay words, though a picture of them comes along', () => {
  assert.equal(paste([shot], 'A1\tB1'), null)
  assert.equal(paste([shot], '42', '<table><td>42</td></table>'), null)
})

test('nothing to attach: words, or a file that is no picture', () => {
  assert.equal(paste([], 'hello'), null)
  assert.equal(paste([{ name: 'a.pdf', type: 'application/pdf' }]), null)
})
