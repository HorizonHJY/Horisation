import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cropsByLevel, levelName, shopStatus } from '../farmShop.js'
import { translate } from '../../i18n/dict.js'

const levels = [{ level: 1, name: 'zh1', name_en: 'New', xp: 0 }, { level: 2, name: 'zh2', name_en: 'Old', xp: 100 }]
const progress = { xp: 40, level: 1, level_name: 'zh1', level_name_en: 'New' }

test('each locked state carries its own distance to the goal', () => {
  const ctx = { coins: 120, progress, levels }
  assert.deepEqual(shopStatus({ unlocked: true, unlock_price: 50 }, ctx), { kind: 'unlocked', ok: false })
  assert.deepEqual(shopStatus({ unlocked: false, unlock_price: 800, unlock_level: null }, ctx), { kind: 'coins', ok: false, price: 800, short: 680 })
  assert.deepEqual(shopStatus({ unlocked: false, unlock_price: 120, unlock_level: null }, ctx), { kind: 'coins', ok: true, price: 120, short: 0 })
  assert.deepEqual(shopStatus({ unlocked: false, unlock_price: null, unlock_level: 2 }, ctx), { kind: 'level', ok: false, level: 2, target: levels[1], xpShort: 60 })
  assert.deepEqual(shopStatus({ slug: 'fertilizer', price: 20 }, ctx), { kind: 'coins', ok: true, price: 20, short: 0 })
  assert.deepEqual(shopStatus({ slug: 'plot', next_slot: null, price: null }, ctx), { kind: 'maxed', ok: false })
})
test('a payload without progress still names the level and invents no distance', () => {
  const status = shopStatus({ unlocked: false, unlock_level: 3 }, { coins: 0 })
  assert.deepEqual(status, { kind: 'level', ok: false, level: 3, target: null, xpShort: null })
  assert.equal(levelName(status.target, 'en'), '')
})
test('level names follow the language for rows and progress alike', () => {
  assert.equal(levelName(levels[1], 'zh'), 'zh2')
  assert.equal(levelName(progress, 'en'), 'New')
  assert.equal(levelName({ name: 'zh only' }, 'en'), 'zh only')
})
test('crops are listed under the level that unlocks them', () => {
  assert.deepEqual(cropsByLevel([{ items: [{ slug: 'carrot', unlock_level: null }, { slug: 'fertilizer' }] }, { items: [{ slug: 'grape', unlock_level: 4 }] }]), { 4: ['grape'] })
})
test('every XP rule in xp_db.py has a name in both languages', () => {
  const source = readFileSync(new URL('../../../../Backend/Controller/xp_db.py', import.meta.url), 'utf8')
  const kinds = [...source.match(/^RULES = \{([\s\S]*?)^\}/m)[1].matchAll(/^\s*'(\w+)':/gm)].map(m => m[1])
  assert.ok(kinds.length >= 10)
  for (const kind of [...kinds, 'review_recv']) for (const lang of ['en', 'zh']) {
    const key = `farm.xpGuide.kind.${kind}`
    assert.ok(!translate(lang, key).includes(key), `${lang}: ${key}`)
  }
})
