import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { makeFmt, parseTs } from '../fmt.js'

const METHODS = ['date', 'time', 'datetime', 'monthDay', 'weekdayDate', 'dayTime']
const WINTER = {
  en: ['Dec 16, 2026', '21:00', 'Dec 16, 2026, 21:00', 'Dec 16', 'Wed, Dec 16', 'Dec 16, 21:00'],
  zh: ['2026年12月16日', '21:00', '2026年12月16日 21:00', '12月16日', '12月16日周三', '12月16日 21:00'],
}
const DATE_ONLY = {
  en: ['Dec 17, 2026', '06:00', 'Dec 17, 2026, 06:00', 'Dec 17', 'Thu, Dec 17', 'Dec 17, 06:00'],
  zh: ['2026年12月17日', '06:00', '2026年12月17日 06:00', '12月17日', '12月17日周四', '12月17日 06:00'],
}
const SHAPES = [
  ['naive T', '2026-12-17T03:00:00'],
  ['naive microseconds', '2026-12-17T03:00:00.123456'],
  ['naive space', '2026-12-17 03:00:00'],
  ['UTC Z', '2026-12-17T03:00:00Z'],
  ['UTC lowercase z', '2026-12-17T03:00:00z'],
  ['UTC offset', '2026-12-17T03:00:00+00:00'],
  ['UTC compact offset', '2026-12-17T03:00:00+0000'],
  ['Friends Chicago offset', '2026-12-16T21:00:00-06:00'],
]

for (const lang of ['en', 'zh']) {
  const fmt = makeFmt(lang)
  for (const [shape, iso] of SHAPES) {
    test(`${lang}: ${shape} resolves to the same Chicago evening without a double shift`, () => {
      assert.equal(parseTs(iso).getTime(), Date.UTC(2026, 11, 17, 3, 0, 0, shape === 'naive microseconds' ? 123 : 0))
      assert.deepEqual(METHODS.map(method => fmt[method](iso)), WINTER[lang])
    })
  }

  test(`${lang}: date-only keeps its entered calendar day in Chicago`, () => {
    assert.equal(parseTs('2026-12-17').toISOString(), '2026-12-17T12:00:00.000Z')
    assert.deepEqual(METHODS.map(method => fmt[method]('2026-12-17')), DATE_ONLY[lang])
  })

  test(`${lang}: April 7 date-only stays April 7 in all six formatters`, () => {
    assert.equal(parseTs('2025-04-07').getTime(), Date.UTC(2025, 3, 7, 12))
    assert.deepEqual(METHODS.map(method => fmt[method]('2025-04-07')), lang === 'en'
      ? ['Apr 7, 2025', '07:00', 'Apr 7, 2025, 07:00', 'Apr 7', 'Mon, Apr 7', 'Apr 7, 07:00']
      : ['2025年4月7日', '07:00', '2025年4月7日 07:00', '4月7日', '4月7日周一', '4月7日 07:00'])
  })

  test(`${lang}: spring-forward date-only stays March 9 at Chicago daylight time`, () => {
    assert.equal(parseTs('2025-03-09').getTime(), Date.UTC(2025, 2, 9, 12))
    assert.deepEqual(METHODS.map(method => fmt[method]('2025-03-09')), lang === 'en'
      ? ['Mar 9, 2025', '07:00', 'Mar 9, 2025, 07:00', 'Mar 9', 'Sun, Mar 9', 'Mar 9, 07:00']
      : ['2025年3月9日', '07:00', '2025年3月9日 07:00', '3月9日', '3月9日周日', '3月9日 07:00'])
  })

  test(`${lang}: zoned UTC midnight remains an instant, not a noon calendar date`, () => {
    const iso = '2025-04-07T00:00:00Z'
    assert.equal(parseTs(iso).getTime(), Date.UTC(2025, 3, 7))
    assert.deepEqual(METHODS.map(method => fmt[method](iso)), lang === 'en'
      ? ['Apr 6, 2025', '19:00', 'Apr 6, 2025, 19:00', 'Apr 6', 'Sun, Apr 6', 'Apr 6, 19:00']
      : ['2025年4月6日', '19:00', '2025年4月6日 19:00', '4月6日', '4月6日周日', '4月6日 19:00'])
  })

  test(`${lang}: July observes Chicago daylight saving time`, () => {
    assert.equal(fmt.time('2026-07-01T03:00:00'), '22:00')
    assert.equal(fmt.monthDay('2026-07-01T03:00:00'), lang === 'en' ? 'Jun 30' : '6月30日')
  })

  test(`${lang}: empty values stay empty and invalid values use the explicit fallback`, () => {
    for (const method of METHODS) {
      for (const value of ['', null, undefined]) assert.equal(fmt[method](value), '')
      for (const value of ['garbage', '   ', new Date(NaN)]) assert.equal(fmt[method](value), String(value))
    }
  })

  test(`${lang}: Feedback's two-hour-old naive timestamp produces a past phrase`, () => {
    const now = Date.now()
    const naive = new Date(now - 2 * 3600_000).toISOString().slice(0, -1)
    const age = now - parseTs(naive)
    const text = fmt.relative(-Math.max(0, age))
    assert.equal(age, 2 * 3600_000)
    if (lang === 'en') assert.equal(text, '2 hours ago')
    else assert.ok(text.includes('前'), text)
  })
}

test('parseTs preserves Date identity and numeric epoch milliseconds', () => {
  const date = new Date('2026-12-17T03:00:00Z')
  assert.equal(parseTs(date), date)
  for (const ms of [date.getTime(), 0, -1]) assert.equal(parseTs(ms).getTime(), ms)
})

test('parseTs returns an invalid Date for empty or unparseable input', () => {
  for (const value of ['', null, undefined, 'garbage', '   ', NaN]) {
    assert.ok(Number.isNaN(parseTs(value).getTime()), String(value))
  }
  assert.equal(parseTs(' 2026-12-17T03:00:00 ').toISOString(), '2026-12-17T03:00:00.000Z')
})

test('formatting is identical in fresh Chicago and UTC host processes', () => {
  const script = `
    import { makeFmt, parseTs } from ${JSON.stringify(new URL('../fmt.js', import.meta.url).href)}
    const values = ${JSON.stringify([...SHAPES.map(([, iso]) => iso), '2026-12-17', '2026-07-01T03:00:00', '2025-04-07', '2025-03-09', '2025-04-07T00:00:00Z'])}
    console.log(JSON.stringify(['en', 'zh'].map(lang => {
      const fmt = makeFmt(lang)
      return values.map(iso => [parseTs(iso).getTime(), ...${JSON.stringify(METHODS)}.map(method => fmt[method](iso))])
    })))
  `
  const output = zone => {
    const result = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
      env: { ...process.env, TZ: zone }, encoding: 'utf8',
    })
    assert.equal(result.status, 0, result.stderr)
    return result.stdout
  }
  assert.equal(output('UTC'), output('America/Chicago'))
})

test('monthYear names the month a date-only value belongs to, in both languages', () => {
  assert.equal(makeFmt('en').monthYear('2026-12-01'), 'December 2026')
  assert.equal(makeFmt('zh').monthYear('2026-12-01'), '2026年12月')
  assert.equal(makeFmt('en').monthYear(''), '')
})
