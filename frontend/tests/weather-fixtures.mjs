import { json } from './smoke-lib.mjs'
export async function mockWeather(context) {
  const city = 'St. Louis'
  await context.route(
    '**/api/weather',
    json({
      ok: true,
      city,
      wmo: 3,
      temp_c: 13,
      temp_f: 56,
      feels_like_c: 11,
      feels_like_f: 52,
      tomorrow: { wmo: 63, high_c: 17, high_f: 62, low_c: -2, low_f: 29 },
    }),
  )
  const points = Array.from({ length: 31 }, (_, i) => {
    const hi = 10 + Math.round(Math.sin(i * 0.7) * 4) + Math.floor(i / 5)
    const lo = hi - 8
    return {
      date: new Date(Date.UTC(2026, 11, i + 1)).toISOString().slice(0, 10),
      is_today: i === 23,
      is_forecast: i > 23,
      wmo: i % 4,
      hi_c: hi,
      lo_c: lo,
      hi_f: Math.round(hi * 1.8 + 32),
      lo_f: Math.round(lo * 1.8 + 32),
    }
  })
  await context.route('**/api/weather/history', json({ ok: true, city, points }))
}
