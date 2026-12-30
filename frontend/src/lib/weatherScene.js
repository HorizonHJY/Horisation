export const SCENE_CODES = {
  clear: [0, 1],
  'partly-cloudy': [2],
  overcast: [3],
  fog: [45, 48],
  haze: [],
  windy: [],
  'rain-light': [51, 53, 61, 80],
  'rain-moderate': [55, 63, 81],
  'rain-heavy': [65, 82],
  thunderstorm: [95],
  sleet: [56, 57, 66, 67],
  hail: [96, 99],
  'snow-light': [71, 77, 85],
  'snow-moderate': [73],
  'snow-heavy': [75, 86],
}
export const CONDITIONS = Object.keys(SCENE_CODES)
export const SCENES = CONDITIONS.flatMap((c) => [c, c + '-night'])
export const conditionFromWmo = (code) =>
  CONDITIONS.find((c) => SCENE_CODES[c].includes(code)) ?? 'overcast'
export const condKey = (c) => 'weather.cond.' + c.replace(/-(.)/g, (_, x) => x.toUpperCase())
export const applyWind = (c, wind, gust) =>
  ['clear', 'partly-cloudy', 'overcast'].includes(c) && (wind >= 40 || gust >= 60) ? 'windy' : c
export function sceneFor({ wmo, wind, gust, night }) {
  const c = applyWind(conditionFromWmo(wmo), wind, gust)
  return night ? c + '-night' : c
}
const FALL = {
  'rain-light': ['rain2'],
  'rain-moderate': ['rain2', 'rain1'],
  'rain-heavy': ['rain2', 'rain1', 'rain1'],
  thunderstorm: ['rain2', 'rain1'],
  sleet: ['rain2', 'snow2'],
  hail: ['rain2', 'hail'],
  'snow-light': ['snow3', 'snow2'],
  'snow-moderate': ['snow3', 'snow2', 'snow1'],
  'snow-heavy': ['snow3', 'snow2', 'snow2', 'snow1'],
}
/** Which paintings ArchScene lays together for a scene: the light everything is
 *  painted in, the ground (night has a snowy one), the clouds, what falls. */
export function sceneArt(scene) {
  const c = scene.replace(/-night$/, '')
  const night = c !== scene
  const snow = /^(snow|sleet)/.test(c)
  const fair = /^(clear|partly|windy|haze)/.test(c)
  const light = night ? 'night' : snow ? 'snow' : fair ? 'day' : 'rain'
  return {
    light,
    ground: night && snow ? 'nightsnow' : light,
    clouds: c === 'clear' ? null : night && !fair ? 'deck' : light,
    fair,
    fall: FALL[c] ?? [],
  }
}
function minutes(value) {
  const m = /T([01]\d|2[0-3]):([0-5]\d)/.exec(value)
  return m ? Number(m[1]) * 60 + Number(m[2]) : null
}
export function isNight(now, sunrise, sunset) {
  const time = minutes('T' + now.toLocaleTimeString('en-GB', { timeZone: 'America/Chicago' }))
  const start = minutes(sunrise),
    end = minutes(sunset)
  return start == null || end == null ? time < 360 || time >= 1080 : time < start || time >= end
}
