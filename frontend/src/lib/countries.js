import { REGIONS, VARIANTS } from '../i18n/regions.js'

/* Country names come from the browser, so the app stores only the two-letter
   code. Safari 14.0 has no Intl.DisplayNames and shows the code. */
const LOCALE = { zh: 'zh-CN', en: 'en-US' }

export function countryName(code, lang) {
  try {
    return new Intl.DisplayNames([LOCALE[lang] || 'en-US'], { type: 'region' }).of(code) || code
  } catch { return code }
}

/** [{ code, name }] in the reader's own alphabetical order. */
export function countryOptions(codes, lang) {
  return codes.map(code => ({ code, name: countryName(code, lang) }))
    .sort((a, b) => a.name.localeCompare(b.name, LOCALE[lang] || 'en-US'))
}

/* The second level in the US is the state, stored by its English name. The
   server holds the same list (travel_guide_db.US_STATES). */
export const US_STATES = [
  'Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware',
  'District of Columbia', 'Florida', 'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 'Kansas',
  'Kentucky', 'Louisiana', 'Maine', 'Maryland', 'Massachusetts', 'Michigan', 'Minnesota', 'Mississippi',
  'Missouri', 'Montana', 'Nebraska', 'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
  'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'Oregon', 'Pennsylvania', 'Rhode Island',
  'South Carolina', 'South Dakota', 'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington',
  'West Virginia', 'Wisconsin', 'Wyoming',
]

const regionMaps = new Map()
/** { English name: Chinese name } of a country's provinces or the like. Empty
    where there is no fixed list (Hong Kong, Singapore, Monaco, ...). */
function regionsOf(country) {
  // The code can come from the address bar, so "constructor" must find nothing.
  const rows = Object.prototype.hasOwnProperty.call(REGIONS, country) ? REGIONS[country].split('|') : []
  if (!regionMaps.has(country)) regionMaps.set(country, new Map(rows.map(r => r.split('='))))
  return regionMaps.get(country)
}

/** What the second level can be picked from, as stored; empty: type it. */
export function regionList(country) {
  return country === 'US' ? US_STATES : [...regionsOf(country).keys()]
}

// Letters that are not a plain one with an accent, and Traditional and Japanese characters.
const LETTERS = new Map([['\u0111', 'd'], ['\u0131', 'i'], ['\u0142', 'l'], ['\u00f8', 'o'], ...(VARIANTS.match(/../g).map(p => [p[0], p[1]]))])
const plain = s => [...s.normalize('NFD').replace(/\p{M}/gu, '').replace(/[\s\-.'\u00b7\u2010-\u2015\u2018\u2019]/g, '').toLowerCase()]
  .map(c => LETTERS.get(c) || c).join('')
// Words for province, city, prefecture and the like that end a Chinese name.
const KIND = /(\u7279\u522b\u81ea\u6cbb[\u9053\u5e02]|(\u58ee\u65cf|\u56de\u65cf|\u7ef4\u543e\u5c14)?\u81ea\u6cbb\u533a|\u81ea\u6cbb\u5e02|\u7279\u522b\u5e02|\u5e7f\u57df\u5e02|\u7279\u533a|\u5927\u533a|\u7fa4\u5c9b|\u73af\u7901|[\u7701\u5e02\u53bf\u5dde\u5e9c\u90fd\u9053\u533a\u90e1\u90a6\u5c9b])$/
const aliasMaps = new Map()
/** The region somebody meant by what they typed: "fujian" and its Chinese name
    with or without the word for province are all Fujian. '' when it is no
    region, or could be two. */
export function regionFor(country, text) {
  if (country === 'US') return US_STATES.includes(text) ? text : ''
  if (!aliasMaps.has(country)) {
    const full = new Map(), short = new Map()
    for (const [en, zh] of regionsOf(country)) {
      full.set(plain(en), en).set(plain(zh), en)
      const bare = plain(zh.replace(KIND, ''))
      if (bare.length > 1) short.set(bare, short.has(bare) ? '' : en)
    }
    aliasMaps.set(country, { full, short })
  }
  const { full, short } = aliasMaps.get(country), typed = plain(text)
  if (full.has(typed) || short.get(typed)) return full.get(typed) || short.get(typed)
  // A word like "city" too many is dropped for a listed name that has none (Seoul City). Where a
  // city and the region around it share the name (Sofia), only "city" means the city.
  const bare = typed.replace(KIND, '')
  return ((short.get(bare) || typed.endsWith('\u5e02')) && full.get(bare)) || ''
}

/** A city or region as the reader's language writes it. What people typed
    themselves is shown as typed. */
export function placeName(country, city, lang, t) {
  if (country === 'US') return US_STATES.includes(city) ? t(`travel.states.${city}`) : city
  return (lang === 'zh' && regionsOf(country).get(city)) || city
}

/** "Japan, Kyoto" the way the reader's language orders it; the city may be empty. */
export function placeLabel(country, city, lang, t) {
  const name = countryName(country, lang)
  return city ? t('travel.place', { country: name, city: placeName(country, city, lang, t) }) : name
}

/** [{ value, name }] in the reader's own alphabetical order. */
export function placeOptions(country, cities, lang, t) {
  return cities.map(value => ({ value, name: placeName(country, value, lang, t) }))
    .sort((a, b) => a.name.localeCompare(b.name, LOCALE[lang] || 'en-US'))
}

/** What to pick from on a trip: the regions, then places of other guides and the
    trip's own one (`kept`) where they are not one of the regions. */
export function placeChoices(country, guideCities, kept) {
  const typed = [...(country === 'US' ? [] : guideCities), ...(kept ? [kept] : [])]
  return [...regionList(country), ...new Set(typed.filter(c => !regionFor(country, c)))]
}

/** The search on the guides page: one entry for each place that has a guide,
    with every spelling it is stored under. [{ value, cities }] */
export function placeGroups(country, cities) {
  const groups = new Map()
  for (const city of cities) {
    const value = regionFor(country, city) || city
    groups.set(value, [...(groups.get(value) || []), city])
  }
  return [...groups].map(([value, spellings]) => ({ value, cities: spellings }))
}
