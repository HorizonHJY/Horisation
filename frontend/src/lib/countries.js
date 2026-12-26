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

/** A guide's city, or its US state, as the reader's language writes it. */
export function placeName(country, city, t) {
  return country === 'US' && US_STATES.includes(city) ? t(`travel.states.${city}`) : city
}

/** "Japan, Kyoto" the way the reader's language orders it; the city may be empty. */
export function placeLabel(country, city, lang, t) {
  const name = countryName(country, lang)
  return city ? t('travel.place', { country: name, city: placeName(country, city, t) }) : name
}

/** [{ value, name }] in the reader's own alphabetical order. */
export function placeOptions(country, cities, lang, t) {
  return cities.map(value => ({ value, name: placeName(country, value, t) }))
    .sort((a, b) => a.name.localeCompare(b.name, LOCALE[lang] || 'en-US'))
}
