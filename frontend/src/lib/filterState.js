// Pure filter-state helpers shared by FilterSheet, the pages that use it and
// the node tests. No React, no DOM, so `node --test` can import it directly.
//
// A *schema* is an ordered list of sections. A *value* is one plain object
// keyed by section: a `multi` section holds an array of option codes, a
// `single` section holds one code (its `defaultValue` when nothing is
// chosen), a `toggle` section holds a boolean.
//
//   { key: 'condition', type: 'multi', title: 'Condition', param: 'cond',
//     options: [{ value: 'new', label: 'Brand new', icon: 'fa-certificate' }] }
//
// `param` is the query-string name for pages whose filters live in the URL.
// Every helper returns a new object; nothing here mutates its input, which
// is what lets a sheet edit a draft while the applied value stays put.

export function sectionDefault(section) {
  if (section.type === 'multi')  return []
  if (section.type === 'toggle') return false
  return section.defaultValue ?? section.options?.[0]?.value ?? ''
}

/** A value with every section at its default: what Reset produces. */
export function emptyValue(schema) {
  return Object.fromEntries(schema.map(s => [s.key, sectionDefault(s)]))
}

/** Fill in missing sections, drop unknown codes and duplicates. Accepts a
 *  Set for a multi section so older callers keep working. */
export function normalizeValue(schema, value) {
  const src = value || {}
  const out = {}
  for (const s of schema) {
    const v = src[s.key]
    if (s.type === 'multi') {
      const allowed = new Set((s.options || []).map(o => o.value))
      const list = Array.isArray(v) ? v : v instanceof Set ? [...v] : []
      out[s.key] = [...new Set(list)].filter(c => allowed.has(c))
    } else if (s.type === 'toggle') {
      out[s.key] = v === true
    } else {
      out[s.key] = (s.options || []).some(o => o.value === v) ? v : sectionDefault(s)
    }
  }
  return out
}

export function isSectionDefault(section, v) {
  if (section.type === 'multi')  return !v || v.length === 0
  if (section.type === 'toggle') return v !== true
  return v == null || v === sectionDefault(section)
}

/** Number of active criteria, defaults excluded. Each chosen code in a
 *  multi section counts once, so the number matches the chips shown. */
export function countActive(schema, value) {
  const v = normalizeValue(schema, value)
  let n = 0
  for (const s of schema) {
    if (isSectionDefault(s, v[s.key])) continue
    n += s.type === 'multi' ? v[s.key].length : 1
  }
  return n
}

export function isAllDefault(schema, value) {
  return countActive(schema, value) === 0
}

/** The chips a summary row shows: one per active code, in schema order. */
export function activeChips(schema, value) {
  const v = normalizeValue(schema, value)
  const chips = []
  for (const s of schema) {
    if (isSectionDefault(s, v[s.key])) continue
    if (s.type === 'multi') {
      for (const code of v[s.key]) {
        const o = s.options.find(x => x.value === code)
        chips.push({ sectionKey: s.key, code, label: o?.label ?? String(code), icon: o?.icon, tone: s.tone })
      }
    } else if (s.type === 'toggle') {
      const o = s.options?.[0]
      chips.push({ sectionKey: s.key, code: true, label: o?.label ?? s.title, icon: o?.icon, tone: s.tone })
    } else {
      const o = s.options.find(x => x.value === v[s.key])
      chips.push({ sectionKey: s.key, code: v[s.key], label: o?.label ?? String(v[s.key]), icon: o?.icon, tone: s.tone })
    }
  }
  return chips
}

/** Flip one option. multi: add/remove the code; single: choose it (choosing
 *  the current one again keeps it); toggle: invert. */
export function toggleOption(schema, value, sectionKey, code) {
  const v = normalizeValue(schema, value)
  const s = schema.find(x => x.key === sectionKey)
  if (!s) return v
  if (s.type === 'multi') {
    const list = v[sectionKey]
    return { ...v, [sectionKey]: list.includes(code) ? list.filter(c => c !== code) : [...list, code] }
  }
  if (s.type === 'toggle') return { ...v, [sectionKey]: !v[sectionKey] }
  return { ...v, [sectionKey]: code }
}

/** Remove one chip: the code from a multi section, or reset the section. */
export function removeChip(schema, value, sectionKey, code) {
  const v = normalizeValue(schema, value)
  const s = schema.find(x => x.key === sectionKey)
  if (!s) return v
  if (s.type === 'multi') return { ...v, [sectionKey]: v[sectionKey].filter(c => c !== code) }
  return { ...v, [sectionKey]: sectionDefault(s) }
}

/** Value → query-string patch. Sections at their default map to '' so the
 *  caller can delete the param; multi codes join with commas. */
export function toParams(schema, value) {
  const v = normalizeValue(schema, value)
  const out = {}
  for (const s of schema) {
    if (!s.param) continue
    if (isSectionDefault(s, v[s.key])) { out[s.param] = ''; continue }
    if (s.type === 'multi')       out[s.param] = v[s.key].join(',')
    else if (s.type === 'toggle') out[s.param] = '1'
    else                          out[s.param] = String(v[s.key])
  }
  return out
}

/** Query string → value. `get(name)` returns the raw param or null. */
export function fromParams(schema, get) {
  const raw = {}
  for (const s of schema) {
    if (!s.param) continue
    const str = get(s.param)
    if (str == null || str === '') continue
    if (s.type === 'multi')       raw[s.key] = String(str).split(',').filter(Boolean)
    else if (s.type === 'toggle') raw[s.key] = str === '1' || str === 'true'
    else                          raw[s.key] = str
  }
  return normalizeValue(schema, raw)
}
