/** Light, dark, or whatever the device uses: the one choice behind Settings → Appearance. */
export const THEMES = ['light', 'dark', 'system']
const KEY = 'archbay.theme'

/** The saved choice, 'system' for someone who never made one. Older builds kept
 *  `theme` and wrote 'light' there for everyone, so only its 'dark' was a choice.
 *  The first-frame script in index.html reads the same two keys. */
export function savedTheme(storage = localStorage) {
  const saved = storage.getItem(KEY)
  if (THEMES.includes(saved)) return saved
  return storage.getItem('theme') === 'dark' ? 'dark' : 'system'
}

export const saveTheme = (theme, storage = localStorage) => storage.setItem(KEY, theme)
