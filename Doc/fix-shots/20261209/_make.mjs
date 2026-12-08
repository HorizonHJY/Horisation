// Standalone preview generator: reads the i18n dict and produces two static
// HTML files showing the Profile XP block / name pill / pet hint / bio
// placeholder in English and Chinese, so the EN screenshot proves the fix.
import { readFileSync, writeFileSync } from 'node:fs'
import { translate, flatten } from '../../../frontend/src/i18n/dict.js'

const tmpl = readFileSync(new URL('./_profile-en-preview.html', import.meta.url), 'utf8')

const sampleXp = {
  xp: 1240, level: 3,
  level_name: '村民', level_name_en: 'Villager',
  next_level_name: '老村民', next_level_name_en: 'Old-timer',
  next_xp: 2000,
  streak_days: 7,
}
const maxXp = {
  xp: 99999, level: 9,
  level_name: '仙人', level_name_en: 'Immortal',
  next_xp: null,
}

function render(lang) {
  const t = (k, v) => translate(lang, k, v)
  const fmtNum = n => new Intl.NumberFormat(lang === 'zh' ? 'zh-CN' : 'en-US').format(n)
  const nameMid = lang === 'en' ? sampleXp.level_name_en : sampleXp.level_name
  const nextMid = lang === 'en' ? sampleXp.next_level_name_en : sampleXp.next_level_name
  const nameMax = lang === 'en' ? maxXp.level_name_en : maxXp.level_name
  const subs = {
    LANG_PLACEHOLDER: lang,
    BODY_SUB: lang === 'en'
      ? 'XP card, level pill, hidden tag, pet invite, bio placeholder — all driven by the i18n dict.'
      : 'XP 卡片、等级徽标、隐藏称号、宠物引导、Bio 占位符 — 全部由 i18n 字典驱动。',
    LEVEL_TITLE_MID: t('profile.xp.title', { xp: fmtNum(sampleXp.xp) }),
    LEVEL_TITLE_MAX: t('profile.xp.title', { xp: fmtNum(maxXp.xp) }),
    LEVEL_NAME_MID: nameMid,
    LEVEL_NAME_MAX: nameMax,
    NATIVE_TITLE: t('profile.nativeTitle'),
    NATIVE_TAG: '土著',
    SUFFIX: t('profile.xp.suffix'),
    NEXT_LINE: t('profile.xp.nextLevel', { name: nextMid, xp: fmtNum(sampleXp.next_xp) }),
    DIST_ARIA: t('profile.xp.distanceAria', { name: nextMid, gap: fmtNum(760) }),
    GAP_PREFIX: t('profile.xp.gapHintPrefix'),
    GAP_SUFFIX: t('profile.xp.gapHintSuffix'),
    STREAK_HINT: t('profile.xp.streak', { count: sampleXp.streak_days, n: fmtNum(sampleXp.streak_days) }),
    MAX_LEVEL_TEXT: t('profile.xp.maxLevel'),
    MAX_HINT: t('profile.xp.maxHint'),
    PET_HINT: t('profile.pet.adoptHint'),
    BIO_PLACEHOLDER: t('profile.account.bioPlaceholder'),
  }
  let out = tmpl
  const keys = Object.keys(subs).sort((a, b) => b.length - a.length)
  for (const k of keys) out = out.split(`{{${k}}}`).join(String(subs[k]).replace(/</g, '&lt;'))
  return out
}

for (const lang of ['en', 'zh']) {
  writeFileSync(new URL(`./_profile-en-${lang}.html`, import.meta.url), render(lang))
  console.log('wrote', `_profile-en-${lang}.html`)
}
