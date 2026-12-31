import React from 'react'
import { useTheme } from '../App'
import { useI18n, LANG_NAMES } from '../i18n'
import { THEMES } from '../lib/displaySettings'
import { TabBar } from './ModuleShell'

/** Settings → System: language and appearance, on every screen size. */
export default function DisplaySettings() {
  const { t, lang, setLang } = useI18n()
  const { theme, setTheme } = useTheme()
  const row = (name, label, tabs, value, onChange) => (
    <div className="display-settings__row">
      <span className="fw-semibold" aria-hidden="true">{label}</span>
      <TabBar name={name} label={label} tabs={tabs} value={value} onChange={onChange} className="" />
    </div>
  )
  return (
    <section className="card p-4 display-settings">
      {row('lang', t('shell.language'), LANG_NAMES.map(([key, label]) => ({ key, label })), lang, setLang)}
      {row('theme', t('shell.theme.title'), THEMES.map(key => ({ key, label: t(`shell.theme.${key}`) })), theme, setTheme)}
    </section>
  )
}
