import React, { useState } from 'react'
import { WeatherCardView } from '../../components/WeatherCard'
import { SCENES, SCENE_CODES } from '../../lib/weatherScene'
import { useTempUnit } from '../../lib/weatherUnit'
import { LangSwitch, useI18n } from '../../i18n'

const data = {
  city: 'St. Louis',
  temp_c: 13,
  temp_f: 56,
  feels_like_c: 11,
  feels_like_f: 52,
  tomorrow: { wmo: 63, high_c: 17, high_f: 62, low_c: -2, low_f: 29 },
}
export default function WeatherPreview() {
  const { t } = useI18n()
  const [unit, toggle] = useTempUnit()
  const [night, setNight] = useState(false)
  const [only, select] = useState('')
  return (
    <>
      <h1>{t('weather.previewTitle')}</h1>
      <label>
        <input type="checkbox" checked={night} onChange={() => setNight(!night)} />
        🌙
      </label>
      <button onClick={toggle}>{t(unit === 'c' ? 'weather.unitC' : 'weather.unitF')}</button>
      <LangSwitch />
      <select
        aria-label={t('weather.previewTitle')}
        value={only}
        onChange={(e) => select(e.target.value)}
      >
        <option value="">All</option>
        {SCENES.map((s) => (
          <option key={s}>{s}</option>
        ))}
      </select>
      <div
        style={{
          display: 'grid',
          gap: 20,
          gridTemplateColumns: only ? '1fr' : 'repeat(auto-fill,minmax(min(340px,100%),1fr))',
        }}
      >
        {(only ? [only] : SCENES).map((id) => {
          const scene = night && ['clear', 'partly-cloudy'].includes(id) ? id + '-night' : id
          const codes = SCENE_CODES[scene.replace(/-night$/, '')]
          return (
            <div key={id}>
              {scene} · {codes.join(', ') || (id === 'haze' ? 'preview only' : '0–3 + wind')}
              <WeatherCardView
                data={data}
                scene={scene}
                night={scene.endsWith('-night')}
                unit={unit}
                onToggleUnit={toggle}
              />
            </div>
          )
        })}
      </div>
    </>
  )
}
