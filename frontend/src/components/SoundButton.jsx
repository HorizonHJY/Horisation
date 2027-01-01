import React, { useState } from 'react'
import { Volume2, VolumeX } from 'lucide-react'
import { useI18n } from '../i18n'

/** Sound on / off for a page with a player from lib/sound.js. `cue` is heard when it goes on. */
export default function SoundButton({ sound, cue, className }) {
  const { t } = useI18n()
  const [on, setOn] = useState(sound.on)
  const label = t(on ? 'common.soundOff' : 'common.soundOn'), Icon = on ? Volume2 : VolumeX
  return (
    <button type="button" className={className} aria-pressed={on} aria-label={label} title={label}
            onClick={() => { sound.setOn(!on); setOn(!on); sound.unlock(); sound.play(cue) }}>
      <Icon size={18} aria-hidden="true" />
    </button>
  )
}
