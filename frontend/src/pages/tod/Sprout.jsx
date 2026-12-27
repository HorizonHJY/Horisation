import React, { useId } from 'react'

export default function Sprout({ mic, hot }) {
  const id = useId()
  return (
    <svg className="sprout" viewBox="0 0 110 120" preserveAspectRatio="xMidYMax meet" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id={id + "hood"} x2=".4" y2="1"><stop stopColor="#ffef90"/><stop offset=".52" stopColor="#ffbb38"/><stop offset="1" stopColor="#e67723"/></linearGradient>
        <linearGradient id={id + "face"} x2=".3" y2="1"><stop stopColor="#ffdda9"/><stop offset=".27" stopColor="#fff6d8"/><stop offset="1" stopColor="#ffebbe"/></linearGradient>
      </defs>
      <ellipse cx="54" cy="112" rx="34" ry="5" fill="#36204c" opacity=".21"/>
      <g stroke="#47253a" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round">
        <g className="sprout-boots" fill="#71384a">
          <path className="sprout-foot" d="M39 90L38 107Q38 114 54 111L53 105L48 102 50 90Z"/>
          <path className="sprout-foot" d="M60 90L61 108Q61 114 77 111Q81 105 71 103L71 90Z"/>
        </g>
        <g className="sprout-body">
          <path fill="#f45443" d="M42 75Q18 69 7 84L16 83 14 92Q32 92 42 75Z"/>
          <path fill="#257f82" d="M37 72L29 94Q47 103 78 96L71 73Z"/>
          <path fill="#39b9a5" stroke="none" d="M39 81L35 92Q51 98 62 93L61 81Z"/>
          <path d="M58 82V97M37 79L28 89M74 79L83 89"/>
          <circle cx="28" cy="89" r="6" fill="#ffb844"/><circle cx="83" cy="89" r="6" fill="#ffb844"/>
          <path fill="#e5383b" d="M33 68Q25 79 38 82Q65 88 78 79Q83 71 74 68Z"/>
          <g className="sprout-head">
            <path fill="#58c48f" d="M54 21Q31 24 31 5Q51 2 54 21Q54 3 74 6Q73 21 54 21Z"/>
            <path fill={`url(#${id}hood)`} d="M15 52Q16 17 53 17Q92 16 96 52Q100 81 55 78Q10 82 15 52Z"/>
            <path stroke="#fff7b3" strokeWidth="5" fill="none" d="M24 40Q31 24 47 24"/>
            <path fill={`url(#${id}face)`} d="M27 56Q28 40 45 41Q54 43 63 40Q84 36 88 56Q90 75 58 74Q25 76 27 56Z"/>
            <g className="sprout-eyes" fill="#3f2330" stroke="none">
              <ellipse cx="46" cy="55" rx="3.6" ry="5"/><ellipse cx="72" cy="55" rx="3.6" ry="5"/>
              <circle fill="white" cx="45" cy="53" r="1.25"/><circle fill="white" cx="71" cy="53" r="1.25"/>
            </g>
            <path stroke="#ff9783" strokeWidth="5" d="M36 62h5M77 61h4"/>
            <path fill="#f6746a" strokeWidth="2" d="M54 60Q59 63 64 60Q60 70 54 60Z"/>
          </g>
        </g>
      </g>
      {mic && <g transform="rotate(24 80 84)" stroke="#47253a" strokeWidth="2.5"><rect x="77" y="71" width="8" height="24" rx="4" fill="#585277"/><circle cx="81" cy="70" r="9" fill="#b0a4df"/><path d="M74 70H88M78 64V75M84 64V75" strokeWidth="1.3"/><circle cx="79" cy="86" r="5" fill="#ffbb38"/></g>}
      {hot && <path className="sprout-drop" d="M96 30Q80 51 97 51Q110 50 96 30" fill="#66e2ff" stroke="#3e567a" strokeWidth="2"/>}
    </svg>
  )
}
