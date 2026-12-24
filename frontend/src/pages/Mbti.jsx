import React, { useState, useEffect, useCallback, useRef } from 'react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import HandLoader from '../components/HandLoader'
import { mbtiBadgeClass, mbtiDims, mbtiLabel } from '../lib/mbti'
import { useI18n, errText } from '../i18n'

/**
 * /mbti — the MBTI test. All copy comes from mbti.* / common.*; the question
 * statements and the type card (nickname, tag, description, strengths, blind
 * spots) are sent by the server in both languages and picked by `lang`.
 *
 * Three states:
 *   - 'intro'   : pick 25 or 60 questions (or go back to the current result)
 *   - 'quiz'    : one statement at a time, answered on a five-point scale
 *   - 'result'  : letters + nickname + description + bars + match + redo, and
 *                 the list of every earlier result
 *
 * Results from the old two-choice test have no A/T: four letters, four bars.
 */

function DimRow({ dim }) {
  const { t } = useI18n()
  const { key, left, right, leftN, rightN, pct, percent } = dim
  return (
    <div className='mbti-dim'>
      <div className='mbti-dim__row'>
        <span className='mbti-dim__letter'>{left}</span>
        <div className='mbti-dim__bar'>
          <span className='mbti-dim__fill' style={{ width: pct + '%' }} />
        </div>
        <span className='mbti-dim__letter mbti-dim__letter--right'>{right}</span>
      </div>
      {percent ? (
        <div className='mbti-dim__nums mbti-dim__nums--named'>
          <span>{t(`mbti.pole.${key}.${left}`)} {leftN}%</span>
          <span>{t(`mbti.pole.${key}.${right}`)} {rightN}%</span>
        </div>
      ) : (
        <div className='mbti-dim__nums'>
          <span>{leftN}</span><span>{rightN}</span>
        </div>
      )}
    </div>
  )
}

// ── Intro ─────────────────────────────────────────────────────────
function Intro({ existing, onStart, onBackToResult }) {
  const { t, lang } = useI18n()
  return (
    <section className='mbti-intro'>
      <h2 className='mbti-h'>{t('mbti.title')}</h2>
      <p className='text-muted'>{t('mbti.lead')}</p>
      {existing && (
        <div className='mbti-existing'>
          <p className='small text-muted mb-1'>{t('mbti.lastResult')}</p>
          <div className='d-flex align-items-center gap-3'>
            <div className={'mbti-badge mbti-badge--lg ' + mbtiBadgeClass(existing.type)}>{mbtiLabel(existing)}</div>
            <div>
              <strong>{lang === 'en' ? existing.type_card?.nick_en : existing.type_card?.nick}</strong>
              <div className='small text-muted'>{lang === 'en' ? existing.type_card?.tag_en : existing.type_card?.tag}</div>
            </div>
          </div>
          {/* The result stays current until a new test is handed in. */}
          <button type='button' className='btn btn-outline-secondary btn-sm mt-3 mbti-back-result' onClick={onBackToResult}>
            <i className='fas fa-arrow-left me-1' aria-hidden='true' />{t('mbti.backToResult')}
          </button>
        </div>
      )}
      <div className='mbti-mode mt-4'>
        <div className='row g-3'>
          <div className='col-md-6'>
            <button className='mbti-mode__card' onClick={() => onStart('short')}>
              <div className='mbti-mode__num'>25</div>
              <div className='mbti-mode__name'>{t('mbti.quick')}</div>
              <div className='mbti-mode__hint'>{t('mbti.quickHint')}</div>
            </button>
          </div>
          <div className='col-md-6'>
            <button className='mbti-mode__card' onClick={() => onStart('full')}>
              <div className='mbti-mode__num'>60</div>
              <div className='mbti-mode__name'>{t('mbti.standard')}</div>
              <div className='mbti-mode__hint'>{t('mbti.standardHint')}</div>
            </button>
          </div>
        </div>
        <p className='mbti-source'>{t('mbti.source')}</p>
      </div>

      <div className='mbti-chart mt-4'>
        <h3 className='mbti-sub'>{t('mbti.chartTitle')}</h3>
        <img
          src='/mbti-types.jpg'
          alt={t('mbti.chartAlt')}
          className='mbti-chart__img'
          loading='lazy'
        />
      </div>
    </section>
  )
}

// ── Quiz ──────────────────────────────────────────────────────────
const SCALE = [1, 2, 3, 4, 5]
// The picked option stays visible this long before the next question; it also
// swallows the second half of a double click.
const ADVANCE_MS = 180

function Quiz({ questions, mode, bank, onDone, onStartOver, onCancel, onBackToResult }) {
  const { t, lang } = useI18n()
  const [i, setI] = useState(0)
  const [answers, setAnswers] = useState([])     // answers[n] is 1..5, or undefined
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [stale, setStale] = useState(false)     // the questions changed since this quiz was loaded
  const timer = useRef(null)
  const group = useRef(null)
  const moved = useRef(false)

  const total = questions.length
  const q = questions[i]
  const picked = answers[i]
  const pct = Math.round((i / total) * 100)

  useEffect(() => () => clearTimeout(timer.current), [])

  // The options are new elements on every question, so put focus back on
  // them; the group's label makes a screen reader read the new statement.
  useEffect(() => {
    if (!moved.current) return
    group.current?.querySelector('[tabindex="0"]')?.focus({ preventScroll: true })
  }, [i])

  const goTo = (n) => {
    clearTimeout(timer.current); timer.current = null
    moved.current = true
    setError(''); setStale(false); setI(n)
  }

  const submit = async (all) => {
    setSubmitting(true); setError(''); setStale(false)
    const d = await api.post('/api/mbti/submit', { mode, bank, answers: all })
    setSubmitting(false)
    if (!d.ok) {
      setError(errText(d, t, 'mbti.submitFailed'))
      setStale(d.code === 'MBTI_QUESTIONS_CHANGED')
      return
    }
    onDone(d)
  }

  const last = i + 1 === total

  const choose = (value) => {
    if (timer.current) return
    const next = [...answers]
    next[i] = value
    setAnswers(next)
    // The last answer is only selected; handing in is the button's job.
    if (!last) timer.current = setTimeout(() => goTo(i + 1), ADVANCE_MS)
  }

  // Arrow keys move the choice, as in any radio group, and stay on the
  // question; Enter, Space or a tap picks and, before the last one, goes on.
  const onKeyDown = (e, value) => {
    if (e.key === 'Enter' && e.repeat) { e.preventDefault(); return }
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]
    if (!step) return
    e.preventDefault()
    if (timer.current) return
    const to = (value - 1 + step + SCALE.length) % SCALE.length + 1
    const next = [...answers]
    next[i] = to
    setAnswers(next)
    group.current?.children[to - 1]?.focus()
  }

  if (submitting) return <div className='text-center py-5'><HandLoader /></div>

  return (
    <section className='mbti-quiz'>
      <div className='mbti-progress'>
        <div className='mbti-progress__bar' style={{ width: pct + '%' }} />
        <div className='mbti-progress__label small text-muted'>
          {t('mbti.progress', { n: i + 1, total })}
        </div>
      </div>

      <p className='mbti-q__prompt' id='mbti-prompt'>{t('mbti.agreePrompt')}</p>
      <h3 className='mbti-q__statement' id='mbti-statement'>{lang === 'en' ? q.statement_en : q.statement}</h3>
      <div className='mbti-scale' role='radiogroup' aria-labelledby='mbti-statement' aria-describedby='mbti-prompt' ref={group} key={q.key}>
        {SCALE.map(value => (
          <button
            key={value}
            type='button'
            role='radio'
            aria-checked={picked === value}
            tabIndex={(picked || 1) === value ? 0 : -1}
            className='mbti-scale__opt'
            onClick={() => choose(value)}
            onKeyDown={e => onKeyDown(e, value)}
          >
            <span className='mbti-scale__dot' aria-hidden='true' />
            <span>{t(`mbti.scale.${value}`)}</span>
          </button>
        ))}
      </div>

      {error && <p className='mbti-quiz__error' role='alert'>{error}</p>}

      <div className='mbti-quiz__foot'>
        <button type='button' className='btn btn-outline-secondary' onClick={() => goTo(i - 1)} disabled={i === 0}>
          <i className='fas fa-arrow-left me-1' aria-hidden='true' />{t('mbti.back')}
        </button>
        {stale ? (
          <button type='button' className='btn btn-primary' onClick={onStartOver}>{t('mbti.startOver')}</button>
        ) : (
          <button type='button' className='btn btn-primary' onClick={() => { if (!timer.current) last ? submit(answers) : goTo(i + 1) }} disabled={!picked}>
            {t(last ? 'mbti.finish' : 'mbti.next')}
          </button>
        )}
        <span className='mbti-quiz__leave'>
          <button type='button' className='btn btn-link text-muted' onClick={onCancel}>{t('mbti.quit')}</button>
          {onBackToResult && (
            <button type='button' className='btn btn-link text-muted mbti-back-result' onClick={onBackToResult}>{t('mbti.backToResult')}</button>
          )}
        </span>
      </div>
    </section>
  )
}

// ── Result ────────────────────────────────────────────────────────
// Every result, newest first. Older ones open in place; none is ever replaced.
function History({ rows, shownId, onOpen }) {
  const { t, fmt } = useI18n()
  return (
    <div className='mbti-history'>
      <h4 className='mbti-sub'>{t('mbti.history')}</h4>
      <ul className='mbti-history__list'>
        {rows.map((row, i) => (
          <li key={row.id}>
            <button type='button' className='mbti-history__row' aria-current={row.id === shownId ? 'true' : undefined} onClick={() => onOpen(row)}>
              <span className={'mbti-badge ' + mbtiBadgeClass(row.type)}>{mbtiLabel(row)}</span>
              <span className='mbti-history__meta'>
                <span>{fmt.date(row.taken_at)}</span>
                <span>{t(row.mode === 'full' ? 'mbti.historyFull' : 'mbti.historyShort')}</span>
              </span>
              {i === 0 && <span className='mbti-history__now'>{t('mbti.historyCurrent')}</span>}
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Result({ data, history, onRetake, onOpen, onBackToResult }) {
  const { t, lang, fmt } = useI18n()
  const r = data.result, card = data.type_card, identity = data.identity_card
  const past = history.length > 0 && history[0].id !== r.id

  const en = lang !== 'zh'

  return (
    <section className='mbti-result'>
      {past && (
        <div className='mbti-past'>
          <span>{t('mbti.viewingPast', { date: fmt.date(r.taken_at) })}</span>
          <button type='button' className='btn btn-outline-secondary mbti-back-result' onClick={onBackToResult}>
            <i className='fas fa-arrow-left me-1' aria-hidden='true' />{t('mbti.backToResult')}
          </button>
        </div>
      )}
      <div className='mbti-result__head'>
        <img src={'/mbti/' + r.type.toLowerCase() + '.png'} alt={r.type} className='mbti-char' />
        <div className={'mbti-badge mbti-badge--xl ' + mbtiBadgeClass(r.type)}>{mbtiLabel(r)}</div>
        <div className='mbti-result__name'>
          <h2 className='mbti-h mb-0'>{en ? card?.nick_en : card?.nick}</h2>
          <div className='mbti-result__tag'>{en ? card?.tag_en : card?.tag}</div>
        </div>
      </div>

      <p className='mbti-result__desc'>{en ? card?.desc_en : card?.desc}</p>

      {identity && (
        <p className='mbti-identity'>
          <strong>{r.identity} · {en ? identity.name_en : identity.name}</strong> {en ? identity.desc_en : identity.desc}
        </p>
      )}

      <div className='mbti-dims'>
        {mbtiDims(r).map(dim => <DimRow key={dim.key} dim={dim} />)}
      </div>

      <div className='mbti-two'>
        <div className='mbti-two__col'>
          <h4 className='mbti-sub'>{t('mbti.strengths')}</h4>
          <ul className='mbti-list'>{((en ? card?.strengths_en : card?.strengths) || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
        <div className='mbti-two__col'>
          <h4 className='mbti-sub'>{t('mbti.blindSpots')}</h4>
          <ul className='mbti-list mbti-list--muted'>{((en ? card?.blind_en : card?.blind) || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      </div>

      <div className='mbti-match'>
        <h4 className='mbti-sub'>{t('mbti.matches')}</h4>
        <div className='d-flex gap-2 flex-wrap'>
          {card?.match.map(type => (
            <span key={type} className={'mbti-badge mbti-badge--sm ' + mbtiBadgeClass(type)}>{type}</span>
          ))}
        </div>
      </div>

      <div className='d-flex gap-2 mt-3'>
        <button className='btn btn-primary' onClick={onRetake}>{t('mbti.retake')}</button>
        <Link to='/profile' className='btn btn-outline-secondary'>{t('mbti.viewProfile')}</Link>
      </div>

      {history.length > 1 && <History rows={history} shownId={r.id} onOpen={onOpen} />}
    </section>
  )
}

// ── Page ──────────────────────────────────────────────────────────
export default function Mbti() {
  const { user } = useAuth()
  const { t } = useI18n()
  const [stage, setStage]       = useState('intro')
  const [loading, setLoading]   = useState(true)
  const [existing, setExisting] = useState(null)
  const [questions, setQuestions] = useState([])
  const [mode, setMode]         = useState('short')
  const [bank, setBank]         = useState('')
  const [resultData, setResultData] = useState(null)
  const [history, setHistory]   = useState([])
  const [cards, setCards]       = useState(null)   // type + identity cards, for older rows
  const [notice, setNotice]     = useState('')     // a failed load, shown above the stage

  // By name, not by object: switching the language replaces the user object,
  // and a reload here would throw the person out of a running quiz.
  const username = user?.username
  const loadMe = useCallback(async () => {
    if (!username) { setLoading(false); return }
    const d = await api.get('/api/mbti/me')
    if (d.ok && d.result) {
      setExisting({ ...d.result, type_card: d.type_card, identity_card: d.identity_card })
      setResultData({ result: d.result, type_card: d.type_card, identity_card: d.identity_card })
      setHistory(d.history || [])
      setStage('result')
    }
    setLoading(false)
  }, [username])

  useEffect(() => { loadMe() }, [loadMe])
  // Each stage starts at its top; Retake and the mode cards sit far down.
  useEffect(() => { window.scrollTo({ top: 0 }) }, [stage, questions])

  // Also the way out when the questions changed under a running quiz: the quiz
  // is unmounted while loading, so it comes back empty with the new questions.
  const start = async (m) => {
    setMode(m); setLoading(true); setNotice('')
    const d = await api.get('/api/mbti/questions?mode=' + m)
    setLoading(false)
    if (!d.ok) { setNotice(errText(d, t, 'mbti.loadFailed')); setStage('intro'); return }
    setQuestions(d.questions); setBank(d.bank)
    setStage('quiz')
  }

  const finish = (data) => {
    setResultData(data)
    setExisting({ ...data.result, type_card: data.type_card, identity_card: data.identity_card })
    setHistory(rows => [data.result, ...rows])
    setStage('result')
  }

  // Retaking only opens the start page. The current result is replaced when
  // a new test is handed in (finish), never before.
  const retake = () => setStage('intro')
  const backToResult = existing ? () => {
    setResultData({ result: existing, type_card: existing.type_card, identity_card: existing.identity_card })
    setStage('result')
  } : null

  const openResult = async (row) => {
    let c = cards
    if (!c) {
      setNotice('')
      c = await api.get('/api/mbti/types')
      if (!c.ok) { setNotice(errText(c, t)); return }
      setCards(c)
    }
    setResultData({ result: row, type_card: c.types[row.type], identity_card: c.identities[row.identity] })
    window.scrollTo({ top: 0 })
  }

  if (!user) {
    return (
      <div className='mbti-page page-shell'>
        <PageHead title={t('mbti.brand')} icon={pageIcon('/mbti')} after={<span className='mbti-h__sub'>{t('mbti.brandSub')}</span>} />
        <div className='mbti-page__inner'>
          <p className='text-muted'>{t('mbti.signInPrompt')}</p>
          <Link to='/login' className='btn btn-primary'>{t('mbti.signIn')}</Link>
        </div>
      </div>
    )
  }

  if (loading) return <div className='mbti-page page-shell'><div className='mbti-page__inner text-center py-5'><HandLoader /></div></div>

  return (
    <div className='mbti-page page-shell'>
      <PageHead title={t('mbti.brand')} icon={pageIcon('/mbti')} after={<span className='mbti-h__sub'>{t('mbti.brandSub')}</span>} />
      <div className='mbti-page__inner'>
        {notice && <p className='mbti-quiz__error mb-3' role='alert'>{notice}</p>}
        {stage === 'intro'  && <Intro existing={existing} onStart={start} onBackToResult={backToResult} />}
        {stage === 'quiz'   && <Quiz questions={questions} mode={mode} bank={bank} onDone={finish} onStartOver={() => start(mode)} onCancel={() => setStage('intro')} onBackToResult={backToResult} />}
        {stage === 'result' && resultData && <Result data={resultData} history={history} onRetake={retake} onOpen={openResult} onBackToResult={backToResult} />}
      </div>
    </div>
  )
}
