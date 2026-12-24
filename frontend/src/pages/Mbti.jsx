import React, { useState, useEffect, useCallback } from 'react'
import { PageHead } from '../components/PageShell'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import HandLoader from '../components/HandLoader'
import { mbtiBadgeClass } from '../lib/mbti'
import { useI18n } from '../i18n'

/**
 * /mbti — the MBTI test. All copy comes from mbti.* / common.*; the question
 * statements and the type card (nickname, tag, description, strengths, blind
 * spots) are sent by the server in both languages and picked by `lang`.
 *
 * Three states:
 *   - 'intro'   : pick 20 or 60 questions (or review an existing result)
 *   - 'quiz'    : one statement + two choices at a time
 *   - 'result'  : four letters + nickname + description + match + redo
 */

function dimRow(label, left, leftN, right, rightN) {
  const total = leftN + rightN
  const pct = total ? Math.round(leftN / total * 100) : 50
  return (
    <div className='mbti-dim' key={label}>
      <div className='mbti-dim__row'>
        <span className='mbti-dim__letter'>{left}</span>
        <div className='mbti-dim__bar'>
          <span className='mbti-dim__fill' style={{ width: pct + '%' }} />
        </div>
        <span className='mbti-dim__letter mbti-dim__letter--right'>{right}</span>
      </div>
      <div className='mbti-dim__nums'>
        <span>{leftN}</span><span>{rightN}</span>
      </div>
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
            <div className={'mbti-badge mbti-badge--lg ' + mbtiBadgeClass(existing.type)}>{existing.type}</div>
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
              <div className='mbti-mode__num'>20</div>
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
function Quiz({ questions, mode, onDone, onCancel, onBackToResult }) {
  const { t, lang } = useI18n()
  const [i, setI] = useState(0)
  const [answers, setAnswers] = useState([])
  const [submitting, setSubmitting] = useState(false)

  const total = questions.length
  const q = questions[i]
  const pct = Math.round((i / total) * 100)

  const pickChoice = async (choiceIdx) => {
    const next = [...answers, choiceIdx]
    setAnswers(next)
    if (next.length < total) {
      setI(i + 1)
      return
    }
    setSubmitting(true)
    const d = await api.post('/api/mbti/submit', { mode, answers: next })
    setSubmitting(false)
    if (!d.ok) { alert(d.error || t('mbti.submitFailed')); return }
    onDone(d)
  }

  const back = () => { if (i > 0) { setI(i - 1); setAnswers(answers.slice(0, -1)) } }

  if (submitting) return <div className='text-center py-5'><HandLoader /></div>

  return (
    <section className='mbti-quiz'>
      <div className='mbti-progress'>
        <div className='mbti-progress__bar' style={{ width: pct + '%' }} />
        <div className='mbti-progress__label small text-muted'>
          {t('mbti.progress', { n: i + 1, total })}
        </div>
      </div>

      <h3 className='mbti-q__statement'>{lang === 'en' ? q.statement_en : q.statement}</h3>
      <div className='mbti-choices'>
        {q.choices.map((c, idx) => (
          <button key={idx} className='mbti-choice' onClick={() => pickChoice(idx)}>
            <span className='mbti-choice__letter'>{String.fromCharCode(65 + idx)}</span>
            <span className='mbti-choice__text'>{lang === 'en' ? c.label_en : c.label}</span>
          </button>
        ))}
      </div>

      <div className='mbti-quiz__foot d-flex gap-2 mt-3'>
        <button className='btn btn-outline-secondary btn-sm' onClick={back} disabled={i === 0}>
          <i className='fas fa-arrow-left me-1' /> {t('mbti.back')}
        </button>
        <button className='btn btn-link btn-sm text-muted' onClick={onCancel}>
          {t('mbti.quit')}
        </button>
        {onBackToResult && (
          <button type='button' className='btn btn-link btn-sm text-muted ms-auto mbti-back-result' onClick={onBackToResult}>
            {t('mbti.backToResult')}
          </button>
        )}
      </div>
    </section>
  )
}

// ── Result ────────────────────────────────────────────────────────
function Result({ data, onRetake }) {
  const { t, lang } = useI18n()
  const r = data.result, card = data.type_card
  const c = r.counts

  const en = lang !== 'zh'

  return (
    <section className='mbti-result'>
      <div className='mbti-result__head'>
        <img src={'/mbti/' + r.type.toLowerCase() + '.png'} alt={r.type} className='mbti-char' />
        <div className={'mbti-badge mbti-badge--xl ' + mbtiBadgeClass(r.type)}>{r.type}</div>
        <div className='mbti-result__name'>
          <h2 className='mbti-h mb-0'>{en ? card?.nick_en : card?.nick}</h2>
          <div className='mbti-result__tag'>{en ? card?.tag_en : card?.tag}</div>
        </div>
      </div>

      <p className='mbti-result__desc'>{en ? card?.desc_en : card?.desc}</p>

      <div className='mbti-dims'>
        {dimRow('E/I', 'E', c.E, 'I', c.I)}
        {dimRow('S/N', 'S', c.S, 'N', c.N)}
        {dimRow('T/F', 'T', c.T, 'F', c.F)}
        {dimRow('J/P', 'J', c.J, 'P', c.P)}
      </div>

      <div className='mbti-two'>
        <div className='mbti-two__col'>
          <h4 className='mbti-sub'>{t('mbti.strengths')}</h4>
          <ul className='mbti-list'>{(en ? card?.strengths_en : card?.strengths || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
        <div className='mbti-two__col'>
          <h4 className='mbti-sub'>{t('mbti.blindSpots')}</h4>
          <ul className='mbti-list mbti-list--muted'>{(en ? card?.blind_en : card?.blind || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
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
  const [resultData, setResultData] = useState(null)

  const loadMe = useCallback(async () => {
    if (!user) { setLoading(false); return }
    const d = await api.get('/api/mbti/me')
    if (d.ok && d.result) {
      setExisting({ ...d.result, type_card: d.type_card })
      setResultData({ result: d.result, type_card: d.type_card })
      setStage('result')
    }
    setLoading(false)
  }, [user])

  useEffect(() => { loadMe() }, [loadMe])

  const start = async (m) => {
    setMode(m); setLoading(true)
    const d = await api.get('/api/mbti/questions?mode=' + m)
    setLoading(false)
    if (!d.ok) return
    setQuestions(d.questions)
    setStage('quiz')
  }

  const finish = (data) => {
    setResultData(data)
    setExisting({ ...data.result, type_card: data.type_card })
    setStage('result')
  }

  // Retaking only opens the start page. The current result is replaced when
  // a new test is handed in (finish), never before.
  const retake = () => setStage('intro')
  const backToResult = resultData ? () => setStage('result') : null

  if (!user) {
    return (
      <div className='mbti-page page-shell'>
        <PageHead title={t('mbti.brand')} after={<span className='mbti-h__sub'>{t('mbti.brandSub')}</span>} />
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
      <PageHead title={t('mbti.brand')} after={<span className='mbti-h__sub'>{t('mbti.brandSub')}</span>} />
      <div className='mbti-page__inner'>
        {stage === 'intro'  && <Intro existing={existing} onStart={start} onBackToResult={backToResult} />}
        {stage === 'quiz'   && <Quiz questions={questions} mode={mode} onDone={finish} onCancel={() => setStage('intro')} onBackToResult={backToResult} />}
        {stage === 'result' && resultData && <Result data={resultData} onRetake={retake} />}
      </div>
    </div>
  )
}
