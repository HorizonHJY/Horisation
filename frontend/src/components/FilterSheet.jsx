import React, { useState, useMemo } from 'react'
import Modal from './Modal'
import { useI18n } from '../i18n'
import {
  normalizeValue, emptyValue, countActive, activeChips, toggleOption, removeChip, isAllDefault,
} from '../lib/filterState'

/**
 * The one filter surface for Market browsing (Browse and Wanted).
 *
 * The pattern is the mainstream marketplace one (Facebook Marketplace, eBay,
 * Craigslist): the list itself shows a single *Filters* button with the
 * number of active criteria, plus a row of removable chips for what is
 * applied. Choosing happens in a separate, calm surface — a full-height
 * sheet on a phone, a centred dialog on a desktop — with one section per
 * dimension, a sticky footer, *Reset* and *Apply*.
 *
 * The sheet edits a **draft**: nothing reaches the page until Apply. Reset
 * clears the draft; closing (Escape, backdrop, ×) throws the draft away.
 * The page owns the applied value (Market keeps it in the URL, Wanted in
 * state) and passes it back in as `value`.
 *
 * `schema` describes the sections (see lib/filterState.js). Labels arrive
 * already translated, so the component stays free of page vocabulary.
 */
export default function FilterSheet({ title, schema, value, onApply, onClose, previewCount }) {
  const { t, fmt } = useI18n()
  const [draft, setDraft] = useState(() => normalizeValue(schema, value))
  const draftCount = countActive(schema, draft)
  const n = typeof previewCount === 'function' ? previewCount(draft) : null

  const apply = () => { onApply(draft); onClose() }
  const reset = () => setDraft(emptyValue(schema))

  return (
    <Modal onClose={onClose} title={title || t('market.filters.title')} className="filter-sheet">
      {({ titleId }) => (
        <>
          <div className="modal-header filter-sheet__head">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>
              {title || t('market.filters.title')}
              {draftCount > 0 && (
                <span className="filter-sheet__count tnum" aria-label={t('market.filters.activeCount', { n: fmt.number(draftCount) })}>
                  {fmt.number(draftCount)}
                </span>
              )}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>

          <div className="modal-body filter-sheet__body">
            {schema.map(section => (
              <FilterSection
                key={section.key}
                section={section}
                value={draft[section.key]}
                onToggle={code => setDraft(d => toggleOption(schema, d, section.key, code))}
              />
            ))}
          </div>

          <div className="modal-footer filter-sheet__footer">
            <button type="button" className="btn btn-link filter-sheet__reset"
                    onClick={reset} disabled={isAllDefault(schema, draft)}>
              {t('market.filters.reset')}
            </button>
            <button type="button" className="btn btn-primary filter-sheet__apply" onClick={apply} data-filter-apply>
              {n == null
                ? t('market.filters.apply')
                : t('market.filters.showResults', { count: n, n: fmt.number(n) })}
            </button>
          </div>
        </>
      )}
    </Modal>
  )
}

function FilterSection({ section, value, onToggle }) {
  const legendId = `filter-sec-${section.key}`
  if (section.type === 'toggle') {
    const opt = section.options?.[0] || {}
    return (
      <fieldset className="filter-sheet__section" data-filter-section={section.key}>
        <legend className="filter-sheet__legend" id={legendId}>{section.title}</legend>
        <button type="button" role="switch" aria-checked={value === true} className="filter-switch"
                onClick={() => onToggle(true)}>
          <span className="filter-switch__text">
            <span className="filter-switch__label">
              {opt.icon && <i className={`fas ${opt.icon} me-2`} aria-hidden="true" />}
              {opt.label}
            </span>
            {opt.hint && <span className="filter-switch__hint">{opt.hint}</span>}
          </span>
          <span className="filter-switch__track" aria-hidden="true" />
        </button>
      </fieldset>
    )
  }
  const single = section.type === 'single'
  return (
    <fieldset className="filter-sheet__section" data-filter-section={section.key}>
      <legend className="filter-sheet__legend" id={legendId}>{section.title}</legend>
      <div className="filter-sheet__options" role={single ? 'radiogroup' : 'group'} aria-labelledby={legendId}>
        {section.options.map(opt => {
          const on = single ? value === opt.value : Array.isArray(value) && value.includes(opt.value)
          return (
            <button
              key={String(opt.value)}
              type="button"
              className={`filter-opt${on ? ' is-on' : ''}`}
              role={single ? 'radio' : undefined}
              aria-checked={single ? on : undefined}
              aria-pressed={single ? undefined : on}
              onClick={() => onToggle(opt.value)}
            >
              {opt.icon && <i className={`fas ${opt.icon}`} aria-hidden="true" />}
              {opt.label}
            </button>
          )
        })}
      </div>
    </fieldset>
  )
}

/** The button that opens the sheet, with the count of applied criteria. */
export function FilterTrigger({ schema, value, open, onClick, className = '' }) {
  const { t, fmt } = useI18n()
  const n = countActive(schema, value)
  return (
    <button
      type="button"
      className={`filter-trigger${n ? ' is-active' : ''} ${className}`}
      onClick={onClick}
      aria-haspopup="dialog"
      aria-expanded={open}
      aria-label={n ? t('market.filters.activeCount', { n: fmt.number(n) }) : t('market.filters.button')}
      data-filter-trigger
    >
      <i className="fas fa-sliders" aria-hidden="true" />
      <span>{t('market.filters.button')}</span>
      {n > 0 && <span className="filter-trigger__count tnum" aria-hidden="true">{fmt.number(n)}</span>}
    </button>
  )
}

/**
 * Applied filters as removable chips, with *Clear all*. Renders nothing when
 * nothing is applied, so the list keeps its space. `summary` is an optional
 * leading node (the results count).
 */
export function FilterChips({ schema, value, onChange, summary, className = '' }) {
  const { t } = useI18n()
  const chips = useMemo(() => activeChips(schema, value), [schema, value])
  if (chips.length === 0 && !summary) return null
  return (
    <div className={`filter-chips ${className}`} role="group" aria-label={t('market.filters.applied')} data-filter-chips>
      {summary && <span className="filter-chips__summary small">{summary}</span>}
      {chips.map(chip => (
        <button
          key={`${chip.sectionKey}:${String(chip.code)}`}
          type="button"
          className={`filter-chip${chip.tone ? ` filter-chip--${chip.tone}` : ''}`}
          onClick={() => onChange(removeChip(schema, value, chip.sectionKey, chip.code))}
          aria-label={t('market.filters.remove', { label: chip.label })}
          title={t('market.filters.remove', { label: chip.label })}
        >
          {chip.icon && <i className={`fas ${chip.icon}`} aria-hidden="true" />}
          <span>{chip.label}</span>
          <i className="fas fa-times filter-chip__x" aria-hidden="true" />
        </button>
      ))}
      {chips.length > 0 && (
        <button type="button" className="btn btn-link btn-sm p-0 filter-chips__clear"
                onClick={() => onChange(emptyValue(schema))}>
          {t('market.browse.clearAll')}
        </button>
      )}
    </div>
  )
}
