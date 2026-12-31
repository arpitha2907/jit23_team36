import { useEffect, useMemo, useState } from 'react'
import { errorText, submitCorrections, submitForApproval } from '../api'
import { AlertIcon, CheckCircleIcon, CheckIcon } from './Icons'

function severityOf(field) {
  if (!field.flagged) return 'low'
  return field.fused_error_score >= 0.7 ? 'high' : 'mid'
}

function ScoreMeter({ field }) {
  const score = field.fused_error_score ?? 0
  return (
    <span className="meter">
      <span className="meter__track" aria-hidden="true">
        <span
          className="meter__fill"
          data-severity={severityOf(field)}
          style={{ width: `${Math.round(score * 100)}%` }}
        />
      </span>
      <span className="meter__value">{score.toFixed(2)}</span>
    </span>
  )
}

// The editor's decision for a word: an unsaved one wins over the saved one.
function decisionFor(field, unsaved) {
  if (unsaved[field.id]) return { ...unsaved[field.id], saved: false }
  if (!field.reviewed) return null
  return {
    accept: Boolean(field.accepted_correction),
    remove: field.removed,
    corrected_value: field.accepted_correction,
    saved: true,
  }
}

function describe({ accept, remove, corrected_value: value, saved }) {
  if (remove) return saved ? 'Removed from the text' : 'Unsaved: remove from the text'
  if (accept) return `${saved ? 'Corrected to' : 'Unsaved: change to'} “${value}”`
  return saved ? 'Kept as scanned' : 'Unsaved: keep as scanned'
}

export default function ReviewTable({ result, onUpdated, onUnsavedChange }) {
  const editable = result.allowed_actions.includes('correct')
  const [decided, setDecided] = useState({})
  const [typed, setTyped] = useState({}) // text in the boxes, cleared by "Use"
  const [note, setNote] = useState('')
  const [flaggedOnly, setFlaggedOnly] = useState(true)
  const [query, setQuery] = useState('')
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  // Text left in a box without pressing "Use" still counts: it would otherwise
  // be thrown away without a word when the document is saved or sent.
  const unsaved = useMemo(() => {
    const next = { ...decided }
    for (const [id, text] of Object.entries(typed)) {
      if (text.trim()) next[id] = { field_id: id, accept: true, corrected_value: text.trim() }
    }
    return next
  }, [decided, typed])

  const fields = result.fields
  const flagged = fields.filter((f) => f.flagged)
  const undecided = flagged.filter((f) => !decisionFor(f, unsaved)).length
  // One checked word is enough to send; the approver sees what was skipped.
  const canSubmit = flagged.length === 0 || fields.some((f) => decisionFor(f, unsaved))
  const unsavedCount = Object.keys(unsaved).length
  const locked = Boolean(busy) // a decision made while saving would be lost

  useEffect(() => onUnsavedChange(unsavedCount > 0), [unsavedCount, onUnsavedChange])

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()
    return fields.filter(
      (f) =>
        (!flaggedOnly || f.flagged || f.accepted_correction || f.removed) &&
        (!q || f.token.toLowerCase().includes(q) || f.field_label?.toLowerCase().includes(q))
    )
  }, [fields, flaggedOnly, query])

  function type(field, text) {
    setTyped((prev) => ({ ...prev, [field.id]: text }))
    setMessage('')
  }

  function decide(field, value) {
    setDecided((prev) => ({
      ...prev,
      [field.id]: { field_id: field.id, accept: value !== null, corrected_value: value },
    }))
    type(field, '')
  }

  function remove(field) {
    setDecided((prev) => ({
      ...prev,
      [field.id]: { field_id: field.id, accept: false, remove: true },
    }))
    type(field, '')
  }

  function undo(field) {
    setDecided(({ [field.id]: _removed, ...rest }) => rest)
    type(field, '')
  }

  async function save(thenSubmit) {
    setError('')
    setBusy(thenSubmit ? 'submit' : 'save')
    try {
      let updated = result
      if (unsavedCount) {
        updated = await submitCorrections(result.id, Object.values(unsaved))
        setDecided({})
        setTyped({})
        setMessage('')
        onUpdated(updated)
      }
      if (thenSubmit) {
        onUpdated(await submitForApproval(result.id, note.trim() || null))
      } else {
        setMessage('Corrections saved. Send the document for approval when you’re done.')
      }
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  return (
    <section className="card results-card" aria-labelledby="results-heading">
      <div className="card__header">
        <div className="card__title-group">
          <h2 id="results-heading">Detected words</h2>
          <p className="text-sm muted">
            {flagged.length} of {fields.length} words flagged
            {editable && `, ${undecided} not checked yet`}
          </p>
        </div>
      </div>

      <div className="toolbar">
        <label className="switch" htmlFor="flagged-only">
          <input
            id="flagged-only"
            className="switch__input"
            type="checkbox"
            checked={flaggedOnly}
            onChange={(e) => setFlaggedOnly(e.target.checked)}
          />
          <span className="switch__track" aria-hidden="true" />
          <span>Only flagged or corrected</span>
        </label>
        <input
          className="input toolbar__search"
          type="search"
          aria-label="Search words or field names"
          placeholder="Search words…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      {visible.length === 0 ? (
        <div className="empty-state">
          <CheckCircleIcon className="empty-state__icon" width={36} height={36} />
          <p>
            {query
              ? `No words match “${query}”.`
              : fields.length === 0
                ? 'No words were found in this image.'
                : 'Nothing flagged. Turn off the filter to see every word.'}
          </p>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">
              Words with OCR confidence, error score and review decision.
            </caption>
            <thead role="rowgroup">
              <tr role="row">
                {['Word', 'OCR conf.', 'Error score', editable ? 'Correct it' : 'Decision'].map(
                  (h) => (
                    <th key={h} role="columnheader" scope="col">
                      {h}
                    </th>
                  )
                )}
              </tr>
            </thead>
            <tbody role="rowgroup">
              {visible.map((f) => {
                const decision = decisionFor(f, unsaved)
                const typedValue = (typed[f.id] ?? '').trim()
                const rowClass = decision
                  ? decision.accept
                    ? 'is-accepted'
                    : 'is-rejected'
                  : f.flagged
                    ? 'is-flagged'
                    : ''
                return (
                  <tr key={f.id} role="row" className={rowClass}>
                    <td role="cell" data-label="Word">
                      <span className="token-cell">
                        <span className="token-cell__value">{f.token}</span>
                        {f.field_label && (
                          <span className="badge badge--brand">{f.field_label}</span>
                        )}
                        {f.flagged && (
                          <span className="badge badge--flag">
                            {f.rule_flag ? 'Invalid format' : 'Flagged'}
                          </span>
                        )}
                      </span>
                    </td>
                    <td role="cell" data-label="OCR conf.">
                      <span className="mono text-sm">
                        {f.ocr_confidence !== null && f.ocr_confidence >= 0 ? `${f.ocr_confidence.toFixed(0)}%` : '—'}
                      </span>
                    </td>
                    <td role="cell" data-label="Error score">
                      <ScoreMeter field={f} />
                    </td>
                    <td role="cell" data-label={editable ? 'Correct it' : 'Decision'}>
                      <span className="decision-cell">
                        {editable && (
                          <>
                            <span className="btn-row">
                              {f.suggestions.map((s) => (
                                <button
                                  key={s}
                                  type="button"
                                  className="btn btn--sm chip-btn"
                                  disabled={locked}
                                  aria-pressed={decision?.corrected_value === s}
                                  aria-label={`Replace “${f.token}” with “${s}”`}
                                  onClick={() => decide(f, s)}
                                >
                                  {s}
                                </button>
                              ))}
                              <button
                                type="button"
                                className="btn btn--sm"
                                disabled={locked}
                                aria-pressed={Boolean(decision && !decision.accept && !decision.remove)}
                                aria-label={`Keep “${f.token}” as scanned`}
                                onClick={() => decide(f, null)}
                              >
                                <CheckIcon width={14} height={14} />
                                Keep as is
                              </button>
                              <button
                                type="button"
                                className="btn btn--sm"
                                disabled={locked}
                                aria-pressed={Boolean(decision?.remove)}
                                aria-label={`Remove “${f.token}” from the text`}
                                title="For marks that aren’t words. The scan itself isn’t changed."
                                onClick={() => remove(f)}
                              >
                                Remove
                              </button>
                            </span>
                            <form
                              className="decision-cell__custom"
                              onSubmit={(e) => {
                                e.preventDefault()
                                if (typedValue) decide(f, typedValue)
                              }}
                            >
                              <input
                                className="input input--inline"
                                type="text"
                                maxLength={500}
                                aria-label={`Correct value for “${f.token}”`}
                                placeholder="Or type the correct value"
                                value={typed[f.id] ?? ''}
                                disabled={locked}
                                onChange={(e) => type(f, e.target.value)}
                              />
                              <button type="submit" className="btn btn--sm" disabled={locked || !typedValue}>
                                Use
                              </button>
                            </form>
                          </>
                        )}
                        <span className="text-xs muted">
                          {decision ? describe(decision) : f.flagged ? 'Not checked yet' : ''}
                          {decision && !decision.saved && (
                            <button type="button" className="link-btn" disabled={locked} onClick={() => undo(f)}>
                              Undo
                              <span className="sr-only"> decision for “{f.token}”</span>
                            </button>
                          )}
                        </span>
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {editable && (
        <div className="card__section stack">
          <div className="field">
            <label className="field__label" htmlFor="review-note">
              Note for the approver (optional)
            </label>
            <textarea
              id="review-note"
              className="input"
              rows={2}
              maxLength={2000}
              value={note}
              onChange={(e) => setNote(e.target.value)}
            />
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn"
              disabled={Boolean(busy) || !unsavedCount}
              onClick={() => save(false)}
            >
              {busy === 'save' ? 'Saving…' : `Save progress${unsavedCount ? ` (${unsavedCount})` : ''}`}
            </button>
            <button
              type="button"
              className="btn btn--primary"
              disabled={Boolean(busy) || !canSubmit}
              aria-describedby="submit-hint"
              onClick={() => save(true)}
            >
              {busy === 'submit' ? 'Sending…' : 'Send for approval'}
            </button>
          </div>
          <p id="submit-hint" className="text-sm muted">
            {!canSubmit
              ? 'Check at least one flagged word first.'
              : undecided > 0
                ? `You can send this now. The approver will see that ${undecided} flagged word${undecided === 1 ? ' wasn’t' : 's weren’t'} checked.`
                : 'Once sent, you can’t edit unless the approver requests changes.'}
          </p>
        </div>
      )}

      <div aria-live="polite">
        {message && (
          <p className="alert alert--success">
            <CheckCircleIcon className="alert__icon" width={16} height={16} />
            <span>{message}</span>
          </p>
        )}
        {error && (
          <p className="alert alert--error" role="alert">
            <AlertIcon className="alert__icon" width={16} height={16} />
            <span>{error}</span>
          </p>
        )}
      </div>
    </section>
  )
}
