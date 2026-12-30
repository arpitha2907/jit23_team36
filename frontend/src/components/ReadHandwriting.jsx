import { useState } from 'react'
import { errorText, readHandwriting } from '../api'
import { AlertIcon, InfoIcon } from './Icons'

// Warns when the page couldn't be read reliably, and offers the handwriting reader.
export default function ReadHandwriting({ result, onUpdated }) {
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  if (!result.low_confidence && !result.can_read_with_ai) return null

  async function read() {
    setBusy(true)
    setError('')
    try {
      const updated = await readHandwriting(result.id)
      setConfirming(false)
      onUpdated(updated)
    } catch (err) {
      setError(errorText(err, 'The handwriting could not be read. Nothing was changed.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card stack" aria-label="Reading quality">
      {result.low_confidence && (
        <p className="alert alert--warning">
          <AlertIcon className="alert__icon" width={16} height={16} />
          <span>
            <strong>This page looks handwritten or unclear.</strong> The text below is probably
            wrong in many places, including words that aren’t flagged. If the page is printed, check
            that you uploaded it with the right language ({result.ocr_languages}).
          </span>
        </p>
      )}
      {result.can_read_with_ai && !confirming && (
        <div className="btn-row">
          <button type="button" className="btn" onClick={() => setConfirming(true)}>
            {result.read_by_ai ? 'Read handwriting again' : 'Read handwriting'}
          </button>
          {!result.low_confidence && !result.read_by_ai && (
            <span className="text-sm muted">For handwritten pages.</span>
          )}
        </div>
      )}
      {result.can_read_with_ai && confirming && (
        <div className="stack" role="group" aria-label="Confirm reading handwriting">
          <p className="alert alert--info">
            <InfoIcon className="alert__icon" width={16} height={16} />
            <span>
              The image of the whole page will be sent to an outside online service, including
              any names and ID numbers. Corrections already made to this document will be replaced.
            </span>
          </p>
          <div className="btn-row">
            <button type="button" className="btn btn--primary" disabled={busy} onClick={read}>
              {busy ? 'Reading, up to a minute…' : 'Send and read'}
            </button>
            <button
              type="button"
              className="btn"
              disabled={busy}
              onClick={() => setConfirming(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
      <div aria-live="polite">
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
