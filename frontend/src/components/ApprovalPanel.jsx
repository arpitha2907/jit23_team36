import { useState } from 'react'
import { approveDocument, errorText, requestChanges } from '../api'
import { AlertIcon, CheckIcon } from './Icons'

export default function ApprovalPanel({ documentId, unchecked, handwritten, onUpdated }) {
  const [comment, setComment] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  async function decide(kind) {
    setError('')
    if (kind === 'return' && !comment.trim()) {
      setError('Tell the editor what needs to change.')
      return
    }
    setBusy(kind)
    try {
      const act = kind === 'approve' ? approveDocument : requestChanges
      onUpdated(await act(documentId, comment.trim() || null))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  return (
    <section className="card" aria-labelledby="approval-heading">
      <div className="stack">
        <h2 id="approval-heading">Your decision</h2>
        {unchecked > 0 && (
          <p className="alert alert--warning">
            <AlertIcon className="alert__icon" width={16} height={16} />
            <span>
              The editor didn’t check {unchecked} flagged word{unchecked === 1 ? '' : 's'}. Compare{' '}
              {unchecked === 1 ? 'it' : 'them'} with the scan before approving.
            </span>
          </p>
        )}
        {handwritten && (
          <p className="alert alert--warning">
            <AlertIcon className="alert__icon" width={16} height={16} />
            <span>Handwritten page: compare every line with the scan before approving.</span>
          </p>
        )}
        <div className="field">
          <label className="field__label" htmlFor="approver-comment">
            Comment for the editor
          </label>
          <textarea
            id="approver-comment"
            className="input"
            rows={3}
            maxLength={2000}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            aria-describedby="approver-comment-hint"
          />
          <p id="approver-comment-hint" className="field__hint">
            Required when you request changes. Approving locks the document.
          </p>
        </div>
        {error && (
          <p className="alert alert--error" role="alert">
            <AlertIcon className="alert__icon" width={16} height={16} />
            <span>{error}</span>
          </p>
        )}
        <div className="btn-row">
          <button
            type="button"
            className="btn btn--primary"
            disabled={Boolean(busy)}
            onClick={() => decide('approve')}
          >
            <CheckIcon width={16} height={16} />
            {busy === 'approve' ? 'Approving…' : 'Approve document'}
          </button>
          <button
            type="button"
            className="btn"
            disabled={Boolean(busy)}
            onClick={() => decide('return')}
          >
            {busy === 'return' ? 'Sending back…' : 'Request changes'}
          </button>
        </div>
      </div>
    </section>
  )
}
