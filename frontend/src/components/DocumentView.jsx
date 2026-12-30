import { useEffect, useState } from 'react'
import {
  downloadDocument,
  errorText,
  getAudit,
  getOriginalImageUrl,
  getPreviewImageUrl,
  getResult,
} from '../api'
import { AUDIT_ACTIONS, formatTime } from '../workflow'
import ApprovalPanel from './ApprovalPanel'
import ChangeSummary from './ChangeSummary'
import { AlertIcon, DownloadIcon, FileTextIcon, InfoIcon } from './Icons'
import ReadHandwriting from './ReadHandwriting'
import ReviewTable from './ReviewTable'
import StatusBadge from './StatusBadge'

function ScanImage({ documentId, corrected, version, caption, load = getPreviewImageUrl }) {
  const [url, setUrl] = useState(null)
  const [error, setError] = useState('')

  // `version` changes whenever the document does, so corrections show up.
  useEffect(() => {
    let current = true
    let objectUrl = null
    setError('')
    load(documentId, corrected)
      .then((next) => {
        objectUrl = next
        if (current) setUrl(next)
        else URL.revokeObjectURL(next)
      })
      .catch(() => current && setError('The image could not be loaded.'))
    return () => {
      current = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [documentId, corrected, version, load])

  return (
    <figure className="preview-figure">
      <figcaption className="text-sm">{caption}</figcaption>
      {error ? <p className="muted">{error}</p> : url && <img src={url} alt={caption} />}
    </figure>
  )
}

export default function DocumentView({ documentId, onBack, onUnsavedChange }) {
  const [result, setResult] = useState(null)
  const [audit, setAudit] = useState([])
  const [version, setVersion] = useState(0)
  const [reading, setReading] = useState(0) // a new reading starts a fresh review
  const [error, setError] = useState('')
  const [showOriginal, setShowOriginal] = useState(false)

  useEffect(() => {
    let current = true
    setShowOriginal(false)
    setResult(null)
    setError('')
    getResult(documentId)
      .then((data) => current && setResult(data))
      .catch((err) => current && setError(errorText(err, 'Could not open this document.')))
    return () => {
      current = false
    }
  }, [documentId])

  useEffect(() => {
    let current = true
    getAudit(documentId)
      .then((data) => current && setAudit(data))
      .catch(() => current && setError('The audit trail could not be loaded.'))
    return () => {
      current = false
    }
  }, [documentId, version])

  function handleUpdated(updated) {
    setResult(updated)
    setVersion((v) => v + 1)
  }

  async function handleDownload(kind) {
    setError('')
    try {
      const url = URL.createObjectURL(await downloadDocument(documentId, kind))
      const anchor = document.createElement('a')
      const stem = result.original_filename.replace(/\.[^.]+$/, '')
      const suffix = result.status === 'approved' ? 'approved' : 'DRAFT'
      anchor.href = url
      anchor.download = `${stem}-${suffix}.${kind === 'image' ? 'png' : 'txt'}`
      anchor.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch {
      // The error body is a blob here, so there is no message to read.
      setError('Download failed. Try again.')
    }
  }

  const alert = error && (
    <p className="alert alert--error" role="alert">
      <AlertIcon className="alert__icon" width={16} height={16} />
      <span>{error}</span>
    </p>
  )

  if (!result) {
    return (
      <section className="card stack">
        <button type="button" className="btn btn--sm btn--back" onClick={onBack}>
          Back to documents
        </button>
        {alert || <p role="status">Loading document…</p>}
      </section>
    )
  }

  const unchecked = result.fields.filter((f) => f.flagged && !f.reviewed).length
  const reviewed = Boolean(result.submitted_at) || result.status === 'approved'
  const canDecide = result.allowed_actions.includes('approve')

  return (
    <>
      <section className="card" aria-labelledby="document-heading">
        <button type="button" className="btn btn--sm btn--back" onClick={onBack}>
          Back to documents
        </button>
        <div className="card__header">
          <div className="card__title-group">
            <h1 id="document-heading" className="page-title">
              {result.original_filename}
            </h1>
            <p className="text-sm muted">
              {result.doc_type} · {result.ocr_languages} · uploaded by {result.owner_email}
            </p>
          </div>
          <div className="results-header__aside">
            <StatusBadge status={result.status} />
            <div className="btn-row">
              {!result.read_by_ai && (
                <button
                  type="button"
                  className="btn btn--sm"
                  onClick={() => handleDownload('image')}
                >
                  <DownloadIcon width={15} height={15} />
                  Image
                </button>
              )}
              <button type="button" className="btn btn--sm" onClick={() => handleDownload('text')}>
                <FileTextIcon width={15} height={15} />
                Text
              </button>
            </div>
          </div>
        </div>
        <div className="stack">
          {alert}
          {result.status !== 'approved' && (
            <p className="text-sm muted">Downloads are marked DRAFT until an approver signs off.</p>
          )}
          {result.review_note && (
            <p className="alert alert--info">
              <InfoIcon className="alert__icon" width={16} height={16} />
              <span>
                <strong>Note from {result.submitted_by_email}:</strong> {result.review_note}
              </span>
            </p>
          )}
          {result.approver_comment && (
            <p className={`alert alert--${result.status === 'approved' ? 'success' : 'warning'}`}>
              <InfoIcon className="alert__icon" width={16} height={16} />
              <span>
                <strong>{result.decided_by_email}:</strong> {result.approver_comment}
              </span>
            </p>
          )}
        </div>
      </section>

      <ReadHandwriting
        key={`ai-${documentId}`}
        result={result}
        onUpdated={(updated) => {
          onUnsavedChange(false)
          setReading((n) => n + 1)
          handleUpdated(updated)
        }}
      />

      <section className="card" aria-labelledby="compare-heading">
        <h2 id="compare-heading">Compare</h2>
        <div className="compare">
          <ScanImage documentId={documentId} corrected={false} version={0} caption="As scanned" />
          {result.read_by_ai ? (
            <figure className="preview-figure">
              <figcaption className="text-sm">Text on the page</figcaption>
              <p className="prose-box">{result.corrected_text ?? result.raw_text}</p>
            </figure>
          ) : (
            <ScanImage
              documentId={documentId}
              corrected
              version={version}
              caption="With corrections"
            />
          )}
        </div>
        {result.cropped && (
          <div className="stack crop-note">
            <p className="text-sm muted">
              The photo was cropped to the document. Check the full photo if something seems missing.{' '}
              <button
                type="button"
                className="link-btn"
                aria-expanded={showOriginal}
                onClick={() => setShowOriginal(!showOriginal)}
              >
                {showOriginal ? 'Hide full photo' : 'Show full photo'}
              </button>
            </p>
            {showOriginal && (
              <ScanImage
                documentId={documentId}
                version={0}
                caption="Full photo"
                load={getOriginalImageUrl}
              />
            )}
          </div>
        )}
      </section>

      {reviewed && <ChangeSummary fields={result.fields} />}
      {canDecide && (
        <ApprovalPanel
          documentId={documentId}
          unchecked={unchecked}
          handwritten={result.read_by_ai}
          onUpdated={handleUpdated}
        />
      )}

      <ReviewTable
        key={`${documentId}-${reading}`}
        result={result}
        onUpdated={handleUpdated}
        onUnsavedChange={onUnsavedChange}
      />

      {!result.read_by_ai && (
        <section className="card" aria-labelledby="text-heading">
          <h2 id="text-heading">Document text</h2>
          <p className="prose-box">{result.corrected_text ?? result.raw_text}</p>
        </section>
      )}

      <section className="card" aria-labelledby="audit-heading">
        <h2 id="audit-heading">Audit trail</h2>
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">Every recorded action, oldest first.</caption>
            <thead role="rowgroup">
              <tr role="row">
                {['Action', 'Detail', 'By', 'When'].map((h) => (
                  <th key={h} role="columnheader" scope="col">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody role="rowgroup">
              {audit.map((a, i) => (
                <tr role="row" key={`${a.timestamp}-${i}`}>
                  <td role="cell" data-label="Action">
                    <span className="badge">{AUDIT_ACTIONS[a.action] ?? a.action}</span>
                  </td>
                  <td role="cell" data-label="Detail">
                    {a.detail}
                  </td>
                  <td role="cell" data-label="By">
                    {a.user_email ?? 'System'}
                  </td>
                  <td role="cell" data-label="When">
                    {formatTime(a.timestamp)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
