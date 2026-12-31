import { useCallback, useEffect, useState } from 'react'
import { errorText, listDocuments } from '../api'
import { STATUS, formatTime } from '../workflow'
import { AlertIcon, FileTextIcon } from './Icons'
import StatusBadge from './StatusBadge'

const PAGE_SIZE = 25
const REFRESH_MS = 5000

// Approvers start on the documents waiting for them.
const DEFAULT_FILTER = { approver: 'pending_approval', editor: '' }

export default function DocumentList({ role, onOpen }) {
  const [filter, setFilter] = useState(DEFAULT_FILTER[role] ?? '')
  const [page, setPage] = useState(0)
  const [documents, setDocuments] = useState(null)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    setError('')
    try {
      // One extra row tells us whether there is a next page.
      return await listDocuments({
        status: filter || undefined,
        limit: PAGE_SIZE + 1,
        offset: page * PAGE_SIZE,
      })
    } catch (err) {
      setError(errorText(err, 'Could not load documents.'))
      return null
    }
  }, [filter, page])

  useEffect(() => {
    let current = true
    setDocuments(null)
    load().then((rows) => current && setDocuments(rows ?? []))
    return () => {
      current = false
    }
  }, [load])

  // Documents still processing change without the user doing anything.
  useEffect(() => {
    if (!documents?.some((d) => d.status === 'processing')) return
    let current = true
    const timer = window.setTimeout(async () => {
      const rows = await load()
      // Keep the list on screen if one refresh fails.
      if (current) setDocuments((old) => rows ?? [...old])
    }, REFRESH_MS)
    return () => {
      current = false
      window.clearTimeout(timer)
    }
  }, [documents, load])

  const rows = documents?.slice(0, PAGE_SIZE)

  return (
    <section className="card" aria-labelledby="list-heading">
      <div className="card__header">
        <div className="card__title-group">
          <h1 id="list-heading" className="page-title">
            {role === 'editor' ? 'My documents' : 'Documents'}
          </h1>
          <p className="text-sm muted">
            {role === 'approver'
              ? 'Check what editors changed, then approve or send it back.'
              : 'Correct flagged words, then send the document for approval.'}
          </p>
        </div>
        <label className="field__label" htmlFor="status-filter">
          Status
          <select
            id="status-filter"
            className="select"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value)
              setPage(0)
            }}
          >
            <option value="">All</option>
            {Object.entries(STATUS).map(([value, { label }]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {error && (
        <p className="alert alert--error" role="alert">
          <AlertIcon className="alert__icon" width={16} height={16} />
          <span>{error}</span>
        </p>
      )}
      {!documents && (
        <p className="muted" role="status">
          Loading documents…
        </p>
      )}
      {rows?.length === 0 && !error && (
        <div className="empty-state">
          <FileTextIcon className="empty-state__icon" width={36} height={36} />
          <p>{filter ? `Nothing with status “${STATUS[filter].label}”.` : 'No documents yet.'}</p>
        </div>
      )}

      {rows?.length > 0 && (
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">Documents, newest first.</caption>
            <thead role="rowgroup">
              <tr role="row">
                {['Document', 'Status', 'Flagged', 'Corrected', 'Uploaded'].map((h) => (
                  <th key={h} role="columnheader" scope="col">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody role="rowgroup">
              {rows.map((d) => (
                <tr key={d.id} role="row">
                  <td role="cell" data-label="Document">
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => onOpen(d.id)}
                      disabled={d.status === 'processing' || d.status === 'failed'}
                    >
                      {d.original_filename}
                    </button>
                    <div className="text-xs muted">
                      {d.doc_type} · {d.owner_email}
                    </div>
                  </td>
                  <td role="cell" data-label="Status">
                    <StatusBadge status={d.status} />
                  </td>
                  <td role="cell" data-label="Flagged">
                    {d.flagged_count}
                  </td>
                  <td role="cell" data-label="Corrected">
                    {d.corrected_count}
                  </td>
                  <td role="cell" data-label="Uploaded">
                    {formatTime(d.created_at)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {(page > 0 || documents?.length > PAGE_SIZE) && (
        <div className="btn-row pager">
          <button
            type="button"
            className="btn btn--sm"
            disabled={page === 0}
            onClick={() => setPage(page - 1)}
          >
            Newer
          </button>
          <button
            type="button"
            className="btn btn--sm"
            disabled={!(documents?.length > PAGE_SIZE)}
            onClick={() => setPage(page + 1)}
          >
            Older
          </button>
        </div>
      )}
    </section>
  )
}
