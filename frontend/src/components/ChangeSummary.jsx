// What the approver has to check: every correction, and every flagged word that
// was kept as scanned or never looked at.
export default function ChangeSummary({ fields }) {
  const rows = fields.filter((f) => f.accepted_correction || f.removed || f.flagged)
  const corrected = rows.filter((f) => f.accepted_correction).length
  const removed = rows.filter((f) => f.removed).length
  const unchecked = rows.filter((f) => !f.reviewed).length

  return (
    <section className="card" aria-labelledby="changes-heading">
      <div className="card__header">
        <div className="card__title-group">
          <h2 id="changes-heading">Changes made</h2>
          <p className="text-sm muted">
            {corrected} corrected · {removed} removed ·{' '}
            {rows.length - corrected - removed - unchecked} kept as scanned · {unchecked} not checked
          </p>
        </div>
      </div>
      {rows.length === 0 ? (
        <p className="muted">No words were flagged or corrected.</p>
      ) : (
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">Corrected and flagged words, in document order.</caption>
            <thead role="rowgroup">
              <tr role="row">
                {['Field', 'Scanned text', 'Final text'].map((h) => (
                  <th key={h} role="columnheader" scope="col">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody role="rowgroup">
              {rows.map((f) => (
                <tr key={f.id} role="row">
                  <td role="cell" data-label="Field">
                    {f.field_label ?? '—'}
                  </td>
                  <td role="cell" data-label="Scanned text">
                    {f.accepted_correction || f.removed ? (
                      <del className="diff diff--old">{f.token}</del>
                    ) : (
                      <span className="mono">{f.token}</span>
                    )}
                  </td>
                  <td role="cell" data-label="Final text">
                    {f.accepted_correction ? (
                      <ins className="diff diff--new">{f.accepted_correction}</ins>
                    ) : f.removed ? (
                      <span className="muted">Removed from the text</span>
                    ) : f.reviewed ? (
                      <span className="muted">Kept as scanned</span>
                    ) : (
                      <span className="badge badge--flag">Not checked</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
