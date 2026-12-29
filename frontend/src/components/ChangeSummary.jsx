// What the reviewer decided: every correction, and every flagged word they
// chose to leave alone (just as important to check).
export default function ChangeSummary({ fields }) {
  const decided = fields.filter((f) => f.accepted_correction || (f.flagged && f.reviewed))
  const corrected = decided.filter((f) => f.accepted_correction).length

  return (
    <section className="card" aria-labelledby="changes-heading">
      <div className="card__header">
        <div className="card__title-group">
          <h2 id="changes-heading">Changes made</h2>
          <p className="text-sm muted">
            {corrected} corrected · {decided.length - corrected} flagged but kept as scanned
          </p>
        </div>
      </div>
      {decided.length === 0 ? (
        <p className="muted">No words were flagged or corrected.</p>
      ) : (
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">Reviewer decisions, in document order.</caption>
            <thead role="rowgroup">
              <tr role="row">
                {['Field', 'Scanned text', 'Final text', 'Reviewer'].map((h) => (
                  <th key={h} role="columnheader" scope="col">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody role="rowgroup">
              {decided.map((f) => (
                <tr key={f.id} role="row">
                  <td role="cell" data-label="Field">
                    {f.field_label ?? '—'}
                  </td>
                  <td role="cell" data-label="Scanned text">
                    {f.accepted_correction ? (
                      <del className="diff diff--old">{f.token}</del>
                    ) : (
                      <span className="mono">{f.token}</span>
                    )}
                  </td>
                  <td role="cell" data-label="Final text">
                    {f.accepted_correction ? (
                      <ins className="diff diff--new">{f.accepted_correction}</ins>
                    ) : (
                      <span className="muted">Kept as scanned</span>
                    )}
                  </td>
                  <td role="cell" data-label="Reviewer">
                    {f.reviewed_by_email ?? '—'}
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
