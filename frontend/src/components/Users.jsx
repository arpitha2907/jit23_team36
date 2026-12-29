import { useEffect, useState } from 'react'
import { errorText, getUsers, setUserRole } from '../api'
import { AlertIcon } from './Icons'

export default function Users({ me }) {
  const [users, setUsers] = useState(null)
  const [savingId, setSavingId] = useState(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    getUsers()
      .then(setUsers)
      .catch((err) => setError(errorText(err, 'Could not load users.')))
  }, [])

  async function changeRole(user, role) {
    setError('')
    setMessage('')
    setSavingId(user.id)
    try {
      const updated = await setUserRole(user.id, role)
      setUsers((all) => all.map((u) => (u.id === updated.id ? updated : u)))
      setMessage(`${updated.email} is now ${updated.role}.`)
    } catch (err) {
      setError(errorText(err, 'Could not change the role.'))
    } finally {
      setSavingId(null)
    }
  }

  return (
    <section className="card" aria-labelledby="users-heading">
      <div className="card__header">
        <div className="card__title-group">
          <h1 id="users-heading" className="page-title">
            Users
          </h1>
          <p className="text-sm muted">
            Uploaders add documents, reviewers correct them, and admins approve the result.
          </p>
        </div>
      </div>
      {error && (
        <p className="alert alert--error" role="alert">
          <AlertIcon className="alert__icon" width={16} height={16} />
          <span>{error}</span>
        </p>
      )}
      <p className="text-sm muted" role="status">
        {message || (!users && !error ? 'Loading users…' : '')}
      </p>
      {users && (
        <div className="table-scroll">
          <table className="table" role="table">
            <caption className="sr-only">Accounts and their roles.</caption>
            <thead role="rowgroup">
              <tr role="row">
                <th role="columnheader" scope="col">
                  Email
                </th>
                <th role="columnheader" scope="col">
                  Role
                </th>
              </tr>
            </thead>
            <tbody role="rowgroup">
              {users.map((u) => (
                <tr key={u.id} role="row">
                  <td role="cell" data-label="Email">
                    {u.email}
                    {u.id === me.id && <span className="muted"> (you)</span>}
                  </td>
                  <td role="cell" data-label="Role">
                    <select
                      className="select select--inline"
                      aria-label={`Role for ${u.email}`}
                      value={u.role}
                      disabled={u.id === me.id || savingId === u.id}
                      onChange={(e) => changeRole(u, e.target.value)}
                    >
                      <option value="uploader">Uploader</option>
                      <option value="reviewer">Reviewer</option>
                      <option value="admin">Admin</option>
                    </select>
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
