import { useEffect, useState } from 'react'
import { errorText, getMe, setUnauthorizedHandler } from './api'
import DocumentList from './components/DocumentList'
import DocumentView from './components/DocumentView'
import Login from './components/Login'
import Upload from './components/Upload'
import Users from './components/Users'
import { LogoutIcon, MoonIcon, ShieldCheckIcon, SunIcon } from './components/Icons'
import useTheme from './useTheme'

function ThemeToggle({ theme, onToggle }) {
  const goingDark = theme === 'light'
  const label = goingDark ? 'Switch to dark theme' : 'Switch to light theme'
  return (
    <button
      type="button"
      className="btn btn--ghost btn--icon"
      onClick={onToggle}
      aria-pressed={theme === 'dark'}
      title={label}
    >
      {goingDark ? <MoonIcon /> : <SunIcon />}
      <span className="sr-only">{label}</span>
    </button>
  )
}

export default function App() {
  const [loggedIn, setLoggedIn] = useState(!!localStorage.getItem('token'))
  const [me, setMe] = useState(null)
  const [meError, setMeError] = useState('')
  const [page, setPage] = useState('documents') // 'documents' | 'upload' | 'users'
  const [documentId, setDocumentId] = useState(null)
  const [hasUnsaved, setHasUnsaved] = useState(false)
  const { theme, toggleTheme } = useTheme()

  function handleLogout() {
    localStorage.removeItem('token')
    setLoggedIn(false)
    setMe(null)
    setPage('documents')
    setDocumentId(null)
    setHasUnsaved(false)
  }

  // An expired/invalid token surfaces as a 401 from any API call; route
  // that straight back to the login screen instead of a raw error message.
  useEffect(() => {
    setUnauthorizedHandler(handleLogout)
    return () => setUnauthorizedHandler(null)
  }, [])

  // The role decides which pages exist, so nothing renders until it's known.
  useEffect(() => {
    if (!loggedIn) return
    let current = true
    setMeError('')
    getMe()
      .then((user) => current && setMe(user))
      .catch((err) => current && setMeError(errorText(err)))
    return () => {
      current = false
    }
  }, [loggedIn])

  // Closing the tab with unsaved corrections asks first, as leaving the page does.
  useEffect(() => {
    if (!hasUnsaved) return
    const warn = (e) => e.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [hasUnsaved])

  function canLeave() {
    return !hasUnsaved || window.confirm('Leave without saving your corrections?')
  }

  function goTo(nextPage, nextDocumentId = null) {
    if (!canLeave()) return
    setHasUnsaved(false)
    setPage(nextPage)
    setDocumentId(nextDocumentId)
  }

  const pages = [
    { id: 'documents', label: 'Documents' },
    me?.role === 'approver'
      ? { id: 'users', label: 'Users' }
      : { id: 'upload', label: 'Upload' },
  ]

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="site-header">
        <div className="container site-header__inner">
          <div className="brand">
            <span className="brand__mark">
              <ShieldCheckIcon width={22} height={22} />
            </span>
            <span>
              <span className="brand__title">OCR Review Console</span>
              <span className="brand__subtitle">Government document digitization</span>
            </span>
          </div>

          <div className="header-actions">
            <ThemeToggle theme={theme} onToggle={toggleTheme} />
            {loggedIn && (
              <>
                {me && (
                  <span className="account text-sm">
                    {me.email} <span className="badge badge--brand">{me.role}</span>
                  </span>
                )}
                <button
                  type="button"
                  className="btn btn--sm"
                  onClick={() => canLeave() && handleLogout()}
                >
                  <LogoutIcon width={16} height={16} />
                  Log out
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className={`container app-main${loggedIn ? '' : ' container--narrow app-main--centered'}`}
      >
        {!loggedIn ? (
          <Login onLoggedIn={() => setLoggedIn(true)} />
        ) : !me ? (
          <p role="status">{meError || 'Loading…'}</p>
        ) : (
          <>
            <nav className="page-nav" aria-label="Pages">
              {pages.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="page-nav__item"
                  aria-current={page === p.id ? 'page' : undefined}
                  onClick={() => goTo(p.id)}
                >
                  {p.label}
                </button>
              ))}
            </nav>
            {page === 'upload' && me.role === 'editor' && <Upload onProcessed={(id) => goTo('documents', id)} />}
            {page === 'users' && me.role === 'approver' && <Users me={me} />}
            {page === 'documents' &&
              (documentId ? (
                <DocumentView
                  documentId={documentId}
                  onBack={() => goTo('documents')}
                  onUnsavedChange={setHasUnsaved}
                />
              ) : (
                <DocumentList role={me.role} onOpen={(id) => goTo('documents', id)} />
              ))}
          </>
        )}
      </main>

      <footer className="site-footer">
        <div className="container">
          Context-driven OCR error detection · rules + dictionary + language-model signals · every
          decision written to the audit log.
        </div>
      </footer>
    </>
  )
}
