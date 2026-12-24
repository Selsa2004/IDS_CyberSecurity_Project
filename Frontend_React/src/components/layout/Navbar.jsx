import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Bell,
  Search,
  Command,
  ChevronDown,
  X,
  LayoutDashboard,
  ScanSearch,
  BrainCircuit,
  ShieldAlert,
  History,
  Settings,
  Activity,
  ShieldCheck,
  ArrowRight,
} from 'lucide-react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

const navigationItems = [
  { to: '/', label: 'Overview', description: 'Dashboard and network activity', keywords: 'dashboard home overview' , Icon: LayoutDashboard },
  { to: '/detection', label: 'Traffic detection', description: 'Upload a CSV and run an IDS model', keywords: 'traffic csv upload predict analyse detection', Icon: ScanSearch },
  { to: '/models', label: 'AI models', description: 'CNN, LSTM and Decision Tree', keywords: 'cnn lstm decision tree machine learning', Icon: BrainCircuit },
  { to: '/alerts', label: 'Security alerts', description: 'Review detected attack alerts', keywords: 'alerts attacks severity security', Icon: ShieldAlert },
  { to: '/history', label: 'Analysis history', description: 'Previously saved CSV analyses', keywords: 'history previous analyses records', Icon: History },
  { to: '/settings', label: 'System settings', description: 'Backend connection and system status', keywords: 'settings api backend connection configuration', Icon: Settings },
]

const titles = {
  '/': 'Security overview',
  '/detection': 'Traffic detection',
  '/models': 'AI model center',
  '/alerts': 'Security alerts',
  '/history': 'Analysis history',
  '/settings': 'System settings',
}

export default function Navbar({ apiState = 'checking', onCheckApi }) {
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const apiOnline = apiState === 'online'
  const [searchOpen, setSearchOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [profileOpen, setProfileOpen] = useState(false)
  const searchRef = useRef(null)
  const searchPanelRef = useRef(null)
  const profileRef = useRef(null)

  const results = useMemo(() => {
    const value = query.trim().toLowerCase()
    if (!value) return navigationItems
    return navigationItems.filter(item =>
      `${item.label} ${item.description} ${item.keywords}`.toLowerCase().includes(value),
    )
  }, [query])

  useEffect(() => {
    if (searchOpen) searchRef.current?.focus()
  }, [searchOpen])

  useEffect(() => {
    const onKeyDown = event => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setProfileOpen(false)
        setSearchOpen(true)
      }
      if (event.key === 'Escape') {
        setSearchOpen(false)
        setProfileOpen(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  useEffect(() => {
    const onPointerDown = event => {
      if (searchPanelRef.current && !searchPanelRef.current.contains(event.target)) setSearchOpen(false)
      if (profileRef.current && !profileRef.current.contains(event.target)) setProfileOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [])

  const openResult = path => {
    setSearchOpen(false)
    setQuery('')
    navigate(path)
  }

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="breadcrumb">Workspace <span>/</span> <strong>{titles[pathname] || 'Overview'}</strong></div>
      </div>
      <div className="topbar-actions">
        <button type="button" className="api-pill api-pill-button" onClick={onCheckApi} title="Check backend connection">
          <span className={apiOnline ? 'online-dot' : apiState === 'offline' ? 'offline-dot' : 'checking-dot'}/>
          API <b className={apiOnline ? '' : 'api-offline'}>{apiState === 'checking' ? 'CHECKING' : apiOnline ? 'CONNECTED' : 'OFFLINE'}</b>
        </button>

        <div className="navbar-search-wrap" ref={searchPanelRef}>
          <button
            type="button"
            className="icon-button search-button"
            aria-label="Open platform search"
            aria-expanded={searchOpen}
            onClick={() => { setProfileOpen(false); setSearchOpen(value => !value) }}
            title="Search the platform (Ctrl+K)"
          >
            <Search size={18}/><span>Search</span><kbd><Command size={10}/> K</kbd>
          </button>
          {searchOpen && (
            <div className="global-search-panel" role="dialog" aria-label="Search platform">
              <div className="global-search-input-row">
                <Search size={17}/>
                <input
                  ref={searchRef}
                  type="search"
                  value={query}
                  onChange={event => setQuery(event.target.value)}
                  onKeyDown={event => {
                    if (event.key === 'Enter' && results[0]) openResult(results[0].to)
                  }}
                  placeholder="Search pages and features…"
                  aria-label="Search pages and features"
                />
                <button type="button" className="search-close" onClick={() => { setSearchOpen(false); setQuery('') }} aria-label="Close search"><X size={16}/></button>
              </div>
              <div className="search-results-heading">{query.trim() ? 'MATCHING PAGES' : 'QUICK NAVIGATION'}</div>
              <div className="global-search-results">
                {results.length ? results.map(item => {
                  const Icon = item.Icon
                  return (
                    <button type="button" className="global-search-result" key={item.to} onClick={() => openResult(item.to)}>
                      <span className="global-search-result-icon"><Icon size={17}/></span>
                      <span className="global-search-result-copy"><strong>{item.label}</strong><small>{item.description}</small></span>
                      <ArrowRight size={15}/>
                    </button>
                  )
                }) : <div className="global-search-empty">No matching page. Try “alerts”, “models” or “history”.</div>}
              </div>
              <div className="global-search-hint"><kbd>Enter</kbd> Open first result <span>·</span> <kbd>Esc</kbd> Close</div>
            </div>
          )}
        </div>

        <Link to="/alerts" className="icon-button notification-button" aria-label="Open security alerts" title="Security alerts"><Bell size={18}/></Link>

        <div className="profile-menu-wrap" ref={profileRef}>
          <button
            type="button"
            className={`user-menu ${profileOpen ? 'user-menu-open' : ''}`}
            aria-haspopup="menu"
            aria-expanded={profileOpen}
            onClick={() => { setSearchOpen(false); setProfileOpen(value => !value) }}
            title="Open researcher menu"
          >
            <span className="avatar">R</span>
            <span className="user-meta"><strong>Researcher</strong><small>Administrator</small></span>
            <ChevronDown size={15}/>
          </button>
          {profileOpen && (
            <div className="profile-dropdown" role="menu" aria-label="Researcher menu">
              <div className="profile-dropdown-header">
                <span className="profile-dropdown-avatar">R</span>
                <span><strong>Researcher</strong><small>Administrator</small></span>
                <span className="profile-local-badge"><ShieldCheck size={12}/> Local</span>
              </div>
              <div className="profile-dropdown-divider"/>
              <div className="profile-detail"><span>Workspace</span><strong>SENTINEL IDS</strong></div>
              <div className="profile-detail"><span>Access level</span><strong>Administrator</strong></div>
              <div className="profile-dropdown-divider"/>
              <Link role="menuitem" to="/settings" className="profile-dropdown-link" onClick={() => setProfileOpen(false)}>
                <Settings size={16}/><span>System settings</span><ArrowRight size={14}/>
              </Link>
              <button type="button" role="menuitem" className="profile-dropdown-link" onClick={() => { setProfileOpen(false); onCheckApi?.(); }}>
                <Activity size={16}/><span>Recheck API connection</span><ArrowRight size={14}/>
              </button>
              <p className="profile-dropdown-note">Local academic workspace · No sign-in service configured</p>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
