import { Bell, Search, Command, ChevronDown, Menu } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { getHealth } from '../../services/api'

const titles = {
  '/': 'Security overview',
  '/detection': 'Traffic detection',
  '/models': 'AI model center',
  '/alerts': 'Security alerts',
  '/history': 'Analysis history',
  '/settings': 'System settings',
}

export default function Navbar() {
  const { pathname } = useLocation()
  const [apiOnline, setApiOnline] = useState(false)

  useEffect(() => {
    let active = true
    getHealth()
      .then(() => { if (active) setApiOnline(true) })
      .catch(() => { if (active) setApiOnline(false) })
    return () => { active = false }
  }, [])

  return <header className="topbar">
    <div className="topbar-left">
      <button className="mobile-menu" aria-label="Menu"><Menu size={20}/></button>
      <div className="breadcrumb">Workspace <span>/</span> <strong>{titles[pathname] || 'Overview'}</strong></div>
    </div>
    <div className="topbar-actions">
      <div className="api-pill"><span className={apiOnline ? 'online-dot' : 'offline-dot'}/> API <b className={apiOnline ? '' : 'api-offline'}>{apiOnline ? 'CONNECTED' : 'OFFLINE'}</b></div>
      <button className="icon-button search-button" aria-label="Search"><Search size={18}/><span>Search</span><kbd><Command size={10}/> K</kbd></button>
      <button className="icon-button notification-button" aria-label="Notifications"><Bell size={18}/></button>
      <div className="user-menu"><div className="avatar">R</div><div className="user-meta"><strong>Researcher</strong><small>Administrator</small></div><ChevronDown size={15}/></div>
    </div>
  </header>
}
