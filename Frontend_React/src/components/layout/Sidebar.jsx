import { Activity, Shield, LayoutDashboard, ScanSearch, BrainCircuit, Bell, History, Settings, ChevronLeft, Network } from 'lucide-react'
import { NavLink } from 'react-router-dom'
const links = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/detection', label: 'Traffic Detection', icon: ScanSearch },
  { to: '/models', label: 'AI Models', icon: BrainCircuit },
  { to: '/alerts', label: 'Security Alerts', icon: Bell, count: '4' },
  { to: '/history', label: 'Analysis History', icon: History },
]
export default function Sidebar() {
  return <aside className="sidebar"><div className="brand"><div className="brand-mark"><Shield size={21}/><span className="brand-pulse" /></div><div><div className="brand-name">SENTINEL<span>IDS</span></div><div className="brand-caption">IOT SECURITY PLATFORM</div></div></div>
    <div className="workspace"><div className="workspace-icon"><Network size={16}/></div><div><strong>IoT Network</strong><small>Monitoring workspace</small></div><span className="online-dot"/></div>
    <div className="nav-label">WORKSPACE</div><nav className="side-nav">{links.map(({to,label,icon:Icon,count,end})=><NavLink key={to} to={to} end={end} className={({isActive})=>`nav-link ${isActive?'active':''}`}><Icon size={18}/><span>{label}</span>{count&&<em>{count}</em>}</NavLink>)}</nav>
    <div className="nav-label nav-label-bottom">SYSTEM</div><NavLink to="/settings" className={({isActive})=>`nav-link ${isActive?'active':''}`}><Settings size={18}/><span>Settings</span></NavLink>
    <div className="sidebar-bottom"><div className="sidebar-status"><span className="status-ring"><Activity size={15}/></span><div><strong>System operational</strong><small>All services responding</small></div><span className="online-dot"/></div><div className="sidebar-version">SENTINEL IDS <span>v1.0.0</span></div></div>
  </aside>
}
