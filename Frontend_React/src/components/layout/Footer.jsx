import { ArrowUp, Activity, ShieldCheck, Wifi, WifiOff, LoaderCircle } from 'lucide-react'
import { Link } from 'react-router-dom'

const navigation = [
  { to: '/', label: 'Overview' },
  { to: '/detection', label: 'Traffic detection' },
  { to: '/models', label: 'AI models' },
  { to: '/alerts', label: 'Security alerts' },
  { to: '/history', label: 'Analysis history' },
]

export default function Footer({ apiState = 'checking', lastChecked, onCheckApi }) {
  const status = {
    online: { label: 'Backend connected', Icon: Wifi, className: 'footer-online' },
    offline: { label: 'Backend unavailable', Icon: WifiOff, className: 'footer-offline' },
    checking: { label: 'Checking backend…', Icon: LoaderCircle, className: 'footer-checking' },
  }[apiState] || { label: 'Unknown status', Icon: Activity, className: '' }
  const StatusIcon = status.Icon

  const goToTop = () => window.scrollTo({ top: 0, behavior: 'smooth' })

  return (
    <footer className="site-footer">
      <div className="footer-main">
        <div className="footer-brand">
          <div className="footer-brand-title"><span className="footer-brand-icon"><ShieldCheck size={18} /></span>SENTINEL <b>IDS</b></div>
          <p>IoT Network Intrusion Detection Platform</p>
          <small>Academic research project · CICIoT2023</small>
        </div>

        <nav className="footer-navigation" aria-label="Footer navigation">
          <strong>Explore platform</strong>
          <div className="footer-links">
            {navigation.map(item => <Link key={item.to} to={item.to}>{item.label}</Link>)}
          </div>
        </nav>

        <div className="footer-system">
          <strong>System status</strong>
          <button type="button" className={`footer-status ${status.className}`} onClick={onCheckApi} title="Check the Django API again">
            <StatusIcon size={15} />
            <span>{status.label}</span>
            <span className="footer-check-action">Check</span>
          </button>
          <small>{lastChecked ? `Last checked: ${lastChecked.toLocaleTimeString()}` : 'Waiting for the first health check'}</small>
          <Link to="/settings" className="footer-settings-link">Connection details <span aria-hidden="true">↗</span></Link>
        </div>
      </div>

      <div className="footer-bottom">
        <span>© {new Date().getFullYear()} SENTINEL IDS. Academic research project.</span>
        <span className="footer-disclaimer">CSV-based analysis · No live packet capture</span>
        <button type="button" className="back-to-top" onClick={goToTop}><ArrowUp size={14} /> Back to top</button>
      </div>
    </footer>
  )
}
