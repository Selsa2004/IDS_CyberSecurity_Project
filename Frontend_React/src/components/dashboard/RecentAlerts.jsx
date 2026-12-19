import { Link } from 'react-router-dom'

const formatDate = (value) => {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString()
}

export default function RecentAlerts({ alerts = [], loading = false }) {
  if (loading) return <div className="no-results">Loading recent alerts…</div>
  if (!alerts.length) return <div className="no-results">No alerts are currently available.</div>

  return <div className="table-scroll">
    <table className="data-table">
      <thead><tr><th>THREAT</th><th>SOURCE</th><th>SEVERITY</th><th>DETECTED</th></tr></thead>
      <tbody>{alerts.map((alert, index) => {
        const severity = String(alert.severity || 'unknown').toLowerCase()
        return <tr key={alert.id ?? `${alert.attack_type}-${index}`}>
          <td><span className="threat-name"><span className="threat-indicator"/>{alert.attack_type || alert.description || 'Unspecified threat'}</span></td>
          <td className="ip-cell">{alert.source || '—'}</td>
          <td><span className={`severity ${['critical', 'high', 'medium', 'low'].includes(severity) ? severity : 'medium'}`}>{alert.severity || 'Unknown'}</span></td>
          <td className="time-cell">{formatDate(alert.created_at)}</td>
        </tr>
      })}</tbody>
    </table>
    <div className="table-footer"><span>Showing {alerts.length} latest alerts</span><Link to="/alerts">View all alerts ↗</Link></div>
  </div>
}
