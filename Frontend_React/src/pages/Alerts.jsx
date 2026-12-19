import { useEffect, useMemo, useState } from 'react'
import { ShieldAlert, Search, Filter, RefreshCw } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import { getAlerts, getList, getResponseData } from '../services/api'

const formatDate = value => {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString()
}

export default function Alerts() {
  const [alerts, setAlerts] = useState([])
  const [query, setQuery] = useState('')
  const [level, setLevel] = useState('All')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadAlerts = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await getAlerts()
      setAlerts(getList(getResponseData(response), ['alerts']))
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Unable to load alerts.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadAlerts() }, [])

  const filtered = useMemo(() => alerts.filter(alert => {
    const severity = String(alert.severity || '').toLowerCase()
    const matchesLevel = level === 'All' || severity === level.toLowerCase()
    const text = [alert.attack_type, alert.source, alert.description, alert.severity].join(' ').toLowerCase()
    return matchesLevel && text.includes(query.toLowerCase())
  }), [alerts, level, query])

  const count = severity => alerts.filter(item => String(item.severity || '').toLowerCase() === severity).length

  return <>
    <SectionHeader eyebrow="MONITORING / THREAT INTELLIGENCE" title="Security alerts" description="Review and filter security alerts saved by the intrusion detection backend."/>
    {error && <div className="notice-card"><ShieldAlert size={17}/><span>{error}</span></div>}
    <div className="alert-summary">
      <div><ShieldAlert size={19}/><span><strong>{alerts.length}</strong><small>{loading ? 'Loading alerts…' : 'Stored alerts'}</small></span></div>
      <div>
        <span className="severity critical">{count('critical')} Critical</span>
        <span className="severity high">{count('high')} High</span>
        <span className="severity medium">{count('medium')} Medium</span>
        <span className="severity low">{count('low')} Low</span>
      </div>
    </div>
    <section className="panel alerts-panel">
      <div className="toolbar">
        <div className="search-field"><Search size={16}/><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search threat, source or description…"/></div>
        <div className="filter-control"><Filter size={15}/><select value={level} onChange={event => setLevel(event.target.value)}><option>All</option><option>Critical</option><option>High</option><option>Medium</option><option>Low</option></select></div>
        <button className="refresh-button" onClick={loadAlerts} disabled={loading}><RefreshCw size={14}/> Refresh</button>
      </div>
      <div className="table-scroll">
        <table className="data-table">
          <thead><tr><th>THREAT</th><th>SOURCE</th><th>SEVERITY</th><th>DESCRIPTION</th><th>DETECTED</th><th>STATUS</th></tr></thead>
          <tbody>{filtered.map((alert, index) => {
            const severity = String(alert.severity || 'unknown').toLowerCase()
            const severityClass = ['critical', 'high', 'medium', 'low'].includes(severity) ? severity : 'medium'
            return <tr key={alert.id ?? index}>
              <td className="threat-name">{alert.attack_type || 'Unspecified'}</td>
              <td className="ip-cell">{alert.source || '—'}</td>
              <td><span className={`severity ${severityClass}`}>{alert.severity || 'Unknown'}</span></td>
              <td className="description-cell">{alert.description || '—'}</td>
              <td className="time-cell">{formatDate(alert.created_at)}</td>
              <td>{alert.is_resolved ? 'Resolved' : 'Active'}</td>
            </tr>
          })}</tbody>
        </table>
        {loading && <div className="no-results">Loading alerts…</div>}
        {!loading && filtered.length === 0 && <div className="no-results">No alerts match your filters.</div>}
      </div>
    </section>
  </>
}
