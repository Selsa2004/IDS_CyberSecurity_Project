import { useEffect, useState } from 'react'
import { History as HistoryIcon, Info, RefreshCw } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import { getHistory, getList, getResponseData } from '../services/api'

const formatDate = value => {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString()
}

export default function History() {
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadHistory = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await getHistory()
      setRecords(getList(getResponseData(response), ['history', 'records']))
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Unable to load analysis history.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadHistory() }, [])

  return <>
    <SectionHeader eyebrow="ANALYSIS / ACTIVITY LOG" title="Analysis history" description="Review previous dataset analysis jobs and their prediction summaries."/>
    <div className="history-toolbar"><span>{records.length} saved analyses</span><button className="refresh-button" onClick={loadHistory} disabled={loading}><RefreshCw size={14}/> Refresh</button></div>
    {error && <div className="notice-card"><Info size={17}/><span>{error}</span></div>}
    <section className="panel history-panel">
      {loading ? <div className="no-results">Loading analysis history…</div> : records.length === 0 ? <div className="empty-state"><div><HistoryIcon size={25}/></div><strong>No analysis history yet</strong><p>Completed CSV analyses will appear here after they are saved by Django.</p></div> :
        <div className="table-scroll">
          <table className="data-table">
            <thead><tr><th>ID</th><th>MODEL</th><th>FILE</th><th>TOTAL FLOWS</th><th>BENIGN</th><th>ATTACKS</th><th>ATTACK RATE</th><th>STATUS</th><th>CREATED</th></tr></thead>
            <tbody>{records.map((record, index) => <tr key={record.id ?? index}>
              <td>{record.id ?? '—'}</td><td>{record.model_name || '—'}</td><td>{record.filename || '—'}</td>
              <td>{Number(record.total_flows ?? 0).toLocaleString()}</td><td>{Number(record.benign_flows ?? 0).toLocaleString()}</td>
              <td>{Number(record.attack_flows ?? 0).toLocaleString()}</td><td>{Number(record.detection_rate ?? 0).toFixed(1)}%</td>
              <td>{record.status || 'Completed'}</td><td className="time-cell">{formatDate(record.created_at)}</td>
            </tr>)}</tbody>
          </table>
        </div>}
    </section>
    <p className="page-footnote">Attack rate represents the proportion of flows classified as attacks; it is not a model accuracy metric.</p>
  </>
}
