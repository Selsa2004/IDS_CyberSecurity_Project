import { useEffect, useState } from 'react'
import { Activity, ShieldAlert, ShieldCheck, Target, Radar, RefreshCw } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import StatCard from '../components/common/StatCard'
import TrafficChart from '../components/dashboard/TrafficChart'
import AttackDistribution from '../components/dashboard/AttackDistribution'
import RecentAlerts from '../components/dashboard/RecentAlerts'
import { getDashboard, getAlerts, getList, getResponseData } from '../services/api'

const number = (value) => Number(value ?? 0).toLocaleString()
const percent = (value) => `${Number(value ?? 0).toFixed(1)}%`

export default function Dashboard() {
  const [stats, setStats] = useState(null)
  const [alerts, setAlerts] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadDashboard = async () => {
    setLoading(true)
    setError('')
    try {
      const [dashboardResponse, alertsResponse] = await Promise.all([
        getDashboard(),
        getAlerts(),
      ])
      setStats(getResponseData(dashboardResponse))
      const alertPayload = getResponseData(alertsResponse)
      setAlerts(getList(alertPayload, ['alerts']).slice(0, 5))
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Unable to load dashboard data.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadDashboard() }, [])

  const total = Number(stats?.total_flows ?? 0)
  const attacks = Number(stats?.attacks_detected ?? 0)
  const benign = Number(stats?.benign_traffic ?? 0)

  return <>
    <SectionHeader
      eyebrow="COMMAND CENTER / OVERVIEW"
      title="Security overview"
      description="Live summary of analyses saved by the IoT intrusion detection system."
      action={<button className="button button-primary" onClick={() => { window.location.href = '/detection' }}><Radar size={16}/> Run analysis</button>}
    />

    {error && <div className="notice-card"><ShieldAlert size={17}/><span>Could not load live data: {error} <button className="inline-retry" onClick={loadDashboard}>Retry</button></span></div>}

    <div className="dashboard-status-row">
      <span className={`status-chip ${stats ? 'active-chip' : 'pending'}`}>{loading ? 'Loading API data…' : stats?.data_source === 'database' ? 'DATABASE CONNECTED' : 'API RESPONSE RECEIVED'}</span>
      <button className="refresh-button" onClick={loadDashboard} disabled={loading}><RefreshCw size={14}/> Refresh</button>
    </div>

    <div className="stats-grid">
      <StatCard label="Total analyzed flows" value={loading ? '—' : number(total)} icon={Activity} accent="cyan" footnote="Saved analysis records"/>
      <StatCard label="Flows classified as attacks" value={loading ? '—' : number(attacks)} icon={ShieldAlert} accent="red" footnote="Predicted attack flows"/>
      <StatCard label="Flows classified as benign" value={loading ? '—' : number(benign)} icon={ShieldCheck} accent="green" footnote="Predicted benign flows"/>
      <StatCard label="Attack classification rate" value={loading ? '—' : percent(stats?.detection_rate)} icon={Target} accent="purple" footnote="Not model accuracy"/>
    </div>

    <div className="dashboard-grid">
      <section className="panel traffic-panel">
        <div className="panel-heading"><div><h2>Analyzed traffic composition</h2><p>Aggregate flows from stored analyses</p></div></div>
        <TrafficChart benign={benign} attacks={attacks} loading={loading}/>
      </section>
      <section className="panel distribution-panel">
        <div className="panel-heading"><div><h2>Traffic classification</h2><p>Benign versus attack predictions</p></div></div>
        <AttackDistribution benign={benign} attacks={attacks} loading={loading}/>
      </section>
    </div>

    <section className="panel alerts-panel">
      <div className="panel-heading"><div><h2>Recent security alerts</h2><p>Latest alerts returned by the Django API</p></div><a className="text-link" href="/alerts">View all ↗</a></div>
      <RecentAlerts alerts={alerts} loading={loading}/>
    </section>
    <p className="page-footnote">The attack classification rate is the share of flows predicted as attacks. It is not Accuracy, Precision, Recall or F1-score.</p>
  </>
}
