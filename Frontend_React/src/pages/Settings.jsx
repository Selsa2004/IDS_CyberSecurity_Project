import { useEffect, useState } from 'react'
import { Server, Shield, Database, Info, RefreshCw } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import { getHealth, getResponseData, default as api } from '../services/api'

export default function Settings() {
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const checkHealth = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await getHealth()
      setHealth(getResponseData(response))
    } catch (err) {
      setHealth(null)
      setError(err.message || 'Backend is not reachable.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { checkHealth() }, [])

  const apiUrl = api.defaults.baseURL

  return <>
    <SectionHeader eyebrow="CONFIGURATION / SYSTEM" title="System settings" description="Inspect the connection between the React interface and the Django API."/>
    <div className="notice-card"><Info size={17}/><span>Frontend configuration is read from environment variables. Never place private keys or secrets in React environment variables.</span></div>
    <div className="settings-list">
      <section className="panel setting-row"><div className="setting-icon"><Server size={19}/></div><div><strong>Backend API</strong><p>{apiUrl}</p></div><span className={`status-chip ${health ? 'active-chip' : 'pending'}`}>{loading ? 'Checking…' : health ? 'Connected' : 'Unavailable'}</span></section>
      <section className="panel setting-row"><div className="setting-icon"><Database size={19}/></div><div><strong>ML artifacts</strong><p>{health?.artifacts ? Object.entries(health.artifacts).filter(([, value]) => value).length + ' available artifact checks' : 'Status returned by /api/health/'}</p></div><span className={`status-chip ${health?.artifacts_ready ? 'active-chip' : 'pending'}`}>{health?.artifacts_ready ? 'Ready' : 'Check status'}</span></section>
      <section className="panel setting-row"><div className="setting-icon"><Shield size={19}/></div><div><strong>Application mode</strong><p>Local development · CSV-based intrusion analysis</p></div><span className="status-chip active-chip">Frontend ready</span></section>
    </div>
    <section className="panel config-panel">
      <div className="panel-heading"><div><h2>Connection check</h2><p>{health ? 'The backend health endpoint responded successfully.' : 'Check whether Django is running.'}</p></div><button className="refresh-button" onClick={checkHealth} disabled={loading}><RefreshCw size={14}/> Test API</button></div>
      {error && <p className="error-text">{error}</p>}
      {health && <pre>{JSON.stringify(health, null, 2)}</pre>}
      <p className="page-footnote">Set <code>VITE_API_URL</code> in the frontend root only if your Django API uses a different address. Restart Vite after changing the value.</p>
    </section>
  </>
}
