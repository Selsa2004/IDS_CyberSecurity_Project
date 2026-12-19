import { useEffect, useState } from 'react'
import { BrainCircuit, GitBranch, Network, Info, Database, RefreshCw, CheckCircle2, AlertCircle } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import { getModels, getResponseData } from '../services/api'

const definitions = {
  cnn: { icon: BrainCircuit, description: 'Convolutional Neural Network', type: 'Deep Learning', color: 'cyan' },
  lstm: { icon: Network, description: 'Long Short-Term Memory', type: 'Deep Learning', color: 'purple' },
  decision_tree: { icon: GitBranch, description: 'Tree-based classifier', type: 'Machine Learning', color: 'amber' },
}

const keyFor = model => {
  const value = `${model.id || ''} ${model.name || ''} ${model.type || ''}`.toLowerCase()
  if (value.includes('decision') || value === 'dt') return 'decision_tree'
  if (value.includes('lstm')) return 'lstm'
  return 'cnn'
}

export default function Models() {
  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadModels = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await getModels()
      setPayload(getResponseData(response))
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Unable to load model status.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadModels() }, [])

  const models = Array.isArray(payload?.models) ? payload.models : []
  const artifacts = payload?.artifacts && typeof payload.artifacts === 'object' ? Object.entries(payload.artifacts) : []

  return <>
    <SectionHeader eyebrow="INTELLIGENCE / MODEL CENTER" title="AI model center" description="Availability of the trained models and preprocessing artifacts loaded by Django."/>
    {error && <div className="notice-card"><Info size={17}/><span>{error}</span></div>}
    <div className="dashboard-status-row">
      <span className={`status-chip ${payload?.artifacts_ready ? 'active-chip' : 'pending'}`}>{loading ? 'Checking models…' : payload?.artifacts_ready ? 'MODEL ARTIFACTS READY' : 'SOME ARTIFACTS MISSING'}</span>
      <button className="refresh-button" onClick={loadModels} disabled={loading}><RefreshCw size={14}/> Refresh</button>
    </div>
    <div className="model-grid">
      {models.map((model, index) => {
        const key = keyFor(model)
        const definition = definitions[key]
        const Icon = definition.icon
        const available = Boolean(model.available)
        return <article className="panel model-card" key={model.id || model.name || index}>
          <div className={`model-card-icon ${definition.color}`}><Icon size={22}/></div>
          <span className="model-type">{model.type || definition.type}</span>
          <h2>{model.name || key.toUpperCase()}</h2>
          <p>{definition.description}</p>
          <div className="model-metric-placeholder"><Database size={17}/><span>{available ? 'Model file loaded by backend' : 'Model file unavailable'}</span></div>
          <div className="model-card-footer">{available ? <CheckCircle2 size={13} color="#00d68f"/> : <AlertCircle size={13} color="#ffb020"/>}{available ? 'Available' : 'Unavailable'}</div>
        </article>
      })}
      {!loading && models.length === 0 && <div className="panel empty-state"><strong>No model information returned</strong><p>Check the Django /api/models/ response.</p></div>}
    </div>
    <section className="panel comparison-panel">
      <div className="panel-heading"><div><h2>Preprocessing artifacts</h2><p>Files required before prediction can run.</p></div></div>
      <div className="artifact-grid">
        <div className="artifact-item"><span>Preprocessors ready</span><strong>{payload?.preprocessors_ready ? 'Yes' : 'No'}</strong></div>
        {artifacts.map(([name, available]) => <div className="artifact-item" key={name}><span>{name}</span><strong className={available ? 'artifact-ready' : 'artifact-missing'}>{available ? 'Available' : 'Missing'}</strong></div>)}
      </div>
    </section>
    <p className="page-footnote">This page reports file availability from the backend. It does not display Accuracy or other evaluation metrics unless a separate evaluation dataset has been used.</p>
  </>
}
