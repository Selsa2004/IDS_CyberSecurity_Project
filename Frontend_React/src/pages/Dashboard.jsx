import { useEffect, useState } from 'react';
import { getModelInfo, predictSingle, predictBatch } from '../api';
import AlertBadge from '../components/AlertBadge';
import MetricsChart from '../components/MetricsChart';

// --- 46 features (ordre exact du feature_columns.pkl) ---
const FEATURE_NAMES = [
  'flow_duration', 'Header_Length', 'Protocol Type', 'Duration', 'Rate', 'Srate', 'Drate',
  'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number',
  'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 'urg_count',
  'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 'UDP',
  'DHCP', 'ARP', 'ICMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size',
  'IAT', 'Number', 'Magnitue', 'Radius', 'Covariance', 'Variance', 'Weight',
];

// --- Exemple de flux (première ligne du dataset) ---
const SAMPLE_FLOW = {
  flow_duration: 0, 'Header_Length': 757, 'Protocol Type': 6, Duration: 64,
  Rate: 23.671858, Srate: 23.671858, Drate: 0,
  fin_flag_number: 0, syn_flag_number: 0, rst_flag_number: 0, psh_flag_number: 0,
  ack_flag_number: 0, ece_flag_number: 0, cwr_flag_number: 0,
  ack_count: 0, syn_count: 0, fin_count: 0, urg_count: 0, rst_count: 0,
  HTTP: 1, HTTPS: 0, DNS: 0, Telnet: 0, SMTP: 0, SSH: 0, IRC: 0,
  TCP: 1, UDP: 0, DHCP: 0, ARP: 0, ICMP: 0, 'IPv': 1, LLC: 0,
  'Tot sum': 944, Min: 54, Max: 944, AVG: 538.47, Std: 538.47, 'Tot size': 944,
  IAT: 83340580, Number: 9.5, Magnitue: 41.85, Radius: 761.46,
  Covariance: 305219.32, Variance: 0.95, Weight: 141.55,
};

export default function Dashboard() {
  // --- Model info ---
  const [modelInfo, setModelInfo] = useState(null);
  const [infoLoading, setInfoLoading] = useState(true);
  const [infoError, setInfoError] = useState(null);

  // --- Manual prediction ---
  const [model, setModel] = useState('cnn');
  const [features, setFeatures] = useState({});
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [predictError, setPredictError] = useState(null);

  // --- Batch prediction ---
  const [file, setFile] = useState(null);
  const [batchModel, setBatchModel] = useState('cnn');
  const [batchResult, setBatchResult] = useState(null);
  const [batchError, setBatchError] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);

  // 1) Charger model-info
  useEffect(() => {
    getModelInfo()
      .then((res) => setModelInfo(res.data))
      .catch((err) => setInfoError(err.response?.data?.error || err.message))
      .finally(() => setInfoLoading(false));
  }, []);

  // 2) Charger exemple
  const loadSample = () => {
    setFeatures({ ...SAMPLE_FLOW });
    setPredictError(null);
    setResult(null);
  };

  // 3) Modifier un feature
  const setFeature = (name, value) => {
    setFeatures((prev) => ({ ...prev, [name]: value === '' ? '' : Number(value) }));
  };

  // 4) Prédiction single
  const handlePredict = async () => {
    setPredicting(true);
    setPredictError(null);
    setResult(null);
    try {
      // Construire les 46 features (les vides → 0)
      const payload = {};
      for (const f of FEATURE_NAMES) {
        payload[f] = features[f] === undefined || features[f] === '' ? 0 : Number(features[f]);
      }
      const res = await predictSingle(payload, model);
      setResult(res.data);
      // Sauvegarde dans localStorage (history)
      const history = JSON.parse(localStorage.getItem('ids_history') || '[]');
      history.unshift({
        ...res.data,
        timestamp: new Date().toISOString(),
        source: 'manual',
      });
      localStorage.setItem('ids_history', JSON.stringify(history.slice(0, 100)));
    } catch (err) {
      setPredictError(err.response?.data?.error || err.message);
    } finally {
      setPredicting(false);
    }
  };

  // 5) Prédiction batch (CSV)
  const handleBatch = async () => {
    if (!file) { setBatchError('Sélectionnez un fichier CSV'); return; }
    setBatchLoading(true);
    setBatchError(null);
    setBatchResult(null);
    try {
      const res = await predictBatch(file, batchModel);
      setBatchResult(res.data);
    } catch (err) {
      setBatchError(err.response?.data?.error || err.message);
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <div>
      {/* ============ Section 1 : Model Info ============ */}
      <div className="card">
        <h2>📈 Métriques des modèles (34 classes)</h2>
        {infoLoading && <div className="alert alert-info"><span className="spinner" /> Chargement (peut prendre 10–30 s au premier appel)...</div>}
        {infoError && <div className="alert alert-error">❌ {infoError}</div>}
        {modelInfo && (
          <>
            <div className="grid-3">
              {['cnn', 'lstm', 'dt'].map((m) => {
                const d = modelInfo.metrics[m];
                const acc = m === 'dt' ? d.multiclass_34.accuracy : d.accuracy;
                const f1  = m === 'dt' ? d.multiclass_34.f1_score : d.f1_score;
                return (
                  <div key={m} className="metric-tile">
                    <div className="metric-label">{m.toUpperCase()}</div>
                    <div className="metric-value">{acc.toFixed(4)}</div>
                    <div className="metric-model">Accuracy · F1 = {f1.toFixed(4)}</div>
                  </div>
                );
              })}
            </div>
            <div style={{ marginTop: 16 }}>
              <MetricsChart metrics={modelInfo.metrics} />
            </div>
            <div style={{ marginTop: 12, fontSize: 13, color: '#64748b' }}>
              Meilleur modèle multiclasse : <strong>{modelInfo.comparison.best_model_multiclass}</strong> ·
              Meilleur binaire : <strong>{modelInfo.comparison.best_model_binary}</strong> ·
              {modelInfo.num_classes} classes
            </div>
          </>
        )}
      </div>

      {/* ============ Section 2 : Manual prediction ============ */}
      <div className="card">
        <h2>🔍 Prédiction — Un seul flux</h2>
        <div className="form-row">
          <div className="form-group">
            <label>Modèle</label>
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="cnn">CNN</option>
              <option value="lstm">LSTM</option>
            </select>
          </div>
          <button className="btn btn-secondary" onClick={loadSample}>📋 Charger exemple</button>
          <button className="btn btn-primary" onClick={handlePredict} disabled={predicting}>
            {predicting ? <><span className="spinner" /> Prédiction...</> : '🚀 Prédire'}
          </button>
        </div>

        <div className="features-grid">
          {FEATURE_NAMES.map((name) => (
            <div key={name} className="feature-input">
              <label>{name}</label>
              <input
                type="number"
                step="any"
                value={features[name] ?? ''}
                onChange={(e) => setFeature(name, e.target.value)}
                placeholder="0"
              />
            </div>
          ))}
        </div>

        {predictError && <div className="alert alert-error">❌ {predictError}</div>}
        {result && (
          <div className={`result-box ${result.is_attack ? 'attack' : 'benign'}`} style={{ marginTop: 16 }}>
            <div className="result-row">
              <span className="result-label">Classe prédite</span>
              <span className="result-value">{result.class_name}</span>
            </div>
            <div className="result-row">
              <span className="result-label">Classification binaire</span>
              <AlertBadge isAttack={result.is_attack} />
            </div>
            <div className="result-row">
              <span className="result-label">Probabilité</span>
              <span className="result-value">{(result.probability * 100).toFixed(2)}%</span>
            </div>
            <div className="result-row">
              <span className="result-label">Modèle</span>
              <span className="result-value">{result.model.toUpperCase()}</span>
            </div>
          </div>
        )}
      </div>

      {/* ============ Section 3 : Batch prediction ============ */}
      <div className="card">
        <h2>📁 Prédiction par lot (CSV)</h2>
        <div className="form-row">
          <div className="form-group">
            <label>Modèle</label>
            <select value={batchModel} onChange={(e) => setBatchModel(e.target.value)}>
              <option value="cnn">CNN</option>
              <option value="lstm">LSTM</option>
            </select>
          </div>
          <div className="form-group">
            <label>Fichier CSV (46 colonnes de features)</label>
            <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0])} />
          </div>
          <button className="btn btn-primary" onClick={handleBatch} disabled={batchLoading || !file}>
            {batchLoading ? <><span className="spinner" /> Traitement...</> : '📊 Analyser'}
          </button>
        </div>

        {batchError && <div className="alert alert-error">❌ {batchError}</div>}
        {batchResult && (
          <>
            <div className="grid-3" style={{ marginTop: 12 }}>
              <div className="metric-tile">
                <div className="metric-label">Total analysé</div>
                <div className="metric-value">{batchResult.total}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Attaques détectées</div>
                <div className="metric-value" style={{ color: '#ef4444' }}>{batchResult.attack_count}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Trafic bénin</div>
                <div className="metric-value" style={{ color: '#10b981' }}>{batchResult.benign_count}</div>
              </div>
            </div>
            <h3 style={{ marginTop: 16 }}>Détail (10 premiers)</h3>
            <div style={{ overflowX: 'auto', maxHeight: 300, overflowY: 'auto' }}>
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Classe prédite</th>
                    <th>Binaire</th>
                    <th>Probabilité</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.results.predictions_id.slice(0, 10).map((id, idx) => (
                    <tr key={idx}>
                      <td>{idx + 1}</td>
                      <td>{batchResult.results.predictions_name[idx]}</td>
                      <td><AlertBadge isAttack={batchResult.results.is_attack[idx]} /></td>
                      <td>{(batchResult.results.probabilities_max[idx] * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
