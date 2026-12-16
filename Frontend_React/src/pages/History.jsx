import { useState, useEffect } from 'react';
import AlertBadge from '../components/AlertBadge';

export default function History() {
  const [history, setHistory] = useState([]);

  useEffect(() => {
    const saved = JSON.parse(localStorage.getItem('ids_history') || '[]');
    setHistory(saved);
  }, []);

  const clearHistory = () => {
    if (window.confirm('Effacer tout l\'historique ?')) {
      localStorage.removeItem('ids_history');
      setHistory([]);
    }
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
        <h2 style={{ margin: 0 }}>🕘 Historique des prédictions</h2>
        {history.length > 0 && (
          <button className="btn btn-secondary" onClick={clearHistory}>🗑️ Effacer</button>
        )}
      </div>

      {history.length === 0 ? (
        <div className="alert alert-info">
          Aucune prédiction enregistrée. Faites une prédiction depuis le tableau de bord.
        </div>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Modèle</th>
                <th>Classe</th>
                <th>Binaire</th>
                <th>Probabilité</th>
              </tr>
            </thead>
            <tbody>
              {history.map((item, idx) => (
                <tr key={idx}>
                  <td>{new Date(item.timestamp).toLocaleString('fr-FR')}</td>
                  <td>{item.model?.toUpperCase()}</td>
                  <td>{item.class_name}</td>
                  <td><AlertBadge isAttack={item.is_attack} /></td>
                  <td>{(item.probability * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
