
import { useCallback, useEffect, useState } from 'react'
import { History as HistoryIcon, Info, RefreshCw } from 'lucide-react'
import SectionHeader from '../components/common/SectionHeader'
import { getHistory, getList, getResponseData } from '../services/api'

// ============================================================
// FORMATTERS
// ============================================================

const formatModelName = value => {
  const models = {
    cnn: 'CNN',
    lstm: 'LSTM',
    decision_tree: 'Decision Tree',
  }

  return models[String(value || '').toLowerCase()] || value || '—'
}

const formatNumber = value => {
  const number = Number(value)

  if (!Number.isFinite(number)) return '—'

  return number.toLocaleString()
}

const formatPercentage = value => {
  const number = Number(value)

  if (!Number.isFinite(number)) return '—'

  return `${number.toFixed(2)}%`
}

const formatDate = value => {
  if (!value) return '—'

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return '—'

  return date.toLocaleString()
}

// ============================================================
// HISTORY PAGE
// ============================================================

export default function History() {
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // ----------------------------------------------------------
  // FETCH HISTORY
  // ----------------------------------------------------------

  const fetchHistory = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await getHistory()
      const data = getResponseData(response)
      const list = getList(data)

      setRecords(Array.isArray(list) ? list : [])
    } catch (err) {
      console.error('History loading error:', err)

      setError(
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        'Unable to load analysis history. Please check the Django API connection.'
      )

      setRecords([])
    } finally {
      setLoading(false)
    }
  }, [])

  // ----------------------------------------------------------
  // INITIAL LOAD
  // ----------------------------------------------------------

  useEffect(() => {
    fetchHistory()
  }, [fetchHistory])

  // ----------------------------------------------------------
  // RENDER
  // ----------------------------------------------------------

  return (
    <div className="page-container">

      <SectionHeader
        title="Analysis History"
        subtitle="Review and monitor previously completed traffic analyses."
        icon={HistoryIcon}
      />

      {/* -------------------------------------------------- */}
      {/* TOOLBAR */}
      {/* -------------------------------------------------- */}

      <div className="history-toolbar">

        <div className="history-toolbar-info">
          <HistoryIcon size={18} />

          <span>
            {records.length.toLocaleString()} saved analyses
          </span>
        </div>

        <button
          type="button"
          className="refresh-button"
          onClick={fetchHistory}
          disabled={loading}
        >
          <RefreshCw
            size={16}
            className={loading ? 'spin' : ''}
          />

          {loading ? 'Refreshing...' : 'Refresh'}
        </button>

      </div>

      {/* -------------------------------------------------- */}
      {/* ERROR MESSAGE */}
      {/* -------------------------------------------------- */}

      {error && (
        <div className="notice-card error-notice">
          <Info size={18} />

          <span>{error}</span>
        </div>
      )}

      {/* -------------------------------------------------- */}
      {/* LOADING STATE */}
      {/* -------------------------------------------------- */}

      {loading ? (
        <div className="history-panel">
          <div className="empty-state">
            <RefreshCw size={28} className="spin" />

            <h3>Loading analysis history...</h3>

            <p>
              Please wait while the saved records are retrieved.
            </p>
          </div>
        </div>
      ) : (
        /* ------------------------------------------------ */
        /* HISTORY TABLE */
        /* ------------------------------------------------ */

        <div className="history-panel">

          {records.length === 0 ? (
            <div className="empty-state">

              <HistoryIcon size={36} />

              <h3>No analysis records found</h3>

              <p>
                Completed traffic analyses will appear here.
              </p>

            </div>
          ) : (
            <div className="table-scroll">

              <table className="data-table">

                <thead>
                  <tr>
                    <th>ID</th>
                    <th>MODEL</th>
                    <th>FILE</th>
                    <th>TOTAL FLOWS</th>
                    <th>BENIGN</th>
                    <th>ATTACKS</th>
                    <th>ATTACK RATE</th>
                    <th>STATUS</th>
                    <th>CREATED</th>
                  </tr>
                </thead>

                <tbody>
                  {records.map((record, index) => (
                    <tr key={record.id ?? index}>

                      {/* ANALYSIS ID */}
                      <td>
                        <span className="time-cell">
                          #{record.id ?? '—'}
                        </span>
                      </td>

                      {/* MODEL NAME */}
                      <td>
                        <strong className="model-name">
                          {formatModelName(record.model_name)}
                        </strong>
                      </td>

                      {/* FILE NAME */}
                      <td>
                        <span title={record.filename || ''}>
                          {record.filename || '—'}
                        </span>
                      </td>

                      {/* TOTAL FLOWS */}
                      <td>
                        {formatNumber(record.total_flows)}
                      </td>

                      {/* BENIGN FLOWS */}
                      <td>
                        {formatNumber(record.benign_flows)}
                      </td>

                      {/* ATTACK FLOWS */}
                      <td>
                        {formatNumber(record.attack_flows)}
                      </td>

                      {/* ATTACK RATE */}
                      <td>
                        <strong>
                          {formatPercentage(record.detection_rate)}
                        </strong>
                      </td>

                      {/* STATUS */}
                      <td>
                        <span
                          className={`status-badge ${
                            String(record.status || '').toLowerCase() === 'completed'
                              ? 'status-success'
                              : 'status-warning'
                          }`}
                        >
                          {record.status || 'Unknown'}
                        </span>
                      </td>

                      {/* CREATION DATE */}
                      <td>
                        <span className="time-cell">
                          {formatDate(record.created_at)}
                        </span>
                      </td>

                    </tr>
                  ))}
                </tbody>

              </table>

            </div>
          )}

        </div>
      )}

      {/* -------------------------------------------------- */}
      {/* FOOTNOTE */}
      {/* -------------------------------------------------- */}

      <div className="page-footnote">
        <Info size={14} />

        <span>
          Analysis records are retrieved from the Django database.
          The model column identifies which AI model performed each analysis.
        </span>
      </div>

    </div>
  )
}
