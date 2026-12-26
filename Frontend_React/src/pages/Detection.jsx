
import { useEffect, useRef, useState } from 'react'
import {
  UploadCloud,
  FileSpreadsheet,
  ShieldCheck,
  Play,
  X,
  Info,
  CheckCircle2,
  AlertTriangle
} from 'lucide-react'

import SectionHeader from '../components/common/SectionHeader'
import {
  predictTraffic,
  getResponseData,
  getModels
} from '../services/api'

// ============================================================
// DETECTION MODELS
// ============================================================

const modelOptions = [
  {
    value: 'cnn',
    label: 'CNN',
    detail: 'Convolutional neural network',
    short: 'CNN'
  },
  {
    value: 'lstm',
    label: 'LSTM',
    detail: 'Long short-term memory',
    short: 'LSTM'
  },
  {
    value: 'decision_tree',
    label: 'Decision Tree',
    detail: 'Tree-based classifier',
    short: 'DT'
  },
]

// ============================================================
// FORMATTERS
// ============================================================

const formatNumber = value =>
  Number(value ?? 0).toLocaleString()

const formatModelName = value => {
  const models = {
    cnn: 'CNN',
    lstm: 'LSTM',
    decision_tree: 'Decision Tree',
  }

  const key = String(value || '').toLowerCase()

  return models[key] || value || 'Unknown model'
}

// ============================================================
// CONFIGURATION
// ============================================================

const MAX_UPLOAD_SIZE = 450 * 1024 * 1024

// ============================================================
// DETECTION PAGE
// ============================================================

export default function Detection() {
  const [file, setFile] = useState(null)
  const [model, setModel] = useState('cnn')
  const [drag, setDrag] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const [availableModels, setAvailableModels] = useState(null)
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState('')

  const fileInputRef = useRef(null)

  // ----------------------------------------------------------
  // LOAD MODEL AVAILABILITY FROM DJANGO
  // ----------------------------------------------------------

  useEffect(() => {
    let active = true

    const loadModels = async () => {
      setModelsLoading(true)
      setModelsError('')

      try {
        const response = await getModels()
        const data = getResponseData(response)

        const models = Array.isArray(data?.models)
          ? data.models
          : []

        const availability = {}

        models.forEach(item => {
          availability[item.id] = Boolean(item.available)
        })

        if (active) {
          setAvailableModels(availability)

          if (
            !availability.cnn &&
            availability.lstm
          ) {
            setModel('lstm')
          } else if (
            !availability.cnn &&
            !availability.lstm &&
            availability.decision_tree
          ) {
            setModel('decision_tree')
          }
        }

      } catch (err) {
        console.error('Model availability error:', err)

        if (active) {
          setModelsError(
            'Could not retrieve model availability from Django.'
          )
          setAvailableModels(null)
        }

      } finally {
        if (active) {
          setModelsLoading(false)
        }
      }
    }

    loadModels()

    return () => {
      active = false
    }
  }, [])

  // ----------------------------------------------------------
  // FILE SELECTION
  // ----------------------------------------------------------

  const chooseFile = selected => {
    if (!selected) return

    if (!selected.name.toLowerCase().endsWith('.csv')) {
      setFile(null)
      setResult(null)
      setError('Please select a CSV file.')
      return
    }

    if (selected.size > MAX_UPLOAD_SIZE) {
      setFile(null)
      setResult(null)

      setError(
        'This file is larger than the 450 MB upload limit configured for this project.'
      )

      return
    }

    setFile(selected)
    setError('')
    setResult(null)
  }

  // ----------------------------------------------------------
  // RUN ANALYSIS
  // ----------------------------------------------------------

  const runAnalysis = async () => {
    if (!file || loading) return

    if (availableModels && !availableModels[model]) {
      setError(
        'The selected model is not available on the Django backend.'
      )
      return
    }

    if (modelsLoading) {
      setError(
        'Please wait until model availability is checked.'
      )
      return
    }

    if (modelsError) {
      setError(
        'Cannot verify model availability. Check the Django API connection and retry.'
      )
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await predictTraffic(file, model)
      const data = getResponseData(response)

      setResult(data)

    } catch (err) {
      console.error('Prediction error:', err)

      const data = err.response?.data
      const detail = data?.error || data?.detail || data?.message

      if (
        err.code === 'ECONNABORTED' ||
        /timeout/i.test(err.message || '')
      ) {
        setError(
          'The request took longer than the configured waiting time. Check whether Django is still processing the file, then refresh History before submitting it again.'
        )

      } else if (!err.response) {
        setError(
          'The frontend could not reach Django. Make sure the backend is running at http://127.0.0.1:8000 and Vite is running, then retry.'
        )

      } else {
        setError(
          typeof detail === 'string'
            ? detail
            : JSON.stringify(detail || err.message)
        )
      }

    } finally {
      setLoading(false)
    }
  }

  // ----------------------------------------------------------
  // RESULT DATA
  // ----------------------------------------------------------

  const distribution = result?.class_distribution

  const predictionRows = Array.isArray(result?.predictions)
    ? result.predictions.slice(0, 12)
    : []

  // Use the model returned by Django as the authoritative value.
  // Fallbacks support different API response field names.
  const usedModel =
    result?.model ??
    result?.model_name ??
    model

  const usedModelLabel = formatModelName(usedModel)

  // ----------------------------------------------------------
  // RENDER
  // ----------------------------------------------------------

  return (
    <>

      {/* ================================================== */}
      {/* PAGE HEADER */}
      {/* ================================================== */}

      <SectionHeader
        eyebrow="ANALYSIS / TRAFFIC DETECTION"
        title="Traffic detection"
        description="Upload a prepared CICIoT2023 network-flow CSV file and run one of the trained models."
      />

      {/* ================================================== */}
      {/* GENERAL INFORMATION */}
      {/* ================================================== */}

      <div className="notice-card">
        <Info size={17} />

        <span>
          This workflow analyzes an uploaded CSV file.
          It does not capture live network packets.
        </span>
      </div>

      {/* ================================================== */}
      {/* MODEL AVAILABILITY */}
      {/* ================================================== */}

      {modelsLoading && (
        <div className="notice-card">
          <Info size={17} />

          <span>
            Checking available detection models...
          </span>
        </div>
      )}

      {modelsError && (
        <div className="inline-message error-message">
          <AlertTriangle size={16} />
          {modelsError}
        </div>
      )}

      {/* ================================================== */}
      {/* MAIN DETECTION GRID */}
      {/* ================================================== */}

      <div className="detection-grid">

        {/* ------------------------------------------------ */}
        {/* UPLOAD AND MODEL SELECTION */}
        {/* ------------------------------------------------ */}

        <section className="panel detection-panel">

          <div className="panel-heading">
            <div>
              <h2>Upload traffic dataset</h2>

              <p>
                Select a CSV file containing the network-flow features.
              </p>
            </div>

            <span className="step-number">01</span>
          </div>

          {/* FILE UPLOAD */}

          <label
            className={`upload-zone ${drag ? 'dragging' : ''}`}
            onDragOver={event => {
              event.preventDefault()
              setDrag(true)
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={event => {
              event.preventDefault()
              setDrag(false)

              chooseFile(event.dataTransfer.files?.[0])
            }}
          >

            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={event =>
                chooseFile(event.target.files?.[0])
              }
            />

            {file ? (
              <>

                <div className="upload-icon success-upload">
                  <FileSpreadsheet size={25} />
                </div>

                <strong>{file.name}</strong>

                <span>
                  {(file.size / 1024 / 1024).toFixed(2)} MB
                  {' · '}
                  Ready for analysis
                </span>

                <button
                  type="button"
                  className="remove-file"
                  onClick={event => {
                    event.preventDefault()
                    event.stopPropagation()

                    setFile(null)
                    setResult(null)
                    setError('')

                    if (fileInputRef.current) {
                      fileInputRef.current.value = ''
                    }
                  }}
                >
                  <X size={14} />
                  Remove file
                </button>

              </>
            ) : (
              <>

                <div className="upload-icon">
                  <UploadCloud size={27} />
                </div>

                <strong>
                  Drag & drop your CSV file here
                </strong>

                <span>
                  or <b>browse files</b> from your computer
                </span>

                <small>
                  Supported format: .CSV · Maximum size: 450 MB
                </small>

              </>
            )}

          </label>

          {/* MODEL SELECTION */}

          <div className="field-label">
            SELECT DETECTION MODEL
          </div>

          <div className="model-options">

            {modelOptions.map(option => {
              const available =
                availableModels === null
                  ? true
                  : Boolean(availableModels[option.value])

              return (
                <button
                  type="button"
                  key={option.value}
                  className={`model-option ${
                    model === option.value ? 'selected' : ''
                  }`}
                  onClick={() => {
                    if (available) {
                      setModel(option.value)
                      setError('')
                      setResult(null)
                    }
                  }}
                  disabled={
                    loading ||
                    modelsLoading ||
                    !available
                  }
                >

                  <span className="model-radio" />

                  <span>
                    <strong>{option.label}</strong>

                    <small>
                      {option.detail}
                      {!available ? ' · Not available' : ''}
                    </small>
                  </span>

                  <em>{option.short}</em>

                </button>
              )
            })}

          </div>

          {/* ANALYZE BUTTON */}

          <button
            type="button"
            className="button button-primary analyze-button"
            disabled={
              !file ||
              loading ||
              modelsLoading ||
              Boolean(modelsError) ||
              (
                availableModels !== null &&
                !availableModels[model]
              )
            }
            onClick={runAnalysis}
          >

            <Play size={16} fill="currentColor" />

            {loading
              ? 'Analyzing dataset…'
              : 'Analyze traffic'}

          </button>

          {/* ERROR MESSAGE */}

          {error && (
            <div className="inline-message error-message">
              <AlertTriangle size={16} />
              {error}
            </div>
          )}

        </section>

        {/* ------------------------------------------------ */}
        {/* INPUT REQUIREMENTS */}
        {/* ------------------------------------------------ */}

        <aside className="panel requirements-panel">

          <div className="panel-heading">
            <div>
              <h2>Input requirements</h2>
              <p>Before starting an analysis</p>
            </div>
          </div>

          <ul className="requirements-list">

            <li>
              <ShieldCheck size={17} />

              <span>
                CSV must contain the same 46 input features used during model training.
              </span>
            </li>

            <li>
              <ShieldCheck size={17} />

              <span>
                Feature names and order must match
                {' '}
                <code>feature_columns.pkl</code>.
              </span>
            </li>

            <li>
              <ShieldCheck size={17} />

              <span>
                The target <code>label</code> column may be present;
                the backend removes it before prediction.
              </span>
            </li>

            <li>
              <ShieldCheck size={17} />

              <span>
                The backend applies the saved preprocessing artifacts once.
              </span>
            </li>

          </ul>

          <div className="requirements-note">
            <strong>Important</strong>

            <p>
              Upload the raw feature values expected by the backend.
              Do not apply the scaler a second time before uploading.
            </p>
          </div>

        </aside>

      </div>

      {/* ================================================== */}
      {/* ANALYSIS RESULT */}
      {/* ================================================== */}

      {result && (
        <section className="panel prediction-result">

          {/* RESULT HEADER */}

          <div className="panel-heading">

            <div>
              <h2>
                <CheckCircle2 size={16} />
                {' '}
                Analysis completed
              </h2>

              <p>
                Prediction summary returned by Django.
              </p>
            </div>

            <span className="status-chip active-chip">
              SAVED
            </span>

          </div>

          {/* ACTUAL MODEL INFORMATION */}

          <div className="notice-card">
            <ShieldCheck size={18} />

            <span>
              <strong>Detection model used: </strong>
              {usedModelLabel}
            </span>
          </div>

          {/* RESULT STATISTICS */}

          <div className="result-stats">

            <div>
              <small>Total flows</small>

              <strong>
                {formatNumber(result.total_flows)}
              </strong>
            </div>

            <div>
              <small>Attack flows</small>

              <strong>
                {formatNumber(result.attack_flows)}
              </strong>
            </div>

            <div>
              <small>Benign flows</small>

              <strong>
                {formatNumber(result.benign_flows)}
              </strong>
            </div>

            <div>
              <small>Attack classification rate</small>

              <strong>
                {Number(result.detection_rate ?? 0).toFixed(1)}%
              </strong>
            </div>

          </div>

          {/* ANALYSIS METADATA */}

          <p className="page-footnote">
            Analysis ID: {result.analysis_id ?? 'Not returned'}
            {' · '}
            Model: {usedModelLabel}
          </p>

          {/* OPTIONAL BACKEND NOTE */}

          {result.note && (
            <div className="notice-card">
              {result.note}
            </div>
          )}

          {/* CLASS DISTRIBUTION */}

          {distribution && (
            <div className="distribution-legend result-distribution">

              {Object.entries(distribution).map(([key, value]) => (
                <div
                  className="distribution-row"
                  key={key}
                >

                  <span>{key}</span>

                  <strong>
                    {typeof value === 'number'
                      ? formatNumber(value)
                      : String(value)}
                  </strong>

                </div>
              ))}

            </div>
          )}

          {/* PREDICTION PREVIEW */}

          {predictionRows.length > 0 && (
            <div className="table-scroll">

              <h3 className="result-table-title">
                Prediction preview (first {predictionRows.length} rows)
              </h3>

              <table className="data-table">

                <thead>
                  <tr>
                    <th>ROW</th>
                    <th>PREDICTION</th>
                    <th>CONFIDENCE</th>
                  </tr>
                </thead>

                <tbody>

                  {predictionRows.map((row, index) => {

                    const prediction =
                      typeof row === 'object' && row !== null
                        ? (
                            row.prediction ??
                            row.label ??
                            row.predicted_class ??
                            JSON.stringify(row)
                          )
                        : row

                    const confidence =
                      typeof row === 'object' && row !== null
                        ? (
                            row.confidence ??
                            row.probability ??
                            result.confidence?.[index]
                          )
                        : result.confidence?.[index]

                    const confidenceLabel =
                      confidence == null
                        ? '—'
                        : Number.isFinite(Number(confidence))
                          ? Number(confidence).toFixed(4)
                          : String(confidence)

                    return (
                      <tr key={index}>

                        <td>{index + 1}</td>

                        <td>{String(prediction)}</td>

                        <td>{confidenceLabel}</td>

                      </tr>
                    )
                  })}

                </tbody>

              </table>

              <p className="page-footnote">
                Confidence scores are shown as returned by the model.
                They are not necessarily calibrated probabilities.
              </p>

            </div>
          )}

        </section>
      )}

    </>
  )
}

