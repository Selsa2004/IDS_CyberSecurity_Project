// ============================================================
// src/api.js — Client HTTP vers Django API
// ============================================================
import axios from 'axios';

const API_BASE = 'http://127.0.0.1:8000/api';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 60000, // 60s (premier appel charge CNN + LSTM)
  headers: { 'Content-Type': 'application/json' },
});

// --- GET /api/health/ ---
export const getHealth = () => api.get('/health/');

// --- GET /api/model-info/ ---
export const getModelInfo = () => api.get('/model-info/');

// --- POST /api/predict/ (UN flux) ---
export const predictSingle = (features, model = 'cnn') =>
  api.post('/predict/', { model, features });

// --- POST /api/predict-batch/ (CSV) ---
export const predictBatch = (file, model = 'cnn') => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('model', model);
  return api.post('/predict-batch/', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000,
  });
};
