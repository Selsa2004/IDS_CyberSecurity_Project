import axios from 'axios'

const api = axios.create({
  // In local development, Vite proxies /api to Django (avoids browser CORS issues).
  // Set VITE_API_URL to an absolute API URL only when deploying separately.
  baseURL: import.meta.env.VITE_API_URL || '/api',
  timeout: 120000,
})

export const getHealth = () => api.get('/health/')
export const getDashboard = () => api.get('/dashboard/')
export const getModels = () => api.get('/models/')
export const getAlerts = () => api.get('/alerts/')
export const getHistory = () => api.get('/history/')

export const predictTraffic = (file, model) => {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('model', model)
  // Axios/browser sets multipart Content-Type and its boundary automatically.
  return api.post('/predict/', formData)
}

export const getResponseData = (response) => response?.data ?? response

export const getList = (payload, possibleKeys = []) => {
  if (Array.isArray(payload)) return payload
  if (!payload || typeof payload !== 'object') return []

  for (const key of possibleKeys) {
    if (Array.isArray(payload[key])) return payload[key]
  }
  if (Array.isArray(payload.results)) return payload.results
  return []
}

export default api
