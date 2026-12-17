import axios from 'axios'
const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api', timeout: 30000 })
export const getHealth = () => api.get('/health/')
export const getDashboard = () => api.get('/dashboard/')
export const getModels = () => api.get('/models/')
export const getAlerts = () => api.get('/alerts/')
export const getHistory = () => api.get('/history/')
export const predictTraffic = (file, model) => { const form = new FormData(); form.append('file', file); form.append('model', model); return api.post('/predict/', form, { headers: { 'Content-Type': 'multipart/form-data' } }) }
export default api
