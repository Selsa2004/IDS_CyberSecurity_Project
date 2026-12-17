import { Navigate, Route, Routes } from 'react-router-dom'
import MainLayout from './components/layout/MainLayout'
import Dashboard from './pages/Dashboard'
import Detection from './pages/Detection'
import Models from './pages/Models'
import Alerts from './pages/Alerts'
import History from './pages/History'
import Settings from './pages/Settings'

export default function App() {
  return <Routes><Route element={<MainLayout />}>
    <Route index element={<Dashboard />} />
    <Route path="detection" element={<Detection />} />
    <Route path="models" element={<Models />} />
    <Route path="alerts" element={<Alerts />} />
    <Route path="history" element={<History />} />
    <Route path="settings" element={<Settings />} />
    <Route path="*" element={<Navigate to="/" replace />} />
  </Route></Routes>
}
