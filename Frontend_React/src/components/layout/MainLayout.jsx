import { useCallback, useEffect, useState } from 'react'
import { Outlet } from 'react-router-dom'
import Sidebar from './Sidebar'
import Navbar from './Navbar'
import Footer from './Footer'
import { getHealth } from '../../services/api'

export default function MainLayout() {
  const [apiState, setApiState] = useState('checking')
  const [lastChecked, setLastChecked] = useState(null)

  const checkApi = useCallback(async () => {
    setApiState('checking')
    try {
      await getHealth()
      setApiState('online')
    } catch {
      setApiState('offline')
    } finally {
      setLastChecked(new Date())
    }
  }, [])

  useEffect(() => {
    checkApi()
    const intervalId = window.setInterval(checkApi, 30000)
    return () => window.clearInterval(intervalId)
  }, [checkApi])

  return (
    <div className="app-shell" id="page-top">
      <Sidebar apiState={apiState} />
      <main className="main-area">
        <Navbar apiState={apiState} onCheckApi={checkApi} />
        <div className="page-container"><Outlet /></div>
        <Footer apiState={apiState} lastChecked={lastChecked} onCheckApi={checkApi} />
      </main>
    </div>
  )
}
