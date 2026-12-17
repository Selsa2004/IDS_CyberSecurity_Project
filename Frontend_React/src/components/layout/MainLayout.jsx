import { Outlet } from 'react-router-dom'
import Sidebar from './Sidebar'
import Navbar from './Navbar'
export default function MainLayout() {
  return <div className="app-shell"><Sidebar /><main className="main-area"><Navbar /><div className="page-container"><Outlet /></div><footer className="footer">SENTINEL IDS <span>•</span> IoT Network Intrusion Detection <span className="footer-right">Academic Research Project</span></footer></main></div>
}
