import { NavLink } from 'react-router-dom';

export default function Sidebar() {
  const cls = ({ isActive }) => `nav-item ${isActive ? 'active' : ''}`;
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-logo">🛡️</div>
        <div>
          <div className="brand-title">IoT IDS</div>
          <div className="brand-subtitle">Détection d'Intrusions</div>
        </div>
      </div>
      <nav className="sidebar-nav">
        <NavLink to="/" end className={cls}>
          <span>📊</span> Tableau de bord
        </NavLink>
        <NavLink to="/history" className={cls}>
          <span>🕘</span> Historique
        </NavLink>
      </nav>
      <div className="sidebar-footer">
        Master 1 SI<br />2026 – 2027
      </div>
    </aside>
  );
}
