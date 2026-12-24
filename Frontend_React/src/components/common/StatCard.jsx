export default function StatCard({ label, value, icon: Icon, accent, footnote }) {
  return (
    <article className="stat-card">
      <div className="stat-top">
        <span>{label}</span>
        <div className={`stat-icon ${accent}`}><Icon size={18}/></div>
      </div>
      <div className="stat-value">{value}</div>
      {footnote && <div className="stat-bottom"><span>{footnote}</span></div>}
    </article>
  )
}
