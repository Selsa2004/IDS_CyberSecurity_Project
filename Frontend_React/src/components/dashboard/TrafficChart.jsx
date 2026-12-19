import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function TrafficChart({ benign = 0, attacks = 0, loading = false }) {
  const data = [
    { category: 'Benign', flows: Number(benign) },
    { category: 'Attack', flows: Number(attacks) },
  ]

  return <div className="chart-wrap">
    <div className="chart-legend">
      <span><i className="legend-dot cyan"/>Benign flows</span>
      <span><i className="legend-dot red"/>Attack flows</span>
      <small>{loading ? 'Loading…' : 'All stored analyses'}</small>
    </div>
    <div className="chart-area">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 12, right: 8, left: -18, bottom: 0 }}>
          <CartesianGrid stroke="#1d2a40" strokeDasharray="3 5" vertical={false}/>
          <XAxis dataKey="category" tick={{ fill: '#72819a', fontSize: 11 }} axisLine={false} tickLine={false}/>
          <YAxis allowDecimals={false} tick={{ fill: '#72819a', fontSize: 11 }} axisLine={false} tickLine={false}/>
          <Tooltip contentStyle={{ background: '#111b2e', border: '1px solid #263650', borderRadius: 10, color: '#e6edf7' }}/>
          <Bar dataKey="flows" radius={[5, 5, 0, 0]} fill="#00d4ff"/>
        </BarChart>
      </ResponsiveContainer>
    </div>
  </div>
}
