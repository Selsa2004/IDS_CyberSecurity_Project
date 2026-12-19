import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'

export default function AttackDistribution({ benign = 0, attacks = 0, loading = false }) {
  const data = [
    { name: 'Benign', value: Number(benign), color: '#00d68f' },
    { name: 'Attack', value: Number(attacks), color: '#ff5575' },
  ]
  const total = data.reduce((sum, item) => sum + item.value, 0)

  return <div className="distribution-content">
    <div className="donut-wrap">
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie data={data} dataKey="value" innerRadius="66%" outerRadius="90%" paddingAngle={3} stroke="none">
            {data.map(item => <Cell key={item.name} fill={item.color}/>)}
          </Pie>
          <Tooltip contentStyle={{ background: '#111b2e', border: '1px solid #263650', borderRadius: 10 }}/>
        </PieChart>
      </ResponsiveContainer>
      <div className="donut-center"><strong>{loading ? '—' : total.toLocaleString()}</strong><small>Total flows</small></div>
    </div>
    <div className="distribution-legend">
      {data.map(item => <div className="distribution-row" key={item.name}>
        <span><i style={{ background: item.color }}/>{item.name}</span>
        <strong>{total ? `${((item.value / total) * 100).toFixed(1)}%` : '0.0%'}</strong>
      </div>)}
    </div>
    {!total && !loading && <p className="sample-note">No analyzed flows have been recorded yet.</p>}
  </div>
}
