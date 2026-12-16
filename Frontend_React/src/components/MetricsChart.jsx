import {
  BarChart, Bar, XAxis, YAxis, Tooltip, Legend,
  ResponsiveContainer, CartesianGrid,
} from 'recharts';

export default function MetricsChart({ metrics }) {
  if (!metrics) return null;

  const data = [
    { name: 'Accuracy',  CNN: metrics.cnn.accuracy,  LSTM: metrics.lstm.accuracy,  DT: metrics.dt.multiclass_34.accuracy },
    { name: 'Precision', CNN: metrics.cnn.precision, LSTM: metrics.lstm.precision, DT: metrics.dt.multiclass_34.precision },
    { name: 'Recall',    CNN: metrics.cnn.recall,    LSTM: metrics.lstm.recall,    DT: metrics.dt.multiclass_34.recall },
    { name: 'F1-Score',  CNN: metrics.cnn.f1_score,  LSTM: metrics.lstm.f1_score,  DT: metrics.dt.multiclass_34.f1_score },
  ];

  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
        <XAxis dataKey="name" />
        <YAxis domain={[0, 1]} />
        <Tooltip formatter={(v) => typeof v === 'number' ? v.toFixed(4) : v} />
        <Legend />
        <Bar dataKey="CNN"  fill="#3b82f6" radius={[4, 4, 0, 0]} />
        <Bar dataKey="LSTM" fill="#f97316" radius={[4, 4, 0, 0]} />
        <Bar dataKey="DT"   fill="#10b981" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
