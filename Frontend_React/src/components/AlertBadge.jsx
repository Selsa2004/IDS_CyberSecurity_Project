export default function AlertBadge({ isAttack }) {
  if (isAttack === null || isAttack === undefined) return null;
  return isAttack ? (
    <span className="badge badge-danger">⚠️ Attack</span>
  ) : (
    <span className="badge badge-success">✅ Benign</span>
  );
}
