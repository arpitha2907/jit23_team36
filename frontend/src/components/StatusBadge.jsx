import { STATUS } from '../workflow'

export default function StatusBadge({ status }) {
  const { label, badge } = STATUS[status] ?? { label: status, badge: '' }
  return <span className={`badge ${badge}`}>{label}</span>
}
