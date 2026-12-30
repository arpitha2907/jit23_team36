// Labels shared by every page that shows workflow state.
export const STATUS = {
  processing: { label: 'Processing', badge: '' },
  needs_review: { label: 'Needs review', badge: 'badge--flag' },
  pending_approval: { label: 'Waiting for approval', badge: 'badge--brand' },
  changes_requested: { label: 'Changes requested', badge: 'badge--flag' },
  approved: { label: 'Approved', badge: 'badge--ok' },
  failed: { label: 'Failed', badge: 'badge--flag' },
}

export const AUDIT_ACTIONS = {
  upload: 'Uploaded',
  process: 'Processed',
  ai_read: 'Sent for reading',
  edit: 'Corrected',
  reject: 'Kept original',
  submit: 'Sent for approval',
  request_changes: 'Changes requested',
  approve: 'Approved',
}

// The backend stores naive UTC with no offset; without the "Z" browsers
// would read it as local time and show it hours off.
export function formatTime(value) {
  if (!value) return '—'
  const utc = /[Zz]|[+-]\d\d:?\d\d$/.test(value) ? value : value + 'Z'
  return new Date(utc).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
}
