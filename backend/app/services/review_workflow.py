"""The review and approval workflow: who may do what to a document, when.

    needs_review ──submit──> pending_approval ──approve──> approved
                                 │      ▲
                    request changes     submit
                                 ▼      │
                            changes_requested

An editor corrects and submits their own document; an approver checks the
changes and either approves it or sends it back with a comment. Nobody approves
a document they uploaded or worked on, and an approved one can't be changed.
"""
from datetime import datetime

from sqlalchemy.orm import Session

from app.db import models
from app.services import fusion
from app.services.pipeline import join_lines

Status = models.DocumentStatus
Role = models.UserRole

_REVIEWABLE = {Status.needs_review, Status.changes_requested}


class WorkflowError(Exception):
    """The action isn't possible in the document's current state."""


class NotAllowed(Exception):
    """This user may not take the action."""


def is_flagged(field: models.DocumentField) -> bool:
    return (field.fused_error_score or 0.0) >= fusion.REVIEW_THRESHOLD


def is_removed(field: models.DocumentField) -> bool:
    """Saved as an empty correction; None means there is no correction."""
    return field.accepted_correction == ""


# "approve" is here because the first release logged each accepted word as one.
# (A real approval ends the workflow, so it can't block a later decision.)
_REVIEW_WORK = {
    models.AuditAction.edit,
    models.AuditAction.reject,
    models.AuditAction.submit,
    models.AuditAction.approve,
}


def _worked_on(doc: models.Document, user: models.User) -> bool:
    """Judged from the audit trail, which remembers everyone who made a
    decision; the fields only know who touched them last."""
    return doc.owner_id == user.id or any(
        a.user_id == user.id and a.action in _REVIEW_WORK for a in doc.audit_logs
    )


def allowed_actions(doc: models.Document, user: models.User) -> list[str]:
    if (
        user.role == Role.editor
        and doc.owner_id == user.id
        and doc.status in _REVIEWABLE
    ):
        return ["correct", "submit"]
    if (
        user.role == Role.approver
        and doc.status == Status.pending_approval
        and not _worked_on(doc, user)
    ):
        return ["approve", "request_changes"]
    return []


def require(doc: models.Document, user: models.User, action: str) -> None:
    if action in allowed_actions(doc, user):
        return
    needed = Role.editor if action in {"correct", "submit"} else Role.approver
    if user.role != needed:
        raise NotAllowed(f"Only an {needed.value} can do this")
    if needed == Role.approver and doc.status == Status.pending_approval:
        raise NotAllowed(
            "You uploaded or worked on this document, so another approver must decide"
        )
    raise WorkflowError(
        f"Not possible while the document is '{doc.status.value.replace('_', ' ')}'"
    )


def _log(db: Session, doc, user, action, detail) -> None:
    db.add(
        models.AuditLog(
            document_id=doc.id, user_id=user.id, action=action, detail=detail
        )
    )


def build_corrected_text(doc: models.Document) -> str:
    """Always built from every saved decision, so a later save can't drop
    corrections made in an earlier one."""
    fields = sorted(
        (f for f in doc.fields if not is_removed(f)), key=lambda f: f.start_offset
    )
    return join_lines(
        [f.accepted_correction or f.token for f in fields],
        [f.line_index for f in fields],
    )


def apply_corrections(db: Session, doc, user, decisions) -> None:
    require(doc, user, "correct")
    fields = {f.id: f for f in doc.fields}
    unknown = [str(d.field_id) for d in decisions if d.field_id not in fields]
    if unknown:
        raise ValueError(f"Fields not in this document: {', '.join(unknown)}")

    for decision in decisions:
        field = fields[decision.field_id]
        if decision.remove:
            correction = ""
        else:
            correction = decision.corrected_value if decision.accept else None
        if correction == field.token:
            correction = None  # "corrected" to the same text: kept as it was
        if field.reviewed and field.accepted_correction == correction:
            continue
        before = field.accepted_correction or field.token
        field.accepted_correction = correction
        field.reviewed = True
        field.reviewed_by_id = user.id
        field.reviewed_at = datetime.utcnow()
        if correction is None:
            _log(db, doc, user, models.AuditAction.reject, f'Kept "{field.token}"')
        elif correction == "":
            _log(db, doc, user, models.AuditAction.edit, f'Removed "{before}"')
        else:
            _log(db, doc, user, models.AuditAction.edit, f'"{before}" → "{correction}"')
    doc.corrected_text = build_corrected_text(doc)


def replace_words(db: Session, doc, user, reading: dict, make_field) -> None:
    """Swap in a new reading of the page. Earlier corrections belonged to the
    old words, so they go; the audit trail still lists them."""
    require(doc, user, "correct")
    doc.fields = [make_field(f) for f in reading["fields"]]
    doc.raw_ocr_text = reading["raw_text"]
    doc.corrected_text = None
    doc.read_by_ai = True
    flagged = sum(is_flagged(f) for f in doc.fields)
    _log(db, doc, user, models.AuditAction.process,
         f"Handwriting read: {len(doc.fields)} words, {flagged} flagged")


def submit(db: Session, doc, user, note: str | None) -> None:
    require(doc, user, "submit")
    unchecked = sum(is_flagged(f) and not f.reviewed for f in doc.fields)
    if unchecked and not any(f.reviewed for f in doc.fields):
        raise WorkflowError("Check at least one flagged word before sending this for approval")
    if doc.submitted_by_id != user.id:
        # The last decision answered someone else's submission, so its comment
        # may not be for this person. The audit trail keeps it.
        doc.decided_by_id = doc.decided_at = doc.approver_comment = None
    doc.status = Status.pending_approval
    doc.submitted_by_id = user.id
    doc.submitted_at = datetime.utcnow()
    doc.review_note = (note or "").strip() or None
    doc.corrected_text = build_corrected_text(doc)
    removed = sum(is_removed(f) for f in doc.fields)
    changed = sum(f.accepted_correction is not None for f in doc.fields) - removed
    detail = f"Sent for approval with {changed} correction{'s' if changed != 1 else ''}"
    if removed:
        detail += f", {removed} word{'s' if removed != 1 else ''} removed"
    if unchecked:
        detail += f", {unchecked} flagged word{'s' if unchecked != 1 else ''} not checked"
    if doc.review_note:
        detail += f": {doc.review_note}"
    _log(db, doc, user, models.AuditAction.submit, detail)


def _decide(doc, user, status: Status, comment: str | None) -> None:
    doc.status = status
    doc.decided_by_id = user.id
    doc.decided_at = datetime.utcnow()
    doc.approver_comment = comment


def approve(db: Session, doc, user, comment: str | None) -> None:
    require(doc, user, "approve")
    comment = (comment or "").strip() or None
    _decide(doc, user, Status.approved, comment)
    _log(db, doc, user, models.AuditAction.approve,
         "Approved" + (f": {comment}" if comment else ""))


def request_changes(db: Session, doc, user, comment: str) -> None:
    require(doc, user, "request_changes")
    _decide(doc, user, Status.changes_requested, comment)
    _log(db, doc, user, models.AuditAction.request_changes, comment)
