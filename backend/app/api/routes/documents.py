import json
import logging
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import case, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, joinedload

from app import schemas
from app.api.deps import get_current_user, require_document_access, require_role
from app.core.config import settings
from app.db import models
from app.db.database import SessionLocal, get_db
from app.services import (
    document_context,
    fusion,
    handwriting,
    languages,
    ocr_service,
    pipeline,
    preprocessing,
    recovery,
    render_preview,
    review_workflow,
    storage,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

# Magic-byte signatures for the image formats this app actually processes.
_IMAGE_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",  # JPEG
    b"BM",  # BMP
    b"II*\x00",  # TIFF (little-endian)
    b"MM\x00*",  # TIFF (big-endian)
)


# Each document needs over 1 GB while its words are scored, so a burst of
# uploads waits its turn instead of running the server out of memory. These
# threads are separate from the ones that answer requests.
_PROCESSING = ThreadPoolExecutor(max_workers=2, thread_name_prefix="processing")
# So one account can't fill the queue for everyone else.
_MAX_UNFINISHED_PER_USER = 10
_FAILURE_RETRY_SECONDS = (5, 15, 40)
_AI_READ_LOCK = 710_001  # arbitrary; identifies the lock in PostgreSQL


def _looks_like_image(raw_bytes: bytes) -> bool:
    return any(raw_bytes.startswith(sig) for sig in _IMAGE_SIGNATURES)


def _download_stem(filename: str | None) -> str:
    stem = os.path.splitext(os.path.basename(filename or "document"))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem or "document"


def _field(f: dict) -> models.DocumentField:
    return models.DocumentField(
        token=f["token"],
        start_offset=f["index"],
        end_offset=f["index"],
        line_index=f["line_index"],
        ocr_confidence=f["ocr_confidence"],
        rule_flag=f["rule_flag"],
        nlp_flag=f["nlp_flag"],
        ml_score=f["ml_surprisal"],
        fused_error_score=f["fused_error_score"],
        suggestions=json.dumps(f["suggestions"]),
        left=f["left"],
        top=f["top"],
        width=f["width"],
        height=f["height"],
        field_label=f["field_label"],
        is_label_token=f["is_label_token"],
    )


def _store_result(db: Session, document_id: uuid.UUID, result: dict | None, detail: str) -> None:
    """Save a finished pipeline run; result is None if it failed."""
    doc = (
        db.query(models.Document)
        .filter(
            models.Document.id == document_id,
            models.Document.status == models.DocumentStatus.processing,
        )
        .with_for_update()
        .first()
    )
    if doc is None:  # already marked failed, so its result is no longer wanted
        return
    if result is None:
        doc.status = models.DocumentStatus.failed
    else:
        doc.raw_ocr_text = result["raw_text"]
        doc.status = models.DocumentStatus.needs_review
        doc.image_width = result["image_width"]
        doc.image_height = result["image_height"]
        doc.page_matrix = json.dumps(result["page_matrix"])
        doc.cropped = result["cropped"]
        doc.fields = [_field(f) for f in result["fields"]]
    db.add(
        models.AuditLog(
            document_id=doc.id,
            user_id=doc.owner_id,
            action=models.AuditAction.process,
            detail=detail,
        )
    )
    db.commit()


def _store_failure(document_id: uuid.UUID, detail: str) -> None:
    """Retried because the database may be what failed, and the document would
    show as processing until the next restart."""
    for delay in (*_FAILURE_RETRY_SECONDS, None):
        try:
            with SessionLocal() as db:
                _store_result(db, document_id, None, detail)
            return
        except OperationalError:
            if delay is None:
                raise
            time.sleep(delay)


def _run_pipeline_and_store(
    document_id: uuid.UUID,
    image_path: str,
    doc_type: str,
    ocr_languages: str,
) -> None:
    """Runs on a processing worker. The database is only used once the slow
    part is over, so documents being read don't hold connections."""
    try:
        try:
            result = pipeline.process_document(
                image_path, doc_type=doc_type, ocr_languages=ocr_languages
            )
            with SessionLocal() as db:
                _store_result(db, document_id, result, "Automated pipeline completed")
        except Exception as exc:  # noqa: BLE001 - surface any pipeline failure to the audit log
            # Only the error type: messages can quote text from the document.
            error = type(exc).__name__
            logger.error("Processing document %s failed: %s", document_id, error)
            _store_failure(document_id, f"Pipeline failed ({error})")
    except Exception as exc:  # noqa: BLE001 - nothing reads the worker's outcome
        logger.error("Could not record document %s: %s", document_id, type(exc).__name__)
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


@router.post("/upload", response_model=schemas.DocumentOut)
def upload_document(
    file: UploadFile = File(...),
    doc_type: schemas.DocumentType = Form(schemas.DocumentType.generic),
    ocr_languages: str = Form(settings.ocr_languages),
    db: Session = Depends(get_db),
    user: models.User = Depends(require_role(models.UserRole.editor)),
):
    doc_id = uuid.uuid4()
    raw_bytes = file.file.read(settings.max_upload_size_bytes + 1)
    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_size_mb}MB upload limit",
        )
    if not _looks_like_image(raw_bytes):
        raise HTTPException(status_code=400, detail="File is not a recognized image format")
    try:
        preprocessing.check_dimensions(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        normalized_languages = languages.tesseract_language(ocr_languages)
        ocr_service.validate_languages(normalized_languages)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Locking the user's row until the commit below makes simultaneous uploads
    # take turns here, so they can't all pass the check together.
    db.query(models.User.id).filter(models.User.id == user.id).with_for_update(
        key_share=True
    ).one()
    unfinished = (
        db.query(models.Document)
        .filter(
            models.Document.owner_id == user.id,
            models.Document.status == models.DocumentStatus.processing,
        )
        .count()
    )
    if unfinished >= _MAX_UNFINISHED_PER_USER:
        raise HTTPException(
            status_code=429,
            detail=f"{unfinished} of your documents are still processing. "
            "Wait for one to finish, then upload again.",
        )
    os.makedirs(settings.upload_dir, exist_ok=True)
    encrypted_path = os.path.join(settings.upload_dir, f"{doc_id}.enc")
    storage.save_encrypted_file(raw_bytes, encrypted_path)

    # OpenCV/Tesseract need a real file path; stage a plaintext temp copy
    # that the processing worker deletes immediately afterward. The
    # permanent artifact on disk (encrypted_path) is always encrypted.
    # Named purely from the server-generated doc_id -- never the
    # client-supplied filename -- to rule out path traversal.
    temp_path = recovery.temp_path(doc_id)
    with open(temp_path, "wb") as f:
        f.write(raw_bytes)

    doc = models.Document(
        id=doc_id,
        owner_id=user.id,
        doc_type=document_context.normalize_document_type(doc_type.value),
        ocr_languages=normalized_languages,
        original_filename=file.filename or "document",
        encrypted_image_path=encrypted_path,
        status=models.DocumentStatus.processing,
    )
    db.add(doc)
    db.add(
        models.AuditLog(
            document_id=doc.id,
            user_id=user.id,
            action=models.AuditAction.upload,
            detail=file.filename,
        )
    )
    db.commit()
    db.refresh(doc)

    _PROCESSING.submit(
        _run_pipeline_and_store,
        doc_id,
        temp_path,
        document_context.normalize_document_type(doc_type.value),
        normalized_languages,
    )
    return doc


@router.get("", response_model=list[schemas.DocumentSummary])
def list_documents(
    status: models.DocumentStatus | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    """Editors see their own documents; approvers see all."""
    field = models.DocumentField
    counts = (
        db.query(
            field.document_id,
            func.sum(
                case((field.fused_error_score >= fusion.REVIEW_THRESHOLD, 1), else_=0)
            ).label("flagged"),
            func.count(field.accepted_correction).label("corrected"),
        )
        .group_by(field.document_id)
        .subquery()
    )
    query = (
        db.query(models.Document, counts.c.flagged, counts.c.corrected)
        .outerjoin(counts, counts.c.document_id == models.Document.id)
        .options(
            joinedload(models.Document.owner), joinedload(models.Document.submitted_by)
        )
    )
    if user.role == models.UserRole.editor:
        query = query.filter(models.Document.owner_id == user.id)
    if status is not None:
        query = query.filter(models.Document.status == status)
    rows = (
        query.order_by(models.Document.created_at.desc(), models.Document.id)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        schemas.DocumentSummary(
            id=doc.id,
            original_filename=doc.original_filename,
            doc_type=doc.doc_type or "generic",
            ocr_languages=doc.ocr_languages,
            status=doc.status,
            owner_email=doc.owner.email,
            submitted_by_email=_identity(doc.submitted_by, user),
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            flagged_count=flagged or 0,
            corrected_count=corrected or 0,
        )
        for doc, flagged, corrected in rows
    ]


def _email(user: models.User | None) -> str | None:
    return user.email if user else None


def _identity(user: models.User | None, viewer: models.User) -> str | None:
    """Anyone can register as an editor, so they see that "Approver" handled
    their document, but not whose account that is."""
    if user is None or user.id == viewer.id or viewer.role == models.UserRole.approver:
        return _email(user)
    return user.role.value.capitalize()


@router.get("/{document_id}/status")
def get_status(doc: models.Document = Depends(require_document_access())):
    return {"status": doc.status}


@router.get("/{document_id}/result", response_model=schemas.DocumentResult)
def get_result(
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    return _result(doc, user)


def _notes_visible(submitter_id: uuid.UUID | None, viewer: models.User) -> bool:
    """Editors now submit their own documents, so the notes are a conversation
    with them. In earlier versions other staff submitted a document, and those
    notes were never meant for its owner."""
    return viewer.role == models.UserRole.approver or submitter_id == viewer.id


# Average OCR confidence below which the page as a whole is doubtful. Every
# printed sample in ml/benchmark averages above 80; handwriting is far lower.
_LOW_CONFIDENCE = 70


def _low_confidence(doc: models.Document) -> bool:
    if doc.read_by_ai or doc.raw_ocr_text is None:
        return False
    known = [f.ocr_confidence for f in doc.fields if f.ocr_confidence is not None]
    return not known or sum(known) / len(known) < _LOW_CONFIDENCE


def _result(doc: models.Document, user: models.User) -> dict:
    notes_visible = _notes_visible(doc.submitted_by_id, user)
    allowed = review_workflow.allowed_actions(doc, user)
    fields = [
        {
            "id": str(f.id),
            "token": f.token,
            "ocr_confidence": f.ocr_confidence,
            "rule_flag": f.rule_flag,
            "nlp_flag": f.nlp_flag,
            "ml_score": f.ml_score,
            "fused_error_score": f.fused_error_score,
            "flagged": review_workflow.is_flagged(f),
            "suggestions": json.loads(f.suggestions) if f.suggestions else [],
            "accepted_correction": f.accepted_correction or None,
            "removed": review_workflow.is_removed(f),
            "reviewed": f.reviewed,
            "reviewed_by_email": _identity(f.reviewed_by, user),
            "left": f.left,
            "top": f.top,
            "width": f.width,
            "height": f.height,
            "field_label": f.field_label,
            "is_label_token": f.is_label_token,
        }
        for f in doc.fields
    ]
    return {
        "id": str(doc.id),
        "doc_type": doc.doc_type or "generic",
        "ocr_languages": doc.ocr_languages or "eng",
        "status": doc.status,
        "original_filename": doc.original_filename,
        "owner_email": doc.owner.email,
        "submitted_by_email": _identity(doc.submitted_by, user),
        "submitted_at": doc.submitted_at,
        "review_note": doc.review_note if notes_visible else None,
        "decided_by_email": _identity(doc.decided_by, user),
        "decided_at": doc.decided_at,
        "approver_comment": doc.approver_comment if notes_visible else None,
        "allowed_actions": allowed,
        "raw_text": doc.raw_ocr_text,
        "corrected_text": doc.corrected_text,
        "image_width": doc.image_width,
        "image_height": doc.image_height,
        "cropped": bool(doc.cropped),
        "read_by_ai": bool(doc.read_by_ai),
        "low_confidence": _low_confidence(doc),
        "can_read_with_ai": "correct" in allowed and handwriting.is_enabled(),
        "fields": fields,
    }


def _render(doc: models.Document, corrected: bool = True) -> bytes:
    """The straightened scan, with corrections drawn at each corrected word's
    position -- everything else is left as the real scanned pixels. That
    includes words removed from the text: what OCR misread there is often part
    of a photo or stamp, and erasing it would alter the document."""
    if not doc.image_width or not doc.image_height:
        raise HTTPException(
            status_code=409, detail="Document hasn't finished processing yet"
        )
    size = (doc.image_width, doc.image_height)
    if doc.page_matrix:
        matrix = json.loads(doc.page_matrix)
    else:
        matrix = preprocessing.rotation_matrix(*size, doc.deskew_angle or 0.0)
    try:
        base_image_bytes = preprocessing.straighten_original(
            storage.load_decrypted_file(doc.encrypted_image_path), matrix, size
        )
    except Exception:
        # Corrections on a blank page would look like the real document.
        logger.exception("Could not load the stored scan for document %s", doc.id)
        raise HTTPException(
            status_code=500, detail="The stored scan could not be opened"
        ) from None

    # Sides where a "label:value" word was split in two share an exact edge.
    placed = [f for f in doc.fields if f.left is not None]
    starts = {(f.left, f.top, f.height) for f in placed}
    ends = {(f.left + f.width, f.top, f.height) for f in placed}
    words = [
        {
            "text": f.accepted_correction,
            "old_text": f.token,
            "left": f.left,
            "top": f.top,
            "width": f.width,
            "height": f.height,
            "is_label_token": f.is_label_token,
            "conf": f.ocr_confidence,
            "glued_left": (f.left, f.top, f.height) in ends,
            "glued_right": (f.left + f.width, f.top, f.height) in starts,
        }
        for f in placed
        if corrected and f.accepted_correction
    ]
    return render_preview.render_layout_image(
        doc.image_width, doc.image_height, words, base_image_bytes=base_image_bytes
    )


def _download_headers(doc: models.Document, extension: str) -> dict:
    # Only an approved document may look like a final one.
    approved = doc.status == models.DocumentStatus.approved
    suffix = "approved" if approved else "DRAFT"
    filename = f"{_download_stem(doc.original_filename)}-{suffix}.{extension}"
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


@router.get("/{document_id}/preview-image")
def get_preview_image(
    corrected: bool = True,
    doc: models.Document = Depends(require_document_access()),
):
    """The document with corrections, or as scanned with corrected=false."""
    return Response(content=_render(doc, corrected), media_type="image/png")


@router.get("/{document_id}/original-image")
def get_original_image(
    doc: models.Document = Depends(require_document_access()),
):
    """The whole photo as uploaded, to check that cropping lost nothing."""
    image = preprocessing.straighten_original(
        storage.load_decrypted_file(doc.encrypted_image_path), None, (0, 0)
    )
    return Response(content=image, media_type="image/png")


@router.get("/{document_id}/download/image")
def download_preview_image(
    doc: models.Document = Depends(require_document_access()),
):
    """Download the corrected document as a layout-preserving PNG."""
    if doc.read_by_ai:
        # Without word positions the corrections can't be drawn, and the plain
        # scan must not pass for the corrected document.
        raise HTTPException(
            status_code=409, detail="A handwritten page can only be downloaded as text"
        )
    return Response(
        content=_render(doc),
        media_type="image/png",
        headers=_download_headers(doc, "png"),
    )


@router.get("/{document_id}/download/text")
def download_corrected_text(
    doc: models.Document = Depends(require_document_access()),
):
    """Download the reviewed text, falling back to raw OCR before review."""
    if doc.status == models.DocumentStatus.processing:
        raise HTTPException(
            status_code=409, detail="Document is still being processed"
        )
    text = doc.corrected_text if doc.corrected_text is not None else doc.raw_ocr_text or ""
    return Response(
        content=text,
        media_type="text/plain; charset=utf-8",
        headers=_download_headers(doc, "txt"),
    )


def _change(db: Session, doc: models.Document, user: models.User, action, *args) -> dict:
    """Run one workflow action and return the updated document."""
    # Lock the row and re-read it, so two people acting at once can't both
    # succeed on the state they each saw.
    db.refresh(doc, with_for_update=True)
    try:
        action(db, doc, user, *args)
    except review_workflow.NotAllowed as exc:
        db.rollback()
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except review_workflow.WorkflowError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    db.commit()
    return _result(doc, user)


@router.post("/{document_id}/read-with-ai", response_model=schemas.DocumentResult)
def read_with_ai(
    db: Session = Depends(get_db),
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    """Replace the words with an AI reading of the page. This sends the page
    image to OpenAI, so it only ever runs when the editor asks for it."""
    if not handwriting.is_enabled():
        raise HTTPException(status_code=409, detail="The handwriting reader is turned off")

    def record_request(db, doc, user):
        review_workflow.require(doc, user, "correct")
        db.add(
            models.AuditLog(
                document_id=doc.id,
                user_id=user.id,
                action=models.AuditAction.ai_read,
                detail="Page image sent to an outside online service for reading",
            )
        )

    # One request at a time gets past here, so none can slip over a limit.
    db.execute(select(func.pg_advisory_xact_lock(_AI_READ_LOCK)))
    recent = db.query(models.AuditLog).filter(
        models.AuditLog.action == models.AuditAction.ai_read,
        models.AuditLog.timestamp > datetime.utcnow() - timedelta(days=1),
    )
    limit = None
    if recent.filter(models.AuditLog.user_id == user.id).count() >= settings.handwriting_daily_limit:
        limit = f"You can read {settings.handwriting_daily_limit} handwritten pages per day"
    elif recent.count() >= settings.handwriting_daily_limit_total:
        limit = "The daily limit for handwritten pages has been reached; try again tomorrow"
    if limit:
        db.rollback()
        raise HTTPException(status_code=429, detail=limit)
    # Saved before sending, so the record exists even if the reading fails.
    # Committing also frees the row locks during the slow request.
    _change(db, doc, user, record_request)
    page = _render(doc, corrected=False)
    doc_type = doc.doc_type
    db.commit()
    try:
        reading = handwriting.read_page(page, doc_type)
    except handwriting.ReadingFailed as exc:
        logger.error("AI reading of document %s failed: %s", doc.id, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _change(db, doc, user, review_workflow.replace_words, reading, _field)


@router.post("/{document_id}/correct", response_model=schemas.DocumentResult)
def submit_corrections(
    payload: schemas.CorrectionSubmission,
    db: Session = Depends(get_db),
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    """Editor: save decisions. Can be repeated until submitted."""
    return _change(db, doc, user, review_workflow.apply_corrections, payload.decisions)


@router.post("/{document_id}/submit", response_model=schemas.DocumentResult)
def submit_for_approval(
    payload: schemas.SubmitForApproval,
    db: Session = Depends(get_db),
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    """Editor: hand the document to an approver."""
    return _change(db, doc, user, review_workflow.submit, payload.note)


@router.post("/{document_id}/approve", response_model=schemas.DocumentResult)
def approve_document(
    payload: schemas.ApprovalDecision,
    db: Session = Depends(get_db),
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    """Approver: sign the document off. It becomes read-only."""
    return _change(db, doc, user, review_workflow.approve, payload.comment)


@router.post("/{document_id}/request-changes", response_model=schemas.DocumentResult)
def request_document_changes(
    payload: schemas.ChangeRequest,
    db: Session = Depends(get_db),
    doc: models.Document = Depends(require_document_access()),
    user: models.User = Depends(get_current_user),
):
    """Approver: send the document back to the editor with a comment."""
    return _change(db, doc, user, review_workflow.request_changes, payload.comment)


@router.get("/{document_id}/audit")
def get_audit(
    doc: models.Document = Depends(require_document_access()),
    viewer: models.User = Depends(get_current_user),
):
    entries = []
    submitter_id = None
    for a in doc.audit_logs:
        if a.action == models.AuditAction.submit:
            submitter_id = a.user_id
        # These details quote the notes people write to each other.
        quotes_note = a.user_id != viewer.id and a.action in {
            models.AuditAction.submit,
            models.AuditAction.request_changes,
            models.AuditAction.approve,
        }
        entries.append(
            {
                "action": a.action,
                "detail": None
                if quotes_note and not _notes_visible(submitter_id, viewer)
                else a.detail,
                "timestamp": a.timestamp.isoformat(),
                "user_email": _identity(a.user, viewer),
            }
        )
    return entries
