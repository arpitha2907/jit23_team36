import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.db.database import Base


class UserRole(str, enum.Enum):
    uploader = "uploader"
    reviewer = "reviewer"
    admin = "admin"


class DocumentStatus(str, enum.Enum):
    processing = "processing"
    needs_review = "needs_review"  # waiting for a reviewer
    pending_approval = "pending_approval"  # reviewer finished, waiting for an admin
    changes_requested = "changes_requested"  # admin sent it back to the reviewer
    approved = "approved"  # signed off by an admin; read-only from here on
    failed = "failed"


class AuditAction(str, enum.Enum):
    upload = "upload"
    process = "process"
    edit = "edit"  # reviewer corrected a word
    reject = "reject"  # reviewer kept the OCR text as it was
    submit = "submit"  # reviewer sent the document for approval
    request_changes = "request_changes"  # admin returned it
    approve = "approve"  # admin signed the document off


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(Enum(UserRole), default=UserRole.uploader, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    doc_type = Column(String, nullable=True)  # aadhaar, passport, marksheet, generic
    ocr_languages = Column(String, nullable=False, default="eng")
    original_filename = Column(String, nullable=False)
    encrypted_image_path = Column(String, nullable=False)
    raw_ocr_text = Column(Text, nullable=True)
    corrected_text = Column(Text, nullable=True)
    status = Column(Enum(DocumentStatus), default=DocumentStatus.processing, nullable=False)
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)
    # Rotation applied before OCR; word boxes are relative to the rotated page.
    deskew_angle = Column(Float, nullable=True)

    # Approval workflow (see services/review_workflow.py).
    submitted_by_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)
    submitted_at = Column(DateTime, nullable=True)
    review_note = Column(Text, nullable=True)  # reviewer -> admin
    decided_by_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)
    decided_at = Column(DateTime, nullable=True)
    admin_comment = Column(Text, nullable=True)  # admin -> reviewer

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    owner = relationship("User", foreign_keys=[owner_id])
    submitted_by = relationship("User", foreign_keys=[submitted_by_id])
    decided_by = relationship("User", foreign_keys=[decided_by_id])
    fields = relationship(
        "DocumentField",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentField.start_offset",
    )
    audit_logs = relationship(
        "AuditLog",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="AuditLog.timestamp",
    )


class DocumentField(Base):
    """One OCR'd token/field and the multi-layer error-detection signals for it."""

    __tablename__ = "document_fields"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"), nullable=False)
    token = Column(String, nullable=False)
    start_offset = Column(Integer, nullable=False)  # word index within the document
    end_offset = Column(Integer, nullable=False)
    line_index = Column(Integer, nullable=True)  # text line, to keep line breaks
    ocr_confidence = Column(Float, nullable=True)
    rule_flag = Column(Boolean, default=False)
    nlp_flag = Column(Boolean, default=False)
    ml_score = Column(Float, nullable=True)  # raw contextual surprisal
    fused_error_score = Column(Float, nullable=True)  # 0-1 fused probability
    suggestions = Column(Text, nullable=True)  # JSON-encoded list of candidate corrections
    accepted_correction = Column(String, nullable=True)
    reviewed = Column(Boolean, default=False)
    reviewed_by_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    # Original bounding box from Tesseract -- kept so the document can later
    # be re-rendered with corrected text in the same layout as the input.
    left = Column(Integer, nullable=True)
    top = Column(Integer, nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)

    # Field-label vs value structure (see services/field_extraction.py).
    field_label = Column(String, nullable=True)  # e.g. "Date of Birth", if this is a value
    is_label_token = Column(Boolean, default=False)  # True if this token IS a label word

    document = relationship("Document", back_populates="fields")
    reviewed_by = relationship("User")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"), nullable=False)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)
    action = Column(Enum(AuditAction), nullable=False)
    detail = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="audit_logs")
    user = relationship("User")
