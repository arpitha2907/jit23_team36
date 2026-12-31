import enum
import unicodedata
import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.db.models import DocumentStatus, UserRole


class UserCreate(BaseModel):
    email: str = Field(max_length=254, pattern=r"^\s*[^@\s]+@[^@\s]+\.[^@\s]+\s*$")
    password: str = Field(min_length=8)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("password")
    @classmethod
    def _fits_bcrypt(cls, value: str) -> str:
        # bcrypt silently ignores everything past 72 bytes.
        if len(value.encode()) > 72:
            raise ValueError("Password must be at most 72 bytes")
        return value


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    role: UserRole

    class Config:
        from_attributes = True


class UserRoleUpdate(BaseModel):
    role: UserRole


class Token(BaseModel):
    access_token: str
    token_type: str


class DocumentType(str, enum.Enum):
    generic = "generic"
    aadhaar = "aadhaar"
    pan = "pan"
    passport = "passport"
    marksheet = "marksheet"


class DocumentOut(BaseModel):
    id: uuid.UUID
    original_filename: str
    doc_type: DocumentType
    ocr_languages: str
    status: DocumentStatus

    class Config:
        from_attributes = True


class DocumentSummary(DocumentOut):
    """One row of a document list."""

    owner_email: str
    submitted_by_email: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    flagged_count: int
    corrected_count: int


class FieldResult(BaseModel):
    id: str
    token: str
    ocr_confidence: Optional[float] = None
    rule_flag: bool
    nlp_flag: bool
    ml_score: Optional[float] = None
    fused_error_score: Optional[float] = None
    flagged: bool
    suggestions: List[str] = []
    accepted_correction: Optional[str] = None
    removed: bool = False
    reviewed: bool
    reviewed_by_email: Optional[str] = None
    left: Optional[int] = None
    top: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    field_label: Optional[str] = None
    is_label_token: bool = False


class DocumentResult(BaseModel):
    id: str
    doc_type: DocumentType
    ocr_languages: str
    status: DocumentStatus
    original_filename: str
    owner_email: str
    submitted_by_email: Optional[str] = None
    submitted_at: Optional[datetime] = None
    review_note: Optional[str] = None
    decided_by_email: Optional[str] = None
    decided_at: Optional[datetime] = None
    approver_comment: Optional[str] = None
    # What the signed-in user may do to this document right now:
    # "correct", "submit", "approve", "request_changes".
    allowed_actions: List[str]
    raw_text: Optional[str] = None
    corrected_text: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    cropped: bool = False
    read_by_ai: bool = False
    # The OCR was unsure of the page as a whole, e.g. because it is handwritten.
    low_confidence: bool = False
    can_read_with_ai: bool = False
    fields: List[FieldResult]


# Characters that count as letters or symbols but print as nothing.
_BLANK_GLYPHS = "\u115f\u1160\u2800\u3164\uffa0"
# Real words, in any script, stack at most a few marks on one letter.
_MAX_STACKED_MARKS = 8


# Needed inside words in Indian scripts, Urdu and Persian. Other invisible
# characters can hide text or make it read in a different order.
_JOINERS = "\u200c\u200d"


def _is_hidden_control(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "C" and ch not in _JOINERS


def _is_visible(ch: str) -> bool:
    return unicodedata.category(ch)[0] not in "CZM" and ch not in _BLANK_GLYPHS


def _has_mark_pile(text: str) -> bool:
    run = 0
    for ch in text:
        if ch in _JOINERS:
            continue  # invisible, so marks on either side still pile up
        run = run + 1 if unicodedata.category(ch) in ("Mn", "Me") else 0
        if run > _MAX_STACKED_MARKS:
            return True
    return False


class CorrectionDecision(BaseModel):
    """accept=True replaces the word with corrected_value; accept=False
    confirms the OCR text is right as it is; remove=True leaves it out of the
    document text, for marks that were never words."""

    field_id: uuid.UUID
    accept: bool = False
    remove: bool = False
    corrected_value: Optional[str] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _accept_needs_value(self):
        if self.remove and (self.accept or self.corrected_value):
            raise ValueError("A removed word can't also have a correction")
        if self.corrected_value is not None:
            self.corrected_value = " ".join(self.corrected_value.split())
        if self.accept and not self.corrected_value:
            raise ValueError("corrected_value is required when accept is true")
        if self.accept and any(map(_is_hidden_control, self.corrected_value)):
            raise ValueError("The correction contains hidden characters; type it instead of pasting")
        if self.accept and not any(map(_is_visible, self.corrected_value)):
            # It would silently blank out a word on the scan.
            raise ValueError("The correction has no visible characters")
        if self.accept and _has_mark_pile(self.corrected_value):
            raise ValueError("The correction has too many accents on one letter")
        return self


class CorrectionSubmission(BaseModel):
    decisions: List[CorrectionDecision]


class SubmitForApproval(BaseModel):
    note: Optional[str] = Field(default=None, max_length=2000)


class ApprovalDecision(BaseModel):
    comment: Optional[str] = Field(default=None, max_length=2000)


class ChangeRequest(BaseModel):
    comment: str = Field(max_length=2000)

    @field_validator("comment")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Say what needs to change")
        return value.strip()
