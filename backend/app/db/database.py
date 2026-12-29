from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

# hide_parameters: SQL errors would otherwise put document text in the logs.
engine = create_engine(settings.database_url, pool_pre_ping=True, hide_parameters=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# Additive changes since the first release, applied to existing databases.
_ADDED_COLUMNS = (
    ("documents", "ocr_languages", "VARCHAR NOT NULL DEFAULT 'eng'"),
    ("documents", "deskew_angle", "DOUBLE PRECISION"),
    ("documents", "submitted_by_id", "UUID REFERENCES users(id)"),
    ("documents", "submitted_at", "TIMESTAMP"),
    ("documents", "review_note", "TEXT"),
    ("documents", "decided_by_id", "UUID REFERENCES users(id)"),
    ("documents", "decided_at", "TIMESTAMP"),
    ("documents", "admin_comment", "TEXT"),
    ("document_fields", "line_index", "INTEGER"),
    ("document_fields", "reviewed_by_id", "UUID REFERENCES users(id)"),
    ("document_fields", "reviewed_at", "TIMESTAMP"),
)
_ADDED_ENUM_VALUES = (
    ("documentstatus", "pending_approval"),
    ("documentstatus", "changes_requested"),
    ("auditaction", "submit"),
    ("auditaction", "request_changes"),
)

# The first release marked a document approved once a reviewer had decided every
# word. No admin signed those off, so they go back into the review queue.
_REOPEN_UNSIGNED_APPROVALS = """
WITH reopened AS (
    UPDATE documents SET status = 'needs_review'
    WHERE status = 'approved' AND decided_by_id IS NULL
    RETURNING id
)
INSERT INTO audit_logs (id, document_id, action, detail, timestamp)
SELECT gen_random_uuid(), id, 'process',
       'Reopened: approved before admin approval existed',
       timezone('utc', now())
FROM reopened
"""


def initialize_schema(bind=None) -> None:
    """Create tables and apply tiny additive dev migrations.

    The project does not yet ship Alembic migrations.  This keeps existing
    local Compose databases usable when columns or statuses are added, while
    remaining harmless on fresh databases.
    """
    bind = bind or engine
    Base.metadata.create_all(bind=bind)
    if bind.dialect.name != "postgresql":
        return
    # A new enum value can't be used in the transaction that adds it.
    with bind.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        for type_name, value in _ADDED_ENUM_VALUES:
            connection.execute(
                text(f"ALTER TYPE {type_name} ADD VALUE IF NOT EXISTS '{value}'")
            )
        for table, column, definition in _ADDED_COLUMNS:
            connection.execute(
                text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {definition}")
            )
        connection.execute(text(_REOPEN_UNSIGNED_APPROVALS))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
