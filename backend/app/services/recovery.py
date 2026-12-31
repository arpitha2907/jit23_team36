"""Documents whose processing was cut short by a server restart."""
import os
import uuid
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import models

# Processing runs in memory, so a server restart abandons it. Anything this
# old is reported as failed instead of "processing" forever.
PROCESSING_TIMEOUT = timedelta(minutes=30)


def temp_path(document_id: uuid.UUID) -> str:
    return os.path.join(settings.upload_dir, f"{document_id}.tmp")


def fail_abandoned(db: Session, older_than: timedelta = PROCESSING_TIMEOUT) -> int:
    """Mark interrupted documents as failed. With older_than=0 this is every
    one still processing, which is right only while the server isn't running."""
    abandoned = (
        db.query(models.Document)
        .filter(
            models.Document.status == models.DocumentStatus.processing,
            models.Document.created_at <= datetime.utcnow() - older_than,
        )
        .all()
    )
    for doc in abandoned:
        doc.status = models.DocumentStatus.failed
        db.add(
            models.AuditLog(
                document_id=doc.id,
                action=models.AuditAction.process,
                detail="Processing was interrupted; upload the document again",
            )
        )
        # The unencrypted working copy must not outlive processing.
        if os.path.exists(temp_path(doc.id)):
            os.remove(temp_path(doc.id))
    if abandoned:
        db.commit()
    return len(abandoned)
