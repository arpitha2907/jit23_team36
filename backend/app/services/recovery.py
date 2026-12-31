"""Documents whose processing was cut short by a server restart."""
import os
import uuid

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import models


def temp_path(document_id: uuid.UUID) -> str:
    return os.path.join(settings.upload_dir, f"{document_id}.tmp")


def fail_abandoned(db: Session) -> int:
    """Mark every document still processing as failed. The queue is kept in
    memory, so this is right only before the server starts."""
    abandoned = (
        db.query(models.Document)
        .filter(models.Document.status == models.DocumentStatus.processing)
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
