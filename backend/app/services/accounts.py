"""Finding a user by email."""
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import models


class AmbiguousEmail(Exception):
    """Several older accounts differ only in the case of their email."""


def find_user(db: Session, email: str) -> models.User | None:
    """Exact match first. Older accounts were stored as typed, so otherwise
    ignore case, but never guess between two accounts."""
    email = email.strip()
    exact = db.query(models.User).filter(models.User.email == email).first()
    if exact:
        return exact
    matches = (
        db.query(models.User)
        .filter(func.lower(models.User.email) == email.lower())
        .limit(2)
        .all()
    )
    if len(matches) > 1:
        raise AmbiguousEmail(f"Several accounts match {email}; use the exact capitalisation")
    return matches[0] if matches else None
