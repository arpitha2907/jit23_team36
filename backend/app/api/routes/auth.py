import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app import schemas
from app.api.deps import get_current_user, require_role
from app.core.config import settings
from app.core.security import create_access_token, hash_password, verify_password
from app.db import models
from app.db.database import get_db
from app.services.accounts import AmbiguousEmail, find_user

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(get_current_user)):
    return user


@router.get("/users", response_model=list[schemas.UserOut])
def list_users(
    db: Session = Depends(get_db),
    _approver: models.User = Depends(require_role(models.UserRole.approver)),
):
    return db.query(models.User).order_by(models.User.email).all()


@router.post("/register", response_model=schemas.UserOut)
def register(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    try:
        taken = find_user(db, payload.email) is not None
    except AmbiguousEmail:
        taken = True
    if taken:
        raise HTTPException(status_code=400, detail="Email already registered")
    user = models.User(
        email=payload.email,
        hashed_password=hash_password(payload.password),
        role=models.UserRole.editor,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.patch("/users/{user_id}/role", response_model=schemas.UserOut)
def update_user_role(
    user_id: uuid.UUID,
    payload: schemas.UserRoleUpdate,
    db: Session = Depends(get_db),
    approver: models.User = Depends(require_role(models.UserRole.approver)),
):
    if user_id == approver.id:
        # Otherwise the last approver could lock everyone out.
        raise HTTPException(status_code=409, detail="You can't change your own role")
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    user.role = payload.role
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=schemas.Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    try:
        user = find_user(db, form_data.username)
    except AmbiguousEmail:
        user = None
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )
    token = create_access_token(
        {"sub": str(user.id), "role": user.role.value},
        timedelta(minutes=settings.access_token_expire_minutes),
    )
    return {"access_token": token, "token_type": "bearer"}
