"""Auth (JWT) and encryption (Fernet/AES) helpers.

Keeps the two concerns of the "Secure Storage" layer in the architecture
(access control + encryption at rest) in one place.
"""
from datetime import datetime, timedelta
from typing import Optional

from cryptography.fernet import Fernet
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import settings

_EXAMPLE_VALUE = "replace-with"  # how .env.example marks values to fill in

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def check_settings() -> None:
    """Stop at startup, with a clear message, rather than sign logins with the
    public example key or fail on the first upload."""
    if settings.secret_key.startswith(_EXAMPLE_VALUE):
        raise RuntimeError(
            "SECRET_KEY in .env is still the example value. "
            "Put a long random string there (see README, Environment Variables)"
        )
    _get_secret_key()
    try:
        get_fernet()
    except ValueError as exc:
        raise RuntimeError(
            "ENCRYPTION_KEY in .env is not a valid key. "
            "Generate one (see README, Environment Variables)"
        ) from exc


def _get_secret_key() -> str:
    if not settings.secret_key:
        raise RuntimeError(
            "SECRET_KEY is not set. Generate one with: "
            "python -c \"import secrets; print(secrets.token_urlsafe(64))\" "
            "and put it in your .env"
        )
    return settings.secret_key


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, _get_secret_key(), algorithm=settings.algorithm)


def decode_access_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, _get_secret_key(), algorithms=[settings.algorithm])
    except JWTError:
        return None


_fernet: Optional[Fernet] = None


def get_fernet() -> Fernet:
    global _fernet
    if _fernet is None:
        key = settings.encryption_key
        if not key:
            raise RuntimeError(
                "ENCRYPTION_KEY is not set. Generate one with: "
                "python -c \"from cryptography.fernet import Fernet; "
                "print(Fernet.generate_key().decode())\" and put it in your .env"
            )
        _fernet = Fernet(key.encode() if isinstance(key, str) else key)
    return _fernet


def encrypt_bytes(data: bytes) -> bytes:
    return get_fernet().encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    return get_fernet().decrypt(token)


def encrypt_text(text: str) -> str:
    return encrypt_bytes(text.encode("utf-8")).decode("utf-8")


def decrypt_text(token: str) -> str:
    return decrypt_bytes(token.encode("utf-8")).decode("utf-8")
