"""Uploads waiting to be read must not hold up the rest of the server."""
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_current_user
from app.api.routes import documents
from app.db import models
from app.db.database import get_db
from app.main import app
from app.services import ocr_service

RESULT = {
    "raw_text": "hello", "image_width": 10, "image_height": 10,
    "page_matrix": None, "cropped": False, "fields": [],
}


@pytest.fixture()
def owner(db_session):
    user = models.User(
        email=f"{uuid.uuid4()}@example.com", hashed_password="x", role=models.UserRole.editor
    )
    db_session.add(user)
    db_session.commit()
    return user


@pytest.fixture()
def worker_engine(engine, monkeypatch):
    separate = create_engine(engine.url)
    monkeypatch.setattr(documents, "SessionLocal", sessionmaker(bind=separate))
    yield separate
    separate.dispose()


def _document(db, owner, status=models.DocumentStatus.processing):
    doc = models.Document(
        id=uuid.uuid4(), owner_id=owner.id, original_filename="a.png",
        encrypted_image_path="x", status=status,
    )
    db.add(doc)
    db.commit()
    return doc


def _run(monkeypatch, tmp_path, doc, process):
    monkeypatch.setattr(documents.pipeline, "process_document", process)
    image = tmp_path / "page.tmp"
    image.write_bytes(b"x")
    documents._run_pipeline_and_store(doc.id, str(image), "generic", "eng")
    assert not image.exists()


def test_reading_a_document_holds_no_database_connection(
    db_session, owner, worker_engine, monkeypatch, tmp_path
):
    doc = _document(db_session, owner)
    in_use = []

    def process(*args, **kwargs):
        in_use.append(worker_engine.pool.checkedout())
        return RESULT

    _run(monkeypatch, tmp_path, doc, process)
    db_session.refresh(doc)
    assert in_use == [0]
    assert doc.status == models.DocumentStatus.needs_review
    assert doc.raw_ocr_text == "hello"


def test_a_failed_reading_is_recorded(db_session, owner, worker_engine, monkeypatch, tmp_path):
    doc = _document(db_session, owner)

    def process(*args, **kwargs):
        raise ValueError("private text")

    _run(monkeypatch, tmp_path, doc, process)
    db_session.refresh(doc)
    assert doc.status == models.DocumentStatus.failed
    log = db_session.query(models.AuditLog).filter_by(document_id=doc.id).one()
    assert log.detail == "Pipeline failed (ValueError)"


def test_a_result_never_replaces_a_document_already_marked_failed(
    db_session, owner, worker_engine, monkeypatch, tmp_path
):
    doc = _document(db_session, owner, models.DocumentStatus.failed)
    _run(monkeypatch, tmp_path, doc, lambda *a, **k: RESULT)
    db_session.refresh(doc)
    assert doc.status == models.DocumentStatus.failed
    assert doc.raw_ocr_text is None


def test_one_account_cannot_fill_the_queue(client, db_session, owner, monkeypatch, tmp_path):
    queued = []
    monkeypatch.setattr(documents._PROCESSING, "submit", lambda *args: queued.append(args))
    monkeypatch.setattr(documents.settings, "upload_dir", str(tmp_path))
    app.dependency_overrides[get_current_user] = lambda: owner
    png = cv2.imencode(".png", np.full((200, 200), 255, np.uint8))[1].tobytes()
    codes = [
        client.post("/documents/upload", files={"file": ("a.png", png)}).status_code
        for _ in range(documents._MAX_UNFINISHED_PER_USER + 1)
    ]
    assert codes == [200] * documents._MAX_UNFINISHED_PER_USER + [429]
    assert len(queued) == documents._MAX_UNFINISHED_PER_USER


def test_simultaneous_uploads_cannot_pass_the_limit_together(
    client, db_session, owner, engine, monkeypatch, tmp_path
):
    monkeypatch.setattr(documents._PROCESSING, "submit", lambda *args: None)
    monkeypatch.setattr(documents.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(documents, "_MAX_UNFINISHED_PER_USER", 2)
    sessions = sessionmaker(bind=engine)

    def separate_session():
        with sessions() as db:
            yield db

    app.dependency_overrides[get_db] = separate_session
    owner_id = owner.id
    app.dependency_overrides[get_current_user] = lambda: models.User(
        id=owner_id, role=models.UserRole.editor
    )
    png = cv2.imencode(".png", np.full((200, 200), 255, np.uint8))[1].tobytes()
    start = threading.Barrier(8)

    def upload(_):
        start.wait()
        return client.post("/documents/upload", files={"file": ("a.png", png)}).status_code

    with ThreadPoolExecutor(8) as pool:
        codes = sorted(pool.map(upload, range(8)))
    assert codes == [200] * 2 + [429] * 6
    assert len(list(tmp_path.iterdir())) == 4  # refused uploads leave no files


def test_a_failure_is_recorded_once_the_database_is_back(
    db_session, owner, worker_engine, monkeypatch, tmp_path
):
    doc = _document(db_session, owner)
    working = documents.SessionLocal
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise OperationalError("select", {}, Exception("down"))
        return working()

    monkeypatch.setattr(documents, "SessionLocal", flaky)
    monkeypatch.setattr(documents, "_FAILURE_RETRY_SECONDS", (0, 0))
    _run(monkeypatch, tmp_path, doc, lambda *a, **k: RESULT)
    db_session.refresh(doc)
    assert doc.status == models.DocumentStatus.failed


def test_a_stuck_page_is_stopped(monkeypatch):
    monkeypatch.setattr(ocr_service, "TIMEOUT_SECONDS", 0.01)
    with pytest.raises(RuntimeError, match="timeout"):
        ocr_service.run_ocr(np.full((2000, 2000), 255, np.uint8), "eng")
