"""An editor corrects and submits; an approver signs off or returns it."""
import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, text

from app import manage
from app.api.routes import documents
from app.core.config import settings
from app.core.security import hash_password
from app.db import models
from app.db.database import initialize_schema
from app.services import handwriting, recovery
from app.services.accounts import AmbiguousEmail

PASSWORD = "correct-horse"


@pytest.fixture()
def sign_in(client, db_session):
    """sign_in(role) -> auth headers for a new user with that role."""

    def _sign_in(role: str) -> dict:
        email = f"{role}-{uuid.uuid4().hex[:8]}@example.com"
        client.post("/auth/register", json={"email": email, "password": PASSWORD})
        if role != "editor":
            assert manage.set_role(db_session, email, role)
        login = client.post("/auth/login", data={"username": email, "password": PASSWORD})
        return {
            "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
            "email": email,
            "id": client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {login.json()['access_token']}"},
            ).json()["id"],
        }

    return _sign_in


@pytest.fixture()
def document(db_session, sign_in):
    owner = sign_in("editor")
    doc = models.Document(
        owner_id=uuid.UUID(owner["id"]),
        original_filename="card.png",
        encrypted_image_path="/nonexistent.enc",
        status=models.DocumentStatus.needs_review,
    )
    for i, (token, line, score) in enumerate(
        [("Nane:", 0, 0.5), ("Asha", 0, 0.1), ("Tovvn:", 1, 0.8), ("Mysuru", 1, 0.1)]
    ):
        doc.fields.append(
            models.DocumentField(
                token=token, start_offset=i, end_offset=i, line_index=line,
                fused_error_score=score,
            )
        )
    db_session.add(doc)
    db_session.commit()
    return {"id": str(doc.id), "fields": [str(f.id) for f in doc.fields], "owner": owner}


def _act(client, doc, user, action, body=None):
    return client.post(
        f"/documents/{doc['id']}/{action}", json=body or {}, headers=user["headers"]
    )


def _correct(client, doc, user, index, value):
    decision = {"field_id": doc["fields"][index], "accept": value is not None,
                "corrected_value": value}
    return _act(client, doc, user, "correct", {"decisions": [decision]})


def _submitted(client, doc, editor):
    _correct(client, doc, editor, 0, "Name:")
    _correct(client, doc, editor, 2, "Town:")
    resp = _act(client, doc, editor, "submit", {"note": "Two typos"})
    assert resp.status_code == 200, resp.text
    return resp


def test_full_cycle(client, sign_in, document):
    editor, approver = document["owner"], sign_in("approver")

    submitted = _submitted(client, document, editor).json()
    assert submitted["status"] == "pending_approval"
    assert submitted["allowed_actions"] == []
    # Both separate saves survive, and so do the line breaks.
    assert submitted["corrected_text"] == "Name: Asha\nTown: Mysuru"

    # The editor can't change it while the approver is looking at it.
    assert _correct(client, document, editor, 1, "Usha").status_code == 409

    blank = _act(client, document, approver, "request-changes", {"comment": "  "})
    assert blank.status_code == 422
    returned = _act(client, document, approver, "request-changes", {"comment": "Check line 2"})
    assert returned.json()["status"] == "changes_requested"

    fixed = _correct(client, document, editor, 2, "Taluk:").json()
    assert fixed["approver_comment"] == "Check line 2"
    assert fixed["corrected_text"] == "Name: Asha\nTaluk: Mysuru"
    assert _act(client, document, editor, "submit").status_code == 200

    approved = _act(client, document, approver, "approve", {"comment": "Good"}).json()
    assert approved["status"] == "approved"
    assert approved["decided_by_email"] == approver["email"]
    assert approved["submitted_by_email"] == editor["email"]

    # Approved is final.
    assert _correct(client, document, editor, 1, "Usha").status_code == 409
    assert _act(client, document, approver, "request-changes", {"comment": "x"}).status_code == 409

    audit = client.get(f"/documents/{document['id']}/audit", headers=approver["headers"]).json()
    assert [a["action"] for a in audit] == [
        "edit", "edit", "submit", "request_changes", "edit", "submit", "approve",
    ]
    assert audit[-1]["user_email"] == approver["email"]


def test_one_checked_word_is_enough_to_submit(client, sign_in, document):
    editor, approver = document["owner"], sign_in("approver")
    resp = _act(client, document, editor, "submit")
    assert resp.status_code == 409
    assert "at least one" in resp.json()["detail"]
    # Confirming the OCR text counts as checking it.
    _correct(client, document, editor, 0, None)
    assert _act(client, document, editor, "submit").status_code == 200
    # The approver is told what was skipped.
    audit = client.get(f"/documents/{document['id']}/audit", headers=approver["headers"]).json()
    assert audit[-1]["detail"] == (
        "Sent for approval with 0 corrections, 1 flagged word not checked"
    )


def test_document_with_nothing_flagged_can_be_submitted(client, db_session, document):
    for field in db_session.query(models.DocumentField).filter_by(
        document_id=uuid.UUID(document["id"])
    ):
        field.fused_error_score = 0.1
    db_session.commit()
    assert _act(client, document, document["owner"], "submit").status_code == 200


def test_each_role_only_does_its_own_step(client, sign_in, document):
    editor, stranger, approver = document["owner"], sign_in("editor"), sign_in("approver")
    for user in (approver, stranger):
        assert _correct(client, document, user, 0, "Name:").status_code == 403
        assert _act(client, document, user, "submit").status_code == 403
    assert _act(client, document, approver, "approve").status_code == 409  # not submitted
    upload = client.post(
        "/documents/upload", files={"file": ("a.png", b"x")}, headers=approver["headers"]
    )
    assert upload.status_code == 403

    _submitted(client, document, editor)
    for user in (editor, stranger):
        assert _act(client, document, user, "approve").status_code == 403


def test_nobody_approves_their_own_document(client, db_session, sign_in, document):
    editor = document["owner"]
    _submitted(client, document, editor)
    manage.set_role(db_session, editor["email"], "approver")
    resp = _act(client, document, editor, "approve")
    assert resp.status_code == 403
    assert "another approver" in resp.json()["detail"]
    assert _act(client, document, sign_in("approver"), "approve").status_code == 200


def test_past_reviewer_of_someone_elses_document_cannot_approve(
    client, db_session, sign_in, document
):
    """Under the old roles, reviewers corrected other people's documents."""
    helper = sign_in("editor")
    db_session.add(
        models.AuditLog(
            document_id=uuid.UUID(document["id"]), user_id=uuid.UUID(helper["id"]),
            action=models.AuditAction.edit, detail="x",
        )
    )
    db_session.commit()
    _submitted(client, document, document["owner"])
    manage.set_role(db_session, helper["email"], "approver")
    assert _act(client, document, helper, "approve").status_code == 403


def test_editor_sees_the_comment_but_not_the_approvers_account(client, sign_in, document):
    editor, approver = document["owner"], sign_in("approver")
    _submitted(client, document, editor)
    _act(client, document, approver, "request-changes", {"comment": "Check line 2"})
    for path in ("result", "audit"):
        body = client.get(f"/documents/{document['id']}/{path}", headers=editor["headers"]).text
        assert "Check line 2" in body and '"Approver"' in body
        assert approver["email"] not in body and approver["id"] not in body


def test_owner_does_not_see_notes_from_when_staff_submitted(
    client, db_session, sign_in, document
):
    """Before roles were merged, someone else submitted the owner's document."""
    owner, staff, approver = document["owner"], sign_in("editor"), sign_in("approver")
    doc = db_session.get(models.Document, uuid.UUID(document["id"]))
    doc.status = models.DocumentStatus.changes_requested
    doc.submitted_by_id, doc.review_note = uuid.UUID(staff["id"]), "secret note"
    doc.decided_by_id, doc.approver_comment = uuid.UUID(approver["id"]), "secret comment"
    start = datetime.utcnow() - timedelta(days=1)
    for i, (who, action, detail) in enumerate([
        (staff, models.AuditAction.submit, "Sent: secret note"),
        (approver, models.AuditAction.request_changes, "secret comment"),
    ]):
        db_session.add(models.AuditLog(
            document_id=doc.id, user_id=uuid.UUID(who["id"]), action=action,
            detail=detail, timestamp=start + timedelta(minutes=i),
        ))
    db_session.commit()

    def seen(user):
        return "".join(
            client.get(f"/documents/{document['id']}/{page}", headers=user["headers"]).text
            for page in ("result", "audit")
        )

    assert "secret" not in seen(owner)
    assert seen(approver).count("secret") == 4

    # Once the owner submits, the conversation is theirs, but not the old one.
    assert "secret" not in _submitted(client, document, owner).text
    assert "secret" not in seen(owner)
    _act(client, document, approver, "request-changes", {"comment": "fix the name"})
    assert "secret" not in seen(owner)
    assert seen(owner).count("fix the name") == 2


def test_accounts_differing_only_in_case_are_never_confused(client, db_session):
    for email in ("Twin@example.com", "TWIN@example.com"):
        db_session.add(models.User(email=email, hashed_password=hash_password(PASSWORD)))
    db_session.commit()
    with pytest.raises(AmbiguousEmail):
        manage.set_role(db_session, "twin@example.com", "approver")
    assert manage.set_role(db_session, "TWIN@example.com", "approver").email == "TWIN@example.com"

    def login(email):
        return client.post(
            "/auth/login", data={"username": email, "password": PASSWORD}
        ).status_code

    assert login("Twin@example.com") == 200
    assert login("twin@example.com") == 401


def test_changing_back_to_original_clears_the_correction(client, sign_in, document):
    editor = document["owner"]
    _correct(client, document, editor, 0, "Name:")
    result = _correct(client, document, editor, 0, None).json()
    assert result["fields"][0]["accepted_correction"] is None
    assert result["corrected_text"].startswith("Nane:")


def test_bad_corrections_are_rejected_not_ignored(client, sign_in, document):
    editor = document["owner"]
    assert _correct(client, document, editor, 0, "   ").status_code == 422
    stranger = {**document, "fields": [str(uuid.uuid4())]}
    assert _correct(client, stranger, editor, 0, "x").status_code == 422


def test_document_list_is_scoped_by_role(client, sign_in, document):
    def ids(user, query=""):
        resp = client.get(f"/documents{query}", headers=user["headers"])
        assert resp.status_code == 200
        return {d["id"]: d for d in resp.json()}

    assert document["id"] in ids(document["owner"])
    assert ids(sign_in("editor")) == {}
    row = ids(sign_in("approver"), "?status=needs_review&limit=200")[document["id"]]
    assert (row["flagged_count"], row["corrected_count"]) == (2, 0)
    assert document["id"] not in ids(sign_in("approver"), "?status=approved&limit=200")


def test_malformed_document_id_is_a_client_error(client, sign_in):
    resp = client.get("/documents/not-a-uuid/result", headers=sign_in("editor")["headers"])
    assert resp.status_code == 422


def test_a_long_wait_in_the_queue_is_not_a_failure(client, db_session, sign_in):
    owner = sign_in("editor")
    doc = models.Document(
        owner_id=uuid.UUID(owner["id"]), original_filename="x.png",
        encrypted_image_path="x", status=models.DocumentStatus.processing,
        created_at=datetime.utcnow() - timedelta(hours=1),
    )
    db_session.add(doc)
    db_session.commit()
    resp = client.get(f"/documents/{doc.id}/status", headers=owner["headers"])
    assert resp.json()["status"] == "processing"


def test_user_management_is_approver_only(client, sign_in):
    approver, editor = sign_in("approver"), sign_in("editor")
    assert client.get("/auth/users", headers=editor["headers"]).status_code == 403
    listed = client.get("/auth/users", headers=approver["headers"]).json()
    assert editor["email"] in {u["email"] for u in listed}
    assert not any("password" in key for u in listed for key in u)

    def set_role(user, role):
        return client.patch(
            f"/auth/users/{user['id']}/role", json={"role": role}, headers=approver["headers"]
        ).status_code

    assert set_role(editor, "approver") == 200
    assert set_role(approver, "editor") == 409


def test_registration_rejects_bad_input_and_duplicate_case(client):
    def register(email, password=PASSWORD):
        return client.post(
            "/auth/register", json={"email": email, "password": password}
        ).status_code

    assert register("not-an-email") == 422
    assert register("a@example.com", "") == 422
    assert register("Case@Example.com") == 200
    assert register("case@example.com") == 400


def test_database_from_the_first_release_is_upgraded(engine):
    """Tables and enums as they were before the approval workflow."""
    name = "ocr_gov_migration_test"
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {name}"))
        conn.execute(text(f"CREATE DATABASE {name}"))
    old = create_engine(engine.url.set(database=name))
    try:
        with old.begin() as conn:
            for statement in (
                "CREATE TYPE documentstatus AS ENUM "
                "('processing', 'needs_review', 'approved', 'failed')",
                "CREATE TYPE auditaction AS ENUM "
                "('upload', 'process', 'approve', 'reject', 'edit')",
                "CREATE TYPE userrole AS ENUM ('uploader', 'reviewer', 'admin')",
                "CREATE TABLE users (id UUID PRIMARY KEY, role userrole)",
                "INSERT INTO users SELECT gen_random_uuid(), r "
                "FROM unnest(enum_range(NULL::userrole)) r",
                "CREATE TABLE documents (id UUID PRIMARY KEY, status documentstatus)",
                "CREATE TABLE document_fields (id UUID PRIMARY KEY)",
                "INSERT INTO documents VALUES (gen_random_uuid(), 'approved')",
            ):
                conn.execute(text(statement))
        initialize_schema(old)
        initialize_schema(old)  # and again: must be repeatable
        with old.connect() as conn:
            roles = conn.scalars(text("SELECT role::text FROM users ORDER BY 1")).all()
            assert roles == ["approver", "editor", "editor"]
            # "Approved" without an approver is reopened, once, and on the record.
            assert conn.scalar(text("SELECT status FROM documents")) == "needs_review"
            assert conn.scalar(text("SELECT count(*) FROM audit_logs")) == 1
        with old.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO documents (id, status, deskew_angle, review_note) "
                    "VALUES (gen_random_uuid(), 'pending_approval', 1.5, 'ok')"
                )
            )
    finally:
        old.dispose()
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f"DROP DATABASE IF EXISTS {name}"))


@pytest.fixture()
def ai_reader(monkeypatch):
    """Turns the reader on with a canned answer; returns the calls made."""
    calls = []

    def read_page(page, doc_type):
        calls.append(page)
        return {
            "raw_text": "Copy of",
            "fields": [
                {
                    "token": token, "index": i, "line_index": 0, "ocr_confidence": None,
                    "rule_flag": False, "nlp_flag": False, "ml_surprisal": None,
                    "fused_error_score": score, "suggestions": [], "left": None, "top": None,
                    "width": None, "height": None, "field_label": None, "is_label_token": False,
                }
                for i, (token, score) in enumerate([("Copy", 0.0), ("of", 0.5)])
            ],
        }

    monkeypatch.setattr(settings, "handwriting_reader_enabled", True)
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(documents, "_render", lambda doc, corrected=True: b"page")
    monkeypatch.setattr(handwriting, "read_page", read_page)
    return calls


def test_ai_reading_replaces_the_words(client, sign_in, document, ai_reader):
    owner = document["owner"]
    _correct(client, document, owner, 0, "Name:")
    resp = _act(client, document, owner, "read-with-ai")
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert [f["token"] for f in result["fields"]] == ["Copy", "of"]
    assert result["read_by_ai"] and not result["low_confidence"]
    assert result["corrected_text"] is None and result["raw_text"] == "Copy of"

    url = f"/documents/{document['id']}"
    actions = [a["action"] for a in client.get(f"{url}/audit", headers=owner["headers"]).json()]
    assert actions == ["edit", "ai_read", "process"]
    # Corrections can't be drawn without positions, so no "corrected" image.
    assert client.get(f"{url}/download/image", headers=owner["headers"]).status_code == 409
    assert client.get(f"{url}/download/text", headers=owner["headers"]).text == "Copy of"

    # The rest of the workflow carries on as usual.
    flagged = {"id": document["id"], "fields": [f["id"] for f in result["fields"]]}
    assert _correct(client, flagged, owner, 1, "OF").json()["corrected_text"] == "Copy OF"
    assert _act(client, document, owner, "submit").status_code == 200
    assert _act(client, document, owner, "read-with-ai").status_code == 409


def test_page_is_only_sent_for_its_editor_when_enabled(
    client, sign_in, document, ai_reader, monkeypatch
):
    assert _act(client, document, sign_in("editor"), "read-with-ai").status_code in (403, 404)
    assert _act(client, document, sign_in("approver"), "read-with-ai").status_code == 403
    monkeypatch.setattr(settings, "handwriting_reader_enabled", False)
    assert _act(client, document, document["owner"], "read-with-ai").status_code == 409
    assert ai_reader == []


def test_ai_reading_has_a_daily_limit(client, document, ai_reader, monkeypatch):
    monkeypatch.setattr(settings, "handwriting_daily_limit", 1)
    assert _act(client, document, document["owner"], "read-with-ai").status_code == 200
    assert _act(client, document, document["owner"], "read-with-ai").status_code == 429
    assert len(ai_reader) == 1


def test_new_accounts_do_not_get_around_the_limit(
    client, db_session, sign_in, document, ai_reader, monkeypatch
):
    used = db_session.query(models.AuditLog).filter_by(action=models.AuditAction.ai_read).count()
    monkeypatch.setattr(settings, "handwriting_daily_limit_total", used + 1)
    assert _act(client, document, document["owner"], "read-with-ai").status_code == 200
    second = sign_in("editor")
    doc = db_session.get(models.Document, uuid.UUID(document["id"]))
    doc.owner_id = uuid.UUID(second["id"])
    db_session.commit()
    assert _act(client, document, second, "read-with-ai").status_code == 429
    assert len(ai_reader) == 1


def test_failed_ai_reading_changes_nothing_but_is_on_record(
    client, document, ai_reader, monkeypatch
):
    def fail(page, doc_type):
        raise handwriting.ReadingFailed("try later")

    monkeypatch.setattr(handwriting, "read_page", fail)
    owner = document["owner"]
    resp = _act(client, document, owner, "read-with-ai")
    assert (resp.status_code, resp.json()["detail"]) == (502, "try later")
    url = f"/documents/{document['id']}"
    result = client.get(f"{url}/result", headers=owner["headers"]).json()
    assert [f["id"] for f in result["fields"]] == document["fields"]
    audit = client.get(f"{url}/audit", headers=owner["headers"]).json()
    assert [a["action"] for a in audit] == ["ai_read"]


@pytest.mark.parametrize("confidence, warned", [(30.0, True), (69.0, True), (90.0, False)])
def test_low_confidence_warning(client, db_session, document, confidence, warned):
    doc = db_session.get(models.Document, uuid.UUID(document["id"]))
    doc.raw_ocr_text = "text"
    for field in doc.fields:
        field.ocr_confidence = confidence
    db_session.commit()
    result = client.get(
        f"/documents/{document['id']}/result", headers=document["owner"]["headers"]
    ).json()
    assert result["low_confidence"] is warned


@pytest.mark.parametrize("value", ["\u200b", "\u2800", "\u3164", "\u0301", "e" + "\u0301" * 9,
                                   "e" + "\u0301\u200d" * 9, "12\u202e34", "Ra\u200bm", "a\u0007b"])
def test_invisible_or_abusive_corrections_are_refused(client, document, value):
    assert _correct(client, document, document["owner"], 0, value).status_code == 422


@pytest.mark.parametrize("value", ["క్ష్మి", "क्\u200dष", "می\u200cخواهم", "ക്ഷ്ത്ര്യ", "₹"])
def test_real_words_in_any_script_are_accepted(client, document, value):
    result = _correct(client, document, document["owner"], 0, value)
    assert result.status_code == 200
    assert result.json()["fields"][0]["accepted_correction"] == value


def test_interrupted_documents_fail_at_the_next_start(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(recovery.settings, "upload_dir", str(tmp_path))
    owner = models.User(email=f"{uuid.uuid4()}@example.com", hashed_password="x")
    db_session.add(owner)
    db_session.flush()
    doc = models.Document(
        id=uuid.uuid4(), owner_id=owner.id, original_filename="a.png", encrypted_image_path="x",
    )
    db_session.add(doc)
    db_session.commit()
    working_copy = tmp_path / f"{doc.id}.tmp"
    working_copy.write_bytes(b"x")

    assert recovery.fail_abandoned(db_session) >= 1
    assert doc.status == models.DocumentStatus.failed
    assert not working_copy.exists()


def _remove(client, doc, user, index, **extra):
    decision = {"field_id": doc["fields"][index], "remove": True, **extra}
    return _act(client, doc, user, "correct", {"decisions": [decision]})


def test_a_removed_word_leaves_the_text_and_can_come_back(client, document):
    owner = document["owner"]
    result = _remove(client, document, owner, 0).json()
    assert result["corrected_text"] == "Asha\nTovvn: Mysuru"
    assert result["fields"][0]["removed"] is True
    assert result["fields"][0]["accepted_correction"] is None
    assert result["fields"][0]["reviewed"] is True
    result = _correct(client, document, owner, 0, None).json()
    assert result["corrected_text"] == "Nane: Asha\nTovvn: Mysuru"
    assert result["fields"][0]["removed"] is False


def test_removing_a_whole_line_leaves_no_blank_line(client, document):
    _remove(client, document, document["owner"], 0)
    result = _remove(client, document, document["owner"], 1).json()
    assert result["corrected_text"] == "Tovvn: Mysuru"


def test_removals_are_in_the_audit_trail(client, document):
    owner = document["owner"]
    _remove(client, document, owner, 0)
    _correct(client, document, owner, 2, "Town:")
    assert _act(client, document, owner, "submit").status_code == 200
    audit = client.get(f"/documents/{document['id']}/audit", headers=owner["headers"]).json()
    details = [a["detail"] for a in audit]
    assert 'Removed "Nane:"' in details
    assert "Sent for approval with 1 correction, 1 word removed" in details


def test_a_word_cannot_be_removed_and_corrected(client, document):
    resp = _remove(client, document, document["owner"], 0, accept=True, corrected_value="x")
    assert resp.status_code == 422
