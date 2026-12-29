"""Reviewer corrects and submits; a different admin approves or returns it."""
import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, text

from app import manage
from app.core.security import hash_password
from app.db import models
from app.db.database import initialize_schema
from app.services.accounts import AmbiguousEmail

PASSWORD = "correct-horse"


@pytest.fixture()
def sign_in(client, db_session):
    """sign_in(role) -> auth headers for a new user with that role."""

    def _sign_in(role: str) -> dict:
        email = f"{role}-{uuid.uuid4().hex[:8]}@example.com"
        client.post("/auth/register", json={"email": email, "password": PASSWORD})
        if role != "uploader":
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
    owner = sign_in("uploader")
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


def _submitted(client, doc, reviewer):
    _correct(client, doc, reviewer, 0, "Name:")
    _correct(client, doc, reviewer, 2, "Town:")
    resp = _act(client, doc, reviewer, "submit", {"note": "Two typos"})
    assert resp.status_code == 200, resp.text
    return resp


def test_full_cycle(client, sign_in, document):
    reviewer, admin = sign_in("reviewer"), sign_in("admin")

    submitted = _submitted(client, document, reviewer).json()
    assert submitted["status"] == "pending_approval"
    assert submitted["allowed_actions"] == []
    # Both separate saves survive, and so do the line breaks.
    assert submitted["corrected_text"] == "Name: Asha\nTown: Mysuru"

    # The reviewer can't change it while the admin is looking at it.
    assert _correct(client, document, reviewer, 1, "Usha").status_code == 409

    blank = _act(client, document, admin, "request-changes", {"comment": "  "})
    assert blank.status_code == 422
    returned = _act(client, document, admin, "request-changes", {"comment": "Check line 2"})
    assert returned.json()["status"] == "changes_requested"

    fixed = _correct(client, document, reviewer, 2, "Taluk:").json()
    assert fixed["admin_comment"] == "Check line 2"
    assert fixed["corrected_text"] == "Name: Asha\nTaluk: Mysuru"
    assert _act(client, document, reviewer, "submit").status_code == 200

    approved = _act(client, document, admin, "approve", {"comment": "Good"}).json()
    assert approved["status"] == "approved"
    assert approved["decided_by_email"] == admin["email"]
    assert approved["submitted_by_email"] == reviewer["email"]

    # Approved is final.
    assert _correct(client, document, reviewer, 1, "Usha").status_code == 409
    assert _act(client, document, admin, "request-changes", {"comment": "x"}).status_code == 409

    audit = client.get(f"/documents/{document['id']}/audit", headers=admin["headers"]).json()
    assert [a["action"] for a in audit] == [
        "edit", "edit", "submit", "request_changes", "edit", "submit", "approve",
    ]
    assert audit[-1]["user_email"] == admin["email"]


def test_cannot_submit_with_undecided_flagged_words(client, sign_in, document):
    reviewer = sign_in("reviewer")
    _correct(client, document, reviewer, 0, "Name:")
    resp = _act(client, document, reviewer, "submit")
    assert resp.status_code == 409
    assert "1 flagged word" in resp.json()["detail"]
    # Confirming the OCR text counts as a decision.
    _correct(client, document, reviewer, 2, None)
    assert _act(client, document, reviewer, "submit").status_code == 200


def test_each_role_only_does_its_own_step(client, sign_in, document):
    reviewer, admin = sign_in("reviewer"), sign_in("admin")
    for user in (admin, document["owner"]):
        assert _correct(client, document, user, 0, "Name:").status_code == 403
        assert _act(client, document, user, "submit").status_code == 403
    assert _act(client, document, admin, "approve").status_code == 409  # not submitted

    _submitted(client, document, reviewer)
    for user in (reviewer, document["owner"]):
        assert _act(client, document, user, "approve").status_code == 403


def test_nobody_approves_their_own_corrections(client, db_session, sign_in, document):
    reviewer = sign_in("reviewer")
    _submitted(client, document, reviewer)
    manage.set_role(db_session, reviewer["email"], "admin")
    resp = _act(client, document, reviewer, "approve")
    assert resp.status_code == 403
    assert "another admin" in resp.json()["detail"]
    assert _act(client, document, sign_in("admin"), "approve").status_code == 200


def test_earlier_reviewer_still_cannot_approve(client, db_session, sign_in, document):
    """Someone else redoing the work must not erase who did it first."""
    first, second = sign_in("reviewer"), sign_in("reviewer")
    _correct(client, document, first, 0, "Nime:")
    _submitted(client, document, second)
    manage.set_role(db_session, first["email"], "admin")
    assert _act(client, document, first, "approve").status_code == 403


def test_uploader_does_not_see_staff_identities_or_notes(client, sign_in, document):
    reviewer, admin = sign_in("reviewer"), sign_in("admin")
    _submitted(client, document, reviewer)
    _act(client, document, admin, "request-changes", {"comment": "Internal remark"})
    owner = document["owner"]["headers"]
    for path in ("/documents", f"/documents/{document['id']}/result",
                 f"/documents/{document['id']}/audit"):
        body = client.get(path, headers=owner).text
        for secret in (reviewer["email"], admin["email"], reviewer["id"], admin["id"],
                       "Internal remark", "Two typos"):
            assert secret not in body, (path, secret)


def test_accounts_differing_only_in_case_are_never_confused(client, db_session):
    for email in ("Twin@example.com", "TWIN@example.com"):
        db_session.add(models.User(email=email, hashed_password=hash_password(PASSWORD)))
    db_session.commit()
    with pytest.raises(AmbiguousEmail):
        manage.set_role(db_session, "twin@example.com", "admin")
    assert manage.set_role(db_session, "TWIN@example.com", "admin").email == "TWIN@example.com"

    def login(email):
        return client.post(
            "/auth/login", data={"username": email, "password": PASSWORD}
        ).status_code

    assert login("Twin@example.com") == 200
    assert login("twin@example.com") == 401


def test_changing_back_to_original_clears_the_correction(client, sign_in, document):
    reviewer = sign_in("reviewer")
    _correct(client, document, reviewer, 0, "Name:")
    result = _correct(client, document, reviewer, 0, None).json()
    assert result["fields"][0]["accepted_correction"] is None
    assert result["corrected_text"].startswith("Nane:")


def test_bad_corrections_are_rejected_not_ignored(client, sign_in, document):
    reviewer = sign_in("reviewer")
    assert _correct(client, document, reviewer, 0, "   ").status_code == 422
    stranger = {**document, "fields": [str(uuid.uuid4())]}
    assert _correct(client, stranger, reviewer, 0, "x").status_code == 422


def test_document_list_is_scoped_by_role(client, sign_in, document):
    def ids(user, query=""):
        resp = client.get(f"/documents{query}", headers=user["headers"])
        assert resp.status_code == 200
        return {d["id"]: d for d in resp.json()}

    assert document["id"] in ids(document["owner"])
    assert ids(sign_in("uploader")) == {}
    row = ids(sign_in("reviewer"), "?status=needs_review&limit=200")[document["id"]]
    assert (row["flagged_count"], row["corrected_count"]) == (2, 0)
    assert document["id"] not in ids(sign_in("admin"), "?status=approved&limit=200")


def test_malformed_document_id_is_a_client_error(client, sign_in):
    resp = client.get("/documents/not-a-uuid/result", headers=sign_in("reviewer")["headers"])
    assert resp.status_code == 422


def test_interrupted_processing_is_reported_as_failed(client, db_session, sign_in):
    owner = sign_in("uploader")
    doc = models.Document(
        owner_id=uuid.UUID(owner["id"]), original_filename="x.png",
        encrypted_image_path="x", status=models.DocumentStatus.processing,
        created_at=datetime.utcnow() - timedelta(hours=1),
    )
    db_session.add(doc)
    db_session.commit()
    resp = client.get(f"/documents/{doc.id}/status", headers=owner["headers"])
    assert resp.json()["status"] == "failed"


def test_user_management_is_admin_only(client, sign_in):
    admin, uploader = sign_in("admin"), sign_in("uploader")
    assert client.get("/auth/users", headers=uploader["headers"]).status_code == 403
    listed = client.get("/auth/users", headers=admin["headers"]).json()
    assert uploader["email"] in {u["email"] for u in listed}
    assert not any("password" in key for u in listed for key in u)

    def set_role(user, role):
        return client.patch(
            f"/auth/users/{user['id']}/role", json={"role": role}, headers=admin["headers"]
        ).status_code

    assert set_role(uploader, "reviewer") == 200
    assert set_role(admin, "uploader") == 409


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
                "CREATE TABLE users (id UUID PRIMARY KEY)",
                "CREATE TABLE documents (id UUID PRIMARY KEY, status documentstatus)",
                "CREATE TABLE document_fields (id UUID PRIMARY KEY)",
                "INSERT INTO documents VALUES (gen_random_uuid(), 'approved')",
            ):
                conn.execute(text(statement))
        initialize_schema(old)
        initialize_schema(old)  # and again: must be repeatable
        with old.connect() as conn:
            # "Approved" without an admin is reopened, once, and on the record.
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
