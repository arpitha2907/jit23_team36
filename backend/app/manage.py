"""Server-side account management.

Registration always creates an editor, so the first approver has to be made
by someone with access to the server:

    docker compose exec backend python -m app.manage set-role you@example.com approver

After that, approvers change roles from the app's Users page.

The Docker image also runs `fail-interrupted` before each server start.
"""
import argparse
import sys
from datetime import timedelta

from app.db import models
from app.db.database import SessionLocal, initialize_schema
from app.services.accounts import AmbiguousEmail, find_user
from app.services.recovery import fail_abandoned


def set_role(db, email: str, role: str) -> models.User | None:
    user = find_user(db, email)
    if user is not None:
        user.role = models.UserRole(role)
        db.commit()
    return user


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.manage")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("set-role", help="change a registered user's role")
    command.add_argument("email")
    command.add_argument("role", choices=[r.value for r in models.UserRole])
    commands.add_parser(
        "fail-interrupted",
        help="mark documents a stopped server left unfinished as failed (only while it is stopped)",
    )
    args = parser.parse_args()

    initialize_schema()
    with SessionLocal() as db:
        if args.command == "fail-interrupted":
            count = fail_abandoned(db, older_than=timedelta(0))
            if count:
                print(f"Marked {count} interrupted document(s) as failed")
            return 0
        try:
            user = set_role(db, args.email, args.role)
        except AmbiguousEmail as exc:
            print(exc, file=sys.stderr)
            return 1
        if user is None:
            print(f"No account for {args.email}. Register in the app first.", file=sys.stderr)
            return 1
        print(f"{user.email} ({user.id}) is now {user.role.value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
