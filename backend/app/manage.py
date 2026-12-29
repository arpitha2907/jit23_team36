"""Server-side account management.

Registration always creates an uploader, so the first admin has to be made
by someone with access to the server:

    docker compose exec backend python -m app.manage set-role you@example.com admin

After that, admins change roles from the app's Users page.
"""
import argparse
import sys

from sqlalchemy import func

from app.db import models
from app.db.database import SessionLocal, initialize_schema


def set_role(db, email: str, role: str) -> bool:
    user = (
        db.query(models.User)
        .filter(func.lower(models.User.email) == email.strip().lower())
        .first()
    )
    if user is None:
        return False
    user.role = models.UserRole(role)
    db.commit()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.manage")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("set-role", help="change a registered user's role")
    command.add_argument("email")
    command.add_argument("role", choices=[r.value for r in models.UserRole])
    args = parser.parse_args()

    initialize_schema()
    with SessionLocal() as db:
        if not set_role(db, args.email, args.role):
            print(f"No account for {args.email}. Register in the app first.", file=sys.stderr)
            return 1
    print(f"{args.email} is now {args.role}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
