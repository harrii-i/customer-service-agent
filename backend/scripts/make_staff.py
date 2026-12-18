"""Grant or revoke support-staff access for an existing account.

    python scripts/make_staff.py person@example.com
    python scripts/make_staff.py person@example.com --revoke

Staff can open the support inbox and read and answer conversations the AI
agent has handed to a human. There is deliberately no API for this: an
endpoint that grants it is an endpoint someone can find. Whoever can run this
script already has the database credentials, which is the right bar.

The account must already exist — sign up through the app first. The change
takes effect on the person's next request; there is no session to refresh.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.connection import SessionLocal  # noqa: E402
from app.database.repositories import users as user_repo  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email", help="the account's email address")
    parser.add_argument(
        "--revoke", action="store_true", help="remove staff access instead"
    )
    args = parser.parse_args()

    with SessionLocal() as db:
        user = user_repo.get_by_email(db, args.email)
        if user is None:
            print(f"No account for {args.email}. Sign up in the app first.")
            return 1
        grant = not args.revoke
        if user.is_staff == grant:
            print(f"{user.email} is already {'staff' if grant else 'not staff'}.")
            return 0
        user_repo.set_staff(db, user, grant)
        print(f"{user.email}: staff access {'granted' if grant else 'revoked'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
