"""Normalising customer-supplied text before it can reach the database.

PostgreSQL's `text`/`varchar` and `jsonb` cannot store a NUL (0x00) byte — not
"should not", *cannot*: the driver refuses the parameter outright. JSON can
carry one perfectly well (`"\\u0000"` is valid), so any client can put one in a
request body, and three endpoints took customer text straight through to an
INSERT: the chat message, the signup name, and the conversation title.

The failure that produced was worse than the input. psycopg raised a
`DataError`, which is a `SQLAlchemyError`, which the handler in `app.main`
turns into `503 Database unavailable` — so a malformed field was reported to
the customer as "our database is down", and logged at ERROR as a database
outage. That is a false alarm on the one signal that should always mean
something is actually wrong with the server, and it is raised by anyone who
sends a byte.

So the byte is removed at the edge, by the schema, rather than being validated
for in each endpoint. A NUL in a support message is never content — it is a
client bug or someone probing — and dropping it keeps the rest of a legitimate
message working, where a rejection would lose it. Nothing else is touched:
tabs, newlines and every other control character store fine, and a chat
message is meant to carry them.
"""

from typing import Annotated

from pydantic import BeforeValidator

NUL = "\x00"


def strip_nul(value: str) -> str:
    """Remove NUL bytes. Anything that is not a string is passed through
    untouched, so Pydantic still reports a wrong *type* as a type error rather
    than this raising an unhelpful one first."""
    if not isinstance(value, str):
        return value
    return value.replace(NUL, "")


# A string that is safe to store. Declared as a type so that a field added
# later gets the guarantee by using it, rather than by someone remembering to
# repeat the check — the same reasoning as `get_conversation_for_user`
# enforcing ownership in the query.
StorableText = Annotated[str, BeforeValidator(strip_nul)]
