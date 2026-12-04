"""Re-run memory extraction for exchanges that never completed it.

    python scripts/backfill_memories.py [--limit N] [--dry-run]

Memory extraction runs after the reply has been sent, as a background task, so
that the customer does not wait on it. The cost of that is a window: a process
restarted or killed between sending a reply and finishing extraction leaves an
exchange nobody will ever learn from. A Gemini outage leaves the same gap.

Assistant messages carry a `memory_extracted` flag for exactly this reason, and
this script is the other half of it — it finds the ones without it and tries
again. Only turns that actually produced an answer are considered: a
deflection, a handover, a failed generation and a pleasantry were never
candidates, so their missing flag is correct rather than unfinished.

Safe to re-run. The deduplicator already drops facts the customer's store
holds, so an exchange processed twice stores nothing the second time.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.chat import LEARNABLE_OUTCOMES  # noqa: E402
from app.database.connection import SessionLocal  # noqa: E402
from app.database.repositories import messages as message_repo  # noqa: E402
from app.memory import ingest  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="how many exchanges to process in this run (default: 100)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be processed without calling Gemini or writing",
    )
    args = parser.parse_args()

    with SessionLocal() as db:
        pending = message_repo.pending_memory_extractions(
            db, limit=args.limit, outcomes=LEARNABLE_OUTCOMES
        )

    if not pending:
        print("Nothing pending: every answered exchange has been considered.")
        return 0

    if args.dry_run:
        print(f"{len(pending)} exchange(s) pending extraction:")
        for exchange in pending:
            print(f"  message {exchange.message_id} (user {exchange.user_id})")
        return 0

    attempted = 0
    stored = 0
    for exchange in pending:
        result = ingest.remember_exchange(
            str(exchange.user_id),
            exchange.user_message,
            exchange.assistant_message,
        )
        if not result.attempted:
            # Left unmarked on purpose, so the next run picks it up again.
            # Stopping here rather than grinding through the rest: if the model
            # is unreachable, every remaining exchange will fail the same way
            # and there is no point burning the attempts.
            print(
                f"Extraction could not run for message {exchange.message_id}; "
                f"stopping. {attempted} processed, {stored} fact(s) stored."
            )
            return 1
        attempted += 1
        stored += result.stored
        with SessionLocal() as db:
            message_repo.mark_memory_extracted(db, exchange.message_id)

    print(f"Processed {attempted} exchange(s); stored {stored} new fact(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
