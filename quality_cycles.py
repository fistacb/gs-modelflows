"""Opt-in, response-scoped correction budget. Use one database per workflow."""
import argparse
import sqlite3
from pathlib import Path
from contextlib import closing

LIMIT = 3


def reserve(database, turn, batch):
    if not turn.strip() or not batch.strip():
        raise ValueError("Both response and batch IDs are required")
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempts (turn TEXT, batch TEXT, PRIMARY KEY(turn,batch))")
        count = db.execute("SELECT count(*) FROM attempts WHERE turn=?", (turn,)).fetchone()[0]
        if count >= LIMIT:
            raise RuntimeError("Three correction cycles used. Keep the best verified result and report.")
        try:
            db.execute("INSERT INTO attempts VALUES (?,?)", (turn,batch))
        except sqlite3.IntegrityError as e:
            raise RuntimeError("Batch already started. Do not repeat it.") from e
        db.commit()
        return count + 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("response")
    cli.add_argument("batch")
    cli.add_argument("--db", type=Path, default=Path("work/quality/cycles.sqlite"))
    args = cli.parse_args()
    try:
        print(f"{reserve(args.db,args.response,args.batch)}/{LIMIT}")
    except (RuntimeError, ValueError) as exc:
        cli.error(str(exc))
