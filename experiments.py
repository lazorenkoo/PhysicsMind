import sqlite3
from contextlib import closing
from pathlib import Path


def save_run(weights, epochs, seed, learning_rate, batch_size, test_id,
             hits, total, fixed_hits, random_rate, database="experiments.sqlite3"):
    with closing(sqlite3.connect(database)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                created TEXT DEFAULT CURRENT_TIMESTAMP,
                weights TEXT NOT NULL,
                epochs INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                learning_rate REAL NOT NULL,
                batch_size INTEGER NOT NULL,
                test_id TEXT NOT NULL,
                hits INTEGER NOT NULL,
                total INTEGER NOT NULL CHECK (total > 0),
                fixed_hits INTEGER NOT NULL,
                random_rate REAL NOT NULL
            )
        """)
        row = db.execute("""
            INSERT INTO runs (
                weights, epochs, seed, learning_rate, batch_size, test_id,
                hits, total, fixed_hits, random_rate
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (str(weights), epochs, seed, learning_rate, batch_size, test_id,
              hits, total, fixed_hits, random_rate))
        db.commit()
        return row.lastrowid


def history(database="experiments.sqlite3"):
    if not Path(database).is_file():
        return []
    with closing(sqlite3.connect(database)) as db:
        db.row_factory = sqlite3.Row
        return db.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()


def training_series(database="experiments.sqlite3", run_id=None):
    rows = history(database)
    if not rows:
        raise ValueError("No experiments yet. Run benchmark.py first.")

    selected = rows[0]
    if run_id is not None:
        for row in rows:
            if row["id"] == run_id:
                selected = row
                break
        else:
            raise ValueError("Unknown checkpoint ID")

    folder = Path(selected["weights"]).parent
    series = []
    for row in rows:
        if Path(row["weights"]).parent == folder and row["test_id"] == selected["test_id"]:
            series.append(row)
    return sorted(series, key=lambda row: row["epochs"])


def show_history(database="experiments.sqlite3"):
    rows = history(database)
    if not rows:
        print("No experiments yet. Run benchmark.py first.")
        return

    print(" ID  Epoch    Hits     Model    Fixed   Random  Test set      Weights")
    for row in rows:
        total = row["total"]
        hits = row["hits"]
        print(f"{row['id']:3}  {row['epochs']:5}  {hits:3}/{total:<3}  "
              f"{hits / total:7.1%}  {row['fixed_hits'] / total:7.1%}  "
              f"{row['random_rate']:7.1%}  {row['test_id'][:12]}  {row['weights']}")


if __name__ == "__main__":
    show_history()
