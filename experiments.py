import sqlite3
from contextlib import closing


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
