import sqlite3

conn = sqlite3.connect("db/finsight.db")
cursor = conn.cursor()

# List tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()

print("Tables:")
for t in tables:
    print("-", t[0])

print("\nRow counts:")
for t in tables:
    table = t[0]
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    print(f"{table}: {count}")

conn.close()