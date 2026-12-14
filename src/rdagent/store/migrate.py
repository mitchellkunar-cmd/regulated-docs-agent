"""Apply the database migrations: python -m rdagent.store.migrate"""

from rdagent.store.pg import migrate

if __name__ == "__main__":
    applied = migrate()
    print("applied: " + (", ".join(applied) if applied else "nothing (up to date)"))
