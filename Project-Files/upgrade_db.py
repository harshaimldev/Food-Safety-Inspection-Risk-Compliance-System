"""Upgrade an existing app.db in place and seed the demo restaurant account.
Run from the project folder: python upgrade_db.py
This does NOT delete the existing database or inspection history.
"""
import db

conn = db.init_db(reset=False)
db.seed_users(conn)
print("Database upgraded in place. Existing inspection history was preserved.")
print("Demo restaurant login: restaurant1 / restaurant123")
conn.close()
