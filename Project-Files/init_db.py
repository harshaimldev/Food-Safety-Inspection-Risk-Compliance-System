"""Create the database and load the dataset.  Run:  python init_db.py data/inspections.csv"""
import sys

import db
import features as F

csv = sys.argv[1] if len(sys.argv) > 1 else "data/sample_inspections.csv"
raw = F.load_raw(csv)
conn = db.init_db(reset=True)
print("Loaded:", db.ingest(raw, conn))
db.seed_users(conn)
print("Users created: inspector1 / inspector123, manager1 / manager123  (change these before deployment)")
