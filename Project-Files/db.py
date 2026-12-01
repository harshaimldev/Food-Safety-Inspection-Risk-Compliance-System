"""SQLite database: schema, loading the dataset, seed users."""
import os
import sqlite3

import pandas as pd
from werkzeug.security import generate_password_hash

import features as F

DB_PATH = os.environ.get("DB_PATH", "app.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('inspector','manager','restaurant')));
CREATE TABLE IF NOT EXISTS establishments(
  camis INTEGER PRIMARY KEY, dba TEXT, boro TEXT, zipcode TEXT, area TEXT, cuisine TEXT, latitude REAL, longitude REAL);
CREATE INDEX IF NOT EXISTS ix_est_boro_area ON establishments(boro, area);
CREATE TABLE IF NOT EXISTS inspections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, camis INTEGER NOT NULL REFERENCES establishments(camis),
  inspection_date TEXT NOT NULL, score INTEGER, grade TEXT, risk_label TEXT,
  violation_count INTEGER, critical_count INTEGER, UNIQUE(camis, inspection_date));
CREATE INDEX IF NOT EXISTS ix_insp_camis ON inspections(camis);
CREATE TABLE IF NOT EXISTS violations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, inspection_id INTEGER NOT NULL REFERENCES inspections(id),
  code TEXT, description TEXT, critical INTEGER);
CREATE INDEX IF NOT EXISTS ix_viol_insp ON violations(inspection_id);
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, camis INTEGER, user_id INTEGER, model_used TEXT, model_version TEXT,
  risk TEXT, probability REAL, note TEXT, factors TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS flags(
  id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER, user_id INTEGER, comment TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS login_attempts(
  username TEXT NOT NULL, ip TEXT NOT NULL, attempted_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_login_attempts_time ON login_attempts(username, ip, attempted_at);
CREATE TABLE IF NOT EXISTS restaurant_accounts(user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, camis INTEGER NOT NULL REFERENCES establishments(camis));
CREATE TABLE IF NOT EXISTS violation_reports(
 id INTEGER PRIMARY KEY AUTOINCREMENT, violation_id INTEGER NOT NULL UNIQUE REFERENCES violations(id) ON DELETE CASCADE,
 inspection_id INTEGER NOT NULL REFERENCES inspections(id) ON DELETE CASCADE, camis INTEGER NOT NULL REFERENCES establishments(camis),
 status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('historical_review','open','submitted_for_verification','verified_resolved','rejected','reinspection_required')),
 source TEXT NOT NULL DEFAULT 'inspection', created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_reports_camis_status ON violation_reports(camis,status);
CREATE TABLE IF NOT EXISTS corrective_actions(
 id INTEGER PRIMARY KEY AUTOINCREMENT, report_id INTEGER NOT NULL REFERENCES violation_reports(id) ON DELETE CASCADE,
 submitted_by INTEGER NOT NULL REFERENCES users(id), description TEXT NOT NULL, evidence_filename TEXT,
 status TEXT NOT NULL DEFAULT 'submitted' CHECK(status IN ('submitted','verified_resolved','rejected','reinspection_required')),
 submitted_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_actions_report ON corrective_actions(report_id,submitted_at);
CREATE TABLE IF NOT EXISTS verification_records(
 id INTEGER PRIMARY KEY AUTOINCREMENT, action_id INTEGER NOT NULL REFERENCES corrective_actions(id),
 inspector_id INTEGER NOT NULL REFERENCES users(id), decision TEXT NOT NULL CHECK(decision IN ('verified_resolved','rejected','reinspection_required')),
 notes TEXT, verified_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_verifications_action ON verification_records(action_id);
"""


def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    return conn


def init_db(reset=False):
    if reset and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = get_db()
    # Migrate an older users table before creating new foreign-key references.
    existing = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='users'").fetchone()
    if existing and "'restaurant'" not in existing[0]:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("PRAGMA legacy_alter_table=ON")
        conn.execute("ALTER TABLE users RENAME TO users_old")
        conn.execute("CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('inspector','manager','restaurant'))) ")
        conn.execute("INSERT INTO users(id,username,password_hash,role) SELECT id,username,password_hash,role FROM users_old")
        conn.execute("DROP TABLE users_old")
        conn.execute("PRAGMA legacy_alter_table=OFF")
        conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def seed_users(conn):
    # CHANGE THESE PASSWORDS before real deployment
    for u, pw, role in (("inspector1", "inspector123", "inspector"), ("manager1", "manager123", "manager"),
                        ("restaurant1", "restaurant123", "restaurant")):
        conn.execute("INSERT OR IGNORE INTO users(username, password_hash, role) VALUES (?,?,?)",
                     (u, generate_password_hash(pw), role))
    restaurant = conn.execute("SELECT id FROM users WHERE username='restaurant1'").fetchone()
    first_est = conn.execute("SELECT DISTINCT e.camis FROM establishments e JOIN inspections i ON i.camis=e.camis JOIN violations v ON v.inspection_id=i.id ORDER BY e.camis LIMIT 1").fetchone()
    if restaurant and first_est:
        conn.execute("INSERT OR IGNORE INTO restaurant_accounts(user_id,camis) VALUES (?,?)", (restaurant[0], first_est[0]))
    conn.execute("INSERT OR IGNORE INTO violation_reports(violation_id,inspection_id,camis,status,source) "
                 "SELECT v.id,v.inspection_id,i.camis,'historical_review','historical_import' FROM violations v JOIN inspections i ON i.id=v.inspection_id")
    conn.commit()


def _n(x):
    return None if pd.isna(x) else x


def _zip(z):
    if pd.isna(z):
        return None
    try:
        return str(int(float(z)))
    except (ValueError, TypeError):
        return str(z)


def ingest(raw, conn, source="historical_import"):
    """Upsert uploaded inspections without deleting older records absent from partial uploads.


    Re-uploading the same CAMIS/date updates inspection aggregates and adds only unseen violation signatures.
    Existing violation IDs and linked compliance audit trails are preserved.
    """
    est = F.to_establishments(raw)
    ins = F.to_inspections(raw).rename(columns={"INSPECTION DATE": "idate"})
    savepoint = "upload_batch"
    conn.execute(f"SAVEPOINT {savepoint}")
    try:
        conn.executemany(
            "INSERT INTO establishments(camis,dba,boro,zipcode,area,cuisine,latitude,longitude) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(camis) DO UPDATE SET dba=excluded.dba, boro=excluded.boro, zipcode=excluded.zipcode, "
            "area=excluded.area, cuisine=excluded.cuisine, latitude=excluded.latitude, longitude=excluded.longitude",
            [(int(r.CAMIS), _n(r.DBA), _n(r.BORO), _zip(r.ZIPCODE), _n(r.AREA), _n(r.CUISINE), _n(r.Latitude), _n(r.Longitude))
             for r in est.itertuples()])

        conn.executemany(
            "INSERT INTO inspections(camis, inspection_date, score, grade, risk_label, violation_count, critical_count) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(camis, inspection_date) DO UPDATE SET score=excluded.score, "
            "grade=excluded.grade, risk_label=excluded.risk_label, violation_count=excluded.violation_count, "
            "critical_count=excluded.critical_count",
            [(int(r.CAMIS), r.idate.strftime("%Y-%m-%d"), None if pd.isna(r.SCORE) else int(r.SCORE), r.GRADE,
              "Higher-risk" if r.is_high else "Lower-risk", int(r.violation_count), int(r.critical_count))
             for r in ins.itertuples()])

        ids = pd.read_sql("SELECT id, camis, inspection_date FROM inspections", conn)
        v = raw[["CAMIS", "INSPECTION DATE", "VIOLATION CODE", "VIOLATION DESCRIPTION", "CRITICAL FLAG"]].dropna(
            subset=["VIOLATION CODE"]).copy()
        v["inspection_date"] = v["INSPECTION DATE"].dt.strftime("%Y-%m-%d")
        v = v.merge(ids, left_on=["CAMIS", "inspection_date"], right_on=["camis", "inspection_date"])
        # Preserve violation IDs and any linked corrective-action audit trail on re-upload.
        # Add only signatures not already present for the same inspection.
        existing = {(int(r[0]), str(r[1]), str(r[2]), int(r[3] or 0)) for r in conn.execute(
            "SELECT inspection_id,code,description,critical FROM violations")}
        new_violations = []
        for a, b, c, d in zip(v["id"], v["VIOLATION CODE"], v["VIOLATION DESCRIPTION"], v["CRITICAL FLAG"]):
            item = (int(a), str(b), str(c), int(d == "Critical"))
            if item not in existing:
                new_violations.append(item)
                existing.add(item)
        conn.executemany(
            "INSERT INTO violations(inspection_id, code, description, critical) VALUES (?,?,?,?)", new_violations)
        initial_status = "historical_review" if source == "historical_import" else "open"
        conn.executemany("INSERT OR IGNORE INTO violation_reports(violation_id,inspection_id,camis,status,source) VALUES (?,?,?,?,?)",
                         [(int(row[0]), int(row[1]), int(row[2]), initial_status, source) for row in conn.execute(
                             "SELECT v.id,v.inspection_id,i.camis FROM violations v JOIN inspections i ON i.id=v.inspection_id "
                             "LEFT JOIN violation_reports r ON r.violation_id=v.id WHERE r.id IS NULL")])
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        conn.commit()
        return {"establishments": int(len(est)), "inspections": int(len(ins)), "violations": int(len(v)),
                "inserted_or_updated": int(len(ins)), "history_preserved": True}
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        conn.rollback()
        raise
