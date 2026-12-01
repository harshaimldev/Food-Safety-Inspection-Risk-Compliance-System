"""Flask backend: login + roles, search, history, risk prediction (with model router), flags, dashboard, upload."""
import json
import os
import secrets
import warnings
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from flask import Flask, g, jsonify, redirect, render_template, request, session, send_file, send_from_directory
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import db
import features as F
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from io import BytesIO
from xml.sax.saxutils import escape

app = Flask(__name__)
secret = os.environ.get("SECRET_KEY")
if not secret:
    if os.environ.get("APP_ENV", "development").lower() == "production":
        raise RuntimeError("SECRET_KEY must be configured in production")
    secret = "local-development-only-" + secrets.token_hex(24)
    warnings.warn("Using temporary development SECRET_KEY; sessions reset when app restarts.", RuntimeWarning)
app.secret_key = secret
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                 SESSION_COOKIE_SECURE=os.environ.get("HTTPS_ONLY", "0") == "1", MAX_CONTENT_LENGTH=10 * 1024 * 1024, UPLOAD_FOLDER=os.path.join(os.path.dirname(__file__), "uploads", "evidence"))

# ---------------- trained models (loaded once) ----------------
MODELS = {}


def load_models():
    MODELS.clear()
    try:
        MODELS["A"] = joblib.load("models/model_a.joblib")
        MODELS["B"] = joblib.load("models/model_b.joblib")
        MODELS["meta"] = json.load(open("models/metrics.json"))
    except Exception as e:                               # FR-2.4: app still works without models
        MODELS.clear()
        print("Models not loaded, baseline fallback active:", e)


load_models()


def csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


@app.before_request
def protect_unsafe_requests():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        expected = session.get("csrf_token")
        supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
        if not expected or not supplied or not secrets.compare_digest(expected, supplied):
            return jsonify(error="CSRF validation failed. Refresh the page and retry."), 400


def conn():
    if "db" not in g:
        g.db = db.get_db()
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


# ---------------- authentication + role-based access (NFR-2) ----------------
def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if "uid" not in session:
            if request.path.startswith("/api/"):
                return jsonify(error="Login required"), 401
            return redirect("/login")
        return f(*a, **k)
    return w


def role_required(role):
    def deco(f):
        @wraps(f)
        @login_required
        def w(*a, **k):
            if session.get("role") != role:
                return jsonify(error=f"{role} access only"), 403
            return f(*a, **k)
        return w
    return deco


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        u, pw = request.form.get("username", "").strip()[:120], request.form.get("password", "")
        ip = request.remote_addr or "unknown"
        attempts = conn().execute("SELECT COUNT(*) FROM login_attempts WHERE username=? AND ip=? "
                                "AND attempted_at >= datetime('now','-15 minutes')", (u, ip)).fetchone()[0]
        if attempts >= 5:
            error = "Too many failed attempts. Try again in 15 minutes."
        else:
            row = conn().execute("SELECT * FROM users WHERE username=?", (u,)).fetchone()
            if row and check_password_hash(row["password_hash"], pw):
                conn().execute("DELETE FROM login_attempts WHERE username=? AND ip=?", (u, ip))
                conn().commit()
                session.clear()
                session.update(uid=row["id"], user=row["username"], role=row["role"])
                return redirect("/")
            conn().execute("INSERT INTO login_attempts(username,ip) VALUES (?,?)", (u, ip))
            conn().commit()
            error = "Wrong username or password."
    return render_template("login.html", error=error, csrf_token=csrf_token())


@app.post("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session["user"], role=session["role"], csrf_token=csrf_token())


# ---------------- search + history (FR-1.1, FR-1.3) ----------------
@app.get("/api/options")
@login_required
def options():
    c = conn()
    return jsonify(boros=[r[0] for r in c.execute("SELECT DISTINCT boro FROM establishments ORDER BY boro")],
                   cuisines=[r[0] for r in c.execute("SELECT DISTINCT cuisine FROM establishments ORDER BY cuisine")])


SORTS = {   # whitelist: the sort key from the browser is never put into SQL directly
    "name": "dba COLLATE NOCASE ASC",
    "risk": "(last_risk = 'Higher-risk') DESC, dba COLLATE NOCASE ASC",
    "grade": "CASE last_grade WHEN 'Closed' THEN 0 WHEN 'C' THEN 1 WHEN 'B' THEN 2 WHEN 'Z' THEN 3 WHEN 'P' THEN 3 "
             "WHEN 'N' THEN 3 WHEN 'A' THEN 4 ELSE 5 END, dba COLLATE NOCASE ASC",
    "oldest": "(last_date IS NULL) DESC, last_date ASC, dba COLLATE NOCASE ASC",
    "newest": "last_date DESC, dba COLLATE NOCASE ASC",
    "most": "n_inspections DESC, dba COLLATE NOCASE ASC",
}


@app.get("/api/areas")
@login_required
def areas():
    rows = conn().execute("SELECT DISTINCT area FROM establishments WHERE boro=? AND area IS NOT NULL ORDER BY area",
                          (request.args.get("boro", ""),))
    return jsonify(areas=[r[0] for r in rows])


@app.get("/api/search")
@login_required
def search():
    q, boro, area = (request.args.get(k, "").strip() for k in ("q", "boro", "area"))
    order = SORTS.get(request.args.get("sort", "name"), SORTS["name"])
    w, p = ["1=1"], []
    if q:
        w.append("(e.dba LIKE ? OR e.zipcode LIKE ? OR e.area LIKE ? OR CAST(e.camis AS TEXT) LIKE ?)")
        p += [f"%{q}%"] * 4
    if boro:
        w.append("e.boro = ?")
        p.append(boro)
    if area:
        w.append("e.area = ?")
        p.append(area)
    where, c = " AND ".join(w), conn()
    total = c.execute(f"SELECT COUNT(*) FROM establishments e WHERE {where}", p).fetchone()[0]
    sql = f"""SELECT * FROM (SELECT e.camis, e.dba, e.boro, e.area, e.cuisine, e.zipcode,
      (SELECT grade FROM inspections i WHERE i.camis=e.camis ORDER BY inspection_date DESC LIMIT 1) AS last_grade,
      (SELECT risk_label FROM inspections i WHERE i.camis=e.camis ORDER BY inspection_date DESC LIMIT 1) AS last_risk,
      (SELECT MAX(inspection_date) FROM inspections i WHERE i.camis=e.camis) AS last_date,
      (SELECT COUNT(*) FROM inspections i WHERE i.camis=e.camis) AS n_inspections
      FROM establishments e WHERE {where}) ORDER BY {order} LIMIT 50"""
    return jsonify(total=total, results=[dict(r) for r in c.execute(sql, p).fetchall()])


@app.get("/api/establishment/<int:camis>")
@login_required
def detail(camis):
    c = conn()
    e = c.execute("SELECT * FROM establishments WHERE camis=?", (camis,)).fetchone()
    if e is None:
        return jsonify(error=f"Establishment {camis} not found"), 404           # FR-2.1
    insp = [dict(r) for r in c.execute(
        "SELECT * FROM inspections WHERE camis=? ORDER BY inspection_date DESC", (camis,))]
    viol = {}
    for r in c.execute("SELECT inspection_id, code, description, critical FROM violations WHERE inspection_id IN "
                       "(SELECT id FROM inspections WHERE camis=?)", (camis,)):
        viol.setdefault(r["inspection_id"], []).append(dict(r))
    for i in insp:
        i["violations"] = viol.get(i["id"], [])
    # API history is newest-first; compare recent inspections with the immediately preceding window.
    trend = {"status": "insufficient_history", "label": "Insufficient history for trend", "change": None}
    if len(insp) >= 4:
        recent = insp[:3]
        previous = insp[3:6]
        if previous:
            recent_avg = float(np.mean([x["violation_count"] or 0 for x in recent]))
            previous_avg = float(np.mean([x["violation_count"] or 0 for x in previous]))
            delta = recent_avg - previous_avg
            status = "improving" if delta < -0.5 else "deteriorating" if delta > 0.5 else "stable"
            trend = {"status": status, "label": status.replace("_", " ").title(),
                     "recent_average": round(recent_avg, 2), "previous_average": round(previous_avg, 2),
                     "change": round(delta, 2), "window": "last 3 vs preceding up to 3 inspections"}
    return jsonify(establishment=dict(e), inspections=insp, trend=trend)


@app.get("/api/report/<int:camis>.pdf")
@login_required
def establishment_report(camis):
    c = conn()
    e = c.execute("SELECT * FROM establishments WHERE camis=?", (camis,)).fetchone()
    if e is None:
        return jsonify(error="Establishment not found"), 404
    inspections = c.execute("SELECT * FROM inspections WHERE camis=? ORDER BY inspection_date DESC", (camis,)).fetchall()
    violations = {}
    for row in c.execute("SELECT inspection_id, code, description, critical FROM violations WHERE inspection_id IN "
                         "(SELECT id FROM inspections WHERE camis=?) ORDER BY critical DESC, code", (camis,)):
        violations.setdefault(row["inspection_id"], []).append(row)
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=letter, title=f"Inspection report - {e['dba']}")
    styles = getSampleStyleSheet()
    story = [Paragraph("Food Safety Inspection History Report", styles["Title"]),
              Paragraph("Decision-support record; not an enforcement determination.", styles["Italic"]), Spacer(1, 12),
              Paragraph(f"<b>Establishment:</b> {escape(str(e['dba'] or 'Unknown'))}", styles["BodyText"]),
              Paragraph(f"<b>City/area:</b> {escape(str(e['boro'] or 'Unknown'))} / {escape(str(e['area'] or 'Unknown'))}", styles["BodyText"]),
              Paragraph(f"<b>Cuisine:</b> {escape(str(e['cuisine'] or 'Unknown'))} &nbsp; <b>ID:</b> {camis}", styles["BodyText"]),
              Spacer(1, 10), Paragraph("Inspection History", styles["Heading2"])]
    table_data = [["Date", "Grade", "Score", "Violations", "Critical"]]
    for i in inspections:
        table_data.append([i["inspection_date"], str(i["grade"] or "-"), str(i["score"] if i["score"] is not None else "-"),
                           str(i["violation_count"] or 0), str(i["critical_count"] or 0)])
    table = Table(table_data, repeatRows=1, colWidths=[105, 65, 65, 85, 75])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f5f8b")),
                              ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
                              ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f2f4f6")]),
                              ("PADDING", (0,0), (-1,-1), 6)]))
    story.extend([table, Spacer(1, 12)])
    story.append(Paragraph("Violation Details", styles["Heading2"]))
    for inspection in inspections:
        story.append(Paragraph(f"<b>{escape(str(inspection['inspection_date']))} — Grade {escape(str(inspection['grade'] or '-'))}</b>", styles["BodyText"]))
        entries = violations.get(inspection["id"], [])
        if entries:
            for v in entries:
                prefix = "CRITICAL — " if v["critical"] else ""
                story.append(Paragraph(escape(prefix + str(v["description"] or v["code"] or "Violation")), styles["BodyText"]))
        else:
            story.append(Paragraph("No violation detail recorded for this inspection.", styles["BodyText"]))
        story.append(Spacer(1, 5))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Data and target limitations: inspection grades and recorded violations are historical administrative outcomes. They do not directly establish future foodborne harm. Verify source data before operational use.", styles["BodyText"]))
    doc.build(story)
    output.seek(0)
    return send_file(output, mimetype="application/pdf", as_attachment=True, download_name=f"inspection_report_{camis}.pdf")


# ---------------- risk prediction with model router (FR-2.x, NFR-3) ----------------
@app.post("/api/predict/<int:camis>")
@login_required
def predict(camis):
    c = conn()
    e = c.execute("SELECT * FROM establishments WHERE camis=?", (camis,)).fetchone()
    if e is None:
        return jsonify(error=f"Establishment {camis} not found"), 404           # FR-2.1
    hist = pd.read_sql("SELECT risk_label, violation_count, critical_count FROM inspections "
                       "WHERE camis=? ORDER BY inspection_date", c, params=(camis,))
    hist["is_high"] = (hist["risk_label"] == "Higher-risk").astype(int)
    use = "A" if len(hist) > 0 else "B"                  # ROUTER: has history -> Model A, otherwise Model B
    try:
        if "meta" not in MODELS:
            raise RuntimeError("models not loaded")
        X = F.history_row_for_next(hist, e["boro"], e["cuisine"]) if use == "A" else F.cold_row(e["boro"], e["cuisine"])
        pipe = MODELS[use]
        p = float(pipe.predict_proba(X)[0][1])
        threshold = float(MODELS.get("meta", {}).get("thresholds", {}).get(use, 0.5))
        risk = "Higher-risk" if p >= threshold else "Lower-risk"
        out = dict(risk=risk, probability=round(p, 4), threshold=round(threshold, 4),
                   factors=F.explain(pipe, X), model_used=use,
                   model_version=MODELS["meta"]["versions"][use], note="Model probability for higher-risk class; calibration limitations apply")
    except Exception:                                    # FR-2.4: never an empty result
        out = dict(risk="Lower-risk", probability=None, factors=[], model_used="baseline",
                   model_version="baseline-v1", note="Estimate only: prediction service unavailable, "
                                                      "showing the Level 0 baseline.")
    # Compliance context is a separate, transparent operational overlay. It is NOT fed into
    # the trained model because this sample dataset contains no verified corrective-action labels.
    compliance = c.execute("SELECT COUNT(*) AS open_count, SUM(CASE WHEN v.critical=1 THEN 1 ELSE 0 END) AS critical_open "
                           "FROM violation_reports r JOIN violations v ON v.id=r.violation_id "
                           "WHERE r.camis=? AND r.status IN ('open','rejected','reinspection_required','submitted_for_verification')", (camis,)).fetchone()
    out["compliance_context"] = {"open_cases": int(compliance["open_count"] or 0),
                                 "critical_open_cases": int(compliance["critical_open"] or 0),
                                 "label": "Needs compliance attention" if (compliance["open_count"] or 0) else "No open compliance cases",
                                 "note": "Separate workflow indicator; not included in ML probability or trained model features."}
    cur = c.execute("INSERT INTO predictions(camis,user_id,model_used,model_version,risk,probability,note,factors)"
                    " VALUES (?,?,?,?,?,?,?,?)", (camis, session["uid"], out["model_used"], out["model_version"],
                                                  out["risk"], out["probability"], out["note"], json.dumps(out["factors"])))
    c.commit()
    out.update(prediction_id=cur.lastrowid, n_inspections=len(hist))
    return jsonify(out)


@app.post("/api/flag")
@login_required
def flag():
    d = request.get_json(force=True, silent=True) or {}
    if not d.get("prediction_id"):
        return jsonify(error="prediction_id required"), 400
    prediction = conn().execute("SELECT id FROM predictions WHERE id=?", (d["prediction_id"],)).fetchone()
    if prediction is None:
        return jsonify(error="prediction not found"), 404
    conn().execute("INSERT INTO flags(prediction_id,user_id,comment) VALUES (?,?,?)",
                   (d["prediction_id"], session["uid"], (d.get("comment") or "")[:500]))
    conn().commit()
    return jsonify(ok=True)


@app.post("/api/establishments")
@login_required
def register():
    d = request.get_json(force=True, silent=True) or {}
    dba, boro, cuisine = ((d.get(k) or "").strip() for k in ("dba", "boro", "cuisine"))
    if not (dba and boro and cuisine):
        return jsonify(error="Name, borough/city and cuisine are required."), 400
    c = conn()
    camis = c.execute("SELECT COALESCE(MAX(camis),0)+1 FROM establishments").fetchone()[0]
    c.execute("INSERT INTO establishments(camis,dba,boro,zipcode,area,cuisine) VALUES (?,?,?,?,?,?)",
              (camis, dba.upper(), boro, (d.get("zipcode") or "").strip() or None,
               (d.get("area") or "").strip() or None, cuisine))
    c.commit()
    return jsonify(camis=camis), 201


# ---------------- violation reporting and compliance workflow ----------------
ALLOWED_EVIDENCE = {"png", "jpg", "jpeg", "webp", "pdf"}


def _case_query(where="1=1", params=()):
    return conn().execute(
        "SELECT r.id AS report_id,r.status,r.source,r.created_at,i.inspection_date,e.camis,e.dba,e.boro,"
        "v.code,v.description,v.critical,ca.id AS action_id,ca.description AS action_description,"
        "ca.evidence_filename,ca.status AS action_status,ca.submitted_at,"
        "(SELECT vr.decision FROM verification_records vr JOIN corrective_actions ax ON ax.id=vr.action_id "
        "WHERE ax.report_id=r.id ORDER BY vr.verified_at DESC LIMIT 1) AS last_decision "
        "FROM violation_reports r JOIN violations v ON v.id=r.violation_id "
        "JOIN inspections i ON i.id=r.inspection_id JOIN establishments e ON e.camis=r.camis "
        "LEFT JOIN corrective_actions ca ON ca.id=(SELECT id FROM corrective_actions x WHERE x.report_id=r.id ORDER BY x.submitted_at DESC LIMIT 1) "
        f"WHERE {where} ORDER BY CASE r.status WHEN 'submitted_for_verification' THEN 0 WHEN 'open' THEN 1 ELSE 2 END, i.inspection_date DESC", params)


@app.get("/api/compliance/my-cases")
@role_required("restaurant")
def compliance_my_cases():
    mapping = conn().execute("SELECT camis FROM restaurant_accounts WHERE user_id=?", (session["uid"],)).fetchone()
    if not mapping:
        return jsonify(error="This restaurant account is not linked to an establishment."), 404
    rows = _case_query("r.camis=?", (mapping["camis"],)).fetchall()
    return jsonify(establishment=dict(conn().execute("SELECT camis,dba,boro FROM establishments WHERE camis=?", (mapping["camis"],)).fetchone()),
                   cases=[dict(x) for x in rows])


@app.post("/api/compliance/cases/<int:report_id>/actions")
@role_required("restaurant")
def compliance_submit_action(report_id):
    mapping = conn().execute("SELECT camis FROM restaurant_accounts WHERE user_id=?", (session["uid"],)).fetchone()
    if not mapping:
        return jsonify(error="Restaurant account is not linked to an establishment."), 404
    report = conn().execute("SELECT * FROM violation_reports WHERE id=? AND camis=?", (report_id, mapping["camis"])).fetchone()
    if not report:
        return jsonify(error="Violation report not found for this restaurant."), 404
    if report["status"] in ("submitted_for_verification", "verified_resolved"):
        return jsonify(error="This case is already submitted or verified resolved."), 409
    description = (request.form.get("description") or "").strip()[:2000]
    if len(description) < 10:
        return jsonify(error="Describe the corrective action in at least 10 characters."), 400
    evidence = request.files.get("evidence")
    stored = None
    if evidence and evidence.filename:
        filename = secure_filename(evidence.filename)
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EVIDENCE:
            return jsonify(error="Evidence must be PNG, JPG, WEBP, or PDF."), 400
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        stored = secrets.token_hex(16) + "." + ext
        evidence.save(os.path.join(app.config["UPLOAD_FOLDER"], stored))
    c = conn()
    cur = c.execute("INSERT INTO corrective_actions(report_id,submitted_by,description,evidence_filename) VALUES (?,?,?,?)",
                    (report_id, session["uid"], description, stored))
    c.execute("UPDATE violation_reports SET status='submitted_for_verification',updated_at=CURRENT_TIMESTAMP WHERE id=?", (report_id,))
    c.commit()
    return jsonify(ok=True, action_id=cur.lastrowid, status="submitted_for_verification"), 201


@app.get("/api/compliance/queue")
@role_required("inspector")
def compliance_queue():
    rows = _case_query("r.status IN ('open','submitted_for_verification','rejected','reinspection_required')").fetchall()
    return jsonify(cases=[dict(x) for x in rows])


@app.post("/api/compliance/actions/<int:action_id>/verify")
@role_required("inspector")
def compliance_verify(action_id):
    d = request.get_json(silent=True) or {}
    decision = d.get("decision")
    if decision not in ("verified_resolved", "rejected", "reinspection_required"):
        return jsonify(error="Choose verified_resolved, rejected, or reinspection_required."), 400
    c = conn()
    action = c.execute("SELECT a.*,r.id AS report_id FROM corrective_actions a JOIN violation_reports r ON r.id=a.report_id WHERE a.id=?", (action_id,)).fetchone()
    if not action:
        return jsonify(error="Corrective action not found."), 404
    if action["status"] != "submitted":
        return jsonify(error="This corrective action has already been reviewed."), 409
    notes = (d.get("notes") or "").strip()[:1000]
    c.execute("INSERT INTO verification_records(action_id,inspector_id,decision,notes) VALUES (?,?,?,?)",
              (action_id, session["uid"], decision, notes))
    c.execute("UPDATE corrective_actions SET status=? WHERE id=?", (decision, action_id))
    c.execute("UPDATE violation_reports SET status=?,updated_at=CURRENT_TIMESTAMP WHERE id=?", (decision, action["report_id"]))
    c.commit()
    return jsonify(ok=True, status=decision)


@app.get("/api/compliance/evidence/<filename>")
@login_required
def compliance_evidence(filename):
    row = conn().execute("SELECT r.camis FROM corrective_actions a JOIN violation_reports r ON r.id=a.report_id WHERE a.evidence_filename=?", (filename,)).fetchone()
    if not row:
        return jsonify(error="Evidence not found."), 404
    if session.get("role") == "restaurant":
        own = conn().execute("SELECT camis FROM restaurant_accounts WHERE user_id=?", (session["uid"],)).fetchone()
        if not own or own["camis"] != row["camis"]:
            return jsonify(error="Access denied."), 403
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=False)


@app.post("/api/compliance/accounts")
@role_required("manager")
def create_restaurant_account():
    d = request.get_json(silent=True) or {}
    username = (d.get("username") or "").strip()[:80]
    password = d.get("password") or ""
    try:
        camis = int(d.get("camis"))
    except (TypeError, ValueError):
        return jsonify(error="A valid establishment ID is required."), 400
    if len(username) < 4 or len(password) < 8:
        return jsonify(error="Username must be at least 4 characters and password at least 8 characters."), 400
    c = conn()
    if not c.execute("SELECT 1 FROM establishments WHERE camis=?", (camis,)).fetchone():
        return jsonify(error="Establishment not found."), 404
    try:
        cur = c.execute("INSERT INTO users(username,password_hash,role) VALUES (?,?, 'restaurant')",
                        (username, generate_password_hash(password)))
        c.execute("INSERT INTO restaurant_accounts(user_id,camis) VALUES (?,?)", (cur.lastrowid, camis))
        c.commit()
    except Exception:
        c.rollback()
        return jsonify(error="Username already exists or account could not be created."), 409
    return jsonify(ok=True, username=username, camis=camis), 201


@app.get("/api/compliance/summary")
@role_required("manager")
def compliance_summary():
    rows = conn().execute("SELECT status,COUNT(*) AS n FROM violation_reports GROUP BY status").fetchall()
    return jsonify(counts={r["status"]: r["n"] for r in rows}, total=sum(r["n"] for r in rows))


# ---------------- area priority list: higher-risk + overdue establishments ----------------
@app.get("/api/priority")
@login_required
def priority():
    boro, area = request.args.get("boro", "").strip(), request.args.get("area", "").strip()
    try:
        days = max(0, int(request.args.get("days", 180)))
    except ValueError:
        days = 180
    if not boro:
        return jsonify(error="Choose a city first."), 400
    c = conn()
    ref = c.execute("SELECT MAX(inspection_date) FROM inspections").fetchone()[0]   # "today" = end of the data snapshot
    w, p = "e.boro=?", [boro]
    if area:
        w += " AND e.area=?"
        p.append(area)
    ests = pd.read_sql(f"SELECT e.camis, e.dba, e.area, e.boro AS BORO, e.cuisine AS CUISINE FROM establishments e WHERE {w}",
                       c, params=p)
    ins = pd.read_sql("SELECT i.camis, i.inspection_date, i.grade, i.risk_label, i.violation_count, i.critical_count "
                      f"FROM inspections i JOIN establishments e ON e.camis=i.camis WHERE {w}", c, params=p)
    ins["is_high"] = (ins["risk_label"] == "Higher-risk").astype(int)
    d = ests.merge(F.history_rows_batch(ins), left_on="camis", right_index=True, how="left")
    trend_records = []
    for cid, group in ins.sort_values("inspection_date").groupby("camis"):
        vals = group["violation_count"].astype(float).to_list()
        delta = None
        if len(vals) >= 4:
            delta = float(np.mean(vals[-3:]) - np.mean(vals[-6:-3]))
        trend_records.append({"camis": int(cid), "trend_delta": delta})
    trend_df = pd.DataFrame(trend_records)
    d = d.merge(trend_df, on="camis", how="left")
    has = d["n_prev"].notna()
    d["model"] = np.where(has, "A", "B")
    d["p"] = np.nan
    fallback = "meta" not in MODELS
    try:
        if fallback:
            raise RuntimeError("models not loaded")
        if has.any():
            d.loc[has, "p"] = MODELS["A"].predict_proba(d.loc[has, F.HIST_NUM + F.STATIC_CAT])[:, 1]
        if (~has).any():
            d.loc[~has, "p"] = MODELS["B"].predict_proba(d.loc[~has, F.STATIC_CAT])[:, 1]
    except Exception:
        fallback, d["p"], d["model"] = True, np.nan, "baseline"
    threshold_a = float(MODELS.get("meta", {}).get("thresholds", {}).get("A", 0.5))
    threshold_b = float(MODELS.get("meta", {}).get("thresholds", {}).get("B", 0.5))
    d["threshold"] = np.where(d["model"] == "A", threshold_a, threshold_b)
    d["risk"] = np.where(d["p"] >= d["threshold"], "Higher-risk", "Lower-risk")                # no prediction -> baseline Lower-risk
    d["last_date"] = pd.to_datetime(d["last_date"])
    d["days_since"] = (pd.to_datetime(ref) - d["last_date"]).dt.days if ref else np.nan

    p_component = d["p"].fillna(0).clip(0, 1)
    overdue_component = (d["days_since"].fillna(days).clip(lower=0) / max(days, 1)).clip(0, 1)
    critical_component = (d["prev_critical"].fillna(0).clip(0, 5) / 5).clip(0, 1)
    trend_component = ((d["trend_delta"].fillna(0).clip(-5, 5) + 5) / 10).clip(0, 1)
    d["priority_score"] = (100 * (0.60 * p_component + 0.25 * overdue_component +
                                  0.10 * critical_component + 0.05 * trend_component)).round(1)
    hr = d[d["risk"] == "Higher-risk"].sort_values(["priority_score", "p"], ascending=False)
    rec = d[d["days_since"].isna() | (d["days_since"] >= days)].copy()
    rec["_k"] = rec["days_since"].fillna(1e9)                                         # never inspected comes first
    rec = rec.sort_values("_k", ascending=False)

    def item(r):
        why = []
        if not fallback:
            try:
                X = (pd.DataFrame([{k: getattr(r, k) for k in F.HIST_NUM + F.STATIC_CAT}]) if r.model == "A"
                     else F.cold_row(r.BORO, r.CUISINE))
                why = [f["text"] for f in F.explain(MODELS[r.model], X, k=2)]
            except Exception:
                why = []
        prob = None if np.isnan(r.p) else round(float(r.p), 4)
        return dict(camis=int(r.camis), dba=r.dba, area=None if pd.isna(r.area) else r.area, cuisine=r.CUISINE,
                    last_grade=r.last_grade if isinstance(r.last_grade, str) else None,
                    last_date=None if pd.isna(r.last_date) else r.last_date.strftime("%Y-%m-%d"),
                    days_since=None if pd.isna(r.days_since) else int(r.days_since),
                    n_inspections=0 if pd.isna(r.n_prev) else int(r.n_prev),
                    risk=r.risk, probability=prob, model=r.model, priority_score=float(r.priority_score), trend_delta=None if pd.isna(r.trend_delta) else round(float(r.trend_delta), 2), why=why)

    high, recommended = [item(r) for r in hr.head(50).itertuples()], [item(r) for r in rec.head(50).itertuples()]
    shown = {i["camis"]: i for i in high + recommended}                               # NFR-3: log what the inspector sees
    c.executemany("INSERT INTO predictions(camis,user_id,model_used,model_version,risk,probability,note,factors) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  [(cid, session["uid"], i["model"], "baseline-v1" if fallback else MODELS["meta"]["versions"][i["model"]],
                    i["risk"], i["probability"], "priority list" + (" (estimate)" if fallback else ""), json.dumps(i["why"]))
                   for cid, i in shown.items()])
    c.commit()
    return jsonify(reference_date=ref, fallback=fallback, high_risk=high, recommended=recommended,
                   counts=dict(establishments=int(len(d)), high_risk=int(len(hr)), recommended=int(len(rec))))


@app.get("/api/map-points")
@login_required
def map_points():
    boro = request.args.get("boro", "").strip()
    risk = request.args.get("risk", "").strip()
    c = conn()
    where, params = ["e.latitude IS NOT NULL AND e.longitude IS NOT NULL AND e.latitude BETWEEN -90 AND 90 AND e.longitude BETWEEN -180 AND 180"], []
    if boro:
        where.append("e.boro=?"); params.append(boro)
    if risk in ("Higher-risk", "Lower-risk"):
        where.append("i.risk_label=?"); params.append(risk)
    rows = c.execute("SELECT e.camis,e.dba,e.boro,e.area,e.cuisine,e.latitude,e.longitude,i.grade,i.risk_label,i.inspection_date "
        "FROM establishments e LEFT JOIN inspections i ON i.id=(SELECT id FROM inspections ix WHERE ix.camis=e.camis "
        "ORDER BY ix.inspection_date DESC LIMIT 1) WHERE " + " AND ".join(where) + " ORDER BY e.dba LIMIT 2500", params).fetchall()
    return jsonify(points=[dict(r) for r in rows], capped=len(rows) >= 2500, label="Last inspection outcome, not a model prediction")


@app.post("/api/assistant")
@login_required
def data_assistant():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip().lower()[:300]
    if not question:
        return jsonify(error="Enter a question."), 400
    c = conn()
    # This assistant uses a fixed set of safe analytics queries. It never executes user-generated SQL.
    if "critical" in question and any(x in question for x in ("area", "city", "borough", "location")):
        rows = c.execute("SELECT boro AS area, COUNT(*) AS critical_violations FROM violations v JOIN inspections i ON i.id=v.inspection_id JOIN establishments e ON e.camis=i.camis WHERE v.critical=1 GROUP BY boro ORDER BY critical_violations DESC LIMIT 10").fetchall()
        return jsonify(summary="Areas ranked by recorded critical violations.", columns=["area", "critical_violations"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("top violation", "most common violation", "frequent violation")):
        rows = c.execute("SELECT description AS violation, COUNT(*) AS count FROM violations GROUP BY description ORDER BY count DESC LIMIT 10").fetchall()
        return jsonify(summary="Most frequently recorded violation descriptions.", columns=["violation", "count"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("higher risk", "high risk", "riskest", "risk count")):
        rows = c.execute("SELECT e.dba,e.boro,e.cuisine,i.grade,i.risk_label,i.inspection_date FROM establishments e JOIN inspections i ON i.camis=e.camis WHERE i.id=(SELECT id FROM inspections ix WHERE ix.camis=e.camis ORDER BY ix.inspection_date DESC LIMIT 1) AND i.risk_label='Higher-risk' ORDER BY i.inspection_date DESC LIMIT 25").fetchall()
        return jsonify(summary=f"Showing up to 25 establishments whose latest recorded outcome is Higher-risk ({len(rows)} shown). This is historical status, not a model forecast.", columns=["dba", "boro", "cuisine", "grade", "risk_label", "inspection_date"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("overdue", "not inspected", "inspection gap", "longest")):
        ref = c.execute("SELECT MAX(inspection_date) FROM inspections").fetchone()[0]
        rows = c.execute("SELECT e.dba,e.boro,e.area,MAX(i.inspection_date) AS last_date FROM establishments e LEFT JOIN inspections i ON i.camis=e.camis GROUP BY e.camis ORDER BY last_date ASC LIMIT 25").fetchall()
        return jsonify(summary=f"Showing establishments with the oldest or missing inspection date. Reference date is the latest date in the data snapshot ({ref or 'unavailable'}), not today.", columns=["dba", "boro", "area", "last_date"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("pending verification", "awaiting verification", "submitted for verification")):
        rows = c.execute("SELECT e.dba,e.boro,v.description,v.critical,r.updated_at FROM violation_reports r JOIN violations v ON v.id=r.violation_id JOIN establishments e ON e.camis=r.camis WHERE r.status='submitted_for_verification' ORDER BY r.updated_at DESC LIMIT 25").fetchall()
        return jsonify(summary=f"Showing up to 25 corrective actions awaiting inspector verification ({len(rows)} shown).", columns=["dba","boro","violation","critical","submitted_at"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("unresolved compliance", "open violation report", "open compliance case", "unresolved violation")):
        rows = c.execute("SELECT e.dba,e.boro,COUNT(*) AS open_cases,SUM(v.critical=1) AS critical_open FROM violation_reports r JOIN violations v ON v.id=r.violation_id JOIN establishments e ON e.camis=r.camis WHERE r.status IN ('open','rejected','reinspection_required','submitted_for_verification') GROUP BY e.camis ORDER BY critical_open DESC,open_cases DESC LIMIT 25").fetchall()
        return jsonify(summary="Establishments ranked by unresolved compliance cases. Historical sample-review records are excluded.", columns=["dba","boro","open_cases","critical_open"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("verified resolved", "resolved compliance", "corrected violations")):
        rows = c.execute("SELECT e.dba,e.boro,COUNT(*) AS verified_resolved FROM violation_reports r JOIN establishments e ON e.camis=r.camis WHERE r.status='verified_resolved' GROUP BY e.camis ORDER BY verified_resolved DESC LIMIT 25").fetchall()
        return jsonify(summary="Verified resolved cases grouped by establishment.", columns=["dba","boro","verified_resolved"], rows=[dict(r) for r in rows])
    if any(x in question for x in ("compare", "comparison", "rate by area", "city wise", "city-wise")):
        rows = c.execute("SELECT e.boro AS area,COUNT(*) AS inspections,ROUND(100.0*SUM(i.risk_label='Higher-risk')/COUNT(*),1) AS higher_risk_pct FROM inspections i JOIN establishments e ON e.camis=i.camis GROUP BY e.boro ORDER BY higher_risk_pct DESC").fetchall()
        return jsonify(summary="Historical inspection outcomes grouped by city/borough.", columns=["area", "inspections", "higher_risk_pct"], rows=[dict(r) for r in rows])
    return jsonify(summary="I can answer: top violation descriptions; higher-risk establishments; oldest/missing inspection dates; critical violations by area; city-wise comparison; unresolved compliance cases; pending inspector verification; and verified resolved cases. This is a rule-based analytics assistant, not an LLM, and it only runs predefined safe queries.", columns=[], rows=[])


@app.get("/api/model-monitor")
@role_required("manager")
def model_monitor():
    meta = MODELS.get("meta", {})
    training_rate = meta.get("results", {}).get("dataset", {}).get("higher_risk_rate")
    c = conn()
    latest = c.execute("SELECT risk_label,COUNT(*) AS n FROM inspections WHERE inspection_date=(SELECT MAX(inspection_date) FROM inspections) GROUP BY risk_label").fetchall()
    total = sum(r["n"] for r in latest)
    high = sum(r["n"] for r in latest if r["risk_label"] == "Higher-risk")
    current_rate = (high / total) if total else None
    delta = (current_rate - training_rate) if current_rate is not None and training_rate is not None else None
    return jsonify(model_versions=meta.get("versions", {}), training_higher_risk_rate=training_rate,
                   latest_date=c.execute("SELECT MAX(inspection_date) FROM inspections").fetchone()[0],
                   latest_date_higher_risk_rate=current_rate, absolute_rate_change=delta,
                   warning=bool(delta is not None and abs(delta) >= 0.10),
                   note="Simple grade-rate comparison only. This is not feature-level drift or proof of model degradation.")


# ---------------- manager: dashboard, upload, model info (FR-1.2, FR-1.4, FR-3.x) ----------------
def _where():
    w, p = ["1=1"], []
    for arg, clause in (("boro", "e.boro=?"), ("cuisine", "e.cuisine=?"),
                        ("from", "i.inspection_date>=?"), ("to", "i.inspection_date<=?")):
        if request.args.get(arg):
            w.append(clause)
            p.append(request.args[arg])
    return " AND ".join(w), p


@app.get("/api/dashboard")
@role_required("manager")
def dashboard():
    w, p = _where()
    base = f"FROM inspections i JOIN establishments e ON e.camis=i.camis WHERE {w}"
    c = conn()
    return jsonify(
        risk=[dict(r) for r in c.execute(f"SELECT i.risk_label AS k, COUNT(*) AS n {base} GROUP BY i.risk_label", p)],
        by_boro=[dict(r) for r in c.execute(
            f"SELECT e.boro AS k, ROUND(100.0*SUM(i.risk_label='Higher-risk')/COUNT(*),1) AS pct, COUNT(*) AS n "
            f"{base} GROUP BY e.boro ORDER BY pct DESC", p)],
        top_violations=[dict(r) for r in c.execute(
            f"SELECT v.description AS k, COUNT(*) AS n FROM violations v JOIN inspections i ON i.id=v.inspection_id "
            f"JOIN establishments e ON e.camis=i.camis WHERE {w} GROUP BY v.description ORDER BY n DESC LIMIT 8", p)],
        monthly_trend=[dict(r) for r in c.execute(
            f"SELECT substr(i.inspection_date,1,7) AS month, COUNT(*) AS inspections, "
            f"ROUND(100.0*SUM(i.risk_label='Higher-risk')/COUNT(*),1) AS higher_risk_pct {base} "
            f"GROUP BY month ORDER BY month", p)],
        grades=[dict(r) for r in c.execute(f"SELECT i.grade AS k,COUNT(*) AS n {base} GROUP BY i.grade ORDER BY n DESC", p)],
        by_cuisine=[dict(r) for r in c.execute(
            f"SELECT e.cuisine AS k, ROUND(100.0*SUM(i.risk_label='Higher-risk')/COUNT(*),1) AS pct, COUNT(*) AS n "
            f"{base} GROUP BY e.cuisine HAVING COUNT(*)>=5 ORDER BY pct DESC LIMIT 10", p)],
        totals=dict(c.execute(f"SELECT COUNT(DISTINCT e.camis) AS establishments, COUNT(*) AS inspections {base}", p).fetchone()))


@app.get("/api/model-info")
@role_required("manager")
def model_info():
    return jsonify(MODELS.get("meta", {}))


@app.post("/api/upload")
@role_required("manager")
def upload():
    f = request.files.get("file")
    if request.content_length and request.content_length > 10 * 1024 * 1024:
        return jsonify(error="Upload exceeds the 10 MB limit."), 413
    if f is None:
        return jsonify(error="No file uploaded."), 400
    try:
        raw = F.load_raw(f.stream)                       # validates required columns first (FR-1.2)
    except ValueError as e:
        return jsonify(error=str(e)), 400                # nothing stored
    except Exception:
        return jsonify(error="Upload rejected. The file could not be read as CSV."), 400
    return jsonify(ok=True, **db.ingest(raw, conn(), source="inspection_upload"))


if __name__ == "__main__":
    app.run(debug=os.environ.get("APP_ENV", "development").lower() != "production")
