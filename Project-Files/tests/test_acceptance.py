"""Run from the project folder:  python tests/test_acceptance.py
Uses a throw-away database, so your real app.db is never touched. Models must be trained first (python train.py)."""
import io
import os
import sys
import re

sys.path.insert(0, ".")
os.environ["DB_PATH"] = "test_tmp.db"
import db, features as F
import app as appmod

raw = F.load_raw("data/sample_inspections.csv")
conn = db.init_db(reset=True)
db.ingest(raw, conn); db.seed_users(conn)

results = []
def check(name, cond, extra=""):
    results.append(cond); print(("PASS  " if cond else "FAIL  ") + name + (f"  [{extra}]" if extra else ""))

def csrf_from(text, pattern):
    m = re.search(pattern, text)
    return m.group(1) if m else ""

def client(user, pw):
    c = appmod.app.test_client()
    login_page = c.get("/login").data.decode()
    token = csrf_from(login_page, r'name="csrf_token" value="([^"]+)"')
    c.post("/login", data={"username": user, "password": pw, "csrf_token": token})
    page = c.get("/").data.decode()
    c.csrf_token = csrf_from(page, r'<meta name="csrf-token" content="([^"]+)"')
    return c

def post(c, path, **kwargs):
    headers = kwargs.pop("headers", {})
    headers["X-CSRF-Token"] = c.csrf_token
    return c.post(path, headers=headers, **kwargs)

anon = appmod.app.test_client()
insp, mgr, restaurant = client("inspector1", "inspector123"), client("manager1", "manager123"), client("restaurant1", "restaurant123")

check("NFR-2: API refuses anonymous users", anon.get("/api/search").status_code == 401)
check("CSRF: unsafe API request without token is rejected", insp.post("/api/flag", json={"prediction_id": 1}).status_code == 400)
map_result = insp.get("/api/map-points").get_json()
check("Map API returns a structured list", isinstance(map_result.get("points"), list) and map_result.get("label"))
assistant_result = post(insp, "/api/assistant", json={"question": "show top violations"}).get_json()
check("Safe data assistant responds to predefined analytics", bool(assistant_result.get("summary")) and isinstance(assistant_result.get("rows"), list))
check("Restaurant role is isolated from inspector verification API", restaurant.get("/api/compliance/queue").status_code == 403)
my_cases = restaurant.get("/api/compliance/my-cases").get_json()
check("Restaurant account sees only its linked establishment cases", bool(my_cases.get("establishment")) and all(x["camis"] == my_cases["establishment"]["camis"] for x in my_cases["cases"]))
if my_cases.get("cases"):
    case_id = my_cases["cases"][0]["report_id"]
    submitted = post(restaurant, f"/api/compliance/cases/{case_id}/actions", data={"description": "Cleaned and sanitized the affected food preparation area."})
    action_id = submitted.get_json().get("action_id")
    check("Restaurant can submit corrective action", submitted.status_code == 201 and action_id is not None)
    queued = insp.get("/api/compliance/queue").get_json()["cases"]
    check("Inspector queue receives restaurant corrective action", any(x["action_id"] == action_id for x in queued))
    verified = post(insp, f"/api/compliance/actions/{action_id}/verify", json={"decision": "verified_resolved", "notes": "Evidence reviewed for demo."})
    check("Inspector can verify a corrective action", verified.status_code == 200)
    check("Verification updates compliance case status", conn.execute("SELECT status FROM violation_reports WHERE id=?", (case_id,)).fetchone()[0] == "verified_resolved")
summary = mgr.get("/api/compliance/summary").get_json()
check("Manager can view compliance status counts", summary.get("total", 0) > 0 and "verified_resolved" in summary.get("counts", {}))

bad_client = appmod.app.test_client()
bad_login_page = bad_client.get("/login").data.decode()
bad_token = csrf_from(bad_login_page, r'name="csrf_token" value="([^"]+)"')
check("NFR-2: wrong password is rejected", b"Wrong username" in bad_client.post("/login", data={"username": "inspector1", "password": "x", "csrf_token": bad_token}).data)
check("NFR-2: passwords are stored hashed", conn.execute("SELECT password_hash FROM users").fetchone()[0].startswith(("scrypt", "pbkdf2")))

name = raw["DBA"].iloc[0].split()[0]
r = insp.get(f"/api/search?q={name}").get_json()["results"]
check("AC-1 / FR-1.1: search by name returns establishments", len(r) > 0, f"{len(r)} for '{name}'")
camis = r[0]["camis"]
d = insp.get(f"/api/establishment/{camis}").get_json()
check("FR-1.3: history includes dates, grades, violations", len(d["inspections"]) > 0 and "violations" in d["inspections"][0])
report = insp.get(f"/api/report/{camis}.pdf")
check("PDF report route returns a PDF", report.status_code == 200 and report.mimetype == "application/pdf")


p = insp.post(f"/api/predict/{camis}", headers={"X-CSRF-Token": insp.csrf_token}).get_json()
check("FR-2.2: risk category returned", p["risk"] in ("Higher-risk", "Lower-risk"))
check("AC-2 / FR-2.3: at least one contributing factor shown (or none stand out)", isinstance(p["factors"], list), str([f["text"] for f in p["factors"]]))
check("ROUTER: establishment with history uses Model A", p["model_used"] == "A", p["model_version"])

new = post(insp, "/api/establishments", json={"dba": "Test Dhaba", "boro": "Noida", "cuisine": "North Indian"})
nid = new.get_json()["camis"]
pn = insp.post(f"/api/predict/{nid}", headers={"X-CSRF-Token": insp.csrf_token}).get_json()
check("ROUTER: new establishment (no history) uses Model B", pn["model_used"] == "B" and pn["n_inspections"] == 0, pn["risk"])
pu = post(insp, "/api/establishments", json={"dba": "X", "boro": "Mars", "cuisine": "Martian"})
pu2 = insp.post(f"/api/predict/{pu.get_json()['camis']}", headers={"X-CSRF-Token": insp.csrf_token}).get_json()
check("Model B copes with an unseen city/cuisine", pu2["model_used"] == "B" and pu2["risk"] in ("Higher-risk", "Lower-risk"))

check("FR-2.1: unknown ID gives not-found error", insp.post("/api/predict/99999999999", headers={"X-CSRF-Token": insp.csrf_token}).status_code == 404)
check("FR-2.5: inspector can flag a classification", post(insp, "/api/flag", json={"prediction_id": p["prediction_id"]}).status_code == 200)
check("NFR-3: every prediction is logged with model version", conn.execute("SELECT COUNT(*) FROM predictions WHERE model_version IS NOT NULL").fetchone()[0] >= 3)
new_restaurant = post(mgr, "/api/compliance/accounts", json={"username": "sample_restaurant_2", "password": "temporary123", "camis": camis})
check("Manager can create a restaurant login linked to an establishment", new_restaurant.status_code == 201)

saved = dict(appmod.MODELS); appmod.MODELS.clear()
pf = insp.post(f"/api/predict/{camis}", headers={"X-CSRF-Token": insp.csrf_token}).get_json()
check("AC-4 / FR-2.4: prediction service down -> baseline labelled as estimate", pf["risk"] == "Lower-risk" and "Estimate" in pf["note"])
appmod.MODELS.update(saved)

check("NFR-2: inspector cannot open the manager dashboard", insp.get("/api/dashboard").status_code == 403)
dash = mgr.get("/api/dashboard").get_json()
check("FR-3.1 / 3.2: manager dashboard returns risk and violation data", len(dash["risk"]) > 0 and len(dash["top_violations"]) > 0)
monitor = mgr.get("/api/model-monitor").get_json()
check("Manager model monitor returns dataset comparison", "training_higher_risk_rate" in monitor and "warning" in monitor)

check("FR-1.4: dashboard filters work", mgr.get("/api/dashboard?boro=Delhi").get_json()["totals"]["inspections"] < dash["totals"]["inspections"])

# ---- sorting, areas, area priority list ----
names = [x["dba"] for x in insp.get("/api/search?sort=name").get_json()["results"]]
check("Sort: name A to Z", [n.lower() for n in names] == sorted(n.lower() for n in names))
old = [x["last_date"] for x in insp.get("/api/search?sort=oldest").get_json()["results"] if x["last_date"]]
check("Sort: longest-uninspected first", old == sorted(old))
new_ = [x["last_date"] for x in insp.get("/api/search?sort=newest").get_json()["results"] if x["last_date"]]
check("Sort: most recently inspected first", new_ == sorted(new_, reverse=True))
gr = insp.get("/api/search?sort=grade").get_json()["results"]
order = {"Closed": 0, "C": 1, "B": 2, "Z": 3, "P": 3, "N": 3, "A": 4}
check("Sort: worst latest grade first", [order.get(x["last_grade"], 5) for x in gr] == sorted(order.get(x["last_grade"], 5) for x in gr))
ar = insp.get("/api/areas?boro=Noida").get_json()["areas"]
check("Area list for a city", len(ar) > 0, ", ".join(ar[:3]))
sa = insp.get(f"/api/search?boro=Noida&area={ar[0]}").get_json()
check("Search filtered by city + area", sa["total"] > 0 and all(x["area"] == ar[0] and x["boro"] == "Noida" for x in sa["results"]))
check("Priority list needs a city", insp.get("/api/priority").status_code == 400)

ins_new = post(insp, "/api/establishments", json={"dba": "Brand New Cafe", "boro": "Noida", "cuisine": "Cafe", "area": ar[0]})
pr = insp.get(f"/api/priority?boro=Noida&area={ar[0]}&days=180").get_json()
check("Priority: higher-risk section only has higher-risk places",
      all(x["risk"] == "Higher-risk" for x in pr["high_risk"]), f"{pr['counts']['high_risk']} of {pr['counts']['establishments']}")
dd = [x["days_since"] for x in pr["recommended"] if x["days_since"] is not None]
check("Priority: recommended section is overdue and sorted longest first",
      all(v >= 180 for v in dd) and dd == sorted(dd, reverse=True), f"{pr['counts']['recommended']} overdue")
check("Priority: a never-inspected new establishment is recommended first",
      pr["recommended"][0]["days_since"] is None and pr["recommended"][0]["dba"] == "BRAND NEW CAFE")
check("Priority: reasons are shown for flagged places", any(x["why"] for x in pr["high_risk"]) or not pr["high_risk"])
check("Priority: area filter narrows the list", pr["counts"]["establishments"] < insp.get("/api/priority?boro=Noida").get_json()["counts"]["establishments"])
check("NFR-3: priority list predictions are logged", conn.execute("SELECT COUNT(*) FROM predictions WHERE note='priority list'").fetchone()[0] > 0)
saved2 = dict(appmod.MODELS); appmod.MODELS.clear()
pf2 = insp.get("/api/priority?boro=Noida").get_json()
check("FR-2.4: priority list falls back to baseline when models are down", pf2["fallback"] is True and pf2["high_risk"] == [])
appmod.MODELS.update(saved2)

before = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
bad = io.StringIO(); raw.drop(columns=["SCORE"]).to_csv(bad, index=False)
u = post(mgr, "/api/upload", data={"file": (io.BytesIO(bad.getvalue().encode()), "bad.csv")}, content_type="multipart/form-data")
after = db.get_db().execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
check("AC-3 / FR-1.2: upload missing SCORE is rejected, naming the column, nothing stored",
      u.status_code == 400 and "SCORE" in u.get_json()["error"] and before == after, u.get_json()["error"])

os.remove("test_tmp.db")
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
