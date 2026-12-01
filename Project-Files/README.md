# Food Safety Inspection Risk & Compliance System — v2.0

A Flask + SQLite + scikit-learn decision-support application for inspection history, risk estimation, inspection prioritization, violation reporting, restaurant corrective actions, inspector verification, and compliance monitoring.


## Features

- Role-based login (`inspector`, `manager`, and `restaurant`)
- Violation-wise compliance cases created from inspection records; bundled sample cases are labelled historical-review examples, not verified real-world complaints
- Restaurant portal to view assigned cases, submit corrective-action descriptions, and attach photo/PDF evidence
- Inspector verification workflow: verified resolved, rejected, or re-inspection required
- Manager compliance overview with case-status counts and an auditable verification history
- Separate compliance overlay in risk detail showing open and critical unresolved cases; it is explicitly not part of the trained ML probability
- Establishment search, sorting, city/area filtering, and inspection history
- Model A (historical inspections) / Model B (cold-start) prediction router
- Logged predictions and user flags
- Area priority list using a transparent composite priority score
- Inspection violation trend summary (last 3 vs preceding up to 3 inspections)
- Interactive location map of valid coordinates, showing **latest recorded inspection outcome** (not an ML prediction)
- Safe rule-based data assistant that runs predefined read-only analytics (no LLM, no user SQL execution)
- Individual-establishment PDF inspection report
- Manager dashboard: grade/risk distribution, area and cuisine comparison, common violations, monthly higher-risk trend
- Basic data-rate monitoring against the training higher-risk prevalence (not feature drift or proof of model degradation)
- CSV ingestion with validation and transactional upsert; partial uploads no longer delete older inspection history absent from the file
- CSRF checks for state-changing requests, HTTP-only/SameSite session cookies, upload size limit, production secret requirement, and a simple SQLite-backed failed-login throttle


## Models and target definition

- **Model A:** predicts the next inspection outcome using features from prior inspections only.
- **Model B:** estimates first-inspection outcome using city/borough and cuisine, where no inspection history exists.
- The current target is a proxy: grade A is lower-risk; any other grade is higher-risk. It is not a direct measurement of actual foodborne harm.
- Model A uses Logistic Regression as the deployed interpretable model and Random Forest as a comparison. The current evaluation is not evidence of production-ready predictive performance.


## ML evaluation

Training reports grouped establishment holdout results and separate temporal validation. It includes:

- Accuracy, precision, recall, macro F1, weighted F1
- ROC-AUC, PR-AUC, Brier score
- Calibration bins (mean predicted score vs observed rate)
- Top 10%, 20%, and 30% capture and precision-at-k
- Baselines, including last-inspection outcome for Model A and all-lower baseline
- Threshold selection using grouped out-of-fold training predictions; held-out metrics are reported separately


## Priority score

The Area Priority list uses a composite **ranking score**, not an ML probability:

- 60% higher-risk model score
- 25% overdue component (scaled to the selected overdue-days setting)
- 10% previous critical-violation component (scaled to 0–5)
- 5% recent violation trend component (scaled to a bounded -5 to +5 violation change)

This is an initial transparent heuristic and needs operational stakeholder review before real inspection planning. In fallback mode, no model probability is available; the list remains an estimate and must not be interpreted as a model-generated risk ranking.


## Dataset source and limitations

The bundled CSV has an NYC-style inspection schema but sample records include Indian city names. The bundled dataset provenance has not been independently verified. Do not label it as authentic NYC data without verifying and citing its source. When replacing it, document source, license, geography, date range, and preprocessing.

Data quality, small sample size, class imbalance, proxy target, uncalibrated model probabilities, and one-sample evaluation limitations mean this app is for demonstration/decision-support only. It must not make enforcement or safety decisions autonomously.


## Setup (Python 3.10+)

```bash
pip install -r requirements.txt
python init_db.py data/sample_inspections.csv
python train.py data/sample_inspections.csv
python app.py
```

Open http://127.0.0.1:5000

Demo accounts (development only):
- Inspector: `inspector1 / inspector123`
- Manager: `manager1 / manager123`
- Restaurant: `restaurant1 / restaurant123` (linked to the first establishment in the bundled sample data with at least one recorded violation)

**Change demo credentials before deployment.** Set `SECRET_KEY` to a secure random value. For HTTPS deployment, set `HTTPS_ONLY=1` and `APP_ENV=production`. Production startup refuses to run without `SECRET_KEY`. The built-in development secret is temporary and sessions will reset after restarting.


## Upgrading an existing database

If you already have an `app.db` from the previous project version, run `python upgrade_db.py` from the project folder. This adds the compliance tables and demo restaurant account without deleting inspection history. Do not rerun `init_db.py` on a database you want to keep: that command resets it.

## Compliance workflow

1. An inspection import creates one violation report per previously unseen violation. Bundled sample rows are marked `historical_review` so they are not misrepresented as current unresolved complaints. New CSV uploads create `open` cases.
2. The linked restaurant account views its own cases and submits a corrective-action description plus optional PNG/JPG/WEBP/PDF evidence.
3. An inspector reviews the submission and records one of three decisions: `verified_resolved`, `rejected`, or `reinspection_required`.
4. The manager can review status counts and create additional restaurant logins linked to an establishment ID. Verification records preserve the reviewer, decision, notes, and timestamp.

The sample restaurant account is a demonstration mapping to the first establishment in the CSV. For a real deployment, create individual restaurant accounts and map each to the correct establishment; never use the shared demo credentials.

### How compliance relates to prediction

The existing Model A/Model B artifacts were trained only on inspection history and static establishment attributes. The new corrective-action workflow does not automatically retrain or alter those ML probabilities. The establishment detail page shows a separate compliance overlay (open cases and critical open cases). These workflow fields can become future model features only after collecting sufficient timestamped, verified examples, defining an outcome window, and re-running grouped and temporal validation without leakage. Do not claim the current model learned compliance behaviour.

## Training

```bash
python train.py data/sample_inspections.csv
```

The command writes `models/model_a.joblib`, `models/model_b.joblib`, and `models/metrics.json`. Training and deployment are separate; uploading a dataset does not retrain models. Model artifacts should be retrained and reviewed before deployment after dataset changes.


## Tests

```bash
python tests/test_acceptance.py
```

Tests use a throw-away `test_tmp.db`. Run after installing all requirements. Do not claim tests passed unless the command has completed successfully.


## Production deployment

A production WSGI server is included in requirements (Gunicorn). Example start command:


```bash
gunicorn app:app
```

Set environment variables (at minimum `SECRET_KEY`, and usually `APP_ENV=production`, `HTTPS_ONLY=1`, and optionally `DB_PATH`). Initialize the database and train models using the same data file before starting the server.


## Known gaps / follow-up

- Login rate limiting and brute-force protection are not yet implemented.
- Model probability calibration is evaluated via Brier score and calibration bins, but a calibration model has not been applied.
- The monitoring endpoint checks higher-risk outcome-rate shift only; it does not calculate feature drift or model drift.
- The data assistant is rule-based, not a generative AI chatbot.
- No inspector workload assignment, route optimization, or automated enforcement workflow exists.
- Evidence uploads are local demo storage; configure private persistent storage, malware scanning, retention rules, and authorization before deployment.
- The sample restaurant account is mapped to one sample establishment only; real multi-restaurant onboarding is not implemented.
- Review model thresholds and priority weights with domain experts before real operational use.


## Main files

- `features.py` — data validation, inspection aggregation, history features, model pipeline, explanation helper
- `train.py` — grouped holdout, grouped OOF threshold selection, temporal validation, metrics, model artifact generation
- `db.py` / `init_db.py` — SQLite schema and transactional ingestion
- `app.py` — Flask routes, prediction routing, priority, reports, map data, safe analytics assistant, manager dashboard
- `templates/` — frontend templates
- `tests/test_acceptance.py` — smoke/acceptance tests
