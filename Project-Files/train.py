"""Offline training and evaluation. Run: python train.py data/sample_inspections.csv"""
import datetime as dt
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                            precision_score, recall_score, roc_auc_score, brier_score_loss)
from sklearn.model_selection import GroupKFold, cross_val_predict

import features as F


CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/sample_inspections.csv"
SEED = 42
os.makedirs("models", exist_ok=True)

raw = F.load_raw(CSV_PATH)
ins = F.to_inspections(raw)
est = F.to_establishments(raw)
print(f"{len(raw):,} violation rows -> {len(ins):,} inspections, {len(est):,} establishments")


def metrics(y, p, threshold=0.5):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    out = {"n_test": int(len(y)), "threshold": round(float(threshold), 4),
           "accuracy": round(float(accuracy_score(y, pred)), 4),
           "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
           "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
           "weighted_f1": round(float(f1_score(y, pred, average="weighted", zero_division=0)), 4),
           "brier": round(float(brier_score_loss(y, p)), 4)}
    out["roc_auc"] = round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) > 1 else None
    out["pr_auc"] = round(float(average_precision_score(y, p)), 4) if len(np.unique(y)) > 1 else None
    out["capture"] = {}
    out["precision_at"] = {}
    out["calibration_bins"] = []
    bins = np.linspace(0.0, 1.0, 6)
    for bi in range(5):
        mask = (p >= bins[bi]) & (p < bins[bi + 1] if bi < 4 else p <= bins[bi + 1])
        if mask.any():
            out["calibration_bins"].append({"bin": f"{bins[bi]:.1f}-{bins[bi+1]:.1f}",
                "n": int(mask.sum()), "mean_predicted": round(float(p[mask].mean()), 4),
                "observed_rate": round(float(y[mask].mean()), 4)})
    positives = max(int(y.sum()), 1)
    for pct in (10, 20, 30):
        k = max(1, int(np.ceil(pct / 100 * len(y))))
        top = np.argsort(-p, kind="stable")[:k]
        out["capture"][f"top_{pct}_percent"] = round(float(y[top].sum() / positives), 4)
        out["precision_at"][f"top_{pct}_percent"] = round(float(y[top].mean()), 4)
    return out


def random_rank_baseline(y, p):
    """Replace tied-zero ranking metrics with their random-ranking expectation."""
    y = np.asarray(y, dtype=int)
    out = metrics(y, p, 0.5)
    prevalence = float(y.mean()) if len(y) else 0.0
    for pct in (10, 20, 30):
        k = max(1, int(np.ceil(pct / 100 * len(y))))
        out["capture"][f"top_{pct}_percent"] = round(float(k / len(y)), 4)
        out["precision_at"][f"top_{pct}_percent"] = round(prevalence, 4)
    out["ranking_note"] = "All scores tied; capture and precision-at-k report random-ranking expectation."
    return out


def best_threshold(y, p):
    # Select threshold from training-only out-of-fold predictions; never from held-out test data.
    candidates = np.unique(np.r_[0.05, np.arange(0.1, 0.91, 0.025), 0.95, p])
    scores = [(f1_score(y, p >= t, average="macro", zero_division=0), float(t)) for t in candidates]
    return max(scores, key=lambda x: (x[0], -abs(x[1] - 0.5)))[1]



def make_lr(numeric, categorical):
    return F.make_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED), numeric, categorical)

def make_rf(numeric, categorical):
    return F.make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1), numeric, categorical)


results = {"dataset": {"violation_rows": int(len(raw)), "inspections": int(len(ins)),
                        "establishments": int(len(est)), "higher_risk_rate": round(float(ins.is_high.mean()), 4),
                        "date_min": ins["INSPECTION DATE"].min().strftime("%Y-%m-%d"),
                        "date_max": ins["INSPECTION DATE"].max().strftime("%Y-%m-%d")}, "A": {}, "B": {}}

rng = np.random.default_rng(SEED)
est_ids = est.CAMIS.unique()
test_ids = set(rng.choice(est_ids, size=max(1, int(0.2 * len(est_ids))), replace=False))

# Model A: historical inspections only, grouped establishment holdout.
hist = F.add_history_features(ins, est)
cols_a = F.HIST_NUM + F.STATIC_CAT
tr_a, te_a = hist[~hist.CAMIS.isin(test_ids)], hist[hist.CAMIS.isin(test_ids)]
y_train_a, y_test_a = tr_a.is_high.to_numpy(), te_a.is_high.to_numpy()

# OOF grouped predictions for threshold selection; fallback to 3-fold if small class distribution.
cv_a = GroupKFold(n_splits=3)
lr_a = make_lr(F.HIST_NUM, F.STATIC_CAT)
oof_a = cross_val_predict(lr_a, tr_a[cols_a], y_train_a, groups=tr_a.CAMIS,
                         cv=cv_a, method="predict_proba")[:, 1]
th_a = best_threshold(y_train_a, oof_a)
lr_a.fit(tr_a[cols_a], y_train_a)
rf_a = make_rf(F.HIST_NUM, F.STATIC_CAT).fit(tr_a[cols_a], y_train_a)
p_lr_a, p_rf_a = lr_a.predict_proba(te_a[cols_a])[:, 1], rf_a.predict_proba(te_a[cols_a])[:, 1]
last_rule = te_a.prev_high.astype(float).to_numpy()
zero_a = np.zeros(len(te_a), dtype=float)
results["A"]["baseline_last_inspection"] = metrics(y_test_a, last_rule, 0.5)
results["A"]["baseline_all_lower"] = random_rank_baseline(y_test_a, zero_a)
results["A"]["logistic_regression"] = metrics(y_test_a, p_lr_a, th_a)
results["A"]["random_forest"] = metrics(y_test_a, p_rf_a, 0.5)
results["A"]["threshold_selected_on_grouped_oof"] = round(float(th_a), 4)
results["A"]["grouped_cv_macro_f1_at_0_5"] = round(float(f1_score(y_train_a, oof_a >= 0.5, average="macro", zero_division=0)), 4)

# Model B: first inspection only; split by establishment.
first = ins.groupby("CAMIS", sort=False).head(1).merge(est[["CAMIS", "BORO", "CUISINE"]], on="CAMIS")
tr_b, te_b = first[~first.CAMIS.isin(test_ids)], first[first.CAMIS.isin(test_ids)]
cols_b = F.STATIC_CAT
y_train_b, y_test_b = tr_b.is_high.to_numpy(), te_b.is_high.to_numpy()
cv_b = GroupKFold(n_splits=3)
lr_b = make_lr([], F.STATIC_CAT)
oof_b = cross_val_predict(lr_b, tr_b[cols_b], y_train_b, groups=tr_b.CAMIS, cv=cv_b, method="predict_proba")[:, 1]
th_b = best_threshold(y_train_b, oof_b)
lr_b.fit(tr_b[cols_b], y_train_b)
p_lr_b = lr_b.predict_proba(te_b[cols_b])[:, 1]
results["B"]["baseline_all_lower"] = random_rank_baseline(y_test_b, np.zeros(len(te_b)))
results["B"]["logistic_regression"] = metrics(y_test_b, p_lr_b, th_b)
results["B"]["threshold_selected_on_grouped_oof"] = round(float(th_b), 4)
results["B"]["grouped_cv_macro_f1_at_0_5"] = round(float(f1_score(y_train_b, oof_b >= 0.5, average="macro", zero_division=0)), 4)

# Temporal validation: older inspections train, newest 20% of dates test.
def temporal_eval(frame, cols, target, group_col=None, model_factory=None):
    cutoff = frame["INSPECTION DATE"].quantile(0.8)
    train, test = frame[frame["INSPECTION DATE"] <= cutoff], frame[frame["INSPECTION DATE"] > cutoff]
    if len(train) == 0 or len(test) == 0 or train[target].nunique() < 2 or test[target].nunique() < 2:
        return {"available": False, "reason": "Insufficient temporal data or class variation", "cutoff": str(cutoff.date())}
    model = model_factory().fit(train[cols], train[target])
    p = model.predict_proba(test[cols])[:, 1]
    return {"available": True, "cutoff": str(cutoff.date()), "train_rows": int(len(train)), "test_rows": int(len(test)),
            "metrics": metrics(test[target], p, 0.5)}

# For Model A, features only use preceding inspections, so temporal test simulates next inspections.
results["A"]["temporal_validation"] = temporal_eval(hist, cols_a, "is_high", model_factory=lambda: make_lr(F.HIST_NUM, F.STATIC_CAT))
results["B"]["temporal_validation"] = temporal_eval(first, cols_b, "is_high", model_factory=lambda: make_lr([], F.STATIC_CAT))

joblib.dump(lr_a, "models/model_a.joblib")
joblib.dump(lr_b, "models/model_b.joblib")
metadata = {"versions": {"A": "A-v2.0", "B": "B-v2.0"}, "trained_on": CSV_PATH,
           "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
           "thresholds": {"A": float(th_a), "B": float(th_b)},
           "counts": {"inspections": int(len(ins)), "establishments": int(len(est)),
                     "model_a_train_rows": int(len(tr_a)), "model_a_test_rows": int(len(te_a)),
                     "model_b_train_rows": int(len(tr_b)), "model_b_test_rows": int(len(te_b))},
           "results": results,
           "target_definition": "Higher-risk proxy: grade is not A; this is not a direct measure of actual food safety harm.",
           "evaluation_notes": ["Grouped holdout is establishment-disjoint.", "Threshold selected using grouped OOF training predictions.",
                              "Temporal validation is a separate future-period simulation.", "Metrics are sample-data results, not proof of real-world performance."]}
with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(results, indent=2))
