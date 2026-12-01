"""Shared data + feature code. Used by training (train.py), database loading (db.py) and the web app (app.py)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED_COLUMNS = ["CAMIS", "DBA", "BORO", "ZIPCODE", "CUISINE DESCRIPTION", "INSPECTION DATE",
                    "VIOLATION CODE", "VIOLATION DESCRIPTION", "CRITICAL FLAG", "SCORE", "GRADE"]

# Model A (has history) uses these numeric features, all computed from EARLIER inspections only
HIST_NUM = ["prev_high", "prev_violations", "prev_critical", "mean_violations",
            "mean_critical", "n_prev", "prior_high_rate"]
STATIC_CAT = ["BORO", "CUISINE"]          # Model B (no history) uses only these


# ---------- loading and validation (FR-1.2) ----------
def validate_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Upload rejected. Missing required column(s): " + ", ".join(missing))


def load_raw(path_or_file):
    df = pd.read_csv(path_or_file, low_memory=False)
    validate_columns(df)                                   # reject BEFORE anything is stored
    df["INSPECTION DATE"] = pd.to_datetime(df["INSPECTION DATE"], errors="coerce")
    df = df[df["INSPECTION DATE"].dt.year >= 2000]         # drops placeholder dates such as 1900
    df = df.dropna(subset=["CAMIS", "INSPECTION DATE", "GRADE"]).copy()
    df["CAMIS"] = df["CAMIS"].astype("int64")
    return df


def to_inspections(df):
    """103K violation rows -> one row per inspection (design decision D2)."""
    d = df.assign(is_crit=(df["CRITICAL FLAG"] == "Critical").astype(int))
    ins = d.groupby(["CAMIS", "INSPECTION DATE"]).agg(
        GRADE=("GRADE", "first"), SCORE=("SCORE", "first"),
        violation_count=("VIOLATION CODE", "count"), critical_count=("is_crit", "sum")).reset_index()
    ins["is_high"] = (ins["GRADE"] != "A").astype(int)    # D1: A = Lower-risk, everything else = Higher-risk
    return ins.sort_values(["CAMIS", "INSPECTION DATE"]).reset_index(drop=True)


def to_establishments(df):
    e = df.sort_values("INSPECTION DATE").drop_duplicates("CAMIS", keep="last").copy()
    for c in ("Latitude", "Longitude"):
        if c not in e.columns:
            e[c] = np.nan
    e = e.rename(columns={"CUISINE DESCRIPTION": "CUISINE"})
    e["CUISINE"] = e["CUISINE"].fillna("Unknown")
    e["BORO"] = e["BORO"].fillna("Unknown")
    # AREA = neighbourhood inside a city. Uses the NTA column when present, otherwise the zipcode.
    # (To use zipcodes as areas instead, change the next line to: area = pd.Series(pd.NA, index=e.index, dtype="string"))
    area = e["NTA"].astype("string") if "NTA" in e.columns else pd.Series(pd.NA, index=e.index, dtype="string")
    zipc = pd.to_numeric(e["ZIPCODE"], errors="coerce").astype("Int64").astype("string")
    e["AREA"] = area.fillna(zipc)
    return e[["CAMIS", "DBA", "BORO", "ZIPCODE", "AREA", "CUISINE", "Latitude", "Longitude"]].reset_index(drop=True)


# ---------- features ----------
def add_history_features(ins, est):
    """Training table for Model A: one row per inspection that has at least one EARLIER inspection.
    Every feature looks only at earlier inspections, so nothing from the inspection being predicted leaks in."""
    d = ins.merge(est[["CAMIS", "BORO", "CUISINE"]], on="CAMIS").sort_values(["CAMIS", "INSPECTION DATE"])
    g = d.groupby("CAMIS")
    d["n_prev"] = g.cumcount()
    d["prev_high"] = g["is_high"].shift(1)
    d["prev_violations"] = g["violation_count"].shift(1)
    d["prev_critical"] = g["critical_count"].shift(1)
    denom = d["n_prev"].replace(0, np.nan)
    d["mean_violations"] = (g["violation_count"].cumsum() - d["violation_count"]) / denom
    d["mean_critical"] = (g["critical_count"].cumsum() - d["critical_count"]) / denom
    d["prior_high_rate"] = (g["is_high"].cumsum() - d["is_high"]) / denom
    return d[d["n_prev"] > 0].copy()


def history_row_for_next(hist, boro, cuisine):
    """Inference row for Model A: predict the NEXT inspection from ALL past ones."""
    last = hist.iloc[-1]
    return pd.DataFrame([{
        "prev_high": last["is_high"], "prev_violations": last["violation_count"],
        "prev_critical": last["critical_count"], "mean_violations": hist["violation_count"].mean(),
        "mean_critical": hist["critical_count"].mean(), "n_prev": len(hist),
        "prior_high_rate": hist["is_high"].mean(), "BORO": boro, "CUISINE": cuisine}])


def history_rows_batch(ins):
    """Model A features for MANY establishments at once (used by the area priority list).
    ins columns: camis, inspection_date, grade, is_high, violation_count, critical_count."""
    cols = HIST_NUM + ["last_date", "last_grade"]
    if ins.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="int64"))
    g = ins.sort_values(["camis", "inspection_date"]).groupby("camis")
    return pd.DataFrame({
        "prev_high": g["is_high"].last(), "prev_violations": g["violation_count"].last(),
        "prev_critical": g["critical_count"].last(), "mean_violations": g["violation_count"].mean(),
        "mean_critical": g["critical_count"].mean(), "n_prev": g["is_high"].size(),
        "prior_high_rate": g["is_high"].mean(), "last_date": g["inspection_date"].last(),
        "last_grade": g["grade"].last()})


def cold_row(boro, cuisine):
    return pd.DataFrame([{"BORO": boro, "CUISINE": cuisine}])


# ---------- model plumbing ----------
def make_pipeline(model, num_cols, cat_cols):
    parts = []
    if num_cols:
        parts.append(("num", StandardScaler(), num_cols))
    parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    return Pipeline([("pre", ColumnTransformer(parts)), ("clf", model)])


def human_label(name, row):
    kind, _, rest = name.partition("__")
    if kind == "num":
        v = row[rest]
        return {
            "prev_high": "Previous inspection was higher-risk" if v == 1 else "Previous inspection was lower-risk",
            "prev_violations": f"{int(v)} violation(s) at the previous inspection",
            "prev_critical": f"{int(v)} critical violation(s) at the previous inspection",
            "mean_violations": f"Average of {v:.1f} violations per past inspection",
            "mean_critical": f"Average of {v:.1f} critical violations per past inspection",
            "n_prev": f"{int(v)} past inspection(s) on record",
            "prior_high_rate": f"{v * 100:.0f}% of past inspections were higher-risk",
        }.get(rest, rest)
    if rest.startswith("BORO_"):
        return f"Located in {rest[5:]}"
    if rest.startswith("CUISINE_"):
        return f"{rest[8:]} cuisine"
    return rest


def explain(pipe, X, k=3):
    """Top-k factors pushing toward the predicted class (FR-2.3). coef * feature value = contribution."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    xt = pre.transform(X)
    x = xt.toarray()[0] if hasattr(xt, "toarray") else np.asarray(xt)[0]
    p = float(clf.predict_proba(xt)[0][1])
    sign = 1 if p >= 0.5 else -1
    contrib = sign * clf.coef_[0] * x
    names = pre.get_feature_names_out()
    out = []
    for i in np.argsort(-contrib):
        if contrib[i] <= 0.05 or len(out) == k:
            break
        out.append({"text": human_label(names[i], X.iloc[0]), "weight": round(float(contrib[i]), 2)})
    return out
