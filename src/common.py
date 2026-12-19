from __future__ import annotations
import json, re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay)

SEED = 42
LEAK = {"label", "attack_cat", "class", "target", "binary_label", "is_attack", "isattack", "y"}
CANDIDATES = ["label", "Label", "binary_label", "class", "Class", "target", "Target"]

def read_csv(path, frac=1.0):
    p = Path(path)
    if not p.exists(): raise FileNotFoundError(f"CSV not found: {p}")
    df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty: raise ValueError(f"Empty CSV: {p}")
    if not 0 < frac <= 1: raise ValueError("--sample-frac must be in (0,1].")
    if frac < 1: df = df.sample(frac=frac, random_state=SEED)
    return df.reset_index(drop=True)

def resolve_target(df, target=None):
    if target:
        if target not in df.columns: raise ValueError(f"Target {target!r} not found. Columns: {list(df.columns)}")
        return target
    for c in CANDIDATES:
        if c in df.columns: return c
    raise ValueError("Cannot infer target; specify --target.")

def binary_labels(y):
    if pd.api.types.is_numeric_dtype(y) and set(pd.Series(y.dropna().unique()).tolist()).issubset({0,1,0.0,1.0}):
        return y.astype(int)
    s = y.astype(str).str.strip().str.lower()
    benign = {"0","0.0","benign","normal","normal traffic","false","no"}
    attack = {"1","1.0","attack","malicious","anomaly","true","yes"}
    unknown = set(s.unique()) - benign - attack
    if unknown: raise ValueError(f"Target must be binary 0/1 or benign/attack labels; unknown: {sorted(unknown)[:15]}")
    return s.map(lambda v: 0 if v in benign else 1).astype(int)

def make_features(df, target):
    y = binary_labels(df[target])
    drop = {target}
    for c in df.columns:
        norm = re.sub(r"[\s\-]+", "_", c.lower().strip())
        if norm in {re.sub(r"[\s\-]+", "_", v) for v in LEAK}: drop.add(c)
        if c.lower().strip() in {"id","flow_id","record_id","unnamed: 0"}: drop.add(c)
    X = df.drop(columns=[c for c in drop if c in df.columns]).replace([np.inf,-np.inf], np.nan).copy()
    for c in X.select_dtypes(include=["object","string"]).columns:
        X[c] = X[c].replace({"Infinity":np.nan,"infinity":np.nan,"inf":np.nan,"-Infinity":np.nan,"-inf":np.nan})
    num = X.select_dtypes(include=["number","bool"]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    if X.shape[1] == 0: raise ValueError("No features remain after leakage columns were removed.")
    return X, y, num, cat

def preprocessor(num, cat):
    steps = []
    if num: steps.append(("num", Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]), num))
    if cat: steps.append(("cat", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), cat))
    return ColumnTransformer(steps, remainder="drop")

def models(num, cat):
    estimators = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1500, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "extra_trees": ExtraTreesClassifier(n_estimators=250, class_weight="balanced", min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    }
    return {n: Pipeline([("prep",preprocessor(num,cat)),("model",m)]) for n,m in estimators.items()}

def evaluate(model, X, y, name, exp, out):
    pred = model.predict(X)
    score = model.predict_proba(X)[:,1] if hasattr(model,"predict_proba") else None
    yv, pv = np.asarray(y,dtype=int), np.asarray(pred,dtype=int)
    report = classification_report(yv,pv,labels=[0,1],target_names=["benign","attack"],output_dict=True,zero_division=0)
    row = {"experiment":exp,"model":name,"n_test":len(yv),
      "accuracy":accuracy_score(yv,pv),"balanced_accuracy":balanced_accuracy_score(yv,pv),
      "macro_f1":f1_score(yv,pv,average="macro",zero_division=0),
      "attack_precision":precision_score(yv,pv,pos_label=1,zero_division=0),
      "attack_recall":recall_score(yv,pv,pos_label=1,zero_division=0),
      "attack_f1":f1_score(yv,pv,pos_label=1,zero_division=0),
      "roc_auc":roc_auc_score(yv,score) if score is not None and len(np.unique(yv))==2 else float("nan"),
      "average_precision":average_precision_score(yv,score) if score is not None and len(np.unique(yv))==2 else float("nan")}
    out.mkdir(parents=True,exist_ok=True)
    slug=f"{name}_{exp}".replace("/","_")
    (out/f"classification_report_{slug}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(confusion_matrix(yv,pv,labels=[0,1]),display_labels=["Benign","Attack"]).plot(ax=ax,colorbar=False)
    ax.set_title(f"{name} — {exp}"); fig.tight_layout(); fig.savefig(out/f"confusion_matrix_{slug}.png",dpi=160); plt.close(fig)
    importance = getattr(model.named_steps["model"],"feature_importances_",None)
    if importance is not None:
        try:
            names=model.named_steps["prep"].get_feature_names_out()
            pd.DataFrame({"feature":names,"importance":importance}).sort_values("importance",ascending=False).to_csv(out/f"feature_importance_{slug}.csv",index=False)
        except Exception: pass
    return row, score

def save_curves(y, scores, exp, out):
    if len(np.unique(y)) < 2: return
    for kind, Display, filename in [("ROC",RocCurveDisplay,f"roc_curve_{exp}.png"),("PR",PrecisionRecallDisplay,f"precision_recall_curve_{exp}.png")]:
        fig,ax=plt.subplots(figsize=(6,5))
        for name,s in scores.items():
            try: Display.from_predictions(y,s,name=name,ax=ax)
            except Exception: pass
        ax.set_title(f"{kind} curves — {exp}"); fig.tight_layout(); fig.savefig(out/filename,dpi=160); plt.close(fig)

def summary(metrics, path):
    try:
        table_str = metrics.to_markdown(index=False)
    except Exception:
        table_str = metrics.to_string(index=False)
    lines=["# Experiment summary","","Generated from actual run metrics; no values are pre-filled.","",table_str,"",
    "## Cautions","- Do not rely on accuracy alone.","- The official split is not necessarily chronological.","- A held-out attack category does not prove real-world future-attack robustness."]
    path.write_text("\n".join(lines),encoding="utf-8")
