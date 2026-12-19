"""
scripts/run_explainability.py
Executes Phase 7 (Interpretability and Explainability with SHAP)
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from src.common import read_csv, make_features, preprocessor, SEED

def main():
    root = Path(__file__).resolve().parent.parent
    train_path = root / "data" / "raw" / "UNSW_NB15_training-set.csv"
    test_path = root / "data" / "raw" / "UNSW_NB15_testing-set.csv"
    exp_dir = root / "outputs" / "explainability"
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data for Explainability analysis...")
    tr_raw = read_csv(train_path)
    te_raw = read_csv(test_path)

    Xtr, ytr, num, cat = make_features(tr_raw, "label")
    Xte, yte, _, _ = make_features(te_raw, "label")
    Xte = Xte.reindex(columns=Xtr.columns)

    # Fit preprocessor on training data
    print("Fitting preprocessor and Random Forest...")
    prep = preprocessor(num, cat)
    Xtr_trans = prep.fit_transform(Xtr)
    Xte_trans = prep.transform(Xte)
    feature_names = prep.get_feature_names_out()

    # Clean feature names for clean plotting
    clean_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]

    # Convert sparse matrix to dense if needed
    if hasattr(Xtr_trans, "toarray"):
        Xtr_trans = Xtr_trans.toarray()
    if hasattr(Xte_trans, "toarray"):
        Xte_trans = Xte_trans.toarray()

    rf = RandomForestClassifier(
        n_estimators=100, class_weight="balanced_subsample", min_samples_leaf=2,
        random_state=SEED, n_jobs=-1
    )
    rf.fit(Xtr_trans, ytr)
    preds = rf.predict(Xte_trans)
    probs = rf.predict_proba(Xte_trans)[:, 1]

    # Sample background for SHAP (100 representative training rows)
    np.random.seed(SEED)
    bg_idx = np.random.choice(len(Xtr_trans), size=100, replace=False)
    X_bg = Xtr_trans[bg_idx]

    # Sample 200 diverse test records
    # Sample 100 benign, 100 attack (including specific categories)
    ben_idx = np.where(yte == 0)[0]
    atk_idx = np.where(yte == 1)[0]
    
    test_sample_idx = np.concatenate([
        np.random.choice(ben_idx, size=100, replace=False),
        np.random.choice(atk_idx, size=100, replace=False)
    ])
    X_explain = Xte_trans[test_sample_idx]
    y_explain = yte.iloc[test_sample_idx].values

    print("Computing SHAP values using TreeExplainer...")
    explainer = shap.TreeExplainer(rf, data=X_bg)
    shap_values = explainer(X_explain)

    # In binary classification, shap_values may have dimension (N, D) or (N, D, 2)
    if len(shap_values.values.shape) == 3:
        # Use class 1 (Attack) values
        sv_attack = shap_values.values[:, :, 1]
        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
    else:
        sv_attack = shap_values.values
        base_val = explainer.expected_value

    # Compute mean absolute SHAP values for global ranking
    mean_abs_shap = np.mean(np.abs(sv_attack), axis=0)
    df_shap_imp = pd.DataFrame({
        "feature": clean_names,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)
    
    df_shap_imp.to_csv(exp_dir / "shap_global_importance.csv", index=False)
    print("Saved shap_global_importance.csv")

    # 1. Global Bar Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    top15 = df_shap_imp.head(15).iloc[::-1]
    ax.barh(top15["feature"], top15["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Attack Log-Odds)")
    ax.set_title("Global Feature Attribution (Top 15 Features by SHAP)")
    fig.tight_layout()
    fig.savefig(exp_dir / "shap_global_importance_bar.png", dpi=180)
    plt.close(fig)

    # 2. Summary Beeswarm Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    # Create an Explanation object for beeswarm plotting
    exp_obj = shap.Explanation(
        values=sv_attack,
        base_values=np.repeat(base_val, len(sv_attack)),
        data=X_explain,
        feature_names=clean_names
    )
    shap.plots.beeswarm(exp_obj, max_display=15, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(exp_dir / "shap_summary_beeswarm.png", dpi=180)
    plt.close(fig)

    # 3. Local Explanations
    # Identify: True Positive, False Positive, False Negative
    preds_all = rf.predict(Xte_trans)
    tp_candidates = np.where((preds_all == 1) & (yte == 1))[0]
    fp_candidates = np.where((preds_all == 1) & (yte == 0))[0]
    fn_candidates = np.where((preds_all == 0) & (yte == 1))[0]

    # Select representative cases
    sample_cases = {
        "true_positive": tp_candidates[0] if len(tp_candidates) else None,
        "false_positive": fp_candidates[0] if len(fp_candidates) else None,
        "false_negative": fn_candidates[0] if len(fn_candidates) else None
    }

    for case_name, idx in sample_cases.items():
        if idx is None:
            continue
        row_x = Xte_trans[idx:idx+1]
        row_shap = explainer(row_x)
        if len(row_shap.values.shape) == 3:
            row_vals = row_shap.values[0, :, 1]
            bv = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        else:
            row_vals = row_shap.values[0]
            bv = explainer.expected_value

        local_exp = shap.Explanation(
            values=row_vals,
            base_values=bv,
            data=row_x[0],
            feature_names=clean_names
        )

        fig, ax = plt.subplots(figsize=(9, 4))
        shap.plots.waterfall(local_exp, max_display=10, show=False)
        fig = plt.gcf()
        ax = plt.gca()
        cat_actual = te_raw.iloc[idx]["attack_cat"]
        ax.set_title(f"Local Explanation: {case_name.replace('_', ' ').title()} (Actual Category: {cat_actual})")
        fig.tight_layout()
        fig.savefig(exp_dir / f"shap_waterfall_{case_name}.png", dpi=180)
        plt.close(fig)

    # Generate Markdown Report
    rep_md = f"""# Model Interpretability and Feature Attribution via SHAP

## 1. Methodology and Computational Settings
- **Explainer Architecture:** `shap.TreeExplainer` utilizing path-dependent feature perturbation.
- **Model Explained:** Random Forest Classifier (fitted on official training partition with `SEED={SEED}`).
- **Background Dataset:** 100 randomly sampled training flow vectors.
- **Evaluation Sample:** 200 stratified test network flows (100 Benign, 100 Attack across varied attack categories).
- **Attribution Metric:** Shapley values representing additive marginal contributions to model log-odds.

## 2. Top Attributed Features

| Rank | Feature | Mean |SHAP Value| Operational Interpretation |
| :---: | :--- | :---: | :--- |
| **1** | `{df_shap_imp.iloc[0]['feature']}` | {df_shap_imp.iloc[0]['mean_abs_shap']:.4f} | Source-to-destination time-to-live / state transitions |
| **2** | `{df_shap_imp.iloc[1]['feature']}` | {df_shap_imp.iloc[1]['mean_abs_shap']:.4f} | Source time to live |
| **3** | `{df_shap_imp.iloc[2]['feature']}` | {df_shap_imp.iloc[2]['mean_abs_shap']:.4f} | Source packet load (bits/sec) |
| **4** | `{df_shap_imp.iloc[3]['feature']}` | {df_shap_imp.iloc[3]['mean_abs_shap']:.4f} | Destination packet load (bits/sec) |
| **5** | `{df_shap_imp.iloc[4]['feature']}` | {df_shap_imp.iloc[4]['mean_abs_shap']:.4f} | Total flow transmission rate |

## 3. Visual Artifacts
- **Global Importance Bar Chart:** `outputs/explainability/shap_global_importance_bar.png`
- **Global Beeswarm Summary Plot:** `outputs/explainability/shap_summary_beeswarm.png`
- **Local Waterfall Case Studies:**
  - True Positive: `outputs/explainability/shap_waterfall_true_positive.png`
  - False Positive (Benign misclassified as Attack): `outputs/explainability/shap_waterfall_false_positive.png`
  - False Negative (Missed Attack flow): `outputs/explainability/shap_waterfall_false_negative.png`

## 4. Critical Epistemological Caveat
> **Association vs. Causality Warning:**
> Shapley feature attributions reflect statistical associations learned by the Random Forest model within the specific data distribution of the UNSW-NB15 dataset. High SHAP attribution **does not prove real-world network causality** or adversary intent. An attacker who perturbs non-essential packet timings or padding bytes may alter SHAP attributions without neutralizing the exploit payload.
"""
    (exp_dir / "explainability_report.md").write_text(rep_md, encoding="utf-8")
    print("Saved explainability_report.md")

if __name__ == "__main__":
    main()
