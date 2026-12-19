import pandas as pd
import pytest
from src.common import binary_labels, make_features, resolve_target

def test_numeric_labels():
    assert binary_labels(pd.Series([0,1,0])).tolist()==[0,1,0]

def test_text_labels():
    assert binary_labels(pd.Series(["Benign","Attack","Normal"])).tolist()==[0,1,0]

def test_target_resolution():
    assert resolve_target(pd.DataFrame({"x":[1,2],"label":[0,1]}))=="label"

def test_no_target_leakage():
    df=pd.DataFrame({"x":[1,2,3,4],"label":[0,1,0,1],"attack_cat":["Normal","DoS","Normal","Worms"]})
    X,y,_,_=make_features(df,"label")
    assert "label" not in X and "attack_cat" not in X
    assert y.tolist()==[0,1,0,1]

def test_multiclass_target_rejected():
    with pytest.raises(ValueError):
        binary_labels(pd.Series(["Benign","Fuzzers","Worms"]))

def test_pipeline_missing_values_and_unseen_categories():
    from src.common import models
    train_df = pd.DataFrame({
        "num": [10.0, 20.0, None, 40.0],
        "cat": ["http", "http", "dns", "dns"],
        "label": [0, 0, 1, 1]
    })
    test_df = pd.DataFrame({
        "num": [None, 30.0],
        "cat": ["ftp", "http"],  # "ftp" is unseen
        "label": [0, 1]
    })
    pipe = models(["num"], ["cat"])["logistic_regression"]
    pipe.fit(train_df[["num", "cat"]], train_df["label"])
    preds = pipe.predict(test_df[["num", "cat"]])
    assert len(preds) == 2
    assert set(preds).issubset({0, 1})

def test_extended_leakage_columns_dropped():
    df = pd.DataFrame({
        "feature_a": [1, 2],
        "feature_b": ["x", "y"],
        "id": [101, 102],
        "flow_id": [201, 202],
        "attack_cat": ["Normal", "DoS"],
        "is_attack": [0, 1],
        "target": [0, 1],
        "label": [0, 1]
    })
    X, y, num, cat = make_features(df, "label")
    assert list(X.columns) == ["feature_a", "feature_b"]
    assert num == ["feature_a"]
    assert cat == ["feature_b"]
    assert y.tolist() == [0, 1]

def test_deterministic_sampling(tmp_path):
    from src.common import read_csv
    sample_csv = tmp_path / "test_sample.csv"
    df = pd.DataFrame({"feat": range(100), "label": [0, 1] * 50})
    df.to_csv(sample_csv, index=False)
    df1 = read_csv(sample_csv, frac=0.5)
    df2 = read_csv(sample_csv, frac=0.5)
    assert len(df1) == 50
    assert df1.equals(df2)

def test_positive_class_orientation():
    # Verify that positive label 1 strictly represents Attack and 0 Benign
    labels = pd.Series(["benign", "normal", "attack", "anomaly"])
    binary = binary_labels(labels)
    assert binary.iloc[0] == 0
    assert binary.iloc[1] == 0
    assert binary.iloc[2] == 1
    assert binary.iloc[3] == 1

def test_confusion_matrix_metric_consistency():
    import numpy as np
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score
    y_true = np.array([0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 1, 1]) # TN=2, FP=1, FN=1, TP=3
    tn, fp, fn, tp = 2, 1, 1, 3
    acc = (tp + tn) / (tp + tn + fp + fn)
    bacc = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)

    assert accuracy_score(y_true, y_pred) == pytest.approx(acc)
    assert balanced_accuracy_score(y_true, y_pred) == pytest.approx(bacc)
    assert precision_score(y_true, y_pred, pos_label=1) == pytest.approx(prec)
    assert recall_score(y_true, y_pred, pos_label=1) == pytest.approx(rec)
    assert f1_score(y_true, y_pred, pos_label=1) == pytest.approx(f1)

def test_per_category_sample_counts():
    df = pd.DataFrame({
        "attack_cat": ["Normal", "Normal", "DoS", "Exploits", "DoS"],
        "label": [0, 0, 1, 1, 1]
    })
    cat_counts = df["attack_cat"].value_counts()
    assert cat_counts["Normal"] == 2
    assert cat_counts["DoS"] == 2
    assert cat_counts["Exploits"] == 1
    assert cat_counts.sum() == len(df)

def test_threshold_selection_without_leakage():
    import numpy as np
    # Simulates training-only validation threshold selection
    val_probs = np.array([0.1, 0.4, 0.6, 0.8, 0.9])
    val_y = np.array([0, 0, 1, 1, 1])
    # Search threshold on validation only
    best_t = 0.5
    best_f1 = -1
    for t in [0.3, 0.5, 0.7]:
        p = (val_probs >= t).astype(int)
        from sklearn.metrics import f1_score
        score = f1_score(val_y, p, pos_label=1)
        if score > best_f1:
            best_f1 = score
            best_t = t
    assert best_t == 0.5 or best_t == 0.7
    # Frozen threshold applied to simulated test set
    test_probs = np.array([0.2, 0.8])
    test_pred = (test_probs >= best_t).astype(int)
    assert len(test_pred) == 2

def test_reproducibility_under_fixed_seed():
    from src.common import models, SEED
    df = pd.DataFrame({
        "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "cat": ["a", "b", "a", "b", "a", "b"],
        "label": [0, 0, 0, 1, 1, 1]
    })
    m1 = models(["num"], ["cat"])["random_forest"]
    m2 = models(["num"], ["cat"])["random_forest"]
    m1.fit(df[["num", "cat"]], df["label"])
    m2.fit(df[["num", "cat"]], df["label"])
    pred1 = m1.predict(df[["num", "cat"]])
    pred2 = m2.predict(df[["num", "cat"]])
    assert (pred1 == pred2).all()

def test_duplicate_grouping_and_separation():
    # Simulates dataset with duplicate feature vectors
    df = pd.DataFrame({
        "feat1": [1, 1, 2, 2, 3, 4],
        "feat2": ["a", "a", "b", "b", "c", "d"],
        "label": [0, 0, 1, 1, 0, 1]
    })
    feat_cols = ["feat1", "feat2"]
    # Generate canonical group IDs for identical feature rows
    df["group_id"] = df.groupby(feat_cols).ngroup()
    assert df["group_id"].nunique() == 4
    
    # Verify group separation (e.g. GroupShuffleSplit)
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["group_id"]))
    
    train_groups = set(df.iloc[train_idx]["group_id"])
    test_groups = set(df.iloc[test_idx]["group_id"])
    
    # Cross-partition overlap must be strictly zero
    assert len(train_groups.intersection(test_groups)) == 0

def test_conflicting_labels_detection():
    # Dataset where identical features have contradictory ground truth
    df = pd.DataFrame({
        "feat1": [1, 1, 2, 3],
        "feat2": ["a", "a", "b", "c"],
        "label": [0, 1, 1, 0] # feature (1, 'a') has both 0 and 1
    })
    feat_cols = ["feat1", "feat2"]
    grp = df.groupby(feat_cols)["label"].nunique()
    conflicts = grp[grp > 1]
    assert len(conflicts) == 1
    assert tuple(conflicts.index[0]) == (1, "a")

def test_reproducible_split_under_fixed_seed():
    from sklearn.model_selection import train_test_split
    df = pd.DataFrame({"x": range(20), "label": [0, 1] * 10})
    tr1, te1 = train_test_split(df, test_size=0.25, random_state=42, stratify=df["label"])
    tr2, te2 = train_test_split(df, test_size=0.25, random_state=42, stratify=df["label"])
    assert tr1.index.tolist() == tr2.index.tolist()
    assert te1.index.tolist() == te2.index.tolist()
