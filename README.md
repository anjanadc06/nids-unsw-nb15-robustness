# Robustness Evaluation of ML-Based Network Intrusion Detection (UNSW-NB15)

Binary attack-vs-benign detection on the official UNSW-NB15 split, comparing **Logistic Regression**,
**Random Forest** and **Extra Trees** (Python, scikit-learn). The goal is not just a high score: the project
audits the benchmark itself for **train/test duplicate leakage and contradictory labels**, and reports
class-sensitive metrics, per-attack-category recall, threshold trade-offs and SHAP explanations.

Developed during a semester abroad at INTI International University (Aug to Dec 2026).

## Key findings

- **Random Forest is the best of the three** on the official test set (82,332 flows): 0.8832 macro-F1, 98.09% attack recall, 0.9839 ROC-AUC.
- **But it raises many false alarms:** 8,392 of 37,000 benign flows were flagged (22.68% false-positive rate), so a high attack recall alone is misleading.
- **The benchmark has leakage.** 1,302 predictor signatures appear in both the training and test files, covering 8,541 test rows (10.37% of the test set). Removing those rows barely changes Random Forest (macro-F1 0.8832 to 0.8779), so exact duplicates alone do not explain the score.
- **414 predictor signatures carry contradictory binary labels** (1,758 rows), so the data itself is ambiguous in places.
- **Fuzzers cause most misses:** 793 of Random Forest's 864 missed attacks (86.92% Fuzzers recall, while every other category is at 98.68% or higher).
- **Threshold is a policy choice:** lowering Random Forest's threshold from 0.50 to 0.325 cuts missed attacks from 864 to 157 but raises false alarms from 8,392 to 13,140.

## Results

### Official test split (N = 82,332)

| Model | Accuracy | Balanced acc. | Macro-F1 | Attack precision | Attack recall | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8358 | 0.8251 | 0.8297 | 0.8027 | 0.9305 | 0.9560 | 0.9666 |
| **Random Forest** | **0.8876** | **0.8771** | **0.8832** | **0.8412** | **0.9809** | **0.9839** | **0.9879** |
| Extra Trees | 0.8805 | 0.8705 | 0.8762 | 0.8386 | 0.9697 | 0.9786 | 0.9843 |

Random Forest confusion matrix: TN 28,608, FP 8,392, FN 864, TP 44,468.

### After removing test rows whose feature signature also appears in training (N = 73,791)

| Model | Macro-F1 (official) | Macro-F1 (purged) |
|---|---|---|
| Logistic Regression | 0.8297 | 0.8206 |
| Random Forest | 0.8832 | 0.8779 |
| Extra Trees | 0.8762 | 0.8712 |

### Random Forest threshold trade-off (thresholds chosen on a training-validation split, then frozen)

| Threshold | Attack recall | False positives | False negatives | FPR |
|---|---|---|---|---|
| 0.500 | 98.09% | 8,392 | 864 | 22.68% |
| 0.425 | 98.97% | 10,549 | 467 | 28.51% |
| 0.325 | 99.65% | 13,140 | 157 | 35.51% |

### Random Forest recall by attack category (official test)

| Category | N | Missed | Recall |
|---|---|---|---|
| Analysis | 677 | 0 | 100.00% |
| Backdoor | 583 | 0 | 100.00% |
| DoS | 4,089 | 5 | 99.88% |
| Exploits | 11,132 | 57 | 99.49% |
| **Fuzzers** | 6,062 | **793** | **86.92%** |
| Generic | 18,871 | 1 | 99.99% |
| Reconnaissance | 3,496 | 3 | 99.91% |
| Shellcode | 378 | 5 | 98.68% |
| Worms | 44 | 0 | 100.00% |

Worms has only 44 test rows, so one error would move its recall by about 2.3 points.

Five-fold cross-validation on the training data gives Random Forest a macro-F1 of 0.9522 +/- 0.0015. The official-test score is about 7 points lower; that is consistent with the test population differing from the training folds, but this experiment does not prove it.

### Figures

| | |
|---|---|
| ![ROC curves](results/figures/roc_curves.png) | ![RF confusion matrix](results/figures/confusion_matrix_random_forest.png) |
| ![Per-category recall](results/figures/per_category_recall.png) | ![Threshold curves](results/figures/threshold_curves.png) |
| ![SHAP importance](results/figures/shap_global_importance.png) | ![SHAP beeswarm](results/figures/shap_beeswarm.png) |

The top SHAP features are `sttl`, `ct_state_ttl`, `dttl`, `swin` and `proto_tcp`. These show what this fitted model relies on; they are not causal evidence about attacks.

All numbers above come from the CSV files in [`results/`](results/).

## Limitations

- **Binary task only.** A held-out category experiment tests binary detection, not attack-family classification, and is not a zero-day test.
- **No chronology.** The official CSVs have no verified timestamps, so nothing here claims robustness to time-based drift.
- **Fuzzers held-out results are unresolved.** Two experiment scripts give different recall values for a held-out Fuzzers category, so no claim is made about them.
- **22.68% false-positive rate** means the model is a research prototype, not a deployable detector.
- UNSW-NB15 is a benchmark, not a sample of real enterprise traffic. Precision also depends on the high attack prevalence (55%) of the test file.

## Reproduce

Requires Python 3.10 or newer. The saved results were produced with Python 3.10.9, scikit-learn 1.7.2, pandas 2.3.3 and numpy 2.2.6. Other library versions can shift some numbers slightly in the later decimals.

1. Download the official training and testing CSV files from the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and place them in `data/raw/` as `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`. The dataset is not redistributed here.
2. Set up the environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

3. Run the tests (16 tests):

```powershell
python -m pytest -q tests
```

4. Run the official-split experiment (the 250-tree models take several minutes):

```powershell
python -m src.run_experiments --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv --target label --output outputs
```

5. Optional analyses. Run these from the repository root; each writes into `outputs/`, and some read files produced by earlier steps, so run them in this order:

```powershell
python scripts/run_audit_and_categories.py
python scripts/run_duplicate_audit_and_eval.py
python scripts/run_final_validation.py
python scripts/audit_group_split.py
python scripts/run_generalization_and_thresholds.py
python scripts/run_explainability.py
python scripts/run_final_synthesis.py
```

A quick software check with synthetic data (never report these as results):

```powershell
python scripts/generate_smoke_data.py
python -m src.run_experiments --data data/raw/synthetic_smoke.csv --target label --output outputs/smoke
```

## Repository structure

```
src/        experiment code (models, preprocessing, official split, held-out category)
scripts/    audit, category analysis, generalization, threshold and SHAP scripts
tests/      unit tests
results/    snapshot of the result tables and figures used above
data/raw/   place the UNSW-NB15 CSV files here (not committed)
```

## Data and citation

Moustafa, N. and Slay, J., "UNSW-NB15: A comprehensive data set for network intrusion detection systems,"
in Proc. Military Communications and Information Systems Conference (MilCIS), 2015.
